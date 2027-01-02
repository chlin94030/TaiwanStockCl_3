"""登錄、載入、封存前共用的資格檢查（v3.51.0，RC17 5.3 之四與工單 08、第二份審查 NEW-P1-02）。

以前 check_cap、rebirth_ok 都只是輔助函式：把超過上限的規格直接加進登錄表，registry_check 照樣說沒問題（它只看舊列有沒有被改）。
現在三個入口都走這裡：
  登錄表檢查（loop.registry_check） → 新加的列超限、例外的規格被改、停用後不合規定就重來 → 整張表不算過，燈號轉紅
  每日回算與封存（watch.evaluate、shadow.seal） → 擋下的線不算、不封存，留一筆紀錄
  報告（report.zip 的 evidence/gate_log.jsonl） → 每一條線的判定、理由、權重指紋

state：ok 通過｜exempt 例外（只觀察）｜retired 登錄理由作廢（只觀察）｜unverified 沒附權重，無法檢查（只觀察）｜blocked 擋下｜note 不是模型線。
promotable 只有 ok 才是 True；其他都不能升級成正式模型，要升級得用新代號、重新登錄、重新起算。"""
from __future__ import annotations

from . import lines350 as L

RULE_FROM = "2026-12-25"                                             # GOV-350 登錄日；這天以前登錄的線沒有寫死權重，照原規則繼續觀察
RETIRED = {"W19": "登錄理由作廢（近一年數字是貼錯列；還原後 t_high252 長線近一年：2026-12-15 那份報告 +0.156、2026-12-24 那份 +0.157），只留歷史與影子紀錄",
           "W20": "登錄理由作廢（近一年數字是貼錯列；還原後 t_lowidio 中線近一年：2026-12-15 那份報告 +0.048、2026-12-24 那份 +0.052），只留歷史與影子紀錄"}


def _weights(row: dict) -> dict | None:
    """這一列的權重：{期間: {因子: 權重}}。列裡有寫就用列裡的；四條寫死的線用程式裡的；其餘回傳 None。"""
    w = row.get("weights")
    if isinstance(w, dict) and w:
        return w if all(isinstance(v, dict) for v in w.values()) else {"all": w}
    k = str(row.get("variant_id"))
    return {h: L.weights(k, h) for h in ("short", "mid", "long")} if k in ("Q-EQ", "Q16", "OPT-EHO") else {h: L.weights("OPT-EHO", h) for h in ("short", "mid", "long")} if k == "KX" else None


def check(row: dict, stopped: dict | None = None) -> dict:
    """stopped＝{舊代號: {"at": 停用日, "lists": {期間: 重來以後累積的不重疊份數}}}。"""
    k, base = str(row.get("variant_id")), {"id": str(row.get("variant_id")), "since": row.get("forward_start_date"), "promotable": False, "share": None, "fp": None}
    if row.get("kind") != "line" or not row.get("counts_toward_N", True):
        return {**base, "state": "note", "why": "不是模型線"}
    old = row.get("rebirth_of")
    if old or k in (stopped or {}):
        s = (stopped or {}).get(old or k) or {}
        hs = [x for x in str(row.get("h") or "all").split(",") if x in L.REBIRTH["lists"]] or list(L.REBIRTH["lists"])      # v3.58.0：沒寫期間＝三個期間都要夠，不再只看中線
        res = [L.rebirth_ok(s.get("at") or "2100-01-01", row.get("preregistered_at") or "2000-01-01", old or k, k, int((s.get("lists") or {}).get(h, 0)), h) for h in hs]
        good, why = all(x[0] for x in res), "；".join(dict.fromkeys(x[1] for x in res if not x[0])) or res[0][1]
        if not good:
            return {**base, "state": "blocked", "why": f"停用後重來：{why}"}
    if k in RETIRED:
        return {**base, "state": "retired", "why": RETIRED[k]}
    w = _weights(row)
    if w is None:
        late = str(row.get("preregistered_at") or "") > RULE_FROM
        return {**base, "state": "unverified", "why": "登錄在規則之後卻沒有附權重，不能檢查上限" if late else "登錄早於規則，權重由資料估計、沒有寫死；照原規則觀察"}
    try:
        base["share"] = {h: round(L.cross_share(v), 4) for h, v in w.items()}
        bad = [x for x in (L.check_cap(k, v) for v in w.values()) if x]
    except Exception as e:  # noqa: BLE001
        return {**base, "state": "blocked", "why": f"權重讀不出來：{type(e).__name__}"}
    full = L.fingerprint(k, w)                                                                        # 這一列自己的內容算出來的指紋（v3.58.0：以前例外線用程式裡寫死的那一份算，列裡被改過看不出來）
    base["fp"] = full[:16]
    if bad:
        return {**base, "state": "blocked", "why": bad[0] + ("（這條線的例外只認登錄當時的權重，內容改了就失效）" if k in L.EXEMPT else "")}
    if k in L.EXEMPT:
        if full != L.EXEMPT_FP[k] and not ("all" in w and L.exempt(k, w["all"])) or L.fingerprint(k) != L.EXEMPT_FP[k]:
            return {**base, "state": "blocked", "why": "例外的規格和登錄時不同，例外失效"}
        return {**base, "state": "exempt", "why": L.EXEMPT[k] + "；只觀察，不能升級"}
    return {**base, "state": "ok", "promotable": True, "why": "跨市場沒有重現的因子在上限內"}


def review(rows: list, stopped: dict | None = None) -> list[dict]:
    """整張登錄表逐列檢查。同一個代號出現兩次、內容不同 → 後面那一列擋下（不能用同一個代號改規格）。"""
    out, seen = [], {}
    for r in rows or []:
        x = check(r, stopped)
        k = x["id"]
        if x["state"] not in ("note",) and k in seen:
            x = {**x, "state": "blocked", "promotable": False, "why": "這個代號已經登錄過；改規格要用新代號"}
        seen[k] = 1
        out.append(x)
    return out


def allowed(rows: list, known: tuple | list, stopped: dict | None = None) -> tuple[set, list]:
    """（可以回算與封存的代號, 擋下的紀錄）。known＝程式裡會跑的線；登錄表裡沒有的叫未知線，一樣擋下。"""
    by = {}
    for x in review(rows, stopped):
        if x["state"] != "note":
            by.setdefault(x["id"], x)
            if x["state"] == "blocked":
                by[x["id"]] = x
    log = [{"id": k, "state": "blocked", "promotable": False, "why": "登錄表裡沒有這條線", "share": None, "fp": None, "since": None} for k in known if k not in by]
    log += [x for k, x in by.items() if x["state"] == "blocked" and k in known]
    bad = {x["id"] for x in log}
    return {k for k in known if k not in bad}, log
