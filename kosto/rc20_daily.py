"""v3.54.0 重新競爭的日常：每天封存哪幾條、什麼時候整套重跑、重跑以後能改什麼、什麼時候要喊停。

每天    登錄的線算出當天名單（fast：在核心名單之後、先發布之前就做完，不會被後面的研究拖掉），和 B0 用同一套規則封存（kosto.shadow：23:00 以後、開盤前、不覆寫、雜湊鏈＋GitHub 收件時間）。
三道分開的閘門（v3.55.0，RC21 第 6 節），各自記住上一次成功的資料日，不會因為重跑變多次就多提案：
  重播  每 5 個交易日整套重跑一次（第一次更新、規格改變也會跑）；其他日子沿用上一次的結果，畫面寫明是哪一天算的。
  提案  每 20 個交易日一次，只產生「要不要換」的提案，寫進只增不改的紀錄；不自動換模型、不改 B0、不改部位上限。一次最多動 5 個百分點，超過就當成新模型重新登錄。
  審查  每季一次升降級審查（kosto/autopilot.py）。
失效預警  黃橙紅三級（kosto.breaker）；資料不足就寫資料不足。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import rc20
from . import rc20_ledger as L
from . import rc20_weights as W
from .breaker import ZH as LEVEL_ZH, factor_state, sleeve_state
from .signals20 import THEME_ZH, THEMES

EVERY, PROPOSE = 5, 20                                                # 幾個交易日整套重跑一次／提一次案
LINES = {  # 代號：(參賽者, 期間, 名稱, 上一代, 說明)。權重寫死的附在登錄表；會重估的寫規則，不能直接升級
    "R20-CORE": ("CORE", W.HZ, "十因子核心", "B0", "審查者 RC19 的十個因子，負號照原表；籌碼、KOSTO、美股都是 0。其他線的對照"),
    "R20-CK": ("RC20.C1K1X0N0", W.HZ, "核心＋籌碼＋KOSTO（半額）", "R20-CORE", "RC20 第 2 節指定的主要問題：中線加籌碼 5%、KOSTO 3% 有沒有用"),
    "R20-C": ("RC20.C1K0X0N0", ("mid",), "核心＋籌碼（半額）", "R20-CORE", "拆開看籌碼"),
    "R20-K": ("RC20.C0K1X0N0", ("mid",), "核心＋KOSTO（半額）", "R20-CORE", "拆開看 KOSTO"),
    "R20-NINE": ("FIX.EW9", W.HZ, "九個主題等權", "B0", "籌碼、KOSTO、台美、消息、供應鏈、基本面、成長、量價、低波動各九分之一；不看任何歷史結果"),
    "R20-DEV": ("FIX.DEV", W.HZ, "開發期重選（寫死）", "B0", "使用者 2026-12-24 報告的真實單因子資料，只用 2025-12-24 以前那一段，照「全部因子重選」的規則挑出來再凍結；和「全部因子重選」比，差別是權重不會再變，所以可以升級"),
    "R20-OPEN": ("OPEN.LEAGUE", W.HZ, "全部因子重選（照登錄方向）", "B0", "每季用已結清的淨報酬重選；規則寫死、權重會變，所以只能觀察，要升級得先凍結成新代號"),
    "R20-FREE": ("OPEN.FREE", W.HZ, "全部因子重選（不預設方向）", "R20-OPEN", "同上，不預設方向，用相關矩陣去重複"),
    "R20-MS": ("SPEC.ORTHO", W.HZ, "多週期規格（正交化＋收縮）", "B0", "另一份規格書的先驗、上下限、單期 5%、不交易區"),
    "R21-B0R": ("B0R", W.HZ, "現行模型（修正資料、同一本帳）", "B0", "對照組：現行權重與規則，搬到修正後的資料和逐單帳本。前瞻組合帳的每一條線都和它比；不是候選"),
    "R21-CKS": ("RC21.C1K1X0S1", W.HZ, "核心＋籌碼＋KOSTO＋替代意外", "R20-CK", "沒有市場共識時的獨立替代線：季節性 EPS 意外與月營收跳升各半，份量和原本的盈餘意外一樣；不是那 126 組的真共識"),
    "R21-DN": ("B0R.DN", W.HZ, "現行模型＋大跌減半", "R21-B0R", "名單和現行一樣，只在 0050 近 60 日跌超過 5% 時把個股減半、其餘留現金。24 條真實淨值上，最大回撤中位數少 3.6 個百分點、年化少 0.8 個百分點，是五條避險規則裡代價最小的（看過歷史才選的，所以要重新累積前瞻）"),
    "R22-S": ("FIX.R22S", ("short",), "短線・便宜又有成長，不追高", "B0", "5 日期間真正有用的因子：成長合理價、營收驚喜、不追熱門、殖利率、短期反轉、近 20 日無暴漲；同產業最多 2 檔"),
    "R22-SM": ("FIX.R22SM", ("short",), "短線・追強勢（使用者的看法）", "B0", "20 日動能、接近 20 日新高、同細產業動能、量能放大、投信買超；同產業最多 2 檔。歷史成績有前視（同細產業用今天的分類），只看前瞻"),
    "R22-M": ("FIX.R22M", ("mid",), "中線・營收變好＋接近新高", "B0", "成長合理價、營收驚喜、接近一年新高、營收加速、殖利率、近 20 日無暴漲；同產業最多 2 檔"),
    "R22-L": ("FIX.R22L", ("long",), "長線・營收變好＋趨勢", "B0", "營收驚喜、成長合理價、接近一年新高、殖利率、營收加速、外資持股變化；同產業最多 2 檔"),
    "R22-LP": ("FIX.R22LP", ("long",), "長線・同上，等拉回（使用者的看法）", "R22-L", "和 R22-L 只差 25%：營收加速與外資持股換成近 5 日拉回，回答等回測再買有沒有比較好；同產業最多 2 檔"),
    "R22-B2": ("B0R.C2", W.HZ, "現行名單，同產業最多 2 檔", "R21-B0R", "只改集中度，別的都和現行一樣"),
    "R23-M": ("FIX.R23M", ("mid",), "中線・營收＋品質，12 檔分散", "R22-M", "營收加速、營收驚喜、營收創高合計 47%，便宜 14%，獲利品質四項 24%，趨勢合計 15%；12 檔，扣掉大盤以後連動 0.5 以上的最多 2 檔"),
}
NINE = tuple(k for k in LINES if k.startswith("R20-"))
SINCE = rc20.SINCE
SINCE21, SPEC20 = "2026-12-31", "RC20-354-1"                               # RC21 新增的三條隔天才開始；原本九條的登錄資料不改
SINCE22, SPEC21, SPEC22 = "2027-01-04", "RC21-355-1", "RC22-357-1"                               # v3.57.0 六條分工線：2027-01-01 登錄，下一個交易日開始

SINCE23, SPEC23 = "2027-01-05", "RC23-358-1"                               # v3.58.0：2027-01-01 登錄；留一個交易日安裝


def since(k: str) -> str:
    return SINCE23 if k.startswith("R23-") else SINCE22 if k.startswith("R22-") else SINCE21 if k.startswith("R21-") else SINCE


def expected() -> list[str]:
    """每天一定要有的「線｜期間」：原本九條 23 組，RC21 三條 9 組，RC22 六條 8 組，RC23 一條 1 組。少一組就要在自動驗效頁寫原因。"""
    return [f"{k}|{h}" for k, v in LINES.items() for h in v[1]]


STEP_LIMIT = 5.0                                                          # 百分點；0.5 × Σ|Δw|


def catalog_rows() -> list[tuple]:
    """因子總表用：(代號, 名稱, 說明, 期間)。"""
    return [(k, v[2], v[4], v[1]) for k, v in LINES.items()]


def fixed_weights(key: str) -> dict | None:
    """寫死權重的線：{期間: {因子: 權重}}；會重估的線回傳 None。"""
    ent, hz = LINES[key][0], LINES[key][1]
    if ent == "FIX.EW9":
        return {h: {f: round(v, 9) for f, v in W.flat(W.nine(h)).items()} for h in hz}
    if ent == "FIX.DEV":
        return {h: dict(W.DEV[h]) for h in hz}
    if ent == "CORE" or ent.startswith("RC20."):
        k = W.ZERO if ent == "CORE" else ent[5:]
        return {h: {f: round(v, 9) for f, v in dict(W.designs(h))[k]["coeff"].items()} for h in hz}
    if ent.startswith(("FIX.R22", "FIX.R23")):
        return {h: dict({**W.R22, **W.R23}[ent[4:]][h]) for h in hz}
    if ent.startswith("RC21."):
        return {h: {f: round(v, 9) for f, v in dict(W.designs(h, "CKN", sub=True))[ent[5:]]["coeff"].items()} for h in hz}
    return None


def registry_rows(day: str = "2026-12-29") -> list[dict]:
    """要登錄的線：原本九條的內容和 3.54.0 登錄時一個字都不差，RC21 的三條另外加。程式和登錄表要一致（tests/test_v3540_daily.py 核對）。"""
    out = []
    for k, (ent, hz, nm, par, why) in LINES.items():
        w = fixed_weights(k)
        out.append({"variant_id": k, "parent_id": par, "kind": "line", "role": "探索", "preregistered_at": day if k in NINE else "2027-01-01" if k.startswith(("R22-", "R23-")) else "2026-12-30", "forward_start_date": since(k), "status": "active", "counts_toward_N": True, "h": hz[-1] if len(hz) == 1 else "all", "spec": SPEC20 if k in NINE else SPEC22 if k.startswith("R22-") else SPEC23 if k.startswith("R23-") else SPEC21, "entrant": ent,
                    **({"weights": w} if w else {"rule": "現行 B0 的估計方法與規則，輸入換成 B1c 修正資料；成交走 kosto/rc20_ledger.py" + ("；同一個產業最多 2 檔（電子股看產業鏈位置，其他看官方產業別：kosto/chain.cap_group）" if ent == "B0R.C2" else "")} if ent.startswith("B0R") else {"rule": "每 13 個換股日重估；只用已結清再隔 5 個交易日的淨報酬標籤；公式見 kosto/rc20_weights.py"}), "doc": f"docs/v3.57.0_protocol.md 第 1 節：{nm}。{why}" if k.startswith("R22-") else f"docs/v3.58.0_protocol.md 第 7 節：{nm}。{why}" if k.startswith("R23-") else f"docs/{'v3.54.0' if k in NINE else 'v3.55.0'}_protocol.md 第 7 節：{nm}。{why}"})
    return out


def _canon(ent: str, hz, w: dict | None, rule: str | None) -> str:
    k = {"entrant": ent, "h": sorted(hz), "w": {h: {f: round(float(v), 9) for f, v in sorted(x.items())} for h, x in sorted(w.items())} if w else None, "rule": None if w else str(rule or ""), "cap": W.CAP22 if ent.startswith("FIX.R22") or ent.endswith(".C2") else None}
    if ent.startswith("FIX.R23"):
        k["shape"] = {"K": W.SHAPE23["K"], "corr": list(W.SHAPE23["corr"])}
    return hashlib.sha256(json.dumps(k, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()[:24]


def line_spec(k: str) -> str | None:
    """程式現在會跑的規格指紋（參賽者、期間、權重或規則、產業上限）。"""
    if k not in LINES:
        return None
    r = next(x for x in registry_rows() if x["variant_id"] == k)
    return _canon(LINES[k][0], LINES[k][1], r.get("weights"), r.get("rule"))


def entrant_spec(ent: str) -> str | None:
    """同一個參賽者在程式裡的規格指紋；寫進歷史盲走、長歷史滾動的結果，升級審查時拿來和登錄表、封存比。"""
    k = next((k for k, v in LINES.items() if v[0] == ent), None)
    return line_spec(k) if k else None


def registered_spec(k: str, rows: list | None = None) -> str | None:
    """登錄表那一列自己的內容算出來的指紋（不看程式），所以登錄表或程式任何一邊被改都會對不上。"""
    from .loop import load_registry
    r = next((x for x in (rows if rows is not None else load_registry()) if x.get("variant_id") == k and x.get("kind") == "line"), None)
    if not r:
        return None
    hz = W.HZ if r.get("h") in (None, "all") else tuple(str(r["h"]).split(","))
    return _canon(r.get("entrant") or "", hz, r.get("weights"), r.get("rule"))


def allowed(log=lambda *_: None) -> set:
    from .gatekeeper import allowed as ok
    from .loop import load_registry
    can, bad = ok(load_registry(), list(LINES))
    for x in bad:
        log(f"重新競爭的線 {x['id']} 擋下：{x['why']}")
    return can


def due(prev: dict | None, B) -> str | None:
    """要不要整套重跑（重播閘門）；要的話回傳原因。"""
    if not prev or not prev.get("h"):
        return "第一次"
    if prev.get("spec") != rc20.SPEC_ID:
        return "規格改變"
    if bool(prev.get("synthetic")) != bool(B.meta.get("synthetic")):
        return "資料來源改變"
    d = pd.DatetimeIndex(B.days)
    n = int((d > pd.Timestamp((prev.get("gates") or {}).get("replay") or prev["asof"])).sum())
    return f"距離上次 {n} 個交易日" if n >= EVERY else None


def lists_today(A, log=lambda *_: None) -> dict:
    """登錄線今天的名單（放進影子線封存）；每一席的權重＝名次加權。"""
    from .replay import linear_weights
    from . import scorebook
    can, out, extra, book = allowed(log), {}, {}, {}
    for h in A.pool:
        need = {v[0] for k, v in LINES.items() if k in can and h in v[1]}
        E = rc20.entrants(A, h, light=True)
        mem = A.Z(h)[0]
        for k, (ent, hz, *_r) in LINES.items():
            if ent not in need or h not in hz or ent not in E or k not in can:
                continue
            pl, pk = A.plan(h, E[ent]["scores"], mem, **(E[ent].get("kw") or {}))
            t = [A.M.tickers[j] for j in (pk[-1] or [])]
            out.setdefault(k, {"since": since(k)})[h] = {"picks": t, "w": [round(float(x), 9) for x in linear_weights(len(t))], "days": A.H[h], "acct": acct(A, h, pl[-1]), "spec": line_spec(k)}
        extra[h] = {k: rc20._weights_now(A, E[k]) for k in E}
        pl, _ = A.plan(h, E["B0R"]["scores"], mem, **E["B0R"]["kw"])
        x = A.play(h, pl)
        extra[h]["_alarm"] = alarms(A, h, x)
        try:                                                                                        # v3.57.0 分數的歷史對照；只給畫面看，壞了不影響封存
            book[h] = scorebook.build(A, h, E["B0R"], mem)
        except Exception as e:  # noqa: BLE001
            log(f"分數的歷史對照（{h}）沒算出來：{type(e).__name__}: {e}")
    return {"rows": out, "now": extra, "book": book}


def lists_fresh(A, log=lambda *_: None) -> dict:
    """「今天才開始買」的一籃（不看手上有什麼），每個交易日都有一份：不用等每 5 天一次的換股日，前瞻的樣本多五倍（但彼此重疊，不重疊的份數另外算）。
    A 的最後一個訊號日要是今天（換股起點依今天決定的那一份資料包）。"""
    from .replay import linear_weights
    from .rc21_walk import fresh
    can, out = allowed(log), {}
    for h in A.pool:
        E, mem = rc20.entrants(A, h, light=True), A.Z(h)[0]
        for k, (ent, hz, *_r) in LINES.items():
            if h not in hz or ent not in E or k not in can:
                continue
            q_ = E[ent].get("kw") or {}
            js = fresh(A, h, E[ent]["scores"], mem, A.S - 1, q_.get("no_new"), q_.get("max_sector"), q_.get("K"), q_.get("corr"))
            q = lambda x, n: [round(float(x[-1, j]), n) for j in js]                                       # noqa: E731,B023
            out.setdefault(k, {"since": max(SINCE21, since(k))})[h] = {"picks": [A.M.tickers[j] for j in js], "w": [round(float(x), 9) for x in linear_weights(len(js))], "days": A.H[h], "spec": line_spec(k), "acct": {"px": q(A.M.px, 4), "adv": q(A.M.adv, 0), "vol": q(A.M.vol, 6)}}
    return out


def day_phase(days, start, step: int) -> int:
    """今天要剛好是訊號日，換股起點應該是第幾個。"""
    d = pd.DatetimeIndex(days)
    return int((len(d) - 1 - int(d.searchsorted(pd.Timestamp(start)))) % step)


def acct(A, h: str, plan) -> dict | None:
    """這一批資金真正要怎麼分（RC21 P0-5）：股票照八席算、選不滿的不會放大，另外寫 0050 與現金。前瞻組合帳（kosto/rc21_forward.py）用這一份，和歷史逐單引擎同一本帳。
    w（名單上的權重）仍是「選到的幾檔合計 100%」，給舊的可比名單帳用；兩者不能混。"""
    if plan is None:
        return None
    js, w, etf = plan
    cap = A.capital / max(1, A.H[h] // A.step)
    px = [float(A.M.px[-1, j]) for j in js]
    lot = int(A.cost.lot)
    return {"stock": [round(float(x), 9) for x in w], "adv": [round(float(A.M.adv[-1, j]), 0) for j in js], "vol": [round(float(A.M.vol[-1, j]), 6) for j in js], "etf": round(float(etf), 9), "cash": round(max(0.0, 1 - float(np.sum(w)) - float(etf)), 9), "tranche_capital": round(cap, 2), "px": px,
            "shares": [int(np.floor(cap * float(x) / p / lot) * lot) if p > 0 else 0 for x, p in zip(w, px)], "lot": lot, "cost": {k: getattr(A.cost, k) for k in A.cost.__dataclass_fields__}}


def alarms(A, h: str, b0: dict) -> dict:
    """現行模型這個期間的紅燈，以及九個主題各自的黃橙燈。"""
    from .rc20_replay import EMBARGO
    T, mem = A.themes(h), A.Z(h)[0]
    y0, S = A.IC(h)[2], A.S
    ic, sl = np.full((S, len(THEMES)), np.nan), np.full((S, len(THEMES)), np.nan)
    to, last = np.full((S, len(THEMES)), np.nan), [None] * len(THEMES)
    rt = float(np.nanmedian(rc20._round_trip(A, h)[-13:]))                                             # 帳本現在的來回成本（每檔中位數），不再寫死 67.1 基點
    for i in range(max(0, S - 160), S):
        y = y0[i, mem[i]]
        ok = np.isfinite(y)
        for k in range(len(THEMES)):
            s = T[i][:, k]
            if len(s) >= 30:
                top = set(mem[i][np.argsort(-s, kind="stable")[: max(5, len(s) // 10)]].tolist())
                if last[k]:
                    to[i, k] = 1 - len(top & last[k]) / len(top)
                last[k] = top
            if ok.sum() >= 30 and s[ok].std() > 0:
                r = np.argsort(np.argsort(y[ok], kind="stable"), kind="stable")
                ic[i, k] = np.corrcoef(s[ok], r)[0, 1]
                sl[i, k] = np.polyfit(s[ok], y[ok], 1)[0]
    rows = []
    for k, t in enumerate(THEMES):
        v = ic[:, k][np.isfinite(ic[:, k])]
        lv = factor_state(ic[:, k], np.nanmean(to[-13:, k]) if np.isfinite(to[-13:, k]).any() else np.nan, sl[:, k], h, A.H[h] / A.step, rt)
        rows.append({"theme": t, "name": THEME_ZH[t], "level": lv, "text": LEVEL_ZH[lv], "ic12": float(v[-12:].mean()) if len(v) >= 12 else None, "n": int(len(v))})
    s = sleeve_state(b0["nav"])
    return {"sleeve": {**s, "text": LEVEL_ZH[s["level"]]}, "themes": rows, "lag": f"最後一個能用的標籤離現在 {A.H[h] + EMBARGO} 個交易日"}


def propose(out: dict, old: list | None) -> list:
    """每次整套重跑都留一筆提案（包含「不換」）。只增不改。"""
    log = list(old or [])
    if any(x["asof"] == out["asof"] and x["spec"] == out["spec"] for x in log):
        return log
    rows = {}
    for h, z in out["h"].items():
        v, r = out["verdict"][h], {x["id"]: x for x in z["rows"]}
        ld = r.get(v["lead"], {})
        ok = v["action"] != "KEEP_CONTROL"
        wt = z.get("weights") or {}
        step = weight_step((wt.get("B0R") or {}).get("factors") or {}, (wt.get(v["lead"]) or {}).get("factors") or {}) if (wt.get(v["lead"]) or {}).get("factors") and (wt.get("B0R") or {}).get("factors") else None
        rows[h] = {"action": ("NEW_MODEL_REQUIRED" if step is None or step > STEP_LIMIT + 1e-9 else "WEIGHT_STEP") if ok else "KEEP_CONTROL", "step_pp": None if step is None else round(step, 2), "lead": v["lead"], "vs_b0r": ld.get("b0r_diff"), "lo": ld.get("b0r_lo"), "hi": ld.get("b0r_hi"), "why": ld.get("why"), "whole_windows": z["nested"]["嚴格：至少三年訓練"]["whole_windows"], "pbo": z["pbo"].get("pbo"), "tried": z["tried"]}
    body = {"asof": out["asof"], "spec": out["spec"], "synthetic": out["synthetic"], "h": rows, "limit": f"單次最多移動 {STEP_LIMIT:.0f} 個百分點（程式計算 step_pp）；超過＝NEW_MODEL_REQUIRED：登錄成固定權重的新線，從零累積前瞻"}
    prev = log[-1]["sha"] if log else ""
    body["prev"] = prev
    body["sha"] = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=float).encode()).hexdigest()
    return [*log, body]


def proposals_ok(log: list | None) -> bool:
    last = ""
    for x in log or []:
        b = {k: v for k, v in x.items() if k != "sha"}
        if x.get("prev") != last or hashlib.sha256(json.dumps(b, sort_keys=True, ensure_ascii=False, default=float).encode()).hexdigest() != x["sha"]:
            return False
        last = x["sha"]
    return True


def weight_step(now: dict, new: dict) -> float:
    """兩組權重差多少：0.5 × Σ|Δw|（百分點）。"""
    s = lambda w: {f: 100 * v / (sum(map(abs, w.values())) or 1) for f, v in w.items()}                              # noqa: E731
    a, b = s(now), s(new)
    return .5 * sum(abs(a.get(f, 0) - b.get(f, 0)) for f in set(a) | set(b))


def gate(prev: dict | None, B, k: str, every: int) -> bool:
    """閘門 k 上一次成功以後，過了幾個交易日。"""
    d = ((prev or {}).get("gates") or {}).get(k)
    return d is None or int((pd.DatetimeIndex(B.days) > pd.Timestamp(d)).sum()) >= every


def fast(B, cfg: dict, res: dict, prev: dict | None, log=lambda *_: None, day=None) -> dict:
    """每日必跑的快線：登錄的線今天的名單、實際配置、預警。不做任何整套重跑；失敗要讓呼叫的人知道，不能安靜略過。
    上一次整套重跑的結果原樣帶著走（畫面會寫是哪一天算的）。day＝今天剛好是訊號日的資料包（cli.py bundle 順手多建的）；沒有就只封存換股日的名單。回傳要放進 res["rc20"] 的內容，名單另外放在 res["fastlists"]。"""
    from .rc20_replay import Arena
    out = dict((prev or {}).get("rc20") or {})
    A = Arena(B, cfg, res, log)
    t = lists_today(A, log)
    d = str((res.get("protocol") or {}).get("last_date", ""))
    have = [f"{k}|{h}" for k, x in t["rows"].items() for h in x if h != "since"]
    miss = [x for x in expected() if x not in have]
    out["coverage"] = B.meta.get("coverage20") or []
    out["today"] = {"asof": str(B.sig_dates[-1].date()), "expected": len(expected()), "have": len(have), "missing": miss, **t}
    res["fastlists"] = {"date": d, "rows": t["rows"]}
    try:
        A1 = A if str(B.sig_dates[-1].date()) == str(pd.Timestamp(B.days[-1]).date()) else None if day is None else Arena(day, cfg, res, log)
        if A1 is not None:
            res["daylists"] = {"date": str(A1.B.sig_dates[-1].date()), "rows": lists_fresh(A1, log)}
            out["today"]["day"] = {"date": res["daylists"]["date"], "have": sum(len(x) - 1 for x in res["daylists"]["rows"].values())}
    except Exception as e:  # noqa: BLE001
        out["today"]["day"] = {"date": None, "have": 0, "why": f"{type(e).__name__}: {e}"}
        log(f"每日新買名單失敗：{e}")
    red = [f"{rc20.ZH_H[h]}{x['_alarm']['sleeve']['text']}（{x['_alarm']['sleeve']['why']}）" for h, x in t["now"].items() if x["_alarm"]["sleeve"]["level"] == 3]
    amber = [f"{rc20.ZH_H[h]}・{r['name']}{r['text']}" for h, x in t["now"].items() for r in x["_alarm"]["themes"] if r["level"] in (1, 2)]
    out["alerts"] = {"red": red, "amber": amber}
    log(f"每日快線：{len(have)}／{len(expected())} 組名單" + (f"；缺 {'、'.join(miss)}" if miss else "") + (f"；紅燈 {'、'.join(red)}" if red else "") + (f"；黃橙燈 {len(amber)} 項" if amber else ""))
    return out


def run(B, cfg: dict, res: dict, prev: dict | None, log=lambda *_: None, budget_min: float = 40.0, force: bool = False, art=None, phases: list | None = None) -> dict:
    """整套重跑（選用研究裡呼叫；快線已經把今天的名單封存好了）。重播和提案各有自己的閘門。"""
    old = (prev or {}).get("rc20") or {}
    why = "指定重跑" if force else due(old, B)
    today = {k: old[k] for k in ("coverage", "today", "alerts") if k in old}
    if (res.get("rc20") or {}).get("today"):
        today = {k: res["rc20"][k] for k in ("coverage", "today", "alerts") if k in res["rc20"]}
    if why and budget_min >= 6:
        log(f"重新競爭整套重跑（{why}）…")
        out = rc20.run_all(B, cfg, res, log, budget_min, art=art)
        if phases:
            out["phases"] = rc20.phase_summary(phases, out)
        out["ran"] = {"asof": out["asof"], "why": why, "seconds": out["seconds"]}
        out["gates"] = {**(old.get("gates") or {}), "replay": str(pd.Timestamp(B.days[-1]).date())}
    else:
        out = dict(old)
        if why:
            log(f"重新競爭要重跑（{why}），但時間不夠；沿用 {old.get('asof') or '—'} 的結果")
    out |= today
    if not today.get("today"):                                                                      # 沒有先跑快線（單獨呼叫時）
        out |= {k: v for k, v in fast(B, cfg, res, {"rc20": out}, log).items() if k in ("coverage", "today", "alerts")}
    au = res.setdefault("auto", {})
    ps = au.get("rc20_proposals") or ((prev or {}).get("auto") or {}).get("rc20_proposals") or []
    if why and out.get("h") and (force or why in ("第一次", "規格改變", "資料來源改變") or gate(old, B, "propose", PROPOSE)):
        ps = propose(out, ps)
        out["gates"] = {**(out.get("gates") or {}), "propose": str(pd.Timestamp(B.days[-1]).date())}
    au["rc20_proposals"] = ps
    return out


__all__ = ["LINES", "NINE", "expected", "fast", "gate", "run", "registry_rows", "due", "propose", "proposals_ok", "weight_step", "L"]
