"""正式前瞻的封存資格（v3.51.0，RC17 P0-A）。正式名單、影子線、B1b、B1c、封存鏈共用這一個判斷，不各寫各的。

3.50.0 以前只檢查「資料定版、台北 23:00 以後」，沒有截止：隔天上午 10 點才補寫的名單，也會被記成正式封存。
名單要能當成證據，必須在「下一次可以成交」以前就已經存在。三個條件缺一不可：
  1. 資料已定版
  2. 到了資料日的台北 23:00
  3. 還沒到截止：下一個交易日 08:30。台股開盤集合競價從 08:30 開始收單、09:00 撮合；剛好 08:30 就算過了
錯過的名單照樣留著，但標成「只供回顧」，之後也不會變成正式。

每一筆正式封存另外記下：市場、封存時間、下一次可成交時間、截止時間、名單與權重的雜湊、模型版本、資料包時間。
以前的紀錄不改寫。沒有封存時間的舊紀錄，只有封存鏈（kosto.loop）能證明時間的才算有證明；其餘仍可看，但不能當成放行部位的依據。"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

from .sessions import next_open

TZ = "Asia/Taipei"
OPEN_HOUR = 23                                                       # 資料日幾點以後才可能定版
CUT = "08:30"                                                        # 下一個交易日幾點截止（開盤集合競價開始收單）
EXEC = "09:00"                                                       # 下一次可以成交
PROVEN = ("封存時間早於開盤", "封存鏈可以證明")


def _tz(t) -> pd.Timestamp:
    t = pd.Timestamp(t) if t is not None else pd.Timestamp.now(tz=TZ)
    return t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)


def window(day: str) -> dict:
    """資料日 day 的名單，幾點到幾點之間封存才算數、哪一刻可以成交。"""
    x = str(next_open(day).date())
    return {"from": pd.Timestamp(f"{day} {OPEN_HOUR:02d}:00", tz=TZ), "cut": pd.Timestamp(f"{x} {CUT}", tz=TZ), "exec": pd.Timestamp(f"{x} {EXEC}", tz=TZ)}


def qualify(day: str, final: bool, now=None) -> dict:
    """現在寫下的名單是什麼身分：state＝sealed（正式）、preview（還沒到 23:00 或資料沒定版，之後會再寫一次）、late（過了截止，只供回顧）。"""
    t, w = _tz(now), window(str(day))
    if t >= w["cut"]:
        return {"state": "late", "ok": False, "at": t, **w, "why": f"{t:%m/%d %H:%M} 才寫下，已過 {w['cut']:%m/%d %H:%M} 截止（{w['exec']:%m/%d %H:%M} 就能成交），只供回顧"}
    if t < w["from"]:
        return {"state": "preview", "ok": False, "at": t, **w, "why": f"還沒到 {w['from']:%m/%d %H:%M}，是收盤預覽"}
    if not final:
        return {"state": "preview", "ok": False, "at": t, **w, "why": "資料還沒定版"}
    return {"state": "sealed", "ok": True, "at": t, **w, "why": ""}


def digest(e: dict) -> str:
    """名單與權重的指紋：日期、期間、持有天數、代號（依名次）、權重；有整個投資組合的連它一起。"""
    k = {"date": str(e.get("date")), "h": e.get("h"), "days": int(e.get("days") or 0), "picks": list(e.get("picks") or []), "w": [round(float(x), 9) for x in e.get("w") or []]}
    if e.get("acct"):                                                                                   # v3.55.0：連股票比例、0050、現金、目標股數、費率一起封存；以前的紀錄沒有這一欄，指紋不變
        k["acct"] = e["acct"]
    if e.get("spec"):                                                                                   # v3.58.0：規格指紋一起封；以前沒有這一欄的紀錄，雜湊照舊
        k["spec"] = e["spec"]
    return hashlib.sha256(json.dumps(k, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def stamp(e: dict, q: dict, meta: dict | None = None) -> dict:
    """正式封存要記的欄位。meta＝研究結果的 meta（資料包建立時間）。"""
    from . import __version__
    iso = lambda t: t.isoformat(timespec="seconds")                                                       # noqa: E731
    return {"sealed": True, "mkt": "TW", "at": iso(q["at"]), "exec": iso(q["exec"]), "cut": iso(q["cut"]), "ver": __version__, "data": str((meta or {}).get("built") or ""), "hash": digest(e)}


def mark_new(prev: list | None, new: list | None, final: bool, now=None) -> list:
    """每天一筆的旁支日誌（綜合評分、決策層、R2′）共用：這一次新加的每一筆記下寫入時間與身分（sealed、preview、late）；舊紀錄不動、不補時間。
    已經可以成交了才重跑的，不換掉開盤前寫好的那一筆。結算時標成 late 的不算前瞻。"""
    had, out = {id(x) for x in prev or []}, []
    key = lambda x: (str(x.get("date")), x.get("h"), x.get("policy"))                                      # noqa: E731
    here = {id(x) for x in new or []}
    lost = {key(x): x for x in prev or [] if id(x) not in here and x.get("seal") != "late"}
    for e in new or []:
        if id(e) in had or not e.get("date"):
            out.append(e)
            continue
        q = qualify(str(e["date"]), final, now)
        out.append(lost[key(e)] if q["state"] == "late" and key(e) in lost else {**e, "at": q["at"].isoformat(timespec="seconds"), "seal": q["state"]})
    return out


def proof(e: dict, chain_day: dict | None = None) -> dict:
    """這一筆能不能證明在可成交以前就存在。chain_day＝封存鏈裡同一天的正式封存（kosto.loop.official_map 的值）。
    回傳 {ok, kind, why, at}。以前的紀錄沒有封存時間，不猜。"""
    d, w = str(e.get("date")), window(str(e.get("date")))
    if e.get("late"):
        return {"ok": False, "kind": "過了截止", "why": str(e["late"]), "at": e.get("at")}
    if not e.get("sealed"):
        return {"ok": False, "kind": "收盤預覽", "why": "沒有正式封存", "at": e.get("at")}
    if e.get("at"):
        t = _tz(e["at"])
        if t >= w["cut"]:
            return {"ok": False, "kind": "過了截止", "why": f"{t:%m/%d %H:%M} 才封存，{w['cut']:%m/%d %H:%M} 截止", "at": e["at"]}
        if t < w["from"]:
            return {"ok": False, "kind": "時間不對", "why": f"封存時間 {t:%m/%d %H:%M} 早於資料定版", "at": e["at"]}
        if e.get("hash") and e["hash"] != digest(e):
            return {"ok": False, "kind": "內容被改過", "why": "名單或權重和當時的雜湊不符", "at": e["at"]}
        return {"ok": True, "kind": PROVEN[0], "why": "", "at": e["at"]}
    p = (chain_day or {}).get("payload") or {}
    t0 = (p.get("ts") or {}).get("sealed")
    ln = (p.get("lines") or {}).get(f"B0-{e.get('h')}") or {}
    if t0 and p.get("data_asof") == d and list(ln.get("tickers") or []) == list(e.get("picks") or []) and w["from"] <= _tz(t0) < w["cut"]:
        return {"ok": True, "kind": PROVEN[1], "why": "", "at": t0}
    return {"ok": False, "kind": "沒有封存時間", "why": "3.50.0 以前的紀錄沒有存時間，不能證明早於開盤", "at": None}


def formal(log: list | None, chain: list | None = None) -> list:
    """可以當成放行依據的名單：有封存、而且時間可以證明。"""
    from .loop import official_map
    off = official_map(chain)
    return [e for e in log or [] if proof(e, off.get(str(e.get("date"))))["ok"]]


def audit(auto: dict | None) -> pd.DataFrame:
    """所有線的逐筆封存稽核（seal_audit.csv）：什麼時候寫的、什麼時候可以成交、差多久、算不算數、為什麼。"""
    from .loop import official_map
    a = auto or {}
    off = official_map(a.get("seals"))
    logs = [("B0", a.get("picks_log")), ("B1b", (a.get("b1b") or {}).get("log")), ("B1c", (a.get("b1c") or {}).get("log"))]
    logs += [(k, log) for k, hs in (a.get("lines") or {}).items() if isinstance(hs, dict) for log in hs.values() if isinstance(log, list)]
    rows = []
    for ln, log in logs:
        for e in log or []:
            p, w = proof(e, off.get(str(e.get("date"))) if ln == "B0" else None), window(str(e.get("date")))
            t = _tz(p["at"]) if p["at"] else None
            rows.append({"線": ln, "名單日": str(e.get("date")), "期間": e.get("h"), "檔數": len(e.get("picks") or []), "標記正式": bool(e.get("sealed")), "封存時間": t.isoformat(timespec="seconds") if t is not None else "",
                         "可成交時間": w["exec"].isoformat(timespec="seconds"), "截止": w["cut"].isoformat(timespec="seconds"), "距截止（分）": round((w["cut"] - t).total_seconds() / 60) if t is not None else None,
                         "可當證據": p["ok"], "類別": p["kind"], "原因": p["why"], "版本": e.get("ver", ""), "雜湊": str(e.get("hash", ""))[:16]})
    return pd.DataFrame(rows)


def seal_need(chain: list | None, now=None) -> str:
    """現在正在哪一個交易日的封存時段、而那一天還沒有正式封存：回傳日期；沒有缺就回空字串。App 用它決定要不要請 GitHub 補跑。"""
    from . import sessions as SS
    from .loop import official_map
    t = _tz(now)
    d = str(SS.last_open(pd.Timestamp(t.date()) - pd.Timedelta(days=0 if t.hour >= OPEN_HOUR else 1)).date())
    w = window(d)
    if not (w["from"] <= t < w["cut"] - pd.Timedelta(minutes=40)):
        return ""
    return "" if (official_map(chain).get(d) or {}).get("role") == "official" else d


def seal_status(res: dict) -> dict:
    """給排程檢查與畫面用：最近一次正式封存是哪一個交易日、最新名單封存了沒有。只有「資料完整」的才算 official。"""
    from .loop import official_map
    a = res.get("auto") or {}
    off = [d for d, e in official_map(a.get("seals")).items() if e.get("role") == "official"]
    d = str((res.get("protocol") or {}).get("last_date") or "")
    last = [e for e in a.get("picks_log") or [] if str(e.get("date")) == d]
    return {"official": max(off, default=""), "list": d, "list_sealed": bool(last) and all(bool(e.get("sealed")) for e in last), "list_at": max((str(e.get("at") or "") for e in last), default="")}


def tally(auto: dict | None) -> dict:
    """{線: {期間: {類別: 份數}}}，畫面用。"""
    t = audit(auto)
    if t.empty:
        return {}
    return {ln: {h: {k: int(v) for k, v in q["類別"].value_counts().items()} for h, q in g.groupby("期間")} for ln, g in t.groupby("線")}
