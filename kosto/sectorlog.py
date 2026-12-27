"""v3.50.0 官方產業分類的逐日紀錄（sector_pit；兩份審查都要求）。

為什麼：同業比較的因子用「今天」的產業別回算過去，公司改類就等於偷看未來。官方網站只給現況，歷史買不到，只能從今天開始自己存。
怎麼存：第一天存整份對照表；之後每天一列，只寫變動（新上市、改類、消失）與整份對照表的雜湊。at() 可以還原任何一天「當時看到的」分類，check() 逐日核對雜湊。
只記錄，不影響任何因子。滿四季才重開無前視檢驗（docs/v3.50.0_protocol.md 第 6 節）。
"""
from __future__ import annotations

import hashlib
import json

import pandas as pd


def today() -> str:
    """看到這份分類的日子（台北），不是資料日：晚一天補跑時，不能假裝前一天就看到了。"""
    return str(pd.Timestamp.now(tz="Asia/Taipei").date())


def digest(m: dict) -> str:
    """整份對照表的 SHA-256（v3.51.0 起存完整 64 碼；以前的紀錄只有前 16 碼，check() 兩種都認）。"""
    return hashlib.sha256(json.dumps(m, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def at(log: list | None, day=None) -> dict | None:
    """day 當天（含）以前最後一列還原出來的 {代號: 產業}；比第一列還早＝不知道，回傳 None，不拿後來的分類頂替。"""
    d = "9999" if day is None else str(pd.Timestamp(day).date())
    m = None
    for r in log or []:
        if r["date"] > d:
            break
        if "full" in r:
            m = dict(r["full"])
        elif m is not None:
            m.update(r.get("set") or {})
            for t in r.get("gone") or []:
                m.pop(t, None)
    return m


def skipped(log: list | None, day) -> str:
    """這一天為什麼不會寫進紀錄；空字串＝會寫。"""
    d = str(pd.Timestamp(day).date())
    return "" if not log or d > log[-1]["date"] else f"{d} 已經記過了" if d == log[-1]["date"] else f"{d} 比最後一筆 {log[-1]['date']} 還早，不回頭改寫"


def update(log: list | None, tickers, sectors, day) -> list[dict]:
    """接上今天這一列。同一天或更早的日期不改寫（第一次看到的才算數）；略過的原因見 skipped()。"""
    log = list(log or [])
    d = str(pd.Timestamp(day).date())
    if log and d <= log[-1]["date"]:
        return log
    now = {str(t): str(s or "") for t, s in zip(tickers, sectors)}
    old = at(log)
    if old is None:
        return [*log, {"date": d, "n": len(now), "sha": digest(now), "full": now}]
    r: dict = {"date": d, "n": len(now), "sha": digest(now)}
    ch, gone = {t: s for t, s in now.items() if old.get(t) != s}, sorted(set(old) - set(now))
    return [*log, {**r, **({"set": ch} if ch else {}), **({"gone": gone} if gone else {})}]


def check(log: list | None) -> list[str]:
    """逐日還原、核對雜湊與日期次序；回傳有問題的日期。"""
    bad, m, last = [], None, ""
    for r in log or []:
        m = dict(r["full"]) if "full" in r else {**(m or {}), **(r.get("set") or {})}
        for t in r.get("gone") or []:
            m.pop(t, None)
        if r["date"] <= last or digest(m)[:max(len(str(r["sha"])), 16)] != r["sha"] or len(m) != r["n"]:
            bad.append(r["date"])
        last = r["date"]
    return bad


def summary(log: list | None) -> dict:
    log = log or []
    if not log:
        return {"days": 0, "text": "還沒開始"}
    moved = sum(len([t for t in (r.get("set") or {})]) for r in log[1:])
    return {"days": len(log), "first": log[0]["date"], "last": log[-1]["date"], "moved": moved, "bad": check(log), "text": f"{log[0]['date']} 起 {len(log)} 天，{moved} 次改類或新上市"}
