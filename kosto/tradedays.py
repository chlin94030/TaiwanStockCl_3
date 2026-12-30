"""v3.55.0（RC21 P0-2）獨立的交易日曆：檢查一段歷史「有沒有整段不見」。不能拿資料自己的日期當標準，整年消失也看不出來。

exact   2019-01-08～2026-12-24：使用者真實報告裡的交易日（kosto/data/twse_days.json），逐日比對
rule    其他期間：沒有逐日清單，用兩條寬鬆規則——任何一段空白超過 14 個日曆日、或平日的出席率低於 90%，就算缺
重複日期、日期倒退一律不合格。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import pandas as pd

GAP, RATE = 14, .90


@lru_cache(maxsize=1)
def official() -> pd.DatetimeIndex:
    d = json.loads((Path(__file__).parent / "data" / "twse_days.json").read_text(encoding="utf-8"))
    wk = pd.bdate_range(d["from"], d["to"]).difference(pd.DatetimeIndex(d["休市的平日"]))
    return wk.union(pd.DatetimeIndex(d["補班補市的週末"]))


def check(days, start, end, exact: bool = True) -> dict:
    """days＝資料裡的日期；檢查 [start, end)。exact=False（合成資料，日曆是編的）只用規則。回傳 {complete, basis, expected, have, missing, why}。"""
    d = pd.DatetimeIndex(pd.to_datetime(days))
    a, b = pd.Timestamp(start), pd.Timestamp(end)
    if d.has_duplicates or not d.is_monotonic_increasing:
        return {"complete": False, "basis": "order", "expected": None, "have": len(d), "missing": [], "why": "日期重複或倒退"}
    x, off = d[(d >= a) & (d < b)], official()
    if not len(x):
        return {"complete": False, "basis": "none", "expected": None, "have": 0, "missing": [], "why": "這一段完全沒有資料"}
    out = {"complete": True, "basis": "exact", "expected": 0, "have": len(x), "missing": [], "why": ""}
    if not exact:
        off = pd.DatetimeIndex([b + pd.Timedelta(days=1)])                                  # 沒有可信的日曆：整段走規則
    lo, hi = max(a, off[0]), min(b, off[-1] + pd.Timedelta(days=1))
    if lo < hi:
        need = off[(off >= lo) & (off < hi)]
        miss = need.difference(x)
        out |= {"expected": len(need), "missing": [str(m.date()) for m in miss]}
        if len(miss):
            out |= {"complete": False, "why": f"缺 {len(miss)} 個交易日，第一個 {miss[0].date()}"}
    rest = [(a, min(b, off[0])), (max(a, off[-1] + pd.Timedelta(days=1)), b)]
    for p, q in rest:
        if p >= q:
            continue
        y = d[(d >= p) & (d < q)]
        wk = pd.bdate_range(p, q - pd.Timedelta(days=1))
        if not len(wk):
            continue
        out["basis"] = "rule" if lo >= hi else "exact＋rule"
        out["expected"] += int(round(len(wk) * .945))
        pts = [p - pd.Timedelta(days=1), *y, q]
        gap = max((v - u).days for u, v in zip(pts, pts[1:]))
        if gap > GAP or (len(wk) >= 20 and len(y) < RATE * len(wk)):
            out |= {"complete": False, "why": f"{p.date()}～{q.date()} 最長空白 {gap} 天、平日出席率 {len(y) / len(wk):.0%}"}
    return out
