#!/usr/bin/env python3
"""v3.50.0 更正（RC16 P0-06）：進場日＝交易日曆裡「第一個嚴格晚於名單日的交易日」。以前用的 0050 日線從 11/02 開始，10/30 的名單被對到 11/03；日曆蓋不到、或中間缺交易日，現在直接報錯。
v3.49.9 自查：「照名單實際操作」以前是扣成本前的數字。用真實名單的日期（docs/v3498/real/lists.csv）與 kosto.seatbook 的成本，算出光是買賣成本會讓淨值少多少。
    python verification/cost_drag.py  → docs/v3500/real/cost_drag.json
在手批次等權（和 kosto.livecheck.tranche_nav 相同）；股價假設不動，所以是純成本；交易日用隨附的 0050 日線。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto.seatbook import COST_BUY, COST_SELL  # noqa: E402

GROSS = {"short": -.150, "mid": -.159, "long": -.114}                   # 使用者 App 驗證報告（資料到 2026-12-18）「照名單實際操作」（扣成本前、等權）；同期 0050 −14.2%
BENCH = -.142


def entry_day(days: pd.DatetimeIndex, d) -> int:
    """名單日之後第一個交易日的位置；名單日早於日曆起點＝不知道中間有沒有交易日 → 報錯。"""
    d = pd.Timestamp(d)
    if d < days[0]:
        raise ValueError(f"交易日曆從 {days[0]:%Y-%m-%d} 開始，蓋不到名單日 {d:%Y-%m-%d}")
    return int(days.searchsorted(d, side="right"))


def calendar(quoted, signals) -> pd.DatetimeIndex:
    """有報價的日子＋名單日（名單只在交易日產生），再逐日核對：不在裡面的平日必須是已知休市日，否則報錯。"""
    from kosto.daily_data import trading
    days = pd.DatetimeIndex(sorted(set(pd.to_datetime(list(quoted))) | set(pd.to_datetime(list(signals)))))
    hole = [d for d in pd.date_range(days[0], days[-1]).difference(days) if trading("TW", d)]
    if hole:
        raise ValueError("交易日曆缺：" + "、".join(f"{d:%Y-%m-%d}" for d in hole))
    return days


def drag(dates: list[str], days: pd.DatetimeIndex, H: int) -> float:
    r, n = np.zeros(len(days)), np.zeros(len(days))
    for d in dates:
        e = entry_day(days, d)
        x = e + H
        if e >= len(days):
            continue
        z = min(x, len(days) - 1)
        n[e: z + 1] += 1
        r[e] -= COST_BUY
        if x < len(days):
            r[x] -= COST_SELL
    return float(np.prod(1 + np.divide(r, n, out=np.zeros_like(r), where=n > 0)) - 1)


def main() -> dict:
    t = pd.read_csv(ROOT / "docs" / "v3498" / "real" / "lists.csv", encoding="utf-8-sig")
    f = next(ROOT.glob("docs/**/0050*.csv"))
    b = pd.read_csv(f, encoding="utf-8-sig")
    days = calendar([d for d in b[b.columns[0]] if str(d) <= "2026-12-18"], t["date"].astype(str).unique())
    out = {}
    for h, H in (("short", 5), ("mid", 20), ("long", 60)):
        d = sorted(t.loc[t["h"] == h, "date"].astype(str))
        k = drag(d, days, H)
        out[h] = {"lists": len(d), "drag": round(k, 4), "gross": GROSS[h], "net_est": round((1 + GROSS[h]) * (1 + k) - 1, 4), "bench": BENCH, "diff": round((1 + GROSS[h]) * (1 + k) - 1 - BENCH, 4)}
    return out


if __name__ == "__main__":
    r = main()
    p = ROOT / "docs" / "v3500" / "real"
    p.mkdir(parents=True, exist_ok=True)
    (p / "cost_drag.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in r.items():
        print(k, v)
