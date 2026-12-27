#!/usr/bin/env python3
"""真實前瞻紀錄的獨立重算（不匯入 kosto）：輸入 App「驗證報告下載」的 validation_report.xlsx 與公開的 0050 開高低收，重算同期 0050、費後超額、名次有沒有資訊。
    python verification/real_evidence.py validation_report.xlsx [docs/v3497/real/0050_twse_2026-11_12.csv] [輸出.json]
檢查順序
 1. 報告裡的「同期 0050」能不能用公開價重現（收盤對收盤，3.49.6 以前的口徑）。
 2. 改成和名單同樣的「隔天開盤 → 第 H＋1 天開盤」，超額差多少。
 3. 名次權重（1.5→0.5）、扣來回 0.671% 之後的超額；日期區塊自助法 90% 區間；不重疊份數。
 4. 名次有沒有資訊：同一份名單內，第 1～8 席的超額與名次的關係（以日期為單位）。
只需要 pandas、numpy、openpyxl。"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

COST = 2 * (0.001425 * 0.6 + 0.001) + 0.003
H = {"short": 5, "mid": 20, "long": 60}


def ci(x, block, boot=4000, seed=7):
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * block or n < 8:
        return [None, None]
    r = np.random.default_rng(seed)
    s = r.integers(0, n, (boot, int(np.ceil(n / block))))
    ix = ((s[:, :, None] + np.arange(block)) % n).reshape(boot, -1)[:, :n]
    return [round(float(v), 5) for v in np.quantile(x[ix].mean(1), [.05, .95])]


def main(book, px=None):
    root = Path(__file__).resolve().parents[1]
    p = pd.read_csv(px or root / "docs" / "v3497" / "real" / "0050_twse_2026-11_12.csv", parse_dates=["date"])
    f = pd.read_excel(book, sheet_name="前瞻明細")
    d = pd.read_excel(book, sheet_name="上線以來明細", dtype={"ticker": str})
    f["date"], d["date"] = pd.to_datetime(f["date"]), pd.to_datetime(d["date"])
    first = pd.Timestamp("2026-10-30")                                          # 證交所 11/02 漲跌 −0.85 → 10/30 收盤 104.95
    days = pd.DatetimeIndex([first, *p["date"]])
    op, cl = np.r_[np.nan, p["open"]], np.r_[104.95, p["close"]]
    out = {"cost": COST, "public_days": [str(days[0].date()), str(days[-1].date())], "h": {}}
    rows = []
    for r in f.itertuples():
        if r.date not in days or not r.matured:
            continue
        t, h = days.get_loc(r.date), H[r.h]
        if t + h + 1 >= len(days):
            continue
        picks = str(r.picks).split()
        x = d[(d["date"] == r.date) & (d["h"] == r.h)].set_index("ticker")["ret"].reindex(picks)
        w = np.linspace(1.5, .5, len(picks))
        w = w / w.sum()
        rows.append({"date": r.date, "h": r.h, "ret": r.ret, "bench_report": r.bench, "cc": cl[t + h] / cl[t] - 1, "oo": op[t + h + 1] / op[t + 1] - 1, "eq": x.mean(), "rank": float((x * w).sum()) if x.notna().all() else np.nan,
                     "slope": float(np.polyfit(np.arange(1, len(picks) + 1), x, 1)[0]) if x.notna().all() else np.nan, "top4_minus_bot4": float(x.iloc[:4].mean() - x.iloc[4:].mean()) if len(x) == 8 else np.nan})
    z = pd.DataFrame(rows)
    out["reproduced"] = {"n": len(z), "max_abs_diff_bench_close_to_close": float((z["bench_report"] - z["cc"]).abs().max()), "max_abs_diff_equal_weight_ret": float((z["ret"] - z["eq"]).abs().max())}
    for h, g in z.groupby("h"):
        g = g.sort_values("date")
        net = g["rank"] - COST - g["oo"]
        idx = [days.get_loc(x) for x in g["date"]]
        ind, last = [], -10 ** 9
        for i, v in zip(idx, net):
            if i >= last + H[h] + 1:
                ind.append(v)
                last = i
        out["h"][h] = {"lists": len(g), "from": str(g["date"].min().date()), "to": str(g["date"].max().date()), "abs_ret_equal": float(g["ret"].mean()), "bench_close_to_close": float(g["cc"].mean()), "bench_open_to_open": float(g["oo"].mean()),
                       "excess_as_reported": float((g["ret"] - g["cc"]).mean()), "excess_aligned": float((g["ret"] - g["oo"]).mean()), "excess_rank_weighted_net": float(net.mean()), "ci90": ci(net, H[h]),
                       "win_reported": float((g["ret"] > g["cc"]).mean()), "win_net": float((net > 0).mean()), "independent": len(ind), "independent_mean": float(np.mean(ind)) if ind else None,
                       "seat_slope_per_rank": float(g["slope"].mean()), "seat_slope_ci90": ci(g["slope"].dropna(), H[h]), "top4_minus_bottom4": float(g["top4_minus_bot4"].mean()), "top4_ci90": ci(g["top4_minus_bot4"].dropna(), H[h])}
    return out


if __name__ == "__main__":
    r = main(*sys.argv[1:3])
    s = json.dumps(r, ensure_ascii=False, indent=1)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(s, encoding="utf-8")
    print(s)
