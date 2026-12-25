#!/usr/bin/env python3
"""v3.49.8 真實前瞻紀錄重算第二版（不匯入 kosto 的交易程式，只有停用線規則引用 kosto.verdicts）。
    python verification/real_evidence2.py validation_report.xlsx [輸出資料夾]        預設輸出 docs/v3498/real/

和第一版（real_evidence.py，保留）相比，補上 RC15 第 5、14 頁與 3.49.8 規格要的東西：
 1. 分母分清楚：報告列為到期 → 公開 0050 兩端價都有、八席都有 → 完整可比；其餘列出排除原因。
 2. 同一批名單的三種斜率（等權、半斜率、現行），配對差與日期區塊 90% 區間；0050 不扣成本與兩邊都扣成本各算一次。
 3. 缺了哪幾天沒有名單。
 4. 逐席明細（seats.csv）與逐份名單（lists.csv），別人可以自己重算，不必相信摘要。
 5. 停用線與試行上限套在真實紀錄上，現在是什麼狀態。
逐席只有報酬、沒有開盤能不能成交的旗標 → 這份重算假設都買得到；3.49.8 之後的封存才有逐席成交狀態。
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from real_evidence import COST, H, ci  # noqa: E402

COST0 = 2 * (0.001425 * 0.6 + 0.0005) + 0.001


def weights(n, s):
    w = np.linspace(1 + .5 * s, 1 - .5 * s, n)
    return w / w.sum()


def main(book, outdir=None):
    out_dir = Path(outdir or ROOT / "docs" / "v3498" / "real")
    out_dir.mkdir(parents=True, exist_ok=True)
    p = pd.read_csv(ROOT / "docs" / "v3497" / "real" / "0050_twse_2026-11_12.csv", parse_dates=["date"])
    f, d = pd.read_excel(book, sheet_name="前瞻明細"), pd.read_excel(book, sheet_name="上線以來明細", dtype={"ticker": str})
    f["date"], d["date"] = pd.to_datetime(f["date"]), pd.to_datetime(d["date"])
    days = pd.DatetimeIndex([pd.Timestamp("2026-10-30"), *p["date"]])
    op = np.r_[np.nan, p["open"]]
    last_seen = f["date"].max()
    out = {"cost_stock": COST, "cost_0050": COST0, "public_days": [str(days[0].date()), str(days[-1].date())], "h": {}, "missing_signal_days": {}}
    lists, seats = [], []
    for r in f.itertuples():
        t = days.get_loc(r.date) if r.date in days else None
        h, picks = H[r.h], str(r.picks).split()
        x = d[(d["date"] == r.date) & (d["h"] == r.h)].set_index("ticker")["ret"].reindex(picks)
        why = "" if r.matured else "還沒到期"
        if r.matured and (t is None or t + h + 1 >= len(days)):
            why = "公開 0050 開盤價還沒有到期那一天"
        elif r.matured and x.isna().any():
            why = f"缺 {int(x.isna().sum())} 席"
        oo = op[t + h + 1] / op[t + 1] - 1 if t is not None and t + h + 1 < len(days) else np.nan
        row = {"date": str(r.date.date()), "h": r.h, "days": h, "seats": len(picks), "seats_found": int(x.notna().sum()), "matured_in_report": bool(r.matured), "comparable": not why, "why": why, "bench_open_to_open": oo}
        for nm, s in (("eq", 0.0), ("half", .5), ("full", 1.0)):
            row[f"net_{nm}"] = float((x.fillna(0) * weights(len(picks), s)).sum() - COST * (x.notna() * weights(len(picks), s)).sum()) if not why else np.nan
        lists.append(row)
        for k, tk in enumerate(picks):
            q = d[(d["date"] == r.date) & (d["h"] == r.h) & (d["ticker"] == tk)]
            seats.append({"date": row["date"], "h": r.h, "seat": k + 1, "ticker": tk, "ret_gross": float(q["ret"].iloc[0]) if len(q) else np.nan, "held": int(q["held"].iloc[0]) if len(q) else np.nan, "matured": bool(r.matured),
                          "in_formal": not why, "w_equal": round(float(weights(len(picks), 0)[k]), 6), "w_half": round(float(weights(len(picks), .5)[k]), 6), "w_current": round(float(weights(len(picks), 1)[k]), 6)})
    L, S = pd.DataFrame(lists), pd.DataFrame(seats)
    L.round(6).to_csv(out_dir / "lists.csv", index=False, encoding="utf-8-sig")
    S.round(6).to_csv(out_dir / "seats.csv", index=False, encoding="utf-8-sig")
    from kosto import verdicts as V
    for h in ("short", "mid", "long"):
        g = L[L["h"] == h].sort_values("date")
        have = set(g["date"])
        out["missing_signal_days"][h] = [str(x.date()) for x in days if x <= last_seen and str(x.date()) not in have]
        m = g[g["matured_in_report"]]
        z = g[g["comparable"]]
        o = {"listed": len(g), "matured_in_report": len(m), "comparable": len(z), "excluded": len(m) - len(z), "excluded_why": m.loc[~m["comparable"], "why"].value_counts().to_dict(), "win_denominator": len(z)}
        if len(z):
            b, idx = z["bench_open_to_open"].to_numpy(), [days.get_loc(pd.Timestamp(x)) for x in z["date"]]
            o["from"], o["to"], o["bench"] = z["date"].iloc[0], z["date"].iloc[-1], float(b.mean())
            o["tilts"] = {}
            for nm, zh in (("eq", "等權"), ("half", "半斜率"), ("full", "現行")):
                x = z[f"net_{nm}"].to_numpy()
                dd = x - z["net_eq"].to_numpy()
                o["tilts"][zh] = {"net_abs": float(x.mean()), "vs_0050_gross": float((x - b).mean()), "vs_0050_both_cost": float((x - (b - COST0)).mean()), "win_both_cost": float((x > b - COST0).mean()), "ci90_both_cost": ci(x - b + COST0, H[h]),
                                  "vs_equal": float(dd.mean()), "vs_equal_ci90": ci(dd, H[h]) if nm != "eq" else None}
            ind, last = [], -10 ** 9
            for i, v in zip(idx, z["net_full"].to_numpy() - b + COST0):
                if i >= last + H[h] + 1:
                    ind.append(float(v))
                    last = i
            k = V.kill(h, ind, H[h])
            c = V.pilot_cap(ind, H[h], h)
            o.update({"independent": len(ind), "independent_mean_both_cost": float(np.mean(ind)), "independent_values": [round(v, 5) for v in ind], "kill": k, "cap": {x: c[x] for x in ("cap", "zh")}, "posterior": c["posterior"]})
        out["h"][h] = o
    (out_dir / "real_evidence2.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


if __name__ == "__main__":
    print(json.dumps(main(*sys.argv[1:3]), ensure_ascii=False, indent=1))
