#!/usr/bin/env python3
"""v3.51.0：用使用者真實的封存名單（docs/v3498/real/）重算 RC17 第 4 節的每一個數字，看兩邊是不是各自算出同樣的結果。
    python verification/real_lists.py        # 印出對照；寫 docs/v3510/real/lists_review.csv、seal_audit_real.csv
這批名單沒有封存時間，所以只能回顧，**一份都不能拿來放行**（sealtime 的規則）。起點位移與拿掉一份只當敏感度，不能挑。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC, OUT = ROOT / "docs" / "v3498" / "real", ROOT / "docs" / "v3510" / "real"
ETF = .00371                                                          # 0050 來回成本（專案假設）
RC17 = {("short", "等權"): -.887, ("short", "半斜率"): -.951, ("short", "現行"): -1.015, ("mid", "等權"): -2.344, ("mid", "半斜率"): -2.425, ("mid", "現行"): -2.506}
SHIFT = [-2.012, -1.912, .270, -.029, -1.870, .006]


def main() -> int:
    n = pd.read_csv(SRC / "lists.csv", encoding="utf-8-sig")
    s = pd.read_csv(SRC / "seats.csv", dtype={"ticker": str}, encoding="utf-8-sig")
    p = pd.read_csv(ROOT / "docs" / "v3497" / "real" / "0050_twse_2026-11_12.csv", parse_dates=["date"])
    days = pd.DatetimeIndex(sorted({pd.Timestamp("2026-10-30"), *p["date"]}))
    g = n[n["comparable"].astype(bool)].copy()
    rows, bad = [], 0

    def put(k, h, v, want=None, unit="個百分點"):
        nonlocal bad
        ok = want is None or abs(v - want) < (.006 if unit == "%" else .0015)
        bad += not ok
        rows.append({"項目": k, "期間": {"short": "短線", "mid": "中線", "": ""}.get(h, h), "這裡算出": round(v, 3), "RC17 寫": "" if want is None else want, "單位": unit, "一致": "是" if ok else "否"})
    for h in ("short", "mid"):
        x = g[g["h"] == h].sort_values("date")
        for w, c in (("等權", "net_eq"), ("半斜率", "net_half"), ("現行", "net_full")):
            put(f"平均費後贏 0050：{w}", h, 100 * float((x[c] - (x["bench_open_to_open"] - ETF)).mean()), RC17[(h, w)])
        e = 100 * (x["net_full"] - (x["bench_open_to_open"] - ETF)).to_numpy(float)
        loo = (e.sum() - e) / (len(e) - 1)
        lo, hi = {"short": (-1.254, -.703), "mid": (-3.309, -1.819)}[h]
        put("每次拿掉一份：最低", h, float(loo.min()), lo)
        put("每次拿掉一份：最高", h, float(loo.max()), hi)
        t = [days.get_loc(pd.Timestamp(d)) for d in x["date"]]
        H = int(x["days"].iloc[0])
        for k in range(6 if h == "short" else 1):
            pick, last = [], -10**9
            for i in range(k, len(t)):
                if t[i] - last >= H + 1:
                    pick.append(i)
                    last = t[i]
            put(f"不重疊、從第 {k + 1} 份開始（{len(pick)} 份）", h, float(e[pick].mean()), SHIFT[k] if h == "short" else -10.629)
    a = {h: s[s["h"] == h].groupby("date")["ticker"].apply(set) for h in ("short", "mid")}
    put("短線與中線同一天的名單重疊", "", 100 * float(np.mean([len(a["short"][d] & a["mid"][d]) / 8 for d in a["short"].index.intersection(a["mid"].index)])), 82.58, "%")
    for h, want in (("short", 44.61), ("mid", 43.24)):
        q = s[(s["h"] == h) & s["in_formal"].astype(bool)]
        put("最占資金的三檔合計（名次權重，每份名單等權平均）", h, 100 * float((q.groupby("ticker")["w_current"].sum() / q["date"].nunique()).nlargest(3).sum()), want, "%")
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "lists_review.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([{"名單日": r.date, "期間": r.h, "當時標成可比": bool(r.comparable), "類別": "沒有封存時間", "可當放行依據": "否"} for r in n.itertuples()]).to_csv(OUT / "seal_audit_real.csv", index=False, encoding="utf-8-sig")
    for r in rows:
        print(f"{r['一致']}　{r['期間']:<3}{r['項目']}：{r['這裡算出']:+.3f}｜RC17 {r['RC17 寫']}{r['單位'] if r['單位'] == '%' else ''}")
    print(f"{len(rows)} 個數字，{len(rows) - bad} 個一致；可當放行依據 0 份（{len(n)} 份都沒有封存時間）")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
