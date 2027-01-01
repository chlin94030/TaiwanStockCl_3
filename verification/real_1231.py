#!/usr/bin/env python3
"""3.57.0：用使用者 2026-12-31 匯出的驗效報告，回答他自己的觀察（docs/v3570/real/，原檔照抄，沒有改任何一格）。
    python verification/real_1231.py [輸出.csv]
不讀 App 的程式：名單有多像、集中在哪、航運有沒有比較強、短線追漲有沒有用、長線看趨勢或拉回、營收與 EPS。
名單彼此重疊，席次不是獨立樣本；這裡只描述已經發生的事，不拿來改權重。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(__file__).resolve().parents[1] / "docs" / "v3570" / "real"
W = np.array([1.5 - k / 7 for k in range(8)])                          # 名次加權：第一名 1.5、第八名 0.5
W = W / W.sum()
ZH = {"short": "短線", "mid": "中線", "long": "長線"}
rd = lambda n, **k: pd.read_csv(D / f"{n}.csv", encoding="utf-8-sig", **k)             # noqa: E731


def main(out: str | None = None) -> pd.DataFrame:
    rows: list[tuple] = []
    add = lambda q, k, v, n="": rows.append((q, k, v, n))                                  # noqa: E731
    d = rd("前瞻明細")
    d["P"] = d["picks"].str.split()
    p = d.pivot(index="date", columns="h", values="P")
    for a, b in (("short", "mid"), ("mid", "long"), ("short", "long")):
        ov = [len(set(x) & set(y)) for x, y in zip(p[a], p[b])]
        add("三份名單有多像", f"{ZH[a]}和{ZH[b]}平均相同檔數（滿分 8）", round(float(np.mean(ov)), 2), f"{len(ov)} 個名單日；最後一天 {ov[-1]} 檔")
    sec = rd("seat_ledger", dtype={"ticker": str}).drop_duplicates("ticker").set_index("ticker")["sector"].to_dict()
    last = d[d["date"] == d["date"].max()]
    for r in last.itertuples():
        c = pd.Series(W, index=[sec.get(t, "?") for t in r.P]).groupby(level=0).sum()
        add("集中在哪", f"{ZH[r.h]} {r.date} 最大產業", c.idxmax(), f"占資金 {c.max():.1%}")
    s = rd("前瞻逐席", dtype={"ticker": str})
    s["ship"] = s["ticker"].map(sec).eq("航運業")
    m = s[s["comparable"].astype(bool) & s["excess"].notna() & s["matured"].astype(bool)]
    for (h, ship), g in m.groupby(["h", "ship"]):
        add("航運有沒有比較強", f"{ZH[h]}　{'航運' if ship else '其他產業'}：扣成本後比 0050（百分點）", round(100 * g["excess_net_net"].mean(), 2), f"{len(g)} 席，贏的比例 {(g['excess'] > 0).mean():.0%}")
    f = rd("因子健康").set_index(["期間", "factor"])
    for q, h, names in (("短線該不該追漲", "短線", ("t_mom20", "t_ma_align", "t_limitup20", "t_vol_surge", "t_kd", "t_max20", "k_calm", "t_rev5", "f_garp", "f_rev_surprise")),
                        ("長線看趨勢或拉回", "長線", ("t_high252", "t_mom120x20", "t_rs120", "t_rev5", "f_pe_self")), ("看不看營收與 EPS", "中線", ("f_rev_surprise", "f_rev_accel", "f_rev_high", "f_garp", "f_eps_yoy", "f_eps_rev"))):
        for n in names:
            if (h, n) in f.index:
                r = f.loc[(h, n)]
                add(q, f"{h}　{r['中文']}", round(float(r["t_all"]), 1), "長期 t 值；絕對值 2 以上才算數，負的代表這樣選會輸")
    x = pd.DataFrame(rows, columns=["問題", "項目", "數字", "說明"])
    if out:
        x.to_csv(out, index=False, encoding="utf-8-sig")
    return x


if __name__ == "__main__":
    pd.set_option("display.width", 200, "display.max_colwidth", 60, "display.max_rows", 200)
    print(main(sys.argv[1] if len(sys.argv) > 1 else None).to_string(index=False))
