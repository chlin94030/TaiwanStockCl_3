"""獨立重算：只讀 docs/v3550/real/ 的 CSV（真實報告的每日淨值與名單），不匯入本專案任何程式。

  python verification/rc21_real.py [資料夾]
核對三件事：①任一天進場、抱 1～60 天的超額與勝率；②每一份名單的費後超額；③自己另外抽 5,000 次日子（不同亂數）的結論方向。
數字對不上就回傳 1。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

D = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs" / "v3550" / "real"
rd = lambda n, **k: pd.read_csv(D / f"{n}.csv", encoding="utf-8-sig", **k)      # noqa: E731


def main() -> int:
    nav = rd("每日淨值", parse_dates=["日期"]).set_index("日期")
    hz, sm, li, dr = rd("各持有天數"), rd("各模型費後績效比較"), rd("歷史選股明細", dtype={"股票代號": str}), rd("分層抽日表")
    b, bad = nav["0050"].to_numpy(), []
    for r in hz.itertuples():
        s, e, H = nav[f"{r.版本}|{r.期間}"].to_numpy(), nav[f"母池等權|{r.版本}|{r.期間}"].to_numpy(), r.持有交易日
        x, y, w = s[H:] / s[:-H], b[H:] / b[:-H], e[H:] / e[:-H]
        for got, want, nm in (((x - y).mean(), hz.at[r.Index, "平均超額"], "平均超額"), ((x > y).mean(), hz.at[r.Index, "贏 0050 比例"], "勝率"), ((x - w).mean(), hz.at[r.Index, "贏同母池等權"], "等權")):
            if abs(got - want) > 5e-5:
                bad.append((r.版本, r.期間, H, nm, got, want))
    h0 = {"short": 5, "mid": 20, "long": 60}
    for r in sm.itertuples():
        g = li[(li["版本"] == r.版本) & (li["期間"] == r.期間)].dropna(subset=["費後報酬", "同期 0050"])
        ex = (np.log1p(g["費後報酬"]) - np.log1p(g["同期 0050"])).mean() * 243 / h0[r.期間]
        if abs(ex - sm.at[r.Index, "年化超額（名單）"]) > 1e-3 or len(g) != sm.at[r.Index, "名單數"]:
            bad.append((r.版本, r.期間, "名單", ex, sm.at[r.Index, "年化超額（名單）"]))
    rng, cell, flip = np.random.default_rng(7), dr["cell"].to_numpy(), 0
    for r in sm.itertuples():
        s, H = nav[f"{r.版本}|{r.期間}"].to_numpy(), h0[r.期間]
        x = np.full(len(s), np.nan)
        x[: len(s) - H] = s[H:] / s[:-H] - b[H:] / b[:-H]
        m = np.zeros(5000)
        n = 0
        for c in np.unique(cell[cell >= 0]):
            v = x[(cell == c) & np.isfinite(x)]
            if len(v):
                k = max(1, len(v) // 2)
                m += len(v) * v[np.argsort(rng.random((5000, len(v))), axis=1)[:, :k]].mean(1)
                n += len(v)
        p, q = float((m / n > 0).mean()), sm.at[r.Index, "5000 次抽日贏的比例"]
        flip += (p > .5) != (q > .5)
        if abs(p - q) > .12:
            bad.append((r.版本, r.期間, "抽日", p, q))
    print(f"逐日 {len(nav)} 天、{len(sm)} 條線、{len(li)} 份名單；持有天數 {len(hz)} 組全部重算；抽日結論相反的 {flip} 條；對不上 {len(bad)} 項")
    for x in bad[:10]:
        print("  ", x)
    print("年化（重算）：" + "、".join(f"{r.版本} {r.期間} {nav[f'{r.版本}|{r.期間}'].iloc[-1] ** (243 / len(nav)) - 1:.0%}" for r in sm.itertuples() if r.版本 == "v1.9") + f"；0050 {b[-1] ** (243 / len(nav)) - 1:.0%}")
    return 1 if bad or flip else 0


if __name__ == "__main__":
    raise SystemExit(main())
