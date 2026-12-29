"""五個面向 27 個比較用的檢定，在「真的沒有差別」的時候會不會太容易說有（RC18 第 6.3、8.1 節）。
    python verification/facet_calibration.py [組數]        → docs/v3530/facet_calibration.csv
比較三種作法：名目 t（照重疊打折，3.52.0）、百分位區塊拔靴、低頻餘弦＋t 分布（3.53.0 採用）。假資料的真值是 0，持有期重疊 1、4、12 期，常態與厚尾。"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto.stats import t_two_sided  # noqa: E402


def main(R: int = 40000) -> int:
    rng, rows = np.random.default_rng(20261229), []
    tq = {}
    for T in (391, 150):
        for ov in (1, 4, 12):
            for nm, draw in (("常態", lambda s: rng.standard_normal(s)), ("厚尾 t4", lambda s: rng.standard_t(4, s))):
                X = draw((T + ov - 1, R))
                c = np.cumsum(np.vstack([np.zeros((1, R)), X]), 0)
                Y = c[ov:] - c[:-ov]
                m, sd = Y.mean(0), Y.std(0, ddof=1)
                nu = max(4, min(int(.4 * T ** (2 / 3)), int(T / (2 * ov))))
                L = np.sqrt(2) * np.cos(np.pi * np.outer(np.arange(1, nu + 1), (np.arange(T) + .5) / T)) @ (Y - m) / np.sqrt(T)
                te = np.abs(m) / np.sqrt((L ** 2).mean(0) / T)
                crit = {}
                for a in (.05, .05 / 27):
                    if (a, nu) not in tq:
                        lo, hi = 0.0, 200.0
                        for _ in range(80):
                            mid = (lo + hi) / 2
                            lo, hi = (mid, hi) if t_two_sided(mid, nu) > a else (lo, mid)
                        tq[a, nu] = hi
                    crit[a] = tq[a, nu]
                k = min(R, 2000)                                                        # 拔靴慢，用前 2,000 組
                B, blk = 1000, 12
                st, j = rng.integers(0, T, (B, T)), rng.random((B, T)) < 1 / blk
                j[:, 0] = True
                ix = np.zeros((B, T), int)
                for t in range(T):
                    ix[:, t] = np.where(j[:, t], st[:, t], (ix[:, t - 1] + 1) % T)
                C = np.zeros((B, T))
                np.add.at(C, (np.repeat(np.arange(B), T), ix.ravel()), 1.0)
                bs = C / T @ Y[:, :k]
                pb = (1 + (np.abs(bs - m[:k]) >= np.abs(m[:k])).sum(0)) / (B + 1)
                rows.append({"期數": T, "重疊": ov, "尾巴": nm, "3.52.0：|t|≥2（照重疊打折）": float((np.abs(m / sd) * np.sqrt(T / ov) >= 2).mean()), "百分位拔靴，名目 5%": float((pb < .05).mean()),
                             "採用的方法，名目 5%": float((te > crit[.05]).mean()), "採用的方法，名目 0.185%（27 項 Holm 第一關）": float((te > crit[.05 / 27]).mean()), "組數": R})
    t = pd.DataFrame(rows)
    out = ROOT / "docs" / "v3530" / "facet_calibration.csv"
    t.to_csv(out, index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    a, b = t["採用的方法，名目 5%"].max(), t.iloc[:, 6].max()
    ok = a <= .07 and b <= .004
    print(f"最壞：名目 5% → {a:.1%}；名目 0.185% → {b:.2%}｜{'通過' if ok else '沒過'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else 40000))
