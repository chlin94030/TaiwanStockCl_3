"""3.47 小型統計工具：不依賴 scipy（requirements 只有 numpy／pandas）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def rank_corr(a, b, min_n: int = 2) -> float:
    """Spearman 等級相關＝兩邊名次（同分取平均名次）的 Pearson 相關。只用兩邊都有限的配對；
    少於 min_n 對或任一邊沒有變化時回傳 NaN（證據不足，不是 0）。"""
    x = pd.Series(np.asarray(a, float))
    y = pd.Series(np.asarray(b, float))
    ok = np.isfinite(x.to_numpy()) & np.isfinite(y.to_numpy())
    if ok.sum() < max(2, min_n):
        return float("nan")
    rx, ry = x[ok].rank(method="average").to_numpy(), y[ok].rank(method="average").to_numpy()
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


# ------------------------------------------------------------------ v3.53.0 重疊序列的平均值檢定
def t_two_sided(t: float, nu: int) -> float:
    """t 分布雙尾 p 值（不依賴 scipy）：正規化不完全貝他函數的連分式。"""
    from math import exp, lgamma, log
    if not np.isfinite(t):
        return float("nan")
    a, b, x = nu / 2.0, 0.5, nu / (nu + t * t)
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0

    def cf(a, b, x):
        c, d, q = 1.0, 1 - (a + b) * x / (a + 1), 0.0
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        q = d
        for m in range(1, 400):
            k = m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m))
            d, c = 1 + k * d, 1 + k / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            q *= d * c
            k = -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))
            d, c = 1 + k * d, 1 + k / c
            d = 1 / (d if abs(d) > 1e-300 else 1e-300)
            e = d * c
            q *= e
            if abs(e - 1) < 1e-15:
                break
        return q
    pre = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log(1 - x))
    return float(pre * cf(a, b, x) / a if x < (a + 1) / (a + b + 2) else 1 - pre * cf(b, a, 1 - x) / b)


def t_quantile(p_two: float, nu: int) -> float:
    lo, hi = 0.0, 200.0
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided(mid, nu) > p_two else (lo, mid)
    return (lo + hi) / 2


def mean_test(v, overlap: float = 1.0, level: float = .90) -> dict:
    """重疊、自相關序列的平均值檢定：低頻餘弦估長期變異數（EWC），再查 t 分布。
    用它而不用百分位拔靴，是因為後者在持有期重疊 12 期時，名目 5% 會誤判 12.8%；這個方法 5% → 5.8%、0.185%（27 項 Holm 第一關）→ 0.26%
    （verification/facet_calibration.py，常態與厚尾、391 與 150 期各四萬組）。"""
    x = np.asarray(v, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 24 or x.std() <= 0:
        return {"n": n, "mean": float(x.mean()) if n else None, "lo": None, "hi": None, "p": None, "nu": None}
    nu = max(4, min(int(.4 * n ** (2 / 3)), int(n / (2 * max(overlap, 1.0)))))
    m = float(x.mean())
    L = np.sqrt(2) * np.cos(np.pi * np.outer(np.arange(1, nu + 1), (np.arange(n) + .5) / n)) @ (x - m) / np.sqrt(n)
    se = float(np.sqrt((L ** 2).mean() / n))
    q = t_quantile(1 - level, nu)
    return {"n": n, "mean": m, "lo": m - q * se, "hi": m + q * se, "p": t_two_sided(m / se, nu) if se > 0 else None, "nu": nu}


def holm(ps: list) -> list:
    """Holm 校正後的 p 值；None（樣本不足）當成 1，仍然算在比較數裡。"""
    p = np.array([1.0 if x is None or not np.isfinite(x) else float(x) for x in ps])
    out, run = np.ones(len(p)), 0.0
    for r, k in enumerate(np.argsort(p, kind="stable")):
        run = max(run, min(1.0, (len(p) - r) * p[k]))
        out[k] = run
    return out.tolist()
