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
