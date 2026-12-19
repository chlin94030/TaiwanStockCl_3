"""v3.48 測試用的小型研究資料包：日報酬 R、開收 OC、原始收盤、大盤指數都和 FWD 一致（用 bundle.forward_returns 產生）。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd


def dbundle(S=150, N=60, seed=3, strength=0.0025, step=5, crash_from=None):
    from kosto.bundle import forward_returns
    rng = np.random.default_rng(seed)
    facs = ["t_mom60", "t_rs120", "t_rev5", "t_lowvol", "c_foreign20", "c_trust20", "f_rev_yoy", "f_ep", "g_us_lead", "k_egg"]
    D = S * step + 70
    sig_rel = np.arange(0, S * step, step)
    X = np.zeros((S, N))
    X[0] = rng.normal(size=N)
    for k in range(1, S):
        X[k] = 0.95 * X[k - 1] + np.sqrt(1 - 0.95 ** 2) * rng.normal(size=N)
    drift = np.zeros((D, N))
    for k, t in enumerate(sig_rel):
        drift[t + 1:t + 1 + step] = strength * X[k]
    drift[sig_rel[-1] + 1:] = strength * X[-1]
    if crash_from is not None:
        drift[crash_from:] -= 0.004
    R = (drift + rng.normal(0, 0.015, (D, N))).astype(np.float32)
    gap = rng.normal(0, 0.006, (D, N))
    OC = ((1 + R) / (1 + gap) - 1).astype(np.float32)
    price = 50 * np.cumprod(1 + R.astype(float), axis=0)
    H = {"short": 5, "mid": 20, "long": 60}
    FWD = np.stack([forward_returns(R, OC, sig_rel, H[h]) for h in ("short", "mid", "long")])
    U = np.zeros((S, N, len(facs)), np.uint16)
    for i in range(S):
        for k in range(len(facs)):
            x = X[i] if k == 0 else rng.normal(size=N)
            r = pd.Series(x).rank().to_numpy()
            U[i, :, k] = (1 + np.round((r - 1) * 65534 / (N - 1))).astype(np.uint16)
    idx = 100 * np.cumprod(1 + R.astype(float).mean(axis=1))
    MK = np.zeros((D, 11), np.float32)
    MK[:, -4] = idx
    days = pd.bdate_range("2019-01-01", periods=D)
    cfg = {"research": {"signal_step": step, "train_min_months": 12, "holdout_months": 12, "retrain_months": 6}}
    a = {"U": U, "FWD": FWD, "R": R, "OC": OC, "TRADE": np.ones((S, N), bool), "CAP": np.full((S, N), 5e7, np.float32),
         "CLOSE": price[sig_rel].astype(np.float32), "MKT_DAILY": MK}
    return SimpleNamespace(a=a, factors=facs, tickers=[f"{3000 + j}" for j in range(N)], sig_dates=days[sig_rel], sig_pos=sig_rel,
                           days=days, meta={"directions": [1] * len(facs), "horizons": [["short", "mid", "long"]] * len(facs),
                                            "names": [f"測{j}" for j in range(N)], "config": cfg, "built": f"seed{seed}",
                                            "horizon_days": H}), X
