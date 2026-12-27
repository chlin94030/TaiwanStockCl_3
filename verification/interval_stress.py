#!/usr/bin/env python3
"""v3.50.0（RC16 P0-09、T06）：90% 區間在「真正平均＝0」時，到底蓋不蓋得到 0。
情境＝重疊名單（1／4／12 份）× 持續性風險（0%、25%、50% 的變異來自一階自相關 0.9 的共同成分）× 長度（60、150、300 期），另加波動群聚（GARCH）。
每一格直接呼叫 kosto.evidence.block_ci：robust=False＝3.49.9 的做法，預設＝3.50.0（區塊、平穩自助法、固定頻寬長期變異三者取最寬）。
    python verification/interval_stress.py [每格次數，預設 1000]  → docs/v3500/interval_stress.csv"""
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto.evidence import block_ci  # noqa: E402

PHI, BOOT = .9, 400


def sample(q: int, share: float, n: int, reps: int, garch: bool, seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    m = n + q - 1
    e = r.standard_t(5, (reps, m)) * np.sqrt(3 / 5)
    if garch:                                                          # 波動群聚：今天的變異＝2%＋10% × 昨天的平方＋88% × 昨天的變異（長期變異＝1）
        h = np.ones(reps)
        for i in range(m):
            z = e[:, i] * np.sqrt(h)
            h, e[:, i] = .02 + .10 * z * z + .88 * h, z
    y = np.lib.stride_tricks.sliding_window_view(e, q, axis=1).sum(2) / np.sqrt(q)
    u = r.normal(size=(reps, n))
    f = u.copy()
    for i in range(1, n):
        f[:, i] = PHI * f[:, i - 1] + np.sqrt(1 - PHI ** 2) * u[:, i]
    return np.sqrt(1 - share) * y + np.sqrt(share) * f


def cell(a) -> dict:
    q, share, n, garch, reps = a
    X = sample(q, share, n, reps, garch, 350000 + 100 * q + n + int(100 * share) + garch)
    out = {"重疊份數": q, "持續性風險占比": share, "期數": n, "波動群聚": int(garch), "次數": reps}
    for k, rb in (("舊", False), ("新", None)):
        b = np.array([block_ci(x, q, boot=BOOT, seed=9 + i, overlap=True, robust=rb) for i, x in enumerate(X)])
        ok = np.isfinite(b).all(1)
        out |= {f"{k}_涵蓋率": round(float(((b[ok, 0] <= 0) & (b[ok, 1] >= 0)).mean()), 4) if ok.any() else None, f"{k}_假陽性": round(float((b[ok, 0] > 0).mean()), 4) if ok.any() else None, f"{k}_平均寬度": round(float((b[ok, 1] - b[ok, 0]).mean()), 4) if ok.any() else None}
    return out


def main(reps: int = 1000) -> list[dict]:
    grid = [(q, s, n, g, reps) for q in (1, 4, 12) for n in (60, 150, 300) for g in (False, True) for s in (0.0, .25, .5) if not (g and (s or n != 150))]
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(cell, grid))
    p = ROOT / "docs" / "v3500" / "interval_stress.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000):
        print(r)
