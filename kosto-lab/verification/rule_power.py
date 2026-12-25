"""v3.49.9 停用線與試行上限本身有多敏感：假設模型真正的年化費後超額是某個數字，模擬很多次，看規則多久會停、會不會誤放行。
規則直接照 kosto/verdicts.py 的常數與公式向量化重寫；每次先隨機抽 300 條和 kill()／pilot_cap() 逐條核對，不一致就失敗。
用法：python verification/rule_power.py  → 覆寫 kosto/data/rule_power.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kosto import verdicts as V  # noqa: E402

DAYS = {"mid": 20, "short": 5, "long": 60}
TE = (0.12, 0.18, 0.25)
MU = (0.10, 0.05, 0.0, -0.05, -0.10, -0.20, -0.30)


def draw(h: str, mu: float, te: float, sims: int, years: float, seed: int = 1) -> np.ndarray:
    """每一格＝一份不重疊名單的費後超額；厚尾（t，自由度 5）。"""
    per = V.TRADING_DAYS / DAYS[h]
    z = np.random.default_rng(seed).standard_t(5, (sims, int(round(years * per)))) / math.sqrt(5 / 3)
    return mu / per + te / math.sqrt(per) * z


def rules(x: np.ndarray, h: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """（已停用、檢查點上的後驗正值機率、試行上限階段）每一欄＝看到第幾份為止。"""
    need, per = V.CHECK_EVERY[h], V.TRADING_DAYS / DAYS[h]
    S, N = x.shape
    n = np.arange(1, N + 1)
    c, c2 = np.cumsum(x, 1), np.cumsum(x * x, 1)
    m = c / n
    sd = np.sqrt(np.maximum((c2 - n * m * m) / np.maximum(n - 1, 1), 1e-18))
    stop, p, stage = np.zeros((S, N), bool), np.full((S, N), .5), np.zeros((S, N), int)
    done = np.zeros(S, bool)
    for k in range(need, N + 1, need):
        i, half = k - 1, k // 2
        a, b = c[:, half - 1] / half, (c[:, i] - c[:, half - 1]) / (k - half)
        hi = m[:, i] + V.t_ratio(k - 1) * 1.6449 * sd[:, i] / math.sqrt(k)
        now = (hi < 0) & (m[:, i] * per < V.FLOOR_YR) & (a < 0) & (b < 0)
        t2, s2 = (V.PRIOR_IR * sd[:, i] / math.sqrt(per)) ** 2, sd[:, i] ** 2 / k
        z = m[:, i] * t2 / (t2 + s2) / np.sqrt(t2 * s2 / (t2 + s2))
        pp = np.array([V._cdf(q) for q in z])
        j = slice(i, min(N, i + need))
        done = done | now                                                             # 停過就不自動恢復
        stop[:, j], p[:, j] = done[:, None], pp[:, None]
        stage[:, j] = np.where((k >= 2 * need) & (pp >= .9), 3, np.where(pp >= .8, 2, 0))[:, None]           # 穩健性六項當作全過＝對放行最寬鬆的假設
    return stop, p, stage


def selfcheck(n: int = 300) -> int:
    bad = 0
    ok6 = {k: True for k in V.SIX}
    for h in DAYS:
        x = draw(h, -.08, .18, n, 3 if h != "long" else 6, seed=7)
        s, p, g = rules(x, h)
        for i in range(n):
            k = int(np.random.default_rng(i).integers(2, x.shape[1] + 1))
            a, b = V.kill(h, x[i, :k], DAYS[h]), V.pilot_cap(x[i, :k], DAYS[h], h, robust=ok6)
            bad += ((a["state"] == "退回基準") != s[i, k - 1]) + (abs(b["posterior"]["p_positive"] - p[i, k - 1]) > 1e-9) + (b["stage"] != g[i, k - 1])
    return bad


def table(sims: int = 20000) -> list[dict]:
    out = []
    for h in DAYS:
        per = V.TRADING_DAYS / DAYS[h]
        for te in TE:
            for mu in MU:
                x = draw(h, mu, te, sims if h != "short" else sims // 4, 5)
                s, _, g = rules(x, h)
                g = np.where(s, 0, g)
                at = lambda y: min(x.shape[1], int(round(y * per))) - 1                                     # noqa: E731,B023
                out.append({"h": h, "te": te, "mu": mu, **{f"stop_{y}y": round(float(s[:, at(y)].mean()), 4) for y in (1, 2, 3, 5)},
                            "pilot10_3y": round(float((g[:, : at(3) + 1] >= 2).any(1).mean()), 4), "pilot25_3y": round(float((g[:, : at(3) + 1] >= 3).any(1).mean()), 4)})
    return out


if __name__ == "__main__":
    b = selfcheck()
    if b:
        raise SystemExit(f"向量化規則和正式函式不一致：{b} 處")
    r = table()
    f = Path(__file__).resolve().parents[1] / "kosto" / "data" / "rule_power.json"
    f.write_text(json.dumps({"rules": {"check_every": V.CHECK_EVERY, "floor_yr": V.FLOOR_YR, "prior_ir": V.PRIOR_IR}, "note": "厚尾、各份獨立；穩健性六項當作全過", "rows": r}, ensure_ascii=False, indent=1), encoding="utf-8")
    for q in r:
        if q["te"] == .18:
            print(q)
