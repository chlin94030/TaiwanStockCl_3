"""v3.54.0 RC20 第 7.3～7.5 節：怎麼選、選完怎麼驗。全部只吃「逐日扣成本的報酬」，不看任何因子。

screen()   內層：要同時比 B0R、0050、審查者核心都好（下界 > 0）、四種成本壓力下仍 > 0、回撤與最差 5% 日不比 B0R 差；沒有就 KEEP_CONTROL。和審查者附的 rc20.py 算法相同。
nested()   外層：用過去三年選，拿下一年驗；每年往前移一年。量的是「這套選法」好不好，不是最後那組權重。
family()   所有候選一起檢定：同一組區塊重抽，取每次最大的 t 值當臨界；三個對照都要過。
pbo()      回測過度擬合機率：把日期切成 10 段，任選 5 段挑冠軍、看它在另外 5 段排第幾。隨便挑大約 50%。
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

ANN, SEED = 245, 353020
BLOCK = {"short": 10, "mid": 20, "long": 60}
CONTROLS = ("B0R", "0050", "CORE")
MODES = ("base", "s15", "s20", "plus50")


def starts(n: int, L: int, B: int, seed: int = SEED) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, n, size=(B, (n + L - 1) // L))


def resample(y: np.ndarray, L: int, B: int, seed: int = SEED) -> np.ndarray:
    """循環移動區塊：每一次重抽的平均 [B, 欄]。所有欄用同一組日期。"""
    n = len(y)
    cum = np.vstack([np.zeros((1, y.shape[1])), np.cumsum(np.vstack([y, y[:L]]), axis=0)])
    out = np.zeros((B, y.shape[1]))
    for j, ix in enumerate(starts(n, L, B, seed).T):
        k = min(L, n - j * L)
        out += cum[ix + k] - cum[ix]
    return out / n


def drawdown(r: np.ndarray) -> np.ndarray:
    w = np.vstack([np.ones((1, r.shape[1])), np.cumprod(1 + r, axis=0)])
    return (1 - w / np.maximum.accumulate(w, axis=0)).max(axis=0)


def tail(r: np.ndarray, q: float = .05) -> np.ndarray:
    return -np.sort(r, axis=0)[: int(np.ceil(q * len(r)))].mean(axis=0)


def screen(h: str, ids: list, a: np.ndarray, added: dict | None = None, turnover: np.ndarray | None = None, B: int = 5000, seed: int = SEED, block: int | None = None) -> dict:
    """a[日, 路徑, 4 種成本] 的小數日報酬；ids 前三個必須是 B0R、0050、CORE。"""
    if tuple(ids[:3]) != CONTROLS:
        raise ValueError("前三條路徑要是三個對照")
    if not np.isfinite(a).all() or (a <= -1).any():
        raise ValueError("報酬不合理")
    n, L = len(a), block or BLOCK[h]
    if n < 12 * L:
        return {"action": "TOO_SHORT", "n": n, "min": 12 * L, "selected": "B0R", "rows": []}
    ell = np.log1p(a)
    mu = ell.mean(0) * ANN
    if (mu[:, 1:] > mu[:, :1] + 1e-8).any() or (mu[:, 2] > mu[:, 1] + 1e-8).any():
        raise ValueError("成本壓力的方向不對")
    loss, tl = drawdown(a[:, :, 0]), tail(a[:, :, 0])
    sim = resample(ell[:, :, 0], L, B, seed) * ANN
    lcb = np.min([np.quantile(sim - sim[:, j: j + 1], .10, axis=0) for j in range(3)], axis=0)
    rows = []
    for i, k in enumerate(ids[3:], 3):
        st = float(np.min(mu[i, 1:] - mu[:3, 1:]))
        why = [t for bad, t in ((lcb[i] <= 0, "沒有把握同時贏三個對照"), (st <= 0, "成本加重後就輸"), (loss[i] > loss[0] + 1e-10, "回撤比現行模型深"), (tl[i] > tl[0] + 1e-10, "最差 5% 日比現行模型差"), (loss[i] > loss[1] + .10, "回撤比 0050 深超過 10 個百分點")) if bad]
        rows.append({"id": k, "ok": not why, "why": "；".join(why), "lower": float(lcb[i]), "stress": st, "log_yr": float(mu[i, 0]), "vs_b0r": float(mu[i, 0] - mu[0, 0]), "vs_0050": float(mu[i, 0] - mu[1, 0]), "vs_core": float(mu[i, 0] - mu[2, 0]), "mdd": float(loss[i]), "es5": float(tl[i]),
                     "turnover": float(turnover[i]) if turnover is not None else 0.0, "added": float((added or {}).get(k, 0.0))})
    win = sorted((r for r in rows if r["ok"]), key=lambda r: (-r["lower"], r["added"], r["turnover"], r["id"]))
    return {"action": "TEST_OUTER_ONLY" if win else "KEEP_CONTROL", "selected": win[0]["id"] if win else "B0R", "n": n, "rows": rows, "best_point": max(rows, key=lambda r: r["lower"])["id"] if rows else None}


def years(days: pd.DatetimeIndex, first_signal, min_train: int, inner: int = 3) -> list:
    """[(內層起, 內層迄＝外層起, 外層迄, 外層滿一年)]。第一個外層要等「最少訓練年數＋內層年數」。"""
    t0 = pd.Timestamp(first_signal) + pd.DateOffset(years=min_train)
    out, k = [], 0
    while True:
        a, b, c = (t0 + pd.DateOffset(years=k + z) for z in (0, inner, inner + 1))
        if b > days[-1]:
            break
        out.append((a, b, min(c, days[-1] + pd.Timedelta(days=1)), bool(c <= days[-1] + pd.Timedelta(days=1))))
        k += 1
    return out


def paired(x: np.ndarray, y: np.ndarray, L: int, B: int = 2000, seed: int = SEED) -> dict:
    """x 比 y 每年多幾個對數百分點，單側 90% 下界與雙側 90% 區間（同一組日期重抽）。"""
    d = np.log1p(x) - np.log1p(y)
    if len(d) < 3 * L:
        return {"diff": float(d.mean() * ANN) if len(d) else None, "lo": None, "hi": None, "n": int(len(d))}
    s = resample(d[:, None], L, B, seed)[:, 0] * ANN
    return {"diff": float(d.mean() * ANN), "lo": float(np.quantile(s, .05)), "hi": float(np.quantile(s, .95)), "p": float(max((s - d.mean() * ANN >= d.mean() * ANN).mean(), 1 / B)), "n": int(len(d))}


def family(h: str, ids: list, a: np.ndarray, B: int = 4000, seed: int = SEED, level: float = .05) -> dict:
    """整個家族一起檢定（單步最大 t）：每個候選對三個對照各一個 t；p＝重抽下「全部候選裡最大的 t」超過它的機率。"""
    n, L = len(a), BLOCK[h]
    if n < 12 * L or len(ids) < 4:
        return {"status": "TOO_SHORT", "n": n}
    y = np.log1p(a[:, :, 0])
    sim = resample(y, L, B, seed)
    m = y.mean(0)
    P = {}
    for c in range(3):
        d, s = m[3:] - m[c], sim[:, 3:] - sim[:, c: c + 1]
        se = s.std(0, ddof=1)
        se = np.where(se > 1e-15, se, np.inf)
        big = ((s - d) / se).max(1)
        P[ids[c]] = (d / se, np.array([(big >= t).mean() for t in d / se]), float(np.quantile(big, 1 - level)))
    rows = [{"id": k, **{f"t_{c}": float(P[c][0][j]) for c in ids[:3]}, **{f"p_{c}": float(P[c][1][j]) for c in ids[:3]}, "ok": bool(all(P[c][1][j] < level for c in ids[:3]))} for j, k in enumerate(ids[3:])]
    return {"status": "ok", "n": n, "tests": 3 * len(rows), "crit": {c: P[c][2] for c in ids[:3]}, "rows": rows, "passed": [r["id"] for r in rows if r["ok"]]}


def pbo(a: np.ndarray, parts: int = 10) -> dict:
    """a[日, 候選]。回傳過度擬合機率與「內層冠軍在外層的平均名次百分位」。"""
    n, J = a.shape
    if J < 4 or n < parts * 20:
        return {"pbo": None, "n": n}
    y = np.log1p(a)
    seg = np.array([x.sum(0) for x in np.array_split(y, parts)])
    ln = np.array([len(x) for x in np.array_split(np.arange(n), parts)])
    r = []
    for c in itertools.combinations(range(parts), parts // 2):
        c = np.array(c)
        o = np.setdiff1d(np.arange(parts), c)
        w = int(np.argmax(seg[c].sum(0) / ln[c].sum()))
        z = seg[o].sum(0)
        r.append(((z < z[w]).sum() + .5 * ((z == z[w]).sum() - 1)) / (J - 1))
    r = np.array(r)
    return {"pbo": float((r <= .5).mean()), "median_rank": float(np.median(r)), "splits": len(r), "n": n}


def interaction(g: dict) -> dict:
    """I(a,b)＝G(ab)−G(a)−G(b)＋G(0)；還要贏過最強的單項才算有用。"""
    return {"I": g["ab"] - g["a"] - g["b"] + g["0"], "over_best": g["ab"] - max(g["a"], g["b"])}


def crises(days: pd.DatetimeIndex, br: np.ndarray, floor: float = .12, top: int = 5) -> list:
    """0050 從高點跌超過 12% 的段落（高點到低點），由深到淺最多五段；定義寫死，不挑日子。"""
    w = np.cumprod(1 + br)
    out, pk = [], 0
    i, n = 0, len(w)
    while i < n:
        if w[i] >= w[pk]:
            pk = i
            i += 1
            continue
        j, lo = i, i
        while j < n and w[j] < w[pk]:
            lo = j if w[j] < w[lo] else lo
            j += 1
        dd = 1 - w[lo] / w[pk]
        if dd >= floor:
            out.append({"from": str(days[pk].date()), "to": str(days[lo].date()), "bench": float(-dd), "a": pk + 1, "b": lo + 1})
        pk = j if j < n else pk
        i = j
    return sorted(out, key=lambda x: x["bench"])[:top]
