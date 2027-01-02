"""v3.55.0 歷史驗效的統計（RC21 4.3、4.5）：重疊的日子不能當成獨立的證據，所以每一個平均都配區塊重抽的區間、不重疊的份數，和 5,000 次分層抽日。"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEED = 20261230


MIN_BLOCKS = 5                                                       # 不到五個完整區塊只描述、不推論（RC23-12）


def ranks(x: np.ndarray) -> np.ndarray:
    """0～1 的百分位，同值用平均秩；全部一樣＝全部 .5。缺值維持缺值（RC23-06、17：以前同值照欄位順序排，兩個常數陣列會算出相關 1）。"""
    x = np.asarray(x, float)
    out = np.full(len(x), np.nan)
    k = np.flatnonzero(np.isfinite(x))
    n = len(k)
    if not n:
        return out
    o = k[np.argsort(x[k], kind="stable")]
    v = x[o]
    head = np.r_[True, v[1:] != v[:-1]]
    g = np.cumsum(head) - 1
    lo = np.flatnonzero(head)
    hi = np.r_[lo[1:], n] - 1
    out[o] = ((lo + hi) / 2 + .5)[g] / n
    return out


def rank_ic(s: np.ndarray, r: np.ndarray, least: int = 10) -> float:
    """等級相關：先留下兩邊都有值的，再各自排名。任何一邊沒有差異 → 不可估（NaN），不是 0 也不是 1。"""
    s, r = np.asarray(s, float), np.asarray(r, float)
    k = np.isfinite(s) & np.isfinite(r)
    if k.sum() < least:
        return float("nan")
    a, b = ranks(s[k]), ranks(r[k])
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 1e-12 and b.std() > 1e-12 else float("nan")


def block_mean(x: np.ndarray, L: int, B: int = 2000, seed: int = SEED) -> dict:
    """依日期排好的一串數字的平均與 90%／95% 區間：環狀區塊重抽，一塊 L 格。L 要比持有期長，重疊的部分才會一起被抽到。
    RC23-12：① 區塊不再為了樣本少而縮短；有效區塊不到 MIN_BLOCKS 就只給平均，不給區間與 p。② 缺的日子留在原位，不會把不相鄰的兩天接在一起。"""
    x = np.asarray(x, float)
    k = np.flatnonzero(np.isfinite(x))
    n = len(k)
    if not n:
        return {"n": 0, "mean": None, "block_want": int(L)}
    x = x[k[0]: k[-1] + 1]
    L = int(max(1, L))
    mu = float(np.nanmean(x))
    eff = n / L
    base = {"n": n, "mean": mu, "block_want": L, "blocks": round(eff, 2)}
    if n < 20 or eff < MIN_BLOCKS:
        return {**base, "block": None, "why": f"有效區塊 {eff:.1f} 個，不到 {MIN_BLOCKS} 個：只描述，不推論"}
    N = len(x)
    rng = np.random.default_rng([seed, N, L])
    s = rng.integers(0, N, (B, int(np.ceil(N / L))))
    ok = np.isfinite(x)
    z = np.where(ok, x, 0.0)
    c, d = np.r_[0.0, np.cumsum(np.r_[z, z[:L]])], np.r_[0, np.cumsum(np.r_[ok, ok[:L]])]
    m = (c[s + L] - c[s]).sum(1) / np.maximum((d[s + L] - d[s]).sum(1), 1)
    return {**base, "lo": float(np.quantile(m, .05)), "hi": float(np.quantile(m, .95)), "lo95": float(np.quantile(m, .025)), "hi95": float(np.quantile(m, .975)), "p": float((np.sum(m - mu >= mu) + 1) / (B + 1)), "block": L}


def chain(entry: np.ndarray, exits: np.ndarray, start: int, touch: bool = False) -> list[int]:
    """從第 start 份開始，前一份真的賣掉以後才接下一份。touch＝允許同一個開盤賣出再買進。"""
    pick, i, n = [], int(start), len(entry)
    while i < n:
        pick.append(i)
        e = exits[i]
        i = max(i + 1, int(np.searchsorted(entry, e, side="left" if touch else "right")))
    return pick


def spaced(days_i: np.ndarray, x: np.ndarray, H: int, exits: np.ndarray | None = None) -> dict:
    """不重疊的份數：前一份賣掉以後才接下一份。每一種起點各算一次，回傳份數、平均的中位數與範圍。days_i＝名單是第幾個交易日（隔天進場）。
    RC23-05：exits＝每一份「最後一席真正賣掉」是第幾天；有延後賣出時用它，不再假設都在 H 天後賣掉。handoff＝同一個開盤就接棒時的份數，另外列。"""
    o = np.argsort(days_i, kind="stable")
    d, x = np.asarray(days_i, int)[o], np.asarray(x, float)[o]
    u = d + 1 + int(H) if exits is None else np.maximum(np.asarray(exits, int)[o], d + 1)
    k = np.isfinite(x)
    d, x, u = d[k], x[k], u[k]
    if not len(d):
        return {"n": 0}
    e = d + 1
    out, n, t = [], 0, 0
    last = int(np.searchsorted(e, u[0], side="right"))
    for s in range(0, min(len(d), last + 1)):
        pick = chain(e, u, s)
        out.append(float(x[pick].mean()))
        n, t = max(n, len(pick)), max(t, len(chain(e, u, s, True)))
    return {"n": n, "handoff": t, "median": float(np.median(out)), "worst": float(min(out)), "best": float(max(out)), "starts": len(out), "positive": float(np.mean(np.array(out) > 0))}


def cells(dates, state) -> np.ndarray:
    """年份 × 市場狀態的格子編號；歷史不夠、分不出狀態的＝−1。"""
    y = pd.DatetimeIndex(dates).year.to_numpy()
    s = np.asarray(state, int)
    return np.where(s >= 0, y * 10 + s, -1)


def stratified(cell: np.ndarray, B: int = 5000, seed: int = SEED) -> tuple[np.ndarray, dict]:
    """每一格抽一半（至少 1 日）、格內不放回，重複 B 次。回傳（[B, 日] 的真假表, 說明）。所有模型用同一張表。"""
    cell = np.asarray(cell)
    rng = np.random.default_rng([seed, len(cell)])
    W = np.zeros((B, len(cell)), bool)
    info = []
    for c in np.unique(cell[cell >= 0]):
        j = np.flatnonzero(cell == c)
        k = max(1, len(j) // 2)
        o = np.argsort(rng.random((B, len(j)), dtype=np.float32), axis=1)[:, :k]
        W[np.arange(B)[:, None], j[o]] = True
        info.append({"cell": int(c), "days": len(j), "drawn": k})
    return W, {"B": B, "seed": seed, "cells": info, "thin": sum(x["days"] < 4 for x in info)}


def draw_means(W: np.ndarray, cell: np.ndarray, x: np.ndarray, equal: bool = False) -> np.ndarray:
    """每一次抽日的加權平均：預設依每一格的原始日數還原；equal＝六種狀態一樣重（少見的狀態不會被淹沒）。"""
    x, cell = np.asarray(x, float), np.asarray(cell)
    ok = np.isfinite(x) & (cell >= 0)
    if ok.sum() < 20:
        return np.zeros(0)
    num, den = np.zeros(len(W)), np.zeros(len(W))
    cs = np.unique(cell[ok])
    per = {s: sum(int(((cell == c) & ok).sum()) for c in cs if c % 10 == s) for s in range(6)}
    z = np.where(ok, x, 0.0).astype(np.float32)
    for c in cs:
        j = np.flatnonzero((cell == c) & ok)
        w = W[:, j]
        k = w.sum(1)
        m = np.where(k > 0, (w @ z[j]) / np.maximum(k, 1), 0.0)
        g = len(j) / per[int(c % 10)] if equal else len(j)
        num += np.where(k > 0, g * m, 0.0)
        den += np.where(k > 0, g, 0.0)
    return num / np.where(den > 0, den, 1)


def draw_summary(m: np.ndarray) -> dict:
    return {} if not len(m) else {"mean": float(m.mean()), "q05": float(np.quantile(m, .05)), "q95": float(np.quantile(m, .95)), "positive": float((m > 0).mean())}


def logistic(x: np.ndarray, y: np.ndarray, it: int = 30, ridge: float = 1.0) -> np.ndarray:
    X = np.c_[np.ones(len(x)), x]
    b = np.zeros(2)
    P = np.diag([0.0, ridge])
    for _ in range(it):
        p = 1 / (1 + np.exp(-np.clip(X @ b, -30, 30)))
        g = X.T @ (y - p) - P @ b
        H = (X * (p * (1 - p))[:, None]).T @ X + P + 1e-9 * np.eye(2)
        d = np.linalg.solve(H, g)
        b += d
        if np.abs(d).max() < 1e-8:
            break
    return b


def calibrate(date, known, score, y, first_years: int = 1) -> dict:
    """分數能不能當機率：每一年只用「那一年開始以前已經知道結果」的席次校準，再拿那一年檢查 Brier 分數，對手是歷史平均機率。
    贏不了歷史平均，App 就不准把分數寫成機率。"""
    d, k = pd.DatetimeIndex(date), pd.DatetimeIndex(known)
    s, y = np.asarray(score, float) - .5, np.asarray(y, float)
    ok = np.isfinite(y) & np.isfinite(s)
    rows, P, Y = [], [], []
    for yr in sorted(set(d.year[ok]))[first_years:]:
        t0 = pd.Timestamp(yr, 1, 1)
        tr, te = ok & (k < t0), ok & (d.year == yr)
        if tr.sum() < 200 or te.sum() < 40 or len(np.unique(y[tr])) < 2:
            continue
        b = logistic(s[tr], y[tr])
        p, c = 1 / (1 + np.exp(-(b[0] + b[1] * s[te]))), float(y[tr].mean())
        rows.append({"year": int(yr), "n": int(te.sum()), "brier": float(np.mean((p - y[te]) ** 2)), "brier_base": float(np.mean((c - y[te]) ** 2)), "rate": float(y[te].mean()), "slope": float(b[1])})
        P.append(p); Y.append(y[te])
    if not rows:
        return {"rows": [], "usable": False, "why": "已知結果的席次還不夠校準"}
    p, y1 = np.concatenate(P), np.concatenate(Y)
    n = np.array([r["n"] for r in rows], float)
    a, b0 = (float(np.average([r[q] for r in rows], weights=n)) for q in ("brier", "brier_base"))
    q = np.quantile(p, np.linspace(0, 1, 6))
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 4)
    rel = [{"p": float(p[b == i].mean()), "real": float(y1[b == i].mean()), "n": int((b == i).sum())} for i in range(5) if (b == i).any()]
    win = sum(r["brier"] < r["brier_base"] for r in rows)
    ok_ = a < .99 * b0 and win >= .6 * len(rows) and len(rows) >= 3 and float(np.median([r["slope"] for r in rows])) > 0      # 要真的準一截（1%），而且高分的機率要比較高
    return {"rows": rows, "brier": a, "brier_base": b0, "wins": win, "reliability": rel, "usable": bool(ok_), "why": f"Brier 分數比歷史平均低 {1 - a / b0:.1%}，{len(rows)} 年贏 {win} 年" if ok_ else f"Brier 分數只比歷史平均好 {1 - a / b0:.1%}（{len(rows)} 年贏 {win} 年），還不能把分數寫成機率"}


def holm(p: dict) -> dict:
    ks = sorted((k for k in p if p[k] is not None), key=lambda k: p[k])
    out, hi = {}, 0.0
    for i, k in enumerate(ks):
        hi = max(hi, min(1.0, p[k] * (len(ks) - i)))
        out[k] = hi
    return out
