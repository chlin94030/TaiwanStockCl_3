"""美股因子檢查的「訊號日鎖定」（v3.51.0，RC17 P0-D）。第五輪、第六輪共用。

以前先看「H 天後有沒有價格」再排前一成：隔天剛好沒有開盤價的股票會被剔除，後面的股票遞補進來，等於用未來資訊改名單。
現在順序反過來：
  1. 訊號日就鎖定：母池、前段人數（母池的一成）、同分規則（同分照欄位順序），之後不再改
  2. 才去接進場、出場價格。沒有進場開盤價的席位不遞補：主要數字當成沒買到、留現金（報酬 0），前段與母池同一種處理
  3. 出場那天沒有開盤價：用在那之前最後一個收盤價（含下市股的最後價格）
  4. 另外報：每段平均人數、資金覆蓋率、缺進場價與用最後價的席位數、保守上下界（缺的席位改用當天母池第 5／95 百分位）
  5. 真正退出的日期已經跨到下一段的，不算在這一段（避免用到下一段的資料）
  6. 費後比較：前段每一批全部買進賣出，扣來回成本；對照同一段時間、也扣自己來回成本的 SPY；美元與台幣各一欄"""
from __future__ import annotations

import numpy as np
import pandas as pd

FRAC = .10
MIN_N = 100
SPY_COST = .0006                                                     # SPY 來回：手續費 0、單邊滑價 0.03%


def lock(score: np.ndarray, pool: np.ndarray, frac: float = FRAC) -> tuple[np.ndarray, np.ndarray]:
    """訊號日就能決定的事：回傳（母池的欄位, 前段的欄位）。score、pool 都只含訊號日以前的資訊。"""
    j = np.flatnonzero(np.asarray(pool, bool) & np.isfinite(score))
    k = int(round(len(j) * frac))
    return j, j[np.lexsort((j, -score[j]))[:k]]


def outcomes(px: np.ndarray, last: np.ndarray, e: int, x: int) -> tuple[np.ndarray, np.ndarray]:
    """每一檔從第 e 天開盤抱到第 x 天開盤。state：0＝正常、1＝進場日沒有開盤價（報酬當 0＝現金）、2＝出場日沒有開盤價（用在那之前最後收盤，含下市）。"""
    a, b = px[e], px[x]
    with np.errstate(invalid="ignore", divide="ignore"):
        y = np.where(np.isfinite(b), b, last[x]) / a - 1
    st = np.where(~np.isfinite(a) | ~np.isfinite(y), 1, np.where(np.isfinite(b), 0, 2)).astype(np.int8)
    return np.where(st == 1, 0.0, y), st


def spread(y: np.ndarray, st: np.ndarray, pool: np.ndarray, front: np.ndarray) -> dict:
    """前段減母池（都含現金席位）、缺席位的上下界、資金覆蓋。"""
    k, n = len(front), len(pool)
    v, z = y[pool], st[pool] == 1
    known = v[~z]
    lo, hi = (np.quantile(known, (.05, .95)) if len(known) else (0.0, 0.0))
    f, fz = y[front], st[front] == 1
    m = v.mean()
    return {"top": float(f.mean() - m), "gross": float(f.mean()), "low": float(np.where(fz, lo, f).mean() - np.where(z, hi, v).mean()), "high": float(np.where(fz, hi, f).mean() - np.where(z, lo, v).mean()),
            "n": n, "k": k, "miss_front": int(fz.sum()), "miss_pool": int(z.sum()), "last_front": int((st[front] == 2).sum())}


def old_way(score: np.ndarray, pool: np.ndarray, y: np.ndarray, st: np.ndarray) -> tuple[float, set]:
    """3.50.0 的算法（先剔除缺價再排），只用來對照影響多大。"""
    m = np.asarray(pool, bool) & np.isfinite(score) & (st != 1)
    a = score[m]
    k = int(round(m.sum() * FRAC))
    t = a >= np.sort(a)[-k]
    return float(y[m][t].mean() - y[m].mean()), set(np.flatnonzero(m)[t].tolist())


def summary(d: pd.DatetimeIndex, out_day: pd.DatetimeIndex, R: list[dict | None], periods: dict, step_blocks: int, ci, extra: dict | None = None) -> dict:
    """把每個訊號日的結果收成各段期間。extra＝{名字: 每日數列}（例如排序相關）一起做區塊信賴區間。"""
    ok = np.array([r is not None for r in R])
    g = lambda k: np.array([r[k] if r else np.nan for r in R], float)                               # noqa: E731
    cols = {k: g(k) for k in ("top", "low", "high", "n", "k", "miss_front", "miss_pool", "last_front")}
    for k in ("net_usd", "net_twd", "old", "swap"):
        if any(r and k in r for r in R):
            cols[k] = g(k)
    out = {}
    for p, (a, z) in periods.items():
        w = ok & (d >= a) & ((out_day <= z) if z else True)
        t = cols["top"][w]
        if not len(t):
            out[p] = {"dates": 0, "top": float("nan"), "lo": float("nan"), "hi": float("nan")}
            continue
        lo, hi = ci(t, step_blocks, overlap=True)
        r = {"dates": int(len(t)), "top": round(float(t.mean()), 5), "lo": round(lo, 5), "hi": round(hi, 5), "worst": round(float(cols["low"][w].mean()), 5), "best": round(float(cols["high"][w].mean()), 5),
             "pool": round(float(cols["n"][w].mean()), 1), "front": round(float(cols["k"][w].mean()), 1), "miss": int(cols["miss_front"][w].sum()), "last": int(cols["last_front"][w].sum()), "cover": round(float(1 - cols["miss_front"][w].sum() / max(cols["k"][w].sum(), 1)), 5)}
        for k in ("net_usd", "net_twd"):
            if k in cols:
                v = cols[k][w]
                v = v[np.isfinite(v)]
                q = ci(v, step_blocks, overlap=True) if len(v) else (np.nan, np.nan)
                r |= {k: round(float(v.mean()), 5) if len(v) else None, k + "_lo": round(float(q[0]), 5), k + "_hi": round(float(q[1]), 5)}
        if "old" in cols:
            r |= {"old": round(float(np.nanmean(cols["old"][w])), 5), "swap": int(np.nansum(cols["swap"][w]))}
        for k, v in (extra or {}).items():
            c = v[w]
            c = c[np.isfinite(c)]
            q = ci(c, step_blocks, overlap=True) if len(c) else (np.nan, np.nan)
            r |= {k: round(float(c.mean()), 4) if len(c) else float("nan"), k + "_lo": round(float(q[0]), 4), k + "_hi": round(float(q[1]), 4)}
        out[p] = r
    return out


def net_vs_spy(gross: float, cost: float, spy_open: np.ndarray, fx: np.ndarray | None, e: int, x: int) -> tuple[float, float]:
    """（美元, 台幣）：前段費後 − SPY 費後，同一段時間。cost＝個股來回。"""
    if not (np.isfinite(spy_open[e]) and np.isfinite(spy_open[x])):
        return float("nan"), float("nan")
    a, b = (1 + gross) * (1 - cost), (spy_open[x] / spy_open[e]) * (1 - SPY_COST)
    f = fx[x] / fx[e] if fx is not None and np.isfinite(fx[x]) and np.isfinite(fx[e]) else float("nan")
    return float(a - b), float((a - b) * f)
