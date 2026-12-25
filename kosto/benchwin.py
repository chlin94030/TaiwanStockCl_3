"""v3.49.7 同期 0050 的報酬要用和股票完全相同的起訖點。

3.49.6 以前的錯誤（2026-12-23 用證交所公開的 0050 開高低收核對真實驗證報告時發現）：名單報酬算「隔天開盤買 → 第 H＋1 天開盤賣」，
同期 0050 卻算「名單日收盤 → 第 H 天收盤」，兩者差了一段隔夜跳空和一天盤中。例：2026-10-30 短線名單，0050 收盤對收盤 −11.86%，開盤對開盤是 −7.50%。
逐日淨值（回測 CAGR、回撤、B0 與影子線比較、四帳）是同一天對同一天，不受影響；受影響的是逐份名單的「同期 0050、超額、勝過比例」。
沒有 0050 開盤價的日子退回收盤對收盤，basis 會標「收盤近似」，不混在一起說成同一種。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BENCH = "0050"


def arrays(B) -> dict:
    """{r: 日報酬, oc: 開盤→收盤, gap: 前收（除息後）→開盤}，沒有開盤價的日子 oc、gap 為 NaN。長度＝B.days。"""
    c = getattr(B, "_bw", None)
    key = (id(B.a["BENCH"]), id(B.a.get("ETF_OPEN")), len(B.days))                       # 陣列被換掉就重算，不拿舊快取
    if c is not None and c["key"] == key:
        return c
    r = np.nan_to_num(np.asarray(B.a["BENCH"], float))
    oc = np.full(len(r), np.nan)
    et = [str(x) for x in (getattr(B, "meta", None) or {}).get("etf_tickers") or []]
    if BENCH in et and "ETF_OPEN" in B.a and "ETF_CLOSE" in B.a:
        k = et.index(BENCH)
        o, cl = np.asarray(B.a["ETF_OPEN"], float)[:, k], np.asarray(B.a["ETF_CLOSE"], float)[:, k]
        ix = pd.DatetimeIndex(B.days).get_indexer(pd.DatetimeIndex(B.meta["etf_days"]))
        with np.errstate(invalid="ignore", divide="ignore"):
            v = np.where((o > 0) & (cl > 0), cl / np.where(o > 0, o, np.nan) - 1, np.nan)
        ok = ix >= 0
        oc[ix[ok]] = v[ok]
    oc = np.where(np.abs(oc) < 0.21, oc, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = {"r": r, "oc": oc, "gap": (1 + r) / (1 + oc) - 1, "n": len(r), "key": key}
    try:
        B._bw = out
    except AttributeError:
        pass
    return out


def window(B, e: int, x: int | None = None, last: int | None = None) -> tuple[float, str]:
    """第 e 天開盤 → 第 x 天開盤（x＝None：→ 第 last 天收盤，給還沒到期的名單）。回傳 (報酬, 基準說明)。"""
    A = arrays(B)
    n = A["n"]
    end = (x if x is not None else (n if last is None else last + 1))
    if e >= n or (x is not None and x >= n):
        return float("nan"), "未到期"
    mid = float(np.prod(1 + A["r"][e + 1: end]))
    if np.isfinite(A["oc"][e]) and (x is None or np.isfinite(A["gap"][x])):
        return (1 + A["oc"][e]) * mid * (1 + A["gap"][x] if x is not None else 1.0) - 1, "開盤對開盤" if x is not None else "開盤對收盤"
    return (1 + A["r"][e]) * mid - 1, "收盤近似"
