"""v3.48 個股現行細節 details-v1（docs/v3.48_protocol.md B 段；只顯示、不進分數）。

和手機版 mobile/src/engine.js 的 detailsV1／poolWind 逐行對應：同樣的加總順序（不用 Python 3.12 sum() 的補償加總），
兩端數值差 < 1e-6、文字完全相同（verification/compare_details.py）。
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

WINDOW = 121
BEARISH = ("跌破月線", "爆量長黑")


def _sum(xs) -> float:
    s = 0.0
    for x in xs:
        s += x
    return s


def _mean(xs) -> float:
    xs = list(xs)
    return _sum(xs) / len(xs)


def _ema(xs: list, span: int) -> list:
    a = 2 / (span + 1)
    out = [xs[0]]
    for x in xs[1:]:
        out.append(a * x + (1 - a) * out[-1])
    return out


def macd_hist(xs: list) -> list:
    e12, e26 = _ema(xs, 12), _ema(xs, 26)
    dif = [p - q for p, q in zip(e12, e26)]
    dea = _ema(dif, 9)
    return [p - q for p, q in zip(dif, dea)]


def rsi14(xs: list) -> float:
    ch = [xs[k] - xs[k - 1] for k in range(1, len(xs))]
    g = _sum(max(x, 0.0) for x in ch[:14]) / 14
    lo = _sum(max(-x, 0.0) for x in ch[:14]) / 14
    for x in ch[14:]:
        g = (g * 13 + max(x, 0.0)) / 14
        lo = (lo * 13 + max(-x, 0.0)) / 14
    if lo == 0:
        return 50.0 if g == 0 else 100.0
    return 100 - 100 / (1 + g / lo)


def wind_of(up: bool, inc: bool) -> str:
    return "強風" if up and inc else "亂流" if up else "陣風" if inc else "無風"


def stock(c: list, p: list, o: list, a: list, oc: list | None = None) -> dict | None:
    """最近 121 筆（舊→新）：還原收盤 c、原始收盤 p、開盤 o、成交額 a；oc＝與 o 同一尺度的收盤（只用來數紅 K，預設 c）。"""
    if len(c) < WINDOW or any(v is None or not math.isfinite(v) or v <= 0 for v in c[-WINDOW:]):
        return None
    oc = c if oc is None else oc
    c, p, o, a, oc = c[-WINDOW:], p[-WINDOW:], o[-WINDOW:], a[-WINDOW:], oc[-WINDOW:]
    if p[-1] is None or not math.isfinite(p[-1]) or p[-1] <= 0:
        return None
    n = WINDOW - 1
    ratio = p[n] / c[n]
    ma = {k: _mean(c[n - k + 1:]) for k in (5, 10, 20, 40, 60)}
    x = c[n]
    align = ("多頭排列" if x > ma[5] > ma[10] > ma[20] > ma[60] else
             "空頭排列" if x < ma[5] < ma[10] < ma[20] < ma[60] else "均線糾結")
    hist = macd_hist(c)
    wind = wind_of(x >= ma[20], hist[n] > hist[n - 1])
    lo60, hi60 = min(c[n - 59:]), max(c[n - 59:])
    pos60 = 0.5 if hi60 == lo60 else (x - lo60) / (hi60 - lo60)
    base = _mean(a[n - 5:n])
    volr = a[n] / base if base > 0 and math.isfinite(a[n]) else None
    ret = x / c[n - 1] - 1
    ma20p = _mean(c[n - 20:n])
    red = 0
    for k in range(n, -1, -1):
        if o[k] is not None and math.isfinite(o[k]) and oc[k] > o[k] * (1 + 1e-9):
            red += 1
        else:
            break
    tags = []
    if x > max(c[n - 20:n]):
        tags.append("創20日新高")
    if x >= ma[20] and c[n - 1] < ma20p:
        tags.append("站上月線")
    elif x < ma[20] and c[n - 1] >= ma20p:
        tags.append("跌破月線")
    if volr is not None and volr >= 2 and ret >= 0.04:
        tags.append("爆量長紅")
    elif volr is not None and volr >= 2 and ret <= -0.04:
        tags.append("爆量長黑")
    if red >= 3:
        tags.append(f"連{red}紅K")
    return {"ma5": ma[5] * ratio, "ma10": ma[10] * ratio, "ma20": ma[20] * ratio, "ma60": ma[60] * ratio, "align": align,
            "power": 100 * (ma[5] - ma[40]) / ma[40], "wind": wind, "hist": hist[n], "rsi": rsi14(c), "pos60": pos60,
            "volr": volr, "hi20": x / max(c[n - 19:]) - 1, "redk": red, "tags": tags, "stop20": ma[20] * ratio, "stop7": p[n] * 0.93}


def confirm(d: dict | None) -> dict:
    """多重確認（只顯示）：均線不是空頭排列、個股強風或陣風、沒有跌破月線或爆量長黑。"""
    if not d:
        return {"ok": False, "miss": ["資料不足"]}
    miss = []
    if d["align"] == "空頭排列":
        miss.append("均線空頭排列")
    if d["wind"] not in ("強風", "陣風"):
        miss.append("個股" + d["wind"])
    miss += [t for t in d["tags"] if t in BEARISH]
    return {"ok": not miss, "miss": miss}


def pool_wind(C: pd.DataFrame) -> dict | None:
    """母池等權代理（非大盤）：每天有今昨收盤者的平均報酬累乘成指數，看風度與循環。C＝還原收盤（日×檔）。"""
    C = C.dropna(how="all")
    C = C[sorted(C.columns, key=str)]                       # 與手機版相同：依代碼順序加總
    if len(C) < 40:
        return None
    v = C.to_numpy(float)
    idx = [1.0]
    for k in range(1, len(v)):
        rs = [v[k, j] / v[k - 1, j] - 1 for j in range(v.shape[1])
              if np.isfinite(v[k, j]) and np.isfinite(v[k - 1, j]) and v[k, j] > 0 and v[k - 1, j] > 0]
        idx.append(idx[-1] * (1 + (_sum(rs) / len(rs) if rs else 0.0)))
    hist = macd_hist(idx)
    N = len(idx)
    ma20 = [None] * N
    for k in range(19, N):
        ma20[k] = _mean(idx[k - 19:k + 1])
    winds = [wind_of(idx[k] >= ma20[k], hist[k] > hist[k - 1]) if ma20[k] is not None and k >= 1 else "" for k in range(N)]
    last = list(range(max(19, N - 15), N))
    above = _sum(1.0 if idx[k] >= ma20[k] else 0.0 for k in last) / len(last)
    up = ma20[N - 1] >= ma20[N - 2]
    cycle = "強風循環" if above >= 0.6 and up else "無風循環" if above <= 0.4 and not up else "循環交界"
    dates = [str(pd.Timestamp(d).date()) for d in C.index]
    return {"wind": winds[-1], "cycle": cycle, "above": above, "seq": [[dates[k], winds[k]] for k in last],
            "index": idx[-1], "ma20": ma20[-1], "hist": hist[-1], "basis": "母池等權代理（非大盤）"}


def from_feed(f, sym: str) -> dict | None:
    """Feed（daily_data）裡某一檔的最新細節；o 是還原開盤，紅 K 比還原收盤。"""
    c = f.c[sym].to_numpy(float).tolist()
    p = f.raw[sym].to_numpy(float).tolist()
    o = f.o[sym].to_numpy(float).tolist()
    a = f.amount[sym].to_numpy(float).tolist()
    keep = [k for k in range(len(c)) if math.isfinite(c[k])]
    if len(keep) < WINDOW or keep[-1] != len(c) - 1:
        return None
    tail = keep[-WINDOW:]
    if tail[-1] - tail[0] != WINDOW - 1:                    # 近 121 日中間有缺價 → 不給細節
        return None
    return stock([c[k] for k in tail], [p[k] for k in tail], [o[k] for k in tail], [a[k] for k in tail])
