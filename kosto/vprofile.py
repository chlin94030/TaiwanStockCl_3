"""v3.42 分價量（Volume Profile）：哪個價位成交最多 → 支撐、壓力、套牢區。

三種來源，畫面上都會標明：
1. 近 N 日分價量（估算）：用每日 K 線，把當天的成交量平均分配到當天最高～最低之間的價格格子。
   不是逐筆資料，但足以看出「大量成交區」在哪裡；紅＝收紅的日子、綠＝收黑的日子。
2. 今日分價量（富果，真實）：使用者自己的 FUGLE_API_KEY → /intraday/volumes，含外盤（主動買）／內盤（主動賣）。
3. 今日分價量（分時估算）：沒有金鑰時用 1～2 分鐘分時 K 線，量記在該分鐘收盤價；價格比上一筆高算外盤、低算內盤（tick rule）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PERIODS = {"1個月": 21, "3個月": 63, "6個月": 126, "1年": 250}
VALUE_AREA = 0.70


def _edges(lo: float, hi: float, bins: int, tick: float | None = None) -> np.ndarray:
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        hi = lo * 1.01 + 1e-6 if np.isfinite(lo) else 1.0
    if tick and tick > 0:
        n = int(np.ceil((hi - lo) / tick)) + 1
        if n <= bins * 1.5:                               # 價位不多 → 一個升降單位一格
            start = np.floor(lo / tick) * tick - tick / 2
            return start + tick * np.arange(n + 2)
    return np.linspace(lo, hi, bins + 1)


def value_area(vol: np.ndarray, frac: float = VALUE_AREA) -> tuple[int, int, int]:
    """(POC 格, 價值區下緣格, 上緣格)：從最大量的格子往兩邊擴張，直到包含 frac 的成交量。"""
    v = np.nan_to_num(np.asarray(vol, float))
    if v.sum() <= 0:
        return 0, 0, max(len(v) - 1, 0)
    poc = int(np.argmax(v))
    lo = hi = poc
    tot, acc = v.sum(), v[poc]
    while acc < frac * tot and (lo > 0 or hi < len(v) - 1):
        a = v[lo - 1] if lo > 0 else -1
        b = v[hi + 1] if hi < len(v) - 1 else -1
        if b >= a:
            hi += 1
            acc += v[hi]
        else:
            lo -= 1
            acc += v[lo]
    return poc, lo, hi


def _finish(edges, up, dn, close, src: str, note: str, extra: dict | None = None) -> dict:
    vol = up + dn
    poc, a, b = value_area(vol)
    centers = (edges[:-1] + edges[1:]) / 2
    tot = float(vol.sum())
    above = float(vol[centers > close].sum()) / tot if tot > 0 and np.isfinite(close) else np.nan
    below = float(vol[centers < close].sum()) / tot if tot > 0 and np.isfinite(close) else np.nan
    out = {"edges": edges, "centers": centers, "up": up, "dn": dn, "vol": vol, "poc": float(centers[poc]),
           "val": float(edges[a]), "vah": float(edges[b + 1]), "close": float(close) if np.isfinite(close) else np.nan,
           "above": above, "below": below, "total": tot, "src": src, "note": note}
    if extra:
        out.update(extra)
    return out


def from_daily(df: pd.DataFrame, days: int = 63, bins: int = 40, tick: float | None = None) -> dict | None:
    """近 days 日分價量（估算）。df：日 K（open high low close volume）。"""
    if df is None or df.empty or "volume" not in df:
        return None
    d = df.tail(days)
    d = d[(d["high"] > 0) & (d["low"] > 0) & (d["volume"] > 0)]
    if len(d) < 3:
        return None
    lo, hi = float(d["low"].min()), float(d["high"].max())
    edges = _edges(lo, hi, bins, tick)
    nb = len(edges) - 1
    up, dn = np.zeros(nb), np.zeros(nb)
    for o, h, l, c, v in d[["open", "high", "low", "close", "volume"]].to_numpy(float):
        if h - l <= 1e-12:
            i = int(np.clip(np.searchsorted(edges, c, side="right") - 1, 0, nb - 1))
            w = np.zeros(nb)
            w[i] = 1.0
        else:
            ov = np.clip(np.minimum(edges[1:], h) - np.maximum(edges[:-1], l), 0, None)
            w = ov / ov.sum() if ov.sum() > 0 else np.zeros(nb)
        (up if c >= o else dn)[:] += w * v
    note = f"近 {len(d)} 個交易日，每天的成交量平均分到當天高低價之間（估算，非逐筆）；紅＝收紅日、綠＝收黑日"
    return _finish(edges, up, dn, float(d["close"].iloc[-1]), "daily", note,
                   {"days": len(d), "start": pd.Timestamp(d.index[0]), "end": pd.Timestamp(d.index[-1])})


def from_intraday(d: dict | None, tick: float | None = None, bins: int = 40, vol_div: float = 1000.0) -> dict | None:
    """今日分價量（分時估算）：d＝kosto.intraday 的分時資料（v 價、vol 量；Yahoo 的量是股數，vol_div＝1000 換成張）。外盤／內盤用 tick rule 估。"""
    if not d or len(d.get("v", [])) < 3:
        return None
    px = np.asarray(d["v"], float)
    vol = np.nan_to_num(np.asarray(d.get("vol", np.zeros_like(px)), float)) / vol_div
    m = np.isfinite(px) & (vol > 0)
    if m.sum() < 3:
        return None
    px, vol = px[m], vol[m]
    edges = _edges(float(px.min()), float(px.max()), bins, tick)
    nb = len(edges) - 1
    idx = np.clip(np.searchsorted(edges, px, side="right") - 1, 0, nb - 1)
    side = np.sign(np.diff(np.r_[px[0], px]))
    for i in range(1, len(side)):                         # 平盤延續上一筆方向
        if side[i] == 0:
            side[i] = side[i - 1]
    up = np.bincount(idx, weights=np.where(side >= 0, vol, 0), minlength=nb).astype(float)
    dn = np.bincount(idx, weights=np.where(side < 0, vol, 0), minlength=nb).astype(float)
    note = "今日分時 K 線估算：量記在該分鐘收盤價；比上一分鐘高算外盤（紅）、低算內盤（綠）"
    return _finish(edges, up, dn, float(d.get("last", px[-1])), "intraday", note)


def from_fugle(payload: dict | None, close: float | None = None) -> dict | None:
    """富果 /intraday/volumes：data[].price, volume, volumeAtBid（內盤）, volumeAtAsk（外盤）。"""
    rows = (payload or {}).get("data") or []
    rows = [r for r in rows if isinstance(r, dict) and r.get("price") is not None]
    if not rows:
        return None
    rows.sort(key=lambda r: float(r["price"]))
    p = np.array([float(r["price"]) for r in rows])
    v = np.array([float(r.get("volume") or 0) for r in rows])
    ask = np.array([float(r.get("volumeAtAsk") or 0) for r in rows])
    bid = np.array([float(r.get("volumeAtBid") or 0) for r in rows])
    rest = np.clip(v - ask - bid, 0, None)               # 開盤第一筆不分內外盤 → 另列
    if len(p) > 1:
        gaps = np.diff(p)
        half = np.r_[gaps[0], gaps] / 2
        edges = np.r_[p - half, p[-1] + half[-1]]
    else:
        edges = np.array([p[0] * 0.999, p[0] * 1.001])
    c = float(close) if close is not None and np.isfinite(close) else float(p[np.argmax(v)])
    out = _finish(edges, ask, bid, c, "fugle", "富果即時分價量表（真實逐筆累計）：紅＝外盤（主動買）、綠＝內盤（主動賣）",
                  {"rest": rest, "prices": p})
    out["vol"] = v
    poc, a, b = value_area(v)
    out.update({"poc": float(p[poc]), "val": float(edges[a]), "vah": float(edges[b + 1])})
    tot = v.sum()
    out["above"] = float(v[p > c].sum() / tot) if tot > 0 else np.nan
    out["below"] = float(v[p < c].sum() / tot) if tot > 0 else np.nan
    out["total"] = float(tot)
    out["buy_share"] = float(ask.sum() / (ask.sum() + bid.sum())) if ask.sum() + bid.sum() > 0 else np.nan
    return out


def fetch_fugle(symbol: str, key: str, base: str, timeout: float = 5.0, session=None) -> dict | None:
    import requests
    s = session or requests.Session()
    try:
        r = s.get(f"{base}/intraday/volumes/{symbol}", headers={"X-API-KEY": key}, timeout=timeout)
        if r.status_code != 200:
            return None
        return r.json()
    except (requests.RequestException, ValueError):
        return None


def read(p: dict | None) -> list[str]:
    """白話判讀（3 句以內）。"""
    if not p or not np.isfinite(p.get("close", np.nan)):
        return []
    from .ui import price as P
    c, poc, val, vah = p["close"], p["poc"], p["val"], p["vah"]
    when = "今天" if p.get("src") in ("fugle", "intraday") else "這段期間"
    out = []
    if c > vah:
        out.append(f"現價在大量成交區（{P(val)}～{P(vah)}）之上：下方的大量區是支撐，跌回 {P(vah)} 附近要看守不守得住。")
    elif c < val:
        out.append(f"現價在大量成交區（{P(val)}～{P(vah)}）之下：上方是套牢區，反彈到 {P(val)} 附近容易遇到解套賣壓。")
    else:
        out.append(f"現價在大量成交區（{P(val)}～{P(vah)}）裡面：多空在這裡換手，方向要等脫離這個區間。")
    if np.isfinite(p.get("above", np.nan)):
        a = p["above"]
        out.append(f"{when}有 {a * 100:.0f}% 的成交量在現價之上（{'套牢量大、上檔壓力重' if a >= 0.6 else '上檔壓力不大' if a <= 0.25 else '上下檔量差不多'}）；"
                   f"最大量價位（POC）{P(poc)}。")
    if np.isfinite(p.get("buy_share", np.nan)):
        b = p["buy_share"]
        out.append(f"今天外盤（主動買）占 {b * 100:.0f}%，{'買方較積極' if b >= 0.55 else '賣方較積極' if b <= 0.45 else '買賣力道接近'}。")
    return out
