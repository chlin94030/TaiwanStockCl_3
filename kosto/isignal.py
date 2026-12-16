"""v3.43 盤中即時訊號（看盤 App 的「今日盤中訊號：目前累計成立 N 訊號」）。

用今天的分時（Yahoo 1～2 分 K＋證交所即時價）和前幾天的日 K，找出每個訊號「第一次成立」的時間：
漲幅／跌幅超過 3%、突破／跌破昨收、突破昨高／跌破昨低、突破／跌破 3 日與 5 日高低、長紅棒／長黑棒 3%（距開盤）、
突破昨量、突破 3 日大量、漲停／跌停。
v3.44 加：長上影線／長下影線 3%（從盤中高點回落／從低點拉回 ≥ 昨收 3%）、漲停打開／跌停打開、
突破／跌破 5MA（今天的 5 日均線含現價）、突破 5／20／60 日大量。

* 時間是分 K 的時間（最細到分鐘；證交所即時價補上的點會更細），不是逐筆成交。
* 「還有效」：偏多訊號現價仍在觸發價之上、偏空訊號仍在之下；失效的在畫面上變灰。
* 只做提示，沒有回測，不進模型。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = {"up3": ("漲幅超過3%", "bull"), "dn3": ("跌幅超過3%", "bear"),
          "x_prev_up": ("突破昨收", "bull"), "x_prev_dn": ("跌破昨收", "bear"),
          "x_yh": ("突破昨高", "bull"), "x_yl": ("跌破昨低", "bear"),
          "x_h3": ("突破3日高", "bull"), "x_l3": ("跌破3日低", "bear"),
          "x_h5": ("突破5日高", "bull"), "x_l5": ("跌破5日低", "bear"),
          "long_red": ("長紅棒3%", "bull"), "long_black": ("長黑棒3%", "bear"),
          "vol_y": ("突破昨量", "vol"), "vol_3": ("突破3日大量", "vol"),
          "limit_up": ("漲停", "bull"), "limit_dn": ("跌停", "bear"),
          "upper3": ("長上影線3%", "bear"), "lower3": ("長下影線3%", "bull"),
          "lu_open": ("漲停打開", "bear"), "ld_open": ("跌停打開", "bull"),
          "x_ma5_up": ("突破5MA", "bull"), "x_ma5_dn": ("跌破5MA", "bear"),
          "vol_5": ("突破5日大量", "vol"), "vol_20": ("突破20日大量", "vol"), "vol_60": ("突破60日大量", "vol")}
STYLE = {"bull": "#f0464b", "bear": "#16a35f", "vol": "#e9a23b", "stale": "#64748b"}


def levels(daily: pd.DataFrame, today, prev_close: float) -> dict:
    """前幾天的參考價位（不含今天）。今天是除權息日時，用「今天平盤 ÷ 昨天收盤」把過去的價位等比例換算。"""
    out = {}
    if daily is None or daily.empty:
        return out
    d = daily[pd.DatetimeIndex(daily.index).date < pd.Timestamp(today).date()] if today is not None else daily
    d = d[d["close"] > 0]
    if d.empty:
        return out
    k = 1.0
    yc = float(d["close"].iloc[-1])
    if prev_close and np.isfinite(prev_close) and yc > 0 and abs(prev_close / yc - 1) > 0.002:
        k = prev_close / yc
    out["yh"], out["yl"] = float(d["high"].iloc[-1]) * k, float(d["low"].iloc[-1]) * k
    out["h3"], out["l3"] = float(d["high"].tail(3).max()) * k, float(d["low"].tail(3).min()) * k
    out["h5"], out["l5"] = float(d["high"].tail(5).max()) * k, float(d["low"].tail(5).min()) * k
    if len(d) >= 4:
        out["m4"] = float(d["close"].tail(4).mean()) * k            # 現價 > 前 4 天收盤平均 ⇔ 現價站上今天的 5MA
    if "volume" in d:
        out["vy"] = float(d["volume"].iloc[-1])
        for n in (3, 5, 20, 60):
            if len(d) >= n:
                out[f"v{n}"] = float(d["volume"].tail(n).max())
    out["adj"] = k
    return out


def events(d: dict | None, lv: dict, live_volume: float | None = None, vol_div: float = 1000.0) -> list[dict]:
    """每個訊號第一次成立的時間與價格。d＝kosto.intraday 的分時（t, v, vol, prev, open）。量用張。"""
    if not d or len(d.get("v", [])) < 1:
        return []
    t = pd.DatetimeIndex(d["t"])
    px = np.asarray(d["v"], float)
    vol = np.nan_to_num(np.asarray(d.get("vol", np.zeros_like(px)), float)) / vol_div
    cum = np.cumsum(vol)
    if live_volume is not None and np.isfinite(live_volume) and len(cum) and live_volume > cum[-1]:
        cum[-1] = live_volume                              # 證交所的累計量比分 K 加總準
    prev = float(d.get("prev", np.nan))
    opn = float(d.get("open", px[0]))
    if not np.isfinite(prev) or prev <= 0:
        return []
    from .ta import limit_prices
    lu, ld = limit_prices(prev)
    out, seen = [], set()

    def hit(key, i, level=None):
        if key in seen:
            return
        seen.add(key)
        nm, kind = LABELS[key]
        out.append({"key": key, "label": nm, "kind": kind, "time": t[i], "price": float(px[i]),
                    "level": float(level) if level is not None else float(px[i])})
    for i in range(len(px)):
        p = px[i]
        if not np.isfinite(p):
            continue
        pp = px[i - 1] if i > 0 and np.isfinite(px[i - 1]) else opn
        if p >= prev * 1.03:
            hit("up3", i, prev * 1.03)
        if p <= prev * 0.97:
            hit("dn3", i, prev * 0.97)
        if pp <= prev < p:
            hit("x_prev_up", i, prev)
        if pp >= prev > p:
            hit("x_prev_dn", i, prev)
        for key, lk, up in (("x_yh", "yh", True), ("x_yl", "yl", False), ("x_h3", "h3", True), ("x_l3", "l3", False),
                            ("x_h5", "h5", True), ("x_l5", "l5", False)):
            L = lv.get(lk)
            if L is not None and np.isfinite(L) and ((p > L) if up else (p < L)):
                hit(key, i, L)
        if (p - opn) / prev >= 0.03:
            hit("long_red", i, opn + 0.03 * prev)
        if (p - opn) / prev <= -0.03:
            hit("long_black", i, opn - 0.03 * prev)
        if lv.get("vy") and cum[i] > lv["vy"]:
            hit("vol_y", i)
        if lv.get("v3") and cum[i] > lv["v3"]:
            hit("vol_3", i)
        if np.isfinite(lu) and p >= lu - 1e-9:
            hit("limit_up", i, lu)
        if np.isfinite(ld) and p <= ld + 1e-9:
            hit("limit_dn", i, ld)
        if "limit_up" in seen and np.isfinite(lu) and p < lu - 1e-9:
            hit("lu_open", i, lu)
        if "limit_dn" in seen and np.isfinite(ld) and p > ld + 1e-9:
            hit("ld_open", i, ld)
        hh, ll = np.nanmax(px[:i + 1]), np.nanmin(px[:i + 1])
        if hh - p >= 0.03 * prev:
            hit("upper3", i)
        if p - ll >= 0.03 * prev:
            hit("lower3", i)
        m4 = lv.get("m4")
        if m4 is not None and np.isfinite(m4):
            p0 = pp if i > 0 else prev                     # 開盤就跳空站上／跌破也算
            if p0 <= m4 < p:
                hit("x_ma5_up", i, m4)
            if p0 >= m4 > p:
                hit("x_ma5_dn", i, m4)
        for n in (5, 20, 60):
            if lv.get(f"v{n}") and cum[i] > lv[f"v{n}"]:
                hit(f"vol_{n}", i)
    last = float(px[np.isfinite(px)][-1]) if np.isfinite(px).any() else np.nan
    for e in out:                                          # 還有效？
        if e["kind"] == "bull":
            e["valid"] = bool(last >= e["level"] - 1e-9)
        elif e["kind"] == "bear":
            e["valid"] = bool(last <= e["level"] + 1e-9)
        else:
            e["valid"] = True
    return out


def latest(evs: list[dict]) -> dict | None:
    """卡片的「即時強弱」：最新一個還有效的訊號（價格訊號優先於量），沒有就最新一個。"""
    if not evs:
        return None
    ok = [e for e in evs if e["valid"] and e["kind"] != "vol"] or [e for e in evs if e["valid"]] or evs
    return max(ok, key=lambda e: e["time"])


def vwap(d: dict | None) -> np.ndarray | None:
    """均價線：累計（價 × 量）÷ 累計量。"""
    if not d or len(d.get("v", [])) < 2:
        return None
    px = np.asarray(d["v"], float)
    vol = np.nan_to_num(np.asarray(d.get("vol", np.zeros_like(px)), float))
    if vol.sum() <= 0:
        return None
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.cumsum(np.nan_to_num(px) * vol) / np.cumsum(vol)
    w[np.cumsum(vol) <= 0] = np.nan
    return w


def tag(e: dict, small: bool = False) -> str:
    from .ui import esc
    col = STYLE["stale"] if not e.get("valid", True) else STYLE[e["kind"]]
    fs = "11px" if small else "12px"
    return (f"<span style='display:inline-block;border:1.5px solid {col};color:{col};border-radius:6px;padding:0 7px;"
            f"font-size:{fs};font-weight:700;margin:1px 4px 1px 0;white-space:nowrap'>{esc(e['label'])}</span>")


def timeline_html(evs: list[dict]) -> str:
    """依時間倒序，同一分鐘的訊號放同一列（看盤 App 的訊號列表）。"""
    if not evs:
        return "<div class='kq-muted'>今天還沒有成立的盤中訊號。</div>"
    rows = {}
    for e in evs:
        rows.setdefault(e["time"], []).append(e)
    h = [f"<div style='font-weight:700;margin-bottom:4px'>今日盤中訊號：目前累計成立 <span style='color:#e9a23b'>{len(evs)}</span> 訊號</div>"]
    for k, tm in enumerate(sorted(rows, reverse=True)):
        bg = "background:color-mix(in srgb,#e9a23b 10%,transparent);" if k == 0 else ""
        h.append(f"<div style='display:flex;gap:10px;align-items:center;padding:6px 8px;border-bottom:1px solid var(--line2);{bg}'>"
                 f"<span class='kq-mono' style='min-width:62px;color:var(--muted)'>{pd.Timestamp(tm):%H:%M:%S}</span>"
                 f"<span>{''.join(tag(e) for e in rows[tm])}</span></div>")
    h.append("<div class='kq-muted' style='margin-top:4px'>灰色＝已經失效（偏多訊號現價又跌回觸發價以下、偏空訊號又漲回以上）。"
             "時間為分 K 時間；盤中訊號只是事件提示，未經回測，不進模型。</div>")
    return "".join(h)
