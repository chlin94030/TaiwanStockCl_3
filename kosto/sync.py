"""v3.35 台美同步走勢：台股大盤與美股主要指數（期貨＋夜盤）放在同一條台北時間軸上（docs/v3.35_notes.md）。

* 時間軸＝台北時間「最近 24 小時」（可選 48 小時），每一列一個商品、各自的刻度，縱軸＝相對 24 小時前的漲跌 %。
* 背景色帶（全部列共用）：台股盤中 09:00～13:30；美股正規盤 09:30～16:00（美東）；美股夜盤 21:00～04:00（美東，
  2026-12-07 起 Nasdaq／NYSE Arca）；期貨每天 17:00～18:00（美東）休息一小時，其餘約 23 小時都在交易。
  夏令／冬令由時區自動換算（冬令：美股正規盤＝台北 22:30～05:00，夜盤＝台北 10:00～17:00）。
* 重疊時段＝台股盤中 × 美股夜盤（冬令台北 10:00～13:30）：美國的價格和台股同時在動，這一段最能看出誰帶誰。
資料：Yahoo chart API 5 分 K（includePrePost），經 kosto/netsafe.get_json（重試＋主機切換＋上一筆備援）。
只顯示，不進模型。
"""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import netsafe as NS
from . import sessions as SS

TPE, ET = ZoneInfo("Asia/Taipei"), ZoneInfo("America/New_York")
# (鍵, Yahoo 代號, 中文, 類別)；類別 tw＝台股時段、fut＝期貨約 23 小時、us＝美股（含盤前盤後與夜盤）
INDEX = [("TWII", "^TWII", "加權指數", "tw"), ("TX", "TAIFEX:TX", "台指期（近月，日盤＋夜盤）", "fut"),              # v3.38 台指期
         ("NQ", "NQ=F", "那斯達克 100 期貨", "fut"), ("ES", "ES=F", "標普 500 期貨", "fut"),
         ("YM", "YM=F", "道瓊期貨", "fut"), ("SOXX", "SOXX", "費城半導體 ETF", "us"), ("TSM", "TSM", "台積電 ADR", "us")]
STOCKS_TW = [("2330", "台積電"), ("2317", "鴻海"), ("2454", "聯發科"), ("2308", "台達電"), ("2382", "廣達"), ("3231", "緯創")]
STOCKS_US = [("NVDA", "輝達"), ("TSM", "台積電 ADR"), ("AAPL", "蘋果"), ("AVGO", "博通"), ("AMD", "超微"), ("MSFT", "微軟")]
PAIRS = [("2330", "TSM", "台積電 vs 台積電 ADR"), ("2317", "AAPL", "鴻海 vs 蘋果"), ("2454", "NVDA", "聯發科 vs 輝達")]
BAND = {"tw": ("台股盤中", "rgba(56,140,255,.16)"), "us": ("美股正規盤", "rgba(168,85,247,.14)"),
        "on": ("美股夜盤", "rgba(148,163,184,.12)"), "brk": ("期貨休息", "rgba(100,116,139,.22)")}


def yahoo_sym(code: str, board: str = "") -> str:
    """台股代號 → Yahoo（上櫃 .TWO、其餘 .TW）；美股原樣。"""
    c = str(code).strip().upper()
    if c.isdigit() or (len(c) >= 4 and c[:4].isdigit()):
        return c + (".TWO" if str(board).lower() in ("tpex", "otc", "上櫃") else ".TW")
    return c


def parse(payload: dict) -> dict | None:
    """Yahoo chart → {"s": 台北時間（不帶時區）的價格序列, "prev": 前一個正規收盤, "price", "time"}。"""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        return None
    m = res[0] or {}
    meta = m.get("meta") or {}
    ts = m.get("timestamp") or []
    q = (((m.get("indicators") or {}).get("quote") or [{}])[0]) or {}
    cl = (list(q.get("close") or []) + [None] * len(ts))[:len(ts)]
    s = pd.Series([np.nan if c is None else float(c) for c in cl],
                  index=pd.to_datetime(ts, unit="s", utc=True).tz_convert(TPE).tz_localize(None), dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    s = s[s > 0]
    if s.empty:
        return None
    prev = meta.get("regularMarketPreviousClose") or meta.get("previousClose") or meta.get("chartPreviousClose")
    try:
        prev = float(prev)
    except (TypeError, ValueError):
        prev = np.nan
    return {"s": s, "prev": prev, "price": float(s.iloc[-1]), "time": s.index[-1]}


def fetch(sym: str, rng: str = "5d", timeout: float = 5) -> dict | None:
    """抓 5 分 K；失敗時回傳上一筆成功的資料（標 stale 秒數）。TAIFEX:TX＝台指期（期交所 MIS，kosto/taifex.py）。"""
    if sym.startswith("TAIFEX:"):
        from .taifex import sync_data
        return sync_data()
    key = f"sync:{sym}:{rng}"
    try:
        d = parse(NS.yahoo_chart(sym, {"range": rng, "interval": "5m", "includePrePost": "true"}, timeout=timeout))
        if d:
            NS.remember(key, d)
            return {**d, "stale": 0}
    except Exception:  # noqa: BLE001
        pass
    d, age = NS.recall(key)
    return {**d, "stale": age} if d else None


def fetch_many(syms, rng: str = "5d", fetcher=None) -> dict:
    f = fetcher or (lambda s: fetch(s, rng))
    syms = list(dict.fromkeys(syms))
    with ThreadPoolExecutor(max_workers=min(8, len(syms) or 1)) as ex:
        return {s: d for s, d in zip(syms, ex.map(lambda x: _safe(f, x), syms)) if d}


def _safe(f, x):
    try:
        return f(x)
    except Exception:  # noqa: BLE001
        return None


def sessions(start: pd.Timestamp, end: pd.Timestamp) -> list[dict]:
    """[start, end]（台北時間、不帶時區）內的交易時段色帶：[{kind, a, b, label}]。"""
    out = []
    d0, d1 = (start - pd.Timedelta(days=2)).date(), (end + pd.Timedelta(days=1)).date()
    day = d0
    to_tpe = lambda d, h, m, tz: pd.Timestamp(dt.datetime.combine(d, dt.time(h, m), tz).astimezone(TPE).replace(tzinfo=None))  # noqa: E731
    while day <= d1:
        if SS.is_open(day):                                           # 台股開盤日（v3.50.0 國定假日不畫色帶）
            out.append({"kind": "tw", "a": pd.Timestamp(dt.datetime.combine(day, dt.time(9, 0))), "b": pd.Timestamp(dt.datetime.combine(day, dt.time(13, 30)))})
        if SS.is_open(day, "US"):                                     # 美東當天的正規盤；感恩節隔天、平安夜提早收
            a, b = SS.hours("US", day)
            out.append({"kind": "us", "a": to_tpe(day, a // 60, a % 60, ET), "b": to_tpe(day, b // 60, b % 60, ET)})
        if day.weekday() < 5:
            out.append({"kind": "brk", "a": to_tpe(day, 17, 0, ET), "b": to_tpe(day, 18, 0, ET)})          # 期貨休息一小時
        if SS.is_open(day + dt.timedelta(days=1), "US"):              # 美東晚上 21:00 開夜盤：隔天美股有開才有（和 overnight.py 同一條規則）
            out.append({"kind": "on", "a": to_tpe(day, 21, 0, ET), "b": to_tpe(day + dt.timedelta(days=1), 4, 0, ET)})
        day += dt.timedelta(days=1)
    for o in out:
        o["label"] = BAND[o["kind"]][0]
    return sorted([o for o in out if o["b"] > start and o["a"] < end], key=lambda o: o["a"])


def overlap(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """台股盤中 × 美股夜盤的重疊時段。"""
    ss = sessions(start, end)
    tw = [(o["a"], o["b"]) for o in ss if o["kind"] == "tw"]
    on = [(o["a"], o["b"]) for o in ss if o["kind"] == "on"]
    return [(max(a, c), min(b, d)) for a, b in tw for c, d in on if min(b, d) > max(a, c)]


def window(now: pd.Timestamp, hours: int = 24) -> tuple[pd.Timestamp, pd.Timestamp]:
    now = pd.Timestamp(now)
    now = now.tz_convert(TPE).tz_localize(None) if now.tzinfo else now
    return now - pd.Timedelta(hours=hours), now


def frame(d: dict | None, start: pd.Timestamp, end: pd.Timestamp) -> dict | None:
    """視窗內的漲跌 %（基準＝視窗起點前最後一筆，沒有就用視窗內第一筆）＋各時段的漲跌。"""
    if not d:
        return None
    s = d["s"]
    w = s[(s.index >= start) & (s.index <= end)]
    if w.empty:
        return None
    before = s[s.index < start]
    base = float(before.iloc[-1]) if len(before) else float(w.iloc[0])
    pct = gapped((w / base - 1) * 100)
    prev = d.get("prev")
    day = (float(w.iloc[-1]) / prev - 1) if prev and np.isfinite(prev) and prev > 0 else np.nan
    return {"pct": pct, "last": float(w.iloc[-1]), "time": w.index[-1], "chg": float(w.iloc[-1] / base - 1), "day": day,
            "stale": d.get("stale", 0) or 0, "n": int(len(w))}


def digits_of(px) -> int:
    """價格小數位：≥10000 → 0、≥1000 → 1（指數、期貨），其他 2（ETF、股票）。"""
    try:
        v = abs(float(px))
    except (TypeError, ValueError):
        return 2
    return 0 if v >= 10000 else 1 if v >= 1000 else 2


def quote_txt(px, chg, digits: int | None = None, arrow: bool = True) -> str:
    """v3.38 統一列法（純文字）：價格 ▲漲跌點 (漲跌幅%)；chg＝相對前一收盤的比例。"""
    try:
        px, chg = float(px), float(chg)
    except (TypeError, ValueError):
        return "–"
    if not (np.isfinite(px) and np.isfinite(chg)):
        return f"{px:,.{digits_of(px) if digits is None else digits}f}" if np.isfinite(px) else "–"
    dg = digits_of(px) if digits is None else digits
    pts = px - px / (1 + chg)
    a = ("▲" if chg > 0 else "▼" if chg < 0 else "") if arrow else ("+" if chg > 0 else "−" if chg < 0 else "")
    pdg = max(dg, 2) if abs(pts) < 1 else dg
    return f"{px:,.{dg}f} {a}{abs(pts):,.{pdg}f} ({abs(chg) * 100:.2f}%)"


def gapped(s: pd.Series, gap_min: int = 30) -> pd.Series:
    """休市時段不要畫成一條直線：相鄰兩筆相隔超過 gap_min 分鐘就插一個空值，讓線斷開。"""
    if len(s) < 2:
        return s
    dt_ = s.index.to_series().diff() > pd.Timedelta(minutes=gap_min)
    if not dt_.any():
        return s
    holes = pd.Series(np.nan, index=s.index[dt_.to_numpy()] - pd.Timedelta(minutes=1))
    return pd.concat([s, holes]).sort_index()


def seg_change(d: dict | None, a: pd.Timestamp, b: pd.Timestamp) -> float:
    """某一時段（例如台股盤中）內的漲跌：時段開始前最後一筆 → 時段內最後一筆。"""
    if not d:
        return np.nan
    s = d["s"]
    pre, inn = s[s.index <= a], s[(s.index > a) & (s.index <= b)]
    if pre.empty or inn.empty:
        return np.nan
    return float(inn.iloc[-1] / pre.iloc[-1] - 1)


def table(data: dict, items, start, end) -> list[dict]:
    """每一列的數字：最新價、24 小時漲跌、今天（相對前一正規收盤）、台股盤中那一段、最近一次美股正規盤那一段。"""
    ss = sessions(start, end)
    tw = [o for o in ss if o["kind"] == "tw" and o["a"] <= end]
    us = [o for o in ss if o["kind"] == "us" and o["a"] <= end]
    out = []
    for key, sym, zh, kind in items:
        d = data.get(sym)
        f = frame(d, start, end)
        out.append({"key": key, "sym": sym, "zh": zh, "kind": kind, "ok": f is not None,
                    "last": f["last"] if f else np.nan, "chg24": f["chg"] if f else np.nan, "day": f["day"] if f else np.nan,
                    "acc": bool((d or {}).get("acc")),
                    "time": f["time"] if f else None, "stale": f["stale"] if f else 0,
                    "tw_seg": seg_change(d, tw[-1]["a"], min(tw[-1]["b"], end)) if tw else np.nan,
                    "us_seg": seg_change(d, us[-1]["a"], min(us[-1]["b"], end)) if us else np.nan})
    return out


def lead_note(rows: list[dict]) -> str:
    """一句話：美股正規盤那一段 vs 台股盤中那一段（只描述，不推論因果）。"""
    g = {r["key"]: r for r in rows}
    nq, tw = g.get("NQ"), g.get("TWII")
    if not nq or not tw or not np.isfinite(nq.get("us_seg", np.nan)) or not np.isfinite(tw.get("tw_seg", np.nan)):
        return ""
    same = np.sign(nq["us_seg"]) == np.sign(tw["tw_seg"])
    return (f"最近一次美股正規盤那指期 {nq['us_seg']:+.1%}，之後台股盤中加權 {tw['tw_seg']:+.1%}——"
            + ("方向一致。" if same else "方向相反（台股沒有跟著美股走，留意是自己的消息或資金面）。"))


def figure(data: dict, items, start, end, dark: bool = True, height_row: int = 120, show_bands: bool = True):
    """共用台北時間軸的多列走勢圖（Plotly）。items＝[(鍵, 代號, 中文, 類別)]。"""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    rows = [(k, s, z, kd, frame(data.get(s), start, end)) for k, s, z, kd in items]
    n = len(rows)
    ink = "#dcdde0" if dark else "#24262c"
    grid = "rgba(148,163,184,.16)" if dark else "rgba(15,23,42,.08)"
    titles = []
    for k, s, z, kd, f in rows:
        if f:
            col = "#d3262f" if f["chg"] > 0 else "#12804a" if f["chg"] < 0 else ink
            stale = f"（延遲 {f['stale'] / 60:.0f} 分）" if f["stale"] and f["stale"] > 300 else ""
            dcol = "#d3262f" if f["day"] > 0 else "#12804a" if f["day"] < 0 else ink
            q = quote_txt(f["last"], f["day"]) if np.isfinite(f["day"]) else f"{f['last']:,.{digits_of(f['last'])}f}"
            acc = "（App 累積的報價點）" if (data.get(s) or {}).get("acc") else ""
            titles.append(f"<b>{z}</b>  <span style='color:{dcol}'>{q}</span>  24h <span style='color:{col}'>{f['chg']:+.2%}</span>"
                          f"  <span style='font-size:11px'>{f['time']:%m/%d %H:%M}{stale}{acc}</span>")
        else:
            titles.append(f"<b>{z}</b>  <span style='font-size:11px'>（暫時沒有資料）</span>")
    fig = make_subplots(rows=n, cols=1, shared_xaxes=True, vertical_spacing=0.045 if n > 3 else 0.07, subplot_titles=titles)
    for i, (k, s, z, kd, f) in enumerate(rows, 1):
        if not f:
            continue
        p = f["pct"]
        col = "#d3262f" if f["chg"] > 0 else "#12804a" if f["chg"] < 0 else "#8b8f98"
        fig.add_trace(go.Scatter(x=p.index, y=p.values, mode="lines", line=dict(color=col, width=1.8), name=z, showlegend=False, connectgaps=False,
                                 hovertemplate=f"{z}<br>%{{x|%m/%d %H:%M}}<br>%{{y:+.2f}}%<extra></extra>"), row=i, col=1)
        fig.add_hline(y=0, line=dict(color=grid, width=1), row=i, col=1)
        fig.update_yaxes(ticksuffix="%", tickformat="+.1f", row=i, col=1, gridcolor=grid, zeroline=False, nticks=3)
    if show_bands:
        for o in sessions(start, end):
            a, b = max(o["a"], start), min(o["b"], end)
            fig.add_vrect(x0=a, x1=b, fillcolor=BAND[o["kind"]][1], line_width=0, layer="below", row="all", col=1)
        for a, b in overlap(start, end):
            fig.add_vrect(x0=a, x1=b, fillcolor="rgba(0,0,0,0)", line=dict(color="rgba(56,140,255,.9)", width=1, dash="dot"),
                          layer="above", row="all", col=1)
    fig.add_vline(x=end, line=dict(color="rgba(255,255,255,.55)" if dark else "rgba(0,0,0,.45)", width=1, dash="dash"))
    fig.update_xaxes(range=[start, end], gridcolor=grid, tickformat="%H:%M\n%m/%d", showspikes=True, spikemode="across",
                     spikethickness=1, spikecolor="rgba(148,163,184,.6)")
    fig.update_layout(height=max(240, height_row * n + 60), margin=dict(l=8, r=8, t=28, b=8), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(color=ink, size=12), hovermode="x unified")
    for a in fig.layout.annotations:
        a.update(x=0, xanchor="left", font=dict(size=13, color=ink))
    return fig


def adr_ok(prem) -> bool:
    """ADR 溢價合理範圍檢查（資料錯位或報價異常時不要顯示離譜的數字）。"""
    return prem is not None and np.isfinite(prem) and abs(prem) < 0.6


def legend_html() -> str:
    chips = "".join(f"<span class='kq-band' style='background:{c}'>{z}</span>" for z, c in (BAND["tw"], BAND["us"], BAND["on"], BAND["brk"]))
    return (f"<div class='kq-bands'>{chips}<span class='kq-band kq-band-ov'>台股盤中 × 美股夜盤（重疊）</span>"
            "<span class='kq-muted'>縱軸＝相對 24 小時前的漲跌；紅漲綠跌（台股習慣）</span></div>")
