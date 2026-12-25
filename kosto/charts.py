"""看盤圖（Plotly）：K 線＋均線＋布林通道＋成交量＋KD＋MACD＋三大法人＋融資券＋大戶持股。台股配色：漲紅跌綠。"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from .ta import MA_LINES

try:   # v3.32 全部圖表統一字型與色盤（各圖仍各自設定背景、格線）
    import plotly.io as pio
    pio.templates["kosto"] = go.layout.Template(layout=dict(
        font=dict(family="Archivo, 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif", size=12),
        hoverlabel=dict(font=dict(family="Archivo, 'Noto Sans TC', sans-serif", size=12), bordercolor="rgba(0,0,0,0)"),
        colorway=["#2743d3", "#e0a100", "#a3246f", "#159a90", "#d9632b", "#7f8fe8"],   # v3.49.9 圖表色盤（色弱驗證過；紅綠留給漲跌）
        title=dict(font=dict(size=15, family="'Noto Sans TC', 'PingFang TC', sans-serif")),
        legend=dict(font=dict(size=11.5)), xaxis=dict(showline=False, zeroline=False), yaxis=dict(zeroline=False)))
    pio.templates.default = "plotly+kosto"
except Exception:  # noqa: BLE001
    pass

UP, DOWN = "#d3262f", "#12804a"
THEME = {True: ("#111216", "#2a2d34", "#dcdde0", "#a3a6ad"), False: ("#ffffff", "#e8e9ec", "#24262c", "#5f636c")}   # v3.49.9 白紙
MA_COLOR = {5: "#e0a100", 10: "#d9632b", 20: "#2743d3", 40: "#7f8fe8", 50: "#159a90", 60: "#159a90", 120: "#a3246f", 200: "#8b8f98", 240: "#8b8f98"}
PANELS = {"volume": "成交量", "kd": "KD", "macd": "MACD", "inst": "三大法人", "margin": "融資券", "holders": "大戶持股", "power": "多空力道"}
PANEL_H = {"volume": 0.13, "kd": 0.12, "macd": 0.12, "inst": 0.14, "margin": 0.12, "holders": 0.11, "power": 0.13}


def kline(ind: pd.DataFrame, mas=(5, 20, 60), boll: bool = True, panels=("volume", "kd", "macd"),
          plan=None, bars: int = 120, height: int | None = None, title: str = "", dark: bool = True,
          unit: str = "張", vol_label: str = "成交量(張)", crosses: dict | None = None, exdiv=None,
          marks: bool = True) -> go.Figure:
    """crosses（v3.42）：techcard.cross_points() 的結果，在 KD／MACD 副圖標出黃金交叉（紅▲）與死亡交叉（綠▼）。
    v3.43：crosses["patterns"] 的 K 線型態標在主圖（紅框偏多、綠框偏空）；marks＝標出區間最高、最低價；exdiv＝除權息日（主圖底部「除」）。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    df = ind.tail(bars).copy()
    if df.empty:
        return go.Figure()
    panels = [p for p in panels if p in PANELS]
    if "holders" in panels and ("big400" not in df or df["big400"].notna().sum() == 0):
        panels.remove("holders")
    x = [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(df.index)]
    rows = 1 + len(panels)
    hs = [max(0.30, 1 - sum(PANEL_H[p] for p in panels))] + [PANEL_H[p] for p in panels]
    s = sum(hs)
    fig = make_subplots(rows=rows, cols=1, shared_xaxes=True, vertical_spacing=0.018, row_heights=[h / s for h in hs],
                        specs=[[{"secondary_y": p == "margin"}] for p in ["price"] + panels])
    fig.add_trace(go.Candlestick(x=x, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="K線", showlegend=False,
                                 increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
                                 decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN),
                                 hoverlabel=dict(namelength=0)), row=1, col=1)
    for n in mas:
        c = f"ma{n}"
        if c in df and df[c].notna().any():
            fig.add_trace(go.Scatter(x=x, y=df[c], name=MA_LINES.get(n, f"MA{n}"), mode="lines",
                                     line=dict(color=MA_COLOR.get(n, "#ccc"), width=1.2)), row=1, col=1)
    if boll and "bb_up" in df:
        fig.add_trace(go.Scatter(x=x, y=df["bb_up"], name="布林通道", mode="lines",
                                 line=dict(color="rgba(148,163,184,0.7)", width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=x, y=df["bb_dn"], showlegend=False, name="布林下軌", mode="lines", fill="tonexty",
                                 fillcolor="rgba(148,163,184,0.06)",
                                 line=dict(color="rgba(148,163,184,0.7)", width=1, dash="dot")), row=1, col=1)
    if plan is not None:
        for y, nm, col, dash in ((plan.buy_high, "買上", "#2743d3", "solid"), (plan.buy_low, "拉回", "#7f8fe8", "dot"),
                                 (plan.chase, "追價", "#e0a100", "dash"), (plan.alert, "警戒", "#a3246f", "dash")):
            if y and np.isfinite(y):
                fig.add_hline(y=y, line=dict(color=col, width=1, dash=dash), row=1, col=1,
                              annotation_text=f"{nm} {y:g}", annotation_position="top left",
                              annotation_font=dict(color=col, size=10), annotation_bgcolor=BG)
    if marks and len(df) >= 5:                              # v3.43 區間最高／最低
        ih, il = int(np.nanargmax(df["high"].to_numpy(float))), int(np.nanargmin(df["low"].to_numpy(float)))
        right = lambda i: i > len(df) * 0.6                # noqa: E731  靠右邊的點，文字放左邊
        fig.add_annotation(x=x[ih], y=float(df["high"].iloc[ih]), text=(f"{df['high'].iloc[ih]:,.2f}→" if right(ih) else f"←{df['high'].iloc[ih]:,.2f}"),
                           showarrow=False, xanchor="right" if right(ih) else "left", yanchor="bottom", font=dict(color=UP, size=11),
                           row=1, col=1)
        fig.add_annotation(x=x[il], y=float(df["low"].iloc[il]), text=(f"{df['low'].iloc[il]:,.2f}→" if right(il) else f"←{df['low'].iloc[il]:,.2f}"),
                           showarrow=False, xanchor="right" if right(il) else "left", yanchor="top", font=dict(color=DOWN, size=11),
                           row=1, col=1)
    pats = [p for p in ((crosses or {}).get("patterns") or []) if p[0] in set(x)][-8:]
    for xx, nm, bull, yy in pats:                          # v3.43 K 線型態
        col = UP if bull else DOWN
        fig.add_annotation(x=xx, y=yy, text=nm, showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=col,
                           ax=0, ay=28 if bull else -28, font=dict(color=col, size=10), bgcolor=BG, bordercolor=col, borderwidth=1,
                           borderpad=2, row=1, col=1)
    ex = [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(exdiv or [])]
    ex = [d for d in ex if d in set(x)]
    if ex:
        lo_ = float(np.nanmin(df["low"].to_numpy(float)))
        fig.add_trace(go.Scatter(x=ex, y=[lo_] * len(ex), mode="markers+text", text=["除"] * len(ex), textposition="bottom center",
                                 textfont=dict(size=9, color="#e0a100"), marker=dict(symbol="triangle-up", size=8, color="#e0a100"),
                                 name="除權息", showlegend=False, hovertemplate="%{x} 除權息<extra></extra>"), row=1, col=1)
    r, mrow = 2, None
    up = (df["close"] >= df["open"]).to_numpy()
    for p in panels:
        if p == "volume":
            fig.add_trace(go.Bar(x=x, y=df["volume"], showlegend=False, name=vol_label, marker_color=np.where(up, UP, DOWN),
                                 marker_line_width=0, opacity=0.85), row=r, col=1)
            if "vma20" in df:
                fig.add_trace(go.Scatter(x=x, y=df["vma20"], showlegend=False, name="20日均量", mode="lines",
                                         line=dict(color="#e0a100", width=1)), row=r, col=1)
        elif p == "kd":
            fig.add_trace(go.Scatter(x=x, y=df["k"], showlegend=False, name="K(9)", mode="lines", line=dict(color="#e0a100", width=1.2)), row=r, col=1)
            fig.add_trace(go.Scatter(x=x, y=df["d"], showlegend=False, name="D(9)", mode="lines", line=dict(color="#2743d3", width=1.2)), row=r, col=1)
            for lv in (20, 80):
                fig.add_hline(y=lv, line=dict(color=GRID, width=1, dash="dot"), row=r, col=1)
            _cross_marks(fig, crosses, ("kd_up", "kd_dn"), "KD", r, set(x))
        elif p == "macd":
            fig.add_trace(go.Bar(x=x, y=df["osc"], showlegend=False, name="OSC", marker_color=np.where(df["osc"] >= 0, UP, DOWN),
                                 marker_line_width=0, opacity=0.8), row=r, col=1)
            fig.add_trace(go.Scatter(x=x, y=df["dif"], showlegend=False, name="DIF", mode="lines", line=dict(color="#e0a100", width=1.2)), row=r, col=1)
            fig.add_trace(go.Scatter(x=x, y=df["dem"], showlegend=False, name="MACD", mode="lines", line=dict(color="#2743d3", width=1.2)), row=r, col=1)
            _cross_marks(fig, crosses, ("macd_up", "macd_dn"), "MACD", r, set(x))
        elif p == "inst":
            for col, nm, cc in (("foreign", "外資", "#2743d3"), ("trust", "投信", "#e0a100"), ("dealer", "自營商", "#159a90")):
                if col in df:
                    fig.add_trace(go.Bar(x=x, y=df[col], name=f"{nm}({unit})", marker_color=cc, marker_line_width=0), row=r, col=1)
        elif p == "margin":
            if "mbal" in df:
                fig.add_trace(go.Scatter(x=x, y=df["mbal"], showlegend=False, name=f"融資餘額({unit})", mode="lines",
                                         line=dict(color="#a3246f", width=1.4)), row=r, col=1, secondary_y=False)
            if "sbal" in df:
                fig.add_trace(go.Scatter(x=x, y=df["sbal"], showlegend=False, name=f"融券餘額({unit})", mode="lines",
                                         line=dict(color="#159a90", width=1.4)), row=r, col=1, secondary_y=True)
        elif p == "power" and "power" in df:              # v3.43 多空力道
            fig.add_trace(go.Bar(x=x, y=df["power"], showlegend=False, name="多空力道(5MA−40MA %)",
                                 marker_color=np.where(df["power"] >= 0, UP, DOWN), marker_line_width=0, opacity=0.85), row=r, col=1)
            _cross_marks(fig, crosses, ("power_up", "power_dn"), "多空力道", r, set(x))
        elif p == "holders":
            fig.add_trace(go.Scatter(x=x, y=df["big400"], showlegend=False, name="大戶≥400張(%)", mode="lines", connectgaps=True,
                                     line=dict(color="#e0a100", width=1.6, shape="hv")), row=r, col=1)
            if "retail50" in df:
                fig.add_trace(go.Scatter(x=x, y=df["retail50"], showlegend=False, name="散戶<50張(%)", mode="lines", connectgaps=True,
                                         line=dict(color="#8b8f98", width=1.2, shape="hv")), row=r, col=1)
        fig.update_yaxes(title_text=vol_label.split("(")[0] if p == "volume" else PANELS[p], title_font=dict(size=10, color=MUTED),
                         row=r, col=1)
        if p == "margin":
            mrow = r
        r += 1
    if "inst" in panels:
        fig.update_layout(barmode="relative")
    fig.update_xaxes(type="category", showgrid=False, rangeslider_visible=False, nticks=8, tickfont=dict(color=MUTED, size=10),
                     linecolor=GRID, showspikes=True, spikemode="across", spikethickness=1, spikecolor="#8b8f98")
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED, size=10), side="right")
    if mrow is not None:                                   # 融券用左側座標軸，避免和融資的刻度疊在一起
        fig.update_yaxes(side="left", showgrid=False, title_text="", tickfont=dict(color="#159a90", size=9), row=mrow, col=1,
                         secondary_y=True)
        fig.update_yaxes(tickfont=dict(color="#a3246f", size=10), row=mrow, col=1, secondary_y=False)
    fig.update_layout(height=height or int(380 + 120 * len(panels)), paper_bgcolor=BG, plot_bgcolor=BG,
                      font=dict(color=TXT, family="Inter, Noto Sans TC, PingFang TC, Microsoft JhengHei, sans-serif"),
                      margin=dict(l=40 if mrow is not None else 8, r=64, t=36 if title else 10, b=28), hovermode="x unified",
                      title=dict(text=title, font=dict(size=14)) if title else None,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=10), bgcolor="rgba(0,0,0,0)",
                                  traceorder="normal"),
                      xaxis_rangeslider_visible=False, dragmode="pan")
    return fig


def _cross_marks(fig, crosses, keys, label, row, xs) -> None:
    if not crosses:
        return
    for key in keys:
        xx, yy = crosses.get(key, ([], []))
        pts = [(a, b) for a, b in zip(xx, yy) if a in xs]
        if not pts:
            continue
        up = key.endswith("_up")
        fig.add_trace(go.Scatter(x=[a for a, _ in pts], y=[b for _, b in pts], mode="markers", showlegend=False,
                                 name=(f"{label}{'翻正' if up else '翻負'}" if label == "多空力道" else f"{label}{'黃金' if up else '死亡'}交叉"),
                                 marker=dict(symbol="triangle-up" if up else "triangle-down", size=9,
                                             color=UP if up else DOWN, line=dict(width=0))), row=row, col=1)


def nav_figure(navs: dict, height: int = 300, log: bool = True, dark: bool = True) -> go.Figure:
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    colors, k0 = ["#2743d3" if not dark else "#8fa2ff", "#e0a100", "#a3246f", "#159a90", "#d9632b"], -1
    fig = go.Figure()
    for k, (nm, sr) in enumerate(navs.items()):
        sr = sr.dropna()
        if len(sr):
            fig.add_trace(go.Scatter(x=sr.index, y=sr / sr.iloc[0], name=nm, mode="lines",
                                     line=dict(width=2.4 if k == 0 else 1.6, color=(TXT if nm.startswith("0050") else colors[(k0 := k0 + 1) % len(colors)]))))      # v3.49.9 0050 固定用墨色
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT),
                      margin=dict(l=8, r=48, t=10, b=26), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=0, bgcolor="rgba(0,0,0,0)"))
    fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, tickfont=dict(color=MUTED), side="right", type="log" if log else "linear")
    return fig


# ------------------------------------------------------------------ v2.1.1 當日分時走勢（平盤線、紅漲綠跌）
def _cross(x: np.ndarray, y: np.ndarray, base: float) -> tuple[np.ndarray, np.ndarray]:
    """在穿越平盤的地方插入交點，讓紅、綠兩段剛好在平盤線上銜接。x：int64 奈秒。"""
    xs, ys = [x[0]], [y[0]]
    for i in range(1, len(y)):
        a, b = y[i - 1] - base, y[i] - base
        if a * b < 0:
            f = a / (a - b)
            xs.append(x[i - 1] + (x[i] - x[i - 1]) * f)
            ys.append(base)
        xs.append(x[i])
        ys.append(y[i])
    return np.asarray(xs, dtype="int64"), np.asarray(ys, float)


def _polys(x, y, base, up: bool):
    """平盤上方（或下方）每一段的填色多邊形，以 None 分段（fill='toself' 會各自封閉）。"""
    keep = (y >= base) if up else (y <= base)
    px, py, i, n = [], [], 0, len(y)
    while i < n:
        if not keep[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and keep[j + 1]:
            j += 1
        if j > i:
            px += list(x[i:j + 1]) + [x[j], x[i], None]
            py += list(y[i:j + 1]) + [base, base, None]
        i = j + 1
    return px, py


def _nice_step(amp_pct: float) -> float:
    for s in (0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10):
        if amp_pct / s <= 4.5:
            return s
    return 10.0


def intraday_figure(d: dict, height: int = 300, dark: bool = True, digits: int = 2, volume: bool = True,
                    vol_div: float = 1000.0, vol_label: str = "量(張)", snap: bool = False, etf: bool = False,
                    events=None, vwap=None) -> go.Figure:
    """分時走勢：平盤虛線置中（上下對稱），右側價格、左側漲跌幅；線在平盤上方為紅、下方為綠；
    標出最高、最低與最新價；有成交量時下方畫量（紅＝比前一筆漲、綠＝跌）。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    t = pd.DatetimeIndex(d["t"])
    y = np.asarray(d["v"], float)
    base = float(d["prev"])

    def fmt(v):                                # 個股依升降單位級距決定小數位（同一張圖跨 50／500 元時各自正確）
        dg = (2 if etf or v < 50 else (1 if v < 500 else 0)) if snap else digits
        return f"{v:,.{dg}f}"
    vol = np.asarray(d.get("vol", np.full(len(y), np.nan)), float) / vol_div
    has_vol = volume and np.nansum(np.nan_to_num(vol)) > 0 and len(y) > 5
    fig = make_subplots(rows=2 if has_vol else 1, cols=1, shared_xaxes=True, vertical_spacing=0.03,
                        row_heights=[0.78, 0.22] if has_vol else [1.0])
    xs, ys = _cross(t.values.astype("datetime64[ns]").astype("int64"), y, base)
    xdt = pd.to_datetime(xs)
    up_y = np.where(ys >= base, ys, np.nan)
    dn_y = np.where(ys <= base, ys, np.nan)
    for upside, col, yy in ((True, UP, up_y), (False, DOWN, dn_y)):
        px, py = _polys(xs, ys, base, upside)
        if px:
            fig.add_trace(go.Scatter(x=[pd.Timestamp(v) if v is not None else None for v in px], y=py, mode="lines",
                                     fill="toself", fillcolor=(f"rgba(211,38,47,{0.16 if dark else 0.12})" if upside
                                                               else f"rgba(18,128,74,{0.16 if dark else 0.12})"),
                                     line=dict(width=0), hoverinfo="skip", showlegend=False), row=1, col=1)
        fig.add_trace(go.Scatter(x=xdt, y=yy, mode="lines", line=dict(color=col, width=2), connectgaps=False,
                                 hoverinfo="skip", showlegend=False), row=1, col=1)
    pct = (y / base - 1) * 100
    fig.add_trace(go.Scatter(x=t, y=y, mode="lines", line=dict(width=0, color="rgba(0,0,0,0)"), showlegend=False,
                             customdata=[[float(a), fmt(b)] for a, b in zip(pct, y)], name="",
                             hovertemplate="%{x|%H:%M}　%{customdata[1]}　(%{customdata[0]:+.2f}%)<extra></extra>"),
                  row=1, col=1)
    hi, lo = float(d["high"]), float(d["low"])
    amp = max(abs(hi - base), abs(lo - base), abs(y - base).max(), base * 0.003) * 1.3
    step = _nice_step(amp / base * 100)
    k = int(np.floor(amp / base * 100 / step + 1e-9))
    tv = [base * (1 + i * step / 100) for i in range(-k, k + 1)]
    if snap:                                   # 個股：刻度用有效升降單位的價格（左側漲跌幅依實際價格換算，兩側對齊）
        from .ta import round_tick
        tv = sorted({round_tick(v, "near", etf) for v in tv})
    pv = [(v / base - 1) * 100 for v in tv]
    sg = [int(np.sign(round(v - base, 6))) for v in tv]          # 顏色：高於平盤紅、低於綠
    pdig = 1 if step < 1 or snap else 0


    def pcol(i):
        return UP if i > 0 else (DOWN if i < 0 else MUTED)
    fig.update_yaxes(range=[base - amp, base + amp], tickvals=tv, side="right", gridcolor=GRID, zeroline=False,
                     ticktext=[f"<span style='color:{pcol(i)}'>{fmt(v)}</span>" for i, v in zip(sg, tv)],
                     tickfont=dict(size=10, color=MUTED), row=1, col=1)
    # 左側漲跌幅（同一組刻度）
    fig.add_trace(go.Scatter(x=[t[0], t[0]], y=[base - amp, base + amp], yaxis="y3", mode="markers",
                             marker=dict(opacity=0), hoverinfo="skip", showlegend=False))
    fig.update_layout(yaxis3=dict(overlaying="y", side="left", range=[-amp / base * 100, amp / base * 100],
                                  tickvals=pv, showgrid=False, zeroline=False,
                                  ticktext=[f"<span style='color:{pcol(i)}'>{x:+.{pdig}f}%</span>"
                                            if i else "0%" for i, x in zip(sg, pv)],
                                  tickfont=dict(size=10, color=MUTED)))
    fig.add_hline(y=base, line=dict(color=MUTED, dash="dash", width=1.2), row=1, col=1)
    fig.add_annotation(x=d["end"], y=base, xref="x", yref="y", text=f"平盤 {fmt(base)}", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=10.5, color=MUTED), bgcolor=BG, borderpad=1)
    span_s = max((d["end"] - d["start"]).total_seconds(), 1.0)
    # 最高、最低（放在線的最高、最低點；數值用當日官方高低）
    for val, idx, sym, ya, col in ((hi, int(np.argmax(y)), "最高", "bottom", UP if hi > base else DOWN),
                                   (lo, int(np.argmin(y)), "最低", "top", UP if lo > base else DOWN)):
        yy_ = val if abs(val / y[idx] - 1) < 0.01 else y[idx]
        fx = (t[idx] - d["start"]).total_seconds() / span_s
        fig.add_annotation(x=t[idx], y=yy_, text=f"{sym} {fmt(val)}（{(val / base - 1) * 100:+.2f}%）",
                           showarrow=True, arrowhead=0, arrowwidth=1, arrowcolor=col, ax=0, ay=-10 if ya == "bottom" else 10,
                           xanchor="left" if fx < 0.15 else ("right" if fx > 0.85 else "center"),
                           font=dict(size=10.5, color=col), bgcolor=BG, borderpad=1, row=1, col=1)
    if vwap is not None and len(vwap) == len(t) and np.isfinite(vwap).any():          # v3.43 均價線
        fig.add_trace(go.Scatter(x=t, y=vwap, mode="lines", line=dict(color="#dcdde0" if dark else "#5f636c", width=1.2),
                                 name="均價", hovertemplate="%{x|%H:%M}　均價 %{y:,.2f}<extra></extra>", showlegend=False), row=1, col=1)
    if events:                                                                        # v3.43 盤中訊號
        grp = {}
        for e in events:
            grp.setdefault((e["time"], e["kind"]), []).append(e)
        for (tm, kind), es in grp.items():
            col = {"bull": UP, "bear": DOWN, "vol": "#e0a100"}[kind]
            sym = {"bull": "triangle-up", "bear": "triangle-down", "vol": "diamond"}[kind]
            yy_ = es[0]["price"]
            fig.add_trace(go.Scatter(x=[tm], y=[yy_], mode="markers", showlegend=False, name="訊號",
                                     marker=dict(symbol=sym, size=10, color=col, line=dict(color=BG, width=1)),
                                     hovertemplate=f"{pd.Timestamp(tm):%H:%M}　" + "、".join(e["label"] for e in es) + "<extra></extra>",
                                     cliponaxis=False), row=1, col=1)
    last = float(y[-1])
    lc = UP if last > base else (DOWN if last < base else MUTED)
    fig.add_trace(go.Scatter(x=[t[-1]], y=[last], mode="markers", marker=dict(size=8, color=lc, line=dict(color=BG, width=2)),
                             hoverinfo="skip", showlegend=False, cliponaxis=False), row=1, col=1)
    if has_vol:
        vv = np.nan_to_num(vol)
        cc = [UP if i == 0 and y[0] >= base or i > 0 and y[i] >= y[i - 1] else DOWN for i in range(len(y))]
        fig.add_trace(go.Bar(x=t, y=vv, marker=dict(color=cc, line=dict(width=0)), opacity=0.75, name=vol_label,
                             hovertemplate=f"%{{x|%H:%M}}　{vol_label} %{{y:,.0f}}<extra></extra>", showlegend=False), row=2, col=1)
        fig.update_yaxes(side="right", gridcolor=GRID, tickfont=dict(size=9, color=MUTED), row=2, col=1,
                         title=dict(text=vol_label, font=dict(size=9, color=MUTED)))
    span = (d["end"] - d["start"]).total_seconds()
    fig.update_xaxes(range=[d["start"], d["end"]], tickformat="%H:%M", showgrid=True, gridcolor=GRID,
                     dtick=3600000 if span <= 9 * 3600 else 4 * 3600000, tick0=d["start"].floor("h"),
                     tickfont=dict(size=10, color=MUTED), showspikes=True, spikemode="across", spikethickness=1,
                     spikecolor="#8b8f98", spikedash="dot")
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, hovermode="x",
                      font=dict(color=TXT, family="Inter, Noto Sans TC, PingFang TC, Microsoft JhengHei, sans-serif"),
                      margin=dict(l=46, r=64, t=8, b=24), dragmode=False, showlegend=False,
                      hoverlabel=dict(bgcolor=BG, font=dict(color=TXT, size=12)))
    return fig


# ------------------------------------------------------------------ v3.30 組合圓餅圖、本金＋配息、配息月曆、除息時間軸
CAT = ["#2743d3", "#e0a100", "#a3246f", "#159a90", "#d9632b", "#7f8fe8", "#8b8f98", "#c9a26b", "#d6a3f5", "#8fb3d9", "#b07a4f", "#f5c2a0"]
OTHER = "#8b8f98"


def cat_colors(labels) -> list:
    """類別色（避開紅綠，紅綠留給漲跌）；「其他」一律灰色。"""
    out, k = [], 0
    for lab in labels:
        if str(lab).startswith("其他") or str(lab).startswith("（"):
            out.append(OTHER)
        else:
            out.append(CAT[k % len(CAT)])
            k += 1
    return out


def donut(labels, values, center: str = "", height: int = 300, dark: bool = True, pct: bool = True) -> go.Figure:
    """組合圓餅（甜甜圈）圖：中間放總結文字，標籤＝名稱＋比重。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    fig = go.Figure(go.Pie(labels=list(labels), values=list(values), hole=.58, sort=False, direction="clockwise",
                           marker=dict(colors=cat_colors(labels), line=dict(color=BG, width=2)),
                           textinfo="percent" if pct else "none", textposition="inside", insidetextorientation="horizontal",
                           hovertemplate="%{label}<br>%{value:,.1f}（%{percent}）<extra></extra>"))
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT), margin=dict(l=4, r=4, t=4, b=4),
                      showlegend=True, legend=dict(orientation="v", x=1.0, y=0.5, bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
                      annotations=[dict(text=center, x=0.5, y=0.5, xref="paper", yref="paper", showarrow=False,
                                        font=dict(size=13, color=TXT))] if center else [])
    return fig


def principal_figure(pt: pd.DataFrame, height: int = 260, dark: bool = True, title: str = "") -> go.Figure:
    """配息領現金：本金市值（藍）＋累積領到的配息（金，疊在上面）＝合計；虛線＝配息再投入。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=pt.index, y=pt["principal"], name="本金（股價市值）", mode="lines", stackgroup="a",
                             line=dict(width=1.4, color="#2743d3"), hovertemplate="%{y:,.0f}<extra>本金</extra>"))
    fig.add_trace(go.Scatter(x=pt.index, y=pt["dividends"], name="累積領到的配息", mode="lines", stackgroup="a",
                             line=dict(width=1.4, color="#e0a100"), hovertemplate="%{y:,.0f}<extra>累積配息</extra>"))
    if "reinvest" in pt:
        fig.add_trace(go.Scatter(x=pt.index, y=pt["reinvest"], name="配息再投入", mode="lines",
                                 line=dict(width=1.2, color=MUTED, dash="dot"), hovertemplate="%{y:,.0f}<extra>再投入</extra>"))
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT), margin=dict(l=8, r=56, t=26 if title else 8, b=24),
                      hovermode="x unified", legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
                      title=dict(text=title, font=dict(size=13), x=0.01) if title else None)
    lo = float(np.nanmin([pt["principal"].min()] + ([pt["reinvest"].min()] if "reinvest" in pt else [])))
    hi = float(np.nanmax([pt["total"].max()] + ([pt["reinvest"].max()] if "reinvest" in pt else [])))
    fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, tickfont=dict(color=MUTED), side="right", tickformat=",.0f",
                     range=[lo - (hi - lo) * 0.08, hi + (hi - lo) * 0.05] if hi > lo else None)     # 不從 0 開始：看得出本金與配息的變化
    return fig


def cash_bars(cal: pd.DataFrame, height: int = 240, dark: bool = True, names: dict | None = None) -> go.Figure:
    """每月入帳配息（堆疊：每檔 ETF 一色）。cal：列＝代號、欄＝1～12 月。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    fig = go.Figure()
    cols = cat_colors(list(cal.index))
    for k, (c, row) in enumerate(cal.iterrows()):
        fig.add_trace(go.Bar(x=[f"{m}月" for m in cal.columns], y=row.values, name=f"{c} {(names or {}).get(c, '')}".strip(),
                             marker_color=cols[k], hovertemplate="%{x}：%{y:,.0f} 元<extra>%{fullData.name}</extra>"))
    tot = cal.sum(axis=0)
    fig.add_trace(go.Scatter(x=[f"{m}月" for m in cal.columns], y=tot.values, mode="text", text=[f"{v:,.0f}" if v > 0 else "" for v in tot.values],
                             textposition="top center", textfont=dict(size=10, color=MUTED), showlegend=False, hoverinfo="skip"))
    fig.update_layout(barmode="stack", height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT),
                      margin=dict(l=8, r=48, t=8, b=24), legend=dict(orientation="h", y=1.1, x=0, bgcolor="rgba(0,0,0,0)"), bargap=.25)
    fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, tickfont=dict(color=MUTED), side="right", tickformat=",.0f")
    return fig


def div_timeline(ev: pd.DataFrame, nxt=None, nxt_cash=None, change_at=None, height: int = 220, dark: bool = True) -> go.Figure:
    """每次除息的每單位金額（柱）；頻率變更處畫直線、下一次（公告／預估）用空心柱。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    fig = go.Figure()
    if len(ev):
        fig.add_trace(go.Bar(x=pd.DatetimeIndex(ev["date"]), y=ev["cash"], name="每單位配息", marker_color="#e0a100", width=86400000 * 12,
                             hovertemplate="%{x|%Y-%m-%d}：%{y:.3f} 元<extra></extra>"))
    if nxt is not None:
        y = nxt_cash if nxt_cash is not None and np.isfinite(nxt_cash) else (float(ev["cash"].iloc[-1]) if len(ev) else 0)
        fig.add_trace(go.Bar(x=[pd.Timestamp(nxt)], y=[y], name="下一次", width=86400000 * 12,
                             marker=dict(color="rgba(0,0,0,0)", line=dict(color="#2743d3", width=2)),
                             hovertemplate="%{x|%Y-%m-%d}：約 %{y:.3f} 元<extra>下一次</extra>"))
    if change_at is not None:
        fig.add_vline(x=pd.Timestamp(change_at).value / 1e6, line=dict(color=MUTED, dash="dash", width=1))
        fig.add_annotation(x=pd.Timestamp(change_at), y=1, yref="paper", text="頻率變更", showarrow=False, font=dict(size=10, color=MUTED),
                           xanchor="left", yanchor="top")
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT), margin=dict(l=8, r=48, t=8, b=24),
                      showlegend=False, bargap=.1)
    fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED))
    fig.update_yaxes(gridcolor=GRID, tickfont=dict(color=MUTED), side="right", tickformat=".2f")
    return fig


def hbars(labels, values, height: int = 260, dark: bool = True, fmt: str = "+.1%", signed: bool = True) -> go.Figure:
    """橫條圖（貢獻度、報酬）：正紅負綠（signed）或單色。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    vals = [float(v) if v is not None and np.isfinite(v) else 0.0 for v in values]
    colors = [UP if v >= 0 else DOWN for v in vals] if signed else ["#2743d3"] * len(vals)
    fig = go.Figure(go.Bar(y=list(labels), x=vals, orientation="h", marker_color=colors, texttemplate="%{x:" + fmt + "}",
                           textposition="outside", cliponaxis=False, hovertemplate="%{y}：%{x:" + fmt + "}<extra></extra>"))
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT), margin=dict(l=8, r=40, t=8, b=8),
                      showlegend=False, bargap=.3)
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=TXT), showgrid=False)
    fig.update_xaxes(gridcolor=GRID, tickfont=dict(color=MUTED), tickformat=fmt.replace("+", ""), zeroline=True, zerolinecolor=MUTED)
    return fig


# ------------------------------------------------------------------ v3.31 台美連動雷達、消息反應時間軸、推薦地圖、儀表
def linkage_figure(rows: list, height: int | None = None, dark: bool = True) -> go.Figure:
    """每個族群一列：灰線＝預期 80% 區間、空心圈＝預期當天漲跌（β × 美股衝擊）、實心菱形＝台股現在的實際漲跌。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    rows = [r for r in rows if np.isfinite(r.get("exp", np.nan))][:14]
    names = [f"{r['name']}（{r['driver_zh']}）" for r in rows]
    fig = go.Figure()
    for k, r in enumerate(rows):
        if np.isfinite(r.get("lo", np.nan)) and np.isfinite(r.get("hi", np.nan)):
            fig.add_trace(go.Scatter(x=[r["lo"] * 100, r["hi"] * 100], y=[names[k]] * 2, mode="lines", line=dict(color=MUTED, width=6),
                                     opacity=.35, showlegend=False, hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=[r["exp"] * 100 for r in rows], y=names, mode="markers", name="預期（依美股）",
                             marker=dict(symbol="circle-open", size=13, line=dict(width=2.5), color=[UP if r["exp"] >= 0 else DOWN for r in rows]),
                             hovertemplate="%{y}<br>預期 %{x:+.2f}%<extra></extra>"))
    act = [r for r in rows if np.isfinite(r.get("actual", np.nan))]
    if act:
        fig.add_trace(go.Scatter(x=[r["actual"] * 100 for r in act], y=[names[rows.index(r)] for r in act], mode="markers", name="台股實際（即時）",
                                 marker=dict(symbol="diamond", size=11, color=[UP if r["actual"] >= 0 else DOWN for r in act],
                                             line=dict(color=BG, width=1)),
                                 hovertemplate="%{y}<br>實際 %{x:+.2f}%<extra></extra>"))
    fig.add_vline(x=0, line=dict(color=MUTED, width=1, dash="dot"))
    fig.update_layout(height=height or max(220, 30 * len(rows) + 70), paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT),
                      margin=dict(l=10, r=16, t=30, b=24), legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"), hovermode="closest")
    fig.update_yaxes(autorange="reversed", tickfont=dict(color=TXT, size=12), showgrid=False, automargin=True, type="category")
    fig.update_xaxes(gridcolor=GRID, tickfont=dict(color=MUTED), ticksuffix="%", zeroline=False)
    return fig


def timing_figure(share: dict, height: int = 120, dark: bool = True) -> go.Figure:
    """消息反應時間軸：5 日總反應中，開盤／盤中／隔天／之後 3 天各占多少（一條堆疊橫條）。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    cols = {"開盤": "#e0a100", "盤中": "#2743d3", "隔天": "#7f8fe8", "之後 3 天": "#8b8f98"}
    fig = go.Figure()
    for k, v in share.items():
        if v is None or not np.isfinite(v):
            continue
        fig.add_trace(go.Bar(y=["反應"], x=[v * 100], name=k, orientation="h", marker_color=cols.get(k, MUTED),
                             text=[f"{k} {v * 100:.0f}%"], textposition="inside", insidetextanchor="middle",
                             hovertemplate=f"{k}：%{{x:.0f}}%<extra></extra>"))
    fig.update_layout(barmode="relative", height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT), showlegend=False,
                      margin=dict(l=8, r=16, t=8, b=24))
    fig.update_yaxes(visible=False)
    fig.update_xaxes(gridcolor=GRID, tickfont=dict(color=MUTED), ticksuffix="%", zeroline=True, zerolinecolor=MUTED)
    return fig


def pick_map(rows: list, height: int = 360, dark: bool = True, words: tuple = ("現在最值得買", "排名高・等拉回", "便宜但排名較後", "便宜")) -> go.Figure:
    """名單地圖：橫軸＝模型排名（越右越好）、縱軸＝價位（現價在買進區的位置，越上越便宜），泡泡＝資金比重；words＝四個角的說明（v3.50.0 模型還沒過檢查點時不寫「值得買」）。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    fig = go.Figure()
    fig.add_shape(type="rect", x0=0.5, x1=1.05, y0=0.5, y1=1.08, fillcolor="rgba(18,128,74,.10)", line=dict(width=0), layer="below")
    fig.add_annotation(x=1.03, y=1.06, text=words[0], showarrow=False, xanchor="right", yanchor="top", font=dict(size=12, color="#2743d3"))
    fig.add_annotation(x=1.03, y=0.02, text=words[1], showarrow=False, xanchor="right", yanchor="bottom", font=dict(size=11, color=MUTED))
    fig.add_annotation(x=0.02, y=1.06, text=words[2], showarrow=False, xanchor="left", yanchor="top", font=dict(size=11, color=MUTED))
    fig.add_trace(go.Scatter(x=[r["x"] for r in rows], y=[r["y"] for r in rows], mode="markers+text", text=[r["label"] for r in rows],
                             textposition="top center", textfont=dict(size=12, color=TXT),
                             marker=dict(size=[max(16, r["w"] * 260) for r in rows], color=[r["col"] for r in rows], opacity=.85,
                                         line=dict(color=BG, width=2)),
                             customdata=[[r["hover"]] for r in rows], hovertemplate="%{customdata[0]}<extra></extra>"))
    fig.add_vline(x=0.5, line=dict(color=GRID, width=1, dash="dot"))
    fig.add_hline(y=0.5, line=dict(color=GRID, width=1, dash="dot"))
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT), showlegend=False, margin=dict(l=52, r=12, t=12, b=36))
    fig.update_xaxes(range=[-0.08, 1.1], showgrid=False, zeroline=False, tickvals=[0, 0.5, 1], ticktext=["排名較後", "", "第 1 名"],
                     tickfont=dict(color=MUTED))
    fig.update_yaxes(range=[-0.04, 1.1], showgrid=False, zeroline=False, tickvals=[0, 0.5, 1], ticktext=["偏高", "買進區", words[3]],
                     tickfont=dict(color=MUTED))
    return fig


# ------------------------------------------------------------------ v3.32 內部稽核：隨機進場（D+O）超額分布
def audit_hist(sample, mean: float, title: str = "", height: int = 260, dark: bool = True) -> go.Figure:
    """隨機進場日的超額報酬直方圖：右邊（贏）紅、左邊（輸）綠（台股配色），平均與 0 各一條線。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    x = np.asarray([v for v in (sample or []) if v is not None and np.isfinite(v)], float) * 100
    fig = go.Figure()
    if len(x):
        lo, hi = float(np.nanmin(x)), float(np.nanmax(x))
        w = max((hi - lo) / 28, 0.05)
        edges = np.arange(np.floor(lo / w) * w, hi + w * 1.01, w)
        cnt, ed = np.histogram(x, bins=edges)
        mid = (ed[:-1] + ed[1:]) / 2
        fig.add_trace(go.Bar(x=mid, y=cnt, width=w * 0.92, marker_color=np.where(mid >= 0, UP, DOWN), marker_line_width=0,
                             hovertemplate="超額 %{x:.1f}%：%{y} 次<extra></extra>", showlegend=False))
        fig.add_vline(x=0, line=dict(color=MUTED, width=1))
        if mean is not None and np.isfinite(mean):
            fig.add_vline(x=mean * 100, line=dict(color="#2743d3", width=2, dash="dash"),
                          annotation_text=f"平均 {mean * 100:+.2f}%", annotation_position="top",
                          annotation_font=dict(color="#2743d3", size=11), annotation_bgcolor=BG)
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT, size=11), bargap=0.02,
                      margin=dict(l=8, r=30, t=34, b=30), title=dict(text=title, font=dict(size=12, color=TXT), x=0, xanchor="left", y=0.97))
    fig.update_xaxes(showgrid=False, tickfont=dict(color=MUTED), ticksuffix="%", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, tickfont=dict(color=MUTED), title=None)
    return fig


def vp_figure(ind: pd.DataFrame | None, prof: dict, bars: int = 63, height: int = 420, dark: bool = True,
              mas=(20, 60)) -> go.Figure:
    """v3.42 籌碼 K 線式的分價量：左邊 K 線、右邊橫條（每個價位的成交量，紅／綠分開堆疊），虛線＝POC，淡色帶＝價值區（70% 成交量）。
    ind=None 時只畫分價量（今日）。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    with_k = ind is not None and len(ind) > 0
    fig = make_subplots(rows=1, cols=2 if with_k else 1, shared_yaxes=True, horizontal_spacing=0.01,
                        column_widths=[0.76, 0.24] if with_k else None)
    vc = 2 if with_k else 1
    if with_k:
        df = ind.tail(bars)
        x = [d.strftime("%Y-%m-%d") for d in pd.DatetimeIndex(df.index)]
        fig.add_trace(go.Candlestick(x=x, open=df["open"], high=df["high"], low=df["low"], close=df["close"], name="K線",
                                     showlegend=False, increasing=dict(line=dict(color=UP, width=1), fillcolor=UP),
                                     decreasing=dict(line=dict(color=DOWN, width=1), fillcolor=DOWN)), row=1, col=1)
        for n in mas:
            c = f"ma{n}"
            if c in df and df[c].notna().any():
                fig.add_trace(go.Scatter(x=x, y=df[c], name=MA_LINES.get(n, f"MA{n}"), mode="lines",
                                         line=dict(color=MA_COLOR.get(n, "#ccc"), width=1.1)), row=1, col=1)
        fig.update_xaxes(type="category", showgrid=False, rangeslider_visible=False, nticks=6, row=1, col=1)
    ctr = np.asarray(prof["centers"], float)
    widths = np.diff(np.asarray(prof["edges"], float))
    up, dn = np.asarray(prof["up"], float), np.asarray(prof["dn"], float)
    src = prof.get("src")
    nm_up, nm_dn = ("外盤(主動買)", "內盤(主動賣)") if src in ("fugle", "intraday") else ("收紅日量", "收黑日量")
    unit = "張"
    fig.add_trace(go.Bar(y=ctr, x=up, orientation="h", name=nm_up, marker_color=UP, marker_line_width=0, opacity=0.85,
                         width=widths * 0.9, hovertemplate="%{y:.2f}：%{x:,.0f} " + unit + "<extra>" + nm_up + "</extra>"), row=1, col=vc)
    fig.add_trace(go.Bar(y=ctr, x=dn, orientation="h", name=nm_dn, marker_color=DOWN, marker_line_width=0, opacity=0.85,
                         width=widths * 0.9, hovertemplate="%{y:.2f}：%{x:,.0f} " + unit + "<extra>" + nm_dn + "</extra>"), row=1, col=vc)
    if src == "fugle" and prof.get("rest") is not None and np.nansum(prof["rest"]) > 0:
        fig.add_trace(go.Bar(y=ctr, x=prof["rest"], orientation="h", name="開盤（不分內外）", marker_color="#8b8f98",
                             marker_line_width=0, opacity=0.7, width=widths * 0.9), row=1, col=vc)
    fig.update_layout(barmode="stack")
    for c in range(1, vc + 1):
        fig.add_hrect(y0=prof["val"], y1=prof["vah"], fillcolor="rgba(233,185,73,0.08)", line_width=0, row=1, col=c)
        fig.add_hline(y=prof["poc"], line=dict(color="#e0a100", width=1.2, dash="dash"), row=1, col=c)
        if np.isfinite(prof.get("close", np.nan)):
            fig.add_hline(y=prof["close"], line=dict(color=TXT, width=1, dash="dot"), row=1, col=c)
    fig.add_annotation(x=1, xref="paper", y=prof["poc"], yref="y", text=f"POC {prof['poc']:,.2f}", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=10, color="#e0a100"), bgcolor=BG)
    fig.update_xaxes(showgrid=False, showticklabels=False, zeroline=False, row=1, col=vc)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED, size=10), side="right")
    fig.update_layout(height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT),
                      margin=dict(l=8, r=56, t=10, b=24), hovermode="closest", dragmode=False,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0, font=dict(size=10), bgcolor="rgba(0,0,0,0)"),
                      xaxis_rangeslider_visible=False)
    return fig


def bigsmall_figure(df: pd.DataFrame, cols: dict, height: int = 260, dark: bool = True, title: str = "",
                    unit: str = "張", cumulative: str | None = None) -> go.Figure:
    """v3.42 大戶／散戶買賣超 bar：cols＝{欄位: (名稱, 顏色)}，正值往上、負值往下（分組並排）。cumulative＝畫累計線的欄位。"""
    BG, GRID, TXT, MUTED = THEME[bool(dark)]
    fig = go.Figure()
    if df is None or df.empty:
        return fig
    x = [str(i) if not isinstance(i, pd.Timestamp) else (i.strftime("%H:%M") if i.hour or i.minute else i.strftime("%m/%d"))
         for i in df.index]
    for c, (nm, col) in cols.items():
        if c in df:
            fig.add_trace(go.Bar(x=x, y=df[c], name=nm, marker_color=col, marker_line_width=0, opacity=0.9,
                                 hovertemplate="%{x}　%{y:+,.0f} " + unit + "<extra>" + nm + "</extra>"))
    fig.add_hline(y=0, line=dict(color=MUTED, width=1))
    fig.update_xaxes(type="category", showgrid=False, tickfont=dict(color=MUTED, size=10), nticks=12)
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(color=MUTED, size=10), side="right")
    if cumulative and cumulative in df:                    # 累計線用左軸（設定在共用 y 軸樣式之後，才不會被改回右邊）
        fig.add_trace(go.Scatter(x=x, y=df[cumulative].cumsum(), name=f"{cols.get(cumulative, (cumulative,))[0]}累計",
                                 mode="lines", line=dict(color="#e0a100", width=1.6), yaxis="y2"))
        fig.update_layout(yaxis2=dict(overlaying="y", side="left", showgrid=False, zeroline=False,
                                      tickfont=dict(color="#e0a100", size=9)))
    fig.update_layout(barmode="group", height=height, paper_bgcolor=BG, plot_bgcolor=BG, font=dict(color=TXT),
                      margin=dict(l=8 if not cumulative else 40, r=56, t=30 if title else 8, b=24), dragmode=False,
                      title=dict(text=title, font=dict(size=13)) if title else None, bargap=0.25,
                      legend=dict(orientation="h", yanchor="bottom", y=1.0, x=0 if not title else 0.5, font=dict(size=10),
                                  bgcolor="rgba(0,0,0,0)"))
    return fig
