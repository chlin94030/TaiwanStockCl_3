"""v3.57.0 每一種選股策略長什麼樣子：用一張小圖講完定義（K 棒、均線、布林、量、買賣超）。

圖是示意，不是真實股價；定義以 kosto/screens.py 為準。紅＝收漲、綠＝收跌；藍線＝短期均線或月線，琥珀線＝中期均線；淡的 K 棒是背景，實的才是型態本身。"""
from __future__ import annotations

W, H, T, D = 132.0, 74.0, 7.0, 66.0                                        # 畫布、上緣、下緣
DOWN = [(8.6, 9.0, 7.4, 7.7), (7.7, 8.0, 6.3, 6.6), (6.6, 6.9, 5.2, 5.5)]   # 背景：往下走的三根
UP = [(1.4, 2.6, 1.1, 2.3), (2.3, 3.7, 2.0, 3.4), (3.4, 4.8, 3.1, 4.5)]     # 背景：往上走的三根
K = {  # 背景, 型態本身（開、高、低、收；0～10）
    "p_3red": (DOWN[1:], [(3.4, 5.4, 3.1, 5.1), (4.7, 7.0, 4.4, 6.8), (6.3, 8.9, 6.0, 8.6)]), "p_3black": (UP[1:], [(6.6, 6.9, 4.6, 4.9), (5.3, 5.6, 3.0, 3.2), (3.7, 4.0, 1.1, 1.4)]),
    "p_engulf_up": (DOWN, [(4.8, 5.1, 3.6, 3.9), (3.4, 6.6, 3.1, 6.2)]), "p_engulf_dn": (UP, [(5.2, 6.4, 4.9, 6.1), (6.6, 6.9, 3.4, 3.8)]),
    "p_mstar": (DOWN, [(5.4, 5.7, 2.6, 2.9), (2.0, 2.5, 1.2, 1.7), (2.6, 5.7, 2.3, 5.3)]), "p_estar": (UP, [(4.6, 7.4, 4.3, 7.1), (8.0, 8.8, 7.5, 8.3), (7.4, 7.7, 4.3, 4.7)]),
    "p_island_bot": (DOWN, [(2.4, 2.9, 1.2, 1.6), (4.6, 7.0, 4.3, 6.7)]), "p_island_top": (UP, [(7.2, 8.7, 7.0, 8.3), (5.4, 5.7, 3.0, 3.3)]),
    "p_low_red": (DOWN, [(4.9, 5.1, 3.6, 3.8), (3.5, 7.6, 3.3, 7.3)]), "p_high_black": (UP, [(5.1, 6.4, 4.9, 6.2), (6.5, 6.7, 2.4, 2.7)]),
    "p_hammer": (DOWN, [(4.6, 4.9, 1.0, 4.2)]), "p_hanging": (UP, [(6.0, 6.3, 2.2, 5.6)]),
    "p_1s2y": (UP[:2], [(3.4, 6.2, 3.1, 5.9), (6.2, 6.9, 5.7, 6.4), (6.2, 9.2, 6.0, 8.9)]), "p_1s2n": (DOWN[:2], [(6.6, 6.9, 3.8, 4.1), (3.9, 4.4, 3.2, 3.6), (3.8, 4.0, 1.0, 1.3)])}


def _y(v: float, lo: float = 0.0, hi: float = 10.0, t: float = T, d: float = D) -> float:
    return d - (v - lo) / (hi - lo) * (d - t)


def _candles(bg: list, me: list) -> str:
    al, o = [*bg, *me], ""
    st = min(21.0, (W - 14) / len(al))
    x0 = (W - st * len(al)) / 2 + st / 2
    for i, (a, h, lo, c) in enumerate(al):
        x, up = x0 + i * st, c >= a
        y1, y2 = _y(max(a, c)), _y(min(a, c))
        o += f"<g class='{'u' if up else 'd'}{' bg' if i < len(bg) else ''}'><path d='M{x:.1f} {_y(h):.1f}V{_y(lo):.1f}'/><rect x='{x - st * .3:.1f}' y='{y1:.1f}' width='{st * .6:.1f}' height='{max(1.6, y2 - y1):.1f}' rx='1.4'/></g>"
    return o


def _line(v: list[float], c: str, t: float = T, d: float = D) -> str:
    n = len(v)
    p = [(6 + i * (W - 12) / (n - 1), _y(q, t=t, d=d)) for i, q in enumerate(v)]
    s = f"M{p[0][0]:.1f} {p[0][1]:.1f}" + "".join(f"L{x:.1f} {y:.1f}" for x, y in p[1:])
    return f"<path class='{c}' d='{s}'/>" + (f"<circle class='e' cx='{p[-1][0]:.1f}' cy='{p[-1][1]:.1f}' r='3'/>" if c.startswith("p") else "")


def _bars(v: list[float], t: float, d: float, hot: int = 1, mid: bool = False) -> str:
    """底下的柱子；最後 hot 根是重點，mid＝有正有負（中線在中間）。"""
    m, n, o = max(abs(q) for q in v) or 1, len(v), ""
    bw = (W - 12) / n
    z = (t + d) / 2 if mid else d
    for i, q in enumerate(v):
        h = abs(q) / m * ((d - t) / 2 if mid else d - t)
        o += f"<rect class='{'u' if q > 0 else 'd'}{' bg' if i < n - hot else ''}' x='{6 + i * bw + bw * .16:.1f}' y='{z - h if q > 0 else z:.1f}' width='{bw * .68:.1f}' height='{max(1.2, h):.1f}' rx='1'/>"
    return (f"<path class='z' d='M6 {z:.1f}H{W - 6:.1f}'/>" if mid else "") + o


def _band(up: list[float], dn: list[float]) -> str:
    n = len(up)
    X = lambda i: 6 + i * (W - 12) / (n - 1)                                               # noqa: E731
    a, b = " L".join(f"{X(i):.1f} {_y(v):.1f}" for i, v in enumerate(up)), " L".join(f"{X(i):.1f} {_y(dn[i]):.1f}" for i in range(n - 1, -1, -1))
    return f"<path class='bd' d='M{a} L{b}Z'/>"


def body(k: str) -> str:
    k = k.removeprefix("s_")
    if k in K:
        return _candles(*K[k])
    if k in ("flip_up", "flip_dn"):
        s = 1 if k == "flip_up" else -1
        f = lambda v: [5 + s * (q - 5) for q in v]                                         # noqa: E731
        return _line(f([5.6, 4.6, 3.8, 3.6, 4.4, 6.0, 7.6]), "m", 5, 40) + _line(f([6.8, 6.2, 5.7, 5.3, 5.1, 5.1, 5.4]), "m2", 5, 40) + _bars([s * q for q in (-2.4, -3, -3.2, -2.4, -1.2, 1.6)], 46, 70, 1, True)
    if k in ("rank5", "rank10", "rank1", "weak5"):
        n = {"rank5": 3, "rank10": 5, "rank1": 1, "weak5": 3}[k]
        v = [2.2, 2.6, 2.3, 2.9, 3.2, 3.0, 3.6] if n < 5 else [2.0, 2.4]
        v = v[: 8 - n] + [v[: 8 - n][-1] + (i + 1) * (5.8 / n) for i in range(n)]
        if k == "weak5":
            v = [10.6 - q for q in v]
        x = 6 + (len(v) - 1 - n) * (W - 12) / (len(v) - 1)
        return f"<rect class='hl' x='{x:.1f}' y='3' width='{W - 6 - x + 3:.1f}' height='{H - 6:.1f}' rx='6'/>" + _line(v, "p" + (" dn" if k == "weak5" else " up"))
    if k in ("trust_buy", "trust_sell"):
        s = 1 if k == "trust_buy" else -1
        return _line([5, 4.6, 5.2, 5.0, 5.6, 6.4, 7.4] if s > 0 else [6, 6.4, 5.8, 6.0, 5.2, 4.2, 3.2], "p up" if s > 0 else "p dn", 5, 36) + _bars([s * q for q in (.4, -.3, .5, 1.2, 1.8, 2.3, 3.0)], 40, 70, 4, True)
    if k == "bull_trend":
        return _line([2.0, 3.0, 2.8, 4.2, 4.0, 5.6, 5.4, 7.0, 8.4], "p up") + _line([1.2, 1.7, 2.3, 2.9, 3.5, 4.2, 4.9, 5.6, 6.3], "m2")
    if k == "surge":
        return _line([1.6, 1.9, 1.8, 2.3, 3.0, 4.6, 6.6, 9.0], "p up") + _line([1.4, 1.5, 1.6, 1.7, 1.9, 2.2, 2.6, 3.2], "m2") + f"<path class='gp' d='M{W - 6:.1f} {_y(8.2):.1f}V{_y(3.8):.1f}'/>"
    if k == "surge_fade":
        return _line([1.4, 1.9, 2.6, 4.2, 6.4, 8.8, 8.2, 6.0], "p dn") + _line([1.2, 1.5, 2.0, 2.9, 4.4, 6.2, 7.3, 7.4], "m")
    if k in ("boll_up", "boll_dn"):
        s = 1 if k == "boll_up" else -1
        f = lambda v: [5 + s * (q - 5) for q in v]                                         # noqa: E731
        a, b = [6.4, 6.0, 5.7, 5.6, 5.9, 7.2, 9.2], [3.6, 4.0, 4.3, 4.4, 4.1, 3.2, 2.0]
        return (_band(a, b) if s > 0 else _band(f(b), f(a))) + _line(f([5, 5, 5, 5, 5.05, 5.3, 5.7]), "m2") + _line(f([5.2, 4.7, 5.2, 4.9, 5.4, 6.9, 8.7]), "p up" if s > 0 else "p dn")
    if k in ("ma_break", "ma_lose"):
        s = 1 if k == "ma_break" else -1
        f = lambda v: [5 + s * (q - 5) for q in v]                                         # noqa: E731
        return _line(f([5.8, 5.5, 5.3, 5.1, 5.0, 5.0, 5.1]), "m") + _line(f([4.6, 3.6, 3.9, 3.0, 3.4, 4.2, 7.6]), "p up" if s > 0 else "p dn")
    if k == "near_ma20":
        return _line([2.0, 2.7, 3.4, 4.1, 4.8, 5.4, 6.0], "m") + _line([3.2, 5.0, 6.4, 7.6, 7.0, 6.2, 6.3], "p up")
    if k in ("vol_up", "vol_down"):
        s = k == "vol_up"
        return _line([4.4, 4.0, 4.6, 4.2, 4.6, 8.4] if s else [6.0, 6.4, 5.8, 6.2, 5.8, 1.8], "p up" if s else "p dn", 5, 40) + _bars([q if s else -q for q in (1, .8, 1.1, .7, .9, 3.6)], 44, 70, 1) if s else _line([6.0, 6.4, 5.8, 6.2, 5.8, 1.8], "p dn", 5, 40) + _bars_down((1, .8, 1.1, .7, .9, 3.6))
    if k == "k_w1":
        return _line([3.6, 3.8, 4.4, 5.6, 7.2], "m") + _line([2.4, 2.6, 2.9, 3.5, 4.3], "m2") + _candles([(3.4, 4.6, 3.0, 4.2), (4.2, 4.7, 3.7, 3.9), (4.0, 5.2, 3.8, 5.0)], [(5.2, 8.6, 5.0, 8.3)])
    if k == "k_w2":
        return _line([2.2, 3.4, 5.0, 6.4, 6.9, 7.0], "m") + _candles([(2.0, 3.9, 1.8, 3.6), (3.6, 5.9, 3.4, 5.6), (5.6, 8.0, 5.4, 7.7), (7.7, 9.2, 7.5, 8.9)], [(8.6, 8.8, 6.7, 7.1)])
    if k == "k_o2":
        return _line([2.8, 3.2, 3.6, 4.0, 4.4, 4.8, 5.2], "m2") + _line([3.6, 4.8, 4.4, 5.8, 5.4, 6.8, 5.8], "p up")
    if k == "k_b":
        return _line([6.8, 6.9, 7.0, 7.0, 6.9, 6.8], "m") + _line([1.8, 2.2, 2.6, 3.0, 3.4, 3.7], "m2") + _candles([(5.6, 6.2, 5.0, 5.3), (5.3, 5.9, 4.9, 5.7), (5.7, 6.0, 5.1, 5.4)], [(5.6, 5.8, 4.4, 4.7)])
    return ""


def _bars_down(v: tuple) -> str:
    """量：跌的那天是綠柱，但一樣往上長。"""
    m, bw, o = max(v), (W - 12) / len(v), ""
    for i, q in enumerate(v):
        h = q / m * 26
        o += f"<rect class='d{'' if i == len(v) - 1 else ' bg'}' x='{6 + i * bw + bw * .16:.1f}' y='{70 - h:.1f}' width='{bw * .68:.1f}' height='{h:.1f}' rx='1'/>"
    return o


def svg(k: str, label: str = "", cls: str = "") -> str:
    b = body(k)
    return f"<svg class='gl {cls}' viewBox='0 0 {W:.0f} {H:.0f}' role='img' aria-label='{label}示意圖'>{b}</svg>" if b else ""


CSS = """
.gl { display:block; width:100%; height:auto; } .gl .u { fill:var(--up); stroke:var(--up); } .gl .d { fill:var(--dn); stroke:var(--dn); } .gl g path { stroke-width:1.4; } .gl rect { stroke:none; } .gl .bg { opacity:.3; } .gl .p { fill:none; stroke-width:2.4; stroke-linejoin:round; stroke-linecap:round; stroke:var(--strong); } .gl .p.up { stroke:var(--up); } .gl .p.dn { stroke:var(--dn); } .gl .e { fill:var(--strong); stroke:var(--panel); stroke-width:1.5; } .gl .m, .gl .m2 { fill:none; stroke:var(--b); stroke-width:1.8; stroke-linejoin:round; stroke-linecap:round; } .gl .m2 { stroke:var(--warn); } .gl .bd { fill:var(--b); fill-opacity:.12; stroke:var(--b); stroke-opacity:.35; stroke-width:1; } .gl .z { stroke:var(--line); stroke-width:1; } .gl .hl { fill:var(--b); fill-opacity:.09; } .gl .gp { stroke:var(--faint); stroke-width:1.4; stroke-dasharray:3 3; }
"""
