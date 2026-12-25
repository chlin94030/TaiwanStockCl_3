"""v3.50.0 牽繩：KOSTO 自己的識別與資料圖示。

概念只有一個：科斯托蘭尼的「主人與狗」。主人＝240 日均線（價值），狗＝現在的價格，牽繩＝兩者的距離。
· mark()   刊頭標誌。字母 O 是狗，刊頭那條粗線是 240 日均線：大盤在均線上方，O 就浮起來；在下方，O 就沉到線下。每天不一樣，不是裝飾。
· glyph()  每一檔股票的同一種小圖。同一把尺（−40%～＋80%），所以整頁可以直接互相比；超出範圍畫箭頭，不截斷數字。
· number() 每一頁最重要的一個數字，用最大的字放在開版。難看的數字（0%、0／12）一樣放最大。

規矩：牽繩只描述位置，不是買賣訊號；離均線遠不等於貴，也不等於強。
"""
from __future__ import annotations

import html as _h

import numpy as np

N = 240
LO, HI = -.40, .80


def deviation(px, n: int = N) -> float | None:
    """最後一個價格離 n 日均線多遠；有效價格不到 n 個就不算（不用較短的均線冒充）。"""
    x = np.asarray(px, float)
    x = x[np.isfinite(x) & (x > 0)]
    if len(x) < n:
        return None
    return float(x[-1] / x[-n:].mean() - 1)


def from_returns(r, listed: int | None = None, n: int = N) -> float | None:
    """由日報酬還原價格再算；listed＝上市天數，不足 n 天回傳 None（上市前的報酬在資料包裡是 0，不能當成價格沒動）。"""
    if listed is not None and listed < n:
        return None
    r = np.asarray(r, float)[-(n + 5):]
    if len(r) < n or not np.isfinite(r).all():
        r = np.nan_to_num(r)
    return deviation(np.cumprod(1 + r), n) if len(r) >= n else None


def say(d: float | None) -> str:
    if d is None:
        return "上市不滿 240 日，不算"
    return f"在 240 日均線上方 {d:.1%}" if d >= 0 else f"在 240 日均線下方 {-d:.1%}"


def mark(d: float | None, href: str = "./") -> str:
    """刊頭標誌。每 1% ＝ 1.1px，上下最多 30px。"""
    y = 0.0 if d is None else max(-24.0, min(30.0, d * 110))
    gap = 6 + abs(y) * .55                                                     # 離得越遠，繩子放得越長
    w, top = gap + 10, max(y, 0) + 8
    hh = top + max(-y, 0) + 12
    y1, y2 = top + 2, top - y
    sag = 5 + abs(y) * .12
    th = (f"<svg class='th' width='{w:.0f}' height='{hh:.0f}' viewBox='0 0 {w:.0f} {hh:.0f}' aria-hidden='true' style='margin-bottom:{-(hh - top) + 14:.0f}px'>"
          f"<path d='M1 {y1:.1f} Q {w / 2:.1f} {max(y1, y2) + sag:.1f} {w - 1:.1f} {y2:.1f}' fill='none' stroke='currentColor' stroke-width='2.2' stroke-linecap='round'/></svg>")
    return (f"<a class='kq-brand kq-lz' href='{href}' target='_self' aria-label='KOSTO 首頁。O 的高低是加權指數離 240 日均線的距離：{say(d)}'>KOST{th}<i style='transform:translateY({-y:.1f}px)'>O</i></a>")


def mark_note(d: float | None) -> str:
    if d is None:
        return ""
    return f"<a class='kq-lzn' href='./market' target='_self'>加權指數{'在' if abs(d) < .005 else '離'} 240 日均線 <b>{d:+.1%}</b></a>"


def glyph(d: float | None, w: int = 132, h: int = 26, num: bool = True, label: str = "") -> str:
    """一條共用尺上的主人、牽繩與狗。label＝數字旁的小字（沒有表頭的地方才需要）。"""
    if d is None:
        return "<span class='kq-lg none'><em>上市不滿 240 日</em></span>"
    X = lambda v: 6 + (min(max(v, LO), HI) - LO) / (HI - LO) * (w - 12)       # noqa: E731
    m, x, base = X(0), X(d), h - 7
    over = d > HI or d < LO
    sag = max(1.5, 8 - abs(x - m) * .10)                                       # 拉得越遠，繩子越直
    dog = (f"<path d='M{x - 5:.1f} {base - 9} l9 5.5 l-9 5.5z' class='dg'/>" if d > HI else f"<path d='M{x + 5:.1f} {base - 9} l-9 5.5 l9 5.5z' class='dg'/>" if over else f"<circle cx='{x:.1f}' cy='{base - 4}' r='4.6' class='dg'/>")
    svg = (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' aria-hidden='true'><line x1='2' x2='{w - 2}' y1='{base + 1.5}' y2='{base + 1.5}' class='gd'/>"
           f"<path d='M{m:.1f} {base - 9} Q {(m + x) / 2:.1f} {base - 9 + sag + 5:.1f} {x:.1f} {base - 5}' class='ln'/><rect x='{m - 1.6:.1f}' y='{base - 14}' width='3.2' height='15.5' class='ms'/>{dog}</svg>")
    return f"<span class='kq-lg' role='img' aria-label='{say(d)}' title='{say(d)}'>{svg}" + (f"<b>{d:+.0%}</b>" if num else "") + (f"<small>{label}</small>" if label else "") + "</span>"


def number(v: str, unit: str = "", cap: str = "") -> str:
    """開版的大數字。v 本身就是要給人看的字串；沒有可靠的數字就不要呼叫。"""
    e = lambda s: _h.escape(str(s))                                            # noqa: E731
    return f"<div class='kq-no'><div class='v{' lg' if len(str(v)) >= 5 else ''}'>{e(v)}" + (f"<small>{e(unit)}</small>" if unit else "") + "</div>" + (f"<p>{e(cap)}</p>" if cap else "") + "</div>"
