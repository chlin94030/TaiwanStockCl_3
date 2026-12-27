"""v3.49.9 插圖與圖版：兩色套印（黃＋藍＋墨）的雜誌插圖，主角是科斯托蘭尼的比喻——主人是經濟，狗是股價，狗會跑前跑後，最後回到主人身邊。

· 插圖一律用 SVG 畫，不用外部圖片；能放資料的地方就放真的資料（地面＝指數走勢、牽繩長度＝離年線多遠、蛋盒＝今天的八檔與資金比重）。
· 顏色只走 CSS 變數（--y 黃、--b 藍、--ink 墨、--paper 紙），深色模式同一張圖換夜色。
· 紅與綠只留給漲跌，插圖不用。
"""
from __future__ import annotations

import html
import itertools
import math

import numpy as np

_n = itertools.count(1)


def _id(p: str) -> str:
    return f"{p}{next(_n)}"


def esc(x) -> str:
    return html.escape("" if x is None else str(x), quote=True)


def ok(x) -> bool:
    try:
        return x is not None and math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- 印刷底紋
def dots(pid: str, color: str = "var(--b)", step: float = 6, r: float = 1.7, ang: float = 35) -> str:
    """網點。"""
    return (f"<pattern id='{pid}' width='{step}' height='{step}' patternUnits='userSpaceOnUse' patternTransform='rotate({ang})'>"
            f"<circle cx='{step / 2}' cy='{step / 2}' r='{r}' style='fill:{color}'/></pattern>")


def fade(pid: str, y0: float, y1: float, a0: float = 1, a1: float = 0) -> str:
    """上下淡出的遮罩（讓網點有漸層）。"""
    return (f"<linearGradient id='{pid}g' x1='0' x2='0' y1='{y0}' y2='{y1}' gradientUnits='userSpaceOnUse'><stop offset='0' stop-color='#fff' stop-opacity='{a0}'/>"
            f"<stop offset='1' stop-color='#fff' stop-opacity='{a1}'/></linearGradient><mask id='{pid}'><rect x='-50' y='-50' width='2000' height='1200' fill='url(#{pid}g)'/></mask>")


# ---------------------------------------------------------------- 主角：台灣犬
def _g(inner: str, x: float, y: float, s: float, flip: bool = False, rot: float = 0) -> str:
    return f"<g transform='translate({x:.1f} {y:.1f}) scale({-s if flip else s:.3f} {s:.3f})" + (f" rotate({rot})" if rot else "") + f"'>{inner}</g>"


_HEAD = ("M0 0 C4 -8 7 -17 9 -26 L15 -42 L22 -27 C29 -25 35 -21 39 -15 L58 -7 C62 -4 60 2 55 3 C47 6 39 7 33 9 C29 17 27 25 23 34 L-14 22 C-8 16 -3 8 0 0Z")


def _head(col="var(--dog)") -> str:
    """頭、頸、項圈；原點在頸背。臉朝右。"""
    k = _id("hd")
    return (f"<clipPath id='{k}'><path d='{_HEAD}'/></clipPath><path d='{_HEAD}' style='fill:{col}'/><path d='M15 -42 L22 -27 L16 -24Z' style='fill:var(--b)' opacity='.9'/>"
            "<circle cx='32' cy='-12' r='2.5' style='fill:var(--paper)'/><path d='M56 -7.5 a4.2 4.2 0 1 1 -1 8z' style='fill:var(--ink)'/>"
            f"<path d='M-20 11 L34 24 L32 32 L-22 19Z' clip-path='url(#{k})' style='fill:var(--collar)'/>"
            "<circle cx='21' cy='32' r='4.4' style='fill:var(--collar);stroke:var(--dog);stroke-width:1.4'/>")


def dog(pose: str = "walk", x: float = 0, y: float = 0, s: float = 1, flip: bool = False) -> str:
    """台灣犬。原點＝腳底中央，朝右。pose：walk、run、sit、jump、sniff、sleep。"""
    d, far = "fill:var(--dog)", "fill:var(--b)"
    if pose == "walk":
        b = ("<path d='M-34 -62 C-56 -72 -62 -98 -44 -108 C-35 -113 -28 -106 -32 -99 C-40 -94 -40 -80 -26 -74Z' style='%s'/>" % d
             + f"<path d='M18 -46 L10 -22 L16 -2 L27 -2 L24 -20 L34 -42Z M-28 -44 L-20 -24 L-26 -4 L-15 -3 L-8 -24 L-10 -44Z' style='{far}'/>"
             + f"<path d='M-40 -62 C-36 -78 -20 -84 0 -82 C20 -80 36 -84 46 -92 L70 -58 C66 -48 60 -42 52 -40 L60 -20 L72 -3 L60 -1 L46 -18 L36 -38 C18 -40 4 -42 -8 -46 L-20 -30 L-34 -18 L-40 0 L-51 0 L-49 -20 L-36 -38 C-42 -46 -43 -54 -40 -62Z' style='{d}'/>"
             + _g(_head(), 46, -92, 1))
    elif pose == "run":
        b = (f"<path d='M-46 -66 C-74 -66 -88 -84 -78 -98 C-72 -105 -64 -100 -66 -93 C-68 -82 -56 -76 -42 -76Z' style='{d}'/>"
             + f"<path d='M26 -50 L50 -40 L72 -48 L76 -40 L50 -28 L20 -38Z M-34 -50 L-56 -34 L-80 -36 L-82 -28 L-54 -22 L-24 -40Z' style='{far}'/>"
             + f"<path d='M-52 -66 C-46 -80 -26 -84 -4 -82 C18 -80 34 -84 46 -92 L70 -58 C66 -48 58 -44 50 -43 L72 -28 L92 -30 L93 -20 L68 -17 L38 -36 C18 -40 2 -42 -10 -46 L-32 -28 L-58 -18 L-74 -4 L-83 -9 L-66 -28 L-46 -42 C-53 -50 -55 -58 -52 -66Z' style='{d}'/>"
             + _g(_head(), 46, -92, 1, rot=8))
    elif pose == "sit":
        b = (f"<path d='M-34 -6 C-62 -6 -70 -30 -54 -40 C-46 -44 -40 -36 -46 -30 C-52 -22 -40 -16 -28 -18Z' style='{d}'/>"
             + f"<path d='M8 -96 L34 -62 C36 -48 34 -36 32 -26 L34 -4 L42 0 L16 0 L16 -22 C8 -20 2 -16 2 -10 L10 0 L-34 0 C-44 -10 -42 -34 -30 -52 C-20 -68 -8 -78 -2 -90Z' style='{d}'/>"
             + f"<path d='M20 -30 L22 0 L32 0 L30 -30Z' style='{far}'/>" + _g(_head(), 8, -98, 1))
    elif pose == "jump":
        b = (f"<path d='M-52 -44 C-74 -30 -92 -38 -90 -54 C-88 -63 -79 -62 -78 -54 C-78 -46 -66 -48 -54 -58Z' style='{d}'/>"
             + f"<path d='M20 -72 L48 -76 L62 -92 L69 -86 L54 -64 L22 -58Z M-40 -40 L-52 -18 L-72 -10 L-69 -1 L-44 -8 L-28 -32Z' style='{far}'/>"
             + f"<path d='M-56 -50 C-54 -66 -36 -74 -16 -80 C6 -87 20 -98 28 -110 L58 -84 C57 -74 52 -68 46 -64 L70 -66 L84 -80 L91 -73 L74 -54 L38 -50 C22 -46 8 -42 -8 -38 L-24 -16 L-44 2 L-52 -5 L-38 -24 L-34 -36 C-46 -36 -56 -42 -56 -50Z' style='{d}'/>"
             + _g(_head(), 28, -110, 1, rot=-14))
    elif pose == "sniff":
        b = ("<path d='M-34 -62 C-56 -72 -62 -98 -44 -108 C-35 -113 -28 -106 -32 -99 C-40 -94 -40 -80 -26 -74Z' style='%s'/>" % d
             + f"<path d='M18 -46 L12 -22 L16 -2 L27 -2 L25 -20 L34 -42Z M-28 -44 L-20 -24 L-24 -2 L-13 -2 L-8 -24 L-10 -44Z' style='{far}'/>"
             + f"<path d='M-40 -62 C-36 -78 -20 -84 0 -82 C18 -81 34 -80 48 -72 L58 -44 C54 -40 50 -38 46 -38 L48 -18 L52 0 L40 0 L36 -18 L30 -38 C14 -40 4 -42 -8 -46 L-20 -30 L-34 -18 L-38 0 L-49 0 L-48 -20 L-36 -38 C-42 -46 -43 -54 -40 -62Z' style='{d}'/>"
             + _g(_head(), 50, -76, 1, rot=52))
    else:                                                                                               # sleep
        b = (f"<path d='M-58 -2 C-66 -26 -44 -46 -12 -46 C24 -46 52 -34 56 -10 C58 0 50 2 40 2 L-46 2Z' style='{d}'/>"
             + f"<path d='M-54 -12 C-66 2 -30 10 0 6 C6 5 6 -4 0 -4 C-20 -2 -40 0 -46 -14Z' style='{far}'/>"
             + _g(_head(), 30, -24, .92, rot=26))
    return _g(b, x, y, s, flip)


def man(x: float = 0, y: float = 0, s: float = 1, flip: bool = False, hand: tuple = (44, -84)) -> str:
    """主人：禮帽、長大衣、慢慢走。原點＝腳底，朝右；hand＝牽繩的手（自己的座標）。"""
    hx, hy = hand
    b = ("<path d='M-10 -46 L-24 -4 L-34 0 L-34 4 L-14 4 L2 -44Z' style='fill:var(--ink)'/>"
         "<path d='M4 -46 L14 -22 L16 0 L34 0 L34 5 L6 5 L2 -20 L-6 -44Z' style='fill:var(--ink)'/>"
         "<path d='M-14 -134 C-4 -142 12 -142 20 -132 C28 -114 28 -76 32 -44 C16 -36 -10 -36 -28 -44 C-26 -78 -24 -112 -14 -134Z' style='fill:var(--b)'/>"
         "<path d='M4 -138 L10 -120 L4 -40 L0 -40 L2 -120Z' style='fill:var(--paper)'/><path d='M3 -134 L9 -134 L8 -126 L11 -108 L5 -100 L1 -108 L4 -126Z' style='fill:var(--collar)'/>"
         f"<path d='M{8 if hx > 0 else 4} -118 Q{hx * .55 + (6 if hx > 0 else -2):.0f} {hy - 14} {hx} {hy}' style='fill:none;stroke:var(--b2);stroke-width:13;stroke-linecap:round'/>"
         f"<circle cx='{hx + 2}' cy='{hy - 1}' r='6' style='fill:var(--paper);stroke:var(--ink);stroke-width:2'/>"
         "<path d='M-6 -146 C-10 -164 0 -176 12 -174 C22 -172 25 -164 25 -158 L31 -152 L25 -149 C25 -142 20 -138 12 -138 L-2 -138Z' style='fill:var(--paper);stroke:var(--ink);stroke-width:2.4;stroke-linejoin:round'/>"
         "<path d='M-8 -160 C-12 -148 -8 -142 -3 -141 L0 -158Z' style='fill:var(--ink)'/><path d='M14 -148 L25 -147 L24 -143 C19 -141 15 -143 14 -148Z' style='fill:var(--ink)'/><circle cx='17' cy='-160' r='1.9' style='fill:var(--ink)'/>"
         "<path d='M-18 -166 C-6 -172 22 -174 34 -166 C34 -163 30 -162 26 -163 C12 -166 0 -164 -12 -161 C-17 -160 -20 -163 -18 -166Z' style='fill:var(--ink)'/>"
         "<path d='M-8 -168 C-10 -186 -4 -194 8 -192 C20 -194 24 -184 22 -170 C12 -172 2 -171 -8 -168Z' style='fill:var(--ink)'/><path d='M-8 -169 C2 -172 12 -173 22 -171 L22 -176 C12 -178 2 -177 -8 -174Z' style='fill:var(--collar)'/>")
    return _g(b, x, y, s, flip)


# ---------------------------------------------------------------- 道具
def _p(d: str, f: str = "ink", extra: str = "") -> str:
    return f"<path d='{d}' style='fill:var(--{f});{extra}'/>"


def _l(d: str, w: float = 3, c: str = "ink", extra: str = "") -> str:
    return f"<path d='{d}' style='fill:none;stroke:var(--{c});stroke-width:{w};stroke-linecap:round;stroke-linejoin:round;{extra}'/>"


def _c(x, y, r, f="ink", extra="") -> str:
    return f"<circle cx='{x}' cy='{y}' r='{r}' style='fill:var(--{f});{extra}'/>"


def egg(x: float, y: float, r: float, f: str = "paper") -> str:
    """一顆蛋；(x, y)＝底部中央，r＝半寬。"""
    k, h = _id("eg"), r * 2.62
    d = f"M{x} {y} C{x - r * 1.05:.1f} {y} {x - r:.1f} {y - h * .52:.1f} {x - r * .62:.1f} {y - h * .78:.1f} C{x - r * .4:.1f} {y - h:.1f} {x + r * .4:.1f} {y - h:.1f} {x + r * .62:.1f} {y - h * .78:.1f} C{x + r:.1f} {y - h * .52:.1f} {x + r * 1.05:.1f} {y} {x} {y}Z"
    return (f"<clipPath id='{k}'><path d='{d}'/></clipPath><path d='{d}' style='fill:var(--{f})'/>"
            f"<g clip-path='url(#{k})'><ellipse cx='{x + r * 1.08:.1f}' cy='{y - h * .26:.1f}' rx='{r * .62:.1f}' ry='{h * .52:.1f}' style='fill:url(#dt)' opacity='.9'/></g>"
            f"<path d='{d}' style='fill:none;stroke:var(--ink);stroke-width:2.4'/>")


def _skyline(w: float, y: float, f: str = "b", op: float = .2) -> str:
    """遠方城市：101 與幾排樓。"""
    hs = [38, 62, 48, 80, 54, 96, 60, 44, 72, 50, 88, 58, 40, 66, 52, 78, 46, 60, 36, 70]
    x, out = -6, []
    for i in range(60):
        if x > w:
            break
        a, b = 26 + (i * 7) % 18, hs[i % len(hs)]
        out.append(f"M{x} {y} V{y - b} H{x + a} V{y}Z")
        x += a + 3
    t = w * .74
    tower = f"M{t - 13} {y} L{t - 10} {y - 60} " + " ".join(f"L{t - 13} {y - 62 - k * 13} L{t - 9} {y - 73 - k * 13}" for k in range(7)) + f" L{t - 3} {y - 160} L{t} {y - 190} L{t + 3} {y - 160} " + " ".join(f"L{t + 9} {y - 73 - k * 13} L{t + 13} {y - 62 - k * 13}" for k in range(6, -1, -1)) + f" L{t + 10} {y - 60} L{t + 13} {y}Z"
    return f"<path d='{' '.join(out)} {tower}' style='fill:var(--{f})' opacity='{op}'/>"


SCENES = ("walk", "paper", "two", "globe", "bark", "watch", "rain", "hill", "chain", "eggs", "podium", "candles", "hole", "lens", "basket", "seesaw", "scale", "nap", "flask", "sign", "crown")


def _scene(k: str, w: float, h: float) -> str:
    g = h - 26                                                                                            # 地面
    m = w / 2
    floor = f"<rect x='-2000' y='{g}' width='{w + 4000}' height='300' style='fill:var(--ink)'/>"
    sun = lambda x, y, r: _c(x, y, r, "sun") + f"<circle cx='{x}' cy='{y}' r='{r}' style='fill:url(#dt)' opacity='.55'/>"           # noqa: E731
    if k in ("walk", "hill"):
        hill = f"M-2000 {g + 260} V{g - 14} L-20 {g - 18} C{w * .2} {g - 64} {w * .42} {g + 8} {w * .62} {g - 22} C{w * .8} {g - 48} {w * .9} {g - 40} {w + 20} {g - 62} L{w + 2000} {g - 50} V{g + 260}Z"
        return sun(w * .8, h * .34, 52) + _skyline(w, g - 4) + _p(hill) + man(w * .3, g - 26, .95) + dog("walk", w * .66, g - 20, .98) + _l(f"M{w * .3 + 44} {g - 106} C{w * .45} {g - 60} {w * .53} {g - 62} {w * .66 + 44} {g - 90}", 3, "collar")
    if k == "paper":                                                                                      # 叼著報紙
        roll = _g("<rect x='-34' y='-11' width='72' height='22' rx='9' style='fill:var(--paper);stroke:var(--ink);stroke-width:2.6'/>" + _l("M-22 -3 H24 M-22 4 H12", 2) + "<ellipse cx='38' cy='0' rx='5' ry='11' style='fill:var(--sun);stroke:var(--ink);stroke-width:2.4'/>", m + 116, g - 118, 1.15, rot=-8)
        return sun(w * .22, h * .38, 58) + _skyline(w, g) + floor + dog("walk", m, g, 1.3) + roll
    if k == "two":                                                                                        # 台股與美股一起跑
        return sun(w * .5, h * .4, 74) + floor + dog("run", w * .3, g - 4, .98) + dog("run", w * .72, g - 4, .98) + _l(f"M{w * .3 + 50} {g - 74} C{w * .45} {g - 100} {w * .5} {g - 60} {w * .72 - 60} {g - 66}", 3, "collar")
    if k == "globe":
        r, x, y = 74, w * .32, g - 74
        return _c(x, y, r, "paper", "stroke:var(--ink);stroke-width:3") + f"<circle cx='{x}' cy='{y}' r='{r}' style='fill:url(#dt)' opacity='.5'/>" + _p(f"M{x - 60} {y - 34} C{x - 30} {y - 62} {x - 2} {y - 58} {x + 4} {y - 34} C{x - 4} {y - 14} {x - 30} {y - 18} {x - 34} {y + 8} C{x - 52} {y + 10} {x - 66} {y - 8} {x - 60} {y - 34}Z M{x + 18} {y + 6} C{x + 40} {y - 8} {x + 62} {y + 2} {x + 58} {y + 26} C{x + 44} {y + 50} {x + 20} {y + 44} {x + 18} {y + 6}Z", "b") + _l(f"M{x - 74} {y} C{x - 40} {y + 24} {x + 40} {y + 24} {x + 74} {y} M{x} {y - 74} C{x + 34} {y - 40} {x + 34} {y + 40} {x} {y + 74}", 1.8) + floor + dog("sit", w * .72, g, 1.3, flip=True)
    if k == "bark":
        x = w * .4
        return floor + _p(f"M{w * .84} {h * .06} l-58 96 h40 l-24 84 l84 -112 h-44 l28 -68z", "sun", "stroke:var(--ink);stroke-width:3;stroke-linejoin:round") + dog("run", w * .36, g - 2, 1.22)
    if k == "watch":                                                                                      # 盯著時鐘
        x, y, r = w * .3, h * .42, 62
        return _c(x, y, r, "paper", "stroke:var(--ink);stroke-width:5") + "".join(_l(f"M{x + (r - 12) * math.sin(a):.1f} {y - (r - 12) * math.cos(a):.1f} L{x + (r - 6) * math.sin(a):.1f} {y - (r - 6) * math.cos(a):.1f}", 3) for a in (j * math.pi / 6 for j in range(12))) + _l(f"M{x} {y} L{x - 26} {y - 20} M{x} {y} L{x + 6} {y - 42}", 5) + _c(x, y, 5, "b") + floor + dog("sit", w * .7, g, 1.3, flip=True)
    if k == "rain":                                                                                       # 撐傘看天氣
        x = w * .4
        return "".join(_l(f"M{(j * 47) % (w + 30)} {8 + (j * 31) % 150} l-9 24", 2.6, "b") for j in range(26)) + floor + _g(man(0, 0, 1, hand=(30, -112)) + _l("M32 -60 V-236", 4) + _p("M-62 -194 C-40 -254 104 -254 128 -194 C112 -206 92 -206 80 -193 C62 -206 4 -206 -14 -193 C-28 -206 -48 -206 -62 -194Z", "sun", "stroke:var(--ink);stroke-width:2.6;stroke-linejoin:round"), x, g - 2, .84) + dog("sit", x + 106, g, .8)
    if k == "chain":                                                                                      # 一條牽繩牽一串
        xs = [w * .1, w * .3, w * .54, w * .82]
        return floor + "".join(dog("walk", x, g, s_) for x, s_ in zip(xs, (.46, .6, .78, 1.0))) + _l(f"M{xs[0] + 26} {g - 48} C{xs[0] + 50} {g - 84} {xs[1]} {g - 40} {xs[1] + 32} {g - 62} C{xs[1] + 60} {g - 100} {xs[2]} {g - 54} {xs[2] + 42} {g - 78} C{xs[2] + 70} {g - 120} {xs[3]} {g - 70} {xs[3] + 50} {g - 98}", 3, "sun")
    if k == "eggs":
        xs = [w * .1 + j * w * .105 for j in range(5)]
        box = _p(f"M{w * .03} {g - 34} H{w * .6} L{w * .575} {g} H{w * .055}Z", "b") + f"<path d='M{w * .03} {g - 34} H{w * .6} L{w * .575} {g} H{w * .055}Z' style='fill:url(#dk)' opacity='.35'/>"
        return "".join(egg(x, g - 22, 21) for x in xs) + box + floor + dog("sniff", w * .77, g, 1.2, flip=True)
    if k == "podium":
        st = lambda x, a, f: _p(f"M{x - 48} {g} V{g - a} H{x + 48} V{g}Z", f) + _l(f"M{x - 48} {g} V{g - a} H{x + 48} V{g}", 2.4)                   # noqa: E731
        return st(m - 98, 44, "paper") + st(m + 98, 30, "paper") + st(m, 74, "sun") + floor + dog("sit", m, g - 74, .96) + dog("sit", m - 100, g - 44, .74) + dog("sit", m + 98, g - 30, .74, flip=True)
    if k == "candles":
        ys = [(26, 60, 0), (52, 74, 1), (40, 88, 1), (82, 52, 0), (74, 96, 1), (112, 70, 1)]
        out = ""
        for j, (b0, ln, f) in enumerate(ys):
            x = w * .08 + j * w * .09
            out += _l(f"M{x + 11} {g - b0 - ln - 16} V{g - b0 + 12}", 3) + _p(f"M{x} {g - b0 - ln} H{x + 22} V{g - b0} H{x}Z", "sun" if f else "b", "stroke:var(--ink);stroke-width:2.6")
        return out + floor + dog("sniff", w * .8, g, 1.2, flip=True)
    if k == "hole":                                                                                       # 從谷底跳出來
        v = f"M-2000 {g + 260} V{g - 14} H-150 C-70 {g - 14} -60 {g - 112} 10 {g - 112} H{w * .2} C{w * .3} {g - 108} {w * .34} {g + 4} {w * .46} {g + 4} C{w * .58} {g + 4} {w * .62} {g - 62} {w * .74} {g - 66} H{w + 2000} V{g + 260}Z"
        return sun(w * .86, h * .28, 46) + _p(v) + f"<path d='{v}' style='fill:url(#dk)' opacity='.3'/>" + dog("jump", w * .56, g - 40, 1.15) + _l(f"M{w * .37} {g - 6} C{w * .39} {g - 40} {w * .42} {g - 62} {w * .46} {g - 74}", 3, "sun", "stroke-dasharray:2 9")
    if k == "lens":
        x, y, r = w * .31, g - 84, 66
        return floor + _l(f"M{x + 46} {y + 46} L{x + 96} {y + 90}", 15) + _c(x, y, r, "paper", "stroke:var(--ink);stroke-width:9") + _l(f"M{x - 44} {y + 22} L{x - 22} {y + 2} L{x - 4} {y + 14} L{x + 18} {y - 22} L{x + 42} {y - 34}", 5, "b") + _c(x + 42, y - 34, 6, "sun", "stroke:var(--ink);stroke-width:2.4") + dog("sniff", w * .76, g, 1.2, flip=True)
    if k == "basket":
        x = w * .33
        b = f"M{x - 86} {g - 52} H{x + 86} L{x + 66} {g} H{x - 66}Z"
        return _l(f"M{x - 74} {g - 52} C{x - 66} {g - 176} {x + 66} {g - 176} {x + 74} {g - 52}", 8) + "".join(egg(x + d, g - 40 - (6 if j % 2 else 0), 22) for j, d in enumerate((-52, -20, 14, 48))) + _p(b, "sun", "stroke:var(--ink);stroke-width:2.6") + _l(" ".join(f"M{x - 80 + j * 20} {g - 50} L{x - 62 + j * 17} {g - 2}" for j in range(9)) + f" M{x - 80} {g - 34} H{x + 80} M{x - 73} {g - 17} H{x + 73}", 1.6) + floor + dog("sit", w * .75, g, 1.25, flip=True)
    if k == "seesaw":
        return floor + _p(f"M{m} {g - 52} L{m + 34} {g} H{m - 34}Z", "sun", "stroke:var(--ink);stroke-width:2.6") + _l(f"M{w * .1} {g - 28} L{w * .9} {g - 84}", 11) + _g(man(0, 0, .86), w * .24, g - 44, 1, rot=-8) + _g(dog("sit", 0, 0, 1.0, flip=True), w * .77, g - 78, 1, rot=-8)
    if k == "scale":                                                                                      # 狗上體重計
        x = w * .6
        return _p(f"M{x - 80} {g - 16} H{x + 80} V{g} H{x - 80}Z", "paper", "stroke:var(--ink);stroke-width:3") + _l(f"M{x - 118} {g} V{g - 150}", 9) + _c(x - 118, g - 158, 40, "paper", "stroke:var(--ink);stroke-width:5") + _l(f"M{x - 118} {g - 158} L{x - 140} {g - 176}", 4, "b") + _c(x - 118, g - 158, 4.5) + "".join(_l(f"M{x - 118 + 31 * math.sin(a):.1f} {g - 158 - 31 * math.cos(a):.1f} L{x - 118 + 35 * math.sin(a):.1f} {g - 158 - 35 * math.cos(a):.1f}", 2.4) for a in (-2.2, -1.5, -.75, 0, .75, 1.5, 2.2)) + floor + dog("sit", x + 6, g - 16, 1.16)
    if k == "nap":
        return _c(w * .82, h * .26, 32, "sun") + _c(w * .82 + 14, h * .26 - 8, 28, "field") + _p(f"M{m - 118} {g} C{m - 118} {g - 24} {m + 118} {g - 24} {m + 118} {g}Z", "b") + floor + dog("sleep", m - 6, g - 10, 1.4) + "".join(_l(f"M{m + 96 + j * 24} {h * .5 - j * 26} h{11 + j * 4} l-{11 + j * 4} {13 + j * 4} h{11 + j * 4}", 3.4, "paper") for j in range(3))
    if k == "flask":
        x = w * .32
        f_ = f"M{x - 16} {g - 146} H{x + 16} V{g - 92} L{x + 62} {g - 14} C{x + 66} {g - 4} {x + 60} {g} {x + 52} {g} H{x - 52} C{x - 60} {g} {x - 66} {g - 4} {x - 62} {g - 14} L{x - 16} {g - 92}Z"
        return _p(f_, "paper") + _p(f"M{x - 40} {g - 52} C{x - 14} {g - 62} {x + 14} {g - 42} {x + 40} {g - 52} L{x + 62} {g - 14} C{x + 66} {g - 4} {x + 60} {g} {x + 52} {g} H{x - 52} C{x - 60} {g} {x - 66} {g - 4} {x - 62} {g - 14}Z", "sun") + _l(f_, 4) + _l(f"M{x - 24} {g - 146} H{x + 24}", 7) + "".join(_c(x + a, g - b, r, "b") for a, b, r in ((-18, 24, 7), (12, 34, 5), (26, 16, 8), (4, 168, 6), (18, 190, 9), (-10, 204, 5))) + floor + dog("sit", w * .72, g, 1.3, flip=True)
    if k == "sign":
        x = w * .34
        arrow = lambda y, d, f: _p(f"M{x - 62 * d} {y - 17} H{x + 48 * d} L{x + 70 * d} {y} L{x + 48 * d} {y + 17} H{x - 62 * d}Z", f, "stroke:var(--ink);stroke-width:2.6;stroke-linejoin:round")                 # noqa: E731
        return _l(f"M{x} {g} V{g - 190}", 8) + arrow(g - 164, 1, "sun") + arrow(g - 122, -1, "paper") + arrow(g - 80, 1, "b") + floor + dog("sit", w * .74, g, 1.25, flip=True)
    if k == "crown":                                                                                      # 自由女神冠
        x = w * .56
        return sun(w * .24, h * .46, 70) + floor + dog("sit", x, g, 1.3) + _g(_p("M-22 8 C-16 -4 18 -8 28 2 L28 9 C14 2 -8 4 -20 14Z", "sun", "stroke:var(--ink);stroke-width:2.2") + _l("M-16 0 L-24 -20 M-7 -4 L-9 -28 M4 -6 L8 -31 M14 -5 L25 -26 M23 -1 L40 -15", 4.4, "sun"), x + 30, g - 164, 1.1, rot=6)
    return ""


def scene(k: str, w: int = 420, h: int = 250, cls: str = "") -> str:
    """一張插圖；底色由外層決定。"""
    b = _scene(k, w, h)
    d, e = _id("dt"), _id("dk")
    b = b.replace("url(#dt)", f"url(#{d})").replace("url(#dk)", f"url(#{e})")
    return (f"<svg class='kq-sc {cls}' viewBox='0 0 {w} {h}' preserveAspectRatio='xMaxYMax meet' role='img' aria-hidden='true'><defs>{dots(d, 'var(--b)')}{dots(e, 'var(--paper)', 7, 1.5)}</defs>{b}</svg>")


# ---------------------------------------------------------------- 封面：地面就是大盤
def _sprite(k: str, x: float, y: float, h: float, flip: bool = False) -> tuple[str, float]:
    """去背玩偶（static/art/x_*.webp）：腳底中心放在 (x, y)，身高 h。回傳（SVG, 身寬）。"""
    from . import photo as F
    q = F.index()[f"x_{k}"]
    a, b, c, d = q["body"]
    s = h / (d - b)
    g = f"<image href='{F.URL}x_{k}.webp' x='{-(a + c) / 2 * s:.1f}' y='{-d * s:.1f}' width='{q['w'] * s:.1f}' height='{q['h'] * s:.1f}'/>"
    return f"<g transform='translate({x:.1f} {y:.1f}){' scale(-1 1)' if flip else ''}'>{g}</g>", (c - a) * s


def _leash3d(pts, zz, at, w, h, xm, xd, dist, lab, info, label) -> str:
    """牽繩圖（v3.50.0）：同一份資料，人和狗換成攝影棚裡的木頭玩偶。"""
    a, b, c, e = _id("sk"), _id("ld"), _id("sh"), _id("sf")
    line = "M" + " L".join(f"{x:.1f} {v:.1f}" for x, v in pts)
    hm = h * .47
    ym, yd = max(at(xm - 14), at(xm + 14)) + 4, max(at(xd - 40), at(xd + 40)) + 4
    m, mw = _sprite("man", xm, ym, hm)
    d, dw = _sprite("dog" if dist is None or abs(dist) < .08 else "run", xd, yd, hm * .7)
    front = dist is None or dist >= 0
    hx, hy = xm + mw * (.46 if front else -.4), ym - hm * .395
    cx, cy = xd + dw * .145, yd - hm * .7 * .66
    sag = 26 + h * .1 * (1 - min(abs(dist or 0) / .12, 1))
    leash = f"<path d='M{hx:.0f} {hy:.0f} Q{(hx + cx) / 2:.0f} {(hy + cy) / 2 + sag:.0f} {cx:.0f} {cy:.0f}' fill='none' stroke='#fff' stroke-width='3.2' stroke-linecap='round'/>"
    avg = f"<path d='M{' L'.join(f'{x:.1f} {v:.1f}' for x, v in zz)}' fill='none' stroke='#fff' stroke-width='3' stroke-linecap='round' stroke-dasharray='1 9'/>" if zz else ""
    defs = (f"<linearGradient id='{a}' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#ffd65c'/><stop offset='1' stop-color='#f3a92b'/></linearGradient>"
            f"<linearGradient id='{b}' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='#3450e0'/><stop offset='1' stop-color='#1a2a96'/></linearGradient>"
            f"<filter id='{c}' x='-5%' y='-40%' width='110%' height='180%'><feGaussianBlur stdDeviation='14'/></filter><filter id='{e}' x='-20%' y='-80%' width='140%' height='260%'><feGaussianBlur stdDeviation='5'/></filter>")
    land = f"{line} L{w + 10} {h + 10} L-10 {h + 10}Z"
    body = (f"<rect width='{w}' height='{h}' fill='url(#{a})'/><path d='{land}' transform='translate(0 -10)' fill='#a8620a' opacity='.28' filter='url(#{c})'/><path d='{land}' fill='url(#{b})'/>"
            f"<path d='{line}' fill='none' stroke='#8ea3ff' stroke-width='2.5' opacity='.9'/>{avg}")
    sd = lambda x, y, r: f"<ellipse cx='{x + r * .35:.0f}' cy='{y - 3:.0f}' rx='{r:.0f}' ry='{r * .13:.0f}' fill='#0b1238' opacity='.5' filter='url(#{e})'/>"     # noqa: E731
    order = sd(xm, ym, mw * .55) + sd(xd, yd, dw * .5) + m + d + leash
    return (f"<svg class='kq-cov d3' viewBox='0 0 {w} {h}' preserveAspectRatio='xMidYMax slice' role='img' aria-label='{esc(info['text'] or label)}'><defs>{defs}</defs>{body}{order}{lab}</svg>")


def cover(px, avg=None, w: int = 1240, h: int = 560, label: str = "加權指數", days: int = 120) -> tuple[str, dict]:
    """封面插圖＝一張真的圖：地面是最近半年的指數，牽繩長度是指數離 240 日均線多遠。
    高於均線，狗跑在主人前面；低於均線，狗落在後面。回傳（SVG, {dist, last, avg, text}）。資料不足就畫沒有資料的版本。"""
    a = np.asarray(px if px is not None else [], float)
    a = a[np.isfinite(a)]
    info = {"dist": None, "last": None, "avg": None, "text": ""}
    d, e = _id("dt"), _id("dk")
    if len(a) >= 30:
        m = np.asarray(avg, float) if avg is not None else np.convolve(np.r_[np.full(239, np.nan), a], np.ones(240) / 240, "valid") if len(a) >= 240 else np.full(len(a), np.nan)
        m = m[-len(a):]
        y, z = a[-days:], m[-days:]
        info["last"] = float(y[-1])
        if ok(z[-1]):
            info |= {"avg": float(z[-1]), "dist": float(y[-1] / z[-1] - 1)}
    else:
        y, z = 100 + 6 * np.sin(np.linspace(0, 6, days)) + np.linspace(0, 8, days), np.full(days, np.nan)
    k = np.convolve(np.r_[[y[0]] * 2, y, [y[-1]] * 2], np.ones(5) / 5, "valid")
    pool = np.r_[k, z[np.isfinite(z)]]
    lo, hi = float(pool.min()), float(pool.max())
    top, bot = h * .62, h * .83
    Y = lambda v: bot - (v - lo) / max(hi - lo, 1e-9) * (bot - top)                                       # noqa: E731
    X = np.linspace(-10, w + 10, len(k))
    pts = [(float(x), float(Y(v))) for x, v in zip(X, k)]
    at = lambda x: float(np.interp(x, X, [q[1] for q in pts]))                                            # noqa: E731
    line = "M" + " L".join(f"{x:.1f} {v:.1f}" for x, v in pts)
    land = f"{line} L{w + 10} {h + 10} L-10 {h + 10}Z"
    dist = info["dist"]
    s = h / 400
    gap = 150 * s + min(abs(dist or 0) / .15, 1) * h * .42
    if dist is None or dist >= 0:
        xd = w - 128 * s
        xm = xd - gap
    else:
        xm = w - 92 * s
        xd = xm - gap
    ym, yd = max(at(xm - 12), at(xm + 12)) + 3, max(at(xd - 34), at(xd + 40)) + 3
    pose = "walk" if dist is None or abs(dist) < .08 else "run"
    leash = (_l(f"M{xm + 44 * s:.0f} {ym - 84 * s:.0f} Q{(xm + xd) / 2 + 40:.0f} {max(ym, yd) - 40 - min(abs(dist or 0) / .15, 1) * 46:.0f} {xd + 58 * s:.0f} {yd - 74 * s:.0f}", 3.4, "collar") if dist is None or dist >= 0 else
             _l(f"M{xm - 44 * s:.0f} {ym - 84 * s:.0f} Q{(xm + xd) / 2:.0f} {max(ym, yd) - 46:.0f} {xd + 58 * s:.0f} {yd - 74 * s:.0f}", 3.4, "collar"))
    sx, sy, sr = (xm + xd) / 2 + 20, h * .27, h * .19
    body = (_c(sx, sy, sr, "sun") + f"<circle cx='{sx}' cy='{sy}' r='{sr}' style='fill:url(#dt)' opacity='.5'/>" + _skyline(w, h * .74, "b", .17)
            + f"<path d='{land}' style='fill:var(--ink)'/><path d='{land}' style='fill:url(#dk)' opacity='.16'/>")
    lab = ""
    if ok(info["avg"]):
        zz = [(float(x), float(Y(v))) for x, v in zip(X, z) if ok(v)]
        body += _l("M" + " L".join(f"{x:.1f} {v:.1f}" for x, v in zz), 3, "b", "stroke-dasharray:1 8")
        lx, ly = zz[max(3, len(zz) // 14)]
        lab = f"<text x='{max(lx, 18):.0f}' y='{ly - 11:.0f}' class='pt {'b' if ly < at(lx) - 2 else 'p'}'>240 日均線</text>"
        info["text"] = (f"{label}比 240 日均線{'高' if dist >= 0 else '低'} {abs(dist):.1%}，" + ("狗跑在主人前面" if dist >= .02 else "狗落在主人後面" if dist <= -.02 else "狗就在主人腳邊"))
    fig = (man(xm, ym, s, flip=bool(dist is not None and dist < 0)) if not (dist is not None and dist < 0) else man(xm, ym, s, hand=(-44, -84)))
    body += leash + fig + dog(pose, xd, yd, s)
    info["land"] = f"地面是{label}最近 {len(y)} 個交易日的走勢" + ("" if info["last"] else "（資料不足，地形為示意）")
    lab += f"<text x='{w - 24}' y='{h - 18}' text-anchor='end' class='pt p'>{esc(info['land'])}</text>"
    body = body.replace("url(#dt)", f"url(#{d})").replace("url(#dk)", f"url(#{e})")
    from . import photo as F
    if all(F.has(f"x_{k}") for k in ("man", "dog", "run")):                                                # v3.50.0 有照片素材就用木頭玩偶
        zz = [(float(x), float(Y(v))) for x, v in zip(X, z) if ok(v)]
        k = 1 if w > 900 else 1.35                                                                         # 手機版：人和狗拉近一點，才不會被裁掉
        xa, xb = (xm - w * .06, xd - w * .02) if dist is None or dist >= 0 else (xm - w * .03, xd - w * .02 * k)
        return _leash3d(pts, zz, at, w, h, xa, xb, dist, lab.replace("class='pt b'", "class='pt b' style='fill:#1b31a6'"), info, label), info
    return (f"<svg class='kq-cov' viewBox='0 0 {w} {h}' preserveAspectRatio='xMidYMax slice' role='img' aria-label='{esc(info['text'] or label)}'><defs>{dots(d, 'var(--b)')}{dots(e, 'var(--paper)', 8, 1.4)}</defs>{body}{lab}</svg>", info)


def carton(rows: list[dict], w: int = 1200, h: int = 190, top: float | None = None) -> str:
    """蛋盒：今天的名單，一席一顆蛋，蛋的大小＝資金比重。rows＝[{t, name, w}]。"""
    n = len(rows)
    if not n:
        return ""
    d, e = _id("dt"), _id("dk")
    m = top or max(float(r.get("w") or 0) for r in rows) or 1
    step, g = (w - 40) / n, h - 52
    out, lab = "", ""
    for i, r in enumerate(rows):
        x = 20 + step * (i + .5)
        q = 20 + 22 * math.sqrt(float(r.get("w") or 0) / m)
        out += egg(x, g + 4, q)
        lab += (f"<text x='{x:.0f}' y='{g + 23}' class='ct p' text-anchor='middle'>{esc(r['t'])}</text>" + (f"<text x='{x:.0f}' y='{g - q * 1.05:.0f}' class='cw' text-anchor='middle'>{float(r['w']):.0%}</text>" if ok(r.get("w")) else ""))
    box = f"M6 {g - 12} " + " ".join(f"L{20 + step * i:.0f} {g - 12} Q{20 + step * (i + .5):.0f} {g + 12} {20 + step * (i + 1):.0f} {g - 12}" for i in range(n)) + f" L{w - 6} {g - 12} L{w - 22} {h - 6} H22Z"
    body = out + f"<path d='{box}' style='fill:var(--b)'/><path d='{box}' style='fill:url(#dk)' opacity='.25'/>" + lab
    body = body.replace("url(#dt)", f"url(#{d})").replace("url(#dk)", f"url(#{e})")
    return f"<svg class='kq-carton' viewBox='0 0 {w} {h}' role='img' aria-label='今天的名單與資金比重'><defs>{dots(d, 'var(--b)')}{dots(e, 'var(--paper)', 7, 1.5)}</defs>{body}</svg>"


def carton2(rows: list[dict]) -> str:
    """寬螢幕一排；手機分兩排，字才看得清楚。"""
    m = max((float(r.get("w") or 0) for r in rows), default=0) or 1
    k = (len(rows) + 1) // 2
    return f"<div class='kq-desk'>{carton(rows)}</div><div class='kq-mob'>{carton(rows[:k], 420, 170, m)}{carton(rows[k:], 420, 170, m) if rows[k:] else ''}</div>"


# ================================================================ 圖版（真的圖表）
def fig(title: str, desc: str, svg: str, src: str = "") -> str:
    """標題寫結論、楷體寫怎麼看、最後寫來源。"""
    return f"<figure class='kq-fig'><h3>{esc(title)}</h3>" + (f"<p class='d'>{desc}</p>" if desc else "") + svg + (f"<p class='src'>{src}</p>" if src else "") + "</figure>"


def _svg(w, h, body, label="") -> str:
    return f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='{esc(label)}'>{body}</svg>"


PH_W = 366                                                          # 手機版畫布寬：和 390 寬的手機內容區幾乎一樣，字不會被縮小


def _both(big: str, small: str, w: float = 860) -> str:
    """同一張圖畫兩份，依「放這張圖的格子」有多寬只顯示一份（v3.51.0，CSS 的 .pn、.pw）。以前手機和平板把 560～980 寬的圖整張縮小，圖上的字只剩 5～8 px。
    各張圖的 both=True 就會回傳兩份；沒有寫就和以前一樣只有桌面那一份。"""
    k = "pw" if w > 600 else "pn"
    return f"<div class='kq-desk {k}'>{big}</div><div class='kq-mob {k}'>{small}</div>" if big else ""


def _tw(t: str, px: float = 13) -> float:
    """估計一段字的寬度（中文約一個字高、英數約 0.56）。"""
    return sum(px if ord(c) > 255 else px * .56 for c in str(t))


def _ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    if not (ok(lo) and ok(hi)) or hi <= lo:
        return []
    raw = (hi - lo) / n
    m = 10 ** math.floor(math.log10(raw))
    st = next((k * m for k in (1, 2, 2.5, 5, 10) if k * m >= raw), 10 * m)
    a = math.ceil(lo / st - 1e-9) * st
    return [round(a + i * st, 10) for i in range(int((hi - a) / st + 1e-9) + 1)]


def _hover(x0, x1, y0, y1, xm, lines: list[str], w: float, dots_: list | None = None) -> str:
    """滑過或點到就顯示數字；整個欄位都是感應區。"""
    bw = 16 + max(sum(12.6 if ord(c) > 255 else 7 for c in t) for t in lines)
    bx = min(max(xm - bw / 2, 0), w - bw)
    t = "".join(f"<text x='{bx + 8:.0f}' y='{y0 + 17 + i * 17:.0f}'>{esc(q)}</text>" for i, q in enumerate(lines))
    d = "".join(f"<circle cx='{xm:.1f}' cy='{y:.1f}' r='4.5' style='fill:var(--{c});stroke:var(--bg);stroke-width:2'/>" for y, c in dots_ or [])
    return (f"<g class='h' tabindex='-1'><rect x='{x0:.1f}' y='{y0}' width='{max(x1 - x0, 1):.1f}' height='{y1 - y0:.0f}' fill='transparent'/>"
            f"<g class='hv'><path d='M{xm:.1f} {y0} V{y1}' style='stroke:var(--ink);stroke-width:1'/>{d}<rect class='bx' x='{bx:.0f}' y='{y0}' width='{bw:.0f}' height='{8 + 17 * len(lines)}'/>{t}</g></g>")


FAMS = (("動能", ("t_mom", "t_rs", "t_high", "t_ma", "t_ind_mom", "g_seg", "t_macd", "t_kd", "t_rev", "t_above", "t_rsi", "t_bb", "t_vol_surge")), ("營收", ("f_rev",)),
        ("估值獲利", ("f_ep", "f_bp", "f_dy", "f_roe", "f_eps", "f_pe", "f_garp", "f_margin")), ("籌碼", ("c_", "k_")), ("規模與波動", ("f_size", "t_low", "t_max", "t_limit")))                  # v3.50.0 t_max20、t_limitup20 是「避開暴漲股」，不是動能


def family_of(f: str) -> str:
    """畫面用：先查唯一對照表（kosto/families.py），沒列到的（外部傳進來的新代號）才用字首；歸因一律用 families.of()，沒列到就失敗。"""
    from .families import FAMILY
    if f in FAMILY:
        return FAMILY[f] if FAMILY[f] in {n for n, _ in FAMS} else "其他"
    if f.startswith(("t_max", "t_limit")):                                     # 「t_ma」是均線，會先吃掉 t_max20
        return "規模與波動"
    return next((nm for nm, ps in FAMS if any(f.startswith(p) for p in ps)), "其他")


def contrib_small(rows: list[dict], w: int = 380) -> str:
    """手機版：只畫長條，不寫每一格的數字。"""
    names, short = [n for n, _ in FAMS], ("動能", "營收", "估值", "籌碼", "規模")
    M = [{n: sum(float(x["contrib"]) for x in r["detail"] if family_of(x["factor"]) == n) for n in names} for r in rows]
    if not M:
        return ""
    m = max(abs(v) for d in M for v in d.values()) or 1
    L, rh, T = 56, 34, 26
    cw = (w - L - 48) / 5
    h = T + rh * len(M) + 4
    z = .3
    o = "".join(f"<text class='st' x='{L + cw * (i + z):.0f}' y='14'>{n}</text><path d='M{L + cw * (i + z):.0f} {T - 4} V{h - 4}' style='stroke:var(--ink)'/>" for i, n in enumerate(short))
    for q, (r, d) in enumerate(zip(rows, M)):
        y = T + rh * q
        o += f"<path d='M0 {y} H{w}' style='stroke:var(--line2)'/><text class='st' x='0' y='{y + 22}'>{esc(r['t'])}</text><text class='st' x='{w}' y='{y + 22}' text-anchor='end'>{sum(float(x['contrib']) for x in r['detail']):+.2f}</text>"
        for i, n in enumerate(names):
            v, c = d[n], L + cw * (i + z)
            b = min(abs(v) / m * cw * .64, cw * (.64 if v > 0 else z))
            o += f"<rect x='{c if v > 0 else c - b:.1f}' y='{y + 10}' width='{b:.1f}' height='15' style='fill:var(--{'b' if v > 0 else 'ink'})'/>"
    return _svg(w, h, o, "每一檔的加分與扣分來源")


def contrib_plate(rows: list[dict], w: int = 860) -> str:
    """每一檔 × 每一族的加分扣分。rows＝[{t, name, w, detail:[{factor, contrib, zh}]}]。右＝加分（藍）、左＝扣分（墨）；同一把尺。"""
    names = [n for n, _ in FAMS]
    M = []
    for r in rows:
        d = {n: 0.0 for n in names}
        for x in r["detail"]:
            k = family_of(x["factor"])
            d[k if k in d else "籌碼"] += float(x["contrib"])
        M.append(d)
    if not M:
        return ""
    m = max(abs(v) for d in M for v in d.values()) or 1
    L, rh, T = 152, 40, 34
    cw = (w - L - 74) / len(names)
    neg, posi = min((min(d.values()) for d in M), default=0), max((max(d.values()) for d in M), default=0)
    z = .1 + .3 * min(1, abs(min(neg, 0)) / max(posi, 1e-9) * 1.4)                                          # 0 的位置：扣分越多，越往中間放
    h = T + rh * len(M) + 6
    o = "".join(f"<text class='st' x='{L + cw * (i + z):.0f}' y='17'>{n}</text><path d='M{L + cw * (i + z):.0f} {T - 8} V{h - 6}' style='stroke:var(--ink);stroke-width:1'/>" for i, n in enumerate(names))
    o += f"<text class='st' x='{w}' y='17' text-anchor='end'>總分</text>"
    for q, (r, d) in enumerate(zip(rows, M)):
        y = T + rh * q
        o += f"<path d='M0 {y - 4} H{w}' style='stroke:var(--line2)'/><text class='st' x='0' y='{y + 20}'>{esc(r['t'])}</text><text x='46' y='{y + 20}'>{esc(str(r['name'])[:7])}</text>"
        for i, n in enumerate(names):
            v, c = d[n], L + cw * (i + z)
            b = abs(v) / m * (cw * (1 - z) - 52)
            if b > .4:
                o += f"<rect x='{c if v > 0 else c - b:.1f}' y='{y + 8}' width='{b:.1f}' height='15' style='fill:var(--{'b' if v > 0 else 'ink'})'><title>{esc(r['name'])} {n} {v:+.3f}</title></rect>"
            if abs(v) >= m * .22:
                o += f"<text class='ax' x='{c + b + 5 if v > 0 else c - b - 5:.1f}' y='{y + 20}' text-anchor='{'start' if v > 0 else 'end'}'>{v:+.2f}</text>"
        o += f"<text class='st' x='{w}' y='{y + 20}' text-anchor='end'>{sum(d.values()):+.2f}</text>"
    return _svg(w, h, o, "每一檔的加分與扣分來源")


def _stack(rows: list[tuple], lo: float, hi: float, ref: float, fmt, mark, label: str) -> str:
    """手機版的「一列一條」：第一行名字與數字、第二行說明、第三行才是圖，圖用滿整個寬度。rows＝[(名字, 說明, 數字, 資料)]。"""
    w, y, o = PH_W, 22, ""
    X = lambda v: 9 + (w - 18) * (v - lo) / (hi - lo)                                                     # noqa: E731
    tk = _ticks(lo, hi, 4)
    o += "".join(f"<text class='ax' x='{X(t):.1f}' y='12' text-anchor='{'start' if X(t) < 20 else 'end' if X(t) > w - 20 else 'middle'}'>{esc(fmt(t))}</text>" for t in tk)
    for nm, sub, tail, r in rows:
        two = bool(sub) or _tw(nm, 14) + _tw(tail, 14) + 10 > w                                            # 名字太長就把數字放到第二行
        near = _tw(nm, 14) + _tw(tail, 14) + 10 <= w
        o += f"<path d='M0 {y} H{w}' style='stroke:var(--line2)'/><text class='st' x='0' y='{y + 20}'>{esc(nm)}</text><text class='st' x='{w}' y='{y + (20 if near else 38)}' text-anchor='end'>{esc(tail)}</text>"
        o += f"<text class='ax' x='0' y='{y + 38}'>{esc(sub)}</text>" if sub else ""
        c = y + (55 if two else 37)
        o += "".join(f"<path d='M{X(t):.1f} {c - 9} V{c + 9}' style='stroke:var(--line)'/>" for t in tk) + f"<path d='M{X(ref):.1f} {c - 11} V{c + 11}' style='stroke:var(--ink);stroke-width:1.8'/>" + mark(X, c, r)
        y = c + 16
    return _svg(w, y, o, label)


def forest_plate(rows: list[dict], w: int = 860, fmt=lambda v: f"{v:+.1%}", left: int = 210, note: int = 110, zero: float = 0.0, both: bool = False) -> str:
    """點＋區間。rows＝[{name, sub, v, lo, hi, tail, strong}]；區間碰到 0 的用空心點。"""
    R = [r for r in rows if ok(r.get("v"))]
    if not R:
        return ""
    al = [x for r in R for x in (r["v"], r.get("lo"), r.get("hi"), zero) if ok(x)]
    lo, hi = min(al), max(al)
    p = (hi - lo) * .05 or .01
    lo, hi = lo - p, hi + p
    X = lambda v: left + (w - left - note) * (v - lo) / (hi - lo)                                         # noqa: E731
    rh, T = 38, 26
    h = T + rh * len(R) + 8

    def mark(X, y, r):                                              # 一條區間加一個點：桌面與手機共用
        cl = ok(r.get("lo")) and ok(r.get("hi")) and (r["lo"] > zero or r["hi"] < zero)
        q = f"<path d='M{X(r['lo']):.1f} {y} H{X(r['hi']):.1f}' style='stroke:var(--b);stroke-width:3' opacity='{1 if cl else .45}'/>" if ok(r.get("lo")) and ok(r.get("hi")) else ""
        return q + f"<circle cx='{X(r['v']):.1f}' cy='{y}' r='6' style='fill:var(--{'b' if cl else 'bg'});stroke:var(--b);stroke-width:2.6'><title>{esc(r['name'])} {fmt(r['v'])}" + (f"（{fmt(r['lo'])}～{fmt(r['hi'])}）" if ok(r.get("lo")) else "") + "</title></circle>"
    o = "".join(f"<path d='M{X(t):.1f} {T - 6} V{h - 6}' style='stroke:var(--line2)'/><text class='ax' x='{X(t):.1f}' y='13' text-anchor='middle'>{esc(fmt(t))}</text>" for t in _ticks(lo, hi, 5))
    o += f"<path d='M{X(zero):.1f} {T - 6} V{h - 6}' style='stroke:var(--ink);stroke-width:1.6'/>"
    for i, r in enumerate(R):
        y = T + rh * i + 16
        o += f"<text class='st' x='0' y='{y + (0 if r.get('sub') else 5)}'>{esc(r['name'])}</text>" + (f"<text class='ax' x='0' y='{y + 15}'>{esc(r['sub'])}</text>" if r.get("sub") else "")
        o += mark(X, y, r) + f"<text class='st' x='{w}' y='{y + 5}' text-anchor='end'>{esc(r.get('tail', fmt(r['v'])))}</text>"
    big = _svg(w, h, o, "點估計與區間")
    return _both(big, _stack([(r["name"], r.get("sub") or "", r.get("tail", fmt(r["v"])), r) for r in R], lo, hi, zero, fmt, mark, "點估計與區間"), w) if both else big


def shift_plate(rows: list[dict], ref: float, w: int = 860, left: int = 250, note: int = 120, fmt=lambda v: f"{v:.0%}", both: bool = False) -> str:
    """同一件事改之前（空心）與改之後（實心）。rows＝[{name, sub, a, b}]；ref＝應該要有的水準。"""
    R = [r for r in rows if ok(r.get("a")) and ok(r.get("b"))]
    if not R:
        return ""
    al = [v for r in R for v in (r["a"], r["b"])] + [ref]
    lo, hi = min(al) - .04, min(1.0, max(al) + .03)
    X = lambda v: left + (w - left - note) * (v - lo) / (hi - lo)                                         # noqa: E731
    rh, T = 38, 26
    h = T + rh * len(R) + 8

    def mark(X, y, r):
        return (f"<path d='M{X(r['a']):.1f} {y} H{X(r['b']):.1f}' style='stroke:var(--b);stroke-width:3' opacity='.45'/>"
                f"<circle cx='{X(r['a']):.1f}' cy='{y}' r='6' style='fill:var(--bg);stroke:var(--b);stroke-width:2.6'><title>{esc(r['name'])}：改之前 {fmt(r['a'])}</title></circle>"
                f"<circle cx='{X(r['b']):.1f}' cy='{y}' r='6' style='fill:var(--b);stroke:var(--b);stroke-width:2.6'><title>{esc(r['name'])}：現在 {fmt(r['b'])}</title></circle>")
    o = "".join(f"<path d='M{X(t):.1f} {T - 6} V{h - 6}' style='stroke:var(--line2)'/><text class='ax' x='{X(t):.1f}' y='13' text-anchor='middle'>{esc(fmt(t))}</text>" for t in _ticks(lo, hi, 5))
    o += f"<path d='M{X(ref):.1f} {T - 6} V{h - 6}' style='stroke:var(--ink);stroke-width:1.6'/>"
    for i, r in enumerate(R):
        y = T + rh * i + 16
        o += f"<text class='st' x='0' y='{y + (0 if r.get('sub') else 5)}'>{esc(r['name'])}</text>" + (f"<text class='ax' x='0' y='{y + 15}'>{esc(r['sub'])}</text>" if r.get("sub") else "")
        o += mark(X, y, r) + f"<text class='st' x='{w}' y='{y + 5}' text-anchor='end'>{esc(fmt(r['a']))} → {esc(fmt(r['b']))}</text>"
    big = _svg(w, h, o, "改之前與現在")
    return _both(big, _stack([(r["name"], r.get("sub") or "", f"{fmt(r['a'])} → {fmt(r['b'])}", r) for r in R], lo, hi, ref, fmt, mark, "改之前與現在"), w) if both else big


def matrix(rows: list[dict], cols: list[str], sub: str = "") -> str:
    """線 × 族 的占比表：每格一條長條（同一把尺，滿格＝表裡最大的數字）加數字；負的用斜紋。rows＝[{name, note, v: [占比], u: [對照占比]}]，u 用細線標在長條上。"""
    m = max((abs(x) for r in rows for x in (*r["v"], *(r.get("u") or []))), default=0) or 1
    def cell(v, u):
        w = f"<s class='{'n' if v < 0 else 'p'}' style='width:{abs(v) / m * 100:.1f}%'></s>"
        return f"<span class='c'><i>{w}" + (f"<em style='left:{max(u, 0) / m * 100:.1f}%'></em>" if u is not None else "") + f"</i><b>{v if abs(v) >= .005 else 0:.0%}</b></span>"
    h = "<div class='r hd'><span class='k'>" + esc(sub) + "</span>" + "".join(f"<span class='c'>{esc(c)}</span>" for c in cols) + "</div>"
    return f"<div class='kq-mx' style='--n:{len(cols)}'>{h}" + "".join(f"<div class='r'><span class='k'><b>{esc(r['name'])}</b>" + (f"<small>{esc(r['note'])}</small>" if r.get("note") else "") + "</span>"
                                                                     + "".join(cell(v, (r.get("u") or [None] * len(cols))[i]) for i, v in enumerate(r["v"])) + "</div>" for r in rows) + "</div>"


def curves_plate(groups: list[dict], xs: list, w: int = 420, h: int = 270, both: bool = False, **k) -> str:
    """少數幾條線，末端標名字。groups＝[{name, y, c, w}]。手機版名字放到數字下面一行，線才有地方畫。"""
    f = k.get("fmt", lambda v: f"{v:.0%}")
    big = _curves(groups, xs, w, h, max(104, 16 + max(_tw(f(g["y"][-1]) + " " + g["name"], 13.4) for g in groups)), 1, **k)
    return _both(big, _curves(groups, xs, PH_W, 310, 14 + max(_tw(g["name"], 12.5) for g in groups), 2, **k), w) if both else big


def _curves(groups: list[dict], xs: list, w: int, h: int, R: float, rows: int, fmt=lambda v: f"{v:.0%}", xlab=lambda x: f"第 {x} 年") -> str:
    L, T, Bm = 40, 12, 26
    hi = max(max(g["y"]) for g in groups)
    hi = min(1.0, math.ceil(hi * 10 + .3) / 10)
    X = lambda x: L + (w - L - R) * (x - xs[0]) / max(xs[-1] - xs[0], 1e-9)                               # noqa: E731
    Q = lambda v: T + (h - T - Bm) * (1 - v / hi)                                                         # noqa: E731
    o = "".join(f"<path d='M{L} {Q(t):.1f} H{w - R}' style='stroke:var(--line2)'/><text class='ax' x='{L - 7}' y='{Q(t) + 4:.1f}' text-anchor='end'>{fmt(t)}</text>" for t in _ticks(0, hi, 4))
    o += "".join(f"<text class='ax' x='{X(x):.0f}' y='{h - 6}' text-anchor='middle'>{xlab(x)}</text>" for x in xs)
    end = []
    for g in groups:
        o += _l("M" + " L".join(f"{X(x):.1f} {Q(v):.1f}" for x, v in zip(xs, g["y"])), g.get("w", 2.4), g["c"], f"opacity:{g.get('o', 1)}") + "".join(f"<circle cx='{X(x):.1f}' cy='{Q(v):.1f}' r='4.5' style='fill:var(--{g['c']});stroke:var(--bg);stroke-width:2' opacity='{g.get('o', 1)}'><title>{esc(g['name'])} {xlab(x)} {fmt(v)}</title></circle>" for x, v in zip(xs, g["y"]))
        end.append([Q(g["y"][-1]), g["name"], fmt(g["y"][-1])])
    end.sort()
    for i in range(1, len(end)):
        end[i][0] = max(end[i][0], end[i - 1][0] + (17 if rows == 1 else 33))
    over = max(0, end[-1][0] + (4 if rows == 1 else 17) - (h - Bm + (10 if rows == 1 else 1)))                  # 最下面的名字不要壓到年份
    o += "".join((f"<text x='{w - R + 10}' y='{y - over + 4:.1f}'><tspan class='st'>{esc(v)}</tspan> {esc(n)}</text>" if rows == 1 else
                  f"<text class='st' x='{w - R + 10}' y='{y - over + 2:.1f}'>{esc(v)}</text><text class='ax' x='{w - R + 10}' y='{y - over + 17:.1f}'>{esc(n)}</text>") for y, n, v in end)
    return _svg(w, h, o, "、".join(g["name"] for g in groups))


def funnel(rows: list) -> str:
    """篩選漏斗：數字、名稱、條件、長度等比的橫條（0 檔也看得到這一關）。"""
    top = max((n for n, _, _ in rows), default=1) or 1
    return "<div class='kq-fun'>" + "".join(f"<div><b>{n:,}</b><span class='n'>{esc(a)}</span><span class='w'><i style='width:{max(n / top * 100, .4):.1f}%'></i></span><span class='d'>{esc(d)}</span></div>" for n, a, d in rows) + "</div>"


def stamps(n: int, need: int, w: int = 420) -> str:
    """集點卡：幾份不重疊的到期名單，集滿才下判斷。"""
    c = min(need, 13 if need > 13 else need)
    rows = math.ceil(need / c)
    r = min(w / c * .4, 17)
    s = min(w / c, 2 * r + 13)
    o = ""
    for i in range(need):
        x, y = s * (i % c + .5), r + 3 + (i // c) * (2 * r + 7)
        o += (f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{r:.1f}' style='fill:var(--{'b' if i < n else 'bg'});stroke:var(--{'b' if i < n else 'line'});stroke-width:1.6'/>"
              + (_g(f"<path d='{_HEAD}' style='fill:var(--bg)'/>", x - r * .36, y + r * .1, r / 40) if i < n else ""))
    return _svg(w, round(rows * (2 * r + 7) + 2), o, f"{n}／{need}")


def gate_row(g: dict, zh: str, big: bool = False) -> str:
    """一個期間的六道門：過了的門打開（黃），第一道沒過的門關著（紫紅），狗停在門前；後面的門還沒輪到，條件已經符合也只畫輪廓，和 road.steps 同一種算法。
    右邊是此刻可以新增多少。g＝kosto.capgate.gate()。"""
    first = next((i for i, x in enumerate(g["steps"]) if not x["ok"]), len(g["steps"]))
    li = "".join(f"<li class='{'ok' if i < first else 'no'}{' at' if i == first else ''}' title='{esc(x['zh'])}：{esc(x['why'])}'>"
                 + (f"<svg class='dg' viewBox='-62 -146 170 150' aria-hidden='true'>{dog('sit')}</svg>" if i == first else "")
                 + f"<i></i><b>{esc(x['zh'])}</b><small>{esc(x['why'])}</small></li>" for i, x in enumerate(g["steps"]))
    say = f"{zh}：此刻因模型可以新增 {g['addable']:.0%}" + (f"，卡在{g['stop']}，{g['gap']}" if g["stop"] else "")
    return (f"<div class='g{' big' if big else ''}' role='group' aria-label='{esc(say)}'><div class='nm'><b>{esc(zh)}</b><small>{g['ev']['n']}／{g['ev']['need']} 份</small></div><ol>{li}</ol>"
            f"<div class='v'>{g['addable']:.0%}</div><p class='at'>{('停在第 ' + str(first + 1) + ' 道：<b>' + esc(g['stop']) + '</b>，' + esc(g['gap'])) if g['stop'] else '六道門都過了；受限於' + esc(g['binding'])}</p></div>")


def gate_plate(gates: dict) -> str:
    """三個期間各走到第幾道門。"""
    zh = {"short": "短線", "mid": "中線", "long": "長線"}
    return ("<figure class='kq-fig'><h3>因模型新增部位的上限：六道門都開了，才大於 0</h3><p class='d'>黃色＝已經過了；紫紅＝停在這一道；空框＝還沒輪到。右邊是此刻因為模型可以新增的部位</p><div class='kq-gates'>"
            + "".join(gate_row(g, zh.get(h, h)) for h, g in gates.items()) + "</div></figure>")


def note_mini(x: dict, w: int = 560, h: int = 118) -> str:
    """短評小圖：左＝半年股價與季線；右＝最近 12 個月的營收年增。"""
    y, m = np.asarray(x.get("spark"), float), np.asarray(x.get("ma60s"), float)
    if np.isfinite(y).sum() < 30:
        return ""
    W, B_ = w * .56, h - 20
    al = np.r_[y[np.isfinite(y)], m[np.isfinite(m)]]
    lo, hi = al.min(), al.max()
    X = lambda i: 2 + (W - 8) * i / max(len(y) - 1, 1)                                                    # noqa: E731
    Q = lambda v: 8 + (B_ - 14) * (1 - (v - lo) / max(hi - lo, 1e-9))                                      # noqa: E731
    pt = lambda a: "M" + " L".join(f"{X(i):.1f} {Q(v):.1f}" for i, v in enumerate(a) if ok(v))              # noqa: E731
    o = (_l(pt(m), 1.6, "faint") if np.isfinite(m).sum() > 2 else "") + _l(pt(y), 2.4, "ink") + f"<circle cx='{X(len(y) - 1):.1f}' cy='{Q(y[-1]):.1f}' r='4.5' style='fill:var(--y);stroke:var(--ink);stroke-width:2'/>"
    o += f"<text class='ax' x='2' y='{h - 3}'>半年股價，灰線是季線</text>"
    g = x.get("yoy_hist") or []
    if len(g) >= 3:
        v = np.clip([a[1] for a in g], -1, 2)
        mx, mn = max(v.max(), .05), min(v.min(), 0)
        x0, st = W + 26, (w - W - 28) / len(g)
        Z = lambda q: 8 + (B_ - 14) * (1 - (q - mn) / (mx - mn))                                          # noqa: E731
        for i, q in enumerate(v):
            a, b = sorted((Z(q), Z(0)))
            o += f"<rect x='{x0 + st * i:.1f}' y='{a:.1f}' width='{st - 3:.1f}' height='{max(b - a, 1):.1f}' style='fill:var(--{'b' if q >= 0 else 'faint'})'><title>{g[i][0] // 100}/{g[i][0] % 100:02d} {g[i][1]:+.0%}</title></rect>"
        o += f"<path d='M{x0} {Z(0):.1f} H{w}' style='stroke:var(--ink)'/><text class='ax' x='{x0}' y='{h - 3}'>營收年增，最近 <tspan style='font-weight:700;fill:var(--ink)'>{g[-1][1]:+.0%}</tspan></text>"
    return f"<div class='kq-fig' style='margin:10px 0 0'>{_svg(w, h, o, '半年股價與營收年增')}</div>"


def weight_plate(rows: list[dict], w: int = 860, both: bool = False) -> str:
    """權重對證據分：rows＝[{name, w, g}]。橫條＝權重；右邊十格＝證據分（第一版）。手機版每一項兩行：名字與數字、長條與十格。"""
    R = [r for r in rows if ok(r.get("w")) and abs(r["w"]) > 1e-6]
    if not R:
        return ""
    m = max(abs(r["w"]) for r in R)

    def draw(w, L, G, bw, rh, ph):
        o = f"<text class='st' x='{0 if ph else L}' y='16'>權重</text><text class='st' x='{w - G}' y='16'>{'證據分，滿分 10' if ph else '證據分第一版（滿分 10，沒有前瞻最高 8）'}</text>"
        for i, r in enumerate(R):
            y, g = 30 + rh * i, r.get("g")
            b, weak = abs(r["w"]) / m * bw, ok(g) and g <= 5
            c = "ink" if weak else "b"
            q = y + (21 if ph else 0)                                                                      # 長條那一行
            o += f"<path d='M0 {y - 3} H{w}' style='stroke:var(--line2)'/><text class='st' x='0' y='{y + (15 if ph else 19)}'>{esc(str(r['name'])[:15])}</text><rect x='{L}' y='{q + 6 - 3 * ph}' width='{b:.1f}' height='15' style='fill:var(--{c})'/><text class='ax' x='{L + b + 7:.1f}' y='{q + 18 - 3 * ph}'>{r['w']:.1%}</text>"
            o += "".join(f"<rect x='{w - G + j * (13 if ph else 19)}' y='{q + 6 - 3 * ph}' width='{11 if ph else 16}' height='15' style='fill:var(--{c if ok(g) and j < g else 'line2'})'/>" for j in range(10)) + (f"<text class='st' x='{w}' y='{y + (15 if ph else 19)}' text-anchor='end'>{int(g)}</text>" if ok(g) else "")
        return _svg(w, 30 + rh * len(R), o, "權重與證據分")
    big = draw(w, 236, 210, w - 236 - 210 - 90, 34, 0)
    return _both(big, draw(PH_W, 0, 128, PH_W - 128 - 62, 49, 1), w) if both else big


ICONS = {"home": "M4 20 V10 L12 3.5 L20 10 V20 H14 V14 H10 V20Z", "sync": "M3 8 H17 M13 4 L17 8 L13 12 M21 16 H7 M11 12 L7 16 L11 20", "flash": "M13 2.5 L5.5 13.5 H11 L10 21.5 L18.5 10 H12.5Z", "picks": "M12 21 C6.5 21 5 16.5 5 13.5 C5 8.5 8.6 3 12 3 C15.4 3 19 8.5 19 13.5 C19 16.5 17.5 21 12 21Z", "rebound": "M3 6 C7 6 7 19 12 19 C16 19 16 8 21 5 M16.5 4.2 L21 5 L20 9.6",
         "alloc": "M3 10 H21 L18.5 20 H5.5Z M7.5 10 L10.5 4 M16.5 10 L13.5 4",                                                  # 籃子：持有
         "validate": "M12 4 V20 M7 20 H17 M4 8 H20 M4 8 L1.8 14 H6.2Z M20 8 L17.8 14 H22.2Z",                                   # 天平：驗效
         "market": "M3 17 L8.5 11 L12.5 14 L20.5 5.5 M3 21 H21"}


def icon(k: str) -> str:
    return f"<svg viewBox='0 0 24 24' width='22' height='22' aria-hidden='true'><path d='{ICONS[k]}' fill='none' stroke='currentColor' stroke-width='2' stroke-linejoin='round' stroke-linecap='round'/></svg>"


def favicon() -> str:
    return "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 64 64'><style>*{--dog:#16171b;--b:#2743d3;--paper:#fff;--ink:#16171b;--collar:#fff}</style><rect width='64' height='64' fill='#ffd21f'/>" + _g(_head(), 17, 44, .82) + "</svg>"
