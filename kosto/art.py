"""v3.33 插圖（全部是程式畫的 SVG，沒有外部圖片）：盤勢天氣圖示、開盤報封面風景、今日態度印章、線條圖示、迷你長條。

設計語彙（原創）：紙感底色、三到四個平塗色塊、細墨線、半調網點；漲紅跌綠（台股慣例）。
"""
from __future__ import annotations

import html
import itertools

import numpy as np

INK, PAPER = "#16171b", "#ffffff"
RED, GREEN, SAFFRON, SKY, TEAL, LILAC = "#d3262f", "#12804a", "#ffd21f", "#8fa2ff", "#2743d3", "#7f8fe8"      # v3.49.9 兩色套印
_ids = itertools.count(1)


def _uid(p: str) -> str:
    return f"{p}{next(_ids)}"


def esc(x) -> str:
    return html.escape(str(x), quote=True)


# ---------------------------------------------------------------------------------------------- 天氣
WEATHER_ZH = {"sunny": "晴", "partly": "晴時多雲", "cloudy": "多雲", "rain": "陣雨", "storm": "雷雨", "rainbow": "雨後彩虹"}


def weather_of(chg: float | None, strong: float = 0.015, mild: float = 0.005) -> str:
    """漲跌（或預估）→ 天氣：≥1.5% 晴、≥0.5% 晴時多雲、±0.5% 多雲、≤−0.5% 陣雨、≤−1.5% 雷雨。"""
    if chg is None or not np.isfinite(chg):
        return "cloudy"
    return "sunny" if chg >= strong else "partly" if chg >= mild else "storm" if chg <= -strong else "rain" if chg <= -mild else "cloudy"


def _sun(cx, cy, r, col=SAFFRON, rays=True):
    s = f"<circle cx='{cx}' cy='{cy}' r='{r}' fill='{col}'/>"
    if rays:
        for k in range(8):
            a = k * np.pi / 4
            x1, y1 = cx + np.cos(a) * r * 1.35, cy + np.sin(a) * r * 1.35
            x2, y2 = cx + np.cos(a) * r * 1.75, cy + np.sin(a) * r * 1.75
            s += f"<line x1='{x1:.1f}' y1='{y1:.1f}' x2='{x2:.1f}' y2='{y2:.1f}' stroke='{col}' stroke-width='{r * 0.22:.1f}' stroke-linecap='round'/>"
    return s


def _cloud(x, y, w, col="#cfd8e3", stroke=INK):
    """雲：三個圓＋圓角底座；先畫放大一圈的描邊色、再蓋上填色 → 外框完整、內部沒有交疊線。"""
    cs = [(x + w * 0.30, y + w * 0.34, w * 0.19), (x + w * 0.54, y + w * 0.25, w * 0.25), (x + w * 0.77, y + w * 0.37, w * 0.16)]
    bx, by, bw_, bh = x + w * 0.08, y + w * 0.33, w * 0.86, w * 0.2

    def shape(fill, grow):
        return ("".join(f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r + grow:.1f}' fill='{fill}'/>" for cx, cy, r in cs)
                + f"<rect x='{bx - grow:.1f}' y='{by - grow:.1f}' width='{bw_ + 2 * grow:.1f}' height='{bh + 2 * grow:.1f}' rx='{bh / 2 + grow:.1f}' fill='{fill}'/>")
    return f"<g>{shape(stroke, 1.6)}{shape(col, 0)}</g>"


def weather_icon(code: str, size: int = 44, title: str = "") -> str:
    """盤勢天氣圖示（64×64 viewBox）。"""
    t = f"<title>{esc(title or WEATHER_ZH.get(code, ''))}</title>"
    body = ""
    if code == "sunny":
        body = _sun(32, 32, 13)
    elif code == "partly":
        body = _sun(24, 24, 10) + _cloud(22, 30, 34)
    elif code == "cloudy":
        body = _cloud(10, 22, 30, "#dde3ea") + _cloud(22, 30, 34, "#c3ccd8")
    elif code == "rain":
        body = _cloud(12, 14, 40, "#aebccc") + "".join(
            f"<line x1='{x}' y1='44' x2='{x - 4}' y2='56' stroke='{SKY}' stroke-width='3' stroke-linecap='round'/>" for x in (22, 32, 42))
    elif code == "storm":
        body = (_cloud(10, 12, 44, "#8796ab") + f"<path d='M33 38 l-7 12 h7 l-4 11 l12-15 h-7 l5-8 z' fill='{SAFFRON}' stroke='{INK}' stroke-width='1.4' "
                "stroke-linejoin='round'/>")
    elif code == "rainbow":
        body = "".join(f"<path d='M8 46 a24 24 0 0 1 48 0' fill='none' stroke='{c}' stroke-width='4' transform='translate(0 {k * 4}) scale(1 1)'/>"
                       for k, c in enumerate((RED, SAFFRON, GREEN, SKY)))
        body += _cloud(4, 40, 20, "#fff") + _cloud(40, 40, 20, "#fff")
    return f"<svg class='kq-wx' width='{size}' height='{size}' viewBox='0 0 64 64' role='img'>{t}{body}</svg>"


# ---------------------------------------------------------------------------------------------- 封面
MOOD = {"sunny": ("#ffd21f", "#ffd21f", 0.28), "partly": ("#ffd21f", "#ffd21f", 0.34), "cloudy": ("#d3dbff", "#d3dbff", 0.36),
        "rain": ("#2743d3", "#2743d3", 0.5), "storm": ("#1b31a6", "#1b31a6", 0.56), "rainbow": ("#ffd21f", "#ffd21f", 0.36)}
MOOD_NIGHT = {k: ("#2743d3" if k in ("sunny", "partly", "rainbow") else "#1b31a6", "#2743d3" if k in ("sunny", "partly", "rainbow") else "#1b31a6", v[2]) for k, v in MOOD.items()}


def _smooth(y: np.ndarray, k: int = 5) -> np.ndarray:
    if len(y) < k:
        return y
    pad = np.r_[np.full(k // 2, y[0]), y, np.full(k // 2, y[-1])]
    return np.convolve(pad, np.ones(k) / k, mode="valid")


SKY3 = {"sunny": ("#ffd65c", "#f7b52c"), "partly": ("#ffdf80", "#f9c14a"), "cloudy": ("#d5dfff", "#b4c4fb"), "rain": ("#4a63e6", "#2743d3"), "storm": ("#2a3a9e", "#131d5c"), "rainbow": ("#ffe7a3", "#fbcd62")}


def _props(w: float, h: float, mood: str, night: bool) -> list[tuple]:
    """封面天空裡的木頭道具：(檔名, 中心 x, 中心 y, 寬)，由遠到近。"""
    up = ("moon" if night else "sun")
    return {
        "sunny": [(up, .74, .30, .2), ("cloud", .47, .24, .13)],
        "partly": [(up, .78, .27, .17), ("cloud", .69, .36, .2), ("cloud", .37, .22, .13)],
        "cloudy": [(up, .84, .22, .1), ("cloud", .78, .33, .22), ("cloud", .52, .2, .15), ("cloud", .3, .34, .11)],
        "rain": [("drop", .63, .53, .024), ("drop", .69, .6, .028), ("drop", .75, .52, .024), ("drop", .81, .6, .028), ("cloud", .72, .29, .26), ("drop", .4, .42, .02), ("drop", .44, .49, .022), ("cloud", .42, .22, .15)],
        "storm": [("bolt", .76, .53, .085), ("drop", .63, .53, .024), ("drop", .67, .61, .024), ("dark", .73, .28, .28), ("dark", .42, .22, .17), ("drop", .4, .42, .02), ("drop", .45, .48, .022)],
        "rainbow": [("bow", .6, .4, .34), ("cloud", .3, .24, .12)],
    }.get(mood, [])


def _cover3(y: np.ndarray, mood: str, w: int, h: int, night: bool, label: str, chg) -> str:
    """v3.50.0 開盤報封面：攝影棚裡的天氣道具，下面的藍色地形是真的加權指數近 60 日，狗站在最近這幾天。"""
    from . import photo as F
    g1, g2, bl = _uid("sky"), _uid("lnd"), _uid("bl")
    a, b = SKY3.get(mood, SKY3["partly"])
    if night and mood in ("sunny", "partly", "rainbow", "cloudy"):
        a, b = "#26348f", "#1a2570"
    y = _smooth(y, 3)
    lo, hi = float(y.min()), float(y.max())
    xs = np.linspace(-4, w + 4, len(y))
    rg = h * .87 - (y - lo) / (hi - lo + 1e-9) * h * .2
    line = "M" + " L".join(f"{x:.1f} {r:.1f}" for x, r in zip(xs, rg))
    land = f"{line} L{w + 4} {h + 4} L-4 {h + 4}Z"
    x0 = w * .9
    y0 = max(float(np.interp(x0 + d, xs, rg)) for d in (-h * .1, 0, h * .1)) + h * .012

    def im(k, cx, cy, sw, foot=False):
        q = F.index()[f"x_{k}"]
        s = sw / q["w"] if not foot else sw / (q["body"][3] - q["body"][1])
        x, yy = (cx - q["w"] * s / 2, cy - q["h"] * s / 2) if not foot else (cx - (q["body"][0] + q["body"][2]) / 2 * s, cy - q["body"][3] * s)
        return f"<image href='{F.URL}x_{k}.webp' x='{x:.1f}' y='{yy:.1f}' width='{q['w'] * s:.1f}' height='{q['h'] * s:.1f}'/>"
    sky = "".join(im(k, x * w, v * h, z * w) for k, x, v, z in _props(w, h, mood, night))
    dark = mood in ("rain", "storm") or night
    l1, l2 = ("#0f1a5e", "#070c30") if dark else ("#3450e0", "#1a2a96")
    up = chg is not None and np.isfinite(chg) and chg >= 0
    tag = ""
    if label:
        tw_ = 26 + 14 * len(label)
        tc = RED if up else GREEN if chg is not None and np.isfinite(chg) else INK
        tag = (f"<g transform='translate(18 18)'><rect width='{tw_}' height='32' fill='#fff'/><text x='{tw_ / 2:.0f}' y='21.5' text-anchor='middle' font-size='14.5' font-weight='700' fill='{tc}' font-family='Archivo,Noto Sans TC,sans-serif'>{esc(label)}</text></g>")
    return (f"<svg class='kp-cover-svg' viewBox='0 0 {w} {h}' preserveAspectRatio='xMidYMid slice' role='img' aria-label='盤勢天氣：{WEATHER_ZH.get(mood, '')}'>"
            f"<defs><linearGradient id='{g1}' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='{a}'/><stop offset='1' stop-color='{b}'/></linearGradient>"
            f"<linearGradient id='{g2}' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='{l1}'/><stop offset='1' stop-color='{l2}'/></linearGradient>"
            f"<filter id='{bl}' x='-20%' y='-60%' width='140%' height='220%'><feGaussianBlur stdDeviation='9'/></filter></defs>"
            f"<rect width='{w}' height='{h}' fill='url(#{g1})'/>{sky}<path d='{land}' transform='translate(0 -7)' fill='#0b1238' opacity='.2' filter='url(#{bl})'/><path d='{land}' fill='url(#{g2})'/>"
            f"<path d='{line}' fill='none' stroke='#9fb0ff' stroke-width='2'/>{im('dog', x0, y0, h * .27, True)}{tag}</svg>")


def cover(series, mood: str = "partly", w: int = 720, h: int = 300, night: bool = False, label: str = "", chg: float | None = None) -> str:
    """開盤報封面：天空（依盤勢天氣）＋太陽或月亮＋由加權指數近 60 日畫成的山脊＋前景丘陵＋城市剪影＋走勢白線與今日標記。"""
    gid, pid = _uid("sky"), _uid("dots")
    top, bot, sun_y = (MOOD_NIGHT if night else MOOD).get(mood, MOOD["partly"])
    y = np.asarray([v for v in (series or []) if v is not None and np.isfinite(v)], float)
    if len(y) < 5:
        y = np.sin(np.linspace(0, 3 * np.pi, 40)) * 0.5 + np.linspace(0, 1, 40)
    from . import photo as F
    if all(F.has(f"x_{k}") for k in ("sun", "moon", "cloud", "dark", "drop", "bolt", "bow", "dog")):       # v3.50.0 有照片素材就用木頭道具
        return _cover3(y, mood, w, h, night, label, chg)
    y = _smooth(y, 3)
    lo, hi = float(y.min()), float(y.max())
    yn = (y - lo) / (hi - lo + 1e-9)
    xs = np.linspace(0, w, len(yn))
    ridge = h * 0.72 - yn * h * 0.38
    path = f"M0 {h} " + " ".join(f"L{x:.1f} {r:.1f}" for x, r in zip(xs, ridge)) + f" L{w} {h} Z"
    line = " ".join(f"{'M' if k == 0 else 'L'}{x:.1f} {r - 6:.1f}" for k, (x, r) in enumerate(zip(xs, ridge)))
    back = " ".join(f"L{x:.1f} {h * 0.62 - 26 * np.sin(x / w * 5.2 + 1) - 18 * np.sin(x / w * 11):.1f}" for x in np.linspace(0, w, 60))
    front = " ".join(f"L{x:.1f} {h * 0.9 - 14 * np.sin(x / w * 7 + 2):.1f}" for x in np.linspace(0, w, 60))
    rng = np.random.default_rng(int(abs(hash(mood)) % 1000) + len(y))
    city, x = "", w * 0.04
    while x < w * 0.96:
        bw = rng.uniform(10, 22)
        bh = rng.uniform(14, 46) * (1.5 if rng.random() < 0.1 else 1)
        city += f"<rect x='{x:.1f}' y='{h * 0.86 - bh:.1f}' width='{bw:.1f}' height='{bh + 20:.1f}' rx='1.5'/>"
        if bh > 30 and rng.random() < 0.6:
            city += "".join(f"<rect x='{x + 3:.1f}' y='{h * 0.86 - bh + 6 + k * 9:.1f}' width='{bw - 6:.1f}' height='3' fill='#ffd21f' opacity='.9'/>"
                            for k in range(int(bh // 12)))
        x += bw + rng.uniform(2, 7)
    sky_fg = "#f6f1e6" if night else INK
    sun = (_sun(w * 0.8, h * sun_y, 26, "#f7e6a8", rays=False) + f"<circle cx='{w * 0.8 + 10:.1f}' cy='{h * sun_y - 6:.1f}' r='24' fill='{top}'/>"
           if night else "" if mood in ("rain", "storm") else
           _sun(w * 0.8, h * sun_y, 26 if mood in ("sunny", "rainbow", "partly") else 20, "#ffffff" if mood != "cloudy" else SAFFRON,
                rays=mood in ("sunny", "rainbow")))
    clouds = ""
    if mood in ("partly", "cloudy", "rain", "storm"):
        clouds += _cloud(w * 0.62, h * 0.18, 90, "#ffffff" if mood == "partly" else "#dfe5ec", sky_fg if not night else "#c8d0dc")
    if mood in ("cloudy", "rain", "storm"):
        clouds += _cloud(w * 0.18, h * 0.12, 110, "#cfd8e3" if mood != "storm" else "#8796ab", sky_fg if not night else "#c8d0dc")
    rain = ""
    if mood in ("rain", "storm"):
        rain = "".join(f"<line x1='{x:.1f}' y1='{y_:.1f}' x2='{x - 7:.1f}' y2='{y_ + 16:.1f}' stroke='{SKY}' stroke-width='2' stroke-linecap='round' opacity='.8'/>"
                       for x, y_ in zip(rng.uniform(w * 0.1, w * 0.9, 26), rng.uniform(h * 0.35, h * 0.6, 26)))
    if mood == "storm":
        rain += f"<path d='M{w * 0.3:.0f} {h * 0.3:.0f} l-16 30 h16 l-10 28 l30-38 h-16 l12-20 z' fill='{SAFFRON}' stroke='{INK}' stroke-width='1.5'/>"
    if mood == "rainbow":
        rain = "".join(f"<path d='M{w * 0.08:.0f} {h * 0.7:.0f} a{w * 0.34:.0f} {h * 0.55:.0f} 0 0 1 {w * 0.68:.0f} 0' fill='none' stroke='{c}' stroke-width='8' "
                       f"opacity='.75' transform='translate(0 {k * 8})'/>" for k, c in enumerate((RED, SAFFRON, GREEN, SKY)))
    end_x, end_y = xs[-1] - 4, ridge[-1] - 6
    up = chg is not None and np.isfinite(chg) and chg >= 0
    tag = ""
    if label:
        tc = RED if up else GREEN if chg is not None and np.isfinite(chg) else INK
        tw_ = 22 + 14 * len(label)
        tag = (f"<g transform='translate(16 14)'><rect width='{tw_}' height='34' rx='17' fill='{PAPER}' stroke='{INK}' stroke-width='1.5'/>"
               f"<text x='{tw_ / 2:.0f}' y='22' text-anchor='middle' font-size='14' font-weight='700' fill='{tc}' font-family='Inter,Noto Sans TC,sans-serif'>{esc(label)}</text></g>")
    land1, land2, land3 = ("#1b31a6", "#0d1440", "#05081c") if night else ("#8fa2ff" if mood in ("rain", "storm") else "#2743d3", "#16171b", "#16171b")
    return (f"<svg class='kp-cover-svg' viewBox='0 0 {w} {h}' preserveAspectRatio='xMidYMid slice' role='img' aria-label='盤勢封面插圖'>"
            f"<defs><linearGradient id='{gid}' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='{top}'/><stop offset='1' stop-color='{bot}'/></linearGradient>"
            f"<pattern id='{pid}' width='6' height='6' patternUnits='userSpaceOnUse'><circle cx='1.5' cy='1.5' r='0.9' fill='{INK}' opacity='.10'/></pattern></defs>"
            f"<rect width='{w}' height='{h}' fill='url(#{gid})'/>{sun}{rain}{clouds}"
            f"<path d='M0 {h} L0 {h * 0.62:.1f} {back} L{w} {h} Z' fill='{land1}' opacity='.85'/>"
            f"<path d='{path}' fill='{land2}'/>"
            f"<path d='{line}' fill='none' stroke='{PAPER}' stroke-width='3' stroke-linecap='round' stroke-linejoin='round' opacity='.95'/>"
            f"<circle cx='{end_x:.1f}' cy='{end_y:.1f}' r='6' fill='{RED if up else GREEN}' stroke='{PAPER}' stroke-width='2.5'/>"
            f"<g fill='{'#8fa2ff' if night or mood in ('rain', 'storm') else '#4c66f0'}'>{city}</g>"
            f"<path d='M0 {h} L0 {h * 0.9:.1f} {front} L{w} {h} Z' fill='{land3}'/>"
            f"<rect width='{w}' height='{h}' fill='url(#{pid})'/>{tag}</svg>")


# ---------------------------------------------------------------------------------------------- 印章、圖示
def stamp(text: str, color: str = RED, sub: str = "今日態度", size: int = 132) -> str:
    """圓形印章（略為旋轉、雙圈、手蓋的不均勻感）。"""
    fs = 23 if len(text) <= 4 else 21 if len(text) <= 6 else 17
    lines = [text] if len(text) <= 4 else [text[: (len(text) + 1) // 2], text[(len(text) + 1) // 2:]]
    tx = "".join(f"<text x='70' y='{74 + (k - (len(lines) - 1) / 2) * (fs + 4):.0f}' text-anchor='middle' dominant-baseline='middle' "
                 f"font-size='{fs}' font-weight='900' fill='{color}' font-family='Noto Sans TC,sans-serif'>{esc(t)}</text>"
                 for k, t in enumerate(lines))
    return (f"<svg class='kp-stamp' width='{size}' height='{size}' viewBox='0 0 140 140' role='img' aria-label='{esc(sub)}：{esc(text)}'>"
            f"<g transform='rotate(-9 70 70)' opacity='.92'><circle cx='70' cy='70' r='62' fill='none' stroke='{color}' stroke-width='5'/>"
            f"<circle cx='70' cy='70' r='54' fill='none' stroke='{color}' stroke-width='1.6' stroke-dasharray='3 2'/>"
            f"<text x='70' y='30' text-anchor='middle' font-size='12' font-weight='700' fill='{color}' letter-spacing='3' "
            f"font-family='Noto Sans TC,sans-serif'>{esc(sub)}</text>{tx}"
            f"<text x='70' y='118' text-anchor='middle' font-size='11.5' font-weight='700' fill='{color}' letter-spacing='3' font-family='Inter,sans-serif'>KOSTO</text>"
            "</g></svg>")


ICONS = {
    "paper": "M5 5h11v14H7a2 2 0 0 1-2-2zM16 9h3v8a2 2 0 0 1-2 2h-1M8 9h5M8 12h5M8 15h3",
    "bolt": "M13 2 4 14h7l-1 8 9-12h-7z",
    "compass": "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM15.5 8.5l-2 5-5 2 2-5z",
    "calendar": "M4 6h16v14H4zM4 10h16M8 3v4M16 3v4M8 14h3",
    "globe": "M12 3a9 9 0 1 0 0 18a9 9 0 1 0 0-18zM3 12h18M12 3c3 3.5 3 14.5 0 18M12 3c-3 3.5-3 14.5 0 18",
    "chart": "M4 20V4M4 20h16M7 15l4-4 3 3 5-6",
    "coin": "M12 4c4.4 0 8 1.8 8 4s-3.6 4-8 4-8-1.8-8-4 3.6-4 8-4zM4 8v8c0 2.2 3.6 4 8 4s8-1.8 8-4V8M4 12c0 2.2 3.6 4 8 4s8-1.8 8-4",
    "shield": "M12 3l8 3v6c0 4.5-3.4 8-8 9-4.6-1-8-4.5-8-9V6z",
    "bulb": "M9 18h6M10 21h4M12 3a6 6 0 0 0-3.5 10.9c.6.5 1 1.2 1 2.1h5c0-.9.4-1.6 1-2.1A6 6 0 0 0 12 3z",
    "route": "M6 19a2 2 0 1 0 0-4a2 2 0 1 0 0 4zM18 9a2 2 0 1 0 0-4a2 2 0 1 0 0 4zM8 17h7a3 3 0 0 0 0-6H9a3 3 0 0 1 0-6h7",
    "radar": "M12 12l6-6M12 3a9 9 0 1 0 9 9M12 7a5 5 0 1 0 5 5",
    "cup": "M5 8h11v5a5 5 0 0 1-5 5h-1a5 5 0 0 1-5-5zM16 9h2a2 2 0 0 1 0 4h-2M8 3v2M11 3v2",
    "star": "M12 3l2.7 5.6 6.1.9-4.4 4.3 1 6.1L12 17l-5.4 2.9 1-6.1L3.2 9.5l6.1-.9z",
}


def icon(name: str, size: int = 20, color: str = "currentColor", stroke: float = 1.8) -> str:
    d = ICONS.get(name, ICONS["star"])
    return (f"<svg class='kq-ico' width='{size}' height='{size}' viewBox='0 0 24 24' fill='none' stroke='{color}' stroke-width='{stroke}' "
            f"stroke-linecap='round' stroke-linejoin='round' aria-hidden='true'><path d='{d}'/></svg>")


def mark(size: int = 40) -> str:
    """開盤報刊頭標誌。v3.50.0 換成「牽繩」：立柱＝主人、底線＝240 日均線、圓圈＝狗；和手機圖示、每檔股票的小圖同一個圖形。"""
    return (f"<svg class='kp-mark' width='{size}' height='{size}' viewBox='0 0 512 512' aria-hidden='true'><rect width='512' height='512' fill='#ffd21f'/>"
            "<path d='M150 214Q214 330 300 226' fill='none' stroke='#16171b' stroke-width='17' stroke-linecap='round'/><rect x='128' y='190' width='42' height='180' fill='#16171b'/>"
            "<rect x='72' y='352' width='368' height='44' fill='#16171b'/><circle cx='352' cy='188' r='62' fill='none' stroke='#2743d3' stroke-width='46'/></svg>")


def bars(values, w: int = 120, h: int = 28) -> str:
    """迷你長條（漲紅跌綠，以 0 為基準）。"""
    v = [x for x in (values or []) if x is not None and np.isfinite(x)]
    if len(v) < 2:
        return ""
    d = np.diff(v)
    m = float(np.max(np.abs(d))) or 1.0
    bw = w / len(d)
    mid = h / 2
    return (f"<svg class='kq-bars-mini' width='{w}' height='{h}' viewBox='0 0 {w} {h}' aria-hidden='true'>"
            + "".join(f"<rect x='{k * bw + 1:.1f}' y='{(mid - x / m * mid * 0.95) if x > 0 else mid:.1f}' width='{max(bw - 2, 1):.1f}' "
                      f"height='{max(abs(x) / m * mid * 0.95, 0.8):.1f}' fill='{RED if x > 0 else GREEN}' rx='1'/>" for k, x in enumerate(d))
            + f"<line x1='0' y1='{mid}' x2='{w}' y2='{mid}' stroke='currentColor' stroke-width='.6' opacity='.35'/></svg>")


def dots_bg(color: str = "#1b2433", opacity: float = 0.06, step: int = 14) -> str:
    """半調網點背景（CSS background-image 用的 data URI）。"""
    from urllib.parse import quote
    svg = (f"<svg xmlns='http://www.w3.org/2000/svg' width='{step}' height='{step}'><circle cx='{step / 2}' cy='{step / 2}' r='1' "
           f"fill='{color}' fill-opacity='{opacity}'/></svg>")
    return "url(\"data:image/svg+xml," + quote(svg) + "\")"
