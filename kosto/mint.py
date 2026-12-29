"""v3.53.0「票面」：把有價證券的防偽線刻當成 KOSTO 的版面語言。這裡只畫線，不碰資料。

· band()     頁首的一條線刻：幾組正弦線互相調變出來的紋路，和鈔票、股票邊框同一種畫法。每一頁的參數不同，看得出是同一家的。
· seal()     名單的封存章。形狀由名單的雜湊決定：名單或權重改一個字，圖案就不一樣，不必讀 64 個字也看得出來有沒有變。開盤前正式封存＝整圈實線；還沒封存＝虛線。
· chop()     產業的小印：一個字、一個框。
· ICON       六塊分數的小圖示（18 × 18，單線）。
全部是現算的 SVG，沒有外部圖檔。"""
from __future__ import annotations

import hashlib
import html as _h
import math
from functools import lru_cache

ICON = {
    "tech": "<path d='M2.5 13.5 6.6 8.8l3 2.6 5.9-7'/><path d='M11.6 4.2h4v4'/><path d='M2.5 15.8h13' opacity='.45'/>",
    "fund": "<path d='M3 15.5V9.8h3v5.7M7.5 15.5V6.6h3v8.9M12 15.5V2.9h3v12.6'/><path d='M2 15.7h14' opacity='.45'/>",
    "value": "<path d='M9.6 2.6H15v5.4l-7 7-5.4-5.4z'/><circle cx='12.2' cy='5.5' r='1'/>",
    "calm": "<path d='M2 9c1.5-2.4 3-2.4 4.5 0s3 2.4 4.5 0 3-2.4 5 0'/><path d='M2 13.2h14M2 4.8h14' opacity='.45'/>",
    "chip": "<circle cx='6.4' cy='6.2' r='2.4'/><circle cx='12.4' cy='7' r='1.9'/><path d='M2 15c.3-3 2-4.6 4.4-4.6S10.6 12 10.9 15M12 11c2.3-.3 3.8 1.2 4 4'/>",
    "size": "<path d='M3 15.5V6.5l5-3v12M8 15.5V7.5l6 2v6'/><path d='M2 15.7h14' opacity='.45'/>",
    "care": "<path d='M9 2.8 16 15H2z'/><path d='M9 7.4v3.6M9 13v.1'/>",
}


def icon(k: str, cls: str = "") -> str:
    return f"<svg class='ic k-{k} {cls}' viewBox='0 0 18 18' width='18' height='18' aria-hidden='true'>{ICON[k]}</svg>" if k in ICON else ""


def _bytes(seed: str) -> bytes:
    try:
        b = bytes.fromhex(seed)
        if len(b) >= 16:
            return b
    except ValueError:
        pass
    return hashlib.sha256(seed.encode("utf-8")).digest()


def _path(pts, close: bool = False) -> str:
    return "M" + " ".join(f"{x:.1f} {y:.1f}" for x, y in pts) + ("Z" if close else "")


@lru_cache(maxsize=96)
def band(seed: str = "kosto", w: int = 1200, h: int = 160, n: int = 15, cls: str = "") -> str:
    """一條線刻：n 條線，振幅和相位慢慢變，交會處自然變密。"""
    b = _bytes(seed)
    f1, f2, f3 = 2 + b[0] % 3, 5 + b[1] % 4, .5 + b[2] / 340
    p1, p2 = b[3] / 255 * math.tau, b[4] / 255 * math.tau
    out = []
    for k in range(n):
        t = k / max(n - 1, 1)
        pts = []
        for i in range(0, 121):
            x = i / 120
            env = .30 + .70 * math.sin(math.pi * (x * f3 + .12)) ** 2
            y = math.sin(x * f1 * math.tau + p1 + t * 2.2) * env + .42 * math.sin(x * f2 * math.tau + p2 - t * 3.1) * (1 - .55 * env)
            pts.append((x * w, h / 2 + y * h * (.16 + .26 * t)))
        out.append(f"<path d='{_path(pts)}'/>")
    return f"<svg class='mt-band {cls}' viewBox='0 0 {w} {h}' preserveAspectRatio='none' aria-hidden='true'>{''.join(out)}</svg>"


@lru_cache(maxsize=96)
def seal(seed: str, done: bool = False, label: str = "", size: int = 132) -> str:
    """封存章：四圈線，瓣數、深淺、相位都由雜湊的位元組決定。done＝開盤前正式封存。"""
    b, c = _bytes(seed), 100.0
    rings = []
    for q in range(4):
        m, lobes = 34 + 14 * q, 5 + b[q] % 9
        dep, ph, twist = 5 + b[4 + q] / 255 * 8, b[8 + q] / 255 * math.tau, 1 + b[12 + q] % 3
        for s in range(5 if q else 4):
            pts = []
            for i in range(0, 145):
                a = i / 144 * math.tau
                r = m + dep * math.sin(lobes * a + ph + s * math.tau / 5) + 1.8 * math.sin((lobes * twist + 3) * a - ph)
                pts.append((c + r * math.cos(a), c + r * math.sin(a)))
            rings.append(f"<path d='{_path(pts, True)}'/>")
    t = label or ("正式封存" if done else "還沒封存")
    rim = "<circle cx='100' cy='100' r='96'/><circle cx='100' cy='100' r='92.5'/>" if done else "<circle cx='100' cy='100' r='96' stroke-dasharray='5 5'/>"
    return (f"<svg class='mt-seal{' on' if done else ''}' viewBox='0 0 200 200' width='{size}' height='{size}' role='img' aria-label='{_h.escape(t, quote=True)}：圖案由名單的雜湊畫出'>"
            f"<g class='rim'>{rim}</g><g class='wv'>{''.join(rings)}</g><circle class='hub' cx='100' cy='100' r='24'/><path class='mk' d='{'M90 100l7 7 14-15' if done else 'M91 100h18'}'/></svg>")


def chop(sector: str, rank: int | None = None) -> str:
    """產業小印：取產業名的第一個字；「電子零組件」「電腦及週邊」這種同字開頭的取有區別的那個字。"""
    pick = {"電子零組件業": "零", "電子通路業": "通", "電腦及週邊設備業": "腦", "電機機械": "機", "電器電纜": "纜", "其他電子業": "他", "通信網路業": "網", "金融保險業": "金", "金融業": "金", "生技醫療業": "醫", "化學生技醫療": "化", "資訊服務業": "資", "油電燃氣業": "油",
            "貿易百貨": "貿", "建材營造": "建", "汽車工業": "車", "塑膠工業": "塑", "橡膠工業": "膠", "造紙工業": "紙", "玻璃陶瓷": "玻", "水泥工業": "泥", "鋼鐵工業": "鋼", "食品工業": "食", "紡織纖維": "紡", "半導體業": "半", "光電業": "光", "航運業": "航", "觀光餐旅": "觀", "數位雲端": "雲", "運動休閒": "動", "居家生活": "家", "綠能環保": "綠"}
    s = str(sector or "").strip()
    ch = pick.get(s) or (s[:1] if s else "·")
    return f"<span class='chop' aria-hidden='true'>{_h.escape(ch)}" + (f"<i>{rank}</i>" if rank else "") + "</span>"
