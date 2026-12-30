"""v3.50.0 攝影棚：全站的靜物照片。每個產業一張、每一頁一張，同一盞燈、同一套材質。

· 照片是自己用 Blender 算的（場景程式在 scripts/studio/），不是圖庫、不含商標，也不是任何公司的產品。
· 產業照片跟著名單走：封面＝今天名單裡資金占比最高的產業；名單照片＝每一檔所屬的族群。
· static/art/ 沒有上傳時，自動退回 3.49.9 的向量插圖，App 照常可用。
"""
from __future__ import annotations

import functools
import html
import json
from pathlib import Path

from . import leash as LS

DIR = Path(__file__).resolve().parent.parent / "static" / "art"
URL = "app/static/art/"

# 產業照片：檔名 → 畫面內容（替代文字）
ALT = {
    "semi": "一片反光的晶圓和幾顆晶片", "chip_design": "掀開上蓋的大晶片，裡面是彩色電路區塊", "tray": "一盤晶片，鑷子夾起其中一顆", "server": "接滿網路線的伺服器機櫃", "pcb": "插著晶片的電路板", "network": "接著彩色網路線的交換器和天線", "lens": "三片光學鏡片和一顆稜鏡",
    "panel": "發光的螢幕和三片彩色濾光片", "passive": "放大的電阻、電容和積層元件", "electronics": "插座和電源線", "thermal": "散熱鰭片和風扇", "machinery": "齒輪、軸承和螺絲",
    "cable": "捲在木軸上的銅線", "memory": "一排記憶體模組", "auto": "藍色小汽車和交通錐", "robot": "夾著雞蛋的機械手臂", "shipping": "載滿貨櫃的貨輪", "steel": "鋼捲、型鋼和鋼管",
    "coins": "金幣和一根石柱", "biotech": "試管、錐形瓶和膠囊", "textile": "三捲紗線和摺好的布", "construct": "三棟大樓和塔式起重機", "food": "碗、玻璃瓶、罐頭和橘子", "travel": "行李箱和櫃台鈴",
    "chemical": "分子模型和化學桶", "plastics": "塑膠瓶、杯子和塑膠粒", "ceramics": "花瓶、陶碗和玻璃磚", "paper": "大捲紙和紙箱", "rubber": "三個疊起來的輪胎", "retail": "購物袋和禮物盒",
    "energy": "風力機、太陽能板和電池", "oilgas": "油桶和管線閥門", "software": "一朵雲和幾顆鍵帽", "culture": "黑膠唱片、電影膠捲和耳機", "sport": "籃球、獎盃和啞鈴", "home": "椅子、立燈和盆栽",
    "agri": "四盆幼苗和小鏟子", "boxes": "棧板上的紙箱", "heavy": "變壓器和高壓礙子", "solids": "圓錐、方塊、球和圓柱",
}
PAGE_ALT = {
    "daily": "報紙、眼鏡和一杯咖啡", "sync": "兩個指著不同時間的鬧鐘", "flash": "大聲公和兩道閃電", "live": "碼錶", "insight": "黑狗在黃傘下躲雨", "market": "老先生牽著狗走在高低不一的方柱上", "world": "黃銅地球儀",
    "chain": "一條鐵鏈，其中一節是黃色", "picks": "蛋盒裡的八顆蛋，一顆是金的", "score": "頒獎台上的三座獎盃", "screens": "六支高低不同的蠟燭", "rebound": "從台階彈下來的球", "stock": "放大鏡下的晶片", "us": "一排摩天大樓和計程車",
    "etf": "裝滿雞蛋的籃子", "alloc": "翹翹板，一邊是蛋、一邊是金幣", "validate": "秤上的兩顆蛋", "arena": "頒獎台上的三顆蛋", "history": "一排高低不同的短棒，蛋站在最高的一根上", "autopilot": "鐘、兩個咬在一起的齒輪和一顆休息的蛋", "health": "聽診器", "lab": "錐形瓶和量筒", "guide": "攤開的地圖和指南針", "cover": "老先生和一隻黑狗",
}
# 官方產業別 → 照片（第二張以後：同一產業有兩檔以上時輪流用，避免整面同一張）
SECTOR = {
    "水泥": ("construct",), "食品": ("food",), "塑膠": ("plastics", "chemical"), "紡織": ("textile",), "電機": ("machinery", "robot"), "電器電纜": ("cable",), "玻璃": ("ceramics",), "造紙": ("paper",), "鋼鐵": ("steel",),
    "橡膠": ("rubber",), "汽車": ("auto", "rubber"), "半導體": ("semi", "chip_design", "tray"), "電腦": ("server", "software"), "光電": ("panel", "lens"), "通信": ("network", "cable"), "電子零組件": ("passive", "pcb", "electronics"), "電子通路": ("boxes",),
    "資訊服務": ("software",), "其他電子": ("electronics", "robot"), "建材營造": ("construct",), "航運": ("shipping",), "觀光": ("travel", "food"), "金融": ("coins",), "貿易百貨": ("retail",), "油電燃氣": ("oilgas",),
    "化學": ("chemical", "plastics"), "生技": ("biotech",), "綠能": ("energy",), "數位雲端": ("software",), "運動": ("sport",), "居家": ("home",), "文化": ("culture",), "農業": ("agri",), "電子商務": ("retail",),
}
# 電子細族群（kosto/supply.py）→ 照片，比官方產業別準
GROUP = {
    "wafer": "semi", "chem": "chemical", "equip": "robot", "fab": "construct", "memory": "memory", "abf": "pcb", "ccl": "pcb", "pcb": "pcb", "passive": "passive", "conn": "cable", "optical": "network", "lens": "lens", "rf": "network",
    "hinge": "machinery", "thermal": "thermal", "power": "electronics", "chassis": "server", "server": "server", "network": "network", "pc": "software", "heavy": "heavy", "panel": "panel", "robot": "robot", "auto": "auto", "dist": "boxes",
    **{k: "chip_design" for k in ("soc", "asic", "ip", "net_ic", "bmc", "drv", "pmic", "mcu")}, **{k: "tray" for k in ("probe", "adv_pkg", "osat")}, "foundry": "semi", "compound": "semi",
}


# 產業鏈地圖的九層
LAYER = {"L1": "chemical", "L2": "chip_design", "L3": "semi", "L4": "tray", "L5": "pcb", "L6": "passive", "L7": "thermal", "L8": "server", "L9": "robot"}


@functools.lru_cache(maxsize=1)
def index() -> dict:
    """static/art/index.json；檔案沒上傳或壞掉就回空的（畫面退回向量插圖）。"""
    try:
        x = json.loads((DIR / "index.json").read_text(encoding="utf-8"))
        return {k: v for k, v in x.items() if (DIR / f"{k}.webp").exists()}
    except (OSError, ValueError):
        return {}


def has(key: str) -> bool:
    return key in index()


def _by_sector(sector: str) -> tuple:
    s = str(sector or "")
    return next((v for k, v in SECTOR.items() if s.startswith(k)), ("solids",))


def scene_of(ticker: str = "", sector: str = "", used: set | None = None) -> str:
    """一檔股票的照片：先看電子細族群，再看官方產業別；同一面版已經用過就換同產業的下一張。"""
    from . import supply
    c = [GROUP[g] for g in supply.groups_of(str(ticker))[:1] if g in GROUP] if ticker else []
    c += [x for x in _by_sector(sector) if x not in c]
    return next((x for x in c if x not in (used or ())), c[0])


def scenes(rows: list[dict], cover: str = "") -> list[tuple[str, bool]]:
    """整份名單 → [(照片, 是否重複)]。重複的那張會換一種裁切；同一頁的封面已經用過的那張，盡量讓給封面。"""
    used: set = {cover} - {""}
    out = []
    for i, r in enumerate(rows):
        k = scene_of(r.get("t", ""), r.get("sector", ""), used)
        out.append((k, k in used and i > 0))
        used.add(k)
    return out


def lead(rows: list[dict]) -> dict | None:
    """名單裡資金占比最高的產業：{sector, n, w, scene, t, name}。rows＝[{t, name, sector, w}]，沒有權重就用檔數。"""
    g: dict = {}
    for i, r in enumerate(rows):
        x = g.setdefault(r.get("sector") or "其他", {"n": 0, "w": 0.0, "i": i, "t": r["t"], "name": r.get("name", "")})
        x["n"] += 1
        x["w"] += float(r.get("w") or 0)
    if not g:
        return None
    s, x = min(g.items(), key=lambda q: (-q[1]["w"], -q[1]["n"], q[1]["i"]))
    return {"sector": s, **x, "scene": scene_of(x["t"], s)}


def embed(doc: str) -> str:
    """單獨轉傳的 HTML 檔讀不到 App 的照片：把用到的圖直接寫進檔案裡。"""
    import base64
    import re
    return re.sub(re.escape(URL) + r"([a-z]_[a-z_]+)\.webp", lambda m: "data:image/webp;base64," + base64.b64encode((DIR / f"{m[1]}.webp").read_bytes()).decode() if has(m[1]) else m[0], doc)


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""), quote=True)


def alt(key: str) -> str:
    return (ALT if key.startswith("s_") else PAGE_ALT).get(key[2:], "")


def bg(key: str) -> str:
    """照片左緣的漸層（CSS 變數 --g）：版面比照片寬的時候，用它把背景紙接出去；--c0 是最上緣的顏色，手機版文字區用。"""
    st = (index().get(key) or {}).get("st") or ["#f4f5f6", "#f4f5f6"]
    return "--g:linear-gradient(180deg," + ",".join(f"{c} {100 * i / (len(st) - 1):.1f}%" for i, c in enumerate(st)) + f");--c0:{st[0]}"


def ink(key: str) -> str:
    return (index().get(key) or {}).get("ink", "k")


def wide(key: str, label: str = "") -> str:
    """整版照片：靠右對齊，左邊由 bg() 接出去。"""
    return (f"<svg class='kq-ph' viewBox='0 0 1600 900' preserveAspectRatio='xMaxYMid slice' role='img' aria-label='{esc(label or alt(key))}'>"
            f"<image href='{URL}{key}.webp' width='1600' height='900' preserveAspectRatio='xMaxYMid slice'/></svg>")


def crop(key: str, cls: str = "", again: bool = False) -> str:
    """裁切照片（只留主體）：名單、短評、卡片用。"""
    q = index().get(key) or {}
    return f"<span class='kq-im {cls}{' z' if again else ''}' style='--p1:{q.get('p1', 93)}%;--p2:{q.get('p2', 100)}%'><img loading='lazy' decoding='async' src='{URL}{key}.webp' width='1600' height='900' alt='{esc(alt(key))}'></span>"


def band(key: str, title: str, text: str = "") -> str:
    """頁面中段的窄版照片：族群介紹用。沒有照片檔就回空字串。"""
    if not has(key):
        return ""
    return f"<section class='kq-op ph sm {ink(key)}' style='{bg(key)}'>{wide(key)}<div class='tx'><h2>{esc(title)}</h2>" + (f"<p class='ld'>{esc(text)}</p>" if text else "") + "</div></section>"


def strip(rows: list[dict]) -> str:
    """一排小照片（最多六檔）：rows＝[{t, name, sector, note}]。"""
    rows = rows[:6]
    sc = scenes(rows)
    if not rows or not all(has("s_" + k) for k, _ in sc):
        return ""
    return "<div class='kq-pics'>" + "".join(
        f"<a href='./stock?s={esc(r['t'])}' target='_self'>{crop('s_' + k, '', again)}<b>{esc(r['name'])}</b><em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em>" + (f"<small>{r['note']}</small>" if r.get("note") else "") + "</a>"
        for r, (k, again) in zip(rows, sc)) + "</div>"


NOTE = "照片是產業意象，由程式算繪，不是公司的產品。"


def _brief(b: dict | None, why: str = "") -> str:
    """前三名照片下的摘要（主因、反證、變動、資料、費後證據）；沒有摘要就只寫入選理由。"""
    if not b:
        return f"<q>{esc(why)}</q>" if why else ""
    tail = "・".join(x for x in (b.get("mv"), f"資料 {b['cov']}", b.get("ev")) if x)
    return f"<q><s>靠</s>{esc(b['for'])}</q><q><s>反證</s>{esc(b['ag'])}</q><q class='ev'>{esc(tail)}</q>"


def sheet(rows: list[dict], date: str = "", cover: str = "") -> str:
    """今天的名單：一檔一張照片。rows＝[{t, name, sector, w, why, url, d}]，第一名放大；最後一格寫這份名單分散在哪些產業。d＝離 240 日均線多遠（有這個鍵才畫牽繩）。"""
    n = len(rows)
    if not n:
        return ""
    sc = scenes(rows, cover)
    m = max(float(r.get("w") or 0) for r in rows) or 1
    out = []
    for i, (r, (k, again)) in enumerate(zip(rows, sc)):
        w = float(r["w"]) if r.get("w") else None
        big = i == 0 and n >= 5
        out.append(f"<a class='t{' big' if big else ''}' href='./stock?s={esc(r['t'])}' target='_self'>{crop('s_' + k, '', again)}"
                   f"<span class='c'><i>{i + 1}</i><b>{esc(r['name'])}</b><em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em>"
                   + (f"<u style='--w:{w / m:.0%}'>占名單 {w:.0%}</u>" if w else "") + (LS.glyph(r["d"], 168 if big else 104, label="離年線") if "d" in r else "") + _brief(r.get("brief") if i < 3 else None, r.get("why") if big else "") + "</span></a>")
    g: dict = {}
    for r in rows:
        x = g.setdefault(r.get("sector") or "其他", [0, 0.0])
        x[0] += 1
        x[1] += float(r.get("w") or 0)
    cells = (4 if n >= 5 else 0) + n - (1 if n >= 5 else 0)
    span = -cells % 4 or 4
    li = "".join(f"<li><b>{esc(s)}</b><span>{c} 檔" + (f"，{w:.0%}" if w else "") + "</span></li>" for s, (c, w) in sorted(g.items(), key=lambda q: (-q[1][1], -q[1][0])))
    out.append(f"<div class='x s{span}'><h3>{n} 檔，{len(g)} 個產業</h3><ul>{li}</ul><p>{esc(date) + ' 收盤後選出。' if date else ''}{NOTE}</p></div>")
    return f"<div class='kq-sheet kq-carton n{min(n, 9)}'>{''.join(out)}</div>"
