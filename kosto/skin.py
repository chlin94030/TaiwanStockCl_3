"""v3.52.0 版面：研究終端的樣子。取代 3.49.9～3.51.0 的雜誌版（大照片、粗黑線、超重數字、楷體圖說）。

為什麼換：使用者看了 3.51.0 的回報是「不夠精緻、太廉價、插圖太大，一頁看不到多少資訊」。
做法分兩層，少改才不會漏：
1. refine()：舊樣式表的規則都留著，只把「尺」換掉——粗線變細線、900 的字重變 600、大字縮小、楷體換回黑體。每一頁一次到位，不會有哪一頁忘了改。
2. CSS：新元件（名單總表、總覽磁磚、頁首）與需要重排的舊元件。

以後加畫面照這個守：
· 線一律 1px；分段靠留白和一條細線。圓角只給按鈕、標籤、選單（6px 以內）。
· 字重最多 700，標題 600，內文 400。同一頁最多四種字級：頁名、段名、內文、小字。數字一律等寬對齊。
· 一個強調色（深藍）。琥珀＝要注意。紅綠只表示漲跌。沒有插圖、沒有整塊的底色。
"""
from __future__ import annotations

import re
from functools import lru_cache

from .arena_view import CSS as ARENA
from .mintcss import MINT
from .proof_view import CSS as PROOF

FONTS = ("@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;600;700&family=Noto+Serif+TC:wght@600;700&display=swap');\n"
         "@font-face { font-family:'Archivo'; src:url('app/static/archivo.woff2') format('woff2-variations'), url('app/static/archivo.woff2') format('woff2'); font-weight:100 900; font-stretch:62% 125%; font-display:swap; }\n")

PALETTE = {
    True: {"bg": "#0b1120", "bg2": "#0b1120", "panel": "#131b2e", "panel2": "#19233a", "line": "#28344f", "line2": "#1f2940",
           "hover": "#182238", "text": "#c9d2e4", "strong": "#f2f5fc", "muted": "#99a5bf", "faint": "#74809b",
           "accent": "#8fb1ff", "accent2": "#8fb1ff", "tagbg": "#212c45", "tagline": "#2c3854", "tagtx": "#c6cfe2",
           "gbg": "#1b2a4d", "gtx": "#b7caff", "gline": "#34508f", "ybg": "#33280f", "ytx": "#f0cf8a", "yline": "#6a531d",
           "shadow": "none", "lift": "0 1px 0 rgba(255,255,255,.03) inset, 0 14px 30px -22px rgba(0,0,0,.9)",
           "zone_buy": "rgba(143,177,255,.24)", "zone_chase": "rgba(226,181,92,.26)", "zone_alert": "rgba(231,154,191,.20)",
           "track": "#28334d", "on": "#0b1120",
           "ktech": "#568ef9", "kfund": "#3dafae", "kvalue": "#aa295f", "kcalm": "#6d47b8", "kchip": "#c0851f", "ksize": "#74809b",
           "ink": "#eef2f9", "ok": "#8fb1ff", "warn": "#e2b55c", "bad": "#e79abf", "off": "#74809b", "up": "#ff7f7f", "dn": "#46c596", "b": "#8fb1ff"},
    False: {"bg": "#f3f5fa", "bg2": "#f3f5fa", "panel": "#ffffff", "panel2": "#f7f9fd", "line": "#dbe1ec", "line2": "#e9edf5",
            "hover": "#f7f9fe", "text": "#2a3550", "strong": "#0e1a33", "muted": "#586480", "faint": "#7f8aa3",
            "accent": "#2552aa", "accent2": "#2552aa", "tagbg": "#edf1f8", "tagline": "#dbe1ec", "tagtx": "#37435d",
            "gbg": "#e6edfb", "gtx": "#1f3f8f", "gline": "#c3d2f3", "ybg": "#fbf1d9", "ytx": "#7a4f00", "yline": "#ecd6a0",
            "shadow": "none", "lift": "0 1px 2px rgba(14,26,51,.05), 0 16px 32px -26px rgba(14,26,51,.32)",
            "zone_buy": "rgba(37,82,170,.12)", "zone_chase": "rgba(217,164,65,.26)", "zone_alert": "rgba(143,45,99,.11)",
            "track": "#e2e7f0", "on": "#ffffff",
            "ktech": "#2552aa", "kfund": "#229d91", "kvalue": "#9c1854", "kcalm": "#9572e7", "kchip": "#ba7f14", "ksize": "#7f8aa3",
            "ink": "#0e1a33", "ok": "#2552aa", "warn": "#8a5a00", "bad": "#8f2d63", "off": "#7f8aa3", "up": "#d3262f", "dn": "#12804a", "b": "#2552aa"},
}


# ------------------------------------------------------------------------------------------ 第一層：把舊樣式的尺換掉
def px(v: float) -> float:
    """字級換算：15px 以下不動（再小會看不清楚），以上往 15 收，64 → 29、34 → 21、21 → 17。"""
    return v if v <= 15 else round(15 + (v - 15) * .29, 1)


RECOLOR = {"#ffd21f": "#d9a441", "#2743d3": "#2552aa", "#254aa5": "#2552aa", "#a3246f": "#95306a", "#16171b": "#0e1a33", "#1b31a6": "#1f3f8f", "#fff3b8": "#fbf1d9", "#33363e": "#2b3548", "#3a3d45": "#39445a", "#dcdde0": "#ccd3e0", "#111216": "#0f141e"}      # 舊的印刷色 → 新色盤


def _size(m: re.Match) -> str:
    return m[1] + re.sub(r"(\d+(?:\.\d+)?)px", lambda q: f"{px(float(q[1])):g}px", m[2])


@lru_cache(maxsize=4)
def refine(css: str) -> str:
    """粗線 → 1px、字重 ≤ 600、字級往內文收、楷體 → 黑體、拿掉加寬字。只動數值，不刪規則、不動版面。"""
    css = re.sub(r"(border(?:-top|-bottom|-left|-right)?\s*:\s*)(?:[2-9]|1\.5)(?:\.\d+)?px solid (var\(--ink\)|#101828|#0e1a33)", r"\1 1px solid var(--line)", css)
    css = re.sub(r"(border(?:-top|-bottom)?\s*:\s*)1px solid var\(--ink\)", r"\1 1px solid var(--line)", css)
    css = re.sub(r"border-(top|bottom)-width:\s*[2-9]px", r"border-\1-width:1px", css)
    css = re.sub(r"border-top:\s*(?:[3-9]|1\d)px solid (var\(--(?:kc|rc|lc|ink))", r"border-top:2px solid \1", css)
    css = re.sub(r"font-weight:\s*(?:6[5-9]0|[789]\d0)", "font-weight:600", css)
    css = re.sub(r"font:\s*(?:700|800|900) ", "font:600 ", css)
    css = re.sub(r"(font-size:\s*)([^;}]+)", _size, css)
    css = re.sub(r"(font:\s*600\s+)([^;}]*?/)", _size, css)
    css = re.sub(r"font-stretch:\s*1[0-9]{2}%;?", "", css)
    css = re.sub(r"letter-spacing:\s*-\.0[2-9]\d*em", "letter-spacing:-.01em", css)
    for a, b in RECOLOR.items():
        css = css.replace(a, b)
    return css.replace("--kai:'LXGW WenKai TC','LXGW WenKai','BiauKaiTC','Kaiti TC','DFKai-SB','標楷體',serif", "--kai:var(--sans)")


# ------------------------------------------------------------------------------------------ 第二層：新元件與重排
CSS = """
/* ================= v3.52.0 研究終端 ================= */
:root { --y:#d9a441; --b2:var(--accent); --sky:var(--gbg); --r:6px; --amb:#d9a441;
  --sans:'Archivo','Noto Sans TC','Noto Sans CJK TC','PingFang TC','Microsoft JhengHei',sans-serif; --serif:var(--sans); --kai:var(--sans); }
html, body, [data-testid="stAppViewContainer"], .stMarkdown, [data-testid="stMarkdownContainer"] { font-family:var(--sans) !important; font-variant-numeric:tabular-nums; }
[data-testid="stElementContainer"]:has(> .stMarkdown > div > [data-testid="stMarkdownContainer"] > style:only-child), [data-testid="stElementContainer"]:has(> .stMarkdown > [data-testid="stMarkdownContainer"] > style:only-child) { display:none; }
.block-container { max-width:1280px; padding:4.1rem 2rem 3rem; }
.stMarkdown p, .stMarkdown li { font-size:14.5px; line-height:1.7; }
[data-testid="stHeader"] { height:3.25rem; border-bottom:1px solid var(--line) !important; }
[data-testid="stHeader"] a, [data-testid="stHeader"] a span, [data-testid="stTopNavSection"] { font-weight:500; font-size:14.5px; letter-spacing:0; }
[data-testid="stMarkdownContainer"] a { color:var(--accent); text-decoration-color:color-mix(in srgb, var(--accent) 35%, transparent); text-decoration-thickness:1px; text-underline-offset:3px; } [data-testid="stMarkdownContainer"] a:hover { text-decoration-color:var(--accent); }
::selection { background:var(--gbg); color:var(--gtx); }
:focus-visible { outline:2px solid var(--accent) !important; outline-offset:2px; }
hr { border-color:var(--line) !important; }

/* ---- 刊頭：一行 */
.kq-top { margin:0 0 4px !important; }
.kq-mast { display:none !important; }
.kq-tick { gap:4px 20px; padding:7px 0 8px; border-bottom:1px solid var(--line); font-size:12.5px; }
.kq-top .kq-item { font-size:12.5px; } .kq-top .kq-item b { font-size:13px; font-weight:600; }
.kq-top .kq-pill, .kq-src { border-radius:4px !important; font-size:12px !important; font-weight:500; padding:1px 7px !important; } .kq-top .kq-pill { background:var(--tagbg) !important; color:var(--tagtx) !important; } .kq-top .kq-pill.y { background:var(--accent) !important; color:var(--on) !important; } .kq-top .kq-pill.bad { background:var(--ybg) !important; color:var(--ytx) !important; }
a.kq-st { background:var(--tagbg); color:var(--tagtx) !important; border-radius:4px; font-size:12px; font-weight:600; padding:1px 8px; } a.kq-st.review { background:var(--accent); color:var(--on) !important; } a.kq-st.stop { background:var(--ybg); color:var(--ytx) !important; } a.kq-st.observe, [data-kq-dark] a.kq-st.observe { background:var(--tagbg); color:var(--tagtx) !important; }
.kq-more { font-size:12.5px; } .kq-more > div { border:1px solid var(--line); border-radius:var(--r); box-shadow:0 8px 28px rgb(15 23 42/.14); font-size:13px; }

.kq-ans, .kq-ans.stop { background:none !important; color:var(--text) !important; border-top:1px solid var(--line); border-bottom:1px solid var(--line); margin:6px 0 0 !important; padding:7px 0 !important; } .kq-ans a { color:var(--text) !important; background:none !important; border:0 !important; border-left:1px solid var(--line) !important; padding:0 0 0 12px !important; } .kq-ans a:first-child { border-left:0 !important; padding-left:0 !important; } .kq-ans span { font-size:12px !important; color:var(--muted) !important; opacity:1 !important; } .kq-ans b { font-size:14.5px !important; font-weight:600 !important; color:var(--strong) !important; } .kq-ans .p b { color:var(--warn) !important; }
.kq-qnav a.on { border-bottom:2px solid var(--accent) !important; color:var(--strong) !important; } .kq-qnav a { border-bottom-width:2px !important; font-weight:500; } .kq-tabbar { border-top:1px solid var(--line) !important; } .kq-tabbar a { font-weight:500 !important; } .kq-tabbar a.on { color:var(--accent) !important; font-weight:600 !important; } .kq-tabbar a.on i svg { background:none !important; color:var(--accent) !important; }

/* ---- 每一頁的頁首：一行頁名＋一句話＋一個數字 */
.kq-op.bar { display:flex; justify-content:space-between; align-items:flex-end; gap:12px 40px; background:none !important; color:var(--text); margin:16px 0 14px; min-height:0; overflow:visible; }
.kq-op.bar .tx { display:block; padding:0 !important; min-width:0; } .kq-op.bar .dp { display:none; } .kq-op.bar h1 { font-size:22px !important; font-weight:600 !important; line-height:1.35 !important; letter-spacing:0 !important; color:var(--strong) !important; margin:0 !important; }
.kq-op.bar .ld { font-size:13.5px !important; line-height:1.6 !important; color:var(--muted) !important; margin:3px 0 0 !important; max-width:60em; } .kq-op.bar .sc { font-size:12.5px !important; line-height:1.55 !important; color:var(--muted) !important; margin:2px 0 0 !important; max-width:none; opacity:1; } .kq-op.bar .sc b { font-weight:500; border:0; padding:0; margin-right:6px; font-size:12.5px; color:var(--text); }
.kq-op.bar .kq-no { flex:none; text-align:right; border-left:1px solid var(--line); padding-left:24px; } .kq-op.bar .kq-no .v { font:600 24px/1.2 var(--sans); letter-spacing:-.01em; color:var(--strong); margin:0; } .kq-op.bar .kq-no .v small { font:500 13px/1 var(--sans); margin-left:4px; color:var(--muted); vertical-align:0; } .kq-op.bar .kq-no p { font-size:12.5px !important; color:var(--muted) !important; margin:2px 0 0 !important; line-height:1.4 !important; }
.kq-op.bar .kq-sc2 { display:block !important; } .kq-op.bar .go { margin:6px 0 0 !important; } .kq-op.bar .go a { font-size:14px; font-weight:500; color:var(--accent) !important; border:0; }
.kq-pause { background:var(--ybg); color:var(--ytx); border-radius:var(--r); padding:9px 14px; margin:0 0 14px; font-size:13.5px; } .kq-pause b { font-weight:600; }

/* ---- 段名、表格、控制項 */
.kq-h { margin:30px 0 10px !important; padding:0 0 8px !important; border-top:0 !important; border-bottom:1px solid var(--line) !important; } .kq-h .t { font-size:16.5px !important; font-weight:600 !important; color:var(--strong) !important; } .kq-h .s { font-size:12.5px !important; line-height:1.55; }
.kq-panel, .kq-box, .kq-card, .kq-kpi, .kq-tile, .kq-step, .kq-hero, .kq-pcard, .kq-mcard, .kq-vcard, .kq-dcard, .kq-hcard, .kq-xtile, .kq-tc, .kq-ftile, .kq-chk, .kq-ck, .kq-rcard, .kq-wc, .kq-act .col, .kq-note, .kq-q1, .kq-whys, .kq-fgrid > div { border-top:1px solid var(--line) !important; }
.kq-panel h4, .kq-box h5, .kq-step .t, .kq-hero .ttl b { font-size:14.5px !important; font-weight:600 !important; }
.kq-card .l, .kq-kpi .l, .kq-tile .l, .kq-vcard .l, .kq-ck .l { font-size:12.5px !important; color:var(--muted) !important; font-weight:400 !important; } .kq-card .v, .kq-kpi .v, .kq-ck .v { font-size:22px !important; font-weight:600 !important; letter-spacing:-.01em !important; font-variant-numeric:tabular-nums; } .kq-tile .v { font-size:18px !important; font-weight:600 !important; } .kq-card .s, .kq-kpi .s, .kq-tile .s, .kq-ck .s { font-size:12.5px !important; }
.kq-verdict { font-size:15px !important; margin:4px 0 12px !important; max-width:none; }
.kq-wrap { border-top:1px solid var(--line) !important; border-bottom:1px solid var(--line) !important; } table.kq { font-size:13.5px; } table.kq th { font-size:12.5px !important; font-weight:500 !important; color:var(--muted) !important; border-bottom:1px solid var(--line) !important; padding:8px 12px 8px 0 !important; } table.kq td { padding:8px 12px 8px 0 !important; } table.kq td .nm { font-weight:600; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { border-bottom:1px solid var(--line) !important; } [data-testid="stTabs"] button[role="tab"] { border-bottom:2px solid transparent !important; padding:8px 0 !important; } [data-testid="stTabs"] button[role="tab"] p { font-size:14px !important; font-weight:500 !important; } [data-testid="stTabs"] button[aria-selected="true"] { border-bottom-color:var(--accent) !important; } [data-testid="stTabs"] button[aria-selected="true"] p { font-weight:600 !important; }
.st-key-kq_chap { margin-top:4px; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] { gap:0 26px !important; border-top:0 !important; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[role="tab"] { flex:none; padding:10px 0 !important; min-height:0; border-right:0 !important; border-bottom:2px solid transparent !important; }
.st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[role="tab"] p { font-size:15px !important; font-weight:500 !important; color:var(--muted) !important; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[role="tab"] p::before { display:none; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[aria-selected="true"] { background:none !important; border-bottom-color:var(--accent) !important; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[aria-selected="true"] p { color:var(--strong) !important; font-weight:600 !important; }
.kq-chdek { font-size:13.5px !important; color:var(--muted) !important; margin:8px 0 2px !important; max-width:none; }
.stButton button, .stDownloadButton button, .stFormSubmitButton button, [data-testid="stPopover"] button, [data-testid="stBaseButton-secondary"] { border-radius:var(--r) !important; border:1px solid var(--line) !important; font-weight:500 !important; min-height:36px; padding:4px 14px; } .stButton button p, .stDownloadButton button p, [data-testid="stPopover"] button p { font-size:14px; }
.stButton button:hover, .stDownloadButton button:hover, .stFormSubmitButton button:hover, [data-testid="stPopover"] button:hover { background:var(--hover) !important; color:var(--strong) !important; border-color:var(--accent) !important; } .stButton button:hover p, .stDownloadButton button:hover p, [data-testid="stPopover"] button:hover p { color:var(--strong) !important; }
[data-testid="stBaseButton-primary"] { background:var(--accent) !important; border:1px solid var(--accent) !important; color:var(--on) !important; font-weight:500 !important; } [data-testid="stBaseButton-primary"] p { color:var(--on) !important; }
[data-testid="stButtonGroup"] button { border-color:var(--line) !important; min-height:32px; padding:3px 13px; } [data-testid="stButtonGroup"] button p { font-size:13.5px; font-weight:500; color:var(--muted) !important; } [data-testid="stButtonGroup"] button:first-of-type { border-radius:var(--r) 0 0 var(--r) !important; } [data-testid="stButtonGroup"] button:last-of-type { border-radius:0 var(--r) var(--r) 0 !important; }
[data-testid="stButtonGroup"] button[kind$="Active"], [data-testid="stButtonGroup"] button[aria-checked="true"] { background:var(--gbg) !important; border-color:var(--accent) !important; z-index:1; } [data-testid="stButtonGroup"] button[kind$="Active"] p, [data-testid="stButtonGroup"] button[aria-checked="true"] p { color:var(--gtx) !important; font-weight:600; }
[data-testid="stExpander"] details { border-top:1px solid var(--line) !important; border-bottom:1px solid var(--line) !important; } [data-testid="stExpander"] summary p { font-size:14px; font-weight:500; }
[data-testid="stAlert"], [data-testid="stAlertContainer"] { border-radius:var(--r) !important; } [data-baseweb="input"], [data-baseweb="select"] > div, [data-baseweb="textarea"], [data-baseweb="base-input"] { border-radius:var(--r) !important; }
[data-testid="stPlotlyChart"] { border-top:1px solid var(--line) !important; } [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { font-size:12.5px !important; line-height:1.6 !important; }
.kq-warn, .kq-alert { background:var(--ybg) !important; color:var(--ytx) !important; border-radius:var(--r) !important; font-size:13.5px; padding:9px 13px !important; } .kq-warn a, .kq-alert a { color:inherit !important; } .kq-alert .s, .kq-alert .s2, .kq-warn .kq-muted { color:inherit !important; } .kq-warn b { font-weight:600; }
.kq-tag, .kq-chip, .kq-tt { border-radius:4px !important; font-size:12px; font-weight:500; padding:1px 7px !important; } .kq-badge { border-radius:4px !important; font-weight:500; padding:1px 8px !important; } .kq-badge.n { background:var(--tagbg) !important; color:var(--tagtx) !important; } table.kq td .sub { white-space:nowrap; } .kq-tag.gold { background:var(--tagbg) !important; color:var(--tagtx) !important; } .kq-tag.hot { background:var(--ybg) !important; color:var(--ytx) !important; } .kq-tt.up { color:var(--gtx) !important; background:var(--gbg) !important; } .kq-tt.dn { color:var(--ytx) !important; background:var(--ybg) !important; }
.kq-muted { font-size:13px; } .kq-kv { font-size:13.5px; padding:6px 0; }

/* ---- 一條線就夠：標題底線、分頁底線後面的方塊不再畫上緣；表格最後一列不再畫底線（外框已經有一條）；相鄰的摺疊列共用一條 */
.kq-wrap table.kq tr:last-child > td { border-bottom:0 !important; } table.kq th { white-space:normal !important; word-break:keep-all; } table.kq th:first-child, table.kq td:first-child { min-width:4em; } @media (min-width:761px) { table.kq .kq-badge { white-space:nowrap !important; } }
.kq-h + :is(.kq-wrap, .kq-panel, .kq-card, .kq-vcard, .kq-dqs, .kq-hcard, .kq-box, .kq-step, .kq-note, .kq-tile, .kq-kpi), [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > .kq-h:last-child) + [data-testid="stElementContainer"] [data-testid="stMarkdownContainer"] > :is(.kq-wrap, .kq-panel, .kq-card, .kq-vcard, .kq-dqs, .kq-hcard, .kq-box, .kq-step, .kq-note, .kq-tile, .kq-kpi):first-child, [data-baseweb="tab-panel"] [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:first-child [data-testid="stMarkdownContainer"] > :is(.kq-wrap, .kq-panel, .kq-card, .kq-vcard, .kq-dqs, .kq-hcard, .kq-box, .kq-step, .kq-note, .kq-tile, .kq-kpi):first-child { border-top:0 !important; margin-top:-10px !important; }
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > .kq-h:last-child) + [data-testid="stElementContainer"] [data-testid="stPlotlyChart"], [data-baseweb="tab-panel"] [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"]:first-child [data-testid="stPlotlyChart"] { border-top:0 !important; }
[data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) + [data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) { margin-top:calc(-1rem - 1px); } [data-testid="stElementContainer"]:has(> .stMarkdown) + [data-testid="stLayoutWrapper"]:has(> [data-testid="stExpander"]) { margin-top:10px; }
[data-testid="stElementContainer"]:has(.kd-ts) + [data-testid="stLayoutWrapper"] > [data-testid="stExpander"] > details, [data-testid="stElementContainer"]:has(.kq-fun) + [data-testid="stElementContainer"] [data-testid="stMarkdownContainer"] > .kq-vcard:first-child, [data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > .kq-h:last-child) + [data-testid="stElementContainer"] [data-testid="stMarkdownContainer"] > .kq-desk:first-child > .kq-wrap:first-child, .kp-col [data-testid="stHeadingWithActionElements"] + .kp-fact { border-top:0 !important; }
[data-testid="stElementContainer"]:has([data-testid="stMarkdownContainer"] > .kq-h:last-child):has(+ [data-testid="stElementContainer"] [data-testid="stMarkdownContainer"] > :is(.kq-cards, .kq-home, .kq-sts):first-child) .kq-h { border-bottom:0 !important; padding-bottom:0 !important; }
.kq-gates .g:last-child { border-bottom:0 !important; }

/* ---- 工具列、環境四個數字、即時價位、兩塊並排 */
.st-key-kq_bar { margin:0; } .st-key-kq_bar [data-testid="stHorizontalBlock"] { gap:.5rem 1rem; } .st-key-kq_bar .kd-lg { margin:0 !important; justify-content:flex-end; } .st-key-kq_bar .kd-lg em { margin-left:0; }
.st-key-kq_dash [data-testid="stHorizontalBlock"] { align-items:flex-end; gap:0; } .st-key-kq_dash [data-testid="stColumn"]:last-child { border-bottom:1px solid var(--line); margin-bottom:11px; } .st-key-kq_dash [data-testid="stCheckbox"] { justify-content:flex-end; display:flex; } .st-key-kq_dash [data-testid="stCheckbox"] label { padding-bottom:6px; } .st-key-kq_dash [data-testid="stCheckbox"] p { font-size:12.5px !important; color:var(--muted); } @media (max-width:1100px) { .st-key-kq_dash [data-testid="stCheckbox"] { justify-content:flex-start; margin-top:10px; } .st-key-kq_dash [data-testid="stCheckbox"] label { padding-bottom:12px; } .st-key-kq_dash [data-testid="stColumn"]:first-child .kq-h { border-bottom:0; } }
.kq-hero { padding:0 !important; margin:0 0 6px !important; border:0 !important; } .kq-hero .ft { display:flex; justify-content:space-between; align-items:center; font-size:12px; color:var(--muted); margin-top:4px; } .kq-herowx { font-size:12px; } .kq-herowx b { font-size:12.5px; font-weight:600; }
.kq-hgrid { gap:0 !important; } .kq-hgrid .kq-kpi { border-top:0 !important; border-left:1px solid var(--line) !important; padding:2px 20px 4px !important; } .kq-hgrid .kq-kpi:first-child { border-left:0 !important; padding-left:0 !important; } .kq-kpi .v { font-size:19px !important; margin:1px 0 2px !important; } .kq-kpi .v small { font-size:13px; font-weight:400; color:var(--muted); } .kq-kpi .l { align-items:flex-start; } .kq-kpi .kq-gauge { margin:0 0 -8px; }
.kq-top5 { grid-template-columns:repeat(4,minmax(0,1fr)) !important; gap:0 !important; margin:10px 0 14px !important; border-top:1px solid var(--line); } .kq-top5 > a { padding:0 20px; border-left:1px solid var(--line); border-bottom:1px solid var(--line); } .kq-top5 > a:nth-child(4n+1) { padding-left:0; border-left:0; } .kq-top5 > a:nth-child(4n) { padding-right:0; }
.kq-rcard { border:0 !important; padding:9px 0 10px !important; overflow:visible; } .kq-rcard .nm { display:flex; align-items:baseline; gap:7px; font-size:14px !important; font-weight:600; padding:0; } .kq-rcard .nm .rk { font:600 13px/1 var(--sans) !important; color:var(--faint) !important; } .kq-rcard .nm .cd { font-size:12px; font-weight:400; color:var(--muted); margin:0; } .kq-rcard .act { margin:0 0 0 auto; background:none !important; border:0 !important; padding:0 !important; font-size:12px !important; font-weight:500; color:var(--muted) !important; }
.kq-rcard .px { font-size:16px !important; font-weight:600; margin-top:2px; } .kq-rcard .px small { font-size:12px; font-weight:400; } .kq-rcard .kq-meter { height:4px !important; margin:9px 0 5px !important; background:var(--track) !important; border-radius:2px !important; } .kq-rcard .kq-meter::before { background:var(--zone_chase); top:-2px; height:8px; border-radius:2px; } .kq-rcard .kq-meter i { width:9px !important; height:9px !important; top:-2.5px !important; background:var(--ink) !important; box-shadow:0 0 0 2px var(--bg) !important; } .kq-meter + .lb { font-size:12px; color:var(--faint); } .kq-rcard .kq-link { margin:3px 0 0 !important; font-size:12px !important; }
.kq-duo2 { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0 44px; } .kq-div .r { font-size:12.5px; } .kq-div .r .neg, .kq-div .r .pos { height:8px; } .kq-div .r .v { font-weight:600; }
@media (max-width:1000px) { .kq-top5 { grid-template-columns:repeat(2,minmax(0,1fr)) !important; } .kq-top5 > a, .kq-top5 > a:nth-child(n) { padding:0 16px; border-left:1px solid var(--line); } .kq-top5 > a:nth-child(odd) { padding-left:0; border-left:0; } .kq-top5 > a:nth-child(even) { padding-right:0; } .kq-hgrid .kq-kpi:nth-child(3) { border-left:0 !important; padding-left:0 !important; } .kq-hgrid { gap:10px 0 !important; } }
@media (max-width:760px) { .kq-duo2 { grid-template-columns:1fr; } .st-key-kq_bar [data-testid="stHorizontalBlock"] { flex-wrap:wrap; } .st-key-kq_bar [data-testid="stColumn"] { flex:0 0 auto !important; width:auto !important; min-width:0 !important; } .st-key-kq_bar [data-testid="stColumn"]:last-child { flex:1 1 100% !important; } .st-key-kq_bar .kd-lg, .st-key-kq_bar .kd-lg em { justify-content:flex-start; text-align:left; } .kq-hgrid .kq-kpi { padding:2px 12px 4px !important; } }
@media (max-width:480px) { .kq-top5 > a, .kq-top5 > a:nth-child(n) { padding:0 10px; } .kq-top5 > a:nth-child(odd) { padding-left:0; } .kq-top5 > a:nth-child(even) { padding-right:0; } .kq-rcard .nm { flex-wrap:wrap; gap:0 6px; } .kq-rcard .act { flex-basis:100%; margin:0; } }

.kq-mini .mc { display:flex; flex-wrap:wrap; justify-content:space-between; gap:0 14px; font-size:12px !important; line-height:1.6 !important; color:var(--muted) !important; margin:4px 0 0 !important; } .kq-mini .mc b { font-weight:600; color:var(--strong); }
/* ---- 技術面總結：區間尺、反轉條件 */
.kq-rng .bar { height:6px; border-radius:3px; background:var(--track); } .kq-rng .bar i { top:-3px; width:3px; height:12px; margin-left:-1px; box-shadow:none; background:var(--accent); } .kq-sig span.c { border-style:solid; border-color:var(--line2); } .kq-sig span.c.on.b, .kq-sig span.c.on.t { color:var(--gtx); border-color:var(--gline); background:var(--gbg); }

/* ---- 六道關卡、收集格、開盤報標題 */
.kq-gates { border-top:0; } .kq-gates .g { padding:12px 0; border-bottom:1px solid var(--line2); align-items:center; } .kq-gates ol { padding:0 !important; gap:0 5px; } .kq-gates li i { height:5px; border-radius:2px; box-shadow:none; background:var(--track); } .kq-gates li.ok i { background:var(--accent); } .kq-gates li.no.at i { background:var(--amb); } .kq-gates li b { font-size:13px; font-weight:600; } .kq-gates li small { font-size:12px !important; } .kq-gates .nm b { font-size:14px; font-weight:600; } .kq-gates .nm small { font-size:12px !important; } .kq-gates .v { font:600 20px/1.2 var(--sans); letter-spacing:0; }
.kq-fig h3, .kq-fig h3 span { font-size:14.5px !important; font-weight:600 !important; } .kq-fig .d { font-size:12.5px; } .kp .kp-h1 { font-size:22px !important; font-weight:600 !important; line-height:1.4 !important; padding:0 !important; letter-spacing:0 !important; }

/* ---- 表格 */
.kd-pf + .nt { padding-bottom:12px !important; } .kd-pf { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px 44px; } .kd-tb { width:100%; border-collapse:collapse; font-size:13px; border:0 !important; } .kd-tb th, .kd-tb td { border-width:0 0 1px !important; } .kd-tb th { font-size:12px; font-weight:400; color:var(--muted); text-align:right; vertical-align:bottom; padding:6px 0 6px 12px; border-bottom:1px solid var(--line); line-height:1.45; } .kd-tb td { text-align:right; padding:6px 0 6px 12px; border-bottom:1px solid var(--line2); color:var(--text); } .kd-tb th:first-child, .kd-tb td:first-child { text-align:left; padding-left:0; color:var(--strong); } .kd-tb .l { text-align:left; padding-left:20px; }
.kq-scroll { overflow-x:auto; -webkit-overflow-scrolling:touch; } .kd-lag i { display:block; position:relative; height:5px; background:var(--track); border-radius:2px; margin:0 0 3px; } .kd-lag i::after { content:""; position:absolute; left:50%; top:-2px; width:1px; height:9px; background:var(--faint); } .kd-lag u { position:absolute; top:0; height:5px; } .kd-lag u.p { left:50%; background:var(--accent); } .kd-lag u.m { right:50%; background:var(--amb); } .kd-lag td { min-width:84px; } .kd-lag td small { display:block; font-size:12px !important; color:var(--muted); } .kd-lag .sum { font-weight:600; color:var(--strong); }
"""
CSS += MINT + ARENA + PROOF                                                              # v3.53.0「票面」：頁首、名單總表、卡片層（kosto/mintcss.py）
