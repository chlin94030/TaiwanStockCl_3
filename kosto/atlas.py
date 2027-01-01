"""v3.55.0 版面第三層：把「逐日刻度」變成整個 App 的底紋與節奏。

· 頁首的底紋不是裝飾：是真實歷史裡 243 個交易日贏輸 0050 的刻度（kosto/data/real_history.json，中線最近一年），一條線就是一天。
· 層次靠紙：頁面是由深到淺的冷灰紙，主要內容是白卡片，說明與次要內容不裝框。
· 分頁籤改成一條膠囊，選到的那格浮起來；手機可以左右滑，不換行。
· 平板與手機：輸入框 16px（iPhone 點了不會自己放大）、瀏海與底部橫條讓開、觸控目標至少 44px。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote


@lru_cache(maxsize=2)
def _ticks(dark: bool = False) -> str:
    p = Path(__file__).parent / "data" / "real_history.json"
    try:
        v = [x for x in json.loads(p.read_text(encoding="utf-8"))["h"]["mid"]["ticks"]["v"] if x is not None][-243:]
    except (OSError, ValueError, KeyError):
        return "none"
    m = sorted(abs(x) for x in v)[int(.95 * len(v))] or 1
    a = {"u": "", "d": ""}
    for k, x in enumerate(v):
        h = min(1, abs(x) / m) * 46
        a["u" if x >= 0 else "d"] += f"M{k * 4 + 2} 56v{-h if x >= 0 else h:.0f}"
    s = (f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 972 112' preserveAspectRatio='none'><g fill='none' stroke-width='1.3'><path stroke='{'#8fb1ff' if dark else '#2552aa'}' stroke-opacity='{.34 if dark else .26}' d='{a['u']}'/>"
         f"<path stroke='{'#e2b55c' if dark else '#ba7f14'}' stroke-opacity='{.34 if dark else .3}' d='{a['d']}'/></g></svg>")
    return "url(\"data:image/svg+xml," + quote(s, safe=" ='/:,.()-") + "\")"


CSS = """
/* ================= v3.55.0 刻度紙 ================= */
:root { --cr:14px; --edge:color-mix(in srgb,var(--line) 78%,transparent); @@VARS@@ }
[data-testid="stAppViewContainer"] { background:linear-gradient(180deg,color-mix(in srgb,var(--b) 9%,var(--bg)) 0,var(--bg) 420px) !important; background-attachment:local !important; }
[data-testid="stHeader"] { background:color-mix(in srgb,var(--panel) 86%,transparent) !important; backdrop-filter:saturate(1.5) blur(14px); -webkit-backdrop-filter:saturate(1.5) blur(14px); border-bottom:1px solid var(--edge) !important; }
.ar-c, .kd-t, .kd-bd, .kp { border-color:var(--edge) !important; box-shadow:var(--float) !important; } .ar-c { padding:20px 24px 17px; margin-bottom:18px; } .ar-c > .tt { font-size:20px; letter-spacing:.005em; } .ar-2 { gap:0 18px; }
.kd-t { transition:box-shadow .22s ease,transform .22s ease; } .kd-t .hh a { font-weight:500; } @media (hover:hover) { .kd-t:hover { transform:translateY(-1px); box-shadow:0 1px 1px rgb(14 26 51/.04),0 4px 8px -2px rgb(14 26 51/.08),0 26px 44px -28px rgb(14 26 51/.46) !important; } }

/* ---- 頁首：真實歷史的刻度 */
.kq-op.bar { background:none !important; border-bottom:0 !important; padding:22px 0 14px !important; margin:4px 0 2px !important; align-items:center !important; }
.kq-op.bar::before { content:''; position:absolute; inset:0 0 0 auto; width:min(66%,900px); background:@@TICKS@@ no-repeat right 50% / 100% 96px !important; opacity:1 !important; -webkit-mask-image:linear-gradient(90deg,transparent,#000 70%); mask-image:linear-gradient(90deg,transparent,#000 70%); pointer-events:none; }
.kq-op.bar h1 { font-size:33px !important; line-height:1.3 !important; letter-spacing:.01em !important; } .kq-op.bar .ld { font-size:14.5px !important; line-height:1.75 !important; max-width:44em; margin-top:6px !important; }
.kq-op.bar .kq-no { padding:13px 22px 12px !important; background:color-mix(in srgb,var(--panel) 90%,transparent) !important; backdrop-filter:blur(8px); -webkit-backdrop-filter:blur(8px); box-shadow:var(--float) !important; border-color:var(--edge) !important; } .kq-op.bar .kq-no .v { font-size:29px !important; letter-spacing:-.02em; }

.kq-qnav { background:color-mix(in srgb,var(--panel) 34%,transparent) !important; backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px); border-radius:0 0 10px 10px; }

/* ---- 票面 */
.kd-hd { border-radius:20px; padding:26px 36px 25px; background:radial-gradient(70% 130% at 96% -10%,var(--hd1) 0%,transparent 62%),radial-gradient(60% 120% at 0% 110%,var(--hd2) 0%,transparent 55%),linear-gradient(116deg,var(--hd3) 0%,var(--hd4) 55%,var(--hd5) 100%); box-shadow:0 1px 0 rgb(255 255 255/.12) inset,0 30px 54px -34px rgb(10 18 41/.85); } .kd-hd::after { border-radius:13px; }
.kd-hd h1 { font-size:32px !important; line-height:1.36 !important; } .kd-hd dd { font-size:20px; letter-spacing:-.01em; } .kd-hd:has(.pv-dl) { padding-top:16px; padding-bottom:16px; }

/* ---- 分頁籤：一條膠囊 */
[data-testid="stTabs"] [data-baseweb="tab-list"] { display:inline-flex !important; max-width:100%; gap:2px !important; padding:4px !important; border:0 !important; border-radius:12px; background:color-mix(in srgb,var(--track) 62%,var(--bg)) !important; flex-wrap:nowrap !important; overflow-x:auto; scrollbar-width:none; } [data-testid="stTabs"] [data-baseweb="tab-list"]::-webkit-scrollbar { display:none; }
[data-testid="stTabs"] button[role="tab"] { flex:none !important; height:auto !important; min-height:36px; padding:6px 16px !important; border:0 !important; border-radius:9px !important; background:transparent !important; transition:background .16s ease,box-shadow .16s ease; } [data-testid="stTabs"] button[role="tab"] p { font-size:14px !important; font-weight:500 !important; color:var(--muted) !important; white-space:nowrap; }
[data-testid="stTabs"] button[role="tab"]:hover p { color:var(--strong) !important; } [data-testid="stTabs"] button[aria-selected="true"] { background:var(--tab) !important; box-shadow:var(--tabsh) !important; } [data-testid="stTabs"] button[aria-selected="true"] p { color:var(--strong) !important; font-weight:600 !important; }
.st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] { border-top:0 !important; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[role="tab"] { flex:none !important; padding:8px 20px !important; border:0 !important; } .st-key-kq_chap > [data-testid="stTabs"] > div > div > [data-baseweb="tab-list"] > button[role="tab"] p { font-size:15px !important; }

/* ---- 段名：明體，不加色條 */
.kq-h { border:0 !important; margin:26px 0 12px !important; padding:0 !important; align-items:baseline !important; } .kq-h .t { font-family:var(--serif) !important; font-size:21px !important; font-weight:700 !important; line-height:1.45 !important; letter-spacing:.005em; color:var(--strong) !important; padding:0 !important; border:0 !important; } .kq-h .t::before, .kq-h::before { display:none !important; } .kq-h .s { font-size:13px !important; }

/* ---- 按鈕、摺疊、輸入 */
.stButton button, .stDownloadButton button, [data-testid="stLinkButton"] a { border-radius:10px !important; border-color:var(--line) !important; transition:border-color .15s ease,box-shadow .15s ease,transform .1s ease; } .stButton button:hover, .stDownloadButton button:hover { border-color:var(--accent) !important; box-shadow:0 6px 14px -10px rgb(37 82 170/.7); } .stButton button:active { transform:translateY(1px); }
[data-testid="stExpander"] details { border:1px solid var(--edge) !important; border-radius:12px !important; background:color-mix(in srgb,var(--panel) 72%,transparent) !important; } [data-testid="stExpander"] details[open] { background:var(--panel) !important; box-shadow:var(--float); }
:is(a,button,summary,input,select,[role="tab"],[role="radio"]):focus-visible { outline:2px solid var(--accent) !important; outline-offset:2px !important; }

/* ---- 首頁：四格與接下來 */
.kd-ts { gap:16px; margin-bottom:16px; } .kd-t { padding:15px 20px 16px; } .kd-t .hh { font-size:14px !important; }
.kd-nx { display:flex; flex-wrap:wrap; gap:4px 26px; align-items:baseline; margin:0 0 18px !important; padding:0 4px; font-size:13.5px !important; color:var(--muted) !important; } .kd-nx b { color:var(--strong); font-weight:600; } .kd-nx span { white-space:nowrap; } .kd-nx em { font-style:normal; color:var(--faint); margin-left:4px; } .kd-nx i { font-style:normal; font-weight:600; color:var(--text); margin-right:6px; }
.stMarkdown ul.pv-lg { display:flex !important; flex-wrap:wrap; }
.pv-hs b { font-size:26px; font-weight:600; letter-spacing:-.02em; color:var(--strong); line-height:1.25; } .stMarkdown .pv-hs b small { font-size:13px !important; font-weight:400; color:var(--muted); margin-left:6px; letter-spacing:0; } .pv-hs p { font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; margin:6px 0 0 !important; } .pv-hs svg { margin-top:6px; }
.pv-ap { display:grid; grid-template-columns:128px minmax(0,1fr); gap:0 14px; align-items:center; margin:-8px 0 -6px -8px; } .pv-ap b { display:block; font-size:14.5px; font-weight:600; line-height:1.55; color:var(--strong); margin-bottom:5px; } .pv-ap span { display:block; font-size:12.5px; line-height:1.7; color:var(--muted); } .pv-ap .pv-dl .big { font-size:44px; }
.pv-lgp { list-style:none; margin:10px 0 0 !important; padding:0 !important; display:grid; gap:7px; } .pv-lgp li { display:grid; grid-template-columns:110px minmax(0,1fr) 44px; gap:12px; align-items:center; margin:0 !important; font-size:13px !important; } .pv-lgp b { font-weight:500; } .pv-lgp .pg { height:6px; border-radius:3px; background:var(--track); overflow:hidden; } .pv-lgp .pg i { display:block; height:100%; background:var(--b); }

/* ---- 平板與手機 */
@media (pointer:coarse) { input, select, textarea, [data-baseweb="select"] input { font-size:16px !important; } [data-testid="stTabs"] button[role="tab"] { min-height:44px; } .stButton button, .stDownloadButton button { min-height:44px; } }
.block-container { padding-left:max(1rem,env(safe-area-inset-left)) !important; padding-right:max(1rem,env(safe-area-inset-right)) !important; }
@media (max-width:1100px) { .kd-ts:not(.n1) { grid-template-columns:repeat(2,minmax(0,1fr)) !important; } .kd-ts.n3 > :last-child { grid-column:1/-1; } } @media (min-width:901px) and (max-width:1100px) { .kd-ts.n3 { grid-template-columns:repeat(3,minmax(0,1fr)) !important; } .kd-ts.n3 > :last-child { grid-column:auto; } } @media (max-width:900px) { .ar-2, .ar-2.w { grid-template-columns:1fr; } }
@media (max-width:760px) { .kd-ts:not(.n1) { grid-template-columns:1fr !important; gap:12px; } .kd-hd { border-radius:16px; padding:19px 20px 18px; } .kd-hd h1 { font-size:23px !important; } .ar-c { padding:16px 16px 13px; margin-bottom:14px; }
 .kq-op.bar { padding:14px 0 12px !important; } .kq-op.bar::before { width:100%; background-size:100% 74px !important; -webkit-mask-image:linear-gradient(90deg,transparent 8%,rgb(0 0 0/.55)); mask-image:linear-gradient(90deg,transparent 8%,rgb(0 0 0/.55)); } .kq-op.bar h1 { font-size:25px !important; } .kq-op.bar .ld { font-size:13.5px !important; }
 [data-testid="stTabs"] [data-baseweb="tab-list"] { display:flex !important; } .kd-nx { gap:3px 18px; } .kd-hd:has(.pv-dl) { display:block; } .kd-hd:has(.pv-dl) figure { position:static !important; opacity:1 !important; transform:none !important; width:100%; margin:14px 0 -4px; -webkit-mask-image:none; mask-image:none; } .kd-hd:has(.pv-dl) figure .pv-dl { width:216px; height:auto; opacity:1; } }
@media (prefers-reduced-motion:reduce) { .kd-t, .stButton button, [data-testid="stTabs"] button { transition:none !important; } .kd-t:hover { transform:none; } }
@media print { [data-testid="stAppViewContainer"] { background:#fff !important; } .ar-c, .kd-t, .kd-bd { box-shadow:none !important; break-inside:avoid; } }
"""


VARS = {False: "--float:0 1px 1px rgb(14 26 51/.04),0 2px 4px -1px rgb(14 26 51/.05),0 18px 36px -28px rgb(14 26 51/.38); --tab:var(--panel); --tabsh:0 1px 2px rgb(14 26 51/.12),0 4px 10px -6px rgb(14 26 51/.3); --hd1:#34589f; --hd2:#1d3a78; --hd3:#0a1229; --hd4:#111f45; --hd5:#182c5d;",
        True: "--float:0 1px 0 rgb(255 255 255/.04) inset,0 18px 36px -26px rgb(0 0 0/.9); --tab:#2b3a5c; --tabsh:0 1px 0 rgb(255 255 255/.07) inset,0 4px 10px -6px rgb(0 0 0/.8); --hd1:#2b4c8f; --hd2:#1b3167; --hd3:#0f1a38; --hd4:#152550; --hd5:#1b3167;"}


def css(dark: bool = False) -> str:
    return CSS.replace("@@TICKS@@", _ticks(bool(dark))).replace("@@VARS@@", VARS[bool(dark)])
