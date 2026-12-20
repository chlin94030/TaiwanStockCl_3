"""介面樣式與 HTML 小元件（v1.7：專業看盤風格、手機／電腦自適應；漲紅跌綠、等寬數字）。

自適應做法：寬表格用 resp(桌機HTML, 手機HTML) 同時輸出兩種版面，CSS 依螢幕寬度只顯示一種
（≥ 760px 顯示表格，< 760px 顯示卡片），不需要偵測裝置。
"""
from __future__ import annotations

import html
import itertools

import numpy as np
import pandas as pd

UP, DOWN, FLAT = "#f0464b", "#16a35f", "#94a3b8"

PALETTE = {
    True: {"bg": "#080d18", "bg2": "#0b1222", "panel": "#0f1729", "panel2": "#0c1424", "line": "#1c2740", "line2": "#151f33",
           "hover": "#132036", "text": "#d5deec", "strong": "#f4f7fb", "muted": "#8391a8", "faint": "#5d6b82",
           "accent": "#e9b949", "accent2": "#5aa9ff", "tagbg": "#141f35", "tagline": "#24324f", "tagtx": "#b3c1d8",
           "gbg": "#10281d", "gtx": "#78d3a6", "gline": "#1d4632", "ybg": "#29200d", "ytx": "#f2c35a", "yline": "#4b3b16",
           "shadow": "none",
           "zone_buy": "rgba(90,169,255,.30)", "zone_chase": "rgba(233,185,73,.28)", "zone_alert": "rgba(240,70,75,.22)",
           "track": "#1a253b",
           "ink": "#e9eef6", "ok": "#5aa9ff", "warn": "#e9a23b", "bad": "#d0559c", "off": "#7d889c"},
    False: {"bg": "#f6f2ea", "bg2": "#efe9de", "panel": "#fffcf6", "panel2": "#faf6ee", "line": "#e2d9c8", "line2": "#ece5d8",
            "hover": "#f4ede1", "text": "#2b3340", "strong": "#121822", "muted": "#6d6a63", "faint": "#a29d93",
            "accent": "#a2711a", "accent2": "#1f4e79", "tagbg": "#f1ebdf", "tagline": "#dfd4c0", "tagtx": "#4a4438",
            "gbg": "#eaf3ee", "gtx": "#1d6b4a", "gline": "#c6dfd1", "ybg": "#f8efdc", "ytx": "#7d5410", "yline": "#e9d3a6",
            "shadow": "none",
            "zone_buy": "rgba(31,78,121,.16)", "zone_chase": "rgba(162,113,26,.18)", "zone_alert": "rgba(196,48,54,.13)",
            "track": "#ebe4d7",
            "ink": "#141b26", "ok": "#1f6fb2", "warn": "#b7791f", "bad": "#9d2f73", "off": "#9aa0a8"},
}


def css(dark: bool = True) -> str:
    v = PALETTE[bool(dark)]
    root = ":root{" + "".join(f"--{k}:{c};" for k, c in v.items()) + "}"
    return CSS_BODY.replace("<style>", "<style>" + root, 1)


CSS_BODY = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700;900&family=Noto+Serif+TC:wght@700;900&family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [data-testid="stAppViewContainer"], .stMarkdown, button, input, textarea, select {
  font-family: 'Inter', 'Noto Sans TC', 'PingFang TC', 'Microsoft JhengHei', sans-serif; font-variant-numeric: tabular-nums; }
[data-testid="stAppViewContainer"] { background: radial-gradient(1200px 500px at 15% -10%, var(--bg2), var(--bg)) fixed; color: var(--text); }
.stMarkdown, .stMarkdown p, .stMarkdown li, [data-testid="stWidgetLabel"] p, [data-testid="stExpander"] summary p { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
.block-container { padding-top: 3.4rem; padding-bottom: 2.5rem; max-width: 1440px; }
footer { visibility: hidden; }
[data-testid="stHeader"] { background: color-mix(in srgb, var(--bg) 88%, transparent); backdrop-filter: blur(8px);
  border-bottom: 1px solid var(--line); }
h1, h2, h3 { letter-spacing: .3px; }
h3 { font-size: 1.05rem !important; color: var(--strong); margin-top: .5rem !important; }
.stMarkdown p { line-height: 1.7; }
/* ---------- top bar */
.kq-bar { display:flex; flex-wrap:wrap; gap:6px 18px; align-items:center; background:var(--panel2); border:1px solid var(--line);
  border-radius:10px; padding:10px 16px; margin-bottom:12px; box-shadow:var(--shadow); }
.kq-brand { font-weight:700; font-size:17px; color:var(--accent); letter-spacing:2.5px; margin-right:4px; }
.kq-brand small { color:var(--muted); font-weight:400; letter-spacing:.5px; margin-left:6px; font-size:12px; }
.kq-item { color:var(--muted); font-size:12.5px; white-space:nowrap; }
.kq-item b { color:var(--strong); font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; font-weight:600; font-size:14px; margin-left:4px; }
.kq-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:12px; font-weight:500; white-space:nowrap; }
.kq-sep { width:1px; height:18px; background:var(--line); }
.kq-small { font-size:12.5px; }
.kq-small .kq-light { font-weight:500; gap:6px; } .kq-small .kq-light i { width:8px; height:8px; }
/* ---------- section title */
.kq-h { display:flex; align-items:baseline; gap:10px; flex-wrap:wrap; margin:18px 0 8px; }
.kq-h .t { font-size:17px; font-weight:700; color:var(--strong); padding-left:10px; border-left:3px solid var(--accent); line-height:1.1; }
.kq-h .s { color:var(--muted); font-size:12.5px; }
/* ---------- stat cards */
.kq-cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(170px, 1fr)); gap:10px; margin: 4px 0 12px; }
.kq-card { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px; box-shadow:var(--shadow); }
.kq-card .l { color:var(--muted); font-size:12px; }
.kq-card .v { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.4px; font-size:24px; font-weight:700; color:var(--strong); margin-top:3px; }
.kq-card .s { color:var(--muted); font-size:11.5px; margin-top:3px; }
/* ---------- tables */
.kq-wrap { overflow-x:auto; border:1px solid var(--line); border-radius:10px; background:var(--panel2); box-shadow:var(--shadow); }
table.kq { width:100%; border-collapse:collapse; font-size:13.5px; white-space:nowrap; }
table.kq th { color:var(--muted); font-weight:500; font-size:12px; text-align:right; padding:9px 10px; border-bottom:1px solid var(--line);
  background:var(--panel2); position:sticky; top:0; }
table.kq td { padding:9px 10px; border-bottom:1px solid var(--line2); text-align:right; color:var(--text); vertical-align:middle;
  font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; }
table.kq tr:last-child td { border-bottom:none; }
table.kq th.l, table.kq td.l { text-align:left; }
table.kq tr:hover td { background:var(--hover); }
table.kq td .nm { font-family:'Noto Sans TC', sans-serif; font-weight:500; color:var(--strong); }
table.kq td .cd, .kq-cd { color:var(--accent); font-weight:600; margin-right:6px; font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; }
table.kq td .sub, .kq-sub { color:var(--muted); font-size:11.5px; font-family:'Noto Sans TC', sans-serif; }
/* ---------- tags & badges */
.kq-tag { display:inline-block; padding:1px 8px; border-radius:999px; font-size:11.5px; background:var(--tagbg); color:var(--tagtx);
  border:1px solid var(--tagline); margin:1px 3px 1px 0; font-family:'Noto Sans TC', sans-serif; white-space:nowrap; }
.kq-tag.g { background:var(--gbg); color:var(--gtx); border-color:var(--gline); }
.kq-tag.gold { background:var(--ybg); color:var(--ytx); border-color:var(--yline); }
.kq-badge { display:inline-block; padding:2px 9px; border-radius:7px; font-size:12px; color:#fff; font-family:'Noto Sans TC', sans-serif;
  white-space:nowrap; }
/* ---------- panels */
.kq-panel { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; margin-bottom:10px;
  box-shadow:var(--shadow); }
.kq-panel h4 { margin:0 0 8px; font-size:14px; color:var(--accent); font-weight:600; letter-spacing:.3px; }
.kq-panel ul { margin:0; padding-left:18px; } .kq-panel li { margin:3px 0; color:var(--text); font-size:13.5px; line-height:1.65; }
.kq-verdict { border-left:4px solid var(--accent); background:var(--panel); padding:13px 16px; border-radius:10px; margin:6px 0 12px;
  font-size:14.5px; box-shadow:var(--shadow); line-height:1.75; }
.kq-mono { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; }
.kq-muted { color:var(--muted); font-size:12.5px; }
.kq-kv { display:flex; justify-content:space-between; gap:10px; padding:4px 0; border-bottom:1px dashed var(--line); font-size:13.5px; }
.kq-kv:last-child { border-bottom:none; }
.kq-step { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:14px 16px; height:100%; box-shadow:var(--shadow); }
.kq-step .n { color:var(--bg); background:var(--accent); border-radius:999px; width:24px; height:24px; display:inline-flex;
  align-items:center; justify-content:center; font-weight:700; font-size:13px; margin-right:8px; }
.kq-step .t { font-weight:600; font-size:15px; color:var(--strong); }
.kq-step p, .kq-step li { color:var(--text); font-size:13.5px; line-height:1.65; }
/* ---------- world tiles */
.kq-tiles { display:grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap:10px; margin:4px 0 12px; }
.kq-tile { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:10px 13px; box-shadow:var(--shadow);
  position:relative; overflow:hidden; }
.kq-tile .l { color:var(--muted); font-size:12px; display:flex; justify-content:space-between; gap:6px; }
.kq-tile .v { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; font-size:19px; font-weight:600; color:var(--strong); margin-top:2px; }
.kq-tile .c { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; font-size:13px; font-weight:600; }
.kq-tile .s { color:var(--faint); font-size:11px; margin-top:2px; }
.kq-tile svg { display:block; margin-top:6px; opacity:.9; }
.kq-light { display:inline-flex; align-items:center; gap:8px; font-weight:600; }
.kq-strip { display:flex; flex-wrap:wrap; align-items:center; gap:6px; margin:-2px 0 10px; font-size:12px; }
.kq-chip { font-family:'Inter',sans-serif; font-variant-numeric:tabular-nums; padding:2px 8px; border-radius:999px;
  border:1px solid var(--line); color:var(--muted); background:var(--panel); white-space:nowrap; }
.kq-chip.late { color:#e9a23b; border-color:#e9a23b; }
.kq-warn { border:1px solid #e9a23b; border-left-width:4px; border-radius:10px; padding:8px 12px; margin:0 0 10px;
  font-size:13px; line-height:1.6; background:color-mix(in srgb, #e9a23b 8%, transparent); }
.kq-warn a { color:var(--accent); font-weight:600; }
.kq-tag { display:inline-block; font-size:11px; padding:1px 6px; border-radius:6px; margin-left:4px;
  background:color-mix(in srgb, var(--accent) 18%, transparent); color:var(--accent); font-weight:600; }
.kq-light i { width:11px; height:11px; border-radius:50%; display:inline-block; box-shadow:0 0 0 3px color-mix(in srgb, currentColor 22%, transparent); }
/* ---------- price ladder */
.kq-lad { min-width:180px; }
.kq-lad .tr { position:relative; height:8px; border-radius:6px; background:var(--track); margin:6px 0 4px; }
.kq-lad .z { position:absolute; top:0; height:8px; }
.kq-lad .m { position:absolute; top:-4px; width:3px; height:16px; border-radius:2px; background:var(--strong);
  box-shadow:0 0 0 2px var(--panel); transform:translateX(-1px); }
.kq-lad .lb { display:flex; justify-content:space-between; font-size:11px; color:var(--muted); font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; gap:6px; }
.kq-lad .lb b { color:var(--text); font-weight:600; }
/* ---------- v1.8 pick cards grid (desktop & mobile, never scrolls sideways) */
.kq-grid { display:grid; grid-template-columns: repeat(auto-fill, minmax(300px, 1fr)); gap:12px; margin:4px 0 10px; }
.kq-pcard { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 14px 11px; box-shadow:var(--shadow);
  display:flex; flex-direction:column; gap:6px; min-width:0; }
.kq-pcard:hover { border-color:var(--tagline); }
.kq-pcard .hd { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.kq-pcard .rk { display:inline-flex; width:20px; height:20px; border-radius:6px; background:var(--tagbg); color:var(--muted);
  font-size:11.5px; align-items:center; justify-content:center; margin-right:7px; font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; }
.kq-pcard .nm { font-weight:700; color:var(--strong); font-size:15.5px; }
.kq-pcard .px { text-align:right; font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; font-weight:600; color:var(--strong); font-size:16px; line-height:1.1; }
.kq-pcard .px small { display:block; font-size:12px; margin-top:2px; }
.kq-pcard .grp { line-height:1.5; min-height:22px; }
.kq-pcard .sp svg { display:block; }
.kq-alert { border:1px solid #f0464b; border-left-width:5px; border-radius:12px; padding:10px 14px; margin:0 0 10px;
  background:linear-gradient(90deg, rgba(240,70,75,.14), rgba(240,70,75,.03)); }
.kq-alert .t { font-weight:700; color:#f0464b; font-size:16px; margin-bottom:2px; }
.kq-alert .s { color:var(--text); font-size:13.5px; } .kq-alert .s2 { color:var(--muted); font-size:12.5px; margin-top:4px; }
.kq-lock { display:inline-block; font-size:10.5px; font-weight:700; line-height:1; padding:2px 5px; border-radius:4px; margin-left:4px; color:#fff; vertical-align:middle; } .kq-lock.up { background:#e5383b; } .kq-lock.dn { background:#16a35f; }
.kq-dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; vertical-align:middle; background:#94a3b8; }
.kq-dot.red { background:#f0464b; box-shadow:0 0 0 3px rgba(240,70,75,.18); } .kq-dot.amber { background:#e9a23b; box-shadow:0 0 0 3px rgba(233,162,59,.18); }
.kq-dot.green { background:#16a35f; box-shadow:0 0 0 3px rgba(22,163,95,.16); }
.kq-flags { display:flex; flex-wrap:wrap; gap:6px; margin:6px 0 2px; }
.kq-chkgrid { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:6px; }
.kq-chk { border:1px solid var(--line); border-radius:10px; padding:7px 9px; background:var(--panel); font-size:12px; color:var(--muted); line-height:1.35; }
.kq-chk b { display:block; color:var(--muted); font-size:13px; margin-bottom:1px; } .kq-chk.on { border-color:rgba(22,163,95,.55); }
.kq-chk.on b { color:#16a35f; }
.kq-ch { position:relative; }
.kq-ch svg { position:absolute; left:0; top:0; display:block; margin:0 !important; opacity:1 !important; overflow:visible; }
.kq-ch .dt { position:absolute; width:7px; height:7px; border-radius:50%; transform:translate(-50%,-50%);
  box-shadow:0 0 0 2px var(--panel); pointer-events:none; }
.kq-ch .lb { position:absolute; font-size:10.5px; line-height:1.1; color:var(--muted); white-space:nowrap; pointer-events:none;
  font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px;
  text-shadow:0 0 3px var(--panel), 0 0 3px var(--panel), 0 0 2px var(--panel), 0 0 1px var(--panel); }
.kq-ch .lb b { color:var(--text); font-weight:600; }
.kq-ch .tl { left:3px; top:1px; } .kq-ch .tr { right:3px; top:1px; } .kq-ch .br { right:3px; bottom:0; }
.kq-ch .bl { left:3px; bottom:0; color:var(--faint); }
.kq-ch .bsw { display:inline-block; width:12px; border-top:1px dashed var(--muted); vertical-align:middle; margin-right:4px; } .kq-ch .bs { right:3px; transform:translateY(-50%); color:var(--faint); font-size:10px; }
.kq-pcard .sp { margin:6px 0 4px; }
.kq-tile .kq-ch { margin-top:7px; }
.kq-imini { display:flex; align-items:center; gap:8px; padding:5px 0; border-bottom:1px dashed var(--line); font-size:13px; }
.kq-imini:last-child { border-bottom:0; }
.kq-imini .n { flex:0 0 92px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--text); }
.kq-imini .c { flex:0 0 auto; min-width:62px; text-align:right; font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; font-weight:600; }
.kq-imini .g { flex:1 1 auto; min-width:60px; }
.kq-istat { display:flex; flex-wrap:wrap; gap:4px 16px; align-items:baseline; margin:2px 0 6px; font-size:12.5px; color:var(--muted); }
.kq-istat .big { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; font-size:22px; font-weight:700; color:var(--strong); }
.kq-istat b { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; color:var(--text); font-weight:600; }
.kq-pcard .ft { display:flex; flex-wrap:wrap; gap:5px; align-items:center; font-size:12px; color:var(--muted); }
.kq-pcard .ft .why { flex:1 1 100%; color:var(--muted); line-height:1.45; }
table.kq td.l { white-space:normal; }
/* ---------- mobile cards */
.kq-mob { display:none; }
.kq-mcard { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:12px 13px; margin-bottom:10px;
  box-shadow:var(--shadow); }
.kq-mcard .hd { display:flex; align-items:center; justify-content:space-between; gap:8px; }
.kq-mcard .nm { font-weight:700; color:var(--strong); font-size:15.5px; }
.kq-mcard .rk { color:var(--faint); font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; font-size:12px; margin-right:6px; }
.kq-mcard .px { text-align:right; font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; font-weight:600; color:var(--strong); font-size:15.5px; line-height:1.15; }
.kq-mcard .px small { display:block; font-size:12px; }
.kq-mcard .mid { margin:6px 0 2px; }
.kq-mcard .ft { display:flex; flex-wrap:wrap; gap:6px; align-items:center; margin-top:6px; font-size:12px; color:var(--muted); }
[data-testid="stExpander"] { border:1px solid var(--line) !important; border-radius:10px !important; background:var(--panel2); }
div[data-testid="stMetricValue"] { font-family:'Inter', 'Noto Sans TC', sans-serif; font-variant-numeric: tabular-nums; letter-spacing:-.1px; }
@media (max-width: 760px) {
  .block-container { padding-left: .55rem; padding-right: .55rem; padding-top: 3rem; }
  .kq-desk { display:none !important; }
  .kq-mob { display:block; }
  .kq-cards { grid-template-columns: repeat(2, minmax(0, 1fr)); gap:8px; }
  .kq-card { padding:10px 11px; } .kq-card .v { font-size:17px; } .kq-card .s { font-size:11px; }
  .kq-tiles { grid-template-columns: repeat(2, minmax(0, 1fr)); gap:8px; }
  .kq-tile .v { font-size:16px; }
  .kq-bar { gap:4px 12px; padding:8px 11px; border-radius:12px; }
  .kq-bar .kq-hide-m { display:none; }
  .kq-h .t { font-size:16px; }
  table.kq { font-size:12.5px; }
  .kq-verdict { font-size:14px; padding:11px 13px; }
  /* v2.2 手機：頁首一行、說明字最多兩行、面板與表格更緊湊 */
  .kq-top { font-size:12px; gap:3px 10px; padding:7px 10px; }
  .kq-top .kq-brand small, .kq-top .kq-sub { display:none; }
  .kq-top .kq-pill { margin-left:0 !important; padding:1px 7px; font-size:11px; }
  .kq-strip { gap:4px; margin:-4px 0 8px; font-size:11px; } .kq-strip .kq-chip { padding:1px 6px; }
  .kq-h { margin:14px 0 6px; } .kq-h .s { font-size:11.5px; display:-webkit-box; -webkit-line-clamp:2; -webkit-box-orient:vertical; overflow:hidden; }
  .kq-panel { padding:11px 12px; border-radius:12px; } .kq-panel li { font-size:13px; line-height:1.55; }
  .kq-warn, .kq-alert { font-size:12.5px; padding:8px 11px; } .kq-alert .t { font-size:15px; }
  .kq-istat { gap:2px 10px; font-size:12px; } .kq-istat .big { font-size:19px; }
  .kq-imini .n { flex-basis:78px; font-size:12px; } .kq-imini .c { min-width:54px; font-size:12px; } .kq-imini .c .kq-pc { display:none; }
  .kq-mcard { padding:10px 11px; margin-bottom:8px; }
  [data-testid="stTabs"] button p { font-size:13px; }
  [data-testid="stExpander"] summary p { font-size:13px; }
}
/* ---------- v2.2.2 不同裝置：電腦（≥1101px）／平板（761–1100px）／手機（≤760px）＋觸控 */
.kq-qnav { display:none; }
@media (max-width: 1100px) {
  /* 快速切換頁面：可左右滑動，固定在上方 */
  .kq-qnav { display:flex; gap:6px; overflow-x:auto; -webkit-overflow-scrolling:touch; scrollbar-width:none; margin:-2px 0 10px;
    padding:4px 0 6px; position:sticky; top:2.85rem; z-index:20; background:linear-gradient(var(--bg) 70%, transparent); }
  .kq-qnav::-webkit-scrollbar { display:none; }
  .kq-qnav a { flex:0 0 auto; text-decoration:none; color:var(--muted); font-size:13px; padding:6px 12px; border-radius:999px;
    border:1px solid var(--line); background:var(--panel); white-space:nowrap; }
  .kq-qnav a.on { color:var(--strong); border-color:var(--accent); background:var(--tagbg); font-weight:600; }
  .kq-qnav .sep { flex:0 0 auto; align-self:center; font-size:11px; color:var(--faint); padding:0 2px 0 8px; border-left:1px solid var(--line); }
}
@media (min-width: 761px) and (max-width: 1100px) {
  /* 平板：欄位太窄時自動換行（例：三欄面板 → 兩欄＋一欄；圖＋側欄 → 上下排） */
  div[data-testid="stHorizontalBlock"] { flex-wrap:wrap; row-gap:.75rem; }
  div[data-testid="stHorizontalBlock"] > div[data-testid="stColumn"] { min-width:300px; }
  .block-container { padding-left:1.1rem; padding-right:1.1rem; }
  .kq-cards { grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); }
  .kq-grid { grid-template-columns:repeat(2, minmax(0, 1fr)); }
  table.kq { font-size:12.5px; } table.kq th, table.kq td { padding:7px 8px; }
  .kq-bar { gap:4px 14px; }
}
@media (max-width: 900px) {
  /* 直式平板與手機：寬表格改用卡片 */
  .kq-desk { display:none !important; }
  .kq-mob { display:block; }
}
@media (min-width: 600px) and (max-width: 900px) {
  .kq-mob:has(> .kq-mcard) { display:grid; grid-template-columns:repeat(2, minmax(0, 1fr)); gap:8px; align-items:start; }
  .kq-mob > .kq-mcard { margin-bottom:0; }
  .kq-chkgrid { grid-template-columns:repeat(4, minmax(0, 1fr)); }
}
@media (pointer: coarse) {
  /* 觸控：按鈕、分頁加大，方便手指點選 */
  [data-testid="stTabs"] button { min-height:42px; }
  [data-testid="stSegmentedControl"] button, [data-testid="stButtonGroup"] button { min-height:40px; }
  [data-testid="stExpander"] summary { min-height:44px; }
  .kq-qnav a { padding:8px 14px; }
}
@media (max-height: 500px) and (orientation: landscape) {
  /* 手機橫放：減少上方留白，讓圖表多一點空間 */
  .block-container { padding-top:2.6rem; }
  .kq-qnav { position:static; }
}
@media (min-width: 1600px) {
  .block-container { max-width:1520px; }
  .kq-grid { grid-template-columns:repeat(4, minmax(0, 1fr)); }
}
/* ---------- v3.1 美化：卡片懸停、今日行動看板、股票籤、分頁底線、區塊標題 */
.kq-card, .kq-pcard, .kq-tile, .kq-panel { transition: border-color .15s ease, transform .15s ease, box-shadow .15s ease; }
@media (hover:hover) { .kq-card:hover, .kq-pcard:hover, .kq-tile:hover { border-color:color-mix(in srgb, var(--accent) 55%, var(--line)); transform:translateY(-1px); } }
.kq-h .t { background:linear-gradient(90deg, var(--strong), color-mix(in srgb, var(--strong) 70%, var(--accent))); -webkit-background-clip:text; background-clip:text; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"] { background:linear-gradient(90deg, var(--accent), var(--accent2)) !important; height:3px !important; border-radius:3px; }
[data-testid="stTabs"] button[aria-selected="true"] p { color:var(--strong) !important; font-weight:600; }
.kq-act { display:grid; grid-template-columns: 1.25fr 1fr 1fr; gap:10px; margin:6px 0 12px; }
.kq-act .col { background:var(--panel); border:1px solid var(--line); border-radius:10px; padding:11px 13px; box-shadow:var(--shadow); }
.kq-act .hd { display:flex; align-items:center; gap:8px; font-weight:700; color:var(--strong); font-size:14px; margin-bottom:8px; }
.kq-act .hd .dot { width:10px; height:10px; border-radius:50%; }
.kq-act .hd .n { margin-left:auto; font-size:12px; color:var(--muted); font-weight:500; }
.kq-act .empty { color:var(--muted); font-size:12.5px; }
.kq-act .title { grid-column:1 / -1; display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 12px; font-size:15px; font-weight:700; color:var(--strong); }
.kq-act .title small { font-size:12px; color:var(--muted); font-weight:400; }
.kq-chips { display:flex; flex-wrap:wrap; gap:6px; }
a.kq-schip { display:inline-flex; align-items:baseline; gap:5px; padding:4px 9px; border-radius:10px; border:1px solid var(--line);
  background:var(--panel2); color:var(--text) !important; text-decoration:none !important; font-size:13px; }
a.kq-schip:hover { border-color:var(--accent); }
a.kq-schip b { font-family:'Inter', sans-serif; font-variant-numeric: tabular-nums; color:var(--accent); font-weight:600; }
a.kq-schip small { color:var(--muted); font-size:11px; }
/* ---------- v3.6 推薦順序步驟卡、新手總覽 */
.kq-steps { display:flex; flex-direction:column; gap:10px; margin:6px 0 14px; }
.kq-step { display:flex; gap:14px; padding:12px 16px; border:1px solid var(--line); border-radius:10px; background:var(--panel);
  box-shadow:var(--shadow); }
.kq-step .no { font-size:24px; font-weight:800; color:var(--accent); min-width:30px; line-height:1.1; }
.kq-step .bd { flex:1; min-width:0; }
.kq-step .hd { font-size:15.5px; margin-bottom:4px; display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.kq-step .hd a { color:var(--strong); text-decoration:none; }
.kq-step .why { font-size:13px; line-height:1.6; color:var(--text); }
.kq-home { display:grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap:12px; margin:8px 0 14px; }
.kq-hcard { border:1px solid var(--line); border-radius:12px; padding:14px 16px; background:var(--panel); box-shadow:var(--shadow); }
.kq-hcard .t { font-size:15px; font-weight:700; color:var(--strong); margin-bottom:6px; display:flex; gap:8px; align-items:center; }
.kq-hcard .t .n { background:var(--accent); color:var(--panel); border-radius:999px; width:22px; height:22px; display:inline-flex;
  align-items:center; justify-content:center; font-size:13px; }
.kq-hcard .b { font-size:13px; line-height:1.65; }
.kq-hcard .go { margin-top:8px; font-size:12.5px; }
.kq-hcard .go a { color:var(--accent); text-decoration:none; }
@media (max-width: 760px) { .kq-home { grid-template-columns: 1fr; } .kq-step { padding:10px 12px; gap:10px; } }
@media (max-width: 760px) { .kq-act { grid-template-columns: 1fr; gap:8px; } .kq-act .col { padding:10px 11px; } a.kq-schip { font-size:12.5px; } }

/* ---------- v3.30 扁平化：漲跌點＋幅度、分區導覽、圓餅圖、配息日曆、成分股 */
.kq-chg { white-space:nowrap; } .kq-chg .kq-pc { font-size:.86em; font-weight:500; opacity:.9; }
.kq-pcard .px small .kq-pc, .kq-mcard .px small .kq-pc { font-size:1em; }
.kq-tile .c { white-space:nowrap; font-size:12px; }
[data-testid="stAppViewContainer"] { background: var(--bg) !important; }
.kq-h .t { border-left-width:4px; }
.kq-hub { display:grid; grid-template-columns:repeat(auto-fill, minmax(230px, 1fr)); gap:10px; margin:6px 0 14px; }
.kq-hub a { display:block; text-decoration:none !important; border:1px solid var(--line); border-radius:10px; padding:11px 13px;
  background:var(--panel); color:var(--text) !important; }
.kq-hub a:hover { border-color:var(--accent); }
.kq-hub a b { display:block; color:var(--strong); font-size:14.5px; margin-bottom:2px; }
.kq-hub a span { color:var(--muted); font-size:12.5px; line-height:1.5; }
.kq-hub .sec { grid-column:1 / -1; color:var(--accent); font-weight:700; font-size:13px; letter-spacing:.5px; margin-top:4px; }
.kq-pie { display:flex; flex-wrap:wrap; gap:14px; align-items:center; }
.kq-pie .lg { display:flex; flex-direction:column; gap:4px; font-size:12.5px; min-width:180px; flex:1 1 200px; max-width:340px; }
.kq-pie .lg div { display:flex; align-items:center; gap:6px; } .kq-pie .lg i { width:10px; height:10px; border-radius:3px; flex:0 0 10px; }
.kq-pie .lg em { margin-left:auto; font-style:normal; font-variant-numeric:tabular-nums; color:var(--strong); font-weight:600; }
.kq-cal { display:grid; grid-template-columns:repeat(12, minmax(0, 1fr)); gap:3px; }
.kq-cal div { text-align:center; font-size:11px; border-radius:5px; padding:4px 0; background:var(--track); color:var(--faint); }
.kq-cal div.on { background:color-mix(in srgb, var(--accent) 30%, transparent); color:var(--strong); font-weight:600; }
.kq-cal div.nx { outline:2px solid var(--accent2); }
.kq-bars { display:flex; flex-direction:column; gap:4px; }
.kq-bars .r { display:flex; align-items:center; gap:8px; font-size:12.5px; }
.kq-bars .r .n { flex:0 0 120px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.kq-bars .r .b { flex:1 1 auto; height:10px; border-radius:3px; background:var(--track); position:relative; overflow:hidden; }
.kq-bars .r .b i { position:absolute; left:0; top:0; bottom:0; background:var(--accent2); border-radius:3px; }
.kq-bars .r .v { flex:0 0 54px; text-align:right; font-variant-numeric:tabular-nums; font-weight:600; color:var(--strong); }
@media (max-width: 760px) { .kq-hub { grid-template-columns:1fr 1fr; gap:8px; } .kq-hub a { padding:9px 10px; } .kq-bars .r .n { flex-basis:88px; }
  .kq-cal { grid-template-columns:repeat(6, minmax(0, 1fr)); } }

/* ---------- v3.31 儀表板化：英雄區、半圓儀表、KPI、前 5 名推薦卡、價位計、正負條、連動晶片 */
.kq-hero { position:relative; border-radius:16px; padding:16px 18px 14px; margin:4px 0 14px; border:1px solid var(--line);
  background: linear-gradient(135deg, color-mix(in srgb, var(--accent2) 16%, var(--panel)) 0%, var(--panel) 45%, color-mix(in srgb, var(--accent) 12%, var(--panel)) 100%); }
.kq-hero .ttl { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 14px; margin-bottom:10px; }
.kq-hero .ttl b { font-size:22px; color:var(--strong); letter-spacing:.5px; }
.kq-hero .ttl span { color:var(--muted); font-size:13px; }
.kq-hgrid { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; }
.kq-kpi { background:color-mix(in srgb, var(--panel) 80%, transparent); border:1px solid var(--line); border-radius:12px; padding:10px 12px 8px;
  border-top:4px solid var(--kc, var(--accent)); min-width:0; }
.kq-kpi .l { color:var(--muted); font-size:12.5px; display:flex; justify-content:space-between; gap:6px; }
.kq-kpi .v { font-size:30px; font-weight:800; color:var(--strong); line-height:1.15; margin-top:2px; font-variant-numeric:tabular-nums; letter-spacing:-.5px; }
.kq-kpi .v small { font-size:14px; font-weight:600; color:var(--muted); margin-left:4px; }
.kq-kpi .s { color:var(--muted); font-size:12px; margin-top:2px; line-height:1.45; }
.kq-gauge { display:flex; flex-direction:column; align-items:center; }
.kq-gauge svg { display:block; }
.kq-top5 { display:grid; grid-template-columns:repeat(5, minmax(0, 1fr)); gap:12px; margin:6px 0 14px; }
.kq-rcard { position:relative; border-radius:16px; padding:12px 13px 11px; border:1px solid var(--line); min-width:0; overflow:hidden;
  background: linear-gradient(180deg, color-mix(in srgb, var(--rc) 14%, var(--panel)) 0%, var(--panel) 55%); border-top:4px solid var(--rc); }
.kq-rcard .medal { position:absolute; right:10px; top:8px; font-size:30px; font-weight:900; color:color-mix(in srgb, var(--rc) 55%, transparent);
  font-variant-numeric:tabular-nums; line-height:1; }
.kq-rcard .nm { font-size:17px; font-weight:800; color:var(--strong); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; padding-right:34px; }
.kq-rcard .cd { color:var(--accent); font-weight:700; font-size:13px; margin-right:6px; }
.kq-rcard .act { display:inline-block; margin:6px 0 4px; padding:3px 10px; border-radius:999px; font-size:13px; font-weight:700; color:#fff; background:var(--rc); }
.kq-rcard .px { font-size:22px; font-weight:800; color:var(--strong); font-variant-numeric:tabular-nums; line-height:1.2; }
.kq-rcard .px small { font-size:13px; font-weight:600; margin-left:6px; }
.kq-rcard .row { display:flex; justify-content:space-between; gap:6px; font-size:12px; color:var(--muted); margin-top:5px; }
.kq-rcard .why { font-size:12px; color:var(--text); margin-top:6px; line-height:1.5; }
.kq-meter { position:relative; height:10px; border-radius:6px; background:linear-gradient(90deg, #16a35f 0%, #16a35f 35%, #4e9cf5 35%, #4e9cf5 65%, #e9a23b 65%, #f0464b 100%);
  opacity:.9; margin:8px 0 3px; }
.kq-meter i { position:absolute; top:-5px; width:4px; height:20px; border-radius:2px; background:var(--strong); box-shadow:0 0 0 2px var(--panel); transform:translateX(-2px); }
.kq-meter + .lb { display:flex; justify-content:space-between; font-size:10.5px; color:var(--faint); }
.kq-sbar { height:6px; border-radius:4px; background:var(--track); overflow:hidden; margin-top:4px; }
.kq-sbar i { display:block; height:100%; border-radius:4px; background:linear-gradient(90deg, var(--accent2), var(--accent)); }
.kq-link { display:block; margin-top:6px; padding:3px 8px; border-radius:8px; font-size:11.5px; line-height:1.45;
  border:1px solid var(--line); background:var(--panel2); color:var(--text); }
.kq-div { display:flex; flex-direction:column; gap:5px; }
.kq-div .r { display:grid; grid-template-columns:minmax(120px, 38%) 1fr 1fr 56px; align-items:center; gap:6px; font-size:12.5px; }
.kq-div .r .n { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; color:var(--text); }
.kq-div .r .neg, .kq-div .r .pos { height:12px; position:relative; }
.kq-div .r .neg i { position:absolute; right:0; top:0; bottom:0; background:#16a35f; border-radius:3px 0 0 3px; }
.kq-div .r .pos i { position:absolute; left:0; top:0; bottom:0; background:#f0464b; border-radius:0 3px 3px 0; }
.kq-div .r .v { text-align:right; font-weight:700; font-variant-numeric:tabular-nums; }
.kq-sec2 { display:grid; grid-template-columns:1.25fr 1fr; gap:12px; margin-bottom:12px; }
.kq-sec3 { display:grid; grid-template-columns:repeat(3, minmax(0, 1fr)); gap:12px; margin-bottom:12px; }
.kq-box { border:1px solid var(--line); border-radius:12px; padding:12px 14px; background:var(--panel); min-width:0; }
.kq-box h5 { margin:0 0 8px; font-size:15px; color:var(--strong); font-weight:800; display:flex; gap:8px; align-items:center; }
.kq-box h5 small { font-weight:500; color:var(--muted); font-size:12px; }
.kq-xtile { display:grid; grid-template-columns:repeat(auto-fill, minmax(150px, 1fr)); gap:10px; }
.kq-xtile > div { border:1px solid var(--line); border-radius:12px; padding:8px 10px; background:var(--panel); border-left:4px solid var(--xc, var(--line)); }
.kq-xtile .n { font-size:12.5px; color:var(--muted); display:flex; justify-content:space-between; gap:4px; }
.kq-xtile .v { font-size:20px; font-weight:800; font-variant-numeric:tabular-nums; }
.kq-xtile .s { font-size:11px; color:var(--faint); }
@media (max-width: 1200px) { .kq-top5 { grid-template-columns:repeat(3, minmax(0, 1fr)); } }
@media (max-width: 900px) { .kq-hgrid { grid-template-columns:repeat(2, minmax(0, 1fr)); } .kq-sec2, .kq-sec3 { grid-template-columns:1fr; }
  .kq-top5 { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
@media (max-width: 520px) { .kq-top5 { grid-template-columns:1fr; } .kq-kpi .v { font-size:24px; } .kq-hero .ttl b { font-size:19px; }
  .kq-div .r { grid-template-columns:88px 1fr 1fr 48px; } }

/* ---------- v3.31 全站換膚：標題膠囊、分頁膠囊、表格斑馬紋、頁首漸層、卡片大字 */
.kq-h { margin:20px 0 10px; }
.kq-h .t { padding:5px 14px 5px 12px; border-left:0 !important; border-radius:10px; font-size:17.5px; -webkit-text-fill-color:var(--strong);
  background:linear-gradient(90deg, color-mix(in srgb, var(--accent) 22%, transparent), color-mix(in srgb, var(--accent2) 10%, transparent));
  box-shadow: inset 3px 0 0 var(--accent); }
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:6px; flex-wrap:wrap; }
[data-testid="stTabs"] button[role="tab"] { border:1px solid var(--line); border-radius:999px; padding:4px 14px !important; background:var(--panel); }
[data-testid="stTabs"] button[aria-selected="true"] { background:color-mix(in srgb, var(--accent) 20%, var(--panel)); border-color:var(--accent); }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display:none; }
table.kq tbody tr:nth-child(even) td { background:color-mix(in srgb, var(--accent2) 4%, transparent); }
table.kq th { background:color-mix(in srgb, var(--accent2) 10%, var(--panel2)); color:var(--text); font-weight:600; }
.kq-top { background:linear-gradient(90deg, color-mix(in srgb, var(--accent) 14%, var(--panel2)), var(--panel2) 40%, color-mix(in srgb, var(--accent2) 12%, var(--panel2))) !important; }
.kq-card .v { font-size:27px; font-weight:800; }
.kq-card { border-top:3px solid color-mix(in srgb, var(--accent2) 60%, var(--line)); }
.kq-panel h4 { font-size:15px; }
.kq-pcard { border-top:3px solid color-mix(in srgb, var(--accent) 60%, var(--line)); }

/* ---------- v3.32 精緻化：更安靜的層次、細框、柔和陰影、一致的圓角與字級（覆蓋 v3.31 較重的漸層膠囊） */
:root { --r-lg:16px; --r-md:12px; --r-sm:8px; --ease:cubic-bezier(.2,.7,.2,1);
  --elev: 0 1px 2px rgba(15,23,42,.04), 0 6px 18px -8px rgba(15,23,42,.10); }
.block-container { max-width:1400px; padding-left:2.2rem; padding-right:2.2rem; }
.stMarkdown p { line-height:1.75; }
/* 區塊標題：細色條＋大字＋下方髮絲線，不再用整塊漸層膠囊 */
.kq-h { margin:26px 0 12px; padding-bottom:8px; border-bottom:1px solid var(--line2); gap:6px 12px; }
.kq-h .t { background:none !important; box-shadow:none !important; padding:0 0 0 12px !important; border-radius:0 !important;
  font-size:18px; font-weight:750; letter-spacing:.2px; position:relative; color:var(--strong); }
.kq-h .t::before { content:""; position:absolute; left:0; top:2px; bottom:2px; width:4px; border-radius:4px;
  background:linear-gradient(180deg, var(--accent), var(--accent2)); }
.kq-h .s { font-size:12.5px; color:var(--muted); }
/* 卡片、面板：同一套圓角與柔和陰影，滑過微微浮起 */
.kq-panel, .kq-box, .kq-card, .kq-kpi, .kq-tile, .kq-step, .kq-verdict, .kq-wrap { border-radius:var(--r-md); box-shadow:var(--elev); }
.kq-card { border-top:1px solid var(--line); }
.kq-card .v { font-size:25px; font-weight:750; letter-spacing:-.6px; }
.kq-card .l, .kq-kpi .l { text-transform:none; letter-spacing:.3px; font-weight:500; }
.kq-panel h4 { font-size:15px; font-weight:700; color:var(--strong); letter-spacing:.2px; }
.kq-panel h4::before { content:""; display:inline-block; width:6px; height:6px; border-radius:50%; background:var(--accent); margin:0 8px 2px 0; vertical-align:middle; }
.kq-hero { border-radius:var(--r-lg); padding:18px 20px 16px; box-shadow:var(--elev);
  background: radial-gradient(900px 220px at 0% 0%, color-mix(in srgb, var(--accent2) 11%, transparent), transparent 60%),
              radial-gradient(700px 220px at 100% 0%, color-mix(in srgb, var(--accent) 9%, transparent), transparent 60%), var(--panel); }
.kq-hero .ttl b { font-size:21px; font-weight:750; letter-spacing:.3px; }
.kq-kpi { border-top:0; position:relative; padding:12px 14px 10px; background:var(--panel); overflow:hidden; }
.kq-kpi::before { content:""; position:absolute; left:0; top:0; right:0; height:3px; background:var(--kc, var(--accent)); opacity:.85; }
.kq-kpi .v { font-size:28px; font-weight:750; letter-spacing:-.8px; }
.kq-rcard { border-radius:var(--r-lg); border-top:1px solid var(--line); box-shadow:var(--elev); transition:transform .18s var(--ease), box-shadow .18s var(--ease);
  background: linear-gradient(180deg, color-mix(in srgb, var(--rc) 9%, var(--panel)) 0%, var(--panel) 42%); }
.kq-rcard::before { content:""; position:absolute; left:0; top:0; right:0; height:3px; background:var(--rc); }

.kq-rcard:hover { transform:translateY(-2px); box-shadow:0 2px 4px rgba(15,23,42,.05), 0 14px 28px -12px rgba(15,23,42,.22); }
.kq-rcard .medal { top:10px; right:10px; font-size:0; }
.kq-rcard .medal .rk { display:inline-flex; align-items:center; justify-content:center; width:28px; height:28px; border-radius:50%;
  font-size:13px; font-weight:800; font-variant-numeric:tabular-nums; color:var(--strong); background:var(--track); border:1px solid var(--line); }
.kq-rcard .medal .rk.r1 { background:linear-gradient(135deg, #f7d774, #c9962b); color:#3d2b00; border-color:#d8ad45; }
.kq-rcard .medal .rk.r2 { background:linear-gradient(135deg, #e6ebf2, #a9b4c4); color:#253040; border-color:#b9c3d1; }
.kq-rcard .medal .rk.r3 { background:linear-gradient(135deg, #f0c3a0, #b8754a); color:#3b1f0c; border-color:#c98a5f; }
.kq-rcard .act { font-weight:650; font-size:12.5px; padding:2px 10px; color:var(--rc); background:color-mix(in srgb, var(--rc) 14%, transparent);
  border:1px solid color-mix(in srgb, var(--rc) 40%, transparent); }
.kq-rcard .nm { font-weight:750; }
.kq-box h5 { font-weight:750; }
/* 表格：細表頭、極淡斑馬紋 */
table.kq th { background:var(--panel2); color:var(--muted); font-weight:600; font-size:11.5px; letter-spacing:.4px; border-bottom:1px solid var(--line); }
table.kq tbody tr:nth-child(even) td { background:color-mix(in srgb, var(--accent2) 2.5%, transparent); }
table.kq td { padding:10px 11px; }
/* 分頁、分段按鈕、展開區 */
[data-testid="stTabs"] button[role="tab"] { border-radius:var(--r-sm); padding:5px 14px !important; border-color:transparent; background:transparent; }
[data-testid="stTabs"] [data-baseweb="tab-list"] { border-bottom:1px solid var(--line); padding-bottom:6px; }
[data-testid="stTabs"] button[aria-selected="true"] { background:var(--panel); border-color:var(--line); box-shadow:var(--elev); }
[data-testid="stTabs"] button[aria-selected="true"] p { color:var(--strong); font-weight:700; }
[data-testid="stExpander"] details { border-radius:var(--r-md); border-color:var(--line); background:var(--panel); box-shadow:var(--elev); }
[data-testid="stExpander"] summary p { font-weight:600; }
/* 圖表：外框、圓角、留白，像卡片一樣 */
[data-testid="stPlotlyChart"] { border:1px solid var(--line); border-radius:var(--r-md); background:var(--panel); padding:8px 6px 2px; box-shadow:var(--elev); overflow:hidden; }
/* 稽核熱圖表 */
.kq-heat { width:100%; border-collapse:separate; border-spacing:4px; font-size:13px; }
.kq-heat th { color:var(--muted); font-weight:600; font-size:12px; text-align:center; padding:4px 6px; white-space:nowrap; }
.kq-heat th.l { text-align:left; color:var(--strong); font-size:13px; min-width:170px; }
.kq-heat th.l .kq-sub { display:block; font-weight:400; }
.kq-heat td { text-align:center; padding:7px 6px; border-radius:var(--r-sm); min-width:84px; font-variant-numeric:tabular-nums; cursor:help; }
.kq-heat td b { display:block; font-size:15px; font-weight:750; letter-spacing:-.3px; }
.kq-heat td span { display:block; font-size:11px; opacity:.85; }
.kq-heat td em { display:block; font-style:normal; font-size:11px; font-weight:650; margin-top:1px; }
.kq-heat td.sig { background:color-mix(in srgb, #16a35f 20%, var(--panel)); color:var(--strong); box-shadow:inset 0 0 0 1px color-mix(in srgb, #16a35f 45%, transparent); }
.kq-heat td.sig em { color:#16a35f; }
.kq-heat td.pos { background:color-mix(in srgb, #d39b1f 15%, var(--panel)); color:var(--strong); box-shadow:inset 0 0 0 1px color-mix(in srgb, #d39b1f 35%, transparent); }
.kq-heat td.pos em { color:#b98512; }
.kq-heat td.neg { background:color-mix(in srgb, #e5484d 13%, var(--panel)); color:var(--strong); box-shadow:inset 0 0 0 1px color-mix(in srgb, #e5484d 32%, transparent); }
.kq-heat td.neg em { color:#e5484d; }
.kq-heat td.na { background:var(--track); color:var(--faint); font-size:11.5px; }
.kq-chklist { display:flex; flex-direction:column; gap:2px; }
.kq-chk2 { display:flex; gap:10px; align-items:flex-start; padding:7px 4px; border-bottom:1px dashed var(--line2); font-size:13px; line-height:1.5; }
.kq-chk2:last-child { border-bottom:0; }
.kq-chk2 .i { flex:0 0 20px; font-size:14px; }
.kq-chk2 b { display:block; color:var(--strong); font-weight:650; }
.kq-chk2 span { color:var(--text); }
.kq-chk2 small { display:block; color:var(--muted); font-size:11.5px; }
.kq-chk2.warn b { color:#b98512; } .kq-chk2.fail b { color:#e5484d; }
@media (max-width: 760px) { .block-container { padding-left:1rem; padding-right:1rem; }
  .kq-heat td { min-width:64px; padding:5px 3px; } .kq-heat td b { font-size:13px; } .kq-heat th.l { min-width:120px; } }

/* ---------- v3.33 設計系統：編輯式（襯線標題、紙感網點底、墨色頁首）、快訊列、快訊頁、手機底部分頁列、平板兩欄 */
[data-testid="stAppViewContainer"] { background-color:var(--bg) !important;
  background-image:radial-gradient(color-mix(in srgb, var(--text) 7%, transparent) 1px, transparent 1.3px) !important; background-size:16px 16px !important; }
.kq-h { border-bottom:1px solid var(--line); }
.kq-h .t { font-family:'Noto Serif TC','Songti TC','PMingLiU',serif !important; font-weight:900 !important; font-size:21px !important; letter-spacing:.04em !important; }
.kq-h .t::before { width:6px !important; border-radius:2px !important; background:var(--accent) !important; }
.kq-panel h4, .kq-box h5, .kq-hero .ttl b { font-family:'Noto Serif TC','Songti TC',serif; font-weight:900; letter-spacing:.03em; }
.kq-top { background:#141c2e !important; border:0 !important; border-radius:16px !important; box-shadow:0 14px 30px -20px rgba(10,15,30,.7) !important; padding:12px 18px !important; }
.kq-top .kq-item { color:#9aa4b8 !important; } .kq-top .kq-item b { color:#ffffff !important; }
.kq-top .kq-brand { font-family:'Noto Serif TC',serif; color:#f2a516 !important; letter-spacing:.2em; font-weight:900; font-size:19px; }
.kq-top .kq-brand small, .kq-top .kq-sub { color:#8a94a8 !important; } .kq-top .kq-sep { background:#2a3550; }
.kq-top .kq-light { color:#d6dbe5; }
/* 頁首下方的快訊列 */
.kq-flash { display:flex; flex-wrap:wrap; align-items:center; gap:6px 14px; text-decoration:none !important; border-radius:16px; padding:9px 16px;
  margin:0; font-size:13.5px; transition:transform .15s, box-shadow .15s; }
.kq-flash:hover { transform:translateY(-1px); box-shadow:var(--elev); }
.kq-flash.calm { background:var(--panel); border:1px solid var(--line); color:var(--text) !important; }
.kq-flash .fb { display:inline-flex; align-items:center; gap:6px; font-weight:800; color:var(--strong); white-space:nowrap; }
.kq-flash .pulse { width:9px; height:9px; border-radius:50%; background:#16a35f; animation:kqPulse 2s infinite; }
.kq-flash .pulse.off { background:#94a3b8; animation:none; }
@keyframes kqPulse { 0% { box-shadow:0 0 0 0 rgba(22,163,95,.55); } 70% { box-shadow:0 0 0 8px rgba(22,163,95,0); } 100% { box-shadow:0 0 0 0 rgba(22,163,95,0); } }
.kq-flash .fw { color:var(--muted); font-size:12px; }
.kq-flash .fi { color:var(--muted); white-space:nowrap; } .kq-flash .fi b { margin-left:5px; font-family:Inter,sans-serif; font-variant-numeric:tabular-nums; color:var(--strong); }
.kq-flash .fi b.u { color:#f0464b; } .kq-flash .fi b.d { color:#16a35f; }
.kq-flash .fn { margin-left:auto; color:var(--muted); font-size:12.5px; }
.kq-flash.lv1, .kq-flash.lv2, .kq-flash.lv3 { color:#e9edf5 !important; border:1px solid #26324d; background:#121a2b;
  box-shadow:inset 6px 0 0 var(--lvc); padding-left:22px; }
.kq-flash.lv1 { --lvc:#8a94a6; } .kq-flash.lv2 { --lvc:#d4a72c; } .kq-flash.lv3 { --lvc:#e5484d; animation:kqGlow 1.8s ease-in-out infinite; }
@keyframes kqGlow { 50% { box-shadow:inset 6px 0 0 var(--lvc), 0 0 0 3px rgba(229,72,77,.22); } }
.kq-flash.lv1 .fb, .kq-flash.lv2 .fb, .kq-flash.lv3 .fb { color:#121a2b; background:var(--lvc); padding:2px 10px; border-radius:999px; }
.kq-flash.lv1 .fh, .kq-flash.lv2 .fh, .kq-flash.lv3 .fh { color:#ffffff; }
.kq-flash.lv1 .fm, .kq-flash.lv2 .fm, .kq-flash.lv3 .fm { color:#aeb8cc; }
.kq-flash .ft { font-family:Inter,sans-serif; opacity:.85; } .kq-flash .fh { font-size:14.5px; font-weight:800; }
.kq-flash .fa { background:transparent; color:#fff; border:1.5px solid var(--c); font-weight:900; padding:1px 12px; border-radius:999px; white-space:nowrap; }
.kq-flash .fm { margin-left:auto; font-weight:700; opacity:.92; white-space:nowrap; }
[data-testid="stPopover"] button { border-radius:999px !important; white-space:nowrap; }
/* ⚡ 即時快訊頁 */
.kq-falert { border-radius:20px; padding:16px 22px 18px; color:#e9edf5; margin:6px 0 12px; position:relative; overflow:hidden;
  background:#121a2b; border:1px solid #26324d; box-shadow:inset 0 5px 0 var(--lvc); }
.kq-falert.lv1 { --lvc:#8a94a6; } .kq-falert.lv2 { --lvc:#d4a72c; } .kq-falert.lv3 { --lvc:#e5484d; }
.kq-falert::after { content:""; position:absolute; inset:0; background-image:radial-gradient(rgba(255,255,255,.06) 1px, transparent 1.2px); background-size:12px 12px; pointer-events:none; }
.kq-falert .top { display:flex; justify-content:space-between; align-items:center; position:relative; z-index:1; }
.kq-falert .badge { display:inline-flex; gap:6px; align-items:center; font-weight:900; background:var(--lvc); color:#121a2b; padding:3px 12px; border-radius:999px; }
.kq-falert .big { display:flex; flex-wrap:wrap; align-items:baseline; gap:4px 16px; margin-top:8px; position:relative; z-index:1; }
.kq-falert .big .nm { font-family:'Noto Serif TC',serif; font-size:28px; font-weight:900; }
.kq-falert .big b { font-family:Inter,sans-serif; font-size:46px; font-weight:800; letter-spacing:-1px; color:#fff; }
.kq-falert .big b.u { color:#ff6b6b; } .kq-falert .big b.d { color:#3fcf8e; }
.kq-falert .big .w { opacity:.92; } .kq-falert .oth { margin-top:6px; position:relative; z-index:1; }
.kq-falert .oth .kq-chip { background:rgba(255,255,255,.16); color:#fff; border-color:rgba(255,255,255,.32); margin-right:6px; }
.kq-fgrid { display:grid; grid-template-columns:minmax(0,1.1fr) minmax(0,1fr); gap:14px; margin-bottom:10px; }
.kq-cause { padding:9px 0; border-bottom:1px dashed var(--line); } .kq-cause:last-child { border-bottom:0; }
.kq-cause .h { display:flex; align-items:center; gap:8px; font-weight:800; color:var(--strong); font-size:15px; }
.kq-cause .h > b { width:24px; height:24px; flex:0 0 24px; border-radius:50%; background:var(--strong); color:var(--panel); display:inline-flex; align-items:center; justify-content:center; font-size:12px; }
.kq-cause .c { font-size:11px; padding:1px 8px; border-radius:999px; font-weight:800; white-space:nowrap; }
.kq-cause .c.conf較可能 { background:#e11d48; color:#fff; } .kq-cause .c.conf可能 { background:#d4a72c; color:#1b2433; } .kq-cause .c.conf待確認 { background:var(--track); color:var(--muted); }
.kq-cause ul { margin:6px 0 0 18px; padding:0; font-size:13px; } .kq-cause li { margin:2px 0; }
.kq-fstance { display:flex; gap:14px; align-items:center; } .kq-fstance p { margin:4px 0; font-size:13.5px; } .kq-fstance b { color:var(--strong); }
.kq-fnext { margin-top:8px; border-top:1px dashed var(--line); padding-top:8px; } .kq-fnext b { color:var(--strong); }
.kq-fnext ol { margin:6px 0 0 18px; padding:0; } .kq-fnext li { margin:4px 0; font-size:13.5px; }
.kq-ftiles { display:grid; grid-template-columns:repeat(auto-fill, minmax(196px,1fr)); gap:10px; }
.kq-ftile { background:var(--panel); border:1px solid var(--line); border-radius:16px; padding:10px 12px 6px; border-top:3px solid var(--lc); box-shadow:var(--elev); min-width:0; }
.kq-ftile.stale, .kq-ftile.na { opacity:.55; border-top-color:var(--line); }
.kq-ftile .n { display:flex; justify-content:space-between; color:var(--muted); font-size:12.5px; } .kq-ftile .n span { font-weight:800; color:var(--lc); }
.kq-ftile .v { font-family:Inter,sans-serif; font-size:21px; font-weight:800; color:var(--strong); font-variant-numeric:tabular-nums; }
.kq-ftile .m { display:flex; justify-content:space-between; align-items:baseline; gap:6px; } .kq-ftile .m small { color:var(--muted); font-size:11.5px; }
.kq-ftile .dq { font-size:12.5px; margin:-2px 0 3px; color:var(--muted); } .kq-ftile .dq .kq-chg, .kq-ftile .dq span { font-weight:700; }
.kq-ftile .m b { font-family:Inter,sans-serif; font-size:15px; } .kq-ftile b.u { color:#f0464b; } .kq-ftile b.d { color:#16a35f; }
.kq-ftile .meter { position:relative; height:6px; border-radius:3px; background:var(--track); margin:7px 0 6px; }
.kq-ftile .meter i { position:absolute; left:0; top:0; bottom:0; background:var(--lc); border-radius:3px; }
.kq-ftile .meter em { position:absolute; top:-2px; width:2px; height:10px; background:var(--muted); opacity:.6; }
.kq-fcalm { display:flex; gap:16px; align-items:center; background:var(--panel); border:1px solid var(--line); border-radius:18px; padding:14px 18px; box-shadow:var(--elev); margin:6px 0 4px; }
.kq-fcalm b { font-family:'Noto Serif TC',serif; font-size:18px; color:var(--strong); }
.kq-mlist { display:flex; flex-direction:column; gap:8px; }
.kq-mrow { display:grid; grid-template-columns:44px minmax(0,2.2fr) minmax(120px,1fr) minmax(150px,1fr); gap:6px 14px; align-items:center;
  background:var(--panel); border:1px solid var(--line); border-left:5px solid var(--rc); border-radius:12px; padding:10px 14px; box-shadow:var(--elev); }
.kq-mrow .o { width:36px; height:36px; border-radius:50%; background:var(--strong); color:var(--panel); display:flex; align-items:center; justify-content:center;
  font-family:'Noto Serif TC',serif; font-weight:900; font-size:18px; }
.kq-mrow .n b { color:var(--strong); font-size:15px; } .kq-mrow .n small { display:block; color:var(--muted); font-size:12px; }
.kq-mrow .role { display:inline-block; margin-left:8px; font-size:11px; font-weight:800; color:var(--rc); border:1px solid var(--rc); border-radius:999px; padding:0 8px; }
.kq-mrow .w { position:relative; height:22px; background:var(--track); border-radius:6px; overflow:hidden; }
.kq-mrow .w i { position:absolute; left:0; top:0; bottom:0; background:var(--rc); opacity:.75; }
.kq-mrow .w span { position:absolute; right:8px; top:2px; font-weight:800; font-size:13px; color:var(--strong); font-family:Inter,sans-serif; }
.kq-mrow .a { text-align:right; } .kq-mrow .a b { font-family:Inter,sans-serif; font-size:17px; color:var(--strong); } .kq-mrow .a small { display:block; color:var(--muted); font-size:12px; }
@media (max-width: 760px) { .kq-mrow { grid-template-columns:36px 1fr; } .kq-mrow .w, .kq-mrow .a { grid-column:2; } .kq-mrow .a { text-align:left; } }
.kq-flogs { display:flex; flex-direction:column; gap:6px; }
.kq-flog { display:grid; grid-template-columns:92px 46px minmax(140px,auto) 96px 1fr; gap:4px 10px; align-items:center; background:var(--panel);
  border:1px solid var(--line); border-left:4px solid var(--lc); border-radius:12px; padding:8px 12px; font-size:13px; }
.kq-flog .t { font-family:Inter,sans-serif; color:var(--muted); } .kq-flog .lv { font-weight:800; color:var(--lc); }
.kq-flog b { color:var(--strong); white-space:nowrap; } .kq-flog b small { color:var(--muted); font-weight:500; }
.kq-flog .st { font-weight:700; color:var(--accent); } .kq-flog .h { color:var(--text); }
@media (max-width: 760px) { .kq-flog { grid-template-columns:auto auto 1fr; } .kq-flog .st { grid-column:1 / -1; } .kq-flog .h { grid-column:1 / -1; } }
.kq-herowx { margin-left:auto; display:inline-flex; align-items:center; gap:8px; }
.kq-herowx em { font-style:normal; font-size:11.5px; color:var(--muted); line-height:1.25; } .kq-herowx b { font-size:14px; color:var(--strong); }
.kp.kp-lite { padding:14px 18px; margin-bottom:8px; } .kp.kp-lite .kp-route { margin-top:0; } .kp.kp-lite .kp-grid2 { margin-top:16px; }
/* 手機底部分頁列 */
.kq-tabbar { display:none; }
@media (min-width: 761px) and (max-width: 1100px) {
  .block-container { padding-left:1.4rem !important; padding-right:1.4rem !important; }
  .kq-fgrid { grid-template-columns:1fr; }
}
@media (max-width: 760px) {
  .kq-tabbar { display:flex; position:fixed; left:10px; right:10px; bottom:10px; z-index:999990; justify-content:space-around;
    background:rgba(20,28,46,.94); backdrop-filter:blur(10px); -webkit-backdrop-filter:blur(10px); border-radius:18px; padding:6px 4px;
    box-shadow:0 14px 30px -8px rgba(0,0,0,.55); }
  .kq-tabbar a { flex:1; display:flex; flex-direction:column; align-items:center; gap:1px; color:#aab3c5 !important; text-decoration:none !important;
    font-size:11px; padding:4px 0; border-radius:12px; }
  .kq-tabbar a i { font-style:normal; font-size:19px; line-height:1.15; } .kq-tabbar a.on { color:#fff !important; background:rgba(255,255,255,.12); }
  .block-container { padding-bottom:104px !important; }
  .kq-fgrid { grid-template-columns:1fr; } .kq-falert .big b { font-size:34px; } .kq-falert .big .nm { font-size:22px; }
  .kq-flash .fn, .kq-flash .fm { margin-left:0; } .kq-flash .fw { display:none; }
  .kq-fstance { flex-direction:column; align-items:flex-start; }
  .stButton button, [data-testid="stPopover"] button { min-height:44px; }
  .kq-h .t { font-size:19px !important; }
}

/* ---------------- v3.35 駕駛艙：關鍵數字跳出來、台美同步色帶、驗證卡、漏斗 ---------------- */
.kq-cock { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:12px; margin:4px 0 16px; }
.kq-ck { display:block; text-decoration:none !important; color:var(--text) !important; background:var(--panel); border:1px solid var(--line);
  border-radius:16px; padding:12px 14px 12px 16px; position:relative; overflow:hidden; transition:transform .12s, border-color .12s; }
.kq-ck:hover { transform:translateY(-2px); border-color:var(--accent2); }
.kq-ck::before { content:""; position:absolute; left:0; top:0; bottom:0; width:4px; background:var(--kc,#5aa9ff); }
.kq-ck .l { font-size:12.5px; color:var(--muted); display:flex; justify-content:space-between; gap:8px; }
.kq-ck .v { font-size:26px; font-weight:800; color:var(--strong); line-height:1.15; margin:4px 0 2px; font-variant-numeric:tabular-nums; }
.kq-ck .v small { font-size:14px; font-weight:700; margin-left:6px; }
.kq-ck .s { font-size:12.5px; color:var(--muted); line-height:1.5; }
.kq-ck .go { font-size:12px; color:var(--accent2); margin-top:6px; }
.kq-bands { display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; font-size:12px; margin:2px 0 6px; }
.kq-band { padding:2px 10px; border-radius:999px; color:var(--strong); }
.kq-band-ov { border:1px dashed rgba(56,140,255,.9); }
.kq-note { font-size:13px; color:var(--text); background:var(--panel2); border:1px solid var(--line); border-radius:12px; padding:8px 12px; margin:6px 0 10px; }
.kq-vcard { border:1px solid var(--line); border-radius:16px; padding:14px 16px; background:var(--panel); border-left:4px solid var(--kc,#5aa9ff); margin:4px 0 12px; }
.kq-vcard .t { font-weight:800; font-size:16px; color:var(--strong); display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
.kq-vcard ul { margin:8px 0 0; padding:0; list-style:none; }
.kq-vcard li { font-size:13.5px; line-height:1.6; padding:4px 0; border-top:1px dashed var(--line); }
.kq-funnel { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:6px 0 10px; }
.kq-funnel span { background:var(--panel2); border:1px solid var(--line); border-radius:12px; padding:6px 12px; font-size:13px; color:var(--muted); }
.kq-funnel b { font-size:18px; color:var(--strong); margin-right:4px; }
.kq-funnel .ar { border:0; background:none; padding:0 2px; }
.kq-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-right:6px; vertical-align:middle; }
@media (max-width: 900px) { .kq-cock { grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; } .kq-ck .v { font-size:21px; } }
@media (max-width: 560px) { .kq-ck { padding:10px 10px 10px 13px; } .kq-ck .l span:last-child, .kq-ck .go { display:none; } .kq-ck .v small { display:block; margin:2px 0 0; } }

/* ---------- v3.42 技術面總結卡／自選股卡片／分價量 */
.kq-tc { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:12px 14px; margin:6px 0 10px; box-shadow:var(--shadow); }
.kq-tc .hd { display:flex; flex-wrap:wrap; align-items:center; gap:6px 8px; margin-bottom:8px; }
.kq-tc .hd .t { font-weight:700; color:var(--strong); font-size:15px; margin-right:4px; }
.kq-tt { display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px; font-weight:600; white-space:nowrap;
  border:1px solid var(--tagline); background:var(--tagbg); color:var(--tagtx); }
.kq-tt.up { color:#f0464b; border-color:color-mix(in srgb,#f0464b 45%,transparent); background:color-mix(in srgb,#f0464b 12%,transparent); }
.kq-tt.dn { color:#16a35f; border-color:color-mix(in srgb,#16a35f 45%,transparent); background:color-mix(in srgb,#16a35f 12%,transparent); }
.kq-tt.warn { color:#e9a23b; border-color:color-mix(in srgb,#e9a23b 45%,transparent); background:color-mix(in srgb,#e9a23b 12%,transparent); }
.kq-tt.big { font-size:13px; padding:3px 11px; color:#fff; border:0; }
.kq-tgrid { display:grid; grid-template-columns:repeat(auto-fill,minmax(118px,1fr)); gap:8px; margin:4px 0 10px; }
.kq-tgrid .x { background:var(--panel2); border:1px solid var(--line2); border-radius:9px; padding:7px 10px; }
.kq-tgrid .x .l { color:var(--muted); font-size:11.5px; }
.kq-tgrid .x .v { font-family:'Inter','Noto Sans TC',sans-serif; font-variant-numeric:tabular-nums; font-weight:700; font-size:16px; color:var(--strong); margin-top:1px; }
.kq-tgrid .x .s { font-size:11px; margin-top:1px; color:var(--muted); }
.kq-rng { margin:4px 0 10px; }
.kq-rng .bar { position:relative; height:8px; border-radius:6px; background:linear-gradient(90deg, color-mix(in srgb,#16a35f 55%,transparent), color-mix(in srgb,#94a3b8 35%,transparent) 50%, color-mix(in srgb,#f0464b 55%,transparent)); }
.kq-rng .bar i { position:absolute; top:-4px; width:4px; height:16px; margin-left:-2px; border-radius:2px; background:var(--strong); box-shadow:0 0 0 2px var(--panel); }
.kq-rng .lb { display:flex; justify-content:space-between; font-size:11.5px; color:var(--muted); margin-top:4px; font-variant-numeric:tabular-nums; }
.kq-sig { display:flex; flex-wrap:wrap; gap:5px; align-items:center; margin:4px 0; font-size:12.5px; }
.kq-sig .h { font-weight:600; color:var(--strong); margin-right:4px; }
.kq-sig span.c { padding:1px 8px; border-radius:6px; border:1px dashed var(--line); color:var(--faint); font-size:11.5px; }
.kq-sig span.c.on.b { border-style:solid; color:#f0464b; border-color:color-mix(in srgb,#f0464b 50%,transparent); background:color-mix(in srgb,#f0464b 10%,transparent); }
.kq-sig span.c.on.t { border-style:solid; color:#16a35f; border-color:color-mix(in srgb,#16a35f 50%,transparent); background:color-mix(in srgb,#16a35f 10%,transparent); }
.kq-dcards { display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:12px; margin:6px 0 12px; }
.kq-dcard { background:var(--panel); border:1px solid color-mix(in srgb,var(--accent) 55%,var(--line)); border-radius:12px; overflow:hidden; box-shadow:var(--shadow); }
.kq-dcard .kq-wc { border:0; border-radius:0; box-shadow:none; }
.kq-dfoot { padding:8px 12px 10px; border-top:1px dashed var(--line); font-size:13px; }
.kq-dfoot svg { margin:2px 0 4px; }
.kq-wcs { display:grid; grid-template-columns:repeat(auto-fill,minmax(250px,1fr)); gap:10px; margin:6px 0 12px; }
.kq-wc { background:var(--panel); border:1px solid var(--line); border-radius:12px; padding:10px 12px; box-shadow:var(--shadow); display:block; text-decoration:none !important; color:inherit !important; }
.kq-wc:hover { border-color:var(--accent); }
.kq-wc .top { display:flex; justify-content:space-between; align-items:flex-start; gap:8px; }
.kq-wc .nm { font-weight:700; color:var(--strong); font-size:14.5px; } .kq-wc .cd { color:var(--accent); font-weight:600; margin-right:6px; font-variant-numeric:tabular-nums; }
.kq-wc .px { text-align:right; font-family:'Inter','Noto Sans TC',sans-serif; font-variant-numeric:tabular-nums; font-weight:700; font-size:17px; color:var(--strong); line-height:1.15; }
.kq-wc .px small { display:block; font-size:12px; font-weight:600; }
.kq-wc .row { display:grid; grid-template-columns:repeat(3,1fr); gap:4px 8px; font-size:11.5px; color:var(--muted); margin-top:6px; }
.kq-wc .row b { display:block; color:var(--text); font-size:12.5px; font-variant-numeric:tabular-nums; font-weight:600; }
.kq-wc .tg { margin-top:6px; display:flex; flex-wrap:wrap; gap:4px; }
.kq-wc .top .cd2 { float:right; color:var(--muted); font-variant-numeric:tabular-nums; font-weight:600; }
.kq-wc .pxrow { display:flex; justify-content:space-between; align-items:baseline; margin-top:2px; }
.kq-wc .pxrow .big { font-family:'Inter','Noto Sans TC',sans-serif; font-variant-numeric:tabular-nums; font-weight:800; font-size:24px; letter-spacing:-.5px; }
.kq-wc .pxrow .ch { font-weight:700; font-size:13px; text-align:right; }
.kq-wc .ch2 { margin:4px 0 2px; min-height:40px; }
.kq-wc .duo { display:grid; grid-template-columns:1fr 1fr; gap:8px; margin-top:6px; align-items:start; }
.kq-wc .duo .tr { display:flex; align-items:center; gap:6px; min-height:30px; }
.kq-wc .duo .lb { color:var(--muted); font-size:11.5px; margin-bottom:3px; }
.kq-wc .duo b { font-size:12.5px; }
.kq-wbox { display:inline-block; border:1.5px solid; border-radius:7px; padding:3px 8px; font-weight:700; font-size:12.5px; line-height:1.25; }
.kq-wbox.pill { border-radius:999px; }
.kq-wc .row i { font-style:normal; display:block; font-size:10.5px; color:var(--muted); }
.kq-vp { display:flex; flex-wrap:wrap; gap:6px 16px; font-size:12.5px; color:var(--muted); margin:2px 0 6px; }
.kq-vp b { color:var(--strong); font-variant-numeric:tabular-nums; }
.kq-bs { display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:8px; margin:4px 0 8px; }
.kq-bs .kq-kpi .v { font-size:22px; } .kq-bs .kq-kpi .v small { font-size:12px; font-weight:500; color:var(--muted); }

/* ================= v3.49.3 明亮雜誌風（覆蓋以上各層；顏色全走變數，深色模式同一套版面） =================
   紙感底、襯線大標＋粗墨線欄目、髮絲線分隔、方正卡片、編輯式表格、底線分頁；燈號用藍／琥珀／紫紅，紅綠只表示漲跌。 */
:root { --r-lg:6px; --r-md:5px; --r-sm:4px; --elev:none; --ease:cubic-bezier(.2,.7,.2,1);
  --serif:'Noto Serif TC','Songti TC','PMingLiU',serif; --sans:'Inter','Noto Sans TC','PingFang TC','Microsoft JhengHei',sans-serif; }
[data-testid="stAppViewContainer"] { background-color:var(--bg) !important; background-image:none !important; }
[data-testid="stHeader"] { background:color-mix(in srgb, var(--bg) 94%, transparent) !important; border-bottom:1px solid var(--line) !important; }
.block-container { max-width:1380px; padding-left:3rem; padding-right:3rem; }
.stMarkdown p, .stMarkdown li { line-height:1.8; }
[data-testid="stMarkdownContainer"] h1, [data-testid="stMarkdownContainer"] h2, [data-testid="stMarkdownContainer"] h3,
[data-testid="stHeading"] h1, [data-testid="stHeading"] h2, [data-testid="stHeading"] h3 {
  font-family:var(--serif) !important; font-weight:900 !important; color:var(--ink) !important; letter-spacing:.03em; }
::selection { background:color-mix(in srgb, var(--accent) 28%, transparent); }
a { text-underline-offset:3px; }
/* 欄目標題：上方粗墨線、襯線大標、副標並列（雜誌欄目） */
.kq-h { margin:42px 0 18px !important; padding:13px 0 0 !important; border-top:2px solid var(--ink) !important; border-bottom:0 !important;
  gap:4px 18px !important; align-items:baseline !important; }
.kq-h .t { font-family:var(--serif) !important; font-size:27px !important; font-weight:900 !important; letter-spacing:.035em !important;
  line-height:1.25 !important; padding:0 !important; color:var(--ink) !important; }
.kq-h .t::before { display:none !important; }
.kq-h .s { font-size:13px; color:var(--muted); letter-spacing:.02em; line-height:1.6; }
/* 刊頭：報頭字、上粗下細雙線，坐在紙上（不再是深色膠囊） */
.kq-top { background:transparent !important; border:0 !important; border-top:3px solid var(--ink) !important; border-bottom:1px solid var(--ink) !important;
  border-radius:0 !important; box-shadow:none !important; padding:12px 2px 11px !important; margin-bottom:14px !important; gap:6px 22px !important; }
.kq-top .kq-brand { font-family:var(--serif) !important; color:var(--ink) !important; letter-spacing:.3em !important; font-size:23px !important; font-weight:900 !important; }
.kq-top .kq-brand small { font-family:var(--sans); letter-spacing:.18em !important; color:var(--accent) !important; font-size:11.5px !important; font-weight:600; }
.kq-top .kq-item { color:var(--muted) !important; } .kq-top .kq-item b { color:var(--strong) !important; }
.kq-top .kq-sub { color:var(--faint) !important; } .kq-top .kq-sep { background:var(--line) !important; }
.kq-top .kq-light { color:inherit; }
.kq-bar:not(.kq-top) { background:var(--panel2); border:1px solid var(--line); border-radius:var(--r-md); box-shadow:none; }
.kq-src { display:inline-flex; align-items:center; gap:6px; padding:2px 10px; border-radius:999px; font-size:11.5px; font-weight:600; letter-spacing:.04em;
  border:1px solid currentColor; white-space:nowrap; }
.kq-src.ok { color:var(--ok); } .kq-src.prev { color:var(--warn); } .kq-src.off { color:var(--off); }
/* 卡片：方正、髮絲框、無陰影；滑過只加深框線 */
.kq-panel, .kq-box, .kq-card, .kq-kpi, .kq-tile, .kq-step, .kq-hero, .kq-rcard, .kq-pcard, .kq-mcard, .kq-vcard, .kq-dcard, .kq-hcard, .kq-xtile, .kq-tc, .kq-ftile, .kq-chk {
  border-radius:var(--r-md) !important; box-shadow:none !important; border:1px solid var(--line) !important; }
.kq-panel, .kq-box, .kq-card, .kq-kpi, .kq-tile, .kq-step, .kq-hero, .kq-pcard, .kq-mcard, .kq-vcard, .kq-dcard, .kq-hcard, .kq-xtile, .kq-tc { background:var(--panel) !important; }
.kq-rcard { background:var(--panel) !important; transition:border-color .15s var(--ease) !important; }
.kq-rcard:hover, .kq-pcard:hover, .kq-card:hover, .kq-hcard:hover { transform:none !important; box-shadow:none !important; border-color:color-mix(in srgb, var(--ink) 45%, var(--line)) !important; }
.kq-rcard::before, .kq-kpi::before { height:2px !important; opacity:1 !important; }
.kq-panel { padding:16px 18px !important; }
.kq-panel h4, .kq-box h5 { font-family:var(--serif) !important; color:var(--ink) !important; font-weight:900 !important; letter-spacing:.04em !important; font-size:16px !important; }
.kq-panel h4::before { display:none !important; }
.kq-hero .ttl b { font-family:var(--serif); font-weight:900; color:var(--ink); }
/* 數字：等寬、大而沉穩；標籤：小字、字距加寬（雜誌數據頁） */
.kq-card .l, .kq-kpi .l, .kq-tile .l, .kq-vcard .l { font-size:11.5px !important; letter-spacing:.14em !important; color:var(--muted) !important; font-weight:600 !important; }
.kq-card .v, .kq-kpi .v { font-family:var(--sans) !important; font-weight:700 !important; letter-spacing:-.02em !important; color:var(--ink); }
.kq-card .s, .kq-kpi .s, .kq-tile .s { color:var(--muted) !important; }
/* 結論句：像引言（左側金線、襯線） */
.kq-verdict { background:transparent !important; border:0 !important; border-left:3px solid var(--accent) !important; border-radius:0 !important; box-shadow:none !important;
  font-family:var(--serif); font-size:16px !important; line-height:1.85 !important; color:var(--ink); padding:4px 0 4px 18px !important; margin:10px 0 18px !important; }
/* 表格：上粗墨線、表頭細墨線、髮絲列線（編輯式） */
.kq-wrap { border:0 !important; border-top:2px solid var(--ink) !important; border-bottom:1px solid var(--ink) !important; border-radius:0 !important;
  background:transparent !important; box-shadow:none !important; }
table.kq th { background:var(--bg) !important; color:var(--muted) !important; font-size:11.5px !important; letter-spacing:.12em !important; font-weight:700 !important;
  border-bottom:1px solid var(--ink) !important; padding:10px 12px !important; }
table.kq td { padding:11px 12px !important; border-bottom:1px solid var(--line2) !important; background:transparent; }
table.kq tbody tr:nth-child(even) td { background:color-mix(in srgb, var(--ink) 2.4%, transparent) !important; }
table.kq tr:hover td { background:var(--hover) !important; }
table.kq td .cd, .kq-cd { color:var(--accent2) !important; }
/* 分頁：底線式（選中＝墨色粗底線），分段按鈕與彈出選單方正 */
[data-testid="stTabs"] [data-baseweb="tab-list"] { gap:4px !important; border-bottom:1px solid var(--line) !important; padding-bottom:0 !important; }
[data-testid="stTabs"] button[role="tab"] { border:0 !important; border-bottom:2px solid transparent !important; border-radius:0 !important; background:transparent !important;
  box-shadow:none !important; padding:9px 14px !important; margin-bottom:-1px; }
[data-testid="stTabs"] button[role="tab"] p { color:var(--muted) !important; font-weight:600 !important; letter-spacing:.03em; }
[data-testid="stTabs"] button[aria-selected="true"] { border-bottom-color:var(--ink) !important; background:transparent !important; }
[data-testid="stTabs"] button[aria-selected="true"] p { color:var(--ink) !important; font-weight:800 !important; }
[data-testid="stTabs"] [data-baseweb="tab-highlight"], [data-testid="stTabs"] [data-baseweb="tab-border"] { display:none !important; }
[data-testid="stPopover"] button { border-radius:var(--r-md) !important; }
[data-testid="stExpander"] details { border-radius:var(--r-md) !important; box-shadow:none !important; background:var(--panel) !important; border-color:var(--line) !important; }
[data-testid="stExpander"] summary p { font-weight:700; letter-spacing:.02em; }
[data-testid="stAlert"] { border-radius:var(--r-md) !important; }
.stButton button, [data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-primary"] { border-radius:var(--r-md) !important; }
/* 圖表：坐在紙上，只留髮絲框 */
[data-testid="stPlotlyChart"] { border:1px solid var(--line) !important; border-radius:var(--r-md) !important; background:var(--panel) !important; box-shadow:none !important; padding:10px 8px 4px !important; }
/* 燈號（與漲跌色分開） */
.kq-dot { background:var(--off) !important; box-shadow:none !important; }
.kq-dot.green { background:var(--ok) !important; box-shadow:0 0 0 3px color-mix(in srgb, var(--ok) 18%, transparent) !important; }
.kq-dot.amber { background:var(--warn) !important; box-shadow:0 0 0 3px color-mix(in srgb, var(--warn) 18%, transparent) !important; }
.kq-dot.red { background:var(--bad) !important; box-shadow:0 0 0 3px color-mix(in srgb, var(--bad) 18%, transparent) !important; }
.kq-light i { box-shadow:0 0 0 3px color-mix(in srgb, currentColor 18%, transparent) !important; }
/* 駕駛艙卡、快訊列、開盤報封面與報紙：同一套方正圓角、不浮起 */
.kq-ck { border-radius:var(--r-md) !important; } .kq-ck:hover { transform:none !important; border-color:color-mix(in srgb, var(--ink) 45%, var(--line)) !important; }
.kq-ck .v { font-family:var(--sans); letter-spacing:-.02em; color:var(--ink) !important; }
.kq-flash { border-radius:var(--r-md) !important; } .kq-flash:hover { transform:none !important; box-shadow:none !important; }
.kp-teaser, .kp { border-radius:6px !important; box-shadow:none !important; }
.kp-teaser:hover { transform:none !important; box-shadow:none !important; border-color:#1b2433 !important; }
.kq-warn, .kq-alert, .kq-act .col, .kq-box, .kq-fgrid > div, .kq-band { border-radius:var(--r-md) !important; }
.kq-act .col { box-shadow:none !important; }
/* Streamlit 對 markdown 表格預設加直線：編輯式表格只留橫線 */
table.kq th, table.kq td { border-left:0 !important; border-right:0 !important; border-top:0 !important; }
table.kq { border:0 !important; }
a.kq-schip { white-space:nowrap; border-radius:var(--r-sm) !important; }
/* 標籤與徽章：細框、低彩度 */
.kq-tag { border-radius:3px !important; letter-spacing:.03em; }
.kq-chip { border-radius:3px; }
hr { border-color:var(--line) !important; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color:var(--muted) !important; letter-spacing:.01em; }
@media (max-width: 760px) { .block-container { padding-left:1rem; padding-right:1rem; }
  .kq-h { margin:30px 0 12px !important; } .kq-h .t { font-size:21px !important; } .kq-top .kq-brand { font-size:19px !important; } }
</style>
"""


def esc(x) -> str:
    return html.escape("" if x is None else str(x))


def ok(x) -> bool:
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def price(x, etf: bool = False) -> str:
    """股價顯示：先對齊到最接近的有效升降單位（避免出現 31.83、103.8 這類不能下單的價格），再依級距決定小數位。
    股票：<50 兩位（0.01／0.05）、50–500 一位（0.1／0.5）、≥500 整數（1／5）；ETF 一律兩位（0.01／0.05）。"""
    if not ok(x):
        return "–"
    from .ta import round_tick
    x = float(x)
    if x > 0:
        x = round_tick(x, "near", etf)
    d = 2 if etf or x < 50 else (1 if x < 500 else 0)
    return f"{x:,.{d}f}"


def num(x, d=2) -> str:
    return f"{float(x):,.{d}f}" if ok(x) else "–"


def color_of(x) -> str:
    return FLAT if not ok(x) or float(x) == 0 else (UP if float(x) > 0 else DOWN)


def pts_of(x, px=None, prev=None):
    """漲跌點：有昨收就用 現價−昨收，否則由 現價 與 漲跌幅 反推（px − px/(1+x)）。"""
    if not ok(px) or not ok(x):
        return None
    px, x = float(px), float(x)
    if ok(prev) and float(prev) > 0:
        return px - float(prev)
    return px - px / (1 + x) if x > -1 else None


def pts_fmt(p, px=None, digits=None, etf: bool = False, sign: bool = False) -> str:
    """漲跌點的小數位：指數依 digits；股票依股價級距（<50 兩位、50–500 一位、≥500 整數；ETF 兩位）。"""
    if not ok(p):
        return "–"
    p = float(p)
    if digits is None:
        lvl = abs(float(px)) if ok(px) else abs(p) * 50
        digits = 2 if etf or lvl < 50 else (1 if lvl < 500 else 0)
    s = f"{abs(p):,.{digits}f}"
    return (("+" if p > 0 else "−" if p < 0 else "") + s) if sign else s


def chg(x, d=2, *, px=None, prev=None, digits=None, etf: bool = False) -> str:
    """漲跌幅：紅漲綠跌。v3.30 給 px（現價）或 prev（昨收）時同時顯示漲跌點：▲15 (1.01%)。"""
    if not ok(x):
        return "<span>–</span>"
    x = float(x)
    arrow = "▲" if x > 0 else ("▼" if x < 0 else "")
    p = pts_of(x, px, prev)
    if p is not None and ok(p):
        return (f"<span class='kq-chg' style='color:{color_of(x)}'>{arrow}{pts_fmt(p, px, digits, etf)}"
                f"<span class='kq-pc'> ({abs(x)*100:.{d}f}%)</span></span>")
    return f"<span style='color:{color_of(x)}'>{arrow}{abs(x)*100:.{d}f}%</span>"


def quote(px, x, *, digits=None, d: int = 2, etf: bool = False, prev=None) -> str:
    """v3.38 統一列法：<b>價格</b> ▲漲跌點 (漲跌幅%)。價格小數位：指數／期貨依 digits，其他依股價級距。"""
    if not ok(px):
        return chg(x, d)
    pv = float(px)
    dg = digits if digits is not None else (0 if pv >= 10000 else 1 if pv >= 500 else 2)
    return f"<b class='kq-mono'>{pv:,.{dg}f}</b> {chg(x, d, px=pv, prev=prev, digits=digits, etf=etf)}"


def pct(x, d=1, sign=True, color=False) -> str:
    if not ok(x):
        return "–"
    x = float(x)
    s = f"{x*100:+.{d}f}%" if sign else f"{x*100:.{d}f}%"
    if color:
        return f"<span style='color:{color_of(x)}'>{s}</span>"
    return s


def lots_fmt(x) -> str:
    if not ok(x):
        return "–"
    x = float(x)
    return f"<span style='color:{color_of(x)}'>{x:+,.0f}</span>"


def tag(t, kind="") -> str:
    return f"<span class='kq-tag {kind}'>{esc(t)}</span>"


def badge(text, color) -> str:
    return f"<span class='kq-badge' style='background:{color}'>{esc(text)}</span>"


def tone_badge(tone: str) -> str:
    col = {"偏多": "#b4232a", "偏空": "#167a4b", "中性": "#475569"}.get(tone, "#475569")
    return badge(tone, col)


def cards(items, raw: bool = False) -> str:
    """items: [(label, value_html, sub_html), ...]；raw=True 時 label 可含 HTML（儀表板燈號）。"""
    out = ["<div class='kq-cards'>"]
    for lab, val, sub in items:
        out.append(f"<div class='kq-card'><div class='l'>{lab if raw else esc(lab)}</div><div class='v'>{val}</div>"
                   f"<div class='s'>{sub or ''}</div></div>")
    out.append("</div>")
    return "".join(out)


def table(headers, rows, left=()) -> str:
    """headers: list[str]; rows: list[list[html]]; left: indices of left-aligned columns."""
    th = "".join(f"<th class='{'l' if i in left else ''}'>{esc(h)}</th>" for i, h in enumerate(headers))
    body = []
    for r in rows:
        body.append("<tr>" + "".join(f"<td class='{'l' if i in left else ''}'>{c}</td>" for i, c in enumerate(r)) + "</tr>")
    return f"<div class='kq-wrap'><table class='kq'><thead><tr>{th}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def panel(title, body_html) -> str:
    return f"<div class='kq-panel'><h4>{esc(title)}</h4>{body_html}</div>"


def bullets(lines) -> str:
    return "<ul>" + "".join(f"<li>{x}</li>" for x in lines) + "</ul>"


def kv(rows) -> str:
    """rows: [(label, value_html), ...] → 左標籤右數值的清單。"""
    return "".join(f"<div class='kq-kv'><span class='kq-muted'>{esc(a)}</span><span class='kq-mono'>{b}</span></div>" for a, b in rows)


EVIDENCE = {"tested": ("已回測", "#15803d"), "ref": ("僅供參考・未回測", "#64748b"), "observe": ("前瞻觀察中", "#a16207")}


def evidence(kind: str) -> str:
    """v3.15 證據等級徽章（第三份評審）：tested＝已回測的核心訊號；ref＝僅供參考、未經回測；observe＝前瞻觀察中。"""
    lab, col = EVIDENCE.get(kind, EVIDENCE["ref"])
    return (f"<span class='kq-ev' style='display:inline-block;border:1px solid {col};color:{col};border-radius:4px;"
            f"padding:0 4px;font-size:10.5px;line-height:1.5;margin-left:4px;vertical-align:middle;font-weight:500'>{lab}</span>")


def section(title, sub="") -> str:
    return f"<div class='kq-h'><span class='t'>{esc(title)}</span><span class='s'>{sub}</span></div>"


def resp(desktop_html: str, mobile_html: str) -> str:
    """寬螢幕顯示 desktop_html、手機顯示 mobile_html（純 CSS 切換）。"""
    return f"<div class='kq-desk'>{desktop_html}</div><div class='kq-mob'>{mobile_html}</div>"


def spark(vals, w: int = 92, h: int = 26, color: str | None = None, fill: bool = True, fluid: bool = False) -> str:
    """迷你走勢圖（SVG）；顏色依期間漲跌自動紅／綠。"""
    v = np.asarray([x for x in (vals if vals is not None else []) if ok(x)], float)
    if len(v) < 2:
        return ""
    lo, hi = float(v.min()), float(v.max())
    rng = hi - lo or abs(hi) * 0.01 or 1.0
    xs = np.linspace(1, w - 1, len(v))
    ys = h - 2 - (v - lo) / rng * (h - 4)
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
    c = color or (UP if v[-1] >= v[0] else DOWN)
    area = (f"<polygon points='1,{h - 1} {pts} {w - 1},{h - 1}' fill='{c}' fill-opacity='.12'/>" if fill else "")
    if fluid:
        w2 = 300
        xs = np.linspace(1, w2 - 1, len(v))
        pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, ys))
        area = (f"<polygon points='1,{h - 1} {pts} {w2 - 1},{h - 1}' fill='{c}' fill-opacity='.12'/>" if fill else "")
        return (f"<svg width='100%' height='{h + 8}' viewBox='0 0 {w2} {h}' preserveAspectRatio='none'>{area}"
                f"<polyline points='{pts}' fill='none' stroke='{c}' stroke-width='1.6' vector-effect='non-scaling-stroke'/></svg>")
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='vertical-align:middle'>{area}"
            f"<polyline points='{pts}' fill='none' stroke='{c}' stroke-width='1.6' stroke-linejoin='round'/>"
            f"<circle cx='{xs[-1]:.1f}' cy='{ys[-1]:.1f}' r='2' fill='{c}'/></svg>")


def steps(vals, nmax: int = 3, w: int = 150, h: int = 30) -> str:
    """v3.13 環境判定卡的小階梯線：縱軸固定 0～nmax（站上幾條均線），中線＝拉扯；最後一點紅＝偏多、綠＝偏空。"""
    v = [float(x) for x in (vals if vals is not None else []) if ok(x)]
    if len(v) < 2:
        return ""
    n = len(v)
    xs = np.linspace(2, w - 6, n)
    y = lambda k: h - 3 - k / max(nmax, 1) * (h - 6)          # noqa: E731
    pts = [f"{xs[0]:.1f},{y(v[0]):.1f}"]
    for i in range(1, n):
        pts += [f"{xs[i]:.1f},{y(v[i - 1]):.1f}", f"{xs[i]:.1f},{y(v[i]):.1f}"]
    c = UP if v[-1] >= nmax / 2 + 0.01 else DOWN
    mid = y(nmax / 2)
    return (f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='vertical-align:middle'>"
            f"<line x1='2' x2='{w - 6}' y1='{mid:.1f}' y2='{mid:.1f}' stroke='{FLAT}' stroke-dasharray='3 3' stroke-width='1'/>"
            f"<polyline points='{' '.join(pts)}' fill='none' stroke='{c}' stroke-width='1.6'/>"
            f"<circle cx='{xs[-1]:.1f}' cy='{y(v[-1]):.1f}' r='2.6' fill='{c}'/></svg>")


_CHART_IDS = itertools.count(1)


def base_chart(xf, vals, base, *, h: int = 64, fluid: bool = True, w: int = 300, sym: bool = True,
               min_amp: float = 0.004, ticks=(), labels: dict | None = None, dot: bool = True) -> str:
    """v2.1.1 有「參考線」的迷你走勢圖（SVG＋HTML 標籤）：
    參考線（分時＝平盤／昨收；多日＝期初價）以虛線標出，線在上方為紅、下方為綠，並以漸層填色到參考線。
    sym=True：以參考線為中心上下對稱（分時，一眼看出漲跌幅）；False：依高低點自動縮放（多日）。
    xf：每一點的水平位置 0～1（分時用交易時段位置，盤中未走完的部分留白）。"""
    v = np.asarray(vals if vals is not None else [], float)
    xf = np.asarray(xf if xf is not None else [], float)
    if len(xf) != len(v):
        xf = np.linspace(0, 1, len(v))
    m = np.isfinite(v) & np.isfinite(xf)
    v, xf = v[m], xf[m]
    if len(v) < 2 or not ok(base) or float(base) <= 0:
        return ""
    base = float(base)
    W = 300 if fluid else int(w)
    if sym:
        amp = max(float(np.abs(v - base).max()), base * min_amp) * 1.12
        lo, hi = base - amp, base + amp
    else:
        lo, hi = min(float(v.min()), base), max(float(v.max()), base)
        sp = (hi - lo) or base * 0.01
        lo, hi = lo - sp * 0.08, hi + sp * 0.08
    pt = pb = (11.0 if labels else 3.0)            # 有標籤時上下留白給文字，線不會壓到「高／低」

    def Y(x):
        return pt + (hi - x) / (hi - lo) * (h - pt - pb)
    xs, ys, by = 1 + xf * (W - 2), Y(v), float(Y(base))
    line = "M" + " L".join(f"{a:.1f},{b:.1f}" for a, b in zip(xs, ys))
    area = line + f" L{xs[-1]:.1f},{by:.1f} L{xs[0]:.1f},{by:.1f} Z"
    i = next(_CHART_IDS)
    nse = "vector-effect='non-scaling-stroke'"
    grid = "".join(f"<line x1='{1 + f * (W - 2):.1f}' x2='{1 + f * (W - 2):.1f}' y1='0' y2='{h}' style='stroke:var(--line)' "
                   f"stroke-width='1' {nse}/>" for f in ticks)
    svg = (f"<svg width='{'100%' if fluid else W}' height='{h}' viewBox='0 0 {W} {h}' preserveAspectRatio='none'>"
           f"<defs><clipPath id='kcu{i}'><rect x='0' y='0' width='{W}' height='{by:.2f}'/></clipPath>"
           f"<clipPath id='kcd{i}'><rect x='0' y='{by:.2f}' width='{W}' height='{max(h - by, 0):.2f}'/></clipPath>"
           f"<linearGradient id='kgu{i}' gradientUnits='userSpaceOnUse' x1='0' y1='{pt}' x2='0' y2='{by:.2f}'>"
           f"<stop offset='0' stop-color='{UP}' stop-opacity='.34'/><stop offset='1' stop-color='{UP}' stop-opacity='.04'/></linearGradient>"
           f"<linearGradient id='kgd{i}' gradientUnits='userSpaceOnUse' x1='0' y1='{by:.2f}' x2='0' y2='{h - pb}'>"
           f"<stop offset='0' stop-color='{DOWN}' stop-opacity='.04'/><stop offset='1' stop-color='{DOWN}' stop-opacity='.34'/></linearGradient>"
           f"</defs>{grid}"
           f"<path d='{area}' fill='url(#kgu{i})' clip-path='url(#kcu{i})'/>"
           f"<path d='{area}' fill='url(#kgd{i})' clip-path='url(#kcd{i})'/>"
           f"<line x1='0' x2='{W}' y1='{by:.2f}' y2='{by:.2f}' style='stroke:var(--muted)' stroke-width='1' "
           f"stroke-dasharray='4 3' opacity='.8' {nse}/>"
           f"<path d='{line}' fill='none' stroke='{UP}' stroke-width='1.5' stroke-linejoin='round' clip-path='url(#kcu{i})' {nse}/>"
           f"<path d='{line}' fill='none' stroke='{DOWN}' stroke-width='1.5' stroke-linejoin='round' clip-path='url(#kcd{i})' {nse}/>"
           "</svg>")
    c = UP if v[-1] > base else (DOWN if v[-1] < base else FLAT)
    out = [f"<div class='kq-ch' style='height:{h}px;width:{'100%' if fluid else f'{W}px'}'>", svg]
    if dot:
        out.append(f"<i class='dt' style='left:{xs[-1] / W * 100:.2f}%;top:{ys[-1] / h * 100:.2f}%;background:{c}'></i>")
    for k, txt in (labels or {}).items():
        if not txt:
            continue
        if k == "base":
            out.append(f"<span class='lb bs' style='top:{by / h * 100:.1f}%'>{txt}</span>")
        else:
            out.append(f"<span class='lb {k}'>{txt}</span>")
    out.append("</div>")
    return "".join(out)


def session_ticks(d) -> list:
    """分時圖的整點格線位置（0～1）。"""
    s, e = d["start"], d["end"]
    span = (e - s).total_seconds()
    if span <= 0 or span > 26 * 3600:
        return []
    step = 3600 if span <= 8 * 3600 else 4 * 3600
    t = s.ceil("h")
    out = []
    while t < e:
        f = (t - s).total_seconds() / span
        if 0.02 < f < 0.98:
            out.append(f)
        t += pd.Timedelta(seconds=step)
    return out


def intraday_mini(d, *, h: int = 64, fluid: bool = True, w: int = 300, labels: bool = True, digits=None,
                  title: str = "") -> str:
    """分時迷你圖：平盤虛線、紅漲綠跌，盤中未走完的時段留白。d：kosto.intraday 的資料。"""
    if not d or len(d.get("v", [])) < 2:
        return ""
    from . import intraday as ID
    x, y = ID.thin(ID.frac(d), np.asarray(d["v"], float), 180 if fluid else 90)
    fmt = (lambda z: num(z, digits)) if digits is not None else price
    lab = None
    if labels:
        lab = {"tl": title, "tr": f"高 <b>{fmt(d['high'])}</b>", "br": f"低 <b>{fmt(d['low'])}</b>",
               "bl": f"<i class='bsw'></i>平盤 {fmt(d['prev'])}"}
    return base_chart(x, y, d["prev"], h=h, fluid=fluid, w=w, sym=True, min_amp=0.003, ticks=session_ticks(d), labels=lab)


def trend_mini(vals, *, h: int = 64, fluid: bool = True, w: int = 300, labels: bool = True, period: str = "",
               digits=None) -> str:
    """多日迷你圖：以期初價為參考虛線（高於期初＝紅、低於＝綠），依高低點自動縮放。"""
    v = np.asarray([x for x in (vals if vals is not None else []) if ok(x)], float)
    if len(v) < 3:
        return ""
    fmt = (lambda z: num(z, digits)) if digits is not None else price
    r = v[-1] / v[0] - 1
    lab = None
    if labels:
        lab = {"tl": f"{period} <b style='color:{color_of(r)}'>{r * 100:+.1f}%</b>", "tr": f"高 <b>{fmt(v.max())}</b>",
               "br": f"低 <b>{fmt(v.min())}</b>", "bl": f"<i class='bsw'></i>期初 {fmt(v[0])}"}
    return base_chart(np.linspace(0, 1, len(v)), v, v[0], h=h, fluid=fluid, w=w, sym=False, labels=lab)


def ladder(px, low, high, chase, alert, compact: bool = False) -> str:
    """價位尺：警戒價 ─ 買進區(藍) ─ 追價區(金) ─ 追價上限，白線＝現價／收盤。"""
    if not all(ok(x) for x in (low, high, chase, alert)):
        return "–"
    lo_end = float(alert) * 0.985
    hi_end = float(chase) * 1.015
    span = max(hi_end - lo_end, 1e-9)

    def pos(x):
        return float(np.clip((float(x) - lo_end) / span * 100, 0, 100))
    zones = (f"<div class='z' style='left:0;width:{pos(alert):.1f}%;background:var(--zone_alert);border-radius:6px 0 0 6px'></div>"
             f"<div class='z' style='left:{pos(low):.1f}%;width:{pos(high) - pos(low):.1f}%;background:var(--zone_buy)'></div>"
             f"<div class='z' style='left:{pos(high):.1f}%;width:{pos(chase) - pos(high):.1f}%;background:var(--zone_chase)'></div>")
    mark = f"<div class='m' style='left:{pos(px):.1f}%'></div>" if ok(px) else ""
    if compact:
        lab = (f"<div class='lb'><span>警 <b>{price(alert)}</b></span><span>買 <b>{price(low)}–{price(high)}</b></span>"
               f"<span>追≤ <b>{price(chase)}</b></span></div>")
    else:
        lab = (f"<div class='lb'><span>警戒 <b>{price(alert)}</b></span><span>買進區 <b>{price(low)}～{price(high)}</b></span>"
               f"<span>追價上限 <b>{price(chase)}</b></span></div>")
    return f"<div class='kq-lad'><div class='tr'>{zones}{mark}</div>{lab}</div>"


def mcard(head_left: str, head_right: str, middle: str = "", foot: str = "") -> str:
    return (f"<div class='kq-mcard'><div class='hd'><div>{head_left}</div><div class='px'>{head_right}</div></div>"
            + (f"<div class='mid'>{middle}</div>" if middle else "") + (f"<div class='ft'>{foot}</div>" if foot else "") + "</div>")


def tile(label: str, value: str, change=None, sub: str = "", sparkline: str = "", note: str = "", px=None,
         digits=None) -> str:
    """指標小卡。v3.30 給 px（現價）時，標題列同時顯示漲跌點與漲跌幅。"""
    ch = ""
    if ok(change):
        p = pts_of(change, px)
        pt = f"{pts_fmt(p, px, digits)} " if p is not None else ""
        ch = (f"<span class='c' style='color:{color_of(change)}'>{('▲' if change > 0 else '▼' if change < 0 else '')}"
              f"{pt}{'(' if pt else ''}{abs(change)*100:.2f}%{')' if pt else ''}</span>")
    return (f"<div class='kq-tile'><div class='l'><span>{esc(label)}</span>{ch}</div><div class='v'>{value}</div>"
            f"<div class='s'>{sub}</div>{sparkline}{note}</div>")


STATUS = {"green": "var(--ok)", "amber": "var(--warn)", "yellow": "var(--warn)", "red": "var(--bad)"}   # v3.49.3 燈號色（與紅漲綠跌分開）


def status_color(level: str) -> str:
    """燈號顏色：正常＝藍、留意＝琥珀、停止／錯誤＝紫紅、未開始＝灰。紅綠只留給漲跌（同儕審查建議）。"""
    return STATUS.get(level, "var(--off)")


def status_hex(level: str, dark: bool = False) -> str:
    """同 status_color，但回傳實際色碼（給 SVG 屬性、Plotly 用）。"""
    v = PALETTE[bool(dark)]
    return {"green": v["ok"], "amber": v["warn"], "yellow": v["warn"], "red": v["bad"]}.get(level, v["off"])


def light(level: str, text: str) -> str:
    c = status_color(level)
    return f"<span class='kq-light kq-lv-{esc(level)}' style='color:{c}'><i style='background:{c}'></i>{esc(text)}</span>"


def schip(code: str, name: str, extra: str = "", href: str | None = None) -> str:
    """可點的股票籤（代號＋名稱＋小字），預設連到個股診斷。"""
    href = href or f"./stock?s={esc(code)}"
    return (f"<a class='kq-schip' href='{href}' target='_self'><b>{esc(code)}</b>{esc(name)}"
            + (f"<small>{esc(extra)}</small>" if extra else "") + "</a>")


def action_board(title: str, note: str, cols) -> str:
    """今日行動看板：cols＝[(標題, 顏色, [股票籤 html…], 空白時文字)]。"""
    out = [f"<div class='kq-act'><div class='title'>{esc(title)}<small>{note}</small></div>"]
    for head, color, chips, empty in cols:
        body = f"<div class='kq-chips'>{''.join(chips)}</div>" if chips else f"<div class='empty'>{esc(empty)}</div>"
        out.append(f"<div class='col' style='border-top:3px solid {color}'><div class='hd'><span class='dot' style='background:{color}'></span>"
                   f"{esc(head)}<span class='n'>{len(chips)} 檔</span></div>{body}</div>")
    out.append("</div>")
    return "".join(out)


# ---------------------------------------------------------------------------------------------- v3.31 儀表板元件
def gauge(frac: float, big: str, label: str = "", color: str = "#4e9cf5", w: int = 150) -> str:
    """半圓儀表：frac 0～1（超出就夾住）；中間大字 big、下方 label。"""
    f = float(np.clip(frac if ok(frac) else 0.0, 0, 1))
    r, cx, cy = 60, 75, 72
    import math
    a = math.pi * (1 - f)
    x, y = cx + r * math.cos(a), cy - r * math.sin(a)
    large = 0
    arc = f"M {cx - r} {cy} A {r} {r} 0 {large} 1 {x:.2f} {y:.2f}" if f > 0.001 else ""
    return (f"<div class='kq-gauge'><svg width='{w}' height='{int(w * 0.6)}' viewBox='0 0 150 86'>"
            f"<path d='M {cx - r} {cy} A {r} {r} 0 0 1 {cx + r} {cy}' fill='none' stroke='var(--track)' stroke-width='12' stroke-linecap='round'/>"
            + (f"<path d='{arc}' fill='none' style='stroke:{color}' stroke-width='12' stroke-linecap='round'/>" if arc else "")   # v3.49.3 用 style 才吃得到 CSS 變數
            + f"<text x='{cx}' y='{cy - 8}' text-anchor='middle' font-size='22' font-weight='800' fill='currentColor'>{esc(big)}</text>"
            f"<text x='{cx}' y='{cy + 12}' text-anchor='middle' font-size='11' fill='currentColor' opacity='.65'>{esc(label)}</text></svg></div>")


def kpi(label: str, big: str, sub: str = "", color: str = "", right: str = "") -> str:
    """大數字 KPI 小卡（上緣色條）；big／sub／right 可含 HTML。"""
    st_ = f" style='--kc:{color}'" if color else ""
    return f"<div class='kq-kpi'{st_}><div class='l'><span>{esc(label)}</span><span>{right}</span></div><div class='v'>{big}</div><div class='s'>{sub}</div></div>"


def meter(pos: float) -> str:
    """價位計：0＝便宜（拉回買點）… 0.5＝買進區中間 … 1＝偏高；白線＝現價位置。"""
    p = float(np.clip(pos if ok(pos) else 0.5, 0, 1)) * 100
    return f"<div class='kq-meter'><i style='left:{p:.1f}%'></i></div><div class='lb'><span>便宜</span><span>買進區</span><span>偏高</span></div>"


def diverging(rows, scale: float | None = None) -> str:
    """[(名稱 html, 數值)] → 正紅負綠的左右條（族群熱度、預期 vs 實際）。"""
    vals = [float(v) for _, v in rows if ok(v)]
    m = scale or (max(abs(v) for v in vals) if vals else 1.0) or 1.0
    out = ["<div class='kq-div'>"]
    for nm, v in rows:
        x = float(v) if ok(v) else 0.0
        w = min(abs(x) / m, 1) * 100
        neg = f"<i style='width:{w:.1f}%'></i>" if x < 0 else ""
        pos = f"<i style='width:{w:.1f}%'></i>" if x > 0 else ""
        out.append(f"<div class='r'><span class='n'>{nm}</span><span class='neg'>{neg}</span><span class='pos'>{pos}</span>"
                   f"<span class='v' style='color:{color_of(x)}'>{x * 100:+.1f}%</span></div>")
    out.append("</div>")
    return "".join(out)

