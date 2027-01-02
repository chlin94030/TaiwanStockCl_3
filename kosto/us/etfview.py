"""v3.58.0 美股 ETF 第一屏（docs/v3.58.0_protocol.md 第 9 節）：三檔 ETF 現在在哪、七個固定規則過去賺多少跌多少、有沒有通過。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from ..ui import esc

F = Path(__file__).resolve().parents[1] / "data" / "us_round8.json"
ZH = {"SPY": "美國前 500 大", "QQQ": "那斯達克 100", "SOXX": "費城半導體"}
SHORT = {"T.SPY": "SPY 均線", "T.QQQ": "QQQ 均線", "T.SOXX": "SOXX 均線", "M1": "三選一", "M2": "三選二", "FIX": "60／25／15", "VOL": "QQQ 壓波動", "SPY": "SPY", "QQQ": "QQQ", "SOXX": "SOXX"}


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads(F.read_text(encoding="utf-8")) if F.is_file() else {}


def pc(v: float, d: int = 0) -> str:
    return f"{100 * v:+.{d}f}%".replace("-", "−")


def trend(live: dict | None = None) -> str:
    """三檔 ETF：離 200 日均線多遠、近一年、離高點。live＝{代號: {above, r12, off_high}}，App 有更新的收盤就用它。"""
    R = data()
    t = {**(R.get("trend") or {}), **(live or {})}
    li = ""
    for k in ZH:
        x = t.get(k)
        if not x:
            continue
        v = max(-.25, min(.25, x["above"])) / .25 * 48
        li += (f"<li><header><b>{k}</b><span>{ZH[k]}</span></header><strong class='{'a' if x['above'] >= 0 else 'b'}'>{'在 200 日均線上' if x['above'] >= 0 else '在 200 日均線下'}</strong><i><s></s><u class='{'a' if v >= 0 else 'b'}' style='left:{50 + min(0, v):.0f}%;width:{max(2, abs(v)):.0f}%'></u></i>"
               f"<p>離均線 <b>{pc(x['above'])}</b>　近一年 <b>{pc(x['r12'])}</b>　離高點 <b>{pc(x['off_high'])}</b></p></li>")
    return f"<ol class='ue-t'>{li}</ol>" if li else ""


def plane(w: int = 620, h: int = 340, fs: float = 13) -> str:
    """每一個規則一個點：越上面賺越多、越左邊跌得越少。實心＝直接抱，空心＝照規則換。"""
    from ..lens import _place
    R = data()
    z = [(r["id"], 100 * r["cagr"], 100 * r["mdd"], r["ref"]) for r in R.get("rows") or []]
    if not z:
        return ""
    L, Rr, T, D = 40, 22, 14, 42
    y0, y1, x0, x1 = 8, 16, 20, 72
    X, Y = (lambda v: L + (v - x0) / (x1 - x0) * (w - L - Rr)), (lambda v: T + (y1 - v) / (y1 - y0) * (h - T - D))
    g = "".join(f"<path class='g' d='M{L} {Y(v):.1f}H{w - Rr}'/><text class='a' x='{L - 7}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v}%</text>" for v in range(y0, y1 + 1, 2))
    g += "".join(f"<text class='a' x='{X(v):.1f}' y='{h - D + 18}' text-anchor='middle'>−{v}%</text>" for v in range(20, 71, 10 if w > 400 else 20))
    p = [(X(d), Y(c), SHORT[k]) for k, c, d, _ in z]
    lab = _place(p, w, h - D + 6, fs, L + 2)
    o = "".join(f"<circle class='{'r' if ref else 'm'}' cx='{x:.1f}' cy='{y:.1f}' r='6.5'><title>{esc(s)}：每年 {c:.1f}%，最深跌 {d:.0f}%</title></circle>" for (x, y, s), (_, c, d, ref) in zip(p, z))
    o += "".join(f"<text class='n' x='{a:.1f}' y='{b:.1f}' text-anchor='{an}' style='font-size:{fs}px'>{esc(s)}</text>" for (_, _, s), (a, b, an) in zip(p, lab))
    return f"<svg class='lx-pl ue-p' viewBox='0 0 {w} {h}' role='img' aria-label='七個規則與三檔 ETF 的年化報酬和最大跌幅'>{g}{o}<text class='ax' x='{w - Rr}' y='{h - 6}' text-anchor='end'>最深跌多少 →</text><text class='ax' x='{L}' y='{h - 6}'>↑ 每年賺多少</text></svg>"


def block(live: dict | None = None) -> str:
    """第一屏：結論一句、三檔 ETF、位置圖；表格收起來。"""
    R = data()
    if not R:
        return ""
    by = {r["id"]: r for r in R["rows"]}
    rows = "".join(f"<tr class='{'ref' if r['ref'] else ''}'><th>{esc(r['name'])}</th><td>{100 * r['cagr']:.1f}%</td><td>−{100 * r['mdd']:.0f}%</td>"
                   + (f"<td>{100 * r['test']['ex']:+.1f}</td>" if r.get("test") else "<td>–</td>").replace("-", "−") + "".join(f"<td>{100 * r['per'][p]['ex']:+.1f}</td>".replace("-", "−") for p in ("p1", "p2", "p3"))
                   + f"<td>{'–' if r['ref'] else '通過' if r['pass'] else '未過'}</td></tr>" for r in sorted(R["rows"], key=lambda r: -r["cagr"]))
    tb = (f"<details class='ky-n'><summary>十列數字與判定</summary><div class='ue-x'><table><thead><tr><th>規則</th><th>年化</th><th>最深跌</th><th>比 SPY</th><th>04–13</th><th>14–21</th><th>22–26</th><th>判定</th></tr></thead><tbody>{rows}</tbody></table></div>"
          f"<p>{R['from'][:4]} 年起，含息、扣每邊 0.1% 成本，月底決定、隔天開盤換；沒有扣股息預扣稅與換匯。比 SPY 的單位是每年百分點；校正後 p≤0.05、三段都不輸、跌得不比 SPY 深 10 點以上、成本加倍仍贏，才算通過。</p></details>")
    return (f"<section class='ue'><div class='h'><b>{R['passed']}<small>／{R['of']} 個換股規則通過</small></b><p>直接抱 QQQ 每年 {100 * by['QQQ']['cagr']:.1f}%、最深跌 {100 * by['QQQ']['mdd']:.0f}%；均線規則跌得少，也賺得少。</p></div>{trend(live)}"
            f"<div class='pv-w'><div class='ue-l'>{plane(1120, 330)}</div><div class='ue-m'>{plane(700, 340)}</div></div><div class='pv-n'>{plane(340, 320, 12)}</div><p class='k'><i class='r'></i>直接抱<i class='m'></i>照規則換　資料到 {esc(R['asof'])}</p>{tb}</section>")


CSS = """
/* ================= v3.58.0 美股 ETF ================= */
.ue { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:16px 20px 12px; margin:6px 0 18px; } .stMarkdown .ue p { margin:0 !important; } .ue .h b { font-size:28px; font-weight:600; letter-spacing:-.02em; color:var(--strong); } .stMarkdown .ue .h small { font-size:14px !important; font-weight:500; letter-spacing:0; color:var(--muted); } .stMarkdown .ue .h p { font-size:13.5px !important; color:var(--text) !important; }
.stMarkdown ol.ue-t { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; width:100% !important; margin:14px 0 6px !important; padding:0 !important; } .ue-t > li { margin:0 !important; padding:11px 14px !important; border-radius:12px; background:var(--panel2); border:1px solid var(--line2); min-width:0; } .ue-t header b { font-size:16px; font-weight:600; color:var(--strong); } .ue-t header span { margin-left:8px; font-size:12px; color:var(--muted); } .ue-t strong { display:block; margin-top:3px; font-size:13.5px; font-weight:600; color:var(--accent); } .ue-t strong.b { color:var(--warn); } .ue-t i { position:relative; display:block; height:6px; margin:8px 0 7px; border-radius:3px; background:var(--track); } .ue-t s { position:absolute; left:50%; top:-3px; bottom:-3px; width:1.5px; background:var(--faint); } .ue-t u { position:absolute; top:0; bottom:0; border-radius:3px; background:var(--b); text-decoration:none; } .ue-t u.b { background:var(--warn); } .stMarkdown .ue-t p { font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; } .ue-t p b { font-weight:600; color:var(--text); font-variant-numeric:tabular-nums; }
.ue-p circle.r { fill:var(--b); } .ue-p circle.m { fill:var(--panel); stroke:var(--b); stroke-width:2; } .stMarkdown .ue p.k { display:flex; align-items:center; flex-wrap:wrap; gap:6px; font-size:12.5px !important; color:var(--muted) !important; } .ue .k i { width:11px; height:11px; border-radius:50%; border:2px solid var(--b); } .ue .k i.r { background:var(--b); } .ue .k i.m { margin-left:10px; }
.ue-x { overflow-x:auto; } .ue table { width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; } .ue th, .ue td { padding:6px 8px; border-top:1px solid var(--line2); text-align:right; white-space:nowrap; color:var(--text); } .ue th:first-child { text-align:left; font-weight:500; } .ue thead th { border-top:0; font-size:12px; font-weight:500; color:var(--muted); } .ue tr.ref th, .ue tr.ref td { font-weight:600; }
.ue-m { display:none; } @media (max-width:1100px) { .ue-l { display:none; } .ue-m { display:block; } }
@media (max-width:760px) { .ue { padding:14px 15px 11px; } .stMarkdown ol.ue-t { grid-template-columns:1fr; gap:8px; } }
"""
