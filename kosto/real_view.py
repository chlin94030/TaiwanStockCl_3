"""v3.58.0 真實歷史驗效的畫面（docs/v3.58.0_protocol.md；數字由 verification/real_pack.py 從實驗輸出整理，不手抄）。

三塊：設計段（2021–2026，看過的）每一條線比 0050 多多少、跌多深；沒看過的段（2016–2018，只打開一次）；使用者的觀察用真實歷史回答。
橫線是 90% 範圍，碰到 0 就是分不出來。這裡全是歷史重算，不是實績，也不能放行資金。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .ui import esc

F = Path(__file__).resolve().parent / "data" / "real358.json"
ZH = {"short": "短線", "mid": "中線", "long": "長線"}


@lru_cache(maxsize=1)
def data() -> dict:
    return json.loads(F.read_text(encoding="utf-8")) if F.is_file() else {}


def n1(v: float, d: int = 1) -> str:
    return f"{v:+.{d}f}".replace("-", "−")


def rows(xs: list[dict], unit: str = "點", d: int = 1) -> str:
    """一列一條線：名稱、點與 90% 範圍、年化、最深跌。xs＝[{name, tag, v, lo, hi, cagr, mdd, on}]，v／lo／hi 單位已經換好。"""
    xs = [x for x in xs if x.get("v") is not None]
    if not xs:
        return ""
    ends = [q for x in xs for q in (x.get("lo"), x.get("hi"), x["v"]) if q is not None]
    lo, hi = min(0.0, *ends), max(0.0, *ends)
    pad = (hi - lo) * .05 or 1.0
    lo, hi = lo - pad, hi + pad
    X = lambda v: 100 * (v - lo) / (hi - lo)                                                               # noqa: E731
    li = ""
    for x in xs:
        sure = x.get("lo") is not None and (x["lo"] > 0 or x["hi"] < 0)
        w = f"<q style='left:{X(x['lo']):.1f}%;width:{X(x['hi']) - X(x['lo']):.1f}%'></q>" if x.get("lo") is not None else ""
        tag, cg, md = f"<small>{esc(x['tag'])}</small>" if x.get("tag") else "", "" if x.get("cagr") is None else f"{x['cagr']:.0f}%", "" if x.get("mdd") is None else f"−{x['mdd']:.0f}%"
        li += (f"<li class='{'on ' if x.get('on') else ''}{'sure' if sure else ''}{' neg' if x['v'] < 0 else ''}'><b>{esc(x['name'])}{tag}</b>"
               f"<i><s style='left:{X(0):.1f}%'></s>{w}<u style='left:{X(x['v']):.1f}%'></u></i><strong>{n1(x['v'], d)}</strong>"
               f"<em>{cg}</em><em class='m'>{md}</em></li>")
    return f"<div class='rv-h'><span>名稱</span><span>比 0050，{esc(unit)}<small>橫線＝90% 範圍</small></span><span></span><span>年化</span><span>最深跌</span></div><ul class='rv'>{li}</ul>"


def head(R: dict) -> str:
    h = R["head"]
    bx = "".join(f"<li><b>{esc(a)}</b><span>{esc(b)}</span></li>" for a, b in h["facts"])
    return f"<section class='rv-t'><h4>{esc(h['title'])}</h4><p>{esc(h['sub'])}</p><ul>{bx}</ul></section>"


def block(R: dict, part: str, h: str) -> str:
    x = ((R.get(part) or {}).get("h") or {}).get(h) or {}
    if not x:
        return ""
    return f"<section class='rv-c'><h5>{esc(x['title'])}</h5>{rows(x['rows'], x.get('unit', '點'), x.get('d', 1))}<p class='nt'>{esc(x['note'])}</p></section>"


def grid(R: dict, h: str) -> str:
    """逐年：藍底＝那年贏 0050，黃底＝輸。深淺是差多少。"""
    x = (R.get("years") or {}).get(h)
    if not x:
        return ""
    b = x["rows"][0]["v"]
    td = lambda v, k: f"<td>{v:+d}%</td>" if k is None else f"<td class='{'w' if v > k else 'l'}' style='--a:{.14 + .5 * min(1, abs(v - k) / 50):.2f}'>{v:+d}%</td>"      # noqa: E731
    tr = "".join(f"<tr><th>{esc(r['name'])}</th>" + "".join(td(v, None if i == 0 else b[j]) for j, v in enumerate(r["v"])) + f"<td class='z'>{r['cagr']}%</td><td class='z'>−{r['mdd']}%</td></tr>" for i, r in enumerate(x["rows"])).replace("+-", "−").replace(">-", ">−")
    hd = "".join(f"<th>{y}</th>" for y in x["years"])
    return f"<section class='rv-c'><h5>逐年：藍底是贏 0050 的年份</h5><div class='rv-x'><table><thead><tr><th></th>{hd}<th>年化</th><th>最深跌</th></tr></thead><tbody>{tr}</tbody></table></div></section>"


def asks(R: dict) -> str:
    """使用者的觀察：一題一張小卡，先答案，再數字。"""
    li = ""
    for q in R.get("asks") or []:
        m = max(abs(v) for _, v in q["bars"]) or 1.0
        b = "".join(f"<div><span>{esc(a)}</span><i><s></s><u class='{'p' if v >= 0 else 'n'}' style='left:{50 + min(0, 46 * v / m):.0f}%;width:{max(1.5, abs(46 * v / m)):.1f}%'></u></i><em>{n1(v, q.get('d', 1))}{esc(q.get('unit', ''))}</em></div>" for a, v in q["bars"])
        li += f"<li><span class='q'>{esc(q['q'])}</span><b>{esc(q['a'])}</b>{b}<p>{esc(q['note'])}</p></li>"
    return f"<ol class='rv-q'>{li}</ol>" if li else ""


CSS = """
/* ================= v3.58.0 真實歷史 ================= */
.rv-t, .rv-c { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:16px 20px 12px; margin:0 0 14px; container-type:inline-size; } .stMarkdown .rv-t h4 { margin:0 !important; padding:0 !important; font-size:19px !important; font-weight:600 !important; line-height:1.45 !important; color:var(--strong) !important; } .stMarkdown .rv-t p { margin:3px 0 0 !important; font-size:13.5px !important; color:var(--muted) !important; } .stMarkdown .rv-t ul { list-style:none; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; width:100% !important; margin:12px 0 4px !important; padding:0 !important; } .rv-t li { margin:0 !important; padding:9px 12px !important; border-radius:10px; background:var(--panel2); } .rv-t li b { display:block; font-size:19px; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .rv-t li span { font-size:12px; color:var(--muted); }
.stMarkdown .rv-c h5 { margin:0 0 8px !important; padding:0 !important; font-size:15.5px !important; font-weight:600 !important; line-height:1.5 !important; color:var(--strong) !important; } .stMarkdown .rv-c .nt { margin:8px 0 0 !important; font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; }
.rv-h, .stMarkdown ul.rv > li { display:grid; grid-template-columns:minmax(120px,210px) minmax(0,1fr) 52px 46px 52px; gap:0 14px; align-items:center; } .rv-h { font-size:12px; color:var(--muted); padding:0 0 4px; } .rv-h span:nth-child(n+4) { text-align:right; } .stMarkdown .rv-h small { font-size:11.5px !important; margin-left:8px; white-space:nowrap; } .stMarkdown ul.rv { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .stMarkdown ul.rv > li { margin:0 !important; padding:6px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; font-variant-numeric:tabular-nums; } .rv > li.on { background:color-mix(in srgb,var(--b) 8%,transparent); } .rv b { font-weight:500; color:var(--strong); line-height:1.35; } .rv .on b { font-weight:600; } .stMarkdown .rv b small { display:block; font-size:11.5px !important; font-weight:400; color:var(--muted); }
.rv i { position:relative; display:block; height:16px; } .rv s { position:absolute; top:-6px; bottom:-6px; width:1.5px; background:var(--faint); text-decoration:none; } .rv q { position:absolute; top:7px; height:2.5px; border-radius:2px; background:var(--faint); quotes:none; } .rv q::before, .rv q::after { content:none; } .rv u { position:absolute; top:2.5px; width:11px; height:11px; margin-left:-5.5px; border-radius:50%; background:var(--panel); border:2px solid var(--faint); box-sizing:border-box; text-decoration:none; } .rv .sure q { background:var(--b); } .rv .sure u { background:var(--b); border-color:var(--b); } .rv .sure.neg q { background:var(--warn); } .rv .sure.neg u { background:var(--warn); border-color:var(--warn); } .rv strong { text-align:right; font-weight:600; color:var(--strong); } .rv em { font-style:normal; text-align:right; color:var(--text); } .rv em.m { color:var(--muted); }
.stMarkdown ol.rv-q { list-style:none; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; width:100% !important; margin:0 0 16px !important; padding:0 !important; } .rv-q > li { margin:0 !important; padding:14px 18px 12px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); min-width:0; } .rv-q .q { font-size:12.5px; color:var(--muted); } .rv-q > li > b { display:block; margin:2px 0 8px; font-size:16px; font-weight:600; line-height:1.45; color:var(--strong); } .rv-q div { display:grid; grid-template-columns:minmax(90px,1.1fr) minmax(0,1fr) 66px; gap:0 12px; align-items:center; font-size:12.5px; padding:3px 0; color:var(--text); } .rv-q i { position:relative; display:block; height:12px; } .rv-q s { position:absolute; left:50%; top:-3px; bottom:-3px; width:1px; background:var(--line); } .rv-q u { position:absolute; top:2.5px; height:7px; border-radius:3px; background:var(--b); text-decoration:none; } .rv-q u.n { background:var(--warn); } .rv-q em { font-style:normal; text-align:right; font-weight:600; font-variant-numeric:tabular-nums; } .stMarkdown .rv-q p { margin:7px 0 0 !important; font-size:12px !important; line-height:1.55 !important; color:var(--muted) !important; }
.rv-x { overflow-x:auto; } .rv-x table { width:100%; border-collapse:separate; border-spacing:3px; font-size:13px; font-variant-numeric:tabular-nums; } .rv-x th { font-size:12px; font-weight:500; color:var(--muted); text-align:center; padding:2px 4px; white-space:nowrap; } .rv-x tbody th { text-align:left; font-size:13px; color:var(--strong); } .rv-x td { text-align:center; padding:7px 4px; border-radius:6px; background:var(--panel2); color:var(--strong); min-width:46px; } .rv-x td.w { background:color-mix(in srgb,var(--b) calc(var(--a)*60%),var(--panel)); } .rv-x td.l { background:color-mix(in srgb,var(--warn) calc(var(--a)*60%),var(--panel)); } .rv-x td.z { background:none; font-weight:600; }
@media (max-width:760px) { .rv-x table { border-spacing:2px; font-size:12px; } .rv-x td { min-width:0; padding:7px 1px; letter-spacing:-.02em; } .rv-x tbody th { font-size:12px; white-space:normal; max-width:74px; line-height:1.3; } .rv-x th:nth-last-child(-n+2), .rv-x td.z { display:none; } .rv-t, .rv-c { padding:14px 15px 11px; } .stMarkdown .rv-t ul { grid-template-columns:1fr 1fr; gap:8px; } .rv-h, .stMarkdown ul.rv > li { grid-template-columns:minmax(0,104px) minmax(0,1fr) 42px 36px; gap:0 9px; } .rv-h span:nth-child(4), .rv em:not(.m) { display:none; } .rv-h span:nth-child(5), .rv em.m { display:block; } .stMarkdown ol.rv-q { grid-template-columns:1fr; } }
"""
