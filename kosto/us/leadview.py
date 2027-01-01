"""v3.57.0 美股「指數龍頭」的畫面：三個指數各一張卡、一檔一列的名單、真實成績四根柱。只排版，不計算名單（名單在 kosto/us/leaders.py）。"""
from __future__ import annotations

import numpy as np

from .. import deck as DK
from .. import read as RD
from .. import ui
from . import leaders as LD
from . import names as NM

esc = ui.esc
PER = (("dev1", "2004～13"), ("dev2", "2014～21"), ("val", "2022～24"), ("recent", "2025 以後"))


def tail(B: dict, t: str, n: int = 61) -> np.ndarray:
    C = B["C"]
    return C[t].dropna().to_numpy(float)[-n:] if t in C.columns else np.zeros(0)


def row_of(R: dict, pool: str, view: str, h: str = "mid") -> dict | None:
    return next((r for r in R.get("rows") or [] if r["pool"] == pool and r["cand"] == view and r["h"] == h), None)


def pp(v: float | None) -> str:
    return "–" if v is None else f"{100 * v:+.1f}".replace("-", "−")


def cards(B: dict, L: dict, R: dict, on: str) -> str:
    """三個指數一張卡一個：對照 ETF 近 60 日漲跌、名單前四名、真實成績。"""
    out = ""
    for p, a in LD.APP.items():
        x = L["pools"].get(p)
        if not x or not a["tested"]:
            continue
        v, y = x["default"], x["views"][x["default"]]
        e = tail(B, a["etf"])
        r = float(e[-1] / e[0] - 1) if len(e) >= 20 else float("nan")
        q = row_of(R, p, v)
        nm = "".join(f"<span>{esc(NM.zh_name(t) or t)}</span>" for t in [t for t in y["names"] if t != a["etf"]][:4])
        out += (f"<div class='ul-c{' on' if p == on else ''}'><div class='h'><b>{esc(a['zh'])}</b><em>{a['etf']}　60 日 <i class='{RD.cls(r)}'>{RD.pct(r)}</i></em></div>{DK.spark(e, 340, 46, RD.cls(r))}"
                f"<p class='nm'>{nm}</p><p class='tx'>{LD.CANDS[v]}，22 年平均每年比 {a['etf']} <b>{pp(q['all']['excess']) if q else '–'}</b> 個百分點</p></div>")
    return f"<div class='ul-cs'>{out}</div>"


def truth(R: dict, pool: str, view: str) -> str:
    """每一段歷史比指數多或少幾個百分點：四根柱，中間是 0；下面寫最深跌多少。"""
    if pool == "NGX":
        return "<div class='ul-t'><div class='h'>這一組沒有歷史成績</div><p class='nt'>次世代 100 沒有公開的歷史成分股，用今天的名單回頭測會高估，所以不測，只列出來觀察。</p></div>"
    r = row_of(R, pool, view)
    if not r:
        return ""
    e, v = LD.APP[pool]["etf"], [r[k]["excess"] for k, _ in PER]
    mx = max(.05, max(abs(q) for q in v))
    li = "".join(f"<li><i><u class='{'p' if q >= 0 else 'm'}' style='{'bottom' if q >= 0 else 'top'}:50%;height:{46 * abs(q) / mx:.0f}%'></u><s></s><b style='{'bottom' if q >= 0 else 'top'}:calc(50% + {46 * abs(q) / mx:.0f}% + 2px)'>{pp(q)}</b></i><em>{zh}</em></li>" for (k, zh), q in zip(PER, v))
    return (f"<div class='ul-t'><div class='h'>和直接買 {e} 比，每年多或少幾個百分點</div><ul>{li}</ul>"
            f"<p class='nt keep'>最深跌過 <b>−{abs(100 * r['all']['mdd']):.0f}%</b>，{e} 是 −{abs(100 * r['all']['bench_mdd']):.0f}%。36 種一起檢定，<b>沒有一種能證明贏過指數</b>。</p></div>")


def board(B: dict, L: dict, pool: str, view: str, q=None) -> str:
    """名單：一檔一列。公司在做什麼、價格、近 60 日、為什麼在名單上、占多少。"""
    x, a = L["pools"][pool], LD.APP[pool]
    y, s, out = x["views"][view], B["summary"], ""
    mw = max(y["w"] or [1])
    for i, (t, w) in enumerate(zip(y["names"], y["w"]), 1):
        etf = t == a["etf"]
        r = s.loc[t] if t in s.index else {}
        qq = q.loc[t] if q is not None and len(q) and t in q.index else None
        px, ch = (qq.get("price"), qq.get("chg")) if qq is not None and ui.ok(qq.get("price")) else (r.get("close") if len(r) else None, r.get("r1") if len(r) else None)
        if etf and px is None and t in B["RAW"].columns:
            c = B["RAW"][t].dropna().to_numpy(float)
            px, ch = (float(c[-1]), float(c[-1] / c[-2] - 1)) if len(c) > 1 else (None, None)
        nm = NM.zh_name(t) or (r.get("name_en") if len(r) else "") or t
        why = [("名額沒填滿", "用指數 ETF 補")] if etf else LD.why(L, pool, t, view)
        tr = tail(B, t)
        d60 = float(tr[-1] / tr[0] - 1) if len(tr) >= 15 else None            # 手機沒有放走勢線的位置，改寫成一個數字
        chips = (f"<li class='ph'>60 日<b class='{RD.cls(d60)}'>{RD.pct(d60)}</b></li>" if d60 is not None else "") + "".join(f"<li>{esc(k)}<b>{esc(v)}</b></li>" for k, v in why)
        sub = "指數 ETF" if etf else "　".join(z for z in (NM.zh_desc(t), str(r.get("sector") or "")) if z)
        out += (f"<li><span class='no'>{i}</span><a class='nm' href='./us?u={esc(t)}' target='_self'><b>{esc(nm)}</b><em>{esc(t)}</em><span>{esc(sub)}</span></a>"
                f"<span class='px'><b>{ui.num(px, 2) if ui.ok(px) else '–'}</b><i class='{RD.cls(ch) if ui.ok(ch) else ''}'>{RD.pct(float(ch), 2) if ui.ok(ch) else ''}</i></span><div class='sp'>{RD.trend(tr)}</div><ul class='wy'>{chips}</ul>"
                f"<span class='w'><i><u style='width:{100 * w / mw:.0f}%'></u></i>{w:.0%}</span></li>")
    yg = "、".join(NM.zh_name(t) or t for t in x.get("young") or [])
    hd = "<li class='hd' aria-hidden='true'><span></span><span>公司</span><span class='px'>股價、今天</span><span>近 60 日漲跌</span><span>為什麼在名單上</span><span class='w'>比重</span></li>"
    return (f"<ol class='ul-b'>{hd}{out}</ol><p class='ul-n'><b>怎麼挑</b>{esc(a['why'])}，留下{esc(LD.VIEW_WHY[view])}的 {a['k']} 檔。約一個月換一次。</p>"
            + (f"<details class='ky-n'><summary>剛上市、先不排的 {len(x['young'])} 檔</summary><div>{esc(yg)}。上市不到一年，算不出一年動能。</div></details>" if yg else ""))


def forward(rec: dict, pool: str, view: str) -> str:
    r = rec.get(f"{pool}|{view}")
    if not r or not r["independent"]:
        return "<p class='nt keep'>從今天開始累積；每份名單抱滿 20 個交易日才對答案。</p>"
    return f"<p class='nt keep'>上線後到期 {r['matured']} 份（不重疊 {r['independent']} 份），扣成本平均比指數 <b>{pp(r['diff'])}</b> 個百分點{'，份數還不夠下判斷' if r['independent'] < 12 else ''}。</p>"


CSS = """
.ul-sb { display:grid; grid-template-columns:auto minmax(60px,1fr) 58px auto minmax(60px,1fr) 58px; gap:4px 12px; align-items:center; margin:6px 0 4px; font-size:12.5px; color:var(--muted); } .ul-sb i { display:block; height:8px; border-radius:4px; background:var(--track); overflow:hidden; } .ul-sb u { display:block; height:100%; border-radius:4px; background:var(--b); } .ul-sb u.n { background:var(--warn); } .ul-sb b { font-size:14px; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } @media (max-width:640px) { .ul-sb { grid-template-columns:auto minmax(0,1fr) 54px; } }
.ul-cs { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin:0 0 14px; } .ul-c { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:14px 16px 12px; min-width:0; } .ul-c.on { border-color:var(--accent); box-shadow:0 0 0 1px var(--accent),var(--float); } .ul-c .h { display:flex; justify-content:space-between; align-items:baseline; gap:8px; } .ul-c .h b { font-size:15.5px; font-weight:600; color:var(--strong); } .ul-c em { font-style:normal; font-size:12.5px; color:var(--muted); white-space:nowrap; } .ul-c em i, .ul-b .px i { font-style:normal; font-weight:600; font-variant-numeric:tabular-nums; } .ul-c i.up, .ul-b i.up { color:var(--up); } .ul-c i.dn, .ul-b i.dn { color:var(--dn); } .ul-c .kd-sp { display:block; width:100%; height:auto; margin:8px 0 6px; } .ul-c .kd-sp.up .ln { stroke:var(--up); } .ul-c .kd-sp.up .ar { fill:var(--up); fill-opacity:.08; } .ul-c .kd-sp.up circle { fill:var(--up); } .ul-c .kd-sp.dn .ln { stroke:var(--dn); } .ul-c .kd-sp.dn .ar { fill:var(--dn); fill-opacity:.08; } .ul-c .kd-sp.dn circle { fill:var(--dn); }
.stMarkdown .ul-c p { margin:0 !important; font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; } .ul-c .nm { display:flex; flex-wrap:wrap; gap:4px 6px; margin-bottom:6px !important; } .ul-c .nm span { padding:1px 8px; border-radius:6px; background:var(--panel2); color:var(--strong); font-weight:500; } .ul-c .tx b { color:var(--strong); font-weight:600; }
.stMarkdown ol.ul-b { list-style:none; margin:0 !important; padding:0 !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); overflow:hidden; container-type:inline-size; } .ul-b > li { display:grid; grid-template-columns:24px minmax(150px,1.1fr) 84px 104px minmax(0,1.5fr) 62px; gap:0 20px; align-items:center; margin:0 !important; padding:11px 20px !important; border-top:1px solid var(--line2); font-size:13px !important; } .ul-b > li:first-child { border-top:0; } .ul-b .no { font-size:15px; font-weight:600; color:var(--faint); text-align:center; } .ul-b li:nth-child(-n+4) .no { color:var(--accent); } .ul-b > li.hd { padding:8px 20px !important; background:var(--panel2); font-size:12px !important; color:var(--muted); } .ul-b a.nm { min-width:0; text-decoration:none !important; display:block; } .ul-b .nm b { font-size:15.5px; font-weight:600; color:var(--strong); } .ul-b .nm em { font-style:normal; font-size:12px; color:var(--muted); margin-left:8px; } .ul-b .nm span { display:block; font-size:12px; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .ul-b .px { text-align:right; font-variant-numeric:tabular-nums; } .ul-b .px b { display:block; font-size:14px; font-weight:600; color:var(--strong); } .ul-b .px i { font-size:12.5px; }
.stMarkdown .ul-b ul.wy { list-style:none; display:flex; flex-wrap:wrap; gap:5px 6px; margin:0 !important; padding:0 !important; } .ul-b .wy li { margin:0 !important; padding:2px 8px !important; border-radius:6px; background:var(--panel2); font-size:12px !important; line-height:1.6 !important; color:var(--muted); white-space:nowrap; } .ul-b .wy b { font-weight:600; color:var(--strong); margin-left:6px; font-variant-numeric:tabular-nums; } .ul-b .wy b.up { color:var(--up); } .ul-b .wy b.dn { color:var(--dn); } .ul-b .wy li.ph { display:none; } .ul-b .w { font-size:12px; color:var(--muted); text-align:right; font-variant-numeric:tabular-nums; } .ul-b .w i { display:block; height:5px; border-radius:3px; background:var(--track); overflow:hidden; margin-bottom:3px; } .ul-b .w u { display:block; height:100%; background:var(--b); text-decoration:none; } .ul-n b { color:var(--strong); font-weight:600; margin-right:8px; } .stMarkdown p.ul-n { font-size:12.5px !important; line-height:1.7 !important; color:var(--muted) !important; margin:10px 2px 2px !important; }
.ul-t .h { font-size:14px; font-weight:600; color:var(--strong); margin:0 0 6px; } .stMarkdown .ul-t ul { list-style:none; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; margin:0 !important; padding:0 !important; } .ul-t li { margin:0 !important; padding:0 !important; text-align:center; } .ul-t li > i { position:relative; display:block; height:132px; margin:22px 0 18px; font-style:normal; } .ul-t s { position:absolute; left:0; right:0; top:50%; height:1.5px; background:var(--faint); } .ul-t u { position:absolute; left:28%; right:28%; background:var(--b); border-radius:3px 3px 0 0; text-decoration:none; } .ul-t u.m { background:var(--faint); border-radius:0 0 3px 3px; } .ul-t i b { position:absolute; left:0; right:0; font-size:13.5px; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .ul-t em { font-style:normal; font-size:12px; color:var(--muted); } .stMarkdown .ul-t .nt b { color:var(--strong); font-weight:600; }
@container (max-width:760px) { .ul-b > li { grid-template-columns:20px minmax(0,1fr) 84px; gap:6px 12px; padding:12px 14px !important; } .ul-b .sp, .ul-b .w, .ul-b > li.hd { display:none; } .ul-b > li.hd + li { border-top:0; } .stMarkdown .ul-b ul.wy { grid-column:1 / 4; gap:2px 11px; } .ul-b .wy li { padding:0 !important; background:none; } .ul-b .wy b { margin-left:4px; } .ul-b .wy li.ph { display:list-item; } } @container (min-width:540px) and (max-width:760px) { .ul-b > li { grid-template-columns:22px minmax(0,1fr) 104px 84px; } .ul-b .sp { display:block; grid-column:3; grid-row:1; } .ul-b .px { grid-column:4; grid-row:1; } .stMarkdown .ul-b ul.wy { grid-column:2 / 5; } .ul-b .wy li.ph { display:none; } }
@media (max-width:760px) { .ul-cs { display:flex; overflow-x:auto; scroll-snap-type:x mandatory; margin:0 -16px 12px; padding:2px 16px 8px; } .ul-c { flex:0 0 78%; scroll-snap-align:center; } }
"""
