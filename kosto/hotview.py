"""v3.57.0 「現在最熱」的畫面：名次怎麼走（五週）、最熱六群、熱度前五名以前後來怎樣、一群拆開來看。

只排版，不計算；資料來自 kosto/pulse.py（熱度）、kosto/learn.py（白話說明）、kosto/supply.py（上下游）。
規矩：每張圖的標題就是那張圖的答案；數字都有單位；紅綠只給漲跌；最多三條有顏色的線，其他一律灰。"""
from __future__ import annotations

import html as _h
import re

import numpy as np

from . import deck as DK
from . import learn as LN
from . import place as PL
from . import pulse as PU
from . import supply as S

COL = ("var(--ktech)", "var(--kfund)", "var(--kvalue)")
KIND = {"cell": "電子業", "theme": "題材", "ind": "非電子"}


def esc(x) -> str:
    return _h.escape(str(x))


def pp(v: float, d: int = 1) -> str:
    if v is None or v != v:
        return "–"
    x = f"{100 * v:+.{d}f}"
    return x[1:] if not x.strip("+-0.") else x.replace("-", "−")            # 四捨五入後是 0 就不帶正負號


def cls(v: float, d: int = 1) -> str:
    return "" if v is None or v != v or abs(100 * v) < .5 * 10 ** -d else "up" if v > 0 else "dn"


def short(name: str, n: int = 11) -> str:
    """圖上用的短名：去掉括號，太長就切在符號前。"""
    x = re.sub(r"（[^）]*）", "", str(name))
    if len(x) > n:
        k = re.split(r"[・、／]", x)
        x = k[0] if len(k[0]) >= 3 else "・".join(k[:2])
    return x[:n]


def bump(rows: list[dict], days: list, cap: int = 20, w: int = 1180, fs: float = 13.5) -> str:
    """名次圖：越上面越熱，由左到右是近四週。前三名上色，其餘灰色；線尾直接寫名字。"""
    rows = [r for r in rows if r["path"] and r["path"][-1]][:8]
    if len(rows) < 2:
        return ""
    lab = fs * (13.2 if w > 500 else 10.6)
    row = 18 if w > 500 else 16
    cap = max(6, min(cap, max(r["path"][-1] for r in rows) + 4))
    T, L, h = 26, 36, 26 + row * (cap + 1) + 8
    n = len(rows[0]["path"])
    X, Y = (lambda i: L + 16 + (w - L - 16 - lab) * i / (n - 1)), (lambda r: T + row * (min(r, cap + 1) - 1) + row / 2)
    o = "".join(f"<path class='g' d='M{L} {Y(k):.1f}H{w - lab + 6:.1f}'/><text class='a' x='{L - 8}' y='{Y(k) + fs * .35:.1f}' text-anchor='end'>{k}</text>" for k in (1, 5, 10, 15, 20) if k <= cap)
    o += f"<text class='a' x='{L - 8}' y='{Y(cap + 1) + fs * .35:.1f}' text-anchor='end'>更後</text>"
    o += "".join(f"<text class='a' x='{X(i):.1f}' y='{T - 10}' text-anchor='middle'>{days[i]}</text>" for i in range(n))
    for k in range(len(rows) - 1, -1, -1):
        r, c = rows[k], COL[k] if k < 3 else "var(--faint)"
        pt = [(X(i), Y(v)) for i, v in enumerate(r["path"]) if v]
        d = f"M{pt[0][0]:.1f} {pt[0][1]:.1f}" + "".join(f"C{(a[0] + b[0]) / 2:.1f} {a[1]:.1f} {(a[0] + b[0]) / 2:.1f} {b[1]:.1f} {b[0]:.1f} {b[1]:.1f}" for a, b in zip(pt, pt[1:]))
        tip = f"{r['name']}：" + " → ".join(f"第 {v} 名" if v else "沒有排名" for v in r["path"])
        o += (f"<g class='{'hi' if k < 3 else ''}' style='--c:{c}'><title>{esc(tip)}</title><path class='l' d='{d}'/>" + "".join(f"<circle cx='{x:.1f}' cy='{y:.1f}' r='{4 if k < 3 else 2.8}'/>" for x, y in pt)
              + f"<text class='n' x='{pt[-1][0] + 12:.1f}' y='{pt[-1][1] + fs * .36:.1f}'>{r['path'][-1]}　{esc(short(r['name'], 11 if w > 500 else 7))}</text></g>")
    return f"<svg class='hv-bp' viewBox='0 0 {w} {h:.0f}' style='--fs:{fs}px' role='img' aria-label='近四週熱度名次：{esc('、'.join(r['name'] for r in rows[:3]))} 在最前面'>{o}</svg>"


def bump_figure(rows: list[dict], days: list, total: int) -> str:
    a = rows[0]
    up = next((r for r in rows[:8] if r["word"] == "剛竄上來"), None)
    ti = f"{short(a['name'], 14)}現在最熱" + (f"，{short(up['name'], 14)}從第 {next(v for v in up['path'] if v)} 名竄上來" if up and up["id"] != a["id"] else f"，{a['word']}")
    return (f"<figure class='hv-f'><h4>{esc(ti)}</h4><div class='pv-w'><div class='hv-w'>{bump(rows, days)}</div><div class='hv-m'>{bump(rows, days, w=740)}</div></div><div class='pv-n'>{bump(rows, days, w=330, fs=12)}</div>"
            f"<figcaption>數字是熱度名次，{total} 個族群一起排；成員重疊過半的只列一個。</figcaption></figure>")


def _line(v: list[float]) -> str:
    a = np.asarray([x for x in v if x == x], float)
    if len(a) < 15:
        return ""
    r = float(a[-1] / a[0] - 1)
    return f"<div class='rd-t'>{DK.spark(a, 96, 30, cls(r))}<p><b class='{cls(r)}'>{pp(r)}%</b><small>近 60 日</small></p></div>"


def card(r: dict, k: int, sel: str = "") -> str:
    """一群一張卡：名次、熱度、60 日走勢、三個原因、誰帶頭。"""
    w = PU.why(r)
    li = "".join(f"<div><dt>{a}</dt><dd>{b}</dd></div>" for a, b in (w[0], w[2], *(w[3:4])))
    ld = "".join(f"<li><a href='./stock?s={esc(q['t'])}' target='_self'>{esc(q['name'])}</a><em class='{cls(q['r20'], 0)}'>{pp(q['r20'], 0)}%</em></li>" for q in r["lead"][:3])
    return (f"<li class='{'on' if r['id'] == sel else ''}'><header><i>{r['rank']}</i><div><b>{esc(r['name'])}</b><span>{KIND[r['kind']]}　<em class='{r['tone']}'>{esc(r['word'])}</em></span></div></header>"
            f"<div class='m'><div class='h'><b>{r['heat']:.0f}</b><small>熱度，滿分 100</small><i><u style='width:{r['heat']:.0f}%'></u></i></div>{_line(r['line'])}</div><dl>{li}</dl><ul>{ld}</ul>"
            f"<a class='go' href='./chain?f={esc(r['id'])}' target='_self'>拆開來看</a></li>")


def _arrow(d: int) -> str:
    return f"<em class='{'up' if d > 0 else 'dn'}'>{'▲' if d > 0 else '▼'}{abs(d)} 名</em>" if d else "<em>持平</em>"


def slots(xs: list[dict], n: int) -> str:
    """三個固定的位置（v3.58.0）：每格一群、5 日名次變化、站上月線的比例、集中在幾檔。"""
    by = {x["k"]: x for x in xs}
    o = ""
    for k, zh, none in (("up", "升溫最快", "最近 5 天沒有明顯往前的"), ("wide", "廣度最強", "沒有超過六成站上月線的"), ("fade", "熱門但轉弱", "前段沒有轉弱的")):
        x = by.get(k)
        if not x:
            o += f"<li class='{k} na'><span>{zh}</span><p>{none}</p></li>"
            continue
        r = x["row"]
        say = {"up": f"5 日比大盤 {pp(r['x5'])} 點", "wide": f"{r['n']} 檔裡 {r['above']} 檔站上月線", "fade": f"20 日 {pp(r['x20'])} 點，近 5 日 {pp(r['x5'])} 點"}[k]
        o += (f"<li class='{k}'><span>{zh}</span><a href='./chain?f={esc(r['id'])}' target='_self'>{esc(short(r['name'], 12))}</a><div class='r'><b>第 {r['rank']} 名</b><small>5 日</small>{_arrow(x['d5'])}</div>"
              f"<i title='站上月線的比例'><u style='width:{100 * (r['breadth'] if r['breadth'] == r['breadth'] else 0):.0f}%'></u></i><p>{say}</p></li>")
    return f"<ol class='hv-s3'>{o}</ol>"


def focus(f: dict, G: dict, rows: list[dict]) -> str:
    """滾動焦點族群：在榜幾天、名次怎麼走；退場的也列出來。"""
    rk = {r["id"]: r for r in rows}
    on = [x for x in f.get("on") or [] if x["id"] in rk]
    if not on:
        return ""
    mx = max(x["days"] for x in on)
    li = "".join(f"<li><a href='./chain?f={esc(x['id'])}' target='_self'>{esc(short(G[x['id']]['name'], 12))}</a><i><u style='width:{max(6, 100 * x['days'] / mx):.0f}%'></u></i><b>{x['days']} 天</b><span>第 {x['rank'] or '–'} 名 {_arrow(x['d5'])}</span></li>" for x in on[:8])
    out = "、".join(f"{esc(short(G[x['id']]['name'], 10))}（{f'{x["ago"]} 天前' if x["ago"] else "今天"}）" for x in (f.get("off") or [])[:6] if x["id"] in G)
    return (f"<section class='hv-fc'><h4>正在追蹤的族群<small>連 3 天進前 15% 才上榜；連四週在前 30% 以外就退場</small></h4><ul>{li}</ul>" + (f"<p>最近退場：{out}</p>" if out else "") + "</section>")


def cards(rows: list[dict], sel: str = "") -> str:
    return "<ol class='hv-c'>" + "".join(card(r, k, sel) for k, r in enumerate(rows)) + "</ol>" if rows else ""


def board(rows: list[dict]) -> str:
    """全部族群一張表：熱度長條、20 日比大盤、名次怎麼走。"""
    li = "".join(f"<li><em>{r['rank']}</em><a href='./chain?f={esc(r['id'])}' target='_self'>{esc(r['name'])}</a><i><u style='width:{r['heat']:.0f}%'></u></i><b>{r['heat']:.0f}</b><span class='{cls(r['x20'])}'>{pp(r['x20'])}</span></li>" for r in rows)
    return f"<div class='hv-bh'><span>名次</span><span>族群</span><span>熱度</span><span>20 日比大盤（點）</span></div><ol class='hv-b'>{li}</ol>"


def truth(a: dict) -> str:
    """熱度前五名以前後來怎樣：不是好消息也照寫。"""
    if not a or a.get("n", 0) < 8:
        return "<div class='hv-t'><div><b>追熱門有沒有用</b><p>資料還不夠長，累積滿 8 個時點才算。</p></div></div>"
    m = max(.01, abs(a["hot"]), abs(a["cold"])) * 1.15
    bar = lambda zh, v, w: f"<li><span>{zh}</span><i><u class='{'p' if v >= 0 else 'n'}' style='width:{50 * abs(v) / m:.1f}%'></u></i><b>{pp(v)}<small>點</small></b><em>{w:.0%} 贏大盤</em></li>"                                       # noqa: E731
    d = a["hot"] - a["cold"]
    say = "追最熱的，後來多半輸給大盤" if a["hot"] < -.002 else "追最熱的，後來和大盤差不多" if a["hot"] < .003 else "最熱的後來平均還有贏，但不穩"
    return (f"<div class='hv-t'><div><b>{say}</b><p>以前熱度前五名的族群，之後 20 個交易日平均比大盤{'多' if a['hot'] >= 0 else '少'} {abs(100 * a['hot']):.1f} 個百分點，比最冷的五群{'多' if d >= 0 else '少'} {abs(100 * d):.1f}。</p></div>"
            f"<ul>{bar('最熱五群', a['hot'], a['hot_win'])}{bar('最冷五群', a['cold'], a['cold_win'])}</ul>"
            f"<details class='ky-n'><summary>怎麼算的</summary>近三年每 5 個交易日取一次，共 {a['n']} 次，不重疊大約 {a['indep']} 次。用今天的成員名單往回算，會偏樂觀，所以只能當參考，不進選股模型。</details></div>")


def news(rows: list[tuple]) -> str:
    """消息面：每一群近三天幾則新聞、最新一則。rows＝[(id, 名稱, 則數, 是否到頂, 標題, 連結, 來源, 時間)]。"""
    if not rows:
        return ""
    top = max(1, max(q[2] for q in rows))
    li = "".join(f"<li><a class='k' href='./chain?f={esc(i)}' target='_self'>{esc(short(n, 12))}</a><i><u style='width:{100 * c / top:.0f}%'></u></i><b>{c}{'+' if full else ''}<small>則</small></b><p>{f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(t)}</a><span>{esc(s)}　{esc(w)}</span>' if t else '近三天沒有找到新聞'}</p></li>" for i, n, c, full, t, u, s, w in rows)
    return f"<ul class='hv-n'>{li}</ul>"


def filings(rows: list[dict]) -> str:
    """成員今天的重大訊息（證交所、櫃買中心）：公司、主旨、時間。"""
    li = "".join(f"<li><a href='./stock?s={esc(q['ticker'])}' target='_self'>{esc(q.get('name') or q['ticker'])}</a><p>{esc(str(q.get('title') or '')[:60])}<span>{esc(str(q.get('date') or '')[5:])} {esc(q.get('time') or '')}</span></p></li>" for q in rows)
    return f"<ul class='hv-fl'>{li}</ul>"


def head(r: dict | None, gid: str, G: dict) -> str:
    """一群的抬頭：它是什麼、在鏈上哪裡、為什麼重要。"""
    d = G.get(gid) or {}
    kind = d.get("kind", "ind")
    if kind == "cell":
        c = S.SUBGROUPS[gid]
        lay = next(q for q in S.LAYERS if q[0] == c["layer"])
        _, uq, see = LN.CELL.get(gid, ("", "", ""))
        tag, plain, box = f"電子業第 {lay[0][1:]} 層，{lay[1]}", c["plain"], [("難不難被取代", uq), ("看什麼數字", see), ("和 AI 的關係", PL.AI[c["ai"]])]
        flo = PL.floors(c["layer"]) + PL.flow(gid)
    elif kind == "theme":
        th = S.THEME_BY_ID[gid[2:]]
        stg = {"成熟": "營收已經明顯貢獻", "成長": "營收開始貢獻", "題材": "主要看預期，股價波動大"}[th["stage"]]
        tag, plain, flo = "題材，跨好幾層", re.split(r"(?<=。)", th["plain"])[0], ""
        box = [("走到哪一步", f"{th['stage']}：{stg}"), ("國外看誰", re.sub(r"（[^）]*）", "", th["us"])), ("要注意", "題材股常見消息公布前漲、公布後跌")]
    else:
        q = LN.sector(d.get("name", ""))
        tag, plain, flo = "不在電子業的鏈上", (q[0] + "。") if q else "", ""
        box = [("向誰買", q[1]), ("賣給誰", q[2]), ("看什麼數字", q[3])] if q else []
    st = f"<div class='s'><b>{r['heat']:.0f}</b><span>熱度第 {r['rank']} 名<br>{esc(r['word'])}</span></div>" if r else ""
    bx = "".join(f"<li><span>{a}</span><b>{esc(b)}</b></li>" for a, b in box if b)
    return f"<div class='hv-h'><div class='t'><div><p>{esc(tag)}</p><h3>{esc(d.get('name', ''))}</h3><p class='p'>{esc(plain)}</p></div>{st}</div>{flo}<ul class='bx'>{bx}</ul></div>"


def members(rows: list[dict]) -> str:
    """成員一列一檔：名稱、做什麼、60 日走勢、20 日、模型中線名次。rows 已經由強到弱排好。"""
    li = "".join(f"<li><div class='n'><a href='./stock?s={esc(q['t'])}' target='_self'>{esc(q['name'])}<small>{esc(q['t'])}</small></a><span>{esc(q['role'])}</span></div>{q['trend']}<div class='v'><b class='{cls(q['r20'])}'>{pp(q['r20'])}%</b><small>近 20 日</small></div><div class='v'><b>{esc(q['rank'])}</b><small>{esc(q['rank_zh'])}</small></div></li>" for q in rows)
    return f"<ul class='hv-m'>{li}</ul>" if rows else ""


DEPTH = ((-3, "傷很深", "b3"), (-2, "傷中等", "b2"), (-1, "傷很淺", "b1"), (0, "幾乎沒事", "z"), (1, "小受惠", "g1"), (2, "受惠", "g2"), (3, "很受惠", "g3"))


def impact_map(sc: dict) -> str:
    """一則大消息打到哪幾格：由傷最深排到受惠最多，一列一級；格子後面的小字是多快反映。"""
    from . import supply as S
    by: dict[int, list] = {}
    for g, d, sp, _ in sc.get("impacts") or []:
        by.setdefault(max(-3, min(3, int(d))), []).append((S.group_name(g), str(sp).strip("—– ")))
    if not by:
        return ""
    lo, hi = sum(len(v) for d, v in by.items() if d < 0), sum(len(v) for d, v in by.items() if d > 0)
    li = "".join(f"<li class='{c}'><b>{zh}<small>{len(by[d])} 格</small></b><p>" + "".join(f"<span>{esc(n)}{f'<small>{esc(sp)}</small>' if sp else ''}</span>" for n, sp in by[d]) + "</p></li>" for d, zh, c in DEPTH if by.get(d))
    return (f"<figure class='hv-f hv-im'><h4>{lo} 格受傷，{hi} 格受惠</h4><ol>{li}</ol><figcaption>依營收曝險與傳導順序的人工判斷，不是預測，也不進選股模型。小字是多快反映。</figcaption></figure>")


def themes(rows: list[dict]) -> str:
    """題材一張一格：走到哪一步（題材 → 成長 → 成熟）、一句白話、近 20 日、誰帶頭。rows＝[{id, name, stage, plain, us, r20, x20, lead, n}]。"""
    st = ("題材", "成長", "成熟")
    li = ""
    for r in rows:
        k = st.index(r["stage"]) if r["stage"] in st else 0
        ld = "".join(f"<li><a href='./stock?s={esc(q['t'])}' target='_self'>{esc(q['name'])}</a><em class='{cls(q['r20'], 0)}'>{pp(q['r20'], 0)}%</em></li>" for q in r["lead"][:4])
        li += (f"<li><header><b>{esc(re.sub(r'（[^）]*）', '', r['name']))}</b><span class='sg' title='題材＝主要看預期；成長＝營收開始貢獻；成熟＝營收明顯貢獻'>{''.join(f'<i class={chr(39)}{"on" if q <= k else ""}{chr(39)}></i>' for q in range(3))}{r['stage']}</span></header>"
               f"<p>{esc(re.split(r'(?<=。)|；', r['plain'])[0].rstrip('。'))}。</p><div class='v'><div><b class='{cls(r['r20'])}'>{pp(r['r20'])}%</b><span>近 20 日，比大盤 {pp(r['x20'])} 點</span></div>{DK.spark(r['line'], 96, 30, cls(r['line'][-1] - 1)) if len(r.get('line') or []) > 14 else ''}</div><ul>{ld}</ul><a class='go' href='./chain?f=t_{esc(r['id'])}' target='_self'>看 {r['n']} 檔成員</a></li>")
    return f"<div class='hv-sg'><span>走到哪一步</span><span class='sg'><i class='on'></i><i></i><i></i>題材：主要看預期</span><span class='sg'><i class='on'></i><i class='on'></i><i></i>成長：營收開始貢獻</span><span class='sg'><i class='on'></i><i class='on'></i><i class='on'></i>成熟：營收明顯貢獻</span></div><ol class='hv-c th'>{li}</ol>"


CSS = """
/* ================= v3.57.0 現在最熱 ================= */
.stMarkdown ol.hv-s3 { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; width:100% !important; margin:4px 0 14px !important; padding:0 !important; } .hv-s3 > li { min-width:0; margin:0 !important; padding:13px 16px 12px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); } .hv-s3 > li > span { display:inline-block; font-size:12px; font-weight:600; line-height:20px; padding:0 8px; border-radius:6px; color:var(--accent); background:var(--hover); } .hv-s3 .fade > span { color:var(--warn); } .stMarkdown .hv-s3 > li > a { display:block; margin:7px 0 3px; font-size:17px; font-weight:600; line-height:1.35; color:var(--strong) !important; text-decoration:none !important; }
.hv-s3 .r { display:flex; align-items:baseline; gap:7px; font-size:13px; } .hv-s3 .r b { font-weight:600; color:var(--strong); } .stMarkdown .hv-s3 .r small { font-size:12px !important; color:var(--muted); } .hv-s3 em, .hv-fc em { font-style:normal; font-weight:600; color:var(--muted); font-variant-numeric:tabular-nums; white-space:nowrap; } .hv-s3 em.up, .hv-fc em.up { color:var(--accent); } .hv-s3 em.dn, .hv-fc em.dn { color:var(--warn); } .hv-s3 i { display:block; height:6px; margin:9px 0 0; border-radius:3px; background:var(--track); overflow:hidden; } .hv-s3 u { display:block; height:100%; background:var(--b); text-decoration:none; } .hv-s3 .fade u { background:var(--warn); } .stMarkdown .hv-s3 p { margin:6px 0 0 !important; font-size:12.5px !important; line-height:1.5 !important; color:var(--muted) !important; }
.hv-fc { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:14px 20px 10px; margin:0 0 16px; } .stMarkdown .hv-fc h4 { margin:0 0 6px !important; padding:0 !important; font-size:15px !important; font-weight:600 !important; color:var(--strong) !important; } .stMarkdown .hv-fc h4 small { display:block; font-size:12px !important; font-weight:400; color:var(--muted); } .stMarkdown .hv-fc ul { list-style:none; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0 34px; margin:0 !important; padding:0 !important; } .hv-fc li { display:grid; grid-template-columns:minmax(90px,1.2fr) minmax(40px,1fr) 46px 104px; gap:0 12px; align-items:center; margin:0 !important; padding:7px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .hv-fc li a { font-weight:600; color:var(--strong) !important; text-decoration:none !important; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .hv-fc li i { display:block; height:6px; border-radius:3px; background:var(--track); overflow:hidden; } .hv-fc li u { display:block; height:100%; background:var(--b); opacity:.7; text-decoration:none; } .hv-fc li b { font-weight:600; color:var(--text); font-variant-numeric:tabular-nums; text-align:right; } .hv-fc li span { text-align:right; color:var(--muted); } .stMarkdown .hv-fc p { margin:8px 0 0 !important; font-size:12.5px !important; color:var(--muted) !important; }
@media (max-width:680px) { .stMarkdown ol.hv-s3 { gap:8px; } .hv-s3 > li { padding:10px 10px 9px !important; } .stMarkdown .hv-s3 > li > a { font-size:14.5px; min-height:40px; } .hv-s3 > li > span { font-size:11.5px; padding:0 6px; } .hv-s3 .r { flex-wrap:wrap; gap:0 6px; font-size:12px; } .hv-s3 .r small { display:none; } .stMarkdown .hv-s3 p { font-size:11.5px !important; } .stMarkdown .hv-fc ul { grid-template-columns:1fr; } .hv-fc li { grid-template-columns:minmax(0,1.9fr) minmax(24px,.7fr) 40px 96px; gap:0 9px; } .hv-fc { padding:13px 16px 9px; } }
.hv-lv { display:grid; grid-template-columns:1fr 1fr; gap:14px; margin:8px 0 14px; } .hv-lv > div { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:14px 20px 8px; min-width:0; } .stMarkdown .hv-lv h4 { margin:0 0 6px !important; padding:0 !important; font-size:15px !important; font-weight:600 !important; } .stMarkdown .hv-lv ol { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .hv-lv li { display:grid; grid-template-columns:minmax(96px,1.1fr) minmax(0,1fr) 62px; gap:0 12px; align-items:center; margin:0 !important; padding:7px 0 !important; border-top:1px solid var(--line2); } .stMarkdown .hv-lv li a { font-size:14px; font-weight:600; color:var(--strong) !important; text-decoration:none; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .hv-lv i { display:block; height:8px; border-radius:4px; background:var(--track); overflow:hidden; } .hv-lv u { display:block; height:100%; border-radius:4px; background:var(--up); } .hv-lv u.dn { background:var(--dn); } .hv-lv b { text-align:right; font-size:14px; font-weight:600; font-variant-numeric:tabular-nums; } .hv-lv b.up { color:var(--up); } .hv-lv b.dn { color:var(--dn); } .hv-lv small { grid-column:1 / -1; font-size:12px; color:var(--muted); } @media (max-width:760px) { .hv-lv { grid-template-columns:1fr; } .hv-lv > div { padding:12px 16px 6px; } }
.stMarkdown .hv-im ol { list-style:none; width:100% !important; margin:0 0 6px !important; padding:0 !important; } .hv-im li { display:grid; grid-template-columns:104px minmax(0,1fr); gap:12px; align-items:start; margin:0 !important; padding:9px 0 !important; border-top:1px solid var(--line2); } .hv-im li > b { font-size:14px; font-weight:600; color:var(--strong); padding-top:3px; } .hv-im li > b small { display:block; font-size:12px; font-weight:400; color:var(--muted); } .stMarkdown .hv-im li > p { display:flex; flex-wrap:wrap; gap:6px; margin:0 !important; } .hv-im li span { --c:var(--warn); --o:16%; font-size:13px; line-height:1.4; color:var(--strong); padding:4px 10px; border-radius:8px; background:color-mix(in srgb,var(--c) var(--o),transparent); } .hv-im li span small { font-size:12px; color:var(--muted); margin-left:7px; } .hv-im .b3 span { --o:42%; } .hv-im .b2 span { --o:26%; } .hv-im .b1 span { --o:12%; } .hv-im .z span { --c:var(--faint); --o:22%; } .hv-im :is(.g1,.g2,.g3) span { --c:var(--b); } .hv-im .g1 span { --o:12%; } .hv-im .g2 span { --o:24%; } .hv-im .g3 span { --o:38%; } @media (max-width:640px) { .hv-im li { grid-template-columns:72px minmax(0,1fr); gap:10px; } .hv-im li span { padding:3px 8px; } }
.hv-m { display:none; } @media (max-width:900px) { .hv-w { display:none; } .hv-m { display:block; } }
.stMarkdown figure.hv-f { margin:0 0 16px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:16px 20px 12px; } .stMarkdown .hv-f h4 { margin:0 0 8px !important; padding:0 !important; font-size:16px !important; font-weight:600 !important; line-height:1.5 !important; color:var(--strong) !important; } .hv-f figcaption { font-size:12px; line-height:1.6; color:var(--muted); margin-top:4px; } .hv-bp { display:block; width:100%; height:auto; } .hv-bp .g { stroke:var(--line2); stroke-width:1; } .hv-bp .a { font-size:var(--fs); fill:var(--muted); font-variant-numeric:tabular-nums; } .hv-bp .l { fill:none; stroke:var(--c); stroke-width:1.6; stroke-linecap:round; opacity:.55; } .hv-bp circle { fill:var(--c); stroke:var(--panel); stroke-width:1.6; } .hv-bp .n { font-size:var(--fs); fill:var(--muted); } .hv-bp .hi .l { stroke-width:2.6; opacity:1; } .hv-bp .hi .n { font-weight:600; fill:var(--strong); } .hv-bp g:hover .l { opacity:1; stroke-width:3; }
.stMarkdown ol.hv-c { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; width:100% !important; margin:0 0 16px !important; padding:0 !important; } .hv-c > li { position:relative; display:flex; flex-direction:column; gap:12px; margin:0 !important; padding:16px 18px 14px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); min-width:0; } .hv-c > li.on { border-color:var(--b); } .hv-c header { display:grid; grid-template-columns:30px minmax(0,1fr); gap:12px; align-items:start; } .hv-c header > i { font-style:normal; display:flex; align-items:center; justify-content:center; width:30px; height:30px; border-radius:8px; background:var(--gbg); color:var(--gtx); font-size:14px; font-weight:600; font-variant-numeric:tabular-nums; } .hv-c header b { display:block; font-size:15.5px; font-weight:600; line-height:1.35; color:var(--strong); } .hv-c header span { font-size:12px; color:var(--muted); } .hv-c header em { font-style:normal; padding:0 6px; border-radius:4px; background:var(--panel2); color:var(--text); } .hv-c header em.up { background:var(--gbg); color:var(--gtx); } .hv-c header em.dn { background:var(--ybg); color:var(--ytx); }
.hv-c .m { display:grid; grid-template-columns:minmax(0,1fr) 104px; gap:18px; align-items:end; } .hv-c .m .h b { font-size:30px; font-weight:600; line-height:1; letter-spacing:-.02em; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .hv-c .m .h small { font-size:12px !important; color:var(--muted); margin-left:7px; } .hv-c .m .h > i { display:block; height:7px; border-radius:4px; background:var(--track); overflow:hidden; margin-top:9px; } .hv-c .m .h u { display:block; height:100%; background:var(--b); text-decoration:none; } .hv-c dl { display:grid; grid-template-columns:repeat(3,auto); justify-content:space-between; gap:0 12px; margin:0; padding:10px 0 0; border-top:1px solid var(--line2); } .hv-c dt { font-size:12px; font-weight:400; color:var(--muted); } .stMarkdown .hv-c dd { margin:0 !important; font-size:13.5px; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .hv-c > li > ul { list-style:none; display:flex; flex-wrap:wrap; gap:3px 14px; margin:0 !important; padding:0 !important; width:100% !important; } .hv-c > li > ul li { margin:0 !important; padding:0 !important; font-size:13px !important; } .hv-c > li > ul a { color:var(--text) !important; text-decoration:none !important; } .hv-c > li > ul em { font-style:normal; margin-left:5px; font-variant-numeric:tabular-nums; } .hv-c em.up:not(header em), .hv-b .up { color:var(--up); } .hv-c em.dn:not(header em), .hv-b .dn { color:var(--dn); } .hv-c .go { margin-top:auto; font-size:13px; font-weight:500; color:var(--accent) !important; text-decoration:none !important; } .hv-c .go::after { content:'　›'; }
.sg { display:inline-flex; align-items:center; gap:3px; font-size:12px; color:var(--muted); white-space:nowrap; } .sg i { width:11px; height:6px; border-radius:2px; background:var(--track); } .sg i.on { background:var(--b); } .sg i:last-of-type { margin-right:4px; } .hv-sg { display:flex; flex-wrap:wrap; gap:4px 18px; margin:0 0 10px; font-size:12px; color:var(--muted); } .hv-c.th header { grid-template-columns:minmax(0,1fr) auto; } .stMarkdown .hv-c.th p { margin:0 !important; font-size:13px !important; line-height:1.6 !important; color:var(--muted) !important; } .hv-c.th .v { display:flex; align-items:center; justify-content:space-between; gap:10px; font-size:12.5px; color:var(--muted); padding-top:10px; border-top:1px solid var(--line2); } .hv-c.th .v .kd-sp.up .ln { stroke:var(--up); } .hv-c.th .v .kd-sp.up .ar { fill:var(--up); fill-opacity:.1; } .hv-c.th .v .kd-sp.up circle { fill:var(--up); } .hv-c.th .v .kd-sp.dn .ln { stroke:var(--dn); } .hv-c.th .v .kd-sp.dn .ar { fill:var(--dn); fill-opacity:.1; } .hv-c.th .v .kd-sp.dn circle { fill:var(--dn); } .hv-c.th .v span { display:block; } .hv-c.th .v b { font-size:20px; font-weight:600; font-variant-numeric:tabular-nums; } .hv-c .v b.up { color:var(--up); } .hv-c .v b.dn { color:var(--dn); }
.hv-bh, .stMarkdown ol.hv-b > li { display:grid; grid-template-columns:34px minmax(110px,1.3fr) minmax(60px,1.6fr) 34px 62px; gap:12px; align-items:center; } .hv-bh { font-size:12px; color:var(--muted); padding:0 2px 6px; } .hv-bh span:last-child { grid-column:4 / 6; text-align:right; } .stMarkdown ol.hv-b { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .hv-b > li { margin:0 !important; padding:5px 2px !important; border-top:1px solid var(--line2); font-size:13.5px !important; } .hv-b em { font-style:normal; color:var(--muted); font-variant-numeric:tabular-nums; } .hv-b a { color:var(--strong) !important; text-decoration:none !important; } .hv-b i { display:block; height:6px; border-radius:3px; background:var(--track); overflow:hidden; } .hv-b u { display:block; height:100%; background:var(--b); text-decoration:none; } .hv-b b, .hv-b span { text-align:right; font-weight:600; font-variant-numeric:tabular-nums; }
.hv-t { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:6px 34px; align-items:center; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:15px 20px 10px; margin:0 0 16px; } .hv-t > div > b { font-size:15.5px; font-weight:600; color:var(--strong); } .stMarkdown .hv-t p { margin:3px 0 0 !important; font-size:13px !important; line-height:1.65 !important; color:var(--muted) !important; } .stMarkdown .hv-t ul { list-style:none; margin:0 !important; padding:0 !important; width:100% !important; } .hv-t li { display:grid; grid-template-columns:66px minmax(0,1fr) 62px 78px; gap:12px; align-items:center; margin:0 !important; padding:5px 0 !important; font-size:13px !important; } .hv-t li span, .hv-t li em { color:var(--muted); font-style:normal; font-size:12.5px; } .hv-t li b { text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .hv-t li small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:2px; } .hv-t li i { position:relative; display:block; height:16px; background:linear-gradient(var(--faint),var(--faint)) 50% 0 / 1px 100% no-repeat; } .hv-t li u { position:absolute; top:3px; height:10px; border-radius:3px; } .hv-t u.p { left:50%; background:var(--b); } .hv-t u.n { right:50%; background:var(--warn); } .hv-t details { grid-column:1 / -1; }
.stMarkdown ul.hv-n { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .hv-n > li { display:grid; grid-template-columns:minmax(96px,150px) minmax(50px,120px) 58px minmax(0,1fr); gap:14px; align-items:center; margin:0 !important; padding:8px 2px !important; border-top:1px solid var(--line2); font-size:13.5px !important; } .hv-n > li:first-child { border-top:0; } .hv-n .k { font-weight:600; color:var(--strong) !important; text-decoration:none !important; } .hv-n i { display:block; height:7px; border-radius:4px; background:var(--track); overflow:hidden; } .hv-n u { display:block; height:100%; background:var(--b); text-decoration:none; } .hv-n b { text-align:right; font-weight:600; font-variant-numeric:tabular-nums; } .stMarkdown .hv-n small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:2px; } .stMarkdown .hv-n p { margin:0 !important; font-size:13px !important; line-height:1.55 !important; } .hv-n p a { color:var(--text) !important; text-decoration:none !important; } .hv-n p span { margin-left:8px; font-size:12px; color:var(--muted); }
.stMarkdown ul.hv-fl { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .hv-fl li { display:grid; grid-template-columns:84px minmax(0,1fr); gap:12px; margin:0 !important; padding:6px 0 !important; border-top:1px solid var(--line2); font-size:13.5px !important; } .hv-fl li:first-child { border-top:0; } .hv-fl a { font-weight:600; color:var(--strong) !important; text-decoration:none !important; } .stMarkdown .hv-fl p { margin:0 !important; font-size:13px !important; line-height:1.55 !important; } .hv-fl p span { display:block; font-size:12px; color:var(--muted); }
.hv-h { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:18px 22px; margin:0 0 14px; } .hv-h .t { display:grid; grid-template-columns:minmax(0,1fr) auto; gap:20px; align-items:start; } .stMarkdown .hv-h p { margin:0 !important; font-size:13px !important; line-height:1.6 !important; color:var(--muted) !important; } .stMarkdown .hv-h h3 { margin:0 !important; padding:0 !important; font-size:21px !important; font-weight:600 !important; line-height:1.45 !important; color:var(--strong) !important; font-family:var(--sans,inherit) !important; } .stMarkdown .hv-h p.p { font-size:14.5px !important; color:var(--text) !important; } .hv-h .s { display:flex; gap:12px; align-items:center; } .hv-h .s b { font-size:38px; font-weight:600; line-height:1; color:var(--b); letter-spacing:-.02em; font-variant-numeric:tabular-nums; } .hv-h .s span { font-size:12.5px; line-height:1.5; color:var(--muted); } .stMarkdown .hv-h ul.bx { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; width:100% !important; margin:16px 0 0 !important; padding:0 !important; } .hv-h .bx li { margin:0 !important; padding:10px 14px !important; border-radius:10px; background:var(--panel2); font-size:13.5px !important; line-height:1.55 !important; } .hv-h .bx span { display:block; font-size:12px; color:var(--muted); } .hv-h .bx b { font-weight:500; color:var(--strong); }
.stMarkdown ul.hv-m { list-style:none; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0 34px; width:100% !important; margin:0 0 16px !important; padding:6px 20px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); box-sizing:border-box; } .hv-m > li { display:grid; grid-template-columns:minmax(0,1fr) 108px 62px 62px; gap:14px; align-items:center; margin:0 !important; padding:9px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .hv-m > li:nth-child(-n+2) { border-top:0; } .hv-m .n a { color:var(--strong) !important; font-size:14.5px; font-weight:600; text-decoration:none !important; } .stMarkdown .hv-m small { font-size:12px !important; font-weight:400; color:var(--muted); } .hv-m .n small { margin-left:6px; } .hv-m .n span { display:block; font-size:12.5px; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .hv-m .v { text-align:right; } .hv-m .v b { display:block; font-weight:600; font-variant-numeric:tabular-nums; } .hv-m .v b.up { color:var(--up); } .hv-m .v b.dn { color:var(--dn); }
@media (max-width:1000px) { .stMarkdown ol.hv-c { grid-template-columns:1fr 1fr; } .stMarkdown ul.hv-m { grid-template-columns:1fr; } .hv-m > li:nth-child(2) { border-top:1px solid var(--line2); } } @media (max-width:680px) { .stMarkdown ol.hv-c { grid-template-columns:none; grid-auto-flow:column; grid-auto-columns:84%; gap:10px; overflow-x:auto; scroll-snap-type:x mandatory; padding:2px 2px 16px !important; margin-bottom:4px !important; scrollbar-width:none; } .hv-c > li { scroll-snap-align:start; } .stMarkdown ol.hv-c.th { grid-auto-flow:row; grid-template-columns:1fr; grid-auto-columns:auto; overflow:visible; } .hv-c > li { padding:14px 16px 12px !important; gap:10px; } .hv-t { grid-template-columns:1fr; } .hv-t li { grid-template-columns:60px minmax(0,1fr) 54px 72px; gap:8px; } .hv-h { padding:16px; } .hv-h .t { grid-template-columns:1fr; gap:10px; } .stMarkdown .hv-h ul.bx { grid-template-columns:1fr; gap:8px; } .hv-n > li { grid-template-columns:minmax(0,1fr) 70px 50px; gap:4px 10px; } .hv-n p { grid-column:1 / -1; } .stMarkdown ul.hv-m { padding:4px 14px !important; } .hv-m > li { grid-template-columns:minmax(0,1fr) 106px 52px; gap:8px; } .hv-m > li > .v:last-child { display:none; } .hv-bh, .stMarkdown ol.hv-b > li { grid-template-columns:26px minmax(90px,1.4fr) minmax(40px,1fr) 28px 50px; gap:8px; } }
"""
