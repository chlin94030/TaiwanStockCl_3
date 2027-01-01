"""v3.55.0 驗效的圖：逐日刻度、持有天數、六種市場、八道關卡、二十四小時鐘面、前瞻進度。只畫已經算好的數字，不在這裡算。

刻度圖是這一版的主視覺：一年一列、一天一條線，藍線往上＝那一天照著買贏 0050，赭線往下＝輸。長短就是贏多少。紅綠只留給漲跌，這裡不用。"""
from __future__ import annotations

import math

import numpy as np

from .arena_view import e, pc, sg

HS = (1, 3, 5, 10, 20, 40, 60)
ZH = {"short": "短線 5 日", "mid": "中線 20 日", "long": "長線 60 日"}


def _q(v: list, p: float) -> float:
    v = np.sort(np.abs(np.array([x for x in v if x is not None and np.isfinite(x)], float)))
    return float(v[min(len(v) - 1, int(p * len(v)))]) if len(v) else 1.0


def ticks(days: list, vals: list, w: int = 1100, row: int = 58, label: str = "", left: int = 62, right: int = 168, rets: dict | None = None) -> str:
    """逐日刻度。days＝'YYYY-MM-DD'，vals＝那一天的超額（小數，None＝還沒到期）。每一列右邊寫：贏的天數比例、平均多多少。"""
    ys = sorted({d[:4] for d, v in zip(days, vals) if v is not None and math.isfinite(v)})                    # 還沒有模型的年份不畫空列
    if not ys:
        return ""
    lim = max(_q(vals, .97), 1e-4)
    h = row * len(ys) + 26
    iw = w - left - right
    out, by = "", {}
    for d, v in zip(days, vals):
        if d[:4] in ys:
            by.setdefault(d[:4], []).append((d, v))
    small = right < 60
    for r, y in enumerate(ys):
        z = by[y]
        n = max(243, len(z))
        y0 = r * row + row * .5 + 4
        up, dn, mt = [], [], []
        off = 0 if r else max(0, 243 - len(z)) if z[0][0][5:7] != "01" else 0
        for k, (_, v) in enumerate(z):
            x = left + iw * (k + off + .5) / n
            if v is None or not math.isfinite(v):
                mt.append(f"M{x:.1f} {y0 - 1:.1f}v2")
                continue
            a = min(1.0, abs(v) / lim) * row * .42
            (up if v >= 0 else dn).append(f"M{x:.1f} {y0:.1f}v{-a if v >= 0 else a:.1f}")
        g = [v for _, v in z if v is not None and math.isfinite(v)]
        out += f"<path class='z' d='M{left} {y0:.1f}H{left + iw}'/><path class='u' d='{''.join(up)}'/><path class='d' d='{''.join(dn)}'/><path class='m' d='{''.join(mt)}'/><text class='y' x='{left - 12}' y='{y0 + 5:.1f}' text-anchor='end'>{y}</text>"
        if g and not small:
            out += (f"<text class='s' x='{w - right + 16}' y='{y0 - 3:.1f}'><tspan class='b'>{100 * sum(v > 0 for v in g) / len(g):.0f}%</tspan> 的日子贏</text>"
                    f"<text class='s' x='{w - right + 16}' y='{y0 + 14:.1f}'>平均 {sg(100 * float(np.mean(g)), 1)}%</text>")
        elif g:
            out += f"<text class='s b' x='{w - 2}' y='{y0 + 5:.1f}' text-anchor='end'>{100 * sum(v > 0 for v in g) / len(g):.0f}%</text>"
    ax = "".join(f"<text class='a' x='{left + iw * (m * 20.25 + 10) / 243:.0f}' y='{h - 6}' text-anchor='middle'>{m + 1}{'月' if not small else ''}</text>" for m in range(0, 12, 1 if not small else 3))
    sw = 1.7 if iw / 243 > 2.6 else 1.0
    return f"<svg class='pv-tk' viewBox='0 0 {w} {h}' role='img' aria-label='{e(label)}' style='--sw:{sw}'>{out}{ax}</svg>"


def two(wide: str, narrow: str) -> str:
    """寬版與窄版各一張（640 px 以下用窄版）：圖上的字才不會被縮到看不清楚，平板也不會被放大。"""
    return f"<div class='pv-w'>{wide}</div><div class='pv-n'>{narrow}</div>"


def tick_strip(vals: list, w: int = 300, h: int = 64, n: int = 243) -> str:
    """首頁用的小刻度：最近 n 天一列。"""
    v = [x for x in vals if x is not None and math.isfinite(x)][-n:]
    if len(v) < 20:
        return ""
    lim, y0 = max(_q(v, .97), 1e-4), h * .52
    p = {"u": [], "d": []}
    for k, x in enumerate(v):
        a = min(1, abs(x) / lim) * h * .46
        p["u" if x >= 0 else "d"].append(f"M{w * (k + .5) / len(v):.1f} {y0:.1f}v{-a if x >= 0 else a:.1f}")
    return f"<svg class='pv-tk mini' viewBox='0 0 {w} {h}' preserveAspectRatio='none' aria-hidden='true' style='--sw:1.1'><path class='z' d='M0 {y0:.1f}H{w}'/><path class='u' d='{''.join(p['u'])}'/><path class='d' d='{''.join(p['d'])}'/></svg>"


def fan(rows: list[dict], w: int = 560, h: int = 250, label: str = "") -> str:
    """抱幾天、平均多賺多少。rows＝[{H, a: {mean, lo, hi}, b: {mean}}]：a＝比 0050（帶 90% 區間），b＝比隨機籃或等權（虛線）。"""
    rows = [r for r in rows if (r.get("a") or {}).get("mean") is not None]
    if len(rows) < 3:
        return ""
    f = lambda k, q: [100 * r[k][q] for r in rows if (r.get(k) or {}).get(q) is not None]                                  # noqa: E731
    hi, lo = max([0, *f("a", "hi"), *f("b", "mean")]), min([0, *f("a", "lo"), *f("b", "mean")])
    pad = .1 * (hi - lo or 1)
    hi, lo = hi + pad, lo - pad
    L, R, B = 44, 14, 30
    X = lambda k: L + (w - L - R) * k / (len(rows) - 1)                                                                     # noqa: E731
    Y = lambda v: 8 + (h - 8 - B) * (hi - v) / (hi - lo)                                                                    # noqa: E731
    st = next(s for s in (.1, .2, .5, 1, 2, 5, 10, 20, 50) if (hi - lo) / s <= 6)
    g = "".join(f"<path class='gr{' one' if abs(t) < 1e-9 else ''}' d='M{L} {Y(t):.1f}H{w - R}'/><text x='{L - 8}' y='{Y(t) + 4:.1f}' text-anchor='end'>{sg(t, 0 if st >= 1 else 1) if abs(t) > 1e-9 else '0'}</text>" for t in np.arange(math.ceil(lo / st), math.floor(hi / st) + 1) * st)
    ok = [(k, r) for k, r in enumerate(rows) if r["a"].get("lo") is not None]
    band = "M" + "L".join(f"{X(k):.1f} {Y(100 * r['a']['hi']):.1f}" for k, r in ok) + "L" + "L".join(f"{X(k):.1f} {Y(100 * r['a']['lo']):.1f}" for k, r in reversed(ok)) + "Z" if len(ok) > 2 else ""
    ln = "M" + "L".join(f"{X(k):.1f} {Y(100 * r['a']['mean']):.1f}" for k, r in enumerate(rows))
    bl = [(k, r) for k, r in enumerate(rows) if (r.get("b") or {}).get("mean") is not None]
    dash = "M" + "L".join(f"{X(k):.1f} {Y(100 * r['b']['mean']):.1f}" for k, r in bl) if len(bl) > 2 else ""
    dots = "".join(f"<circle class='{'on' if (r['a'].get('lo') or -1) > 0 else ''}' cx='{X(k):.1f}' cy='{Y(100 * r['a']['mean']):.1f}' r='4.2'><title>抱 {r['H']} 日：平均 {sg(100 * r['a']['mean'], 2)}%</title></circle><text x='{X(k):.1f}' y='{h - 9}' text-anchor='middle'>{r['H']}日</text>" for k, r in enumerate(rows))
    return f"<svg class='pv-fan' viewBox='0 0 {w} {h}' role='img' aria-label='{e(label)}'>{g}<path class='bd' d='{band}'/><path class='l2' d='{dash}'/><path class='l1' d='{ln}'/>{dots}</svg>"


def six(state: dict, note: str = "") -> str:
    """六種市場：上漲／盤整／下跌 × 平靜／震盪。格子深淺＝超額大小；樣本少的寫清楚。"""
    names = ("上漲・平靜", "盤整・平靜", "下跌・平靜", "上漲・震盪", "盤整・震盪", "下跌・震盪")
    v = [abs((state.get(n) or {}).get("ex") or 0) for n in names]
    m = max(v) or 1
    cell = ""
    for n in names:
        s = state.get(n)
        a, b = n.split("・")
        if not s:
            cell += f"<div class='c no'><span>{a}，{b}</span><b>–</b><small>樣本不夠</small></div>"
            continue
        x = s.get("ex") or 0
        cell += f"<div class='c {'p' if x >= 0 else 'n'}' style='--a:{.10 + .62 * abs(x) / m:.2f}'><span>{a}，{b}</span><b>{sg(100 * x, 1)}%</b><small>{s['n']} 天・{pc(s.get('win') or 0)} 的日子贏</small></div>"
    return f"<div class='pv-six'>{cell}</div>" + (f"<p class='nt'>{e(note)}</p>" if note else "")


def gates(v: dict) -> str:
    """八道關卡，過的打勾、沒過的寫差在哪裡。"""
    ts = v.get("tests") or []
    li = "".join(f"<li class='{'y' if t['ok'] else 'x'}'><svg viewBox='0 0 20 20' aria-hidden='true'><circle cx='10' cy='10' r='9'/><path d='{'M6 10.4l2.7 2.7L14.2 7.4' if t['ok'] else 'M6.5 10h7'}'/></svg><div><b>{e(t['name'])}</b><span>{e(t['text'])}</span></div></li>" for t in ts)
    return f"<ol class='pv-gt' aria-label='{len(ts)} 關過了 {sum(t['ok'] for t in ts)} 關'>{li}</ol>"


def deciles(d: list, w: int = 420, h: int = 150) -> str:
    """分數由低到高分十組，之後的平均超額。階梯往右上走，排序才有用。"""
    d = [None if x is None else 100 * x for x in d or []]
    v = [x for x in d if x is not None]
    if len(v) < 8:
        return ""
    hi, lo = max(0, *v), min(0, *v)
    r = (hi - lo) or 1
    Y = lambda x: 22 + (h - 66) * (hi - x) / r                                                                              # noqa: E731
    bw = (w - 20) / 10
    b = "".join(f"<rect class='{'t' if k >= 8 else ''}{' g' if x < 0 else ''}' x='{10 + k * bw + 2:.1f}' y='{min(Y(x), Y(0)):.1f}' width='{bw - 4:.1f}' height='{max(1.0, abs(Y(x) - Y(0))):.1f}' rx='2'><title>第 {k + 1} 組 {sg(x, 2)}%</title></rect>" for k, x in enumerate(d) if x is not None)
    lb = "".join(f"<text x='{10 + (k + .5) * bw:.1f}' y='{h - 8}' text-anchor='middle'>{t}</text>" for k, t in ((0, "最低分"), (9, "最高分")))
    vt = "".join(f"<text class='v' x='{10 + (k + .5) * bw:.1f}' y='{(Y(d[k]) - 5) if d[k] >= 0 else Y(d[k]) + 14:.1f}' text-anchor='middle'>{sg(d[k], 1)}</text>" for k in (0, 9) if d[k] is not None)
    return f"<svg class='pv-dc' viewBox='0 0 {w} {h}' role='img' aria-label='分數十等分的平均超額'><path class='gr one' d='M10 {Y(0):.1f}H{w - 10}'/>{b}{lb}{vt}</svg>"


# ------------------------------------------------------------------ 自動驗效：二十四小時鐘面
ARCS = ((9.08, 13.75, "盤中追蹤", "a1", 1), (15.2, 23, "收盤資料", "a2", 0), (23, 32.5, "封存到開盤前", "a3", 1), (23.5, 30, "重播與回補", "a4", 0), (29.7, 31, "盤前日報", "a5", 2))


def _pt(cx, cy, r, hour):
    a = 2 * math.pi * (hour / 24) - math.pi / 2
    return cx + r * math.cos(a), cy + r * math.sin(a)


def _arc(cx, cy, r, h0, h1) -> str:
    (x0, y0), (x1, y1) = _pt(cx, cy, r, h0), _pt(cx, cy, r, h1)
    return f"M{x0:.1f} {y0:.1f}A{r} {r} 0 {1 if (h1 - h0) > 12 else 0} 1 {x1:.1f} {y1:.1f}"


def dial(hour: float, runs: list, size: int = 300, big: str = "", sub: str = "", mini: bool = False) -> str:
    """一天二十四小時誰在做事。外圈刻度＝時間；三圈弧線＝每一種工作的時段；小點＝今天真的跑過的（空心＝失敗）。"""
    c = size / 2
    R = (size * .345, size * .295, size * .245)
    tk = "".join("<path class='{}' d='M{:.1f} {:.1f}L{:.1f} {:.1f}'/>".format("tk h" if t % 24 == 0 else "tk", *_pt(c, c, size * .42, t / 4), *_pt(c, c, size * (.455 if t % 24 == 0 else .44 if t % 4 == 0 else .43), t / 4)) for t in range(96))
    lb = "".join("<text x='{:.1f}' y='{:.1f}' text-anchor='middle'>{}</text>".format(*(lambda p: (p[0], p[1] + 4))(_pt(c, c, size * .482, t)), t) for t in (0, 6, 12, 18))
    lb = "" if mini else lb                                                                                  # 首頁小鐘面放不下的字就不畫，不是縮小
    ar = "".join(f"<path class='bg' d='{_arc(c, c, r, 0, 23.99)}'/>" for r in R) + "".join(f"<path class='ar {k}' d='{_arc(c, c, R[q], a, b)}'><title>{e(n)}</title></path>" for a, b, n, k, q in ARCS)
    dots = "".join("<circle class='rn {}' cx='{:.1f}' cy='{:.1f}' r='3.4'><title>{}</title></circle>".format("no" if s == "failed" else "", *_pt(c, c, size * .395, t), e(n)) for t, n, s in runs)
    x0, y0 = _pt(c, c, size * .19, hour)
    x1, y1 = _pt(c, c, size * .425, hour)
    hand = f"<path class='hd' d='M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}'/><circle class='tip' cx='{x1:.1f}' cy='{y1:.1f}' r='4.4'/>"
    return f"<svg class='pv-dl' viewBox='0 0 {size} {size}' role='img' aria-label='二十四小時的自動工作'>{tk}{lb}{ar}{dots}{hand}<text class='big' x='{c}' y='{c + (15 if mini else 2)}' text-anchor='middle'>{e(big)}</text>{'' if mini else f'<text class=sm x={c} y={c + 21} text-anchor=middle>{e(sub)}</text>'}</svg>"


def legend(items) -> str:
    return "<ul class='pv-lg'>" + "".join(f"<li class='{k}'><i></i>{e(t)}</li>" for k, t in items) + "</ul>"


def checks(cs: list) -> str:
    """看門狗的清單：該有的在不在、差多少、會不會自己補。"""
    li = ""
    for c in cs:
        fix = "" if c["ok"] else "<em>會自動補跑</em>" if c.get("fix") else "<em class='h'>需要看一下</em>" if c.get("level") != "warn" else ""
        li += f"<li class='{'y' if c['ok'] else 'x'}'><i></i><b>{e(c['name'])}</b><span>{e(c['text'])}</span>{fix}</li>"
    return f"<ul class='pv-ck'>{li}</ul>"


def progress(rows: list[dict]) -> str:
    """前瞻進度：每條線、每個期間累積到幾份不重疊名單，離可以下判斷還差多少。"""
    if not rows:
        return ""
    hs = ("short", "mid", "long")
    by: dict = {}
    for r in rows:
        by.setdefault(r["line"], {})[r["h"]] = r
    hd = "".join(f"<th scope='col'>{ZH[h]}</th>" for h in hs)
    tr = ""
    for k, x in by.items():
        td = ""
        for h in hs:
            r = x.get(h)
            if not r:
                td += "<td class='na'>–</td>"
                continue
            p = min(1.0, r["n"] / r["need"])
            v = "" if r.get("vs") is None else f"<b class='{'p' if r['vs'] > 0 else 'n'}'>{sg(100 * r['vs'], 1)}%</b>"
            td += f"<td><div class='pg'><i style='width:{100 * p:.0f}%'></i></div><small>{r['n']}／{r['need']} 份{f'，{r["hold"]} 份還沒到期' if r.get('hold') else ''}</small>{v}</td>"
        tr += f"<tr><th scope='row'>{e(x[next(iter(x))]['name'])}<small>{e(k)}</small></th>{td}</tr>"
    return f"<div class='pv-sc'><table class='pv-pg'><thead><tr><th scope='col'>登錄的線</th>{hd}</tr></thead><tbody>{tr}</tbody></table></div>"


def runs(rs: list, zh: dict, n: int = 14) -> str:
    """執行紀錄：什麼時候、為什麼跑、第幾次、多久。"""
    li = ""
    for r in list(rs or [])[::-1][:n]:
        li += (f"<li class='{e(r['status'])}'><time>{e(r['begin'][5:16].replace('T', ' ').replace('-', '/'))}</time><b>{e(zh.get(r['job'], r['job']))}</b><span>{e(r.get('why') or r.get('note') or '')}"
               f"{f'，第 {r["attempt"]} 次' if r.get('attempt', 1) > 1 else ''}</span><em>{'完成' if r['status'] == 'ok' else '略過' if r['status'] == 'skipped' else '失敗'}{f'・{r["seconds"] // 60} 分' if r.get('seconds', 0) >= 60 else ''}</em></li>")
    return f"<ol class='pv-rn'>{li}</ol>" if li else ""


def table(head: list, rows: list, num: tuple = (), cls: str = "") -> str:
    th = "".join(f"<th scope='col' class='{'r' if k in num else ''}'>{e(x)}</th>" for k, x in enumerate(head))
    tr = "".join("<tr>" + "".join((f"<th scope='row'>{x}</th>" if k == 0 else f"<td class='{'r' if k in num else ''}'>{x}</td>") for k, x in enumerate(r)) + "</tr>" for r in rows)
    return f"<div class='pv-sc'><table class='pv-tb {cls}'><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>"


CSS = """
/* ================= v3.55.0 驗效的圖 ================= */
.pv-n { display:none; } @media (max-width:640px) { .pv-w { display:none; } .pv-n { display:block; } }
.pv-tk { display:block; width:100%; height:auto; } .pv-tk path { fill:none; stroke-width:var(--sw,1.6); } .pv-tk .z { stroke:var(--line); stroke-width:1; } .pv-tk .u { stroke:var(--b); } .pv-tk .d { stroke:var(--kchip); } .pv-tk .m { stroke:var(--faint); stroke-opacity:.5; }
.pv-tk text { font-size:12.5px; fill:var(--muted); } .pv-tk .y { font-family:var(--serif); font-size:17px; font-weight:700; fill:var(--strong); } .pv-tk .s .b, .pv-tk .s.b { font-weight:700; fill:var(--strong); font-size:14px; } .pv-tk .a { font-size:12px; fill:var(--faint); } .pv-tk.mini { height:64px; }
.pv-fan { display:block; width:100%; height:auto; } .pv-fan text { font-size:13px; fill:var(--muted); } .pv-fan .gr { fill:none; stroke:var(--line2); } .pv-fan .gr.one { stroke:var(--faint); } .pv-fan .bd { fill:var(--b); fill-opacity:.13; stroke:none; } .pv-fan .l1 { fill:none; stroke:var(--b); stroke-width:2.4; stroke-linejoin:round; } .pv-fan .l2 { fill:none; stroke:var(--kfund); stroke-width:1.8; stroke-dasharray:5 4; } .pv-fan circle { fill:var(--panel); stroke:var(--b); stroke-width:2.2; } .pv-fan circle.on { fill:var(--b); }
.pv-six { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; } .pv-six .c { position:relative; border-radius:9px; padding:12px 14px 11px; isolation:isolate; overflow:hidden; background:var(--panel2); } .pv-six .c::before { content:''; position:absolute; inset:0; z-index:-1; opacity:calc(var(--a,.1)*.5); background:var(--b); } .pv-six .n::before { background:var(--kchip); }
.pv-six span { display:block; font-size:12.5px; color:var(--text); } .pv-six b { display:block; font-size:21px; font-weight:600; line-height:1.35; color:var(--strong); letter-spacing:-.01em; } .pv-six small { font-size:12px; color:var(--muted); } .pv-six .no { opacity:.7; }
.pv-gt { list-style:none; margin:0 !important; padding:0 !important; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0 26px; } .pv-gt li { display:flex; gap:11px; padding:10px 0 !important; margin:0 !important; border-top:1px solid var(--line2); } .pv-gt li:nth-child(-n+2) { border-top:0; } .pv-gt svg { flex:none; width:21px; height:21px; margin-top:1px; } .pv-gt circle { fill:none; stroke:var(--faint); stroke-width:1.2; } .pv-gt path { fill:none; stroke:var(--muted); stroke-width:1.8; stroke-linecap:round; stroke-linejoin:round; } .pv-gt .y circle { fill:var(--b); stroke:var(--b); } .pv-gt .y path { stroke:var(--on); }
.pv-gt b { display:block; font-size:14px; font-weight:600; color:var(--strong); line-height:1.5; } .pv-gt .x b { color:var(--text); } .pv-gt span { font-size:12.5px; color:var(--muted); line-height:1.55; display:block; }
.pv-dc { display:block; width:100%; height:auto; } .pv-dc rect { fill:var(--b); fill-opacity:.34; } .pv-dc rect.g { fill:var(--kchip); } .pv-dc rect.t { fill-opacity:1; } .pv-dc text { font-size:13px; fill:var(--muted); } .pv-dc .v { fill:var(--strong); font-weight:600; } .pv-dc .gr { fill:none; stroke:var(--faint); }
.pv-dl { display:block; width:100%; height:auto; } .pv-dl text { font-size:13.5px; fill:var(--muted); } .pv-dl .tk { fill:none; stroke:var(--faint); stroke-opacity:.65; } .pv-dl .tk.h { stroke:var(--strong); stroke-width:1.6; stroke-opacity:1; } .pv-dl .bg { fill:none; stroke:var(--track); stroke-width:1; } .pv-dl .ar { fill:none; stroke-width:8; stroke-linecap:round; } .a1 { --q:var(--b); } .a2 { --q:var(--kfund); } .a3 { --q:var(--kchip); } .a4 { --q:var(--kcalm); } .a5 { --q:var(--kvalue); } .pv-dl .ar { stroke:var(--q); } .pv-dl .hd { fill:none; stroke:var(--strong); stroke-width:1.4; } .pv-dl .tip { fill:var(--strong); } .pv-dl .rn { fill:var(--strong); } .pv-dl .rn.no { fill:var(--panel); stroke:var(--bad); stroke-width:2; } .pv-dl .big { font-size:31px; font-weight:600; fill:var(--strong); letter-spacing:-.02em; } .pv-dl .sm { font-size:13.5px; }
.kd-hd .pv-dl { width:236px; margin:-4px 0; } .kd-hd .pv-dl text { fill:#a9b8dd; } .kd-hd .pv-dl .big { fill:#fff; } .kd-hd .pv-dl .tk { stroke:#8fa4d8; } .kd-hd .pv-dl .tk.h, .kd-hd .pv-dl .hd { stroke:#fff; } .kd-hd .pv-dl .tip, .kd-hd .pv-dl .rn { fill:#fff; } .kd-hd .pv-dl .bg { stroke:rgb(196 212 255/.16); } .kd-hd .pv-dl .a1 { --q:#8fb1ff; } .kd-hd .pv-dl .a2 { --q:#55c9bd; } .kd-hd .pv-dl .a3 { --q:#f0c56f; } .kd-hd .pv-dl .a4 { --q:#b49af2; } .kd-hd .pv-dl .a5 { --q:#f08fb8; } .kd-hd .pv-dl .rn.no { fill:#13234c; stroke:#f3cd82; }
.pv-lg { list-style:none; display:flex; flex-wrap:wrap; gap:4px 18px; margin:0 0 10px !important; padding:0 !important; } .pv-lg li { display:flex; align-items:center; gap:7px; font-size:12.5px !important; color:var(--muted) !important; margin:0 !important; padding:0 !important; } .pv-lg i { width:16px; height:4px; border-radius:2px; background:var(--q,var(--b)); } .pv-lg .u { --q:var(--b); } .pv-lg .d { --q:var(--kchip); } .pv-lg .l2 { --q:var(--kfund); } .pv-lg .bd i { height:10px; opacity:.25; }
.pv-ck { list-style:none; margin:0 !important; padding:0 !important; } .pv-ck li { display:grid; grid-template-columns:14px 118px minmax(0,1fr) auto; gap:0 10px; align-items:baseline; padding:9px 0 !important; margin:0 !important; border-top:1px solid var(--line2); font-size:13.5px !important; } .pv-ck li:first-child { border-top:0; } .pv-ck i { width:9px; height:9px; border-radius:50%; background:var(--b); align-self:center; } .pv-ck .x i { background:transparent; border:2px solid var(--warn); } .pv-ck b { font-weight:600; color:var(--strong); } .pv-ck span { color:var(--muted); } .pv-ck em { font-style:normal; font-size:12px; color:var(--ytx); background:var(--ybg); border-radius:5px; padding:2px 8px; white-space:nowrap; }
.pv-sc { overflow-x:auto; -webkit-overflow-scrolling:touch; } .pv-tb, .pv-pg { width:100%; border-collapse:collapse; font-size:13.5px; } .pv-tb th, .pv-tb td, .pv-pg th, .pv-pg td { padding:9px 12px 9px 0; border:0; border-top:1px solid var(--line2); text-align:left; vertical-align:top; color:var(--text); background:none; } .pv-tb thead th, .pv-pg thead th { border-top:0; font-size:12.5px; font-weight:500; color:var(--muted); white-space:nowrap; } .pv-tb tbody th, .pv-pg tbody th { font-weight:600; color:var(--strong); } .pv-tb .r { text-align:right; white-space:nowrap; } .pv-tb tbody tr:hover, .pv-pg tbody tr:hover { background:var(--hover); } .pv-tb small, .pv-pg small { display:block; font-size:12px; font-weight:400; color:var(--muted); } .pv-tb .b { font-weight:600; color:var(--strong); }
.pv-pg td { width:21%; min-width:128px; } .pv-pg .pg { height:6px; border-radius:3px; background:var(--track); overflow:hidden; margin:6px 0 5px; } .pv-pg .pg i { display:block; height:100%; border-radius:3px; background:var(--b); min-width:2px; } .pv-pg td b { font-size:13.5px; font-weight:600; } .pv-pg .p, .pv-tb .p { color:var(--gtx); } .pv-pg .n, .pv-tb .n { color:var(--ytx); } .pv-pg .na { color:var(--faint); }
.pv-rn { list-style:none; margin:0 !important; padding:0 !important; } .pv-rn li { display:grid; grid-template-columns:92px 116px minmax(0,1fr) auto; gap:0 12px; padding:8px 0 !important; margin:0 !important; border-top:1px solid var(--line2); font-size:13px !important; align-items:baseline; } .pv-rn li:first-child { border-top:0; } .pv-rn time, .pv-rn span { color:var(--muted); } .pv-rn b { font-weight:600; color:var(--strong); } .pv-rn em { font-style:normal; color:var(--muted); font-size:12.5px; } .pv-rn .failed em { color:var(--ytx); font-weight:600; }
.pv-big { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0; margin:0 0 6px; } .pv-big div { padding:2px 18px 2px 0; } .pv-big div + div { padding-left:18px; border-left:1px solid var(--line2); } .pv-big dt { font-size:12.5px; color:var(--muted); font-weight:400; } .pv-big dd { margin:0 !important; font-size:27px; font-weight:600; line-height:1.35; letter-spacing:-.02em; color:var(--strong); } .stMarkdown .pv-big dd small { display:block; font-size:12.5px !important; font-weight:400 !important; line-height:1.5; color:var(--muted); letter-spacing:0; margin:1px 0 0; }
@media (max-width:480px) { .pv-dc text { font-size:16px; } }
@media (min-width:641px) and (max-width:1100px) { .pv-tk text, .pv-tk .a { font-size:17px; } .pv-tk .y { font-size:22px; } .pv-tk .s .b { font-size:18px; } .pv-fan text { font-size:15px; } }
@media (max-width:760px) { .pv-gt { grid-template-columns:1fr; } .pv-gt li:nth-child(2) { border-top:1px solid var(--line2); } .pv-six { grid-template-columns:repeat(3,minmax(0,1fr)); gap:5px; } .pv-six .c { padding:9px 9px 8px; } .pv-six span { font-size:12px; } .pv-six b { font-size:17px; } .pv-big { grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px 0; } .pv-big div:nth-child(odd) { padding-left:0; border-left:0; } .pv-big dd { font-size:22px; }
.pv-ck li { grid-template-columns:14px minmax(0,1fr) auto; } .pv-ck span { grid-column:2 / 4; font-size:12.5px; } .pv-ck em { grid-column:3; grid-row:1; } .pv-rn li { grid-template-columns:84px minmax(0,1fr) auto; } .pv-rn span { grid-column:2 / 4; font-size:12.5px; } .pv-dl text, .pv-dl .sm { font-size:15px; } .pv-pg td { min-width:116px; } .pv-n .pv-tk text, .pv-n .pv-tk .a { font-size:12.5px; } .pv-n .pv-tk .y { font-size:14px; } .pv-n .pv-tk .s.b { font-size:13px; } }
"""
