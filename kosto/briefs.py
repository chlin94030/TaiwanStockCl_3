"""v3.50.0 名單重點與並排比較（RC16 T13、T14）；v3.51.0 選股卡改成照片、拔河圖（共用零軸）、點開才看細節（RC17 8.3）。

重點卡只放判斷要用的七件事：名次與變動、離 240 日均線多遠、靠什麼入選、最大的反證、資料缺幾項、費後證據、占名單多少（紙上權重，不是建議部位）。沒有證據就寫「待證」，不留白也不美化。
並排比較固定同一天、同一池、同一把尺；加分向右、扣分向左，另外印出正負號，不靠顏色分辨。
"""
from __future__ import annotations

import html as _h

from . import leash as LS
from . import plates as PL

FAMS = tuple(n for n, _ in PL.FAMS)


def esc(x) -> str:
    return _h.escape(str(x if x is not None else ""), quote=True)


def short(zh: str) -> str:
    """因子中文名去掉括號裡的技術註記。"""
    return str(zh).split("(")[0].split("（")[0].strip()


def moves(now: list, prev: list) -> dict:
    """{代號: 名次變動文字}。prev 空＝沒有上一期可比，不硬寫「新進」。"""
    if not prev:
        return {t: "" for t in now}
    pos = {t: i for i, t in enumerate(prev)}
    return {t: ("新進" if t not in pos else "持平" if pos[t] == i else f"上升 {pos[t] - i}" if pos[t] > i else f"下降 {i - pos[t]}") for i, t in enumerate(now)}


def two(detail: list[dict]) -> list[dict]:
    """最大的兩個加分項。"""
    return [d for d in sorted(detail, key=lambda d: -d["contrib"]) if d["contrib"] > 0][:2]


def against(detail: list[dict]) -> dict | None:
    """最大的反證＝扣分最多的那一項；都沒有扣分就是 None。"""
    x = min(detail, key=lambda d: d["contrib"], default=None)
    return x if x and x["contrib"] < 0 else None


def summary(r: dict, evidence: str) -> dict:
    """首頁照片下面的摘要：主因兩項、最大的反證、名次變動、資料覆蓋、費後證據（RC16 T13）。"""
    b, n = against(r["detail"]), len(r["detail"])
    return {"for": "、".join(short(x["zh"]) for x in two(r["detail"])) or "沒有明顯的加分項", "ag": short(b["zh"]) if b else "模型內沒有扣分項",
            "mv": r.get("mv") or "", "cov": f"{n - int(r.get('missing') or 0)}/{n}", "ev": evidence}


def top(rows: list[dict]) -> float:
    """同一份名單共用一把尺：畫出來的項目（每檔前兩項加分、最大一項扣分）裡最大的一項＝滿格。"""
    return max((abs(float(x["contrib"])) for r in rows for x in [*two(r["detail"]), *([against(r["detail"])] if against(r["detail"]) else [])]), default=0) or 1


def bar(v: float, m: float) -> str:
    """共用零軸的一條：向右加分、向左扣分。長度＝占這把尺的比例。"""
    w = min(abs(v) / m, 1) * 50
    return f"<span class='br'><s class='{'p' if v >= 0 else 'n'}' style='{'left:50%' if v >= 0 else f'left:{50 - w:.1f}%'};width:{w:.1f}%'></s></span>"


def tug(r: dict, m: float) -> str:
    """一檔股票的拔河：前兩項加分往右、最大的一項扣分往左，零軸對齊，三張卡可以直接比長度。"""
    a, b = two(r["detail"]), against(r["detail"])
    row = lambda k, x, c="": f"<div class='r {c}'><em>{k}</em><span>{esc(short(x['zh']))} <u>{x['contrib']:+.3f}</u></span>{bar(x['contrib'], m)}</div>"      # noqa: E731
    return ("<div class='tug'>" + ("".join(row("靠" if i == 0 else "", x) for i, x in enumerate(a)) or "<div class='r'><em>靠</em><span>沒有明顯的加分項</span></div>")
            + (row("反證", b, "ag") if b else "<div class='r ag'><em>反證</em><span>模型內沒有扣分項；不代表沒有風險</span></div>") + "</div>")


def cards(rows: list[dict], evidence: str, off: bool = False, days: int = 0, asof: str = "", cost: float | None = None, held=(), other=(), other_zh: str = "", worst: str = "", photo: bool = True, start: int = 3) -> str:
    """rows＝[{t, name, sector, w, d, mv, state, detail, missing}]。前三檔用大卡，其餘一行一檔。off＝排名暫停（只回顧）。
    v3.51.0（RC17 8.3）：正面只有代號、名次變化、持有日、前兩項貢獻、一項最大反證、是否和持股重複；資料日期、權重、成本、反例點開再看。held＝你的持股代號，other＝另一個期間也選到的代號。"""
    if not rows:
        return ""
    from . import photo as F
    big, rest, m = rows[:start], rows[start:], top(rows)
    pics = F.scenes(big) if photo else []
    photo = photo and bool(pics) and all(F.has("s_" + k) for k, _ in pics)
    held, other = set(map(str, held)), set(map(str, other))
    out = []
    for i, r in enumerate(big):
        n = len(r["detail"])
        no = r.get("rank") or i + 1
        tag = [f"持有 {days} 日" if days else "", f"{other_zh}也選到，同一組訊號" if r["t"] in other and other_zh else ""]
        own = f"<b class='own'>你的持股裡已經有</b>" if r["t"] in held else ""                               # noqa: F541
        out.append(f"<div class='bk'><a class='top' href='./stock?s={esc(r['t'])}' target='_self'>" + (F.crop("s_" + pics[i][0], "", pics[i][1]) if photo else "")
                   + f"<span class='hd'><i>{no}</i><span><b>{esc(r['name'])}</b><em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em></span>" + (f"<span class='mv'>{esc(r['mv'])}</span>" if r.get("mv") else "") + "</span></a>"
                   + tug(r, m) + f"<p class='ft'>{own}{'・'.join(x for x in tag if x)}</p>"
                   + f"<details><summary>資料日期、權重、成本、反例</summary><dl><dt>資料</dt><dd>{n - int(r.get('missing') or 0)}／{n} 項有值{('，截至 ' + esc(asof)) if asof else ''}</dd><dt>費後證據</dt><dd>{esc(evidence)}</dd>"
                   + (f"<dt>占名單</dt><dd>{r['w']:.0%}（紙上權重，不是建議部位）</dd>" if r.get("w") else "") + (f"<dt>來回成本</dt><dd>約 {cost:.2%}（手續費、稅、滑價的假設）</dd>" if cost else "")
                   + (f"<dt>反例</dt><dd>{esc(worst)}</dd>" if worst else "") + f"<dt>離年線</dt><dd>{LS.glyph(r.get('d'), 150, 26)}</dd></dl></details></div>")
    li = "".join(f"<a class='rw' href='./stock?s={esc(r['t'])}' target='_self'><i>{r.get('rank') or i + start + 1}</i><b>{esc(r['name'])}<em>{esc(r['t'])}・{esc(r.get('sector') or '')}{'・你有持股' if r['t'] in held else ''}</em></b>{LS.glyph(r.get('d'), 132)}"
                 f"<span class='tg'>{duo(r, m)}</span><span>{esc('、'.join(short(x['zh']) for x in two(r['detail'])) or '—')}</span><span class='ag'>{esc(short(against(r['detail'])['zh'])) if against(r['detail']) else '—'}</span><em class='mv'>{esc(r.get('mv') or '')}</em></a>" for i, r in enumerate(rest))
    head = "<div class='rw hd'><i></i><b>其餘名次</b><span>離 240 日均線</span><span>扣分｜加分</span><span>靠什麼</span><span>最大扣分</span><em>變動</em></div>" if rest else ""
    return (f"<div class='kq-bks v2{' off' if off else ''}'>{''.join(out)}</div>" if big else "") + (f"<div class='kq-rws v2{' off' if off else ''}'>{head}{li}</div>" if rest else "")


def duo(r: dict, m: float) -> str:
    """一行版的拔河：右邊兩段是前兩項加分接起來，左邊是最大的扣分；和大卡同一把尺（接起來的長度可能超過一半，尺放大成兩項相加）。"""
    a, b = two(r["detail"]), against(r["detail"])
    k, x0, o = 2 * m, 50.0, ""
    for q, x in enumerate(a):
        w = min(abs(x["contrib"]) / k, 1) * 50
        o += f"<s class='p{' b' if q else ''}' style='left:{x0:.1f}%;width:{w:.1f}%'></s>"
        x0 += w
    if b:
        w = min(abs(b["contrib"]) / k, 1) * 50
        o += f"<s class='n' style='left:{50 - w:.1f}%;width:{w:.1f}%'></s>"
    return f"<span class='br'>{o}</span>"


def same_line(rows: list[dict], zh: str) -> str:
    """和另一個期間重複的標的只列一行，不再把同一組理由講第二次（RC17 8.3）。"""
    return ("<div class='kq-same'><b>和" + esc(zh) + f"重複的 {len(rows)} 檔，理由只寫一次</b><p>" + "　".join(f"<a href='./stock?s={esc(r['t'])}' target='_self'><i>{r['rank']}</i>{esc(r['name'])}<em>{esc(r['t'])}</em></a>" for r in rows)
            + f"</p><small>短線和中線用同一組分數，差別只在持有天數；兩邊都選到，不等於多一個理由。看理由請切到「{esc(zh)}」。</small></div>") if rows else ""


def compare(rows: list[dict]) -> str:
    """兩到三檔並排。rows 欄位同 cards。所有長條用同一把尺（這幾檔裡最大的一項＝滿格）。"""
    rows = rows[:3]
    if len(rows) < 2:
        return ""
    fam = []
    for r in rows:
        d = {n: 0.0 for n in FAMS}
        for x in r["detail"]:
            k = PL.family_of(x["factor"])
            d[k if k in d else "籌碼"] += float(x["contrib"])
        fam.append(d)
    m = max((abs(v) for d in fam for v in d.values()), default=0) or 1

    def cell(v: float) -> str:
        w = abs(v) / m * 50
        return f"<span class='br'><s style='{'left:50%' if v >= 0 else f'left:{50 - w:.1f}%'};width:{w:.1f}%' class='{'p' if v >= 0 else 'n'}'></s></span><u>{v:+.3f}</u>"
    tr = lambda h, cells, c="": f"<div class='r {c}'><div class='k'>{h}</div>" + "".join(f"<div class='c'>{x}</div>" for x in cells) + "</div>"         # noqa: E731
    out = [tr("", [f"<a href='./stock?s={esc(r['t'])}' target='_self'><i>{r['rank']}</i><b>{esc(r['name'])}</b><em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em></a>" for r in rows], "hd"),
           tr("離 240 日均線", [LS.glyph(r.get("d"), 150) for r in rows])]
    out += [tr(n, [cell(d[n]) for d in fam], "b") for n in FAMS if any(abs(d[n]) > 1e-9 for d in fam)]
    out.append(tr("總分", [f"<strong>{sum(d.values()):+.3f}</strong>" for d in fam], "sum"))
    out.append(tr("扣分最多的是", [esc(short(against(r["detail"])["zh"])) if against(r["detail"]) else "模型內沒有扣分項" for r in rows]))
    out.append(tr("資料", [f"{len(r['detail']) - int(r.get('missing') or 0)}／{len(r['detail'])} 項有值" for r in rows]))
    if any(r.get("w") for r in rows):
        out.append(tr("占名單", [f"{r['w']:.0%}" if r.get("w") else "–" for r in rows]))
    return f"<div class='kq-cmp n{len(rows)}'>{''.join(out)}</div>"


def versus(a: list[dict], b: list[dict], an: str, bn: str) -> str:
    """兩份名單對照：兩邊都有的放中間那條線，不同的分兩邊。a、b＝[{t, name}]。"""
    A, B = {x["t"] for x in a}, {x["t"] for x in b}
    f = lambda xs, other: "".join(f"<li class='{'same' if x['t'] in other else 'diff'}'><a href='./stock?s={esc(x['t'])}' target='_self'><i>{i + 1}</i>{esc(x['name'])}<em>{esc(x['t'])}</em></a></li>" for i, x in enumerate(xs))          # noqa: E731
    return (f"<div class='kq-vs'><div><h4>{esc(an)}</h4><ol>{f(a, B)}</ol></div><div class='mid'><b>{len(A & B)}</b><span>檔相同</span></div><div><h4>{esc(bn)}</h4><ol>{f(b, A)}</ol></div></div>")


def race(series: list[dict], w: int = 820, h: int = 290, both: bool = False, dates=None) -> str:
    """同日同本金：每一條都從同一天、同一筆 100 萬開始（還原價，含息、未扣成本）。series＝[{name, y（從 1 開始的淨值）, base}]，base＝比較基準（灰虛線）。
    both＝另外畫一份手機寬的；dates＝每一點的日期，有給就能滑過或點一下看那一天各是多少。"""
    big = _race(series, w, h, 52, 178, 1, dates)
    r = 12 + max((PL._tw(x["name"], 13.5) for x in series), default=0)
    return PL._both(big, _race(series, PL.PH_W, 280, 46, min(max(r, 70), 112), 2, dates), w) if both else big


def _race(series: list[dict], w: int, h: int, L: float, right: float, rows: int, dates) -> str:
    import numpy as np
    S = [{**x, "y": np.asarray(x["y"], float)} for x in series if len(x["y"]) > 2 and np.isfinite(np.asarray(x["y"], float)).all()]
    if not [x for x in S if not x.get("base")]:
        return ""
    lo, hi = min(float(x["y"].min()) for x in S), max(float(x["y"].max()) for x in S)
    pad, R_, T, B_ = (hi - lo) * .06 or .01, w - right, 14, h - 24
    X = lambda i, n: L + (R_ - L) * i / max(n - 1, 1)                                                      # noqa: E731
    Y = lambda v: T + (B_ - T) * (1 - (v - lo + pad) / (hi - lo + 2 * pad))                                # noqa: E731
    o = f"<path d='M{L} {Y(1):.1f} H{R_}' style='stroke:var(--ink);stroke-width:1'/><text class='ax' x='0' y='{Y(1) + 4:.1f}'>100 萬</text>"
    sty = (("b", 3.4, ""), ("ink", 2.6, ""), ("bad", 2.6, "stroke-dasharray:7 4"))
    ends, k, col = [], 0, []
    for x in S:
        y = x["y"]
        d = "M" + " L".join(f"{X(i, len(y)):.1f} {Y(v):.1f}" for i, v in enumerate(y))
        c, z, dash = ("faint", 2, "stroke-dasharray:2 5") if x.get("base") else sty[k % 3]
        k += 0 if x.get("base") else 1
        col.append(c)
        o += f"<path d='{d}' style='fill:none;stroke-linejoin:round;stroke-linecap:round;stroke:var(--{c});stroke-width:{z};{dash}'><title>{esc(x['name'])}：{100 * y[-1]:.1f} 萬</title></path>"
        ends.append([Y(float(y[-1])), x["name"], float(y[-1]), bool(x.get("base"))])
    ends.sort()
    for a, b in zip(ends, ends[1:]):                                                                       # 線尾直接寫名字；太近就往下推
        b[0] = max(b[0], a[0] + (21 if rows == 1 else 37))
    over = max(0, ends[-1][0] - (B_ + 6 if rows == 1 else B_ - 10))
    for y, n, v, base in ends:
        st = f"font-size:{14 if rows == 1 else 13.5}px;font-weight:{500 if base else 800};fill:var(--{'muted' if base else 'ink'})"
        num = "font-family:'Archivo';font-weight:700"
        o += (f"<text x='{R_ + 9}' y='{y - over + 5:.1f}' style='{st}'>{esc(n)} <tspan style=\"{num}\">{100 * v:.1f}</tspan> 萬</text>" if rows == 1 else
              f"<text x='{R_ + 9}' y='{y - over + 3:.1f}' style='{st}'>{esc(n)}</text><text x='{R_ + 9}' y='{y - over + 19:.1f}' style='{st}'><tspan style=\"{num}\">{100 * v:.1f}</tspan> 萬</text>")
    n = len(S[0]["y"])
    if dates is not None and all(len(x["y"]) == n for x in S) and len(dates) == n:                          # 每一欄都是感應區：滑過或點到就寫出那一天
        st = max(1, n // 40)
        for i in range(st // 2, n, st):
            o += PL._hover(max(X(i - st / 2, n), L), min(X(i + st / 2, n), R_), T, B_, X(i, n), [f"{dates[i]:%Y/%m/%d}", *[f"{x['name']} {100 * x['y'][i]:.1f} 萬" for x in S]], w, [(Y(x["y"][i]), c) for x, c in zip(S, col)])
    return f"<svg viewBox='0 0 {w} {h}' role='img' aria-label='同日同本金的走勢：{'、'.join(esc(x[1]) + f' {100 * x[2]:.1f} 萬' for x in ends)}'>{o}</svg>"