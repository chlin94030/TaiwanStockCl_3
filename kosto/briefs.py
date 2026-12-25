"""v3.50.0 名單重點與並排比較（RC16 T13、T14）。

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


def cards(rows: list[dict], evidence: str, off: bool = False) -> str:
    """rows＝[{t, name, sector, w, d, mv, state, detail, missing}]。前三檔用大卡，其餘一行一檔。off＝排名暫停（只回顧）。"""
    if not rows:
        return ""
    big, rest = rows[:3], rows[3:]
    out = []
    for i, r in enumerate(big):
        a, b = two(r["detail"]), against(r["detail"])
        n = len(r["detail"])
        out.append(f"<a class='bk' href='./stock?s={esc(r['t'])}' target='_self'><div class='hd'><i>{i + 1}</i><div><b>{esc(r['name'])}</b><em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em></div>"
                   + (f"<span class='mv'>{esc(r['mv'])}</span>" if r.get("mv") else "") + "</div>" + LS.glyph(r.get("d"), 170, 30, label="離年線")
                   + "<dl><dt>靠什麼</dt><dd>" + ("<br>".join(f"{esc(short(x['zh']))} <u>{x['contrib']:+.3f}</u>" for x in a) or "沒有明顯的加分項") + "</dd>"
                   + "<dt>反證</dt><dd>" + (f"{esc(short(b['zh']))} <u>{b['contrib']:+.3f}</u>" if b else "模型內沒有扣分項；不代表沒有風險") + "</dd>"
                   + f"<dt>資料</dt><dd>{n - int(r.get('missing') or 0)}／{n} 項有值</dd><dt>費後證據</dt><dd>{esc(evidence)}</dd>"
                   + (f"<dt>占名單</dt><dd>{r['w']:.0%}</dd>" if r.get("w") else "") + "</dl></a>")
    li = "".join(f"<a class='rw' href='./stock?s={esc(r['t'])}' target='_self'><i>{i + 4}</i><b>{esc(r['name'])}<em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em></b>{LS.glyph(r.get('d'), 132)}"
                 f"<span>{esc('、'.join(short(x['zh']) for x in two(r['detail'])) or '—')}</span><span class='ag'>{esc(short(against(r['detail'])['zh'])) if against(r['detail']) else '—'}</span><em class='mv'>{esc(r.get('mv') or '')}</em></a>" for i, r in enumerate(rest))
    head = "<div class='rw hd'><i></i><b>其餘名次</b><span>離 240 日均線</span><span>靠什麼</span><span>反證</span><em>變動</em></div>" if rest else ""
    return f"<div class='kq-bks{' off' if off else ''}'>{''.join(out)}</div>" + (f"<div class='kq-rws{' off' if off else ''}'>{head}{li}</div>" if rest else "")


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

    def bar(v: float) -> str:
        w = abs(v) / m * 50
        return f"<span class='br'><s style='{'left:50%' if v >= 0 else f'left:{50 - w:.1f}%'};width:{w:.1f}%' class='{'p' if v >= 0 else 'n'}'></s></span><u>{v:+.3f}</u>"
    tr = lambda h, cells, c="": f"<div class='r {c}'><div class='k'>{h}</div>" + "".join(f"<div class='c'>{x}</div>" for x in cells) + "</div>"         # noqa: E731
    out = [tr("", [f"<a href='./stock?s={esc(r['t'])}' target='_self'><i>{r['rank']}</i><b>{esc(r['name'])}</b><em>{esc(r['t'])}・{esc(r.get('sector') or '')}</em></a>" for r in rows], "hd"),
           tr("離 240 日均線", [LS.glyph(r.get("d"), 150) for r in rows])]
    out += [tr(n, [bar(d[n]) for d in fam], "b") for n in FAMS if any(abs(d[n]) > 1e-9 for d in fam)]
    out.append(tr("總分", [f"<strong>{sum(d.values()):+.3f}</strong>" for d in fam], "sum"))
    out.append(tr("最大的反證", [esc(short(against(r["detail"])["zh"])) if against(r["detail"]) else "模型內沒有扣分項" for r in rows]))
    out.append(tr("資料", [f"{len(r['detail']) - int(r.get('missing') or 0)}／{len(r['detail'])} 項有值" for r in rows]))
    if any(r.get("w") for r in rows):
        out.append(tr("占名單", [f"{r['w']:.0%}" if r.get("w") else "–" for r in rows]))
    return f"<div class='kq-cmp n{len(rows)}'>{''.join(out)}</div>"


def versus(a: list[dict], b: list[dict], an: str, bn: str) -> str:
    """兩份名單對照：兩邊都有的放中間那條線，不同的分兩邊。a、b＝[{t, name}]。"""
    A, B = {x["t"] for x in a}, {x["t"] for x in b}
    f = lambda xs, other: "".join(f"<li class='{'same' if x['t'] in other else 'diff'}'><a href='./stock?s={esc(x['t'])}' target='_self'><i>{i + 1}</i>{esc(x['name'])}<em>{esc(x['t'])}</em></a></li>" for i, x in enumerate(xs))          # noqa: E731
    return (f"<div class='kq-vs'><div><h4>{esc(an)}</h4><ol>{f(a, B)}</ol></div><div class='mid'><b>{len(A & B)}</b><span>檔相同</span></div><div><h4>{esc(bn)}</h4><ol>{f(b, A)}</ol></div></div>")
