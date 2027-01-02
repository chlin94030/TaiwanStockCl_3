"""v3.57.0 找標的各頁的畫面：線型與策略、綜合評分、跌深反彈。

使用者 2027-01-01：「找標的頁面的各種選股策略細頁面更加精緻，更圖像化呈現」。
只排版，不計算：線型定義與回測在 kosto/screens.py，綜合分在 kosto/composite.py，跌深反彈在 kosto/quality_rebound.py。
規矩：先畫圖、再給數字、文字放最後；紅綠只給漲跌，準不準用藍與琥珀。"""
from __future__ import annotations

import html as _h
import math
import re

import numpy as np

from . import glyphs as GL
from . import read as RD
from . import screens as SC

ORDER = {"有參考價值": 0, "只在多頭市場有用": 1, "只在空頭市場有用": 1, "跟擲硬幣差不多": 2, "樣本不足": 3, "方向相反": 4}
SAY = {"有參考價值": ("說得準", "ok"), "方向相反": ("常說反", "bad"), "跟擲硬幣差不多": ("像擲硬幣", ""), "樣本不足": ("樣本太少", ""), "只在多頭市場有用": ("只在多頭有用", "part"), "只在空頭市場有用": ("只在空頭有用", "part")}


def esc(x) -> str:
    return _h.escape(str(x))


def ok(v) -> bool:
    return v is not None and isinstance(v, (int, float, np.floating)) and math.isfinite(v)


def pp(v, d: int = 1) -> str:
    if not ok(v):
        return "–"
    x = f"{100 * v:+.{d}f}"
    return x[1:] if not x.strip("+-0.") else x.replace("-", "−")


def word(row: dict | None) -> tuple[str, str]:
    """回測結論的白話：（說法, 等級）。"""
    return SAY.get(SC.verdict(row)[0], ("像擲硬幣", "")) if row else ("還沒回測", "")


def small_chart(win: dict | None) -> str:
    """卡片裡的 60 日圖：電腦一張、手機一張（窄的那張另外畫，字才不會縮到看不清楚）。"""
    return f"<div class='pv-w'>{RD.chart(win, 320, 192, 11.5)}</div><div class='pv-n'>{RD.chart(win, 262, 184, 11)}</div>" if win else ""


def name(k: str) -> str:
    return SC.SCREENS[k][0].split("（")[0]


# ------------------------------------------------------------------ 線型：全部策略一張圖
def gallery(keys: list[str], cnt: dict, rows: dict, sel: str = "") -> str:
    """每一種策略一格：長什麼樣子、今天幾檔、過去準不準。點一格看細節。"""
    li = ""
    for k in keys:
        w, t = word(rows.get(k))
        n = cnt.get(k, 0)
        li += (f"<li class='{'on' if k == sel else ''}{'' if n else ' no'}'><a href='./screens?k={k}' target='_self' aria-label='{esc(name(k))}，今天 {n} 檔，{w}'>{GL.svg(k, esc(name(k)))}<b>{esc(name(k))}</b><span><em>{n}</em> 檔<i class='{t}'>{w}</i></span></a></li>")
    return f"<ol class='sv-g'>{li}</ol>"


def glossary(keys: list[str], rows: dict) -> str:
    """型態小字典：一格一種，圖在左、定義與準不準在右。"""
    li = ""
    for k in keys:
        w, t = word(rows.get(k))
        r = rows.get(k) or {}
        num = f"20 天後比大盤 {pp(r.get('ex20'))} 點，贏 {r['hit20']:.0%}" if ok(r.get("ex20")) and ok(r.get("hit20")) else f"只出現 {r.get('n20', 0)} 次"
        li += f"<li><a href='./screens?k={k}' target='_self'>{GL.svg(k, esc(name(k)))}<div><b>{esc(name(k))}<small>{'偏多' if SC.SCREENS[k][1] == 'bull' else '偏空'}</small></b><p>{esc(SC.SCREENS[k][3])}</p><span><i class='{t}'>{w}</i>{num}</span></div></a></li>"
    return f"<ul class='sv-x'>{li}</ul>"


def _div(zh: str, v, m: float, good: int = 1, note: str = "") -> str:
    """左右長條：往右＝多、往左＝少；顏色只分「方向對不對」。"""
    if not ok(v):
        return f"<li><span>{esc(zh)}</span><i></i><b>–</b></li>"
    return f"<li><span>{esc(zh)}</span><i><u class='{'p' if v >= 0 else 'n'}{' ok' if v * good > 0 else ''}' style='width:{50 * min(1, abs(v) / m):.1f}%'></u></i><b>{pp(v)}</b>{f'<em>{esc(note)}</em>' if note else ''}</li>"


def detail(k: str, n: int, row: dict | None, days: str = "") -> str:
    """一種策略的細節：示意圖、定義、三個數字、穩不穩。"""
    nm, side, grp, desc = SC.SCREENS[k]
    s = 1 if side == "bull" else -1
    w, t = word(row)
    hd = (f"<div class='a'><div class='pic'>{GL.svg(k, esc(nm))}</div><p>{'偏多' if s > 0 else '偏空'}　{esc(SC.GROUP_ZH.get(grp, grp))}</p></div>")
    if not row or not ok(row.get("ex20")):
        return f"<section class='sv-d'>{hd}<div class='b'><h3>{esc(nm)}<small>今天 {n} 檔</small></h3><p class='ds'>{esc(desc)}</p><p class='say'>過去兩年樣本太少，還不能說準不準。</p></div></section>"
    ex, hit, nn, tt = row["ex20"], row.get("hit20"), row.get("n20", 0), row.get("t20")
    right = ex * s > 0
    say = {"說得準": "過去兩年這個訊號說得準", "常說反": "過去兩年，出現之後常常相反", "像擲硬幣": "過去兩年看不出用處，和擲硬幣差不多", "樣本太少": "樣本太少，還不能下結論"}.get(w, f"過去兩年{w}")
    vals = [row.get(q) for q in ("ex5", "ex20", "ex_a20", "ex_b20", "ex_up20", "ex_dn20")]
    m = max([abs(v) for v in vals if ok(v)] or [.01]) * 1.1
    bars = "".join(_div(zh, v, m, s) for zh, v in zip(("5 天後", "20 天後", "前一年", "後一年", "大盤多頭時", "大盤空頭時"), vals))
    num = (f"<dl><div><dt>20 天後比大盤</dt><dd class='{'g' if right else 'b'}'>{pp(ex)}<small>點</small></dd></div><div><dt>贏大盤的比例</dt><dd>{hit:.0%}</dd></div><div><dt>過去兩年出現</dt><dd>{nn:,}<small>次</small></dd></div></dl>" if ok(hit) else "")
    return (f"<section class='sv-d'>{hd}<div class='b'><h3>{esc(nm)}<small>今天 {n} 檔</small></h3><p class='ds'>{esc(desc)}</p><p class='say {t}'>{say}</p>{num}</div>"
            f"<div class='c'><div class='h'>穩不穩：平均比大盤多（少）幾點</div><ul>{bars}</ul><p>{'偏多訊號，長條往右才算說對。' if s > 0 else '偏空訊號，長條往左才算說對。'}隔天開盤買；t 值 {f'{tt:+.1f}'.replace('-', '−') if ok(tt) else '–'}，絕對值 2 以上才算數。</p></div></section>")


def funnel(xs: list[tuple[str, int]]) -> str:
    """選股漏斗（v3.58.0）：從全部上市櫃一路篩到名單，每一關剩幾檔。寬度用平方根，小的那幾關才看得到。"""
    xs = [(a, int(b)) for a, b in xs]
    m = max((b for _, b in xs), default=0)
    if m <= 0:
        return ""
    li = "".join(f"<li class='{'z' if b == 0 else ''}'><span>{esc(a)}</span><i><u style='width:{100 * (b / m) ** .5:.1f}%'></u></i><b>{b:,}<small>檔</small></b></li>" for a, b in xs)
    return f"<section class='sv-fn'><h4>怎麼篩出來的</h4><ol>{li}</ol></section>"


def scatter(rows: dict, w: int = 700, h: int = 400, fs: float = 13.4) -> str:
    """每一種線型一個點：右上＝說得準，左下＝說反了。偏空訊號先把方向轉過來再畫。"""
    pt = []
    for k, r in rows.items():
        if k not in SC.SCREENS or not ok(r.get("ex20")) or not ok(r.get("hit20")):
            continue
        s = 1 if SC.SCREENS[k][1] == "bull" else -1
        pt.append((k, s * r["ex20"] * 100, 50 + s * (r["hit20"] * 100 - 50), r.get("n20", 0), word(r)[1], s))
    if len(pt) < 4:
        return ""
    my = max(1.0, max(abs(q[1]) for q in pt)) * 1.18
    mx = max(4.0, max(abs(q[2] - 50) for q in pt)) * 1.15
    L, R, T, D = fs * 3.4, 12, 14, fs * 3
    X, Y = (lambda v: L + (v - 50 + mx) / (2 * mx) * (w - L - R)), (lambda v: T + (my - v) / (2 * my) * (h - T - D))
    o = f"<rect class='q1' x='{X(50):.1f}' y='{T}' width='{w - R - X(50):.1f}' height='{Y(0) - T:.1f}'/><rect class='q3' x='{L:.1f}' y='{Y(0):.1f}' width='{X(50) - L:.1f}' height='{h - D - Y(0):.1f}'/>"
    for v in RD.ticks(-my, my, 4):
        o += f"<path class='g' d='M{L:.1f} {Y(v):.1f}H{w - R}'/><text class='a' x='{L - 6:.1f}' y='{Y(v) + fs * .35:.1f}' text-anchor='end'>{f'{v:+g}'.replace('-', '−') if abs(v) > 1e-9 else '0'}</text>"
    for v in RD.ticks(50 - mx, 50 + mx, 4):
        o += f"<text class='a' x='{X(v):.1f}' y='{h - D + fs * 1.4:.1f}' text-anchor='middle'>{v:g}%</text>"
    o += f"<path class='z' d='M{X(50):.1f} {T}V{h - D}M{L:.1f} {Y(0):.1f}H{w - R}'/><text class='c' x='{w - R - 8}' y='{T + fs * 1.3:.1f}' text-anchor='end'>說得準</text><text class='c' x='{L + 8:.1f}' y='{h - D - 8:.1f}'>說反了</text><text class='a' x='{w - R}' y='{h - 3}' text-anchor='end'>贏大盤的比例</text>"
    top = max(q[3] for q in pt) or 1
    use = []
    for k, y, x, n, t, s in sorted(pt, key=lambda q: -q[3]):
        r = 4 + 9 * math.sqrt(n / top)
        cx, cy = X(x), Y(y)
        shp = f"<circle cx='{cx:.1f}' cy='{cy:.1f}' r='{r:.1f}'/>" if s > 0 else f"<rect x='{cx - r * .88:.1f}' y='{cy - r * .88:.1f}' width='{r * 1.76:.1f}' height='{r * 1.76:.1f}' transform='rotate(45 {cx:.1f} {cy:.1f})' rx='1.5'/>"
        o += f"<g class='pt {t or 'no'}'><title>{esc(name(k))}（{'偏多' if s > 0 else '偏空'}）：20 天後比大盤 {f'{s * y:+.1f}'.replace('-', '−')} 點，贏大盤 {50 + s * (x - 50):.0f}%，{n:,} 次</title>{shp}</g>"
        use.append((k, cx, cy, r, t, abs(y)))
    box: list[tuple] = [(cx - r, cy - r, cx + r, cy + r) for _, cx, cy, r, *_ in use]
    for k, cx, cy, r, t, y in sorted(use, key=lambda q: (q[4] not in ("ok", "bad"), -q[5]))[: 12 if w > 500 else 6]:
        nm = name(k)
        tw = sum(fs if ord(c) > 255 else fs * .6 for c in nm)
        for dx, dy, an in ((r + 5, fs * .35, "start"), (-r - 5, fs * .35, "end"), (0, -r - 5, "middle"), (0, r + fs + 2, "middle")):
            x0 = cx + dx - (tw if an == "end" else tw / 2 if an == "middle" else 0)
            b = (x0, cy + dy - fs * .9, x0 + tw, cy + dy + fs * .2)
            if b[0] < L or b[2] > w - R or b[1] < T or b[3] > h - D or any(b[0] < q[2] and b[2] > q[0] and b[1] < q[3] and b[3] > q[1] for q in box if q[:2] != (cx - r, cy - r)):
                continue
            box.append(b)
            o += f"<text class='n {t}' x='{cx + dx:.1f}' y='{cy + dy:.1f}' text-anchor='{an}'>{esc(nm)}</text>"
            break
    return f"<svg class='sv-s' viewBox='0 0 {w} {h}' style='--fs:{fs}px' role='img' aria-label='每一種線型過去兩年說得準不準的散布圖'>{o}</svg>"


def truth(rows: dict) -> str:
    """線型的秘密：散布圖＋三堆名單（說得準、只在某種大盤有用、說反了）。"""
    v = {k: word(r) for k, r in rows.items() if k in SC.SCREENS}
    ls = lambda t: sorted((k for k in v if v[k][1] == t), key=lambda k: -abs(rows[k].get("ex20") or 0))                     # noqa: E731
    li = lambda ks: "".join(f"<li><a href='./screens?k={k}' target='_self'>{esc(name(k))}</a><em>{pp(rows[k].get('ex20'))} 點</em></li>" for k in ks[:8]) or "<li class='no'>沒有</li>"                     # noqa: E731
    a, b, c = ls("ok"), ls("part"), ls("bad")
    rest = len(v) - len(a) - len(b) - len(c)
    ti = f"{len(v)} 種線型與策略裡，只有 {len(a)} 種過去兩年說得準" if a else f"{len(v)} 種線型與策略，過去兩年沒有一種說得準"
    return (f"<figure class='sv-t'><h4>{ti}</h4><div class='x'><div><div class='pv-w'>{scatter(rows)}</div><div class='pv-n'>{scatter(rows, 330, 330, 12.5)}</div>"
            f"<div class='lg'><span><i class='o'></i>偏多訊號</span><span><i class='d'></i>偏空訊號</span><span>越大＝出現越多次</span></div></div>"
            f"<div class='y'><div class='ok'><b>說得準</b><ul>{li(a)}</ul></div><div class='part'><b>只在某種大盤有用</b><ul>{li(b)}</ul></div><div class='bad'><b>常說反</b><ul>{li(c)}</ul></div><p>其餘 {rest} 種和擲硬幣差不多，或樣本太少。</p></div></div>"
            f"<figcaption>直軸：20 個交易日後，比同一天全市場平均多幾個百分點。偏空訊號已經把方向轉過來，所以往上都是說對。</figcaption></figure>")


def matches(rows: list[dict], side: str = "bull") -> str:
    """今天符合的股票：名稱、60 日走勢、今天漲跌、也符合什麼。rows＝[{t, name, sector, trend, px, r1, tags}]。"""
    li = "".join(f"<li><div class='n'><a href='./stock?s={esc(q['t'])}' target='_self'>{esc(q['name'])}<small>{esc(q['t'])}</small></a><span>{q['tags'] or esc(q['sector'])}</span></div>{q['trend']}<div class='v'><b>{esc(q['px'])}</b><small class='{RD.cls(q['r1'])}'>{RD.pct(q['r1'])}</small></div></li>" for q in rows)
    return f"<ul class='hv-m sv-m'>{li}</ul>" if rows else ""


# ------------------------------------------------------------------ 綜合評分：一檔一張卡
def tick(v: float) -> str:
    """台股價位：照升降單位四捨五入，和頁面上其他價格同一套寫法。"""
    from . import ui
    return re.sub(r"<[^>]+>", "", str(ui.price(v)))


def ladder(px, stop7, ma20, cap, w: int = 340, h: int = 92, fs: float = 12) -> str:
    """價位階梯：停損、月線、現價、追價上限排在同一條線上，一眼看出離哪裡近。"""
    v = [(stop7, "跌 7%", 1), (ma20, "月線", 1), (px, "收盤", 0), (cap, "追價上限", 0)]
    v = [q for q in v if ok(q[0]) and q[0] > 0]
    if len(v) < 3 or not ok(px):
        return ""
    lo, hi = min(q[0] for q in v), max(q[0] for q in v)
    pad = (hi - lo) * .12 or hi * .02
    X = lambda p: 14 + (p - lo + pad) / (hi - lo + 2 * pad) * (w - 28)                        # noqa: E731
    y = h / 2
    a = X(max(stop7, lo)) if ok(stop7) else 14
    z = X(cap) if ok(cap) else w - 14
    o = f"<path class='t0' d='M14 {y}H{w - 14}'/><path class='t1' d='M{a:.1f} {y}H{z:.1f}'/>"
    for r in (0, 1):
        xs = sorted([(X(p), p, zh) for p, zh, k in v if k == r])
        lb = [x for x, *_ in xs]
        for i in range(1, len(lb)):                                              # 同一排的字太近就往兩邊推開
            g = 66 - (lb[i] - lb[i - 1])
            if g > 0:
                lb[i - 1], lb[i] = lb[i - 1] - g / 2, lb[i] + g / 2
        if lb:
            sh = max(0, 32 - lb[0]) - max(0, lb[-1] - (w - 32))
            lb = [q + sh for q in lb]
        for (x, p, zh), tx in zip(xs, lb):
            c = "me" if zh == "收盤" else ""
            y1, y2 = (y - fs * 1.9, y - fs * .75) if r == 0 else (y + fs * 1.55, y + fs * 2.7)
            o += f"<text class='a' x='{tx:.1f}' y='{y1:.1f}' text-anchor='middle'>{zh}</text><text class='b {c}' x='{tx:.1f}' y='{y2:.1f}' text-anchor='middle'>{tick(p)}</text>"
    for p, zh, _ in v:
        o += f"<circle class='{'me' if zh == '收盤' else ''}' cx='{X(p):.1f}' cy='{y}' r='{6 if zh == '收盤' else 4}'/>"
    return f"<svg class='sv-l' viewBox='0 0 {w} {h}' style='--fs:{fs}px' role='img' aria-label='{'、'.join(f'{zh} {tick(p)}' for p, zh, _ in v)}'>{o}</svg>"


def ladders(*a) -> str:
    """價位階梯的電腦版與手機版。"""
    x = ladder(*a)
    return f"<div class='pv-w'>{x}</div><div class='pv-n'>{ladder(*a, w=262, h=96, fs=11.5)}</div>" if x else ""


def families(fam: dict, zh: dict, color: dict, top: int = 8) -> str:
    """八族分數由高到低：長條滿格＝100，中間那條線＝全市場一半。"""
    xs = sorted(((f, float(v)) for f, v in fam.items() if ok(v)), key=lambda q: -q[1])[:top]
    return "<ul class='sv-f'>" + "".join(f"<li><span>{esc(zh.get(f, f))}</span><i><u style='width:{max(1, min(100, v)):.0f}%;background:{color.get(f, 'var(--b)')}'></u></i><b>{v:.0f}</b></li>" for f, v in xs) + "</ul>" if xs else ""


def score_card(r: dict) -> str:
    """綜合分的一檔：分數、60 日走勢（有刻度）、八族長條、價位階梯。r＝{t, name, sector, score, rank, px, r1, chart, fam, prices, tags}。"""
    return (f"<li><header><div><a href='./stock?s={esc(r['t'])}' target='_self'><b>{esc(r['name'])}</b><small>{esc(r['t'])}</small></a><span>{esc(r['sector'])}</span></div><div class='s'><b>{r['score']:.0f}</b><span>第 {r['rank'] or '–'} 名</span></div></header>"
            f"<div class='p'><b>{esc(r['px'])}</b><em class='{RD.cls(r['r1'])}'>{RD.pct(r['r1'], 2)}</em>{r['tags']}</div>{r['chart']}<div class='h'>強在哪、弱在哪<small>滿分 100，中線＝一半</small></div>{r['fam']}<div class='h'>價位在哪<small>{esc(r['note'])}</small></div>{r['prices']}</li>")


def score_cards(rows: list[dict]) -> str:
    return "<ol class='sv-c'>" + "".join(score_card(r) for r in rows) + "</ol>" if rows else ""


def ranks(rows: list[dict], T: float) -> str:
    """綜合分排名：一列一檔。分數、和上次比、60 日走勢、八族小柱、強項弱項。"""
    li = ""
    for r in rows:
        d = r["delta"]
        dt = "" if d is None else f"<small>{'比上次 ' + f'{d:+.1f}'.replace('-', '−') if abs(d) >= .05 else '和上次一樣'}</small>"
        li += (f"<li><em>{r['rank']}</em><div class='n'><a href='./stock?s={esc(r['t'])}' target='_self'>{esc(r['name'])}<small>{esc(r['t'])}</small></a><span>{esc(r['sector'])}</span></div><div class='sc{' ok' if r['pass'] else ''}'><b>{r['score']:.1f}</b>{dt}</div>{r['trend']}"
               f"<div class='fb'>{r['bars']}</div><div class='wy'><span>{r['why']}</span>{r['tags']}</div><div class='v'><b>{esc(r['px'])}</b><small class='{RD.cls(r['r1'])}'>{RD.pct(r['r1'], 2)}</small></div></li>")
    return f"<ul class='sv-r'>{li}</ul>" if li else ""


# ------------------------------------------------------------------ 跌深反彈
def rebound_cards(rows: list[dict]) -> str:
    """一檔一張：走勢圖標出高點與低點、跌多深、彈多少、品質與展望。"""
    li = ""
    for r in rows:
        q = "".join(f"<li><span>{a}</span><i><u style='width:{100 * v:.0f}%'></u></i><b>{100 * v:.0f}</b></li>" for a, v in (("品質", r["quality"]), ("展望", r["outlook"])) if ok(v))
        li += (f"<li><header><div><a href='./stock?s={esc(r['t'])}' target='_self'><b>{esc(r['name'])}</b><small>{esc(r['t'])}</small></a><span>{esc(r['sector'])}</span></div><div class='s'><span>中線模型<br>{esc(r['rank'])}</span></div></header>"
               f"<dl><div><dt>離 60 日高點</dt><dd class='{RD.cls(r['dd60'])}'>{RD.pct(r['dd60'])}</dd></div><div><dt>從 10 日低點彈</dt><dd class='{RD.cls(r['bounce'])}'>{RD.pct(r['bounce'])}</dd></div><div><dt>近 20 日</dt><dd class='{RD.cls(r['r20'])}'>{RD.pct(r['r20'])}</dd></div></dl>{r['chart']}<ul class='sv-f q'>{q}</ul></li>")
    return f"<ol class='sv-c rb'>{li}</ol>" if li else ""


def variants(rows: list[tuple]) -> str:
    """每多加一個條件有沒有變好：5、20、60 天各一欄長條。rows＝[(條件, 平均檔數, [(超額, 勝率)…], 次數, 是否目前這組)]。"""
    m = [max([abs(q[2][k][0]) for q in rows if len(q[2]) > k and ok(q[2][k][0])] or [.01]) * 1.1 for k in range(3)]            # 每一欄自己的尺，欄內才比長短
    li = ""
    for zh, n, xs, k, me in rows:
        c = "".join(f"<div><i><u class='{'p' if ok(v) and v >= 0 else 'n'}{' ok' if ok(v) and v > 0 else ''}' style='width:{50 * abs(v) / m[q] if ok(v) else 0:.1f}%'></u></i><b>{pp(v, 2)}</b><small>{f'{w:.0%}' if ok(w) else '–'} 贏</small></div>" for q, (v, w) in enumerate(xs))
        li += f"<li class='{'on' if me else ''}'><span><b>{esc(zh)}</b><small>平均 {n:.0f} 檔，{k} 次</small></span>{c}</li>"
    return f"<div class='sv-v'><div class='hd'><span>條件</span><span>5 天後</span><span>20 天後</span><span>60 天後</span></div><ul>{li}</ul></div>"


CSS = """
.sv-fn { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:14px 20px 10px; margin:0 0 16px; } .stMarkdown .sv-fn h4 { margin:0 0 4px !important; padding:0 !important; font-size:14.5px !important; font-weight:600 !important; color:var(--strong) !important; } .stMarkdown .sv-fn ol { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .sv-fn li { display:grid; grid-template-columns:118px minmax(0,1fr) 74px; gap:0 14px; align-items:center; margin:0 !important; padding:4px 0 !important; font-size:13px !important; color:var(--text); } .sv-fn i { display:flex; justify-content:center; height:20px; } .sv-fn u { display:block; height:100%; border-radius:4px; background:var(--b); opacity:.28; text-decoration:none; } .sv-fn li:nth-child(3) u { opacity:.55; } .sv-fn li:nth-child(4) u { opacity:.75; } .sv-fn li:nth-child(5) u { opacity:1; } .sv-fn b { text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .sv-fn small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:2px; } .sv-fn li.z { color:var(--muted); } @media (max-width:520px) { .sv-fn li { grid-template-columns:96px minmax(0,1fr) 64px; gap:0 10px; } .sv-fn { padding:12px 16px 9px; } }
/* ================= v3.57.0 找標的各頁 ================= */
.stMarkdown ol.sv-g { list-style:none; display:grid; grid-template-columns:repeat(auto-fill,minmax(138px,1fr)); gap:10px; width:100% !important; margin:4px 0 18px !important; padding:0 !important; } .sv-g > li { margin:0 !important; padding:0 !important; min-width:0; } .stMarkdown .sv-g a { display:block; height:100%; box-sizing:border-box; padding:10px 12px 9px; background:var(--panel); border:1px solid var(--edge); border-radius:12px; text-decoration:none !important; color:var(--text) !important; transition:border-color .15s; } .sv-g a:hover { border-color:var(--b); } .stMarkdown .sv-g .on a { border-color:var(--b); box-shadow:0 0 0 2px color-mix(in srgb,var(--b) 22%,transparent); } .sv-g .gl { height:62px; width:auto; margin:0 auto 6px; } .sv-g b { display:block; font-size:13.5px; font-weight:600; line-height:1.35; color:var(--strong); min-height:1.35em; } .sv-g span { display:flex; align-items:baseline; gap:4px; font-size:12px; color:var(--muted); margin-top:2px; } .sv-g em { font-style:normal; font-size:16px; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .sv-g .no em { color:var(--faint); font-weight:400; } .sv-g .no .gl { opacity:.45; } .sv-g i { font-style:normal; margin-left:auto; padding:0 6px; border-radius:4px; font-size:11.5px; line-height:1.7; background:var(--panel2); color:var(--muted); } .sv-g i.ok { background:var(--gbg); color:var(--gtx); } .sv-g i.bad { background:var(--ybg); color:var(--ytx); } .sv-g i.part { border:1px solid var(--gline); background:none; color:var(--gtx); }
.stMarkdown ul.sv-x { list-style:none; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; width:100% !important; margin:0 0 16px !important; padding:0 !important; } .sv-x li { margin:0 !important; padding:0 !important; } .stMarkdown .sv-x a { display:grid; grid-template-columns:112px minmax(0,1fr); gap:16px; align-items:center; height:100%; box-sizing:border-box; padding:12px 16px; background:var(--panel); border:1px solid var(--edge); border-radius:12px; color:var(--text) !important; text-decoration:none !important; } .sv-x a:hover { border-color:var(--b); } .sv-x b { font-size:14.5px; font-weight:600; color:var(--strong); } .stMarkdown .sv-x small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:8px; } .stMarkdown .sv-x p { margin:1px 0 4px !important; font-size:12.5px !important; line-height:1.55 !important; color:var(--text) !important; } .sv-x span { font-size:12px; color:var(--muted); } .sv-x i { font-style:normal; margin-right:8px; padding:1px 7px; border-radius:4px; font-size:11.5px; background:var(--panel2); } .sv-x i.ok { background:var(--gbg); color:var(--gtx); } .sv-x i.bad { background:var(--ybg); color:var(--ytx); } .sv-x i.part { border:1px solid var(--gline); background:none; color:var(--gtx); } @media (max-width:760px) { .stMarkdown ul.sv-x { grid-template-columns:1fr; gap:8px; } .stMarkdown .sv-x a { grid-template-columns:92px minmax(0,1fr); gap:12px; padding:10px 12px; } }
.sv-d { display:grid; grid-template-columns:200px minmax(0,1.15fr) minmax(0,1fr); gap:18px 28px; align-items:start; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:18px 22px; margin:0 0 14px; } .sv-d .pic { background:var(--panel2); border-radius:12px; padding:16px 14px; } .stMarkdown .sv-d p { margin:0 !important; font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; } .stMarkdown .sv-d .a > p { margin-top:8px !important; text-align:center; } .stMarkdown .sv-d h3 { margin:0 !important; padding:0 !important; font-size:20px !important; font-weight:600 !important; line-height:1.4 !important; color:var(--strong) !important; font-family:var(--sans,inherit) !important; } .stMarkdown .sv-d h3 small { font-size:13px !important; font-weight:400; color:var(--muted); margin-left:10px; white-space:nowrap; } .stMarkdown .sv-d p.ds { font-size:14px !important; color:var(--text) !important; margin:4px 0 10px !important; } .stMarkdown .sv-d p.say { display:inline-block; padding:3px 11px; border-radius:7px; font-size:13.5px !important; font-weight:600; background:var(--panel2); color:var(--text) !important; } .stMarkdown .sv-d p.say.ok, .stMarkdown .sv-d p.say.part { background:var(--gbg); color:var(--gtx) !important; } .stMarkdown .sv-d p.say.bad { background:var(--ybg); color:var(--ytx) !important; } .sv-d dl { display:flex; flex-wrap:wrap; gap:6px 30px; margin:12px 0 0; } .sv-d dt { font-size:12px; font-weight:400; color:var(--muted); } .stMarkdown .sv-d dd { margin:0 !important; font-size:24px; font-weight:600; line-height:1.25; letter-spacing:-.01em; color:var(--strong); font-variant-numeric:tabular-nums; } .sv-d dd.g { color:var(--b); } .sv-d dd.b { color:var(--warn); } .stMarkdown .sv-d dd small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:3px; }
.sv-d .c .h, .sv-c .h { font-size:13px; font-weight:600; color:var(--strong); margin:0 0 4px; } .stMarkdown .sv-c .h small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:8px; } .stMarkdown .sv-d .c ul { list-style:none; width:100% !important; margin:0 0 6px !important; padding:0 !important; } .sv-d .c li { display:grid; grid-template-columns:76px minmax(0,1fr) 44px; gap:12px; align-items:center; margin:0 !important; padding:3px 0 !important; font-size:12.5px !important; color:var(--muted); } .sv-d .c li b { text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .sv-d .c li i, .sv-v i { position:relative; display:block; height:14px; background:linear-gradient(var(--faint),var(--faint)) 50% 0 / 1px 100% no-repeat; } .sv-d .c li u, .sv-v u { position:absolute; top:3px; height:8px; border-radius:3px; background:var(--warn); } .sv-d .c li u.p, .sv-v u.p { left:50%; } .sv-d .c li u.n, .sv-v u.n { right:50%; } .sv-d .c li u.ok, .sv-v u.ok { background:var(--b); }
.stMarkdown figure.sv-t { margin:0 0 16px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:18px 22px 14px; } .stMarkdown .sv-t h4 { margin:0 0 10px !important; padding:0 !important; font-size:17px !important; font-weight:600 !important; color:var(--strong) !important; } .sv-t .x { display:grid; grid-template-columns:minmax(0,1.5fr) minmax(0,1fr); gap:28px; align-items:start; } .sv-t figcaption { font-size:12px; line-height:1.6; color:var(--muted); margin-top:8px; } .sv-s { display:block; width:100%; height:auto; } .sv-s .g { stroke:var(--line2); } .sv-s .z { stroke:var(--faint); fill:none; } .sv-s .a { font-size:var(--fs); fill:var(--muted); font-variant-numeric:tabular-nums; } .sv-s .c { font-size:calc(var(--fs) + 1px); font-weight:600; fill:var(--muted); } .sv-s .q1 { fill:var(--b); fill-opacity:.06; } .sv-s .q3 { fill:var(--warn); fill-opacity:.07; } .sv-s .pt { fill:var(--faint); fill-opacity:.55; stroke:var(--panel); stroke-width:2; } .sv-s .pt.ok { fill:var(--b); fill-opacity:.92; } .sv-s .pt.part { fill:var(--b); fill-opacity:.4; } .sv-s .pt.bad { fill:var(--warn); fill-opacity:.92; } .sv-s .pt:hover { stroke:var(--strong); } .sv-s .n { font-size:var(--fs); fill:var(--muted); } .sv-s .n.ok, .sv-s .n.bad { fill:var(--strong); font-weight:600; } .sv-t .lg { display:flex; flex-wrap:wrap; gap:4px 18px; font-size:12px; color:var(--muted); margin-top:4px; } .sv-t .lg span { display:inline-flex; align-items:center; gap:6px; } .sv-t .lg i { width:10px; height:10px; background:var(--faint); } .sv-t .lg .o { border-radius:50%; } .sv-t .lg .d { transform:rotate(45deg) scale(.86); border-radius:1px; }
.sv-t .y { display:grid; gap:14px; } .sv-t .y > div { border-left:3px solid var(--line); padding-left:14px; } .sv-t .y .ok { border-color:var(--b); } .sv-t .y .part { border-color:var(--gline); } .sv-t .y .bad { border-color:var(--warn); } .sv-t .y b { font-size:14px; font-weight:600; color:var(--strong); } .stMarkdown .sv-t .y ul { list-style:none; width:100% !important; margin:3px 0 0 !important; padding:0 !important; } .sv-t .y li { display:flex; justify-content:space-between; gap:12px; margin:0 !important; padding:2px 0 !important; font-size:13px !important; } .sv-t .y li a { color:var(--text) !important; text-decoration:none !important; } .sv-t .y li em { font-style:normal; color:var(--muted); font-variant-numeric:tabular-nums; } .sv-t .y li.no { color:var(--muted); } .stMarkdown .sv-t .y p { margin:0 !important; font-size:12.5px !important; color:var(--muted) !important; }
.stMarkdown ul.hv-m.sv-m > li { grid-template-columns:minmax(0,1fr) 108px 74px; } .sv-m .n .tg { display:inline-block; margin:2px 5px 0 0; padding:0 6px; border-radius:4px; font-size:11.5px; line-height:1.7; background:var(--panel2); color:var(--muted); } .sv-m .v small.up { color:var(--up); } .sv-m .v small.dn { color:var(--dn); } .stMarkdown .sv-m .v small { font-weight:600; font-variant-numeric:tabular-nums; }
.stMarkdown ol.sv-c { list-style:none; display:grid; grid-template-columns:repeat(auto-fit,minmax(330px,1fr)); gap:16px; width:100% !important; margin:0 0 16px !important; padding:0 !important; } .sv-c > li { margin:0 !important; padding:16px 20px 14px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); min-width:0; max-width:430px; } .sv-c header { display:flex; justify-content:space-between; gap:12px; align-items:flex-start; } .sv-c header a { color:var(--strong) !important; text-decoration:none !important; } .sv-c header a b { font-size:17px; font-weight:600; } .stMarkdown .sv-c header small { font-size:12.5px !important; font-weight:400; color:var(--muted); margin-left:7px; } .sv-c header span { display:block; font-size:12.5px; line-height:1.45; color:var(--muted); } .sv-c .s { text-align:right; } .sv-c .s b { font-size:32px; line-height:1; font-weight:600; letter-spacing:-.02em; color:var(--b); font-variant-numeric:tabular-nums; } .sv-c .p { display:flex; flex-wrap:wrap; gap:4px 10px; align-items:baseline; margin:6px 0 8px; } .sv-c .p b { font-size:18px; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .sv-c .p em { font-style:normal; font-weight:600; font-size:13.5px; font-variant-numeric:tabular-nums; } .sv-c em.up, .sv-c dd.up { color:var(--up); } .sv-c em.dn, .sv-c dd.dn { color:var(--dn); } .sv-c .h { margin-top:12px; } .sv-c .rd-ch { margin:2px 0; }
.stMarkdown ul.sv-f { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .sv-f li { display:grid; grid-template-columns:84px minmax(0,1fr) 30px; gap:12px; align-items:center; margin:0 !important; padding:2.5px 0 !important; font-size:12.5px !important; color:var(--muted); } .sv-f i { position:relative; display:block; height:8px; border-radius:4px; background:var(--track); overflow:hidden; } .sv-f i::after { content:''; position:absolute; left:50%; top:0; bottom:0; width:1px; background:var(--panel); } .sv-f u { display:block; height:100%; text-decoration:none; background:var(--b); } .sv-f b { text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .sv-f.q li { grid-template-columns:40px minmax(0,1fr) 30px; }
.stMarkdown ul.sv-r { list-style:none; width:100% !important; box-sizing:border-box; margin:0 0 14px !important; padding:4px 20px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); } .sv-r > li { display:grid; grid-template-columns:26px minmax(110px,1.1fr) 92px 104px 136px minmax(150px,1.5fr) 84px; gap:16px; align-items:center; margin:0 !important; padding:9px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .sv-r > li:first-child { border-top:0; } .sv-r > li > em { font-style:normal; font-size:15px; font-weight:600; color:var(--muted); text-align:center; font-variant-numeric:tabular-nums; } .sv-r .n a { color:var(--strong) !important; font-size:14.5px; font-weight:600; text-decoration:none !important; } .stMarkdown .sv-r small { font-size:12px !important; font-weight:400; color:var(--muted); } .sv-r .n small { margin-left:6px; } .sv-r .n span { display:block; font-size:12.5px; color:var(--muted); } .sv-r .sc b { display:block; font-size:22px; font-weight:600; line-height:1.15; color:var(--muted); font-variant-numeric:tabular-nums; } .sv-r .sc.ok b { color:var(--b); } .sv-r .wy > span:first-child { display:block; line-height:1.5; } .sv-r .v { text-align:right; } .sv-r .v b { display:block; font-weight:600; font-variant-numeric:tabular-nums; } .stMarkdown .sv-r .v small { font-weight:600; font-variant-numeric:tabular-nums; } .stMarkdown .sv-r small.up { color:var(--up); } .stMarkdown .sv-r small.dn { color:var(--dn); }
.kq-wbar { display:flex; height:22px; gap:2px; border-radius:6px; overflow:hidden; margin:8px 0 6px; } .kq-wbar > div { container-type:inline-size; display:flex; align-items:center; justify-content:center; color:#fff; font-size:12px; white-space:nowrap; overflow:hidden; } .kq-wbar em { display:none; font-style:normal; } @container (max-width:92px) { .kq-wbar span { display:none; } .kq-wbar em { display:inline; } } @container (max-width:26px) { .kq-wbar em { display:none; } }
.sv-l { display:block; width:100%; height:auto; } .sv-l .t0 { stroke:var(--track); stroke-width:8; stroke-linecap:round; } .sv-l .t1 { stroke:var(--b); stroke-opacity:.35; stroke-width:8; } .sv-l circle { fill:var(--panel); stroke:var(--faint); stroke-width:2.4; } .sv-l circle.me { fill:var(--b); stroke:var(--panel); } .sv-l .a { font-size:var(--fs); fill:var(--muted); } .sv-l .b { font-size:calc(var(--fs) + 1px); font-weight:600; fill:var(--text); font-variant-numeric:tabular-nums; } .sv-l .b.me { fill:var(--b); }
.sv-c.rb dl { display:flex; justify-content:space-between; gap:12px; margin:10px 0 4px; } .sv-c dt { font-size:12px; font-weight:400; color:var(--muted); } .stMarkdown .sv-c dd { margin:0 !important; font-size:18px; font-weight:600; font-variant-numeric:tabular-nums; }
.sv-v { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:12px 22px 10px; margin:0 0 16px; } .sv-v .hd, .stMarkdown .sv-v li { display:grid; grid-template-columns:minmax(150px,1.2fr) repeat(3,minmax(0,1fr)); gap:26px; align-items:center; } .sv-v .hd { font-size:12px; color:var(--muted); padding-bottom:6px; } .stMarkdown .sv-v ul { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .sv-v li { margin:0 !important; padding:8px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .sv-v li > span b { display:block; font-size:14px; font-weight:500; color:var(--strong); } .sv-v li.on > span b { font-weight:600; color:var(--b); } .stMarkdown .sv-v small { font-size:12px !important; color:var(--muted); } .sv-v li > div { display:grid; grid-template-columns:minmax(0,1fr) 46px 50px; gap:10px; align-items:center; } .sv-v li > div b { text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; }
@media (max-width:1100px) { .sv-r > li { grid-template-columns:24px minmax(0,1fr) 84px 100px; gap:4px 12px; } .sv-r .fb { grid-column:2 / 4; } .sv-r .wy { grid-column:2 / -1; } .sv-r .v { grid-column:4; grid-row:2; } } @media (max-width:1000px) { .sv-d { grid-template-columns:150px minmax(0,1fr); } .sv-d .c { grid-column:1 / -1; } .sv-t .x { grid-template-columns:1fr; } } @media (max-width:680px) { .stMarkdown ul.hv-m.sv-m > li { grid-template-columns:minmax(0,1fr) 106px 60px; } .stMarkdown ul.sv-m > li > .v:last-child { display:block; } } @media (max-width:680px) { .stMarkdown ol.sv-g { grid-template-columns:none; grid-template-rows:repeat(2,auto); grid-auto-flow:column; grid-auto-columns:132px; overflow-x:auto; gap:8px; padding:2px 2px 12px !important; margin-bottom:8px !important; scrollbar-width:none; } .sv-g .gl { height:54px; } .sv-d { grid-template-columns:1fr; padding:16px; gap:12px; } .sv-d .a { display:grid; grid-template-columns:130px minmax(0,1fr); gap:12px; align-items:center; } .sv-d .pic { padding:10px; } .stMarkdown .sv-d .a > p { text-align:left; margin:0 !important; } .sv-t { padding:16px !important; } .stMarkdown ol.sv-c { grid-template-columns:none; grid-auto-flow:column; grid-auto-columns:90%; gap:10px; overflow-x:auto; scroll-snap-type:x mandatory; padding:2px 2px 16px !important; margin-bottom:4px !important; scrollbar-width:none; } .stMarkdown ol.sv-c:has(> li:only-child) { grid-auto-columns:100%; } .sv-c > li { padding:14px 16px 12px !important; scroll-snap-align:start; } .sv-v { padding:12px 16px 8px; overflow-x:auto; } .sv-v .hd { display:none; } .stMarkdown .sv-v li { grid-template-columns:1fr; gap:4px; } .sv-v li > div { grid-template-columns:52px minmax(0,1fr) 46px 48px; } .sv-v li > div::before { font-size:12px; color:var(--muted); } .sv-v li > div:nth-child(2)::before { content:'5 天後'; } .sv-v li > div:nth-child(3)::before { content:'20 天後'; } .sv-v li > div:nth-child(4)::before { content:'60 天後'; } .stMarkdown ul.hv-m.sv-m > li { grid-template-columns:minmax(0,1fr) 106px 60px; gap:8px; } }
"""
