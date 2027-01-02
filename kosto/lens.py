"""v3.56.0 一眼看懂：滿分 100 的名單、分數與風險的位置圖、這八檔的共同點、換名單倒數、今天的資料走到哪裡。

分數怎麼變成 100 分：模型看的每一項，都是「贏過同池百分之幾」；照重要性平均起來就是這個分數。50＝同池平均，100＝每一項都是第一。
和以前的寫法是同一個數字換起點（37 分＝平均再加 37＝87 分），名次完全不變；各面加減分從 50 加起，還是等於總分。
不是上漲機率、不是勝率，也不是建議部位。

畫面規矩：一檔一列，只留名字、價格、四根柱、總分、一句理由；其他全部點開才看。八檔要在兩個手機畫面以內看完。
這裡只排版，不計算；數字由 kosto/facets.py、kosto/pricetag.py、kosto/freshness.py 給。"""
from __future__ import annotations

import math

import numpy as np

from . import deck as DK
from . import facets as FA
from . import mint as MT
from . import pricetag as PT
from . import read as RD

esc, sg = DK.esc, DK.sg
ONE = {"tech": "技術", "fund": "基本", "value": "估值", "chip": "籌碼"}


def s100(p: dict | None) -> float | None:
    """總分，滿分 100、同池平均 50。"""
    v = None if not p else p.get("s100", 50 + p["total"] if p.get("total") is not None else None)
    return None if v is None or not math.isfinite(v) else float(v)


def bad(r: dict) -> float | None:
    """最近兩年任意抱 H 天，二十次裡最差的那一次（負數）。"""
    v = ((r.get("tag") or {}).get("swing") or {}).get("bad")
    return None if v is None or not math.isfinite(v) else float(min(v, 0.0))


# ------------------------------------------------------------------ 小元件
def ring(v: float | None, size: int = 54, cls: str = "") -> str:
    """總分的環：滿一圈＝100，上面那個小缺口是 50（同池平均）。"""
    if v is None:
        return f"<span class='lx-rg na {cls}'>–</span>"
    r, c = 21.0, 25.0
    n = 2 * math.pi * r
    a = math.radians(90)                                                     # 50 分在正下方
    return (f"<svg class='lx-rg {cls}' viewBox='0 0 50 50' width='{size}' height='{size}' role='img' aria-label='總分 {v:.0f}，滿分 100'><circle class='t' cx='{c}' cy='{c}' r='{r}'/>"
            f"<circle class='v' cx='{c}' cy='{c}' r='{r}' stroke-dasharray='{n * v / 100:.2f} {n:.2f}' transform='rotate(-90 {c} {c})'/><path class='h' d='M{c + (r - 3) * math.cos(a):.1f} {c + (r - 3) * math.sin(a):.1f}V{c + r + 3}'/>"
            f"<text x='{c}' y='{c + 6}' text-anchor='middle'>{v:.0f}</text></svg>")


def bars(r: dict, ref: tuple = ()) -> str:
    """四個面向的柱子：高度＝在同池贏過多少（0～100）。模型沒有直接加分的那一面畫成空心，只當參考。"""
    out = ""
    for k in DK.COLS:
        p = r["pos"].get(k)
        na = FA.level(p) == "na"
        out += (f"<li class='k-{k} {FA.level(p)}{' ref' if k in ref else ''}' title='{FA.ZH[k]}：{'資料不足' if na else f'贏過同池 {p:.0f}%'}{'（只當參考）' if k in ref else ''}'>"
                f"<i><u style='--p:{0 if na else max(3, p):.0f}%'></u></i><b>{ONE[k]}</b><em>{'–' if na else f'{p:.0f}'}</em></li>")
    return f"<ul class='lx-eq' role='img' aria-label='{'、'.join(f'{FA.ZH[k]} {r["pos"][k]:.0f}' for k in DK.COLS if FA.level(r['pos'].get(k)) != 'na')}'>{out}</ul>"


def _pct(v) -> str:
    if v is None or not np.isfinite(v):
        return ""
    return f"<i class='{'up' if v > 0 else 'dn' if v < 0 else 'eq0'}'>{'▲' if v > 0 else '▼' if v < 0 else ''}{abs(100 * v):.2f}%</i>"


def why(r: dict, ref: tuple = ()) -> str:
    """一句理由：加分最多的那一面說了什麼；沒有加分的就說最弱的一面。"""
    p = r.get("pts") or {}
    on = [k for k in DK.COLS if k not in ref and r["say"].get(k)]
    if not on:
        return ""
    two = sorted(on, key=lambda q: -p.get(q, 0.0))[:2]
    return "；".join(str(r["say"][k]).split("；")[0] for i, k in enumerate(two) if not i or p.get(k, 0.0) >= .5)


def _five(r: dict, ref: tuple) -> str:
    """點開第一層：五個面向各一列（位置、加減分、理由），再加要注意的事。"""
    li = ""
    p = r.get("pts") or {}
    for k in FA.FACETS:
        q, v = r["pos"].get(k), p.get(k)
        na = FA.level(q) == "na"
        flip = "" if k in ref or v is None else FA.conflict(k, q, v)
        li += (f"<li class='k-{k}{' ref' if k in ref else ''}'><b>{MT.icon(k)}{FA.ZH[k]}</b><span class='g'><i><u style='width:{0 if na else max(2, q):.0f}%'></u></i><em>{'缺' if na else f'{q:.0f}'}</em></span>"
               f"<strong>{'參考' if k in ref else '–' if v is None else sg(v)}</strong><p>{esc(r['say'][k])}{f'<small>{esc(flip)}</small>' if flip else ''}</p></li>")
    w = FA.risk_word(r["pos"].get("calm"))
    care = "".join(f"<li>{esc(x)}</li>" for x in r.get("care") or [])
    tag = PT.line(r.get("tag"))
    return (f"<p class='lx-ln'>{esc(r.get('line') or '')}</p><ul class='lx-5'>{li}</ul><div class='lx-c'><b>{MT.icon('care')}要注意<em class='{'hot' if w == '高' else ''}'>風險{w}</em></b><ul>{care}</ul>{f'<p class=rk>{tag}</p>' if tag else ''}</div>")


def sums(r: dict, share: dict | None = None) -> str:
    """50 分（同池平均）加上各面的加減分＝總分。一條橫條，從 50 往右加、往左扣。"""
    p, t = r.get("pts"), s100(r.get("pts"))
    if not p or t is None:
        return ""
    k = p.get("k") or 1.0
    up = [(b, p[b] * k) for b in FA.BLOCKS if p[b] * k >= .05]
    dn = [(b, p[b] * k) for b in FA.BLOCKS if p[b] * k <= -.05]
    x, seg = 50 + sum(v for _, v in dn), ""
    for b, v in sorted(dn, key=lambda z: z[1]):
        seg += f"<i class='k-{b} m' style='left:{x:.1f}%;width:{-v:.1f}%' title='{esc(DK.name(b))} {sg(v)}'></i>"
        x -= v
    x = 50.0
    for b, v in sorted(up, key=lambda z: -z[1]):
        seg += f"<i class='k-{b}' style='left:{x:.1f}%;width:{v:.1f}%' title='{esc(DK.name(b))} {sg(v)}'></i>"
        x += v
    tx = "".join(f"<span class='k-{b}'>{esc(DK.name(b))} {sg(v)}</span>" for b, v in sorted(up + dn, key=lambda z: -abs(z[1])))
    return f"<div class='lx-sum'><div class='bx'><s></s>{seg}</div><p><b>平均 50</b>{tx}<b class='z'>＝ {t:.0f} 分</b></p></div>"


def _q60(r: dict) -> str:
    """手機的列上沒有小走勢圖，改寫近 60 日漲跌多少。"""
    x = r.get("win")
    return f"<i class='q60 {RD.cls(x['ret'])}'>{x['n']} 日 {RD.pct(x['ret'], 0)}</i>" if x else ""


def row(r: dict, kw: dict, ref: tuple) -> str:
    hot = FA.risk_word(r["pos"].get("calm")) == "高"
    q = bad(r)
    risk = f"<span class='rq{' hot' if hot else ''}' title='最近兩年任意抱 {kw.get('days') or ''} 天，二十次裡最差的那一次'>壞的 {kw.get('days') or ''} 天<b>−{abs(100 * q):.0f}%</b></span>" if q is not None else "<span class='rq'></span>"
    return (f"<details class='lx-r'><summary><span class='no'>{esc(r['rank'])}</span><div class='nm'><b>{esc(r['name'] or r['t'])}</b>{f'<em class=hv>已有</em>' if r.get('held') else ''}{_tag(r)}<span>{esc(r['t'])}　{esc(r['sector'])}</span>"
            f"<span class='px'><b>{r.get('px') or '–'}</b>{_pct(r.get('pct'))}</span></div><div class='sp'>{RD.trend(r.get('spark')) or DK.spark(r.get('spark'), 96, 34)}</div>{bars(r, ref)}<p class='wy'>{_q60(r)}{esc(why(r, ref))}</p>{risk}{ring(s100(r.get('pts')))}</summary>"
            f"<div class='kd-bd in'><div class='rd-2'>{RD.figure(r.get('win'), str(r['name'] or r['t']))}<div>{sums(r)}{RD.lost_html(r)}</div></div>{_five(r, ref)}<details class='lx-m'><summary>逐項數字、價位、什麼情況算看錯</summary>{DK._more(r, kw, False)}</details>"
            f"<p class='go'><a href='./stock?s={esc(r['t'])}' target='_self'>看{esc(r['name'] or r['t'])}的完整診斷</a></p></div></details>")


def _tag(r: dict) -> str:
    """同一檔也在哪幾張名單裡：三期都選到只算一檔，不是三個理由（v3.58.0）。"""
    x = r.get("also") or []
    return f"<span class='lx-tag' title='{'、'.join(f'{esc(z)} {s:.0f} 分' for z, s in x)}；同一檔，不是 {len(x)} 個理由'><i>{''.join(esc(z[0]) for z, _ in x)}</i></span>" if len(x) >= 2 else ""


def board(rs: list[dict], share: dict | None = None, top: int = 0, **kw) -> str:
    """名單：一檔一列。top＞0 時只先列前幾檔，其餘收起來（首頁用）。"""
    if not rs:
        return ""
    ref = DK.refs(share)
    hd = ("<div class='hd' aria-hidden='true'><span></span><span>股票</span><span class='sp'>近 60 日漲跌</span><span class='eqh'>四個面向贏過同池多少</span><span class='wy'>最主要的理由</span><span class='rq'>風險</span><span class='sc'>總分<small>滿分 100</small></span></div>")
    nt = "空心柱只當參考。" if ref else ""
    li = [row(r, kw, ref) for r in rs]
    k = top if 0 < top < len(li) else len(li)
    rest = f"<details class='lx-rest'><summary>其他 {len(li) - k} 檔<span>{esc('、'.join(str(r['name'] or r['t']) for r in rs[k:k + 3]))}{'…' if len(li) - k > 3 else ''}</span></summary>{''.join(li[k:])}</details>" if k < len(li) else ""
    return (f"<span id='kq-list'></span><section class='lx'>{hd}{''.join(li[:k])}{rest}<p class='nt keep'><b>分數是同池排序，不是勝率，也不是上漲機率。</b>50 分＝同池平均，100 分＝每一項都第一；點開看扣了哪些分。{nt}</p></section>")


# ------------------------------------------------------------------ 位置圖：分數 × 風險
def _place(pts: list[tuple], w: float, h: float, fs: float, left: float = 2) -> list[tuple]:
    """標籤放哪裡：右、左、上、下依序試，和別的標籤、別的點、邊界不重疊就用。回傳 (x, y, 對齊)。"""
    boxes, out = [], []
    dots = [(x, y) for x, y, _ in pts]
    hit = lambda a, b: a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]                       # noqa: E731
    for x, y, s in pts:
        lw = fs * sum(1.0 if ord(c) > 255 else .56 for c in s)
        best = None
        for dx, dy, an in ((11, fs * .35, "start"), (-11, fs * .35, "end"), (0, -11, "middle"), (0, fs + 9, "middle"), (10, -8, "start"), (10, fs + 4, "start"), (-10, -8, "end"), (-10, fs + 4, "end"), (11, -fs * 1.3, "start"), (11, fs * 2, "start"), (-11, -fs * 1.3, "end"), (-11, fs * 2, "end")):
            x0 = x + dx - (lw if an == "end" else lw / 2 if an == "middle" else 0)
            b = (x0 - 2, y + dy - fs, x0 + lw + 2, y + dy + 3)
            bad_ = (b[0] < left) + (b[2] > w - 2) + (b[1] < 2) + (b[3] > h - 2) + sum(hit(b, q) for q in boxes) + sum(hit(b, (u - 7, v - 7, u + 7, v + 7)) for u, v in dots if (u, v) != (x, y))
            if best is None or bad_ < best[0]:
                best = (bad_, dx, dy, an, b)
            if not bad_:
                break
        boxes.append(best[4])
        out.append((x + best[1], y + best[2], best[3]))
    return out


def plane(rs: list[dict], days: int, bench: float | None = None, w: int = 560, h: int = 330, fs: float = 13.5) -> str:
    """每一檔一個點：越上面分數越高、越左邊晃得越少。虛線是 0050 的同一個風險數字。"""
    z = [(r, s100(r.get("pts")), bad(r)) for r in rs]
    z = [(r, a, -100 * b) for r, a, b in z if a is not None and b is not None]
    if len(z) < 3:
        return ""
    L, R, T, D = (40, 22, 16, 42) if w > 400 else (32, 24, 14, 42)
    ys, xs = [a for _, a, _ in z], [b for *_, b in z] + ([-100 * bench] if bench is not None else [])
    y0, y1 = math.floor((min(ys) - 2) / 5) * 5, min(100, math.ceil((max(ys) + 2) / 5) * 5)
    x0, x1 = max(0, math.floor((min(xs) - 1.5) / 2) * 2), math.ceil((max(xs) + 1.5) / 2) * 2
    X, Y = (lambda v: L + (v - x0) / (x1 - x0) * (w - L - R)), (lambda v: T + (y1 - v) / (y1 - y0) * (h - T - D))
    st = 5 if y1 - y0 <= 25 else 10
    grid = "".join(f"<path class='g' d='M{L} {Y(v):.1f}H{w - R}'/><text class='a' x='{L - 8}' y='{Y(v) + 4:.1f}' text-anchor='end'>{v:.0f}</text>" for v in range(int(y0), int(y1) + 1, st))
    sx = 2 if x1 - x0 <= 10 else 4 if x1 - x0 <= 22 else 8
    grid += "".join(f"<text class='a' x='{X(v):.1f}' y='{h - D + 18}' text-anchor='middle'>−{v:.0f}%</text>" for v in range(int(math.ceil(x0 / sx) * sx), int(x1) + 1, sx))
    mx, my = float(np.median([b for *_, b in z])), float(np.median(ys))
    zone = f"<rect class='z' x='{L}' y='{T}' width='{X(mx) - L:.1f}' height='{Y(my) - T:.1f}' rx='6'/><text class='zt' x='{L + 10}' y='{T + 18}'>分數較高、晃得較少</text>"
    top = T + 28 if bench is not None and X(-100 * bench) < L + 10 + 9 * 12 + 6 else T                   # 0050 的虛線讓開左上角那行字
    ref = f"<path class='r' d='M{X(-100 * bench):.1f} {top}V{h - D}'/><text class='rt' x='{X(-100 * bench) + 6:.1f}' y='{h - D - 8}'>0050</text>" if bench is not None and x0 <= -100 * bench <= x1 else ""
    p = [(X(b), Y(a), str(r["name"] or r["t"])) for r, a, b in z]
    lab = _place(p, w, h - D + 6, fs, L + 2)
    dots = "".join(f"<circle class='d' cx='{x:.1f}' cy='{y:.1f}' r='6.5'><title>{esc(s)}：總分 {a:.0f}，壞的 {days} 天 −{b:.0f}%</title></circle>" for (x, y, s), (_, a, b) in zip(p, z))
    txt = "".join(f"<text class='n' x='{lx:.1f}' y='{ly:.1f}' text-anchor='{an}' style='font-size:{fs}px'>{esc(s)}</text>" for (_, _, s), (lx, ly, an) in zip(p, lab))
    return (f"<svg class='lx-pl' viewBox='0 0 {w} {h}' role='img' aria-label='八檔的總分與風險位置圖'>{zone}{grid}{ref}{dots}{txt}<text class='ax' x='{w - R}' y='{h - 6}' text-anchor='end'>壞的 {days} 天跌多少 →</text><text class='ax' x='{L}' y='{h - 6}'>← 晃得少</text></svg>")


def common(rs: list[dict], share: dict | None = None) -> str:
    """這幾檔的共同點：同產業幾檔（一格一檔），四個面向平均贏過同池多少。"""
    if not rs:
        return ""
    by: dict[str, list] = {}
    for r in rs:
        by.setdefault(r["sector"] or "其他", []).append(r)
    li = ""
    for s, x in sorted(by.items(), key=lambda q: -len(q[1])):
        li += (f"<li class='{'hot' if len(x) >= 3 else ''}'><b>{esc(s)}</b><span class='sq'>{''.join(f'<i title="{esc(q["name"])}"></i>' for q in x)}</span><em>{'、'.join(esc(q['name'] or q['t']) for q in x)}</em></li>")
    top = max(by.items(), key=lambda q: len(q[1]))
    say = f"{esc(top[0])}占 {len(top[1])}／{len(rs)} 檔，會一起漲跌，不算分散。" if len(top[1]) >= 3 else "沒有單一產業超過兩檔。"
    ref = DK.refs(share)
    av = ""
    for k in DK.COLS:
        v = [r["pos"][k] for r in rs if FA.level(r["pos"].get(k)) != "na"]
        if v:
            m = float(np.mean(v))
            av += f"<li class='k-{k}{' ref' if k in ref else ''}'><b>{MT.icon(k)}{FA.ZH[k]}</b><i><u style='width:{m:.0f}%'></u><s></s></i><em>{m:.0f}</em></li>"
    return f"<ul class='lx-sec'>{li}</ul><p class='nt'>{say}</p><div class='h2'>平均贏過同池多少<small>直線是 50（平均）</small></div><ul class='lx-av'>{av}</ul>"


def proof(x: dict, zh: str, days: int, conf: dict | None = None) -> str:
    """每一面以前在前 30% 的那一群，後來比同池多多少：一列一條，中間直線是 0；點是平均、橫條是九成五區間；校正後還站得住的才畫成實心。"""
    if not x or not x.get("dates"):
        return "<p class='nt'>歷史樣本不足。</p>"
    h, rw = x["h"], (conf or {}).get("rows") or {}
    get = lambda k: rw.get((h, k)) or rw.get(f"{h}|{k}") or {}                                             # noqa: E731
    it = [(f"{MT.icon(k)}{FA.ZH[k]}", f"k-{k}", v["hi"], get(k)) for k, v in x["facets"].items()]
    it += [({0: "沒有一面", 1: "一面", 2: "兩面", 3: "三面都"}[c["k"]] + "在前 30%", "cnt", c, get(f"n{c['k']}")) for c in x["count"]]
    mx = max([abs(100 * v) for *_, c in it for v in (c.get("lo"), c.get("hi")) if v is not None] + [abs(100 * v["mean"]) for _, _, v, _ in it if v.get("mean") is not None], default=1.0) or 1.0
    P = lambda v: 50 + 47 * 100 * v / mx                                                                   # noqa: E731
    li = ""
    for a, cls, v, c in it:
        m = v.get("mean")
        good = bool(c.get("ok"))
        say = "站得住" if good else "看不出差別" if c and (conf or {}).get("full") else "還沒定論"
        ci = f"<u style='left:{P(c['lo']):.1f}%;width:{P(c['hi']) - P(c['lo']):.1f}%'></u>" if c.get("lo") is not None else ""
        dot = f"<b style='left:{P(m):.1f}%'></b>" if m is not None else ""
        tip = f"{sg(100 * c['lo'], 2)}～{sg(100 * c['hi'], 2)}" if c.get("lo") is not None else "沒有區間"
        li += f"<li class='{cls}{' ok' if good else ''}' title='{v.get('n', 0)} 個換股日；九成五區間 {tip}'><span>{a}</span><i><s></s>{ci}{dot}</i><strong>{'–' if m is None else sg(100 * m, 2)}</strong><em>{say}</em></li>"
    n = (conf or {}).get("n")
    ok_ = [a for a, _, _, c in it if c.get("ok")]
    top = f"{len(it)} 項裡 {len(ok_)} 項站得住。" if (conf or {}).get("full") else "三個期間算完才下結論。"
    return (f"<ul class='lx-pf'>{li}</ul><p class='nt'>{top}數字是之後 {days} 個交易日比同池平均多幾個百分點。橫條是九成五區間，碰到中間那條線就看不出差別。{esc(zh)}母池 {esc(x['pool'])}，{x['first']}～{x['last']}；沒有扣成本"
            + (f"；三個期間 {n} 個比較一起校正" if n else "") + "。</p>")


def card(title: str, sub: str, body: str) -> str:
    return f"<section class='lx-cd'><div class='hh' role='heading' aria-level='2'>{esc(title)}<small>{esc(sub)}</small></div>{body}</section>" if body else ""


def folds(xs: list[tuple[str, str, str]]) -> str:
    """次要的圖收成一行（v3.58.0）：標題、一句話；點開才展開。xs＝[(標題, 一句話, 內容)]，沒有內容的不列。"""
    li = "".join(f"<details><summary><b>{esc(a)}</b><span>{esc(b)}</span></summary>{c}</details>" for a, b, c in xs if c)
    return f"<div class='lx-fd'>{li}</div>" if li else ""


def pair(a: str, b: str) -> str:
    return f"<div class='lx-2'>{a}{b}</div>" if a or b else ""


# ------------------------------------------------------------------ 頁首的三格
def cycle(done: int, n: int, nxt: str, today: bool = False, over: bool = False) -> str:
    """換名單倒數：幾個交易日換一次、現在第幾天、下一次哪一天。"""
    d = "".join(f"<i class='{'on' if i < done else ''}'></i>" for i in range(n))
    left = max(0, n - done)
    return f"<div class='lx-v{' bad' if over else ''}'><span class='t'>換名單</span><span class='v'><span class='dots'>{d}</span></span><p>{'<b>該換還沒換</b>' if over else '<b>今晚換</b>' if today or left == 0 else f'再 <b>{left}</b> 個交易日'}<em>{esc(nxt)}</em></p></div>"


def flow(steps: list[dict], late: bool = False) -> str:
    """今天的資料走到哪裡：收盤價、法人、融資券、定版。"""
    if not steps:
        return ""
    d = pd_md(steps[0]["day"])
    dots = "".join(f"<i class='{s['state']}' title='{esc(s['zh'])}：{'到了' if s['done'] else '平常 ' + s['at'] + ' 後'}'></i>" for s in steps)
    nx = next((s for s in steps if not s["done"]), None)
    say = f"<b>{d}</b> 已定版" if nx is None else f"還沒更新到 <b>{d}</b>" if late else f"等{esc(nx['zh'])}<em>約 {nx['at']}</em>" if nx["state"] == "next" else f"{esc(nx['zh'])}<em>整理中</em>"
    return f"<div class='lx-v{' bad' if late else ''}'><span class='t'>{d} 的資料</span><span class='v'><span class='flow'>{dots}</span></span><p>{say}</p></div>"


def pd_md(d) -> str:
    return f"{d.month}/{d.day}"


def money(g: dict | None) -> str:
    """因模型可以新增多少：六道關卡過了幾道。"""
    from .road import stop_of
    if not g:
        return "<div class='lx-v'><span class='t'>因模型可新增</span><span class='v'><span class='big'>0%</span></span><p>還沒有判定</p></div>"
    k = stop_of(g)
    seg = "".join(f"<i class='{'on' if i < k else 'at' if i == k else ''}'></i>" for i in range(6))
    return f"<a class='lx-v' href='./validate' target='_self'><span class='t'>因模型可新增</span><span class='v'><span class='big'>{g['addable']:.0%}</span><span class='seg'>{seg}</span></span><p>{f'卡在<b>{esc(g["steps"][k]["zh"])}</b>' if k < 6 else '六關都過'}</p></a>"


def three(*xs: str) -> str:
    return f"<div class='lx-3'>{''.join(x for x in xs if x)}</div>"


def headline(rs: list[dict], zh: str) -> str:
    """名單的一句結論：幾檔、誰最高、幾分。"""
    v = [(s100(r.get("pts")), r["name"] or r["t"]) for r in rs]
    v = [q for q in v if q[0] is not None]
    if not v:
        return f"{esc(zh)}名單 {len(rs)} 檔" if rs else f"今天的{esc(zh)}名單沒有符合條件的股票"
    return f"{esc(zh)}研究名單 <span class='nb'>{len(rs)} 檔</span>"                                       # v3.58.0 不再用「誰幾分最高」當標題：那像是叫人買，底下卻寫可新增 0%


def market(px: float, chg: str, line, dist: float | None, breadth: float | None, kv: list[tuple]) -> str:
    """大盤：指數與半年走勢；離年線多遠、多少家站上季線各一條尺。"""
    g = ""
    if dist is not None:
        x = 50 + max(-50, min(50, 100 * dist * 1.25))
        g += f"<li><b>離年線</b><i class='mid'><s></s><u style='left:{min(x, 50):.0f}%;width:{abs(x - 50):.0f}%'></u></i><em>{dist:+.0%}</em></li>".replace("-", "−")
    if breadth is not None:
        g += f"<li><b>站上季線</b><i><u style='width:{100 * breadth:.0f}%'></u><s style='left:50%'></s></i><em>{breadth:.0%}</em></li>"
    return (f"<div class='mk'><div><b>{px:,.0f}</b><em>{chg}</em></div>{DK.spark(line, 132, 46, 'big')}</div><ul class='lx-gz'>{g}</ul>" + ("<dl class='kv'>" + "".join(f"<div><dt>{esc(a)}</dt><dd>{b}</dd></div>" for a, b in kv) + "</dl>" if kv else ""))


CSS = """
.cq2 { container-type:inline-size; } @container (max-width:500px) { .cq2 > .pv-w { display:none; } .cq2 > .pv-n { display:block; } }
/* ================= v3.56.0 一眼看懂 ================= */
.lx { container-type:inline-size; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); margin:0 0 18px; overflow:hidden; } .stMarkdown .lx p, .stMarkdown .lx-cd p { margin:0 !important; }
.lx .hd, .lx-r > summary { display:grid; grid-template-columns:26px minmax(120px,.9fr) 108px 232px minmax(0,1.5fr) 92px 62px; gap:0 20px; align-items:center; padding:0 22px; } .lx .hd { height:38px; font-size:12px; color:var(--muted); background:var(--panel2); border-bottom:1px solid var(--line); } .lx .hd .sc { text-align:center; line-height:1.25; } .stMarkdown .lx .hd small { display:block; font-size:11px !important; color:var(--faint); }
.lx-r { border-top:1px solid var(--line2); } .lx .hd + .lx-r { border-top:0; } .lx-r > summary { list-style:none; cursor:pointer; min-height:78px; padding-top:11px; padding-bottom:11px; transition:background .15s ease; } .lx-r > summary::-webkit-details-marker { display:none; } @media (hover:hover) { .lx-r > summary:hover { background:var(--hover); } } .lx-r[open] > summary { background:var(--panel2); }
.lx-r .no { font-size:15px; font-weight:600; color:var(--faint); text-align:center; font-variant-numeric:tabular-nums; } .lx-r:nth-of-type(-n+3) .no { color:var(--accent); } .lx-r .nm { min-width:0; } .lx-r .nm > b { font-size:16.5px; font-weight:600; color:var(--strong); line-height:1.35; } .lx-r .nm .hv { font-style:normal; font-size:11px; margin-left:6px; padding:1px 6px; border-radius:5px; color:var(--accent); background:color-mix(in srgb,var(--b) 12%,transparent); } .lx-r .nm > span { display:block; font-size:12px; line-height:1.5; color:var(--muted); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .lx-r .px b { font-size:13.5px; font-weight:600; color:var(--text); margin-right:6px; font-variant-numeric:tabular-nums; }
.lx-r .px i { font-style:normal; font-size:12.5px; font-variant-numeric:tabular-nums; } .lx-r .px .up { color:var(--up); } .lx-r .px .dn { color:var(--dn); }
.stMarkdown .lx .wy { font-size:13px !important; line-height:1.55 !important; color:var(--text) !important; } .lx .hd .wy { color:var(--muted) !important; font-size:12px !important; } .lx-r .rq { font-size:12px; color:var(--muted); line-height:1.45; } .lx-r .rq b { display:block; font-size:15px; font-weight:600; color:var(--text); font-variant-numeric:tabular-nums; } .lx-r .rq.hot b { color:var(--warn); }
.lx-rg { display:block; justify-self:center; } .lx-rg circle { fill:none; stroke-width:5; } .lx-rg .t { stroke:var(--track); } .lx-rg .v { stroke:var(--b); stroke-linecap:butt; } .lx-rg .h { stroke:var(--panel); stroke-width:1.6; } .lx-rg text { font-size:17px; font-weight:600; fill:var(--strong); letter-spacing:-.03em; } .lx-rg.na { color:var(--faint); text-align:center; }
.stMarkdown ul.lx-eq { list-style:none; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:0 8px; margin:0 !important; padding:0 !important; } .lx-eq li { margin:0 !important; padding:0 !important; display:grid; grid-template-rows:34px auto; justify-items:center; gap:3px; font-size:11.5px !important; line-height:1.2 !important; } .lx-eq li i { position:relative; width:100%; max-width:34px; height:34px; border-radius:4px; background:var(--track); overflow:hidden; } .lx-eq li u { position:absolute; left:0; right:0; bottom:0; height:var(--p); background:var(--k); text-decoration:none; } .lx-eq li.md u { opacity:.62; } .lx-eq li.lo u { opacity:.36; } .lx-eq li.ref u { opacity:1; background:none; border:1.5px solid var(--faint); border-bottom:0; border-radius:4px 4px 0 0; } .lx-eq li b { font-weight:400; color:var(--muted); } .lx-eq li em { font-style:normal; display:none; }
@container (min-width:880px) { .lx-eq li { grid-template-rows:auto auto; grid-template-columns:auto auto; justify-content:space-between; justify-items:stretch; width:100%; gap:5px 4px; } .lx-eq li i { grid-row:2; grid-column:1 / 3; height:7px; max-width:none; border-radius:4px; } .lx-eq li u { top:0; right:auto; height:auto; width:var(--p); } .lx-eq li.ref u { border:1.5px solid var(--faint); border-radius:4px; } .lx-eq li em { display:block; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } }
.lx > .nt { padding:10px 22px 12px !important; border-top:1px solid var(--line2); font-size:12px !important; line-height:1.65 !important; color:var(--muted) !important; }
.kd-bd.in { border:0 !important; border-radius:0; box-shadow:none !important; background:var(--panel2); margin:0; padding:16px 22px 18px 68px; overflow:visible; } .kd-bd.in .go { font-size:13px !important; margin-top:12px !important; } .kd-bd.in .go a { color:var(--accent) !important; font-weight:500; }
.lx-sum .bx { position:relative; height:16px; border-radius:4px; background:linear-gradient(90deg,var(--track) 50%,color-mix(in srgb,var(--track) 55%,transparent) 50%) !important; overflow:hidden; margin:0; } .lx-sum .bx s { position:absolute; left:50%; top:0; bottom:0; width:2px; background:var(--strong); z-index:2; } .lx-sum .bx i { position:absolute; top:0; bottom:0; background:var(--k); box-shadow:inset -2px 0 0 var(--panel2); } .lx-sum .bx i.m { background:repeating-linear-gradient(135deg,var(--k) 0 3px,transparent 3px 6px); } .stMarkdown .lx-sum p { display:flex; flex-wrap:wrap; gap:2px 14px; margin:8px 0 0 !important; font-size:12.5px !important; line-height:1.7 !important; color:var(--muted) !important; } .lx-sum p b { font-weight:600; color:var(--strong); } .lx-sum p span::before { content:''; display:inline-block; width:8px; height:8px; border-radius:2px; background:var(--k); margin-right:5px; } .lx-sum p .z { font-size:14px; }
.stMarkdown .lx .lx-ln { font-size:14px !important; font-weight:600; color:var(--strong) !important; margin:14px 0 0 !important; } .lx-ln:empty { display:none; } .stMarkdown ul.lx-5 { list-style:none; margin:10px 0 0 !important; padding:0 !important; display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:0 34px; } .lx-5 > li { display:grid; grid-template-columns:84px minmax(60px,1fr) 44px; gap:2px 12px; align-items:center; margin:0 !important; padding:10px 0 9px !important; border-top:1px solid var(--line2); font-size:13px !important; } .lx-5 > li > b { display:flex; align-items:center; gap:6px; font-weight:600; color:var(--strong); white-space:nowrap; } .lx-5 .g { display:grid; grid-template-columns:minmax(0,1fr) 26px; gap:8px; align-items:center; } .lx-5 .g i { display:block; height:7px; border-radius:4px; background:var(--track); overflow:hidden; } .lx-5 .g u { display:block; height:100%; background:var(--k); text-decoration:none; } .lx-5 .ref .g u { background:var(--faint); } .lx-5 .g em { font-style:normal; font-size:12.5px; font-weight:600; color:var(--text); text-align:right; font-variant-numeric:tabular-nums; } .lx-5 strong { font-size:13.5px; font-weight:600; text-align:right; color:var(--strong); font-variant-numeric:tabular-nums; } .lx-5 .ref strong { font-weight:400; font-size:12px; color:var(--muted); } .stMarkdown .lx-5 p { grid-column:1 / 4; font-size:13px !important; line-height:1.6 !important; color:var(--text) !important; } .stMarkdown .lx-5 small { display:block; font-size:12px !important; color:var(--warn); }
.lx-c { margin-top:12px; padding:12px 14px; border-radius:10px; background:color-mix(in srgb,var(--warn) 8%,var(--panel)); } .lx-c > b { display:flex; align-items:center; gap:6px; font-size:13px; font-weight:600; color:var(--strong); } .lx-c > b em { font-style:normal; font-size:12px; font-weight:500; color:var(--muted); margin-left:4px; } .lx-c > b em.hot { color:var(--warn); } .stMarkdown .lx-c ul { list-style:none; margin:6px 0 0 !important; padding:0 !important; } .stMarkdown .lx-c li { margin:0 !important; padding:0 !important; font-size:13px !important; line-height:1.65 !important; } .stMarkdown .lx-c p { display:flex; flex-wrap:wrap; gap:2px 18px; margin:6px 0 0 !important; font-size:12.5px !important; color:var(--muted) !important; } .lx-c p b { color:var(--strong); font-weight:600; }
.kd-bd .lx-m { margin-top:10px; } .kd-bd .lx-m > summary { display:block; list-style:revert; cursor:pointer; padding:8px 0; font-size:13px; font-weight:500; color:var(--accent); } .kd-bd.in .x { padding:10px 0 4px !important; background:none !important; }

/* ---- 兩張圖並排 */
.lx-2 { display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr); gap:16px; margin:0 0 18px; } .lx-cd { container-type:inline-size; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:16px 20px 16px; min-width:0; } .lx-cd > .hh { font-size:15px; font-weight:600; color:var(--strong); line-height:1.5; margin-bottom:10px; } .stMarkdown .lx-cd .hh small, .stMarkdown .lx-cd .h2 small { font-size:12.5px !important; font-weight:400; color:var(--muted); margin-left:10px; } .lx-cd .h2 { font-size:13px; font-weight:600; color:var(--strong); margin:14px 0 6px; padding-top:12px; border-top:1px solid var(--line2); }
.lx-pl { display:block; width:100%; height:auto; } .lx-pl .g { stroke:var(--line2); stroke-width:1; } .lx-pl .a { font-size:12px; fill:var(--muted); } .lx-pl .ax { font-size:12px; fill:var(--muted); } .lx-pl .z { fill:var(--b); fill-opacity:.075; } .lx-pl .zt { font-size:12px; fill:var(--accent); } .lx-pl .r { stroke:var(--faint); stroke-width:1.2; stroke-dasharray:3 4; fill:none; } .lx-pl .rt { font-size:12px; fill:var(--muted); } .lx-pl .d { fill:var(--b); stroke:var(--panel); stroke-width:2; } .lx-pl .n { fill:var(--strong); font-weight:500; paint-order:stroke; stroke:var(--panel); stroke-width:3px; stroke-linejoin:round; }
.stMarkdown ul.lx-sec, .stMarkdown ul.lx-av, .stMarkdown ul.lx-gz { list-style:none; margin:0 !important; padding:0 !important; } .lx-sec li { display:grid; grid-template-columns:96px auto minmax(0,1fr); gap:0 12px; align-items:center; margin:0 !important; padding:5px 0 !important; font-size:13px !important; } .lx-sec li b { font-weight:500; color:var(--strong); } .lx-sec .sq { display:flex; gap:3px; } .lx-sec .sq i { width:15px; height:15px; border-radius:3px; background:var(--b); opacity:.45; } .lx-sec .hot .sq i { background:var(--warn); opacity:.9; } .lx-sec li em { font-style:normal; font-size:12.5px; color:var(--muted); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .stMarkdown .lx-cd .nt { font-size:12.5px !important; line-height:1.65 !important; color:var(--muted) !important; margin:6px 0 0 !important; }
.lx-av li, .lx-gz li { display:grid; grid-template-columns:78px minmax(0,1fr) 34px; gap:10px; align-items:center; margin:0 !important; padding:4px 0 !important; font-size:13px !important; } .lx-av li b { display:flex; align-items:center; gap:6px; font-weight:500; color:var(--strong); } .lx-av i, .lx-gz i { position:relative; display:block; height:7px; border-radius:4px; background:var(--track); } .lx-av u, .lx-gz u { position:absolute; left:0; top:0; bottom:0; border-radius:4px; background:var(--k,var(--b)); text-decoration:none; } .lx-av .ref u { background:var(--faint); } .lx-av s, .lx-gz s { position:absolute; left:50%; top:-3px; bottom:-3px; width:1.5px; background:var(--strong); opacity:.5; } .lx-av em, .lx-gz em { font-style:normal; font-weight:600; text-align:right; color:var(--strong); font-variant-numeric:tabular-nums; } .lx-gz { margin-top:8px !important; } .lx-gz li { grid-template-columns:62px minmax(0,1fr) 44px; } .lx-gz li b { font-weight:400; color:var(--muted); }

.stMarkdown ul.lx-pf { list-style:none; margin:0 !important; padding:0 !important; } .lx-pf li { display:grid; grid-template-columns:128px minmax(0,1fr) 54px 74px; gap:0 14px; align-items:center; margin:0 !important; padding:8px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .lx-pf li:first-child { border-top:0; } .lx-pf li.cnt { --k:var(--ksize); } .lx-pf li:not(.cnt) + li.cnt { border-top:1px solid var(--line); margin-top:4px !important; } .lx-pf li > span { display:flex; align-items:center; gap:6px; font-weight:500; color:var(--strong); white-space:nowrap; } .lx-pf i { position:relative; display:block; height:18px; } .lx-pf i::before { content:''; position:absolute; left:0; right:0; top:8.5px; height:1px; background:var(--line2); } .lx-pf s { position:absolute; left:50%; top:0; bottom:0; width:1.5px; background:var(--faint); } .lx-pf u { position:absolute; top:6px; height:6px; border-radius:3px; background:var(--k); opacity:.3; text-decoration:none; } .lx-pf i b { position:absolute; top:3px; width:12px; height:12px; margin-left:-6px; border-radius:50%; background:var(--panel); border:2px solid var(--k); } .lx-pf .ok i b { background:var(--k); } .lx-pf .ok u { opacity:.55; } .lx-pf strong { font-size:14px; font-weight:600; text-align:right; color:var(--strong); font-variant-numeric:tabular-nums; } .lx-pf em { font-style:normal; font-size:12.5px; color:var(--muted); } .lx-pf .ok em { color:var(--accent); font-weight:600; }

@media (max-width:1100px) { .stMarkdown .lx-fd { grid-template-columns:minmax(0,1fr); } } .lx-fd { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; align-items:start; margin:0 0 18px; } .lx-fd > details > summary { list-style:none; cursor:pointer; display:flex; align-items:baseline; flex-wrap:wrap; gap:2px 10px; min-height:28px; padding:12px 18px; background:var(--panel); border:1px solid var(--edge); border-radius:12px; } .lx-fd > details > summary::-webkit-details-marker { display:none; } .lx-fd > details > summary::before { content:'›'; display:inline-block; width:10px; color:var(--accent); font-weight:600; transition:transform .15s ease; } .lx-fd > details[open] > summary::before { transform:rotate(90deg); } .lx-fd summary b { font-size:14.5px; font-weight:600; color:var(--strong); } .lx-fd summary span { font-size:12.5px; color:var(--muted); } .lx-fd > details[open] { grid-column:1 / -1; } .lx-fd > details > .lx-cd { margin:8px 0 0; } @media (max-width:760px) { .lx-fd { grid-template-columns:1fr; gap:8px; } .lx-fd > details > summary { padding:11px 16px; } }
/* ---- 頁首三格 */
.lx-3 { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); position:relative; z-index:2; } .kd-hd .lx-v { display:block; min-width:0; padding:2px 18px 0; border-left:1px solid rgb(255 255 255/.16); text-decoration:none !important; } .kd-hd .lx-3 > :first-child { border-left:0; padding-left:0; } .kd-hd .lx-v .t { display:block; font-size:12px !important; line-height:1.5; color:rgb(255 255 255/.66) !important; margin:0; white-space:nowrap; } .kd-hd .lx-v .v { display:flex; align-items:center; gap:10px; height:34px; margin:0 !important; font-size:inherit !important; } .stMarkdown .kd-hd .lx-v p { font-size:12.5px !important; line-height:1.55 !important; color:rgb(255 255 255/.78) !important; margin:0 !important; } .kd-hd .lx-v p b { font-weight:600; color:#fff; } .kd-hd .lx-v p em { font-style:normal; color:rgb(255 255 255/.62); margin-left:7px; white-space:nowrap; }
.lx-v .big { font-size:26px; font-weight:600; color:#fff; letter-spacing:-.02em; } .lx-v .seg { display:flex; gap:3px; } .lx-v .seg i { width:9px; height:9px; border-radius:2px; background:rgb(255 255 255/.18); } .lx-v .seg .on { background:#9db9f5; } .lx-v .seg .at { background:#e9b14c; } .lx-v .dots { display:flex; gap:7px; } .lx-v .dots i { width:13px; height:13px; border-radius:50%; border:1.5px solid rgb(255 255 255/.42); } .lx-v .dots .on { background:#9db9f5; border-color:#9db9f5; }
.lx-v .flow { display:flex; align-items:center; } .lx-v .flow i { position:relative; width:13px; height:13px; border-radius:50%; border:1.5px solid rgb(255 255 255/.42); } .lx-v .flow i + i { margin-left:16px; } .lx-v .flow i + i::before { content:''; position:absolute; right:calc(100% + 1.5px); top:50%; width:16px; height:1.5px; margin-top:-.75px; background:rgb(255 255 255/.3); } .lx-v .flow .ok { background:#6fd0bf; border-color:#6fd0bf; } .lx-v .flow .run { border-color:#e9b14c; background:rgb(233 177 76/.35); } .kd-hd .lx-v.bad p b { color:#ffcf7a; }
.kd-hd.q .tx { flex:1 1 0; min-width:0; } .kd-hd.q .lx-3 { flex:none; width:min(44%,470px); } .kd-hd.q h1 { font-size:28px !important; }

.kd-bd.one .lx-sum { margin:14px 0 0; } .kd-bd.one .tt0 .lx-rg { margin-left:auto; }

/* ---- 手機與窄欄 */
@container (max-width:879px) { .lx .hd { display:none; } .lx-r > summary { grid-template-columns:20px minmax(0,1fr) 116px 54px; gap:4px 12px; padding:13px 16px 12px 12px; min-height:0; } .lx-r .sp, .lx-r .rq { display:none; } .stMarkdown .lx-r .wy { grid-column:2 / 5; grid-row:2; font-size:12.5px !important; color:var(--muted) !important; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .lx-r .lx-rg { grid-column:4; grid-row:1; } .stMarkdown .lx-r ul.lx-eq { grid-column:3; grid-row:1; gap:0 6px; } .kd-bd.in { padding:14px 16px 16px; } .lx > .nt { padding:10px 16px 12px !important; } .stMarkdown .lx .lx-ln { font-size:14px !important; font-weight:600; color:var(--strong) !important; margin:14px 0 0 !important; } .lx-ln:empty { display:none; } .stMarkdown ul.lx-5 { grid-template-columns:1fr; } }
@container (min-width:620px) and (max-width:879px) { .lx-r > summary { grid-template-columns:22px minmax(130px,1fr) 100px 132px 84px 54px; gap:4px 18px; } .lx-r .sp, .lx-r .rq { display:block; } .lx-r .sp { grid-column:3; grid-row:1; } .stMarkdown .lx-r ul.lx-eq { grid-column:4; } .lx-r .rq { grid-column:5; grid-row:1; } .lx-r .lx-rg { grid-column:6; } .stMarkdown .lx-r .wy { grid-column:2 / 7; } }
@media (max-width:1100px) { .kd-hd.q { display:block; } .kd-hd.q .lx-3 { width:auto; border-top:1px solid rgb(255 255 255/.16); padding-top:12px; margin-top:14px; } .kd-hd.q figure { position:absolute; right:-26px; top:-26px; opacity:.4; z-index:0; } .kd-hd.q figcaption { display:none; } }
@media (max-width:900px) { .lx-2 { grid-template-columns:1fr; } } @container (max-width:520px) { .lx-pf li { grid-template-columns:104px minmax(0,1fr) 46px; gap:0 10px; } .lx-pf em { display:none; } }
@media (max-width:760px) { .kd-bd.one .tt0 .chop { display:none; } .kd-bd.one .tt0 .px { margin-left:0 !important; text-align:left !important; } .kd-hd .lx-v { padding:0 0 0 12px; } .lx-v .dots { gap:5px; } .lx-v .dots i, .lx-v .flow i { width:11px; height:11px; } .lx-v .flow i + i { margin-left:9px; } .lx-v .flow i + i::before { width:9px; } .lx-v .big { font-size:23px; } .lx-v .seg { gap:2px; } .lx-v .seg i { width:6px; height:6px; } .lx-v .v { gap:7px !important; } .kd-hd .lx-v p em { display:block; margin-left:0; } .lx-cd { padding:15px 16px 14px; }
 [data-testid="stToolbarActions"] { display:none !important; }
 body:has([data-testid="stToolbarActionButton"]) .kq-tabbar { padding-bottom:calc(46px + env(safe-area-inset-bottom)) !important; } body:has([data-testid="stToolbarActionButton"]) .block-container { padding-bottom:140px !important; } }
@media (prefers-reduced-motion:reduce) { .lx-r > summary { transition:none; } }
@media print { .lx, .lx-cd { box-shadow:none !important; break-inside:avoid; } }
"""
