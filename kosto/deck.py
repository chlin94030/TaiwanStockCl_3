"""v3.53.0 名單總表與總覽的版面元件（v3.52.0 初版）。一頁看完：現在能不能加買、大盤、模型實際成績、每一檔的分數從哪幾面來、理由是什麼、要注意什麼。

畫面規矩（以後加東西也照這個）
· 先講「模型真的加了幾分」，再講「在同池排哪裡」。兩件事分開寫，方向相反時要寫出來。
· 沒有直接加分的面向（正式中線是籌碼）用虛線欄位，標「直接加分 0%」，只當參考。
· 五個面向各一個顏色和一個小圖示，每一頁都一樣；紅綠只用在漲跌；琥珀色只用在要注意。
· 不用「推薦、必買」這類會被當成指令的字。名次就寫名次，分數就寫分數。
· 細節收在列裡，點開才看：逐項指標、模型怎麼加分、什麼情況算看錯、下一個公布日。
這裡只排版，不計算；數字由 kosto/facets.py、kosto/note.py、kosto/capgate.py 給。線刻與封存章在 kosto/mint.py。"""
from __future__ import annotations

import html as _h
import math
import re

import numpy as np

from . import facets as FA
from . import mint as MT
from . import pricetag as PT

esc = lambda x: _h.escape(str(x), quote=True)                                                             # noqa: E731
COLS = ("tech", "fund", "value", "chip")
nb = lambda s: re.sub(r"\d+／\d+ 份", lambda m: f"<span class='nb'>{m[0]}</span>", s)                              # noqa: E731  「0／12 份」不斷行
sg = lambda v, d=1: "0" if abs(v) < .5 * 10 ** -d else f"{'+' if v > 0 else '−'}{abs(v):.{d}f}"                       # noqa: E731  加減分一律帶號


def spark(y, w: int = 88, h: int = 26, cls: str = "") -> str:
    """一條小走勢線，底下淡淡一層，最後一點加圓點。"""
    v = np.asarray([] if y is None else y, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return ""
    lo, hi = float(v.min()), float(v.max())
    X, Y = (lambda i: 2 + i * (w - 6) / (len(v) - 1)), (lambda q: h - 4 - (q - lo) / ((hi - lo) or 1) * (h - 8))
    d = "M" + " L".join(f"{X(i):.1f} {Y(q):.1f}" for i, q in enumerate(v))
    return (f"<svg class='kd-sp {cls}' viewBox='0 0 {w} {h}' width='{w}' height='{h}' aria-hidden='true'><path class='ar' d='{d} L{X(len(v) - 1):.1f} {h} L2 {h}Z'/><path class='ln' d='{d}'/>"
            f"<circle cx='{X(len(v) - 1):.1f}' cy='{Y(v[-1]):.1f}' r='2.4'/></svg>")


# ------------------------------------------------------------------------------------------ 票面：頁首
def head(meta: list[str], title: str, sub: str = "", facts: list[tuple] = (), seed: str = "", sealed: bool | None = None, stop: bool = False, extra: str = "") -> str:
    """頁首的票面。meta＝灰色小字（時間、資料日）；facts＝[(標籤, 值, 等級)]，等級 warn 時用琥珀色。
    seed＝名單的雜湊（有給才畫封存章）；sealed＝開盤前有沒有正式封存。"""
    f = "".join(f"<div class='{esc(c)}'><dt>{esc(a)}</dt><dd>{esc(b)}</dd></div>" for a, b, c in facts)
    mk = ""
    if seed:
        mk = (f"<figure title='這個圖案由名單的雜湊 {esc(seed[:12])} 畫出來；名單或權重改一個字，圖案就不一樣'>{MT.seal(seed, bool(sealed), size=112)}"
              f"<figcaption><b>{'開盤前正式封存' if sealed else '還沒正式封存'}</b><span>{esc(seed[:4])} {esc(seed[4:8])}</span></figcaption></figure>")
    return (f"<section class='kd-hd{' off' if stop else ''}{' q' if extra else ' sl' if seed else ''}'>{MT.band(seed or 'kosto', cls='bg')}<div class='tx'><p class='mt'>{' '.join(f'<span>{esc(m)}</span>' for m in meta if m)}</p><h1>{title}</h1>"
            + (f"<p class='sb'>{sub}</p>" if sub else "") + (f"<dl>{f}</dl>" if f else "") + f"</div>{extra}{mk}</section>")


def tile(title: str, body: str, link: str = "", href: str = "") -> str:
    return f"<section class='kd-t'><div class='hh' role='heading' aria-level='2'>{esc(title)}" + (f"<a href='{esc(href)}' target='_self'>{esc(link)}</a>" if link else "") + f"</div>{body}</section>"


def tiles(xs: list[str]) -> str:
    return f"<div class='kd-ts n{len(xs)}'>{''.join(xs)}</div>" if xs else ""


def ring(k: int, big: str, n: int = 6, size: int = 92) -> str:
    """六關的環：過了實心、停在哪一關琥珀色、後面留白；中間是此刻可以新增多少。"""
    r, c, gap, out = 40.0, 50.0, 7.0, ""
    for i in range(n):
        a0, a1 = math.radians(-90 + 360 / n * i + gap / 2), math.radians(-90 + 360 / n * (i + 1) - gap / 2)
        out += f"<path class='{'ok' if i < k else 'at' if i == k else ''}' d='M{c + r * math.cos(a0):.2f} {c + r * math.sin(a0):.2f}A{r} {r} 0 0 1 {c + r * math.cos(a1):.2f} {c + r * math.sin(a1):.2f}'/>"
    return f"<svg class='kd-rg' viewBox='0 0 100 100' width='{size}' height='{size}' role='img' aria-label='六關過了 {k} 關，此刻可新增 {esc(big)}'>{out}<text x='50' y='58'>{esc(big)}</text></svg>"


def gates(g: dict | None) -> str:
    """六道關卡：環＋六個字，停在哪一關就寫那一關為什麼。"""
    from .road import stop_of
    if not g:
        return "<p class='nt'>還沒有資格判定的結果。</p>"
    k, st = stop_of(g), g["steps"]
    li = "".join(f"<li class='{'ok' if i < k else 'at' if i == k else ''}' title='{esc(s['zh'])}：{esc(s['why'])}'>{esc(s['zh'])}</li>" for i, s in enumerate(st))
    say = f"卡在第 {k + 1} 關「{esc(st[k]['zh'])}」：{nb(esc(st[k]['why']))}。" if k < 6 else "六關都過了。"
    return f"<div class='cap'>{ring(k, f'{g['addable']:.0%}')}<ol class='six'>{li}</ol></div><p class='sy'>{say}</p>"


def market(px: float, chg_html: str, line, dist: float | None, kv: list[tuple]) -> str:
    """大盤：指數、漲跌、半年走勢、離年線與兩三個數字。"""
    d = "" if dist is None else f"<div><dt>離年線</dt><dd>{dist:+.1%}</dd></div>"
    return (f"<div class='mk'><div><b>{px:,.0f}</b><em>{chg_html}</em></div>{spark(line, 132, 46, 'big')}</div><dl class='kv'>{d}" + "".join(f"<div><dt>{esc(a)}</dt><dd>{b}</dd></div>" for a, b in kv) + "</dl>")


def race(a, b, w: int = 300, h: int = 74) -> str:
    """模型與 0050 兩條淨值，同一把尺；細線是起點。a、b＝累積報酬（0＝起點）。"""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 10 or len(a) != len(b) or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return ""
    lo, hi = min(a.min(), b.min(), 0.0), max(a.max(), b.max(), 0.0)
    X, Y = (lambda i: 2 + i * (w - 8) / (len(a) - 1)), (lambda q: 6 + (hi - q) / ((hi - lo) or 1) * (h - 12))
    p = lambda v: "M" + " L".join(f"{X(i):.1f} {Y(q):.1f}" for i, q in enumerate(v))                       # noqa: E731
    return (f"<svg class='kd-rc' viewBox='0 0 {w} {h}' preserveAspectRatio='none' role='img' aria-label='模型 {a[-1]:+.1%}，同期 0050 {b[-1]:+.1%}'><path class='z' d='M2 {Y(0):.1f}H{w - 6}'/>"
            f"<path class='g' d='{p(b)}'/><path class='m' d='{p(a)}'/></svg>")


def perf(rows: list[tuple], days: int = 0, curve: str = "", zh: str = "") -> str:
    """上線以來扣成本：每個期間一列，模型、同期 0050、相差。rows＝[(名稱, 模型, 0050)]。相差用原始數字相減，再四捨五入。"""
    ok = [r for r in rows if r[1] is not None and r[2] is not None and np.isfinite(r[1]) and np.isfinite(r[2])]
    if not ok:
        return "<p class='nt'>還沒有上線以後的紀錄。</p>"
    li = "".join(f"<tr><th>{esc(n)}</th><td>{a:+.1%}</td><td>{b:+.1%}</td><td>{sg(100 * (a - b))}</td></tr>" for n, a, b in ok)
    lg = f"<div class='rc'>{curve}<p><i class='m'></i>{esc(zh)}模型<i class='g'></i>同期 0050</p></div>" if curve else ""
    return (f"{lg}<table class='pf'><thead><tr><th></th><td>模型</td><td>0050</td><td>差（百分點）</td></tr></thead><tbody>{li}</tbody></table>"
            + (f"<p class='nt'>{days} 個交易日，樣本還太少，不能當成實力。</p>" if days else ""))


def events(xs: list[tuple]) -> str:
    """接下來的日期：[(日期, 事情, 還有幾天)]；沒給天數就不寫。"""
    if not xs:
        return "<p class='nt'>近期沒有排定的大事。</p>"
    li = ""
    for x in xs:
        a, b, d = (*x, None)[:3]
        m, _, q = str(a).partition("/")
        li += f"<li><b><i>{esc(m)}月</i>{esc(q)}</b><span>{esc(b)}" + (f"<small>{'今天' if d == 0 else f'{d} 天後'}</small>" if d is not None else "") + "</span></li>"
    return f"<ul class='ev'>{li}</ul>"


def strip(xs: list[tuple]) -> str:
    """接下來的大事收成一行：日期、內容、還有幾天。"""
    return "<p class='kd-nx'><b>接下來</b>" + "".join(f"<span><i>{esc(d)}</i>{esc(t)}<em>{'今天' if n == 0 else '明天' if n == 1 else f'{n} 天後'}</em></span>" for d, t, n in xs) + "</p>" if xs else ""


def headline(tl: dict, rs: list[dict], zh: str = "中線", share: dict | None = None) -> str:
    """名單的一句結論：幾檔、分數主要從哪一面來。只講事實，不講買賣。"""
    n = tl["n"]
    if not n:
        return f"今天的{zh}名單沒有符合條件的股票"
    m = means(rs)
    if m["total"]:
        k = sorted((q for q in FA.BLOCKS if m[q] > 0), key=lambda q: -m[q])[:2]
        if k:
            two = len(k) > 1 and m[k[1]] >= .15 * m["total"]
            return f"{zh}名單 {n} 檔，分數主要來自" + "和".join(f"<span class='nb'>{esc(name(q))}</span>" for q in (k if two else k[:1]))
    on = FA.scored(share) or list(FA.MAIN)
    k = max(on, key=lambda q: tl["facets"].get(q, 0))
    return f"{zh}名單 {n} 檔，{tl['facets'].get(k, 0)} 檔的{FA.ZH[k]}排在同池前 30%"


name = lambda k: FA.ZH.get(k, FA.SIZE_ZH)                                                                  # noqa: E731


def means(rs: list[dict]) -> dict:
    """名單平均：六塊各加了幾分、合計。"""
    pts = [r["pts"] for r in rs if r.get("pts")]
    return {k: float(np.mean([p[k] for p in pts])) if pts else 0.0 for k in (*FA.BLOCKS, "total")}


# ------------------------------------------------------------------------------------------ 名單總表
def stack(p: dict | None, lim: tuple[float, float], h: int = 12) -> str:
    """一檔的分數組成：零線右邊是加分、左邊是扣分，六塊各一色，同一張表用同一把尺。"""
    if not p:
        return ""
    lo, hi = lim
    k = 100 / ((hi - lo) or 1)
    out, r, q = "", 0.0, 0.0
    for b in FA.BLOCKS:
        v = p[b]
        if abs(v) < .05:
            continue
        x = r if v > 0 else q + v
        out += f"<i class='k-{b}' style='left:{(x - lo) * k:.2f}%;width:{abs(v) * k:.2f}%' title='{esc(name(b))} {sg(v)} 分'></i>"
        r, q = (r + v, q) if v > 0 else (r, q + v)
    return f"<div class='sk' style='height:{h}px' role='img' aria-label='{'、'.join(f'{name(b)} {sg(p[b])}' for b in FA.BLOCKS if abs(p[b]) >= .05)}'><s style='left:{-lo * k:.2f}%'></s>{out}</div>"


def limits(rs: list[dict]) -> tuple[float, float]:
    ps = [r["pts"] for r in rs if r.get("pts")]
    lo = min((sum(min(p[b], 0) for b in FA.BLOCKS) for p in ps), default=0.0)
    hi = max((sum(max(p[b], 0) for b in FA.BLOCKS) for p in ps), default=1.0)
    return min(lo, 0.0), max(hi, 1.0)


def track(pos, key: str) -> str:
    """同池位置：一條軌道，後 40%、中段、前 30% 三段，一個圓點。"""
    if FA.level(pos) == "na":
        return "<div class='tr na'></div>"
    return f"<div class='tr k-{key}' role='img' aria-label='同池位置 {pos:.0f}'><u style='left:{min(max(pos, 2), 98):.0f}%'></u></div>"


def _cell(key: str, r: dict, ref: bool = False) -> str:
    pos, p = r["pos"][key], (r.get("pts") or {}).get(key)
    v = FA.level(pos)
    pt = f"<b class='pt'>{'參考' if ref else sg(p) if p is not None else '–'}</b>"
    flip = "" if ref or p is None else FA.conflict(key, pos, p)
    return (f"<div class='c k-{key} {v}{' ref' if ref else ''}'><span class='lb'>{MT.icon(key)}{FA.ZH[key]}</span><div class='v'>{pt}<span class='tg {v}'>{FA.verdict(key, pos)}</span>" + (f"<em>{pos:.0f}</em>" if v != "na" else "")
            + f"</div>{track(pos, key)}<p>{esc(r['say'][key])}</p>" + (f"<p class='fl'>{flip}</p>" if flip else "") + "</div>")


def _risk(r: dict) -> str:
    w = FA.risk_word(r["pos"]["calm"])
    p = (r.get("pts") or {}).get("calm")
    pt = f"<em>穩定度 {sg(p)} 分</em>" if p is not None and abs(p) >= .05 else ""
    return f"<div class='c w'><span class='lb'>{MT.icon('care')}要注意</span><div class='v'><span class='tg {'hot' if w == '高' else 'md'}'>風險{w}</span>{pt}</div><ul>{''.join(f'<li>{esc(x)}</li>' for x in r['care'])}</ul>{f'<p class=rk>{PT.line(r.get("tag"))}</p>' if PT.line(r.get("tag")) else ''}</div>"


def _bars(ind: list[tuple]) -> str:
    out = ""
    for f, zh, p in ind:
        nm = esc(zh.split("（")[0].split("(")[0])
        out += f"<li><span title='{esc(zh)}'>{nm}</span>" + (f"<i><u style='width:{100 * p:.0f}%' class='{FA.level(100 * p)}'></u></i><b>{100 * p:.0f}</b>" if p is not None else "<i></i><b>缺</b>") + "</li>"
    return out


def _contrib(det: list[dict], n: int = 3) -> str:
    """模型分數怎麼來：加分最多與扣分最多的各 n 項，同一把尺。"""
    d = sorted(det or [], key=lambda q: -float(q["contrib"]))
    up, dn = [q for q in d if float(q["contrib"]) > .0005][:n], [q for q in d[::-1] if float(q["contrib"]) < -.0005][:n]
    m = max([abs(float(q["contrib"])) for q in up + dn], default=1.0)
    li = "".join(f"<li class='{'ad' if float(q['contrib']) > 0 else 'su'} k-{FA.facet_of(q['factor']) if q.get('factor') else 'size'}'><span>{esc(q['zh'].split('（')[0].split('(')[0])}</span><i><u style='width:{100 * abs(float(q['contrib'])) / m:.0f}%'></u></i><b>{sg(100 * float(q['contrib']))}</b></li>" for q in up + dn)
    return f"<ul class='mg'>{li}</ul>" + ("" if dn else "<p class='nt'>模型內沒有扣分項；不代表沒有風險。</p>")


def _ledger(det: list[dict]) -> str:
    """逐因子的底帳：原始值、同池百分位、實際係數、貢獻、來源與公布時間（3.49.7 起每一個理由都要能往回查）。"""
    if not det:
        return ""
    tr = "".join(f"<tr><td>{esc(d['zh'])}</td><td>{'缺值' if d.get('raw') is None else format(d['raw'], '.4g')}</td><td>{'–' if d.get('pct') is None else format(d['pct'], '.0%')}</td><td>{d['coef']:+.3f}</td><td>{d['contrib']:+.3f}</td>"
                 f"<td class='l'>{esc(d.get('source', ''))}<br>資料 {esc(d.get('asof') or '–')}，{esc(d.get('published', ''))}</td></tr>" for d in det)
    return (f"<details class='fx'><summary>逐因子底帳：{len(det)} 個因子的原始值、係數與來源</summary><div class='kq-scroll'><table class='kd-tb'><thead><tr><th>因子</th><th>原始值</th><th>同池百分位</th><th>實際係數</th><th>貢獻</th><th class='l'>來源與時間</th></tr></thead><tbody>{tr}</tbody></table></div>"
            "<p class='nt'>貢獻＝（同池百分位 − 50%）× 係數；乘 100 就是上面的加減分。從 50 分（同池平均）加起來就是總分，滿分 100。只代表相對順位，不是預期報酬。</p></details>")


def _more(r: dict, kw: dict, link: bool = True) -> str:
    """點開以後：逐項位置、模型怎麼給分、價位與什麼情況算看錯。"""
    a = "".join(f"<div class='k-{k}'><div class='hs'>{MT.icon(k)}{FA.ZH[k]}{'' if r['pos'][k] is None else f' <b>{r["pos"][k]:.0f}</b>'}</div><ul class='ib'>{_bars(r['ind'][k])}</ul></div>" for k in FA.FACETS)
    det, miss = r.get("detail") or [], int(r.get("missing") or 0)
    sz = (r.get("pts") or {}).get("size")
    fx = [("名次", f"第 {r['rank']} 名" + (f"，{r['mv']}" if r.get("mv") else "")), ("持有", f"{kw['days']} 個交易日" if kw.get("days") else ""), ("公司規模", f"{sg(sz)} 分" if sz is not None and abs(sz) >= .05 else ""),
          ("占名單", f"{r['w']:.0%}（紙上權重，不是建議部位）" if r.get("w") else ""), ("資料", f"{len(det) - miss}／{len(det)} 項有值" + (f"，截至 {kw['asof']}" if kw.get("asof") else "") if det else ""),
          ("別的名單", f"{kw.get('other_zh', '')}也選到；用的是同一組分數，不是多一個理由" if r.get("other") else ""), ("來回成本", f"約 {kw['cost']:.2%}" if kw.get("cost") and not (r.get("tag") or {}).get("cost") else ""), ("前瞻證據", kw.get("evidence", "")), ("最差的一次", kw.get("worst", ""))]
    lv = r.get("levels")
    tg = PT.rows(r.get("tag"))
    pr = [("參考買進區", f"{lv[0]}～{lv[1]}"), ("追價上限", lv[2]), ("警戒價", lv[3])] if lv else []
    dl = lambda xs: "<dl>" + "".join(f"<div><dt>{esc(p)}</dt><dd>{esc(q)}</dd></div>" for p, q in xs if q) + "</dl>"                                            # noqa: E731
    return (f"<div class='x'><div class='x1'>{a}</div><div class='x2'><div class='hs'>模型怎麼給分</div>{_contrib(det)}{dl(fx)}</div>"
            f"<div class='x3'>{r.get('chart') or ''}{"<div class='hs'>要付多少、可能怎麼晃</div>" + dl(tg) if tg else ''}{"<div class='hs'>價位參考</div>" + dl(pr) if pr else ''}<div class='hs'>什麼情況算看錯</div><ul class='wr'>{''.join(f'<li>{esc(q)}</li>' for q in r.get('wrong') or [])}</ul>"
            + (f"<p class='nt'>{esc(r['next'])}</p>" if r.get("next") else "") + (f"<p class='go'><a href='./stock?s={esc(r['t'])}' target='_self'>看{esc(r['name'] or r['t'])}的完整診斷</a></p>" if link else "") + f"</div>{_ledger(det)}</div>")


def _row(r: dict, kw: dict, lim: tuple, ref: tuple) -> str:
    p = r.get("pts")
    tot = f"<b>{p.get('s100', 50 + p['total']):.0f}</b><small>／100</small>" if p else "<b>–</b>"
    return (f"<details class='r'><summary>{MT.chop(r['sector'], r['rank'])}<div class='s'><a href='./stock?s={esc(r['t'])}' target='_self'>{esc(r['name'] or r['t'])}</a><em>{esc(r['t'])}　{esc(r['sector'])}</em>"
            f"<span class='px'><b>{r.get('px') or '–'}</b>{r.get('chg') or ''}</span>" + ("<small class='hv'>你已經有</small>" if r.get("held") else "") + "</div>"
            f"<div class='q'><div class='tt'>{tot}{spark(r.get('spark'), 78, 26)}</div>{stack(p, lim)}<p>{esc(r['line'])}</p></div>" + "".join(_cell(k, r, k in ref) for k in COLS) + _risk(r) + f"</summary>{_more(r, kw)}</details>")


def _hcol(key: str, share: dict | None, m: dict, ref: tuple, pool: str) -> str:
    if key in ref:
        return f"<div class='k-{key} ref'><b>{MT.icon(key)}{FA.ZH[key]}</b><span>直接加分 0%｜{esc(pool) if key == 'chip' else '只當參考'}</span></div>"
    s = [] if share is None else [f"占分數 {share.get(key, 0):.0%}"]
    return f"<div class='k-{key}'><b>{MT.icon(key)}{FA.ZH[key]}</b><span>{'・'.join([f'平均 {sg(m[key])} 分', *s])}</span></div>"


def refs(share: dict | None) -> tuple:
    """模型沒有給係數的欄位：只當參考。"""
    return tuple(k for k in COLS if share is not None and share.get(k, 0) <= 1e-6)


def board(rows: list[dict], share: dict | None = None, proof: dict | None = None, **kw) -> str:
    """名單總表。rows＝facets.rows() 加上價格、變動、權重、pts（六塊加減分）；share＝facets.share()；kw：pool＝母池怎麼來、days、asof…"""
    if not rows:
        return ""
    m, lim, ref = means(rows), limits(rows), refs(share)
    lg = "".join(f"<i class='k-{b}'>{name(b)}</i>" for b in FA.BLOCKS if any(abs((r.get("pts") or {}).get(b, 0)) >= .05 for r in rows))
    h = ("<div class='hd' aria-hidden='true'><div></div><div><b>股票</b><span>" + esc(kw.get("day") or "") + "收盤價</span></div><div><b>分數從哪裡來</b><span class='lg'>" + lg + "</span></div>"
         + "".join(_hcol(k, share, m, ref, kw.get("pool") or "選池可能用到") for k in COLS) + f"<div class='w'><b>{MT.icon('care')}要注意</b><span>最重要的兩件</span></div></div>")
    n = len(rows)
    more = f"<details class='mo'><summary>看全部 {n} 檔</summary></details>" if n > 3 else ""
    return f"<div class='kd-bd'>{h}{''.join(_row(r, kw, lim, ref) for r in rows)}{more}</div>"


def legend() -> str:
    return ("<p class='kd-lg'><span class='g'><b>+8.2</b>這一面加了幾分；從 50 分（同池平均）加起來就是總分，滿分 100</span><span class='g'><span class='tr k-size'><u style='left:82%'></u></span>同池位置，最右一段是前 30%</span>"
            "<em>不是上漲機率，也不是買賣指示</em></p>")


def proof_table(x: dict, zh: str, days: int, conf: dict | None = None) -> str:
    """每一面以前在前 30% 的那一群，後來比同池多多少：平均、九成五區間、樣本、一起校正後的結論。x＝facets.history()；conf＝facets.confirm() 或 pack()。"""
    if not x or not x.get("dates"):
        return "<p class='nt'>歷史樣本不足。</p>"
    h, rw = x["h"], (conf or {}).get("rows") or {}
    get = lambda k: rw.get((h, k)) or rw.get(f"{h}|{k}") or {}                                             # noqa: E731
    p = lambda v: "–" if v is None else sg(100 * v, 2)                                                     # noqa: E731
    mx = max([abs(100 * v) for k in (*FA.FACETS, "n0", "n1", "n2", "n3") for v in (get(k).get("lo"), get(k).get("hi")) if v is not None], default=1.0) or 1.0

    def ci(c):
        if c.get("lo") is None:
            return "<td class='ci'></td>"
        a, b, m = (50 + 50 * 100 * c[q] / mx for q in ("lo", "hi", "mean"))
        return f"<td class='ci'><div><s></s><i style='left:{a:.1f}%;width:{b - a:.1f}%'></i><u style='left:{m:.1f}%'></u></div></td>"

    def end(c):
        return "–" if not c else "校正後仍成立" if c.get("ok") else "看不出差別" if (conf or {}).get("full") else "三個期間算完才下結論"
    rows = [(f"<span class='k-{k}'>{MT.icon(k)}</span>{FA.ZH[k]}在前 30%", v["hi"], get(k)) for k, v in x["facets"].items()]
    rows += [(("三面都在前 30%" if c["k"] == 3 else "一面都沒有" if c["k"] == 0 else f"{c['k']} 面在前 30%") + f"<small>占母池 {c['share']:.0%}</small>", c, get(f"n{c['k']}")) for c in x["count"]]
    tr = "".join(f"<tr><td>{a}</td><td>{p(v['mean'])}</td><td>{'–' if c.get('lo') is None else f'{p(c["lo"])}～{p(c["hi"])}'}</td>{ci(c)}<td>{v['n']}</td><td class='l'>{end(c)}</td></tr>" for a, v, c in rows)
    n = (conf or {}).get("n")
    return (f"<div class='kq-scroll'><table class='kd-tb kd-ci'><thead><tr><th>同池裡的這一群</th><th>之後 {days} 日比同池多</th><th>九成五區間</th><th class='ci'>0 在中間</th><th>換股日</th><th class='l'>一起校正後</th></tr></thead><tbody>{tr}</tbody></table></div>"
            f"<p class='nt'>{esc(zh)}母池 {esc(x['pool'])}，{x['first']}～{x['last']}。單位是百分點，開盤買、開盤賣，沒有扣成本。區間已照持有期重疊放寬；" + (f"三個期間 {n} 個比較一起做 Holm 校正，" if n else "")
            + "校正後還站得住才算有差別。門檻與指標事先寫死，沒有拿來挑股票。</p>")


def versus(rs: list[dict], share: dict | None = None) -> str:
    """並排比較兩到三檔：先比分數組成，再一列一面。"""
    if len(rs) < 2:
        return ""
    lim, ref = limits(rs), refs(share)
    hd = "".join(f"<div class='nm'>{MT.chop(r['sector'], r['rank'] if isinstance(r['rank'], int) else None)}<div><a href='./stock?s={esc(r['t'])}' target='_self'>{esc(r['name'] or r['t'])}</a><em>{esc(r['t'])}　{esc(r['sector'])}</em></div>"
                 + (f"<div class='q'><div class='tt'><b>{r['pts'].get('s100', 50 + r['pts']['total']):.0f}</b><small>／100</small></div>{stack(r['pts'], lim)}</div>" if r.get("pts") else "") + f"<strong>{esc(r['line'])}</strong></div>" for r in rs)

    def cell(r, k):
        p, v = (r.get("pts") or {}).get(k), FA.level(r["pos"][k])
        pt = "參考" if k in ref else sg(p) if p is not None else "–"
        return f"<div class='c k-{k} {v}{' ref' if k in ref else ''}'><div class='v'><b class='pt'>{pt}</b><span class='tg {v}'>{FA.verdict(k, r['pos'][k])}</span></div>{track(r['pos'][k], k)}<p>{esc(r['say'][k])}</p></div>"
    tr = "".join(f"<div class='rw'><div class='lb k-{k}'>{MT.icon(k)}{FA.ZH[k]}</div>" + "".join(cell(r, k) for r in rs) + "</div>" for k in FA.FACETS)
    care = f"<div class='rw'><div class='lb'>{MT.icon('care')}要注意</div>" + "".join(f"<div class='c w'><ul>{''.join(f'<li>{esc(x)}</li>' for x in r['care'])}</ul></div>" for r in rs) + "</div>"
    return f"<div class='kd-bd kd-vs n{len(rs)}'><div class='rw h'><div class='lb'></div>{hd}</div>{tr}{care}</div>"


def single(r: dict, share: dict | None = None, proof: dict | None = None, **kw) -> str:
    """個股診斷：一檔的分數組成與五個面向攤開來看，細節直接展開。"""
    ref = tuple(k for k in FA.FACETS if share is not None and share.get(k, 0) <= 1e-6)
    p = r.get("pts")

    def cell(k):
        v, q = FA.level(r["pos"][k]), (p or {}).get(k)
        w = "直接加分 0%，只當參考" if k in ref else "" if share is None else f"占分數 {share.get(k, 0):.0%}"
        flip = "" if k in ref or q is None else FA.conflict(k, r["pos"][k], q)
        past = FA.proof_word((proof or {}).get(k))[0] if proof else ""
        return (f"<div class='c k-{k} {v}{' ref' if k in ref else ''}'><span class='lb'>{MT.icon(k)}{FA.ZH[k]}</span><div class='v'><b class='pt'>{'參考' if k in ref else sg(q) if q is not None else '–'}</b><span class='tg {v}'>{FA.verdict(k, r['pos'][k])}</span></div>"
                f"{track(r['pos'][k], k)}<p>{esc(r['say'][k])}</p>" + (f"<p class='fl'>{flip}</p>" if flip else "") + f"<p class='nt'>{'；'.join(x for x in (w, past) if x)}</p></div>")
    n = r.get("rank")
    who = f"模型第 {n} 名，{esc(r.get('mv') or '')}" if n not in (None, "–", 0) else esc(r.get("mv") or "模型沒有評分")
    from . import lens as LX                                                 # v3.56.0 滿分 100：環＋「平均 50 加上各面加減分」
    q = LX.ring(LX.s100(p), 64) if p else ""
    top = (f"<div class='tt0'>{MT.chop(r.get('sector') or '')}<div><b>{esc(r.get('name') or r['t'])}</b><em>{esc(r['t'])}　{esc(r.get('sector') or '')}</em></div><span class='px'><b>{r.get('px') or ''}</b>{r.get('chg') or ''}</span>{q}</div>")
    return (f"<div class='kd-bd one'>{top}{LX.sums(r)}<p class='ln'><b>{esc(r['line'])}</b><span>{who}</span>" + ("<span class='hv'>你已經有</span>" if r.get("held") else "") + f"</p><p class='th'>{esc(r.get('thesis') or '')}</p>"
            f"<div class='cells'>{''.join(cell(k) for k in FA.FACETS)}</div><div class='cr'><b>{MT.icon('care')}要注意</b><ul>{''.join(f'<li>{esc(x)}</li>' for x in r['care'])}</ul></div>{_more(r, kw, False)}</div>")


def lag_table(t, zh: dict) -> str:
    """和 0050 的差拆成五塊：每一格一條小長條，同一把尺，向右是贏、向左是輸。t＝kosto.lagwhy.table()。"""
    from .lagwhy import PARTS
    if t is None or not len(t):
        return ""
    m = max(abs(float(r[p])) for _, r in t.iterrows() for p in PARTS) or 1.0
    bar = lambda v: f"<i><u class='{'p' if v >= 0 else 'm'}' style='width:{50 * abs(v) / m:.1f}%'></u></i>"      # noqa: E731
    hd = "".join(f"<th>{p}</th>" for p in PARTS)
    tr = "".join(f"<tr><td>{esc(zh.get(r['h'], r['h']))}<small>{int(r['份數'])} 份</small></td>" + "".join(f"<td>{bar(float(r[p]))}{100 * float(r[p]):+.2f}</td>" for p in PARTS) + f"<td class='sum'>{100 * float(r['合計']):+.2f}</td></tr>" for _, r in t.iterrows())
    return f"<div class='kq-scroll'><table class='kd-tb kd-lag'><thead><tr><th>期間</th>{hd}<th>合計（百分點）</th></tr></thead><tbody>{tr}</tbody></table></div>"
