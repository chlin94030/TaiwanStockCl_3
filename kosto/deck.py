"""v3.52.0 名單總表與總覽的版面元件。一頁看完：現在能不能加買、大盤、模型實際成績、每一檔由哪幾面推薦、理由是什麼、要注意什麼。

畫面規矩（以後加東西也照這個）
· 一檔一列，欄位固定：技術面、基本面、籌碼面、估值、要注意。每一格都有結論、位置、帶數字的一句話。
· 藍色實心＝這一面推薦；琥珀色＝要注意；紅綠只用在漲跌。沒有插圖、沒有色塊、沒有粗線。
· 細節收在列裡，點開才看：逐項指標、模型怎麼加分、什麼情況算看錯、下一個公布日。
這裡只排版，不計算；數字由 kosto/facets.py、kosto/note.py、kosto/capgate.py 給。"""
from __future__ import annotations

import html as _h
import re

import numpy as np

from . import facets as FA

esc = lambda x: _h.escape(str(x), quote=True)                                                             # noqa: E731
COLS = ("tech", "fund", "chip", "value")
nb = lambda s: re.sub(r"\d+／\d+ 份", lambda m: f"<span class='nb'>{m[0]}</span>", s)                              # noqa: E731  「0／12 份」不斷行


def spark(y, w: int = 88, h: int = 26, cls: str = "") -> str:
    """一條小走勢線，最後一點加圓點。"""
    v = np.asarray([] if y is None else y, float)
    v = v[np.isfinite(v)]
    if len(v) < 5:
        return ""
    lo, hi = float(v.min()), float(v.max())
    X, Y = (lambda i: 2 + i * (w - 6) / (len(v) - 1)), (lambda q: h - 4 - (q - lo) / ((hi - lo) or 1) * (h - 8))
    return (f"<svg class='kd-sp {cls}' viewBox='0 0 {w} {h}' width='{w}' height='{h}' aria-hidden='true'><path d='M" + " L".join(f"{X(i):.1f} {Y(q):.1f}" for i, q in enumerate(v))
            + f"'/><circle cx='{X(len(v) - 1):.1f}' cy='{Y(v[-1]):.1f}' r='2.2'/></svg>")


# ------------------------------------------------------------------------------------------ 頁首與總覽磁磚
def head(meta: list[str], title: str, sub: str = "", facts: list[tuple] = ()) -> str:
    """meta＝灰色小字（時間、資料日）；facts＝[(標籤, 值, 等級)]，等級 warn 時用琥珀色。"""
    f = "".join(f"<div class='{esc(c)}'><dt>{esc(a)}</dt><dd>{esc(b)}</dd></div>" for a, b, c in facts)
    return (f"<section class='kd-hd'><div><p class='mt'>{' '.join(f'<span>{esc(m)}</span>' for m in meta if m)}</p><h1>{title}</h1>" + (f"<p class='sb'>{sub}</p>" if sub else "") + "</div>"
            + (f"<dl>{f}</dl>" if f else "") + "</section>")


def tile(title: str, body: str, link: str = "", href: str = "") -> str:
    return f"<section class='kd-t'><div class='hh' role='heading' aria-level='2'>{esc(title)}" + (f"<a href='{esc(href)}' target='_self'>{esc(link)}</a>" if link else "") + f"</div>{body}</section>"


def tiles(xs: list[str]) -> str:
    return f"<div class='kd-ts n{len(xs)}'>{''.join(xs)}</div>" if xs else ""


def gates(g: dict | None) -> str:
    """六道關卡縮成一條：過了實心、停在哪一關琥珀色、後面空心。"""
    from .road import stop_of
    if not g:
        return "<p class='nt'>還沒有資格判定的結果。</p>"
    k, st = stop_of(g), g["steps"]
    li = "".join(f"<li class='{'ok' if i < k else 'at' if i == k else ''}' title='{esc(s['zh'])}：{esc(s['why'])}'></li>" for i, s in enumerate(st))
    say = f"卡在第 {k + 1} 關「{esc(st[k]['zh'])}」：{nb(esc(st[k]['why']))}。" if k < 6 else "六關都過了。"
    return f"<div class='cap'><b>{g['addable']:.0%}</b><p>{say}</p></div><ol class='six' role='img' aria-label='六關過了 {k} 關'>{li}</ol>"


def market(px: float, chg_html: str, line, dist: float | None, kv: list[tuple]) -> str:
    """大盤：指數、漲跌、半年走勢、離年線與兩三個數字。"""
    d = "" if dist is None else f"<div><dt>離年線</dt><dd>{dist:+.1%}</dd></div>"
    return (f"<div class='mk'><div><b>{px:,.0f}</b><em>{chg_html}</em></div>{spark(line, 116, 40)}</div><dl class='kv'>{d}" + "".join(f"<div><dt>{esc(a)}</dt><dd>{b}</dd></div>" for a, b in kv) + "</dl>")


def perf(rows: list[tuple], days: int = 0) -> str:
    """上線以來扣成本：每個期間兩條長條，藍＝模型、灰＝同期 0050，共用一把尺。賠錢往左、賺錢往右，細線是 0。rows＝[(名稱, 模型, 0050)]。"""
    ok = [r for r in rows if r[1] is not None and r[2] is not None and np.isfinite(r[1]) and np.isfinite(r[2])]
    if not ok:
        return "<p class='nt'>還沒有上線以後的紀錄。</p>"
    v = [x for r in ok for x in r[1:3]]
    lo, hi = min(0.0, *v), max(0.0, *v)
    k = 100 / ((hi - lo) or 1.0)
    bar = lambda x, c: f"<i class='{c}' style='margin-left:{(min(x, 0) - lo) * k:.1f}%;width:{abs(x) * k:.1f}%'></i>"      # noqa: E731
    li = "".join(f"<div class='pf'><span>{esc(n)}</span><u style='--z:{-lo * k:.1f}%'>{bar(a, 'm')}{bar(b, 'g')}</u><b>{a:+.1%}</b><em>{b:+.1%}</em></div>" for n, a, b in ok)
    return f"<div class='pfs'><div class='pf h'><span></span><u></u><b>模型</b><em>0050</em></div>{li}</div>" + (f"<p class='nt'>{days} 個交易日，樣本還太少，不能當成實力。</p>" if days else "")


def events(xs: list[tuple]) -> str:
    """接下來的日期：[(日期, 事情)]。"""
    return "<ul class='ev'>" + "".join(f"<li><b>{esc(a)}</b><span>{esc(b)}</span></li>" for a, b in xs) + "</ul>" if xs else "<p class='nt'>近期沒有排定的大事。</p>"


def headline(tl: dict, rs: list[dict], zh: str = "中線") -> str:
    """名單的一句結論：哪幾檔三面都推薦；沒有就說哪一面最強。"""
    n = tl["n"]
    if not n:
        return f"今天的{zh}名單沒有符合條件的股票"
    a3 = [r["name"] or r["t"] for r in rs if all(FA.level(r["pos"].get(k)) == "hi" for k in FA.MAIN)]
    if a3:
        return f"{zh}名單 {n} 檔，技術、基本、籌碼三面都推薦的是" + '、'.join(f"<span class='nb'>{esc(x)}</span>" for x in a3[:3]) + (f"等 {len(a3)} 檔" if len(a3) > 3 else "")
    k = max(FA.MAIN, key=lambda q: tl["facets"][q])
    return f"{zh}名單 {n} 檔，沒有一檔三面都推薦；{FA.ZH[k]}最強，{tl['facets'][k]} 檔推薦"


# ------------------------------------------------------------------------------------------ 名單總表
def _tag(key: str, pos) -> str:
    v = FA.level(pos)
    return f"<span class='tg {v}'>{FA.verdict(key, pos)}</span>" + (f"<b>{pos:.0f}</b>" if v != "na" else "")


def _cell(key: str, r: dict) -> str:
    return f"<div class='c k-{key} {FA.level(r['pos'][key])}'><span class='lb'>{FA.ZH[key]}</span><div class='v'>{_tag(key, r['pos'][key])}</div><p>{esc(r['say'][key])}</p></div>"


def _risk(r: dict) -> str:
    w = FA.risk_word(r["pos"]["calm"])
    return f"<div class='c w'><span class='lb'>要注意</span><div class='v'><span class='tg {'hot' if w == '高' else 'md'}'>風險{w}</span></div><p>{'；'.join(esc(x) for x in r['care'])}</p></div>"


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
    li = "".join(f"<li class='{'ad' if float(q['contrib']) > 0 else 'su'}'><span>{esc(q['zh'].split('（')[0].split('(')[0])}</span><i><u style='width:{100 * abs(float(q['contrib'])) / m:.0f}%'></u></i><b>{float(q['contrib']):+.3f}</b></li>" for q in up + dn)
    return f"<ul class='mg'>{li}</ul>" + ("" if dn else "<p class='nt'>模型內沒有扣分項；不代表沒有風險。</p>")


def _ledger(det: list[dict]) -> str:
    """逐因子的底帳：原始值、同池百分位、實際係數、貢獻、來源與公布時間（3.49.7 起每一個理由都要能往回查）。"""
    if not det:
        return ""
    tr = "".join(f"<tr><td>{esc(d['zh'])}</td><td>{'缺值' if d.get('raw') is None else format(d['raw'], '.4g')}</td><td>{'–' if d.get('pct') is None else format(d['pct'], '.0%')}</td><td>{d['coef']:+.3f}</td><td>{d['contrib']:+.3f}</td>"
                 f"<td class='l'>{esc(d.get('source', ''))}<br>資料 {esc(d.get('asof') or '–')}，{esc(d.get('published', ''))}</td></tr>" for d in det)
    return (f"<details class='fx'><summary>逐因子底帳：{len(det)} 個因子的原始值、係數與來源</summary><div class='kq-scroll'><table class='kd-tb'><thead><tr><th>因子</th><th>原始值</th><th>同池百分位</th><th>實際係數</th><th>貢獻</th><th class='l'>來源與時間</th></tr></thead><tbody>{tr}</tbody></table></div>"
            "<p class='nt'>貢獻＝（同池百分位 − 50%）× 係數，加起來就是模型分數。只代表相對順位，不是預期報酬。</p></details>")


def _more(r: dict, kw: dict, link: bool = True) -> str:
    """點開以後：逐項位置、模型怎麼給分、價位與什麼情況算看錯。"""
    a = "".join(f"<div><div class='hs'>{FA.ZH[k]}{'' if r['pos'][k] is None else f' <b>{r["pos"][k]:.0f}</b>'}</div><ul class='ib'>{_bars(r['ind'][k])}</ul></div>" for k in FA.FACETS)
    det, miss = r.get("detail") or [], int(r.get("missing") or 0)
    fx = [("名次", f"第 {r['rank']} 名" + (f"，{r['mv']}" if r.get("mv") else "")), ("持有", f"{kw['days']} 個交易日" if kw.get("days") else ""),
          ("占名單", f"{r['w']:.0%}（紙上權重，不是建議部位）" if r.get("w") else ""), ("資料", f"{len(det) - miss}／{len(det)} 項有值" + (f"，截至 {kw['asof']}" if kw.get("asof") else "") if det else ""),
          ("別的名單", f"{kw.get('other_zh', '')}也選到；用的是同一組分數，不是多一個理由" if r.get("other") else ""), ("來回成本", f"約 {kw['cost']:.2%}" if kw.get("cost") else ""), ("前瞻證據", kw.get("evidence", "")), ("最差的一次", kw.get("worst", ""))]
    lv = r.get("levels")
    pr = [("參考買進區", f"{lv[0]}～{lv[1]}"), ("追價上限", lv[2]), ("警戒價", lv[3])] if lv else []
    dl = lambda xs: "<dl>" + "".join(f"<div><dt>{esc(p)}</dt><dd>{esc(q)}</dd></div>" for p, q in xs if q) + "</dl>"                                            # noqa: E731
    return (f"<div class='x'><div class='x1'>{a}</div><div class='x2'><div class='hs'>模型怎麼給分</div>{_contrib(det)}{dl(fx)}</div>"
            f"<div class='x3'>{r.get('chart') or ''}{"<div class='hs'>價位參考</div>" + dl(pr) if pr else ''}<div class='hs'>什麼情況算看錯</div><ul class='wr'>{''.join(f'<li>{esc(q)}</li>' for q in r.get('wrong') or [])}</ul>"
            + (f"<p class='nt'>{esc(r['next'])}</p>" if r.get("next") else "") + (f"<p class='go'><a href='./stock?s={esc(r['t'])}' target='_self'>看{esc(r['name'] or r['t'])}的完整診斷</a></p>" if link else "") + f"</div>{_ledger(det)}</div>")


def _row(r: dict, kw: dict) -> str:
    on = sum(FA.level(r["pos"].get(k)) == "hi" for k in FA.MAIN)
    fl = ["你已經有"] if r.get("held") else []
    return (f"<details class='r'><summary><i class='n'>{r['rank']}</i><div class='s'><a href='./stock?s={esc(r['t'])}' target='_self'>{esc(r['name'] or r['t'])}</a><em>{esc(r['t'])}　{esc(r['sector'])}</em>"
            f"<strong class='k{on}'>{esc(r['line'])}</strong>" + (f"<small>{'、'.join(esc(x) for x in fl)}</small>" if fl else "") + "</div>"
            f"<div class='p'><b>{r.get('px') or '–'}</b><em>{r.get('chg') or ''}</em>{spark(r.get('spark'))}</div>" + "".join(_cell(k, r) for k in COLS) + _risk(r) + f"</summary>{_more(r, kw)}</details>")


def _hcol(key: str, share: dict | None, proof: dict | None) -> str:
    w, c = FA.proof_word((proof or {}).get(key))
    s = "" if share is None else f"<span title='模型的分數有多少來自這一面'>占分數 {share.get(key, 0):.0%}</span>"
    return f"<div><b>{FA.ZH[key]}{s}</b><span class='pr {c}'>{w}</span></div>"


def board(rows: list[dict], share: dict | None = None, proof: dict | None = None, **kw) -> str:
    """名單總表。rows＝facets.rows() 加上價格、變動、權重；share＝facets.share()；proof＝facets.history()['facets']。"""
    if not rows:
        return ""
    h = "<div class='hd' aria-hidden='true'><div></div><div><b>股票</b></div><div class='rt'><b>" + esc(kw.get("day") or "") + "收盤</b></div>" + "".join(_hcol(k, share, proof) for k in COLS) + "<div><b>要注意</b></div></div>"
    return f"<div class='kd-bd'>{h}{''.join(_row(r, kw) for r in rows)}</div>"


def legend() -> str:
    return ("<p class='kd-lg'><span class='g'><span class='tg hi'>推薦</span>這一面贏過同池 70% 以上</span><span class='g'><span class='tg md'>普通</span>中間</span><span class='g'><span class='tg lo'>偏弱</span>不到 40%</span>"
            "<em>數字＝在同一個母池裡贏過幾 %，不是上漲機率。點一列看細節。</em></p>")


def proof_table(x: dict, zh: str, days: int) -> str:
    """每一面在歷史上有沒有用＋三面推薦幾面後來差多少。x＝facets.history()。"""
    if not x or not x.get("dates"):
        return "<p class='nt'>歷史樣本不足。</p>"
    p = lambda v: "–" if v is None else f"{100 * v:+.2f}"                                                  # noqa: E731
    t = lambda v: "–" if v is None else f"{v:+.1f}"                                                        # noqa: E731
    a = "".join(f"<tr><td>{FA.ZH[k]}</td><td>{p(v['hi']['mean'])}</td><td>{t(v['hi']['t'])}</td><td>{p((v['hi']['half'] or [None])[0])}／{p((v['hi']['half'] or [None, None])[1])}</td><td class='l'>{FA.proof_word(v)[0]}</td></tr>" for k, v in x["facets"].items())
    b = "".join(f"<tr><td>{'三面都推薦' if c['k'] == 3 else '一面都沒有' if c['k'] == 0 else f'{c["k"]} 面推薦'}</td><td>{p(c['mean'])}</td><td>{t(c['t'])}</td><td>{c['share']:.0%}</td><td class='l'>{c['n']} 個換股日</td></tr>" for c in x["count"])
    return (f"<div class='kd-pf'><table class='kd-tb'><thead><tr><th>推薦的股票</th><th>之後 {days} 日比同池多<br>（百分點）</th><th>t 值</th><th>前半／後半</th><th class='l'>結論</th></tr></thead><tbody>{a}</tbody></table>"
            f"<table class='kd-tb'><thead><tr><th>技術、基本、籌碼</th><th>之後 {days} 日比同池多<br>（百分點）</th><th>t 值</th><th>占母池</th><th class='l'>樣本</th></tr></thead><tbody>{b}</tbody></table></div>"
            f"<p class='nt'>{esc(zh)}母池 {esc(x['pool'])}，{x['dates']} 個已到期的換股日。開盤買、開盤賣，沒有扣成本；t 值已照持有期重疊打折，±2 以上才算有證據。這是整段歷史的描述，門檻與指標事先寫死，沒有拿來挑股票。</p>")


def versus(rs: list[dict]) -> str:
    """並排比較兩到三檔的五個面向：一列一面，每一格是結論、位置、理由。"""
    if len(rs) < 2:
        return ""
    hd = "".join(f"<div class='nm'><a href='./stock?s={esc(r['t'])}' target='_self'>{esc(r['name'] or r['t'])}</a><em>{esc(r['t'])}　{esc(r['sector'])}　第 {r['rank']} 名</em><strong class='k{sum(FA.level(r['pos'].get(k)) == 'hi' for k in FA.MAIN)}'>{esc(r['line'])}</strong></div>" for r in rs)
    tr = "".join(f"<div class='rw'><div class='lb'>{FA.ZH[k]}</div>" + "".join(f"<div class='c {FA.level(r['pos'][k])}'><div class='v'>{_tag(k, r['pos'][k])}</div><p>{esc(r['say'][k])}</p></div>" for r in rs) + "</div>" for k in FA.FACETS)
    care = "<div class='rw'><div class='lb'>要注意</div>" + "".join(f"<div class='c'><p>{'；'.join(esc(x) for x in r['care'])}</p></div>" for r in rs) + "</div>"
    return f"<div class='kd-bd kd-vs n{len(rs)}'><div class='rw h'><div class='lb'></div>{hd}</div>{tr}{care}</div>"


def single(r: dict, share: dict | None = None, proof: dict | None = None, **kw) -> str:
    """個股診斷：一檔的五個面向攤開來看，細節直接展開。"""
    care = "；".join(esc(x) for x in r["care"])
    cells = "".join(f"<div class='c {FA.level(r['pos'][k])}'><span class='lb'>{FA.ZH[k]}</span><div class='v'>{_tag(k, r['pos'][k])}</div><p>{esc(r['say'][k])}</p><p class='nt'>{'' if share is None else f'占分數 {share.get(k, 0):.0%}，'}{FA.proof_word((proof or {}).get(k))[0]}</p></div>" for k in FA.FACETS)
    n = r.get("rank")
    who = f"模型第 {n} 名，{esc(r.get('mv') or '')}" if n not in (None, "–", 0) else esc(r.get("mv") or "模型沒有評分")
    top = (f"<div class='tt'><b>{esc(r.get('name') or r['t'])}</b><em>{esc(r['t'])}　{esc(r.get('sector') or '')}</em><span>{r.get('px') or ''}<small>{r.get('chg') or ''}</small></span></div>")
    return (f"<div class='kd-bd one'>{top}<p class='ln'><b>{esc(r['line'])}</b><span>{who}</span>" + ("<span class='hv'>你已經有</span>" if r.get("held") else "") + f"</p><p class='th'>{esc(r.get('thesis') or '')}</p>"
            f"<div class='cells'>{cells}</div><p class='cr'><span class='tg hot'>要注意</span>{care}</p>{_more(r, kw, False)}</div>")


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
