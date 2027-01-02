"""v3.57.0 讀得懂：有刻度的 60 日走勢、分數扣在哪、分數尺、以前同樣分數後來怎樣、三份名單放在一起看。

使用者 2027-01-01 的問題：「近 60 日線圖沒有任何數字跟級距」「87 分是好是壞、是不是百分位」「差的 13 分代表什麼」「短中長線都好接近、都集中在航運」。
這裡只排版，不計算模型；分數怎麼來見 kosto/facets.py，歷史對照由 kosto/scorebook.py 在每日研究裡算好。
畫面規矩：圖上一定有刻度和單位；紅綠只給漲跌；一張圖只回答一個問題，標題就是那個問題的答案。"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import deck as DK
from . import facets as FA

esc, sg = DK.esc, DK.sg


def pct(v, d: int = 1) -> str:
    """+12.4%、−3.0%（用真正的減號）。"""
    return "–" if v is None or not math.isfinite(v) else f"{100 * v:+.{d}f}%".replace("-", "−")


def cls(v) -> str:
    return "" if v is None or not math.isfinite(v) or abs(v) < 5e-5 else "up" if v > 0 else "dn"


def price(v) -> str:
    return "–" if v is None or not math.isfinite(v) else f"{v:,.0f}" if v >= 100 else f"{v:,.1f}" if v >= 10 else f"{v:,.2f}"


def ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    """好讀的刻度：1、2、2.5、5 的倍數。"""
    if not (math.isfinite(lo) and math.isfinite(hi)) or hi <= lo:
        return [lo] if math.isfinite(lo) else []
    raw = (hi - lo) / max(1, n)
    e = 10.0 ** math.floor(math.log10(raw))
    st = next((k * e for k in (1, 2, 2.5, 5, 10) if k * e >= raw), 10 * e)
    return [round(v, 8) for v in np.arange(math.ceil(lo / st) * st, hi + st * 1e-6, st)]


def digits(step: float, most: int = 4) -> int:
    """刻度間距要幾位小數才寫得清楚（2.5 要一位、0.05 要兩位）。"""
    return next((d for d in range(most) if abs(round(step, d) - step) <= 1e-6 * max(1.0, abs(step))), most)


def labels(vs: list[float], fmt, d0: int = 0, most: int = 4) -> list[str]:
    """同一條軸上的字不可以重複：不夠分就多一位小數（RC23-20：100 到 100.4 元以前會出現兩個 100、兩個 +0%）。"""
    for d in range(d0, most + 1):
        t = [fmt(v, d) for v in vs]
        if len(set(t)) == len(t):
            return t
    return [x if x not in t[:i] else "" for i, x in enumerate(t)]


# ------------------------------------------------------------------ 60 日走勢
def window(days, y, bench=None, n: int = 60) -> dict | None:
    """最近 n 個交易日。v3.58.0（RC23-20）：先照交易日曆切出 n+1 天，再看哪幾天有價格；停牌、缺報的日子留空（圖上斷線），不會往前多抓幾天湊滿。
    漲跌、最高、最低、0050 同期都用同一個起點、同一個終點。gap＝窗內缺幾天；last_gap＝最後一筆離最新交易日幾天；want＝原本要看幾天。"""
    s = pd.Series(np.asarray(y, float), index=pd.DatetimeIndex(days)).iloc[-(n + 1):]
    s = s.where(np.isfinite(s) & (s > 0))
    ok = np.flatnonzero(s.notna().to_numpy())
    if len(ok) < 15:
        return None
    late = len(s) - 1 - int(ok[-1])
    s = s.iloc[ok[0]: ok[-1] + 1]
    a = s.to_numpy()
    b = None
    if bench is not None:
        q = pd.Series(bench).reindex(s.index).ffill()
        if q.notna().all() and float(q.iloc[0]) > 0:
            b = (q / float(q.iloc[0]) * a[0]).to_numpy()
    i, k = int(np.nanargmax(a)), int(np.nanargmin(a))
    return {"d": s.index, "v": a, "b": b, "n": len(a) - 1, "want": n, "gap": int(np.isnan(a).sum()), "last_gap": late, "ret": float(a[-1] / a[0] - 1), "hi": float(a[i]), "hi_i": i, "lo": float(a[k]), "lo_i": k, "off": float(a[-1] / a[i] - 1), "bret": float(b[-1] / b[0] - 1) if b is not None else None}


def segments(pts: list[tuple[float, float] | None]) -> str:
    """有缺口就斷線；只有一天的孤點畫成很短的一段。"""
    out, pen = "", False
    for p in pts:
        if p is None:
            pen = False
            continue
        out += f"{'L' if pen else 'M'}{p[0]:.1f} {p[1]:.1f} "
        pen = True
    return out.strip()


def chart(x: dict | None, w: int = 620, h: int = 236, fs: float = 12.0) -> str:
    """一檔股票的走勢圖：左邊是價格，右邊是「和起點比漲跌多少」，同一組格線；標出最高、最低、今天。"""
    if not x:
        return ""
    v, d, n = x["v"], x["d"], len(x["v"])
    al = np.r_[v, x["b"]] if x["b"] is not None else v
    lo, hi = float(np.nanmin(al)), float(np.nanmax(al))
    pad = (hi - lo) * .12 or hi * .02
    lo, hi = lo - pad, hi + pad
    L, R, T, D = fs * 3.6, fs * 4.2, 14, 24
    X, Y = (lambda i: L + (w - L - R) * i / (n - 1)), (lambda p: T + (hi - p) / (hi - lo) * (h - T - D))
    o, y0 = "", Y(v[0])
    tk = ticks(lo, hi, 4)
    dg = digits(tk[1] - tk[0]) if len(tk) > 1 else 2
    lp = labels(tk, lambda z, q: f"{z:,.{q}f}", dg)
    lr = labels([z / v[0] - 1 for z in tk], lambda z, q: pct(0.0 if abs(z) < 5e-7 else z, q), 0)
    for p, t1, t2 in zip(tk, lp, lr):
        o += f"<path class='g' d='M{L:.1f} {Y(p):.1f}H{w - R:.1f}'/><text class='a' x='{L - 7:.1f}' y='{Y(p) + fs * .36:.1f}' text-anchor='end'>{t1}</text><text class='a' x='{w - R + 7:.1f}' y='{Y(p) + fs * .36:.1f}'>{t2}</text>"
    m = pd.DatetimeIndex(d)
    st = [i for i in range(1, n) if m[i].month != m[i - 1].month]
    for i in st:
        if 6 < i < n - 5:
            o += f"<path class='g v' d='M{X(i):.1f} {T}V{h - D}'/><text class='a' x='{X(i):.1f}' y='{h - 7}' text-anchor='middle'>{m[i].month} 月</text>"
    o += f"<text class='a' x='{L:.1f}' y='{h - 7}'>{m[0].month}/{m[0].day}</text><text class='a' x='{w - R:.1f}' y='{h - 7}' text-anchor='end'>{m[-1].month}/{m[-1].day}</text>"
    up = "up" if x["ret"] >= 0 else "dn"
    pts = [(X(i), Y(p)) if math.isfinite(p) else None for i, p in enumerate(v)]
    ln, i = segments(pts), 0
    while i < n:                                                             # 每一段連續的日子各自塗底色，缺口不塗
        if pts[i] is None:
            i += 1
            continue
        j = i
        while j + 1 < n and pts[j + 1] is not None:
            j += 1
        o += f"<path class='z {up}' d='M{X(i):.1f} {y0:.1f} L" + " L".join(f"{a:.1f} {b:.1f}" for a, b in pts[i: j + 1]) + f" L{X(j):.1f} {y0:.1f}Z'/>"
        i = j + 1
    o += f"<path class='s' d='M{L:.1f} {y0:.1f}H{w - R:.1f}'/>"
    if x["b"] is not None:
        o += "<path class='b' d='M" + " L".join(f"{X(i):.1f} {Y(p):.1f}" for i, p in enumerate(x["b"])) + "'/>"
    o += f"<path class='l {up}' d='{ln}'/>"
    mk = lambda z: f"{z:,.{max(dg, 0 if z >= 100 else 1 if z >= 10 else 2)}f}"                                     # noqa: E731

    def mark(i: int, p: float, zh: str, dy: float) -> str:
        a = "start" if X(i) < L + fs * 5 else "end" if X(i) > w - R - fs * 5 else "middle"
        return f"<circle class='m' cx='{X(i):.1f}' cy='{Y(p):.1f}' r='3.6'/><text class='t' x='{X(i):.1f}' y='{Y(p) + dy:.1f}' text-anchor='{a}'>{zh} {mk(p)}</text>"
    if x["hi_i"] != n - 1:
        o += mark(x["hi_i"], x["hi"], "最高", -fs * .65)
    if x["lo_i"] != n - 1:
        o += mark(x["lo_i"], x["lo"], "最低", fs * 1.35)
    o += f"<circle class='e {up}' cx='{X(n - 1):.1f}' cy='{Y(v[-1]):.1f}' r='4.4'/>"
    return f"<svg class='rd-ch' viewBox='0 0 {w} {h}' style='--fs:{fs}px' role='img' aria-label='最近 {x['n']} 個交易日 {pct(x['ret'])}，最高 {price(x['hi'])}，最低 {price(x['lo'])}'>{o}</svg>"


def figure(x: dict | None, name: str = "") -> str:
    """走勢圖加上一行重點：漲跌多少、比 0050 多少、離高點多遠。"""
    if not x:
        return ""
    vs = ""
    if x["bret"] is not None:
        g = 100 * (x["ret"] - x["bret"])
        vs = f"<div><dt><i class='b'></i>0050 同期</dt><dd>{pct(x['bret'])}<small>{'贏' if g >= 0 else '輸'} {abs(g):.1f} 個百分點</small></dd></div>"
    return (f"<figure class='rd-fg'><dl><div><dt>近 {x['n']} 個交易日</dt><dd class='{cls(x['ret'])}'>{pct(x['ret'])}</dd></div>{vs}<div><dt>離最高點</dt><dd>{pct(x['off'])}<small>高點 {x['d'][x['hi_i']]:%m/%d}</small></dd></div></dl>"
            f"<div class='pv-w'>{chart(x, 540, 226, 12)}</div><div class='pv-n'>{chart(x, 350, 220, 12)}</div>"
            f"<figcaption>左邊是價格，右邊是和 {x['d'][0]:%m/%d} 收盤比；虛線是起點{'，灰線是 0050' if x['b'] is not None else ''}。股價已還原除權息。{short(x)}</figcaption></figure>")


def short(x: dict) -> str:
    """資料不齊就明講：只有幾天、中間缺幾天、最後一筆是哪一天。"""
    t = []
    if x["n"] < x.get("want", x["n"]) - x.get("last_gap", 0):
        t.append(f"只有 {x['n']} 天可以看")
    if x.get("gap"):
        t.append(f"中間 {x['gap']} 天沒有成交，線會斷開")
    if x.get("last_gap"):
        t.append(f"最後一筆是 {x['d'][-1]:%m/%d}，比最新交易日早 {x['last_gap']} 天")
    return f"<b>{'；'.join(t)}。</b>" if t else ""


def trend(y, n: int = 60) -> str:
    """名單列上的小走勢：線旁邊直接寫漲跌多少、最低到最高。"""
    v = np.asarray([] if y is None else y, float)
    v = v[np.isfinite(v) & (v > 0)][-(n + 1):]                               # 0 元或缺值不是價格
    if len(v) < 15:
        return ""
    r = float(v[-1] / v[0] - 1)
    return f"<div class='rd-t'>{DK.spark(v, 96, 28, cls(r))}<p><b class='{cls(r)}'>{pct(r)}</b><small>{price(float(v.min())).replace(',', '')}～{price(float(v.max())).replace(',', '')}</small></p></div>"


# ------------------------------------------------------------------ 分數
def lost(detail: list[dict] | None) -> list[dict]:
    """每一項少拿幾分：滿分是「這一項在同池第一」。加總＝100 − 總分。
    分數＝50＋Σ 權重×（贏過同池的比例 − 50%）；權重絕對值合計 1，所以這一項最多能加 50×權重。"""
    c = max(1.0, sum(abs(float(d.get("coef") or 0.0)) for d in detail or []))
    out = []
    for d in detail or []:
        w = abs(float(d.get("coef") or 0.0))
        if w < 1e-9:
            continue
        got = 100 * float(d["contrib"]) / c                                  # 已經是「往好的方向」的加減分
        out.append({"factor": d["factor"], "zh": d["zh"], "k": FA.facet_of(d["factor"]), "w": w / c, "lost": 50 * w / c - got, "beat": None if d.get("missing") else 50 + 50 * got / (50 * w / c), "missing": bool(d.get("missing"))})
    return sorted(out, key=lambda q: -q["lost"])


def lost_html(r: dict, top: int = 4) -> str:
    """「離 100 分差幾分、扣在哪」：由多到少列四項，其餘合計。"""
    xs = lost(r.get("detail"))
    s = (r.get("pts") or {}).get("s100")
    if not xs or s is None:
        return ""
    gap, a, b = 100 - s, xs[:top], xs[top:]
    mx = max(q["lost"] for q in a) or 1.0
    li = "".join(f"<li class='k-{q['k']}'><b>{esc(q['zh'].split('(')[0].split('（')[0])}</b><i><u style='width:{100 * max(0, q['lost']) / mx:.0f}%'></u></i><em>−{max(0, q['lost']):.1f}</em>"
                 f"<small>{'沒有資料，先算平均' if q['missing'] else f'贏過同池 {q["beat"]:.0f}%'}</small></li>" for q in a)
    rest = f"<li class='z'><b>其他 {len(b)} 項</b><i></i><em>−{sum(max(0, q['lost']) for q in b):.1f}</em><small>合計</small></li>" if b else ""
    return f"<div class='rd-ls'><div class='h'>離 100 分還差 <b>{gap:.0f}</b> 分，扣在這幾項</div><ul>{li}{rest}</ul></div>"


BINS = (0, 40, 50, 60, 70, 80, 100)


def bucket(s: float) -> int:
    return int(min(len(BINS) - 2, max(0, np.searchsorted(BINS, s, side="right") - 1)))


def ruler(all_: list | np.ndarray, picks: list[tuple], w: int = 560, h: int = 132, fs: float = 12.0) -> str:
    """分數尺：同池每一檔的分數分布，名單上的股票在哪裡。picks＝[(名稱, 分數)]。"""
    v = np.asarray(all_, float)
    v = v[np.isfinite(v)]
    if len(v) < 30 or not picks:
        return ""
    L, R, base, T = 8, 8, h - 26, 30
    X = lambda s: L + (w - L - R) * s / 100                                 # noqa: E731
    c, e = np.histogram(v, bins=np.arange(0, 101, 4))
    mx = c.max()
    lo = min(s for _, s in picks)
    o = "".join(f"<rect class='{'on' if e[i] >= lo - 4 else ''}' x='{X(e[i]) + 1:.1f}' y='{base - (base - T) * c[i] / mx:.1f}' width='{X(4) - X(0) - 2:.1f}' height='{(base - T) * c[i] / mx:.1f}' rx='1.5'/>" for i in range(len(c)) if c[i])
    o += "".join(f"<text class='a' x='{X(s):.1f}' y='{h - 8}' text-anchor='{'start' if s == 0 else 'end' if s == 100 else 'middle'}'>{s}</text>" for s in (0, 25, 50, 75, 100))
    o += f"<path class='s' d='M{X(50):.1f} {T - 8}V{base}'/><text class='t' x='{X(50):.1f}' y='{T - 14}' text-anchor='middle'>50 同池平均</text><path class='x' d='M{L} {base}H{w - R}'/>"
    o += "".join(f"<circle class='p' cx='{X(s):.1f}' cy='{base}' r='4.5'><title>{esc(n)} {s:.0f} 分</title></circle>" for n, s in picks)
    top = max(picks, key=lambda q: q[1])
    a = "end" if X(top[1]) > w - fs * 5 else "middle"
    o += f"<text class='t' x='{min(X(top[1]), w - R):.1f}' y='{T - 14}' text-anchor='{a}'>{esc(top[0])} {top[1]:.0f}</text>"
    return f"<svg class='rd-ru' viewBox='0 0 {w} {h}' style='--fs:{fs}px' role='img' aria-label='同池 {len(v)} 檔的分數分布，名單在右邊'>{o}</svg>"


def meaning(all_, picks: list[tuple], book: dict | None, days: int, zh: str) -> str:
    """「這個分數代表什麼」一張卡：分數尺＋以前同樣分數的股票後來怎樣。"""
    v = np.asarray(all_, float)
    v = v[np.isfinite(v)]
    if len(v) < 30 or not picks:
        return ""
    lo, hi = min(s for _, s in picks), max(s for _, s in picks)
    rk = float((v >= lo).mean())
    out = (f"<ul class='rd-3'><li><b>不是勝率</b>只是同池排序</li><li><b>是平均贏過同池多少</b>50＝平均，100＝每一項都第一</li><li><b>名單 {lo:.0f}～{hi:.0f} 分</b>在 {len(v)} 檔裡排前 {max(1, round(100 * rk))}%</li></ul>"
           f"<div class='pv-w'>{ruler(v, picks)}</div><div class='pv-n'>{ruler(v, picks, 340, 128, 12)}</div>")
    return out + history(book, [s for _, s in picks], days, zh)


def history(book: dict | None, now: list[float], days: int, zh: str) -> str:
    """以前同一個分數區間的股票後來怎樣：扣掉成本、減同期 0050；細線是 90% 範圍。v3.58.0：只用不重疊的日子，不到 24 個就不寫贏的比例。"""
    rows = [r for r in (book or {}).get("rows") or [] if r.get("n", 0) >= 100]
    if len(rows) < 3:
        return "<p class='nt'>以前同樣分數的股票後來怎樣，等下一次每日研究算好就會顯示。</p>"
    net = (book or {}).get("basis") == "net_vs_0050"
    on = {bucket(s) for s in now}
    ends = [abs(q) for r in rows for q in (r.get("ci") or [r["ex"]])] + [abs(r["ex"]) for r in rows]
    mx = max(ends) or 1.0
    X = lambda v: 50 + 47 * max(-1.0, min(1.0, v / mx))                                                    # noqa: E731
    li = ""
    for r in rows:
        k = bucket((r["lo"] + r["hi"]) / 2)
        a, b = sorted((50.0, X(r["ex"])))
        c = r.get("ci")
        w = f"<q style='left:{X(c[0]):.1f}%;width:{max(.5, X(c[1]) - X(c[0])):.1f}%'></q>" if c else ""
        li += (f"<li class='{'on' if k in on else ''}'><b>{r['lo']}～{r['hi']} 分</b><i><s></s><u class='{'p' if r['ex'] >= 0 else 'm'}' style='left:{a:.1f}%;width:{max(.8, b - a):.1f}%'></u>{w}</i>"
               f"<strong>{sg(100 * r['ex'], 2)}</strong><em>{'' if r.get('win') is None else f'{100 * r["win"]:.0f}%'}</em></li>")
    mine = [r for r in rows if bucket((r["lo"] + r["hi"]) / 2) in on]
    sure = [r for r in mine if r.get("ci") and r["ci"][0] > 0]
    n = int(book.get("dates", 0))
    say = ("同一段分數以前扣成本後贏過 0050。" if len(sure) == len(mine) else "同一段分數以前有贏有輸，範圍跨過 0：看不出差別。") if mine and net else ""
    return (f"<div class='rd-hb'><div class='h'>以前同樣分數的股票，{days} 個交易日後<span>{'扣成本，減 0050（百分點）' if net else '比同池平均（百分點）'}</span><span>{'贏的比例' if any(r.get('win') is not None for r in rows) else ''}</span></div><ul>{li}</ul></div>"
            f"<p class='nt'><b>{say}</b>{esc(zh)}母池 {n} 個不重疊的換股日，每次都用當時的權重；細線是 90% 範圍{'；不到 24 個日子，不寫贏的比例' if n < 24 else ''}。</p>")


# ------------------------------------------------------------------ 三份名單
def mix(items: list[dict]) -> list[dict]:
    """[{sector, w, n, names}]，由多到少。items＝[{sector, w, name}]。"""
    by: dict[str, dict] = {}
    for q in items:
        x = by.setdefault(q.get("sector") or "其他", {"sector": q.get("sector") or "其他", "w": 0.0, "n": 0, "names": []})
        x["w"] += float(q.get("w") or 0)
        x["n"] += 1
        x["names"].append(q.get("name") or q.get("t"))
    return sorted(by.values(), key=lambda x: (-x["w"], -x["n"]))


def bar(items: list[dict], warn: float = .4) -> str:
    """錢會分到哪些產業：一條橫條；單一產業超過 warn 用琥珀色。"""
    xs = mix(items)
    tot = sum(x["w"] for x in xs) or 1.0
    seg = "".join(f"<i class='{'hot' if x['w'] / tot >= warn else f's{min(i, 5)}'}' style='flex:{x['w'] / tot:.4f}' title='{esc(x['sector'])} {x['n']} 檔 {x['w'] / tot:.0%}：{esc('、'.join(map(str, x['names'])))}'><b>{esc(x['sector']) if x['w'] / tot >= .13 else ''}</b></i>" for i, x in enumerate(xs))
    return f"<div class='rd-mx' role='img' aria-label='產業占比：{'、'.join(f'{esc(x["sector"])} {x["w"] / tot:.0%}' for x in xs[:4])}'>{seg}</div>"


def overlap(lists: dict[str, list[str]]) -> dict:
    """兩兩重複幾檔、三份合起來有幾檔不同的股票。"""
    ks = [k for k in ("short", "mid", "long") if lists.get(k)]
    prs = {f"{a}|{b}": len(set(lists[a]) & set(lists[b])) for i, a in enumerate(ks) for b in ks[i + 1:]}
    return {"pairs": prs, "seats": sum(len(lists[k]) for k in ks), "unique": len({t for k in ks for t in lists[k]}), "all": len(set.intersection(*(set(lists[k]) for k in ks))) if ks else 0}


ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def alike(weights: dict[str, dict]) -> dict:
    """兩個期間看的東西有多像：Σ min(|權重|)，權重合計 1；100%＝完全同一套。"""
    ks = [k for k in ("short", "mid", "long") if weights.get(k)]
    nz = {}
    for k in ks:
        s = sum(abs(float(v)) for v in weights[k].values()) or 1.0
        nz[k] = {f: float(v) / s for f, v in weights[k].items()}
    f = lambda a, b: sum(min(abs(nz[a].get(q, 0)), abs(nz[b].get(q, 0))) for q in nz[a] if nz[a].get(q, 0) * nz[b].get(q, 0) > 0)      # noqa: E731
    return {f"{a}|{b}": f(a, b) for i, a in enumerate(ks) for b in ks[i + 1:]}


def matrix(rows: dict[str, list[dict]], days: dict, weights: dict | None = None) -> str:
    """三份名單放在一起：一列一檔、照產業排；圓圈裡是名次，圓越大占的資金越多。rows＝{期間: [{t, name, sector, rank, w}]}；weights＝三個期間的權重（說明為什麼像）。"""
    ks = [k for k in ("short", "mid", "long") if rows.get(k)]
    if len(ks) < 2:
        return ""
    st: dict[str, dict] = {}
    for k in ks:
        for q in rows[k]:
            x = st.setdefault(q["t"], {"t": q["t"], "name": q.get("name") or q["t"], "sector": q.get("sector") or "其他", "at": {}})
            x["at"][k] = q
    sw: dict[str, float] = {}
    for x in st.values():
        sw[x["sector"]] = sw.get(x["sector"], 0) + sum(float(q.get("w") or 0) for q in x["at"].values())
    ls = sorted(st.values(), key=lambda x: (-sw[x["sector"]], x["sector"], -len(x["at"]), min(int(q["rank"]) for q in x["at"].values())))
    mxw = max(float(q.get("w") or 0) for k in ks for q in rows[k]) or 1.0
    body, last = "", None
    for x in ls:
        cells = ""
        for k in ks:
            q = x["at"].get(k)
            r = 15 + 13 * math.sqrt(float(q.get("w") or 0) / mxw) if q else 0
            cells += f"<td>{f'<i style="--r:{r:.0f}px" title="{ZH[k]}第 {q["rank"]} 名，占 {float(q.get("w") or 0):.0%}">{q["rank"]}</i>' if q else '<s></s>'}</td>"
        n = sum(1 for y in ls if y["sector"] == x["sector"])
        hd = f"<th rowspan='{n}' class='{'hot' if n >= 3 else ''}'>{esc(x['sector'])}<small>{n} 檔</small></th>" if x["sector"] != last else ""
        last = x["sector"]
        body += f"<tr{' class=f' if hd else ''}>{hd}<td class='n'><a href='./stock?s={esc(x['t'])}' target='_self'>{esc(x['name'])}</a></td>{cells}</tr>"
    head = "".join(f"<th>{ZH[k]}<small>{days[k]} 日</small></th>" for k in ks)
    ov = overlap({k: [q["t"] for q in rows[k]] for k in ks})
    bars = "".join(f"<li><b>{ZH[k]}</b>{bar(rows[k])}</li>" for k in ks)
    top = max(((k, mix(rows[k])[0], sum(float(q.get("w") or 0) for q in rows[k]) or 1.0) for k in ks), key=lambda q: q[1]["w"] / q[2])
    big = top[1]["w"] / top[2]
    say = (f"<li class='{'hot' if ov['unique'] <= .6 * ov['seats'] else ''}'><b>{ov['unique']}<small>檔</small></b>三份名單共 {ov['seats']} 席，實際只有這麼多檔不同的股票</li>"
           f"<li class='{'hot' if big >= .4 else ''}'><b>{big:.0%}</b>{ZH[top[0]]}有這麼多資金在{esc(top[1]['sector'])}（{top[1]['n']} 檔）</li>"
           f"<li><b>{ov['all']}<small>檔</small></b>三份都選到；同一檔出現三次，不是多三個理由</li>")
    lk = "".join(f"<li><b>{ZH[a]}和{ZH[b]}</b><i><u style='width:{100 * v:.0f}%'></u></i><em>{100 * v:.0f}%</em></li>" for (a, b), v in ((q.split("|"), x) for q, x in alike(weights or {}).items()))
    lk = f"<div class='h' style='margin-top:18px'>看的東西有多像<small>權重重疊</small></div><ul class='rd-lk'>{lk}</ul>" if lk else ""
    tb = f"<table><thead><tr><th>產業</th><th class='n'>股票</th>{head}</tr></thead><tbody>{body}</tbody></table>"
    return (f"<ul class='rd-3 n'>{say}</ul><div class='rd-ma'><div class='pv-w'>{tb}</div><div><div class='h'>資金會分到哪些產業</div><ul class='rd-bs'>{bars}</ul>{lk}</div></div>"
            f"<div class='pv-n'><details class='ky-n'><summary>看 {ov['unique']} 檔各在哪一份名單</summary><div class='rd-ma'>{tb}</div></details></div>")


CSS = """
/* ================= v3.57.0 讀得懂 ================= */
.rd-ch, .rd-ru { display:block; width:100%; height:auto; } .rd-ch .g { stroke:var(--line2); stroke-width:1; } .rd-ch .g.v { stroke-dasharray:2 4; } .rd-ch .a, .rd-ru .a { font-size:var(--fs); fill:var(--muted); font-variant-numeric:tabular-nums; } .rd-ch .s { stroke:var(--faint); stroke-width:1.2; stroke-dasharray:5 4; fill:none; } .rd-ch .b { stroke:var(--faint); stroke-width:1.6; fill:none; stroke-linejoin:round; } .rd-ch .l { fill:none; stroke-width:2.2; stroke-linejoin:round; stroke-linecap:round; stroke:var(--strong); } .rd-ch .l.up { stroke:var(--up); } .rd-ch .l.dn { stroke:var(--dn); } .rd-ch .z { fill:var(--up); fill-opacity:.09; } .rd-ch .z.dn { fill:var(--dn); } .rd-ch .m { fill:var(--panel); stroke:var(--strong); stroke-width:1.6; } .rd-ch .e { fill:var(--strong); stroke:var(--panel); stroke-width:2; } .rd-ch .e.up { fill:var(--up); } .rd-ch .e.dn { fill:var(--dn); } .rd-ch .t, .rd-ru .t { font-size:var(--fs); font-weight:600; fill:var(--strong); paint-order:stroke; stroke:var(--panel); stroke-width:3px; stroke-linejoin:round; }
.stMarkdown figure.rd-fg { margin:0 0 14px !important; padding:0; } .rd-fg dl { display:flex; flex-wrap:wrap; gap:6px 30px; margin:0 0 6px; } .rd-fg dt { font-size:12px; color:var(--muted); display:flex; align-items:center; gap:6px; font-weight:400; } .rd-fg dt i.b { width:14px; height:2px; background:var(--faint); } .stMarkdown .rd-fg dd { margin:0 !important; font-size:20px; font-weight:600; color:var(--strong); letter-spacing:-.01em; font-variant-numeric:tabular-nums; } .rd-fg dd.up { color:var(--up); } .rd-fg dd.dn { color:var(--dn); } .stMarkdown .rd-fg dd small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:8px; letter-spacing:0; } .rd-fg figcaption { font-size:12px; line-height:1.6; color:var(--muted); margin-top:4px; }
.rd-t { display:grid; gap:2px; } .rd-t .kd-sp { display:block; } .rd-t .kd-sp.up .ln { stroke:var(--up); } .rd-t .kd-sp.up .ar { fill:var(--up); fill-opacity:.1; } .rd-t .kd-sp.up circle { fill:var(--up); } .rd-t .kd-sp.dn .ln { stroke:var(--dn); } .rd-t .kd-sp.dn .ar { fill:var(--dn); fill-opacity:.1; } .rd-t .kd-sp.dn circle { fill:var(--dn); } .stMarkdown .rd-t p { display:flex; align-items:baseline; justify-content:space-between; gap:6px; margin:0 !important; font-size:12px !important; line-height:1.35 !important; color:var(--muted) !important; white-space:nowrap; font-variant-numeric:tabular-nums; } .rd-t b { font-size:13px; font-weight:600; } .rd-t b.up, .q60.up { color:var(--up); } .rd-t b.dn, .q60.dn { color:var(--dn); } .stMarkdown .rd-t small { font-size:11px !important; color:var(--faint); overflow:hidden; text-overflow:ellipsis; }
.lx-r .q60 { display:none; } @container (max-width:619px) { .lx-r .q60 { display:inline; margin-right:8px; font-style:normal; font-weight:600; font-variant-numeric:tabular-nums; } }
.rd-2 { display:grid; gap:4px 34px; } @container (min-width:880px) { .rd-2 { grid-template-columns:minmax(0,1.2fr) minmax(0,1fr); align-items:start; } .rd-2 .rd-ls ul { grid-template-columns:1fr !important; } }
[class*='st-key-kq_trio'] { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:16px 20px 28px; margin:0 0 18px; } .rd-tt { font-size:15px; font-weight:600; color:var(--strong); line-height:1.5; padding-bottom:10px; } [class*='st-key-kq_trio'] .nt { font-size:12.5px !important; line-height:1.65 !important; color:var(--muted) !important; margin:12px 0 0 !important; }
.rd-ls { margin:14px 0 0; } .rd-ls .h, .rd-hb .h, .rd-ma .h { font-size:13px; font-weight:600; color:var(--strong); margin:0 0 6px; } .rd-ls .h b { font-size:17px; color:var(--warn); } .stMarkdown .rd-ls ul { list-style:none; margin:0 !important; padding:0 !important; display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:0 34px; } .rd-ls li { display:grid; grid-template-columns:minmax(84px,1.1fr) minmax(50px,1fr) 42px 96px; gap:0 12px; align-items:center; margin:0 !important; padding:6px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .rd-ls li b { font-weight:500; color:var(--strong); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .rd-ls i { display:block; height:7px; border-radius:4px; background:var(--track); overflow:hidden; } .rd-ls u { display:block; height:100%; text-decoration:none; background:repeating-linear-gradient(135deg,var(--k,var(--faint)) 0 3px,transparent 3px 6px); } .rd-ls .z i { visibility:hidden; } .rd-ls em { font-style:normal; font-weight:600; text-align:right; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .rd-ls small { font-size:12px !important; color:var(--muted); white-space:nowrap; }
.stMarkdown ul.rd-3 { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; margin:0 0 14px !important; padding:0 !important; } .rd-3 li { margin:0 !important; padding:10px 12px !important; border-radius:10px; background:var(--panel2); font-size:12.5px !important; line-height:1.5 !important; color:var(--muted); } .rd-3 li b { display:block; font-size:14px; font-weight:600; color:var(--strong); } .rd-3.n li b { font-size:24px; line-height:1.25; letter-spacing:-.02em; font-variant-numeric:tabular-nums; } .stMarkdown .rd-3.n li b small { font-size:13px !important; font-weight:500; margin-left:2px; } .rd-3 li.hot { background:color-mix(in srgb,var(--warn) 10%,var(--panel)); } .rd-3 li.hot b { color:var(--warn); }
.rd-ru rect { fill:var(--track); } .rd-ru rect.on { fill:var(--b); fill-opacity:.42; } .rd-ru .s { stroke:var(--strong); stroke-width:1.4; } .rd-ru .x { stroke:var(--line); stroke-width:1; } .rd-ru .p { fill:var(--b); stroke:var(--panel); stroke-width:2; }
.rd-hb { margin:14px 0 0; padding-top:12px; border-top:1px solid var(--line2); } .rd-hb .h { display:grid; grid-template-columns:minmax(0,1fr) auto auto; gap:0 14px; align-items:end; } .rd-hb .h span { font-size:11.5px; font-weight:400; color:var(--muted); text-align:right; } .stMarkdown .rd-hb ul { list-style:none; margin:0 !important; padding:0 !important; } .rd-hb li { display:grid; grid-template-columns:76px minmax(0,1fr) 52px 42px; gap:0 12px; align-items:center; margin:0 !important; padding:5px 8px !important; border-radius:7px; font-size:13px !important; font-variant-numeric:tabular-nums; } .rd-hb li.on { background:color-mix(in srgb,var(--b) 9%,transparent); } .rd-hb li b { font-weight:500; color:var(--text); } .rd-hb li.on b { font-weight:600; color:var(--strong); } .rd-hb i { position:relative; display:block; height:12px; } .rd-hb q { position:absolute; top:5.25px; height:1.5px; background:var(--strong); opacity:.62; quotes:none; } .rd-hb q::before, .rd-hb q::after { content:''; position:absolute; top:-3px; width:1.5px; height:7.5px; background:var(--strong); } .rd-hb q::before { left:0; } .rd-hb q::after { right:0; } .rd-hb s { position:absolute; left:50%; top:-3px; bottom:-3px; width:1.5px; background:var(--faint); } .rd-hb u { position:absolute; top:2px; height:8px; border-radius:2px; background:var(--b); text-decoration:none; } .rd-hb u.m { background:var(--faint); } .rd-hb strong { text-align:right; font-weight:600; color:var(--strong); } .rd-hb em { font-style:normal; text-align:right; color:var(--muted); }
.rd-ma { display:grid; grid-template-columns:minmax(0,1.15fr) minmax(0,1fr); gap:20px 30px; align-items:start; } .stMarkdown .rd-ma table { width:100%; border-collapse:collapse; margin:0; font-size:13.5px; border:0; } .stMarkdown .rd-ma th, .stMarkdown .rd-ma td { border:0; border-top:1px solid var(--line2); padding:5px 6px; text-align:center; vertical-align:middle; background:none; } .stMarkdown .rd-ma thead th { border-top:0; font-size:12.5px; font-weight:600; color:var(--strong); padding-bottom:7px; } .stMarkdown .rd-ma th small { display:block; font-size:11.5px !important; font-weight:400; color:var(--muted); } .stMarkdown .rd-ma tbody th { text-align:left; font-weight:600; color:var(--strong); font-size:13px; border-right:1px solid var(--line2); width:92px; } .stMarkdown .rd-ma tbody th.hot { color:var(--warn); } .stMarkdown .rd-ma .n { text-align:left; } .rd-ma td.n a { color:var(--strong) !important; text-decoration:none; font-weight:500; } .rd-ma td i { display:inline-flex; align-items:center; justify-content:center; width:var(--r); height:var(--r); border-radius:50%; background:var(--b); color:var(--panel); font-style:normal; font-size:11.5px; font-weight:600; } .rd-ma td s { display:inline-block; width:5px; height:5px; border-radius:50%; background:var(--track); text-decoration:none; } .rd-ma tr:not(.f) td { border-top-color:transparent; }
.stMarkdown .rd-ma .h small { font-size:12px !important; font-weight:400; color:var(--muted); margin-left:8px; } .stMarkdown ul.rd-lk { list-style:none; margin:0 !important; padding:0 !important; width:100% !important; } .rd-lk li { display:grid; grid-template-columns:92px minmax(0,1fr) 44px; gap:12px; align-items:center; margin:0 !important; padding:5px 0 !important; font-size:13px !important; } .rd-lk li b { font-weight:500; color:var(--muted); } .rd-lk i { display:block; height:7px; border-radius:4px; background:var(--track); overflow:hidden; } .rd-lk u { display:block; height:100%; background:var(--b); text-decoration:none; } .rd-lk em { font-style:normal; font-weight:600; text-align:right; color:var(--strong); font-variant-numeric:tabular-nums; }
.stMarkdown ul.rd-bs { list-style:none; margin:0 !important; padding:0 !important; display:grid; gap:9px; } .rd-bs li { margin:0 !important; padding:0 !important; display:grid; grid-template-columns:34px minmax(0,1fr); gap:10px; align-items:center; font-size:13px !important; } .rd-bs li > b { font-weight:500; color:var(--muted); } .rd-mx { display:flex; gap:2px; height:28px; border-radius:7px; overflow:hidden; } .rd-mx i { display:flex; align-items:center; min-width:3px; background:var(--b); font-style:normal; } .rd-mx i b { font-size:12px; font-weight:500; color:var(--panel); padding:0 7px; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; } .rd-mx .s1 { opacity:.82; } .rd-mx .s2 { opacity:.66; } .rd-mx .s3 { opacity:.52; } .rd-mx .s4 { opacity:.4; } .rd-mx .s5 { opacity:.3; } .rd-mx .hot { background:var(--warn); }
@media (max-width:900px) { .rd-ma { grid-template-columns:1fr; } } @media (max-width:640px) { .stMarkdown ul.rd-3 { grid-template-columns:1fr; gap:6px; } .rd-3 li { padding:8px 12px !important; } .rd-3 li b { display:inline; margin-right:8px; } .rd-3.n li { display:grid; grid-template-columns:62px minmax(0,1fr); align-items:center; gap:0 10px; } .rd-3.n li b { margin:0; } .rd-ls li { grid-template-columns:minmax(84px,1.1fr) minmax(40px,.8fr) 40px 90px; gap:0 9px; } .rd-fg dl { gap:4px 22px; } .stMarkdown .rd-fg dd { font-size:18px; } }
"""
