"""v3.54.0「重新競爭」頁的圖（純字串，不碰 Streamlit）。每張圖一個問題；顏色只有四種用途：
藍＝目前的模型與正值、赭＝負值、灰＝對照、同一個藍由淺到深＝權重大小。紅綠只留給股價漲跌。數字永遠寫在圖旁邊，不靠顏色讀。"""
from __future__ import annotations

import html as _h
import math

from .rc20 import ROLES, name_of
from .signals20 import THEME_ZH, THEMES

SHORT = {"0050": "0050", "FIX.DEV": "開發期重選", "FIX.EQ6": "六組等權", "OPEN.ENS": "四法平均", "OPEN.TREE": "決策樹", "SPEC.ORTHO.CB": "規格＋熔斷", "B0R": "現行模型", "CORE": "十因子核心", "RC20.C1K1X0N0": "核心＋籌碼＋KOSTO", "OPEN.MV9": "主題重新配重", "OPEN.LEAGUE": "全部因子重選", "OPEN.FREE": "重選，不預設方向", "OPEN.SEARCH": "主題比重搜尋", "SPEC.ORTHO": "多週期規格", "FIX.EW9": "九主題等權"}
ROLE_SHORT = {"rank": "選股", "timing": "進出場", "risk": "大盤風險", "alloc": "分錢"}
e = lambda x: _h.escape(str(x), quote=True)                                                                     # noqa: E731


def sg(x, d: int = 1) -> str:
    return "–" if x is None or not math.isfinite(x) else f"{x:+.{d}f}".replace("-", "−")


def pc(x, d: int = 0) -> str:
    return "–" if x is None or not math.isfinite(x) else f"{100 * x:.{d}f}%".replace("-", "−")


def warn(synthetic: bool) -> str:
    return "<p class='ar-syn'>這是示範資料算出來的，只證明流程能跑，不是績效。真實結果要等你的每日研究用真實資料跑完。</p>" if synthetic else ""


def nice(m: float) -> float:
    """刻度上限：1、2、5 的倍數。"""
    if m <= 0 or not math.isfinite(m):
        return 1.0
    k = 10 ** math.floor(math.log10(m))
    return next(q * k for q in (1, 2, 5, 10) if q * k >= m - 1e-12)


# ------------------------------------------------------------------ 成績：每年比 B0R 多多少
def intervals(rows: list[dict], ids: list[str], base: str = "現行模型") -> str:
    """每一列：點＝扣成本後每年比現行模型多幾個百分點，線＝90% 區間；跨過中線＝看不出差別。"""
    R = {r["id"]: r for r in rows}
    rs = [R[i] for i in ids if i in R and i != "B0R"]
    if not rs:
        return ""
    lim = nice(max([abs(100 * v) for r in rs for v in (r.get("b0r_lo"), r.get("b0r_hi"), r.get("b0r_diff")) if v is not None] or [1.0]))
    at = lambda v: min(100.0, max(0.0, 50 + 50 * 100 * v / lim))                                                 # noqa: E731
    out = ""
    for r in rs:
        d, lo, hi = r.get("b0r_diff"), r.get("b0r_lo"), r.get("b0r_hi")
        clear = lo is not None and (lo > 0 or hi < 0)
        ci = f"<i style='left:{at(lo):.1f}%;width:{at(hi) - at(lo):.1f}%'></i>" if lo is not None else ""
        tip = f"{r['name']}：每年 {sg(100 * d) if d is not None else '–'} 個百分點" + (f"，90% 區間 {sg(100 * lo)}～{sg(100 * hi)}" if lo is not None else "")
        out += (f"<li class='{'cl' if clear else ''}{' ct' if r['group'] == '對照' else ''}' title='{e(tip)}'><span class='n'>{e(r['name'])}<small>{'' if r['id'].endswith('+R') else e(r['group'])}{'・要早上 08:25 封存' if r.get('preopen') else ''}</small></span>"
                f"<span class='tk'><s></s>{ci}<b style='left:{at(d or 0):.1f}%'></b></span><span class='v'>{sg(100 * d) if d is not None else '–'}</span><span class='m'>回撤 {pc(r['mdd'])}</span></li>")
    ax = f"<li class='ax'><span></span><span class='tk'><em style='left:0'>{sg(-lim, 0)}</em><em style='left:50%'>{e(base)}</em><em style='left:100%'>{sg(lim, 0)}</em></span><span class='v'>百分點／年</span><span></span></li>"
    return f"<ul class='ar-iv'>{out}{ax}</ul>"


# ------------------------------------------------------------------ 權重：九個主題
def heat(weights: dict, cols: list[str], names: dict | None = None) -> str:
    """列＝九個主題，欄＝模型；格子越深＝占比越高，數字是百分比。"""
    cols = [c for c in cols if (weights.get(c) or {}).get("themes")]
    if not cols:
        return ""
    top = max(v for c in cols for v in weights[c]["themes"].values()) or 1
    hd = "".join(f"<th>{e((names or {}).get(c) or SHORT.get(c, name_of(c)))}</th>" for c in cols)
    tr = ""
    for t in THEMES:
        td = ""
        for c in cols:
            v = weights[c]["themes"].get(t, 0.0)
            td += f"<td class='{'z' if v < .5 else 'hi' if v > .55 * top else ''}' style='--a:{100 * v / top:.0f}%'><b>{v:.0f}</b></td>"
        tr += f"<tr><th>{THEME_ZH[t]}</th>{td}</tr>"
    return f"<div class='ar-sc'><table class='ar-ht'><thead><tr><th></th>{hd}</tr></thead><tbody>{tr}</tbody></table></div><p class='nt'>每一欄合計 100%。0＝這個模型沒有用到。</p>"


def factors(w: dict, zh: dict, n: int = 12) -> str:
    """一個模型權重最大的幾項；負值＝偏好數值小的。"""
    f = list((w or {}).get("factors", {}).items())[:n]
    if not f:
        im = list((w or {}).get("importance", {}).items())[:n]
        if not im:
            return ""
        m = max(v for _, v in im) or 1
        return "<ul class='ar-fb'>" + "".join(f"<li><span>{e(zh.get(k, k))}</span><i><u style='width:{100 * v / m:.0f}%'></u></i><b>{100 * v:.0f}</b></li>" for k, v in im) + "</ul><p class='nt'>決策樹沒有直線權重，這裡是切點用到每個因子的比例。</p>"
    m = max(abs(v) for _, v in f) or 1
    li = "".join(f"<li class='{'neg' if v < 0 else ''}'><span>{e(zh.get(k, k))}</span><i><u style='width:{100 * abs(v) / m:.0f}%'></u></i><b>{sg(v)}</b></li>" for k, v in f)
    more = len(w["factors"]) - len(f)
    return f"<ul class='ar-fb'>{li}</ul>" + (f"<p class='nt'>另有 {more} 項較小的。負號＝這個數字越小越加分。</p>" if more > 0 else "<p class='nt'>負號＝這個數字越小越加分。</p>")


# ------------------------------------------------------------------ 九個主題 × 四種用途
def matrix(c: dict | None) -> str:
    if not (c or {}).get("rows"):
        return ""
    G = {(r["theme"], r["role"]): r for r in c["rows"]}
    m = nice(max(abs(100 * (r["diff"] or 0)) for r in c["rows"]))
    hd = "".join(f"<th>{ROLE_SHORT[r]}</th>" for r in ROLES)
    tr = ""
    for t in THEMES:
        td = ""
        for r in ROLES:
            q = G.get((t, r))
            if q is None or q["diff"] is None:
                td += "<td>–</td>"
                continue
            v = 100 * q["diff"]
            sure = q.get("lo") is not None and (q["lo"] > 0 or q["hi"] < 0)
            tip = f"{THEME_ZH[t]}用在{ROLES[r]}：每年 {sg(v)} 個百分點" + (f"，90% 區間 {sg(100 * q['lo'])}～{sg(100 * q['hi'])}" if q.get("lo") is not None else "") + f"，最大回撤 {sg(100 * q['mdd'])} 個百分點" + ("；36 項一起校正後仍成立" if q["ok"] else "")
            td += f"<td class='{'p' if v >= 0 else 'g'}{' s' if sure else ''}{' ok' if q['ok'] else ''}' style='--a:{min(100, 100 * abs(v) / m):.0f}%' title='{e(tip)}'><b>{sg(v)}</b>" + ("<em>成立</em>" if q["ok"] else "") + "</td>"
        tr += f"<tr><th>{THEME_ZH[t]}</th>{td}</tr>"
    n = len(c.get("passed") or [])
    return (f"<div class='ar-sc'><table class='ar-mx'><thead><tr><th></th>{hd}</tr></thead><tbody>{tr}</tbody></table></div>"
            f"<p class='nt'>每一格只改一件事，扣成本後每年比現行模型多（藍）或少（赭）幾個百分點。粗體＝90% 區間沒有跨過 0；36 格一起校正後仍成立的有 {n} 格。大盤風險那一欄是減碼，報酬常常變少，要連回撤一起看。</p>")


def two_ends(rows: list[dict], cols: tuple = ("短線", "中線", "長線")) -> str:
    """主題 × 期間：開發期 → 最後 12 個月的排序能力（IC × 100）。兩段同號才上色，方向反過來的標出來。"""
    G = {(r["主題"], r["期間"]): r for r in rows}
    mid = lambda r, z: 50 * (r[f"{z}_低"] + r[f"{z}_高"])                                                               # noqa: E731
    top = max(abs(mid(r, "開發期")) for r in rows) or 1
    tr = ""
    for t in THEME_ZH.values():
        td = ""
        for c in cols:
            r = G.get((t, c))
            if not r:
                td += "<td>–</td>"
                continue
            a, b = mid(r, "開發期"), mid(r, "最後 12 個月")
            same = (a > 0) == (b > 0)
            td += f"<td class='{'p' if same and a > 0 else 'g'}' style='--a:{min(100, 100 * abs(a) / top) if same else 25:.0f}%' title='{e(t)}・{c}：開發期 {sg(a)}，最後 12 個月 {sg(b)}（標準誤 {100 * r['最後 12 個月_標準誤']:.1f}）'><b>{sg(a)}</b><em>→ {sg(b)}{'' if same else '<u>反</u>'}</em></td>"
        tr += f"<tr><th>{e(t)}</th>{td}</tr>"
    return f"<div class='ar-sc'><table class='ar-mx tw'><thead><tr><th></th>{''.join(f'<th>{c}</th>' for c in cols)}</tr></thead><tbody>{tr}</tbody></table></div>"


def risk_note(c: dict | None) -> str:
    """減碼有沒有減在對的時候：和「一直少投入同樣多」比。"""
    q = [r for r in (c or {}).get("rows", []) if r["role"] == "risk" and r.get("vs_flat") is not None]
    if not q:
        return ""
    q.sort(key=lambda r: -r["vs_flat"])
    li = "".join(f"<li><span>{THEME_ZH[r['theme']]}<small>{pc(r['used'])} 的時間減碼</small></span><b>{sg(100 * r['vs_flat'])}</b><em>回撤 {sg(100 * r['mdd'])}</em></li>" for r in q)
    return f"<ul class='ar-ls'>{li}</ul><p class='nt'>和「一直少投入同樣多」比，每年多幾個百分點。大於 0 才表示減碼的時機準，不只是買得少。</p>"


# ------------------------------------------------------------------ 淨值曲線
KIND = {"B0R": "b0", "0050": "bm", "CORE": "co"}


def curves(c: dict | None, ids: list[str], w: int = 720, h: int = 250) -> str:
    """淨值（對數軸，起點＝1）與下方回撤。最多四條，線尾直接寫名字和倍數。"""
    c = c or {}
    ids = [i for i in ids if i in (c.get("nav") or {})][:4]
    if not ids or len(c["days"]) < 10:
        return ""
    N, days = {i: c["nav"][i] for i in ids}, c["days"]
    lo, hi = math.log(min(min(v) for v in N.values())), math.log(max(max(v) for v in N.values()))
    pad = .04 * (hi - lo or 1)
    lo, hi = lo - pad, hi + pad
    L_, R_, T_ = 40, 8, 10
    n = len(days)
    X = lambda k: L_ + (w - L_ - R_) * k / (n - 1)                                                               # noqa: E731
    Y = lambda v: T_ + (h - T_) * (hi - math.log(v)) / (hi - lo)                                                 # noqa: E731
    g, dh, top = "", 78, h + 26
    for t in (.25, .5, .75, 1, 1.5, 2, 3, 4, 6, 8, 12):
        if lo < math.log(t) < hi:
            g += f"<path class='gr{' one' if t == 1 else ''}' d='M{L_} {Y(t):.1f}H{w - R_}'/><text x='{L_ - 6}' y='{Y(t) + 4:.1f}' text-anchor='end'>{t:g}</text>"
    yr = ""
    for k in range(1, n):
        if days[k][:4] != days[k - 1][:4]:
            yr += f"<path class='gr' d='M{X(k):.1f} {T_}V{top + dh}'/><text x='{X(k) + 4:.1f}' y='{h + 17}'>{days[k][:4]}</text>"
    ln, dd, worst = "", "", max(1 - v[k] / max(v[: k + 1]) for v in N.values() for k in range(0, n, 3))
    dm = nice(100 * worst) / 100
    for q, i in enumerate(ids):
        v, cls, pk = N[i], KIND.get(i, f"l{q}"), 0.0
        ln += f"<path class='{cls}' d='M" + "L".join(f"{X(k):.1f} {Y(x):.1f}" for k, x in enumerate(v)) + "'/>"
        p = []
        for k, x in enumerate(v):
            pk = max(pk, x)
            p.append(f"{X(k):.1f} {top + dh * min(1, (1 - x / pk) / dm):.1f}")
        dd += f"<path class='{cls}' d='M{'L'.join(p)}'/>"
    ax = f"<path class='gr one' d='M{L_} {top}H{w - R_}'/><path class='gr' d='M{L_} {top + dh}H{w - R_}'/><text x='{L_ - 6}' y='{top + 4}' text-anchor='end'>0</text><text x='{L_ - 6}' y='{top + dh + 4}' text-anchor='end'>−{100 * dm:.0f}%</text>"
    lg = "".join(f"<li class='{KIND.get(i, f'l{q}')}'><i></i>{e(name_of(i) if i != '0050' else '0050 買進持有')}<b>{N[i][-1]:.2f} 倍</b></li>" for q, i in enumerate(ids))
    return (f"<figure class='ar-cv'><ul class='lg'>{lg}</ul><svg viewBox='0 0 {w} {top + dh + 6}' role='img' aria-label='扣成本後淨值與回撤，{days[0]} 到 {days[-1]}'>{g}{yr}{ln}{ax}{dd}</svg>"
            f"<figcaption>上：扣成本後 1 元變成多少（對數軸）；下：從最高點跌了多少。{days[0]}～{days[-1]}，歷史重播。</figcaption></figure>")


# ------------------------------------------------------------------ 外層年度
def outer(n: dict | None) -> str:
    """每一個外層年度：用前三年挑的、下一年成績如何。"""
    if not n:
        return ""
    cs = ""
    for x in n["windows"]:
        r = x["ret"]
        m = nice(100 * max(abs(v) for v in r.values()))
        ks = list(dict.fromkeys([x["selected"], "B0R", "0050", "CORE"]))
        b = "".join(f"<li class='{'me' if k == x['selected'] else ''}'><span>{e(name_of(k) if k != '0050' else '0050')}</span><i class='{'n' if r[k] < 0 else ''}'><u style='width:{min(100, 10000 * abs(r[k]) / m):.0f}%'></u></i><b>{sg(100 * r[k])}%</b></li>" for k in ks if k in r)
        keep = x["selected"] == "B0R"
        why = f"<p class='nt'>點估計最好的是「{e(name_of(x['best_point']))}」，沒過：{e(x['best_point_why'] or '—')}</p>" if keep else ""
        cs += (f"<div class='ar-ot'><div class='h'><b>{x['outer'][:4]}</b><span>{'滿一年' if x['whole'] else f'還沒滿一年（{x['n']} 天）'}</span></div><p>用 {x['inner'][:7]}～{x['inner'][11:18]} 挑：<b>{'沒有人通過，維持現行模型' if keep else e(name_of(x['selected']))}</b></p><ul class='ar-br'>{b}</ul>{why}</div>")
    return f"<div class='ar-os'>{cs}</div><p class='nt'>{e(n['text'])}。</p>"


# ------------------------------------------------------------------ 成本
def costs(rows: list[dict], ids: list[str]) -> str:
    R = {r["id"]: r for r in rows}
    rs = [R[i] for i in ids if i in R]
    m = max([r["cost_yr"] for r in rs] or [1]) or 1
    part = (("fee", "手續費"), ("tax", "交易稅"), ("spread", "買賣價差"), ("impact", "市場衝擊"))
    li = "".join(f"<li><span>{e(r['name'])}<small>一年換手 {r['turnover_yr']:.1f} 次</small></span><i>" + "".join(f"<u class='c{k}' style='width:{100 * r[f'cost_{p}'] / m:.1f}%' title='{z} {100 * r[f'cost_{p}']:.2f}%'></u>" for k, (p, z) in enumerate(part)) + f"</i><b>{100 * r['cost_yr']:.1f}%</b></li>" for r in rs)
    return f"<ul class='ar-lg'>{''.join(f'<li class=c{k}><i></i>{z}</li>' for k, (_, z) in enumerate(part))}</ul><ul class='ar-ct'>{li}</ul><p class='nt'>每年成本占淨值的比例，已經從上面所有成績扣掉。</p>"


# ------------------------------------------------------------------ 各層試驗、拿掉一項、交互作用
def track(d, lo, hi, lim) -> str:
    at = lambda v: min(100.0, max(0.0, 50 + 50 * 100 * v / lim))                                                 # noqa: E731
    ci = f"<i style='left:{at(lo):.1f}%;width:{at(hi) - at(lo):.1f}%'></i>" if lo is not None else ""
    return f"<span class='tk'><s></s>{ci}<b style='left:{at(d or 0):.1f}%'></b></span>"


def effects(rows: list[dict], label, value: str = "diff", side=None, limit: int | None = None, unit: str = "百分點／年", lim: float | None = None) -> str:
    """一般的「名稱｜區間圖｜數字｜附註」清單。label、side＝把一列變成文字的函式。"""
    rs = [r for r in rows or [] if r.get(value) is not None][:limit]
    if not rs:
        return ""
    lim = lim or nice(max(100 * abs(v) for r in rs for v in (r[value], r.get("lo"), r.get("hi")) if v is not None))
    li = ""
    for r in rs:
        c = r.get("lo") is not None and (r["lo"] > 0 or r["hi"] < 0)
        li += f"<li class='{'cl' if c else ''}'><span class='n'>{label(r)}</span>{track(r[value], r.get('lo'), r.get('hi'), lim)}<span class='v'>{sg(100 * r[value])}</span><span class='m'>{side(r) if side else ''}</span></li>"
    return f"<ul class='ar-iv'>{li}<li class='ax'><span></span><span class='tk'><em style='left:0'>{sg(-lim, 0)}</em><em style='left:50%'>0</em><em style='left:100%'>{sg(lim, 0)}</em></span><span class='v'>{unit}</span><span></span></li></ul>"


def layers(x: dict | None) -> str:
    out, seen = "", []
    for r in (x or {}).get("rows", []):
        if r["layer"] not in seen:
            seen.append(r["layer"])
    for g in seen:
        rs = [r for r in x["rows"] if r["layer"] == g]
        out += f"<div class='ar-h' role='heading' aria-level='4'>{e(g)}</div>" + effects(rs, lambda r: e(r["what"]) + (f"<small>{e(r['note'])}</small>" if r.get("note") else ""), side=lambda r: f"回撤 {pc(r['mdd'])}")
    return out


def placebo(p: dict | None) -> str:
    """真正的訊號（實心）和 20 次同層打亂（短直線）、晚一期（空心）、偷看一期（叉）放在同一條軸上。"""
    if not p:
        return "<p>這次沒有算。</p>"
    xs = [*p["shuffled"], p["real"], p["late1"], p["peek1"], 0.0]
    lo, hi = min(xs), max(xs)
    pad = max((hi - lo) * .08, .004)
    f = lambda v: 100 * (v - lo + pad) / (hi - lo + 2 * pad)                                                          # noqa: E731
    marks = "".join(f"<i class='t' style='left:{f(v):.2f}%'></i>" for v in p["shuffled"]) + f"<i class='z' style='left:{f(0):.2f}%'></i><i class='l' style='left:{f(p['late1']):.2f}%'></i><i class='k' style='left:{f(p['peek1']):.2f}%'></i><i class='r' style='left:{f(p['real']):.2f}%'></i>"
    beat = sum(v >= p["real"] for v in p["shuffled"])
    say = f"打亂 {p['n']} 次，有 {beat} 次和真的一樣好或更好。" + ("看不出是訊號的功勞。" if p["p"] > .1 else "打亂就變差，和訊號有關。") + ("晚一期看到還有用，" if p["late1"] > 0 else "晚一期看到就沒用了，") + f"偷看一期是 {sg(100 * p['peek1'])}（只用來檢查，不能用）。"
    return (f"<div class='ar-pb' role='img' aria-label='真正的訊號每年 {sg(100 * p['real'])} 個百分點；{e(say)}'>{marks}</div><ul class='ar-pl'><li><i class='r'></i>真正的訊號 <b>{sg(100 * p['real'])}</b></li><li><i class='t'></i>同一層股票打亂 {sg(100 * p['shuffled'][0])}～{sg(100 * p['shuffled'][-1])}</li>"
            f"<li><i class='l'></i>晚一期 {sg(100 * p['late1'])}</li><li><i class='k'></i>偷看一期 {sg(100 * p['peek1'])}</li></ul><p>{e(say)}</p><p class='nt'>核心加上籌碼、KOSTO 半額，比核心每年多幾個百分點。打亂只在同產業（或同規模、同波動）的股票之間互換分數。</p>")


def crises(s: dict | None) -> str:
    """歷次大跌：0050 跌多少、各模型跌多少。"""
    if not (s or {}).get("crises"):
        return ""
    cs, rs = s["crises"], s["rows"]
    m = max([abs(c["bench"]) for c in cs] + [abs(r[f"crisis{k + 1}"]) for r in rs for k in range(len(cs))]) or 1
    out = ""
    for k, c in enumerate(cs):
        li = f"<li class='bm'><span>0050</span><i class='n'><u style='width:{100 * abs(c['bench']) / m:.0f}%'></u></i><b>{sg(100 * c['bench'])}%</b></li>"
        li += "".join(f"<li class='{'me' if r['id'] == 'B0R' else ''}'><span>{e(r['name'])}</span><i class='{'n' if r[f'crisis{k + 1}'] < 0 else ''}'><u style='width:{100 * abs(r[f'crisis{k + 1}']) / m:.0f}%'></u></i><b>{sg(100 * r[f'crisis{k + 1}'])}%</b></li>" for r in rs)
        out += f"<div class='ar-ot'><div class='h'><b>{c['from'][:7]}</b><span>到 {c['to']}</span></div><ul class='ar-br'>{li}</ul></div>"
    return f"<div class='ar-os'>{out}</div><p class='nt'>0050 從高點跌超過 12% 的段落（高點到最低點），定義先寫死，不挑日子。赭色＝負的。</p>"


def harsh(s: dict | None) -> tuple[list, list]:
    hd = ["模型", "原本", "滑價 1.5 倍", "滑價 2 倍", "每邊再加 25 基點", "大跌後三天賣不掉", "成交量剩一半", "晚一天成交", "拿掉最好的五天（比現行模型）"]
    return hd, [[e(SHORT.get(r["id"], r["name"])), *[sg(100 * r[k]) for k in ("log_yr", "log_yr_s15", "log_yr_s20", "log_yr_plus50", "stuck3_log_yr", "thin_log_yr", "late1_log_yr", "ex_best5")]] for r in (s or {}).get("rows", [])]


# ------------------------------------------------------------------ 今天的共識、封存進度、缺口
def agree(today: dict | None, names: dict, h: str, lines: dict) -> str:
    """今天有幾條線選到同一檔。點＝哪幾條。"""
    rows = (today or {}).get("rows") or {}
    ks = [k for k in lines if h in (rows.get(k) or {})]
    if not ks:
        return ""
    who: dict = {}
    for k in ks:
        for t in rows[k][h]["picks"]:
            who.setdefault(t, []).append(k)
    top = sorted(who.items(), key=lambda z: (-len(z[1]), z[0]))[:10]
    dot = lambda k, w: "<u class='on' title='" + e(lines[k][2]) + "'></u>" if k in w else "<u title='" + e(lines[k][2]) + "'></u>"          # noqa: E731
    li = "".join(f"<li><a href='./stock?s={e(t)}' target='_self'>{e(names.get(t, t))}<small>{e(t)}</small></a><i>{''.join(dot(k, w) for k in ks)}</i><b>{len(w)}／{len(ks)}</b></li>" for t, w in top)
    return f"<ul class='ar-ag'>{li}</ul><p class='nt'>每個點是一條登錄線，實心＝今天有選到：{'、'.join(e(lines[k][2]) for k in ks)}。它們用的資料很像，選到同一檔不等於多一個獨立的理由。</p>"


def alarm(a: dict | None) -> str:
    if not a:
        return ""
    s = a["sleeve"]
    note = "" if s["level"] == 0 else f"<small>{e(s['why'])}</small>"
    li = "".join(f"<li class='lv{r['level'] if r['level'] is not None else 'x'}'><i></i>{e(r['name'])}<b>{e(r['text'])}</b></li>" for r in a["themes"])
    return f"<ul class='ar-al'><li class='lv{s['level'] if s['level'] is not None else 'x'} big'><i></i>整條線<b>{e(s['text'])}</b>{note}</li>{li}</ul><p class='nt'>{e(a['lag'])}。黃燈減半、橙燈停用只作用在「多週期規格＋熔斷」那一條；現行模型只提醒，要不要停由你決定。</p>"


def gaps(blocked: list) -> str:
    return "<div class='ar-gp'>" + "".join(f"<div><b>{e(b['what'])}</b><span>{THEME_ZH[b['theme']]}</span><p>缺：{e(b['lack'])}。{e(b['why'])}</p><p><em>接下來</em>{e(b['collect'])}</p><p><em>夠用的條件</em>{e(b['need'])}</p></div>" for b in blocked or []) + "</div>"


CSS = """
/* ================= v3.54.0 重新競爭 ================= */
.ar-syn { font-size:13.5px !important; line-height:1.7 !important; color:var(--warn) !important; background:color-mix(in srgb,var(--amb) 13%,var(--panel)); border:1px solid color-mix(in srgb,var(--amb) 45%,var(--line)); border-radius:10px; padding:9px 16px !important; margin:0 0 14px !important; }
.ar-c { background:var(--panel); border:1px solid var(--line); border-radius:var(--cr); box-shadow:var(--lift); padding:18px 22px 14px; margin:0 0 16px; min-width:0; }
.ar-c > .tt { font-family:var(--serif); font-size:19px; line-height:1.5; font-weight:700; color:var(--strong); margin-bottom:8px; } .ar-c > .tt:has(+ .dk) { margin-bottom:0; }
.ar-c > .dk { font-size:13.5px !important; line-height:1.7 !important; color:var(--muted) !important; margin:3px 0 12px !important; } .ar-2 { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1fr); gap:0 16px; align-items:start; } .ar-2.w { grid-template-columns:minmax(0,1.45fr) minmax(0,1fr); }
.ar-h { font-size:14px !important; font-weight:600 !important; line-height:1.5 !important; color:var(--strong) !important; margin:16px 0 4px !important; padding:0 !important; }
.ar-iv, .ar-fb, .ar-ls, .ar-br, .ar-ct, .ar-lg, .ar-ag, .ar-al, .ar-cv .lg { list-style:none !important; margin:0 !important; padding:0 !important; }
.ar-iv li, .ar-fb li, .ar-ls li, .ar-br li, .ar-ct li, .ar-lg li, .ar-ag li, .ar-al li, .ar-cv li { margin:0 !important; font-size:13px !important; line-height:1.45 !important; }
.ar-iv li { display:grid; grid-template-columns:minmax(150px,1.05fr) minmax(120px,1.5fr) 52px 74px; gap:0 14px; align-items:center; padding:7px 0; border-top:1px solid var(--line2); color:var(--text); } .ar-iv li:first-child { border-top:0; } .ar-iv small, .ar-ls small, .ar-ct small, .ar-ag small, .ar-al small { display:block; font-size:12px; color:var(--muted); font-weight:400; }
.ar-iv .v { text-align:right; font-weight:600; font-variant-numeric:tabular-nums; } .ar-iv .m { font-size:12px; color:var(--muted); text-align:right; white-space:nowrap; } .ar-iv .cl .v { color:var(--strong); } .ar-iv li:not(.cl) .v { color:var(--muted); }
.ar-iv .tk { position:relative; height:18px; display:block; } .ar-iv .tk s { position:absolute; left:50%; top:0; bottom:0; width:1px; background:var(--line); } .ar-iv .tk i { position:absolute; top:8px; height:2px; border-radius:1px; background:var(--faint); } .ar-iv .tk b { position:absolute; top:4px; width:10px; height:10px; margin-left:-5px; border-radius:50%; background:var(--panel); box-shadow:inset 0 0 0 2px var(--faint); }
.ar-iv .cl .tk i { background:var(--accent); } .ar-iv .cl .tk b { background:var(--accent); box-shadow:0 0 0 2px var(--panel); } .ar-iv .ax { border-top:1px solid var(--line); padding:3px 0 0; } .ar-iv .ax .tk em { position:absolute; font-style:normal; font-size:12px; color:var(--muted); transform:translateX(-50%); white-space:nowrap; } .ar-iv .ax .tk em:first-child { transform:none; } .ar-iv .ax .tk em:last-child { transform:translateX(-100%); } .ar-iv .ax .v { font-size:12px; font-weight:400; white-space:nowrap; color:var(--muted); }
.ar-sc { overflow-x:auto; } .ar-ht, .ar-mx { width:100%; border-collapse:separate !important; border-spacing:3px !important; border:0 !important; } .ar-ht th, .ar-mx th { border:0 !important; background:none !important; font-size:12.5px !important; font-weight:600 !important; line-height:1.4 !important; color:var(--text) !important; padding:4px 6px !important; text-align:center !important; vertical-align:bottom !important; } .ar-ht tbody th, .ar-mx tbody th { text-align:left !important; white-space:nowrap; vertical-align:middle !important; width:1%; padding-right:18px !important; }
.ar-ht td, .ar-mx td { border:0 !important; border-radius:5px; padding:0 !important; height:34px; min-width:52px; text-align:center !important; font-size:13px !important; font-variant-numeric:tabular-nums; vertical-align:middle !important; color:var(--text) !important; }
.ar-ht td { background:color-mix(in srgb,var(--accent) calc(var(--a)*.78),var(--panel2,var(--track))) !important; } .ar-ht td b { font-weight:600; } .ar-ht td.hi { color:#fff !important; } .ar-ht td.z { background:transparent !important; box-shadow:inset 0 0 0 1px var(--line2); color:var(--faint) !important; }
.ar-mx td.p { background:color-mix(in srgb,var(--accent) calc(var(--a)*.42),var(--panel)) !important; } .ar-mx td.g { background:color-mix(in srgb,#ba7f14 calc(var(--a)*.42),var(--panel)) !important; } .ar-mx td { box-shadow:inset 0 0 0 1px var(--line2); } .ar-mx td b { font-weight:400; } .ar-mx td.s b { font-weight:700; } .ar-mx td em { display:block; font-style:normal; font-size:12px; line-height:1.1; font-weight:600; } .ar-mx td.ok { box-shadow:inset 0 0 0 2px var(--accent); }
.ar-fb li { display:grid; grid-template-columns:minmax(0,1.25fr) minmax(0,1fr) 46px; gap:0 12px; align-items:center; padding:4px 0; } .ar-fb i, .ar-br i, .ar-ct i { display:flex; height:10px; background:var(--track); border-radius:3px; overflow:hidden; } .ar-fb u, .ar-br u { display:block; height:100%; background:var(--accent); border-radius:3px; } .ar-fb .neg u { background:#ba7f14; } .ar-fb b, .ar-br b, .ar-ct b, .ar-ls b { text-align:right; font-weight:600; font-variant-numeric:tabular-nums; }
.ar-mx.tw td { height:46px; } .ar-mx.tw td b { font-weight:600; } .ar-mx.tw td em { color:var(--muted); } .ar-mx.tw td u { text-decoration:none; margin-left:5px; padding:0 4px; border-radius:3px; background:color-mix(in srgb,#ba7f14 22%,var(--panel)); color:var(--text); }
.ar-pb { position:relative; height:44px; margin:14px 0 6px; border-bottom:1px solid var(--line); } .ar-pb i, .ar-pl i { display:inline-block; } .ar-pb i { position:absolute; bottom:0; transform:translateX(-50%); } .ar-pb i.t { width:2px; height:18px; background:var(--ksize); opacity:.6; } .ar-pb i.z { width:1px; height:44px; background:var(--line); } .ar-pb i.r, .ar-pb i.l, .ar-pb i.k { width:13px; height:13px; border-radius:50%; bottom:22px; background:var(--accent); border:2px solid var(--panel); box-sizing:border-box; } .ar-pb i.l { background:var(--panel); border-color:var(--accent); } .ar-pb i.k { background:var(--panel); border:2px dashed var(--faint); }
.ar-pl { list-style:none !important; padding:0 !important; margin:0 0 6px !important; display:flex !important; flex-direction:row !important; flex-wrap:wrap; gap:4px 18px; } .ar-pl li { margin:0 !important; font-size:12.5px !important; color:var(--muted); } .ar-pl i { width:10px; height:10px; border-radius:50%; margin-right:6px; vertical-align:-1px; box-sizing:border-box; } .ar-pl i.r { background:var(--accent); } .ar-pl i.t { width:2px; border-radius:0; background:var(--ksize); } .ar-pl i.l { border:2px solid var(--accent); } .ar-pl i.k { border:2px dashed var(--faint); }
.ar-ls li { display:grid; grid-template-columns:minmax(0,1fr) 52px auto; gap:0 10px; align-items:center; padding:6px 0; border-top:1px solid var(--line2); } .ar-ls li:first-child { border-top:0; } .ar-ls em { font-style:normal; font-size:12px; color:var(--muted); text-align:right; }
.ar-cv { margin:0 !important; } .ar-cv svg { display:block; width:100%; height:auto; } .ar-cv path { fill:none; stroke-width:1.8; stroke-linejoin:round; } .ar-cv .gr { stroke:var(--line2); stroke-width:1; } .ar-cv .one { stroke:var(--line); } .ar-cv text { font-size:13px; fill:var(--muted); font-family:var(--sans); }
.ar-cv .b0 { stroke:var(--accent); stroke-width:2.4; } .ar-cv .bm { stroke:var(--ksize); stroke-dasharray:5 3; } .ar-cv .co { stroke:var(--kfund); } .ar-cv .l1, .ar-cv .l2, .ar-cv .l3, .ar-cv .l0 { stroke:var(--kvalue); } .ar-cv .lg { display:flex; flex-wrap:wrap; gap:4px 20px; margin:0 0 8px !important; } .ar-cv .lg li { display:flex; align-items:center; gap:7px; stroke:none; } .ar-cv .lg i { width:18px; height:0; border-top:2.4px solid var(--accent); } .ar-cv .lg .bm i { border-top:2px dashed var(--ksize); } .ar-cv .lg .co i { border-color:var(--kfund); } .ar-cv .lg .l1 i, .ar-cv .lg .l2 i, .ar-cv .lg .l3 i, .ar-cv .lg .l0 i { border-color:var(--kvalue); } .ar-cv .lg b { font-weight:600; } .ar-cv figcaption { font-size:12px; line-height:1.6; color:var(--muted); margin-top:4px; }
.ar-os { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; } .ar-ot { border:1px solid var(--line2); border-radius:10px; padding:12px 14px; min-width:0; } .ar-ot .h { display:flex; justify-content:space-between; align-items:baseline; } .ar-ot .h b { font-size:17px; font-weight:600; color:var(--strong); } .ar-ot .h span { font-size:12px; color:var(--muted); } .ar-ot > p { font-size:13px !important; line-height:1.6 !important; margin:4px 0 8px !important; }
.ar-br li { display:grid; grid-template-columns:minmax(0,1.3fr) minmax(0,1fr) 58px; gap:0 10px; align-items:center; padding:3px 0; } .ar-br li span { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .ar-br u { background:var(--ksize); } .ar-br .me u { background:var(--accent); } .ar-br .me span { font-weight:600; } .ar-br i.n u { background:#ba7f14; }
.ar-ct li { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.6fr) 46px; gap:0 12px; align-items:center; padding:6px 0; } .ar-ct i { gap:2px; background:none; height:12px; } .ar-ct u { display:block; height:100%; } .ar-ct u:last-child { border-radius:0 3px 3px 0; } .ar-ct .c0, .ar-lg .c0 i { background:var(--ktech); } .ar-ct .c1, .ar-lg .c1 i { background:var(--kfund); } .ar-ct .c2, .ar-lg .c2 i { background:var(--kvalue); } .ar-ct .c3, .ar-lg .c3 i { background:var(--kchip); } .ar-lg { display:flex; flex-wrap:wrap; gap:3px 16px; margin:0 0 6px !important; } .ar-lg li { display:flex; align-items:center; gap:6px; font-size:12px !important; color:var(--muted); } .ar-lg i { width:10px; height:10px; border-radius:2px; }
.ar-ag li { display:grid; grid-template-columns:minmax(0,1fr) auto 40px; gap:0 14px; align-items:center; padding:3px 0; border-top:1px solid var(--line2); } .ar-ag li:first-child { border-top:0; } .ar-ag a { display:inline-block; padding:6px 0; color:var(--strong) !important; text-decoration:none !important; font-weight:600; } .ar-ag small { display:inline; margin-left:6px; } .ar-ag i { display:flex; gap:5px; } .ar-ag u { width:11px; height:11px; border-radius:50%; box-shadow:inset 0 0 0 1.5px var(--line); } .ar-ag u.on { background:var(--accent); box-shadow:none; } .ar-ag b { text-align:right; font-weight:600; }
.ar-al { display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:2px 18px; } .ar-al li { display:flex; flex-wrap:wrap; align-items:center; gap:0 8px; padding:6px 0; border-top:1px solid var(--line2); } .ar-al .big { grid-column:1/-1; border-top:0; } .ar-al i { width:11px; height:11px; border-radius:50%; background:var(--accent); } .ar-al b { margin-left:auto; font-weight:600; font-size:12.5px; } .ar-al .lv1 i { background:var(--amb); border-radius:2px; } .ar-al .lv2 i { background:#b4561e; border-radius:2px; transform:rotate(45deg); } .ar-al .lv3 i { background:var(--bad); clip-path:polygon(50% 0,100% 100%,0 100%); border-radius:0; } .ar-al .lvx i { background:none; box-shadow:inset 0 0 0 1.5px var(--faint); } .ar-al .lvx b { color:var(--muted); font-weight:400; } .ar-al small { flex-basis:100%; margin-left:19px; }
.ar-gp { display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:14px; } .ar-gp > div { border:1px solid var(--line2); border-radius:10px; padding:12px 15px; } .ar-gp b { display:block; font-size:14px; font-weight:600; line-height:1.5; color:var(--strong); } .ar-gp span { font-size:12px; color:var(--muted); } .ar-gp p { font-size:13px !important; line-height:1.65 !important; margin:6px 0 0 !important; } .ar-gp em { font-style:normal; font-weight:600; margin-right:8px; }
.kd-bd .rk { font-size:12px !important; line-height:1.6 !important; color:var(--muted) !important; margin:6px 0 0 !important; padding-top:6px; border-top:1px solid var(--line); display:flex !important; flex-wrap:wrap; gap:0 14px; white-space:normal !important; overflow:visible !important; -webkit-line-clamp:unset !important; } .kd-bd .rk b { color:var(--text); font-weight:600; }
.ar-3 { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:0 16px; align-items:start; } .ar-3 .ar-iv li { grid-template-columns:minmax(0,1fr) 46px; gap:2px 10px; padding:8px 0; } .ar-3 .ar-iv .n { grid-column:1; grid-row:1; } .ar-3 .ar-iv .v { grid-column:2; grid-row:1; } .ar-3 .ar-iv .tk { grid-column:1/-1; grid-row:2; } .ar-3 .ar-iv .m, .ar-3 .ar-iv .ax .v { display:none; }
@media (max-width:900px) { .ar-2, .ar-2.w, .ar-3 { grid-template-columns:minmax(0,1fr); } }
@media (max-width:640px) { .ar-c { padding:15px 15px 12px; } .ar-iv li { grid-template-columns:minmax(0,1fr) 46px; gap:2px 10px; padding:9px 0; } .ar-iv .n { grid-column:1; grid-row:1; } .ar-iv .v { grid-column:2; grid-row:1; } .ar-iv .tk { grid-column:1/-1; grid-row:2; } .ar-iv .m { display:none; } .ar-iv .ax .v { display:none; } .ar-iv small { display:inline; margin-left:6px; } .ar-ht td, .ar-mx td { min-width:34px; height:40px; } .ar-ht th, .ar-mx th { font-size:12px !important; padding:3px 2px !important; } .ar-ht, .ar-mx { border-spacing:2px !important; } }
"""
