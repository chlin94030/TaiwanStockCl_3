"""v3.52.0 五個面向：技術面、基本面、籌碼面、估值、穩定度。每一檔、每一面都有一個位置、一個結論、一句帶數字的理由。

位置＝在模型選股的同一個母池、同一個換股日裡，這一面贏過幾 % 的股票（0～100）。
結論的門檻事先寫死，沒有照績效調過：70 以上「推薦」，未滿 40「偏弱」，中間「普通」。
每一面看哪些指標也事先寫死（docs/v3.52.0_protocol.md 第 2 節），照意思挑，不照過去準不準挑；模型有權重的因子一定在它所屬的那一面。
面向只負責說明。名單、名次、權重仍然只由模型決定，這個檔案不改任何一個。
有沒有用另外量：history() 把同一套規則套回每一個換股日，寫出「推薦」的股票後來比同池多或少多少。
"""
from __future__ import annotations

import warnings

import numpy as np

HI, LO = 70.0, 40.0
FACETS = {
    "tech": ("技術面", ("t_rs120", "t_mom120x20", "t_high252", "t_ma_align", "t_above_ma60")),
    "fund": ("基本面", ("f_rev_rel", "f_rev_accel", "f_rev_high", "f_rev_yoy3", "f_eps_yoy")),
    "chip": ("籌碼面", ("c_foreign20", "c_trust20", "c_inst60", "c_inst_streak", "c_margin_chg20")),
    "value": ("估值", ("f_ep", "f_pe_self", "f_bp", "f_dy")),
    "calm": ("穩定度", ("t_lowvol", "t_lowidio", "t_max20", "t_skew60")),
}
MAIN = ("tech", "fund", "chip")                                          # 使用者問的「技術／基本／籌碼」；估值與穩定度另外列
ZH = {k: v[0] for k, v in FACETS.items()}
SHORT = {"tech": "技術", "fund": "基本", "chip": "籌碼"}
WORDS = {"value": ("便宜", "合理", "偏貴"), "calm": ("平穩", "普通", "波動大")}
RISK = ("低", "中", "高")
NEED = .5                                                                # 至少一半的指標有值才給位置
OVERLAP = {"short": 1.0, "mid": 4.0, "long": 12.0}                        # 持有天數 ÷ 換股間隔：重疊的名單不是獨立樣本
HKEY = {"short": 0, "mid": 1, "long": 2}

_PROFIT = {"f_eps_yoy", "f_roe", "f_margin_chg", "f_eps_rev", "q_gm_yoy", "q_om_yoy", "q_core"}


def facet_of(code: str) -> str:
    """因子屬於哪一面。以 kosto/families.py 的唯一對照表為準，只把「估值獲利」拆成獲利（基本面）和估值、把規模獨立出來。不認得的代號會失敗。"""
    from .families import of
    if code == "f_size":
        return "size"
    fam = of(code)
    return {"動能": "tech", "營收": "fund", "籌碼": "chip", "規模與波動": "calm", "估值獲利": "fund" if code in _PROFIT else "value"}.get(fam, "other")


def share(weights: dict) -> dict:
    """{面向: 占模型分數的比例}；另外有 size（公司規模）與 other。合計 1。"""
    out = {**{k: 0.0 for k in FACETS}, "size": 0.0, "other": 0.0}
    w = {f: abs(float(v)) for f, v in (weights or {}).items() if abs(float(v)) > 1e-9}
    s = sum(w.values()) or 1.0
    for f, v in w.items():
        out[facet_of(f)] += v / s
    return out


# ------------------------------------------------------------------------------------------ 位置
def _place(pool: np.ndarray, x: np.ndarray) -> np.ndarray:
    """x 在 pool 裡贏過的比例（0～1；同分算一半）。逐欄計算，缺值＝NaN。"""
    out = np.full(x.shape, np.nan)
    for k in range(x.shape[1]):
        s = np.sort(pool[np.isfinite(pool[:, k]), k])
        ok = np.isfinite(x[:, k])
        if len(s) >= 3 and ok.any():
            out[ok, k] = (np.searchsorted(s, x[ok, k], "left") + np.searchsorted(s, x[ok, k], "right")) / 2 / len(s)
    return out


def _cols(factors) -> dict:
    ix = {f: i for i, f in enumerate(factors)}
    return {k: [ix[f] for f in fs if f in ix] for k, (_, fs) in FACETS.items()}


def _score(p: np.ndarray, u: np.ndarray, cols: dict, factors) -> np.ndarray:
    """逐因子位置 → 五面的平均（還沒重新排名）。沒有本益比但有淨值比＝近四季虧損：盈餘那一項算最後，不能只看淨值比就說便宜。"""
    ix = {f: i for i, f in enumerate(factors)}
    q = p.copy()
    if "f_ep" in ix and "f_bp" in ix:
        loss = ~np.isfinite(q[:, ix["f_ep"]]) & np.isfinite(q[:, ix["f_bp"]])
        q[loss, ix["f_ep"]] = 0.0
    out = np.full((len(p), len(FACETS)), np.nan)
    for n, k in enumerate(FACETS):
        c = cols[k]
        if not c:
            continue
        ok = np.isfinite(q[:, c])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[:, n] = np.where(ok.mean(1) >= NEED, np.nanmean(q[:, c], 1), np.nan)
    return out


def _raw(B, i: int) -> np.ndarray:
    u = np.asarray(B.a["U"][i], float)
    return np.where(np.isfinite(u) & (u > 0), u, np.nan)


def members(B, rule: str, size: int, i: int = -1) -> np.ndarray:
    rk = np.asarray(B.a["RANKS"][list(B.meta["rules"]).index(rule)][i])
    return np.flatnonzero((rk >= 1) & (rk <= size) & np.asarray(B.a["TRADE"][i], bool))


def positions(B, rule: str, size: int, i: int = -1, js=None) -> tuple[np.ndarray, np.ndarray]:
    """（[股, 面向] 位置 0～100, [股, 因子] 位置 0～1）。js＝要看的股票（預設全部，含母池以外的，一律和母池比）。"""
    F, m = list(B.factors), members(B, rule, size, i)
    u = _raw(B, i)
    js = np.arange(u.shape[0]) if js is None else np.asarray(js, int)
    cols = _cols(F)
    pm = _place(u[m], u[m])
    base = _score(pm, u[m], cols, F)
    pj = _place(u[m], u[js])
    return 100 * _place(base, _score(pj, u[js], cols, F)), pj


def verdict(key: str, pos: float | None) -> str:
    if pos is None or not np.isfinite(pos):
        return "資料不足"
    w = WORDS.get(key, ("推薦", "普通", "偏弱"))
    return w[0] if pos >= HI else w[2] if pos < LO else w[1]


def level(pos: float | None) -> str:
    """畫面用的等級：hi／md／lo／na。"""
    return "na" if pos is None or not np.isfinite(pos) else "hi" if pos >= HI else "lo" if pos < LO else "md"


def risk_word(pos: float | None) -> str:
    """風險的說法：越平穩風險越低。"""
    return "不明" if pos is None or not np.isfinite(pos) else RISK[0] if pos >= HI else RISK[2] if pos < LO else RISK[1]


def verdict_line(pos: dict) -> str:
    """一檔的總結：技術、基本、籌碼哪幾面推薦。"""
    on = [SHORT[k] for k in MAIN if level(pos.get(k)) == "hi"]
    if len(on) == 3:
        return "三面都推薦"
    if on:
        return "、".join(on) + "面推薦"
    lo = [SHORT[k] for k in MAIN if level(pos.get(k)) == "lo"]
    return "沒有一面推薦" + (f"，{'、'.join(lo)}面偏弱" if lo else "")


# ------------------------------------------------------------------------------------------ 理由（帶數字的句子）
def ok(x) -> bool:
    try:
        return x is not None and bool(np.isfinite(float(x)))
    except (TypeError, ValueError):
        return False


def _run(a: np.ndarray) -> int:
    """最後連續同號的天數：正＝連買，負＝連賣。"""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if not len(a) or a[-1] == 0:
        return 0
    s, n = np.sign(a[-1]), 0
    while n < len(a) and np.sign(a[-1 - n]) == s:
        n += 1
    return int(s * n)


def base(B) -> dict:
    """0050 的同期數字：半年報酬、近 60 日年化波動。"""
    r = np.nan_to_num(np.asarray(B.a["BENCH"], float))
    return {"r120": float(np.prod(1 + r[-120:]) - 1), "vol": float(np.std(r[-60:], ddof=1) * np.sqrt(245))}


def facts(B, j: int, b: dict | None = None) -> dict:
    """一檔的底稿數字：研究短評那一套（kosto/note.py），再加上和 0050 的差、法人連買天數、近四季 EPS 年增、大戶持股變化。"""
    from .note import _last, numbers
    b = b or base(B)
    x = numbers(B, j)
    x["rs"] = x["r120"] - b["r120"] if ok(x.get("r120")) else float("nan")
    x["volx"] = x["vol"] / b["vol"] if ok(x.get("vol")) and b["vol"] > 0 else float("nan")
    a = B.a
    for nm, k in (("fi_run", "Q_FI"), ("tr_run", "Q_TR")):
        if k in a:
            x[nm] = _run(np.asarray(a[k][-60:, j], float))
    if "Q_H1000" in a:
        h = np.asarray(a["Q_H1000"][:, j], float)
        now, was = _last(h[-10:]), _last(h[-70:-58]) if len(h) >= 70 else float("nan")
        if ok(now) and ok(was):
            x["big"], x["big_chg"] = now, now - was
    if "Q_PE" in a:
        with np.errstate(divide="ignore", invalid="ignore"):
            pe, c = np.asarray(a["Q_PE"][:, j], float), np.asarray(a["Q_C"][:, j], float)
            e = np.where(pe > 0, c / pe, np.nan)
        now, was = _last(e[-5:]), _last(e[-255:-240]) if len(e) >= 255 else float("nan")
        if ok(now) and ok(was) and was > 0:
            x["eps_g"] = now / was - 1
    h = [v for _, v in x.get("yoy_hist") or []]
    if len(h) >= 2:
        n = 0
        while n < len(h) and h[-1 - n] < 0:
            n += 1
        x["down"] = n
    return x


_p = lambda v, d=0: f"{abs(v):.{d}%}"                                                                     # noqa: E731


def _tech(x, p=None):
    up, dn = [], []
    if ok(x.get("rs")):
        (up if x["rs"] >= 0 else dn).append(f"半年{'比 0050 多漲' if x['rs'] >= 0 else '落後 0050'} {abs(100 * x['rs']):.0f} 個百分點") if abs(x["rs"]) >= .03 else None
    if ok(x.get("high")):
        up.append("創一年新高") if x["high"] >= -.002 else up.append(f"離一年高點 {_p(x['high'], 0 if x['high'] < -.01 else 1)}") if x["high"] >= -.05 else dn.append(f"離一年高點還差 {_p(x['high'])}") if x["high"] <= -.15 else None
    d = [x.get(k) for k in ("d20", "d60", "d240")]
    if all(ok(v) and v > 0 for v in d):
        up.append("站上月線、季線和年線")
    elif ok(d[1]):
        up.append(f"在季線上方 {_p(d[1])}") if d[1] >= .01 else dn.append(f"跌破季線 {_p(d[1])}") if d[1] <= -.01 else None
        if ok(d[2]) and d[2] < 0:
            dn.append("在年線下方")
    return up, dn


def _fund(x, p=None):
    up, dn = [], []
    if ok(x.get("yoy")):
        m = x["ym"] % 100
        if x["yoy"] >= 0:
            up.append(f"{m} 月營收年增 {_p(x['yoy'])}" + (f"，連 {x['streak']} 個月成長" if x.get("streak", 0) >= 3 else ""))
        else:
            dn.append(f"{m} 月營收年減 {_p(x['yoy'])}" + (f"，連 {x['down']} 個月衰退" if x.get("down", 0) >= 2 else ""))
        if ok(x.get("yoy3")):
            if x["yoy3"] >= .05 and x["yoy3"] > x["yoy"] + .1:
                dn.append(f"成長放慢，三個月合計是 +{_p(x['yoy3'])}")
            elif x["yoy3"] >= .05:
                up.append(f"三個月合計年增 {_p(x['yoy3'])}")
    if ok(x.get("eps_g")) and abs(x["eps_g"]) >= .05:
        (up if x["eps_g"] > 0 else dn).append(f"近四季獲利比一年前{'多' if x['eps_g'] > 0 else '少'} {_p(x['eps_g'])}")
    return up, dn


def _chip(x, p=None):
    up, dn = [], []
    for k, r, z in (("fi", "fi_run", "外資"), ("tr", "tr_run", "投信")):
        v, n = x.get(k), x.get(r, 0)
        if ok(v) and abs(v) >= .01:
            tail = f"，連{'買' if n > 0 else '賣'} {abs(n)} 天" if abs(n) >= 3 and (n > 0) == (v > 0) else ""
            (up if v > 0 else dn).append(f"{z} 20 日{'買' if v > 0 else '賣'}超占成交 {_p(v)}{tail}")
    if ok(x.get("mb")) and abs(x["mb"]) >= .05:
        (up if x["mb"] < 0 else dn).append(f"融資 20 天{'減少' if x['mb'] < 0 else '增加'} {_p(x['mb'])}")
    if ok(x.get("big_chg")) and abs(x["big_chg"]) >= .5:
        (up if x["big_chg"] > 0 else dn).append(f"千張大戶持股三個月{'增加' if x['big_chg'] > 0 else '減少'} {abs(x['big_chg']):.1f} 個百分點")
    return up, dn


def _value(x, p=None):
    up, dn, q, e = [], [], x.get("pe_pos"), (p or {}).get("f_ep")
    if ok(x.get("pe")):
        pool = "，在同池偏低" if ok(e) and e >= .7 else "，在同池偏高" if ok(e) and e < .4 else ""
        own = ("是自己兩年來最貴的時候" if q >= .99 else f"比自己兩年來 {_p(q)} 的日子貴" if q > .6 else "是自己兩年來最便宜的時候" if q <= .01 else f"比自己兩年來 {_p(1 - q)} 的日子便宜" if q < .4 else "") if ok(q) else ""
        bad = ok(e) and e < .4 or (not pool and ok(q) and q > .6)
        (dn if bad else up).append(f"本益比 {x['pe']:.1f} 倍{pool}" + ("" if pool or not own else f"，{own}"))
        if pool and own:
            (dn if "貴" in own else up).append(own)
    elif ok(x.get("pb")):
        dn.append("近四季虧損，沒有本益比")
    if ok(x.get("dy")) and x["dy"] >= 1:
        up.append(f"現金殖利率 {x['dy']:.1f}%")
    if ok(x.get("pb")) and not ok(x.get("pe")):
        dn.append(f"股價淨值比 {x['pb']:.1f} 倍")
    return up, dn


def _calm(x, p=None):
    if not ok(x.get("volx")):
        return [], []
    v = (p or {}).get("t_lowvol")
    t = f"波動是 0050 的 {x['volx']:.1f} 倍" + ("，在同池偏低" if ok(v) and v >= .7 else "，在同池偏高" if ok(v) and v < .4 else "")
    return ([t], []) if (v >= .4 if ok(v) else x["volx"] <= 1.5) else ([], [t])


_SAY = {"tech": _tech, "fund": _fund, "chip": _chip, "value": _value, "calm": _calm}
_NONE = {"tech": "漲跌和 0050 差不多", "fund": "營收和獲利沒有明顯變化", "chip": "法人和融資都沒有明顯動作", "value": "沒有估值資料", "calm": "沒有波動資料"}


def say(key: str, x: dict, pos: float | None = None, p: dict | None = None, n: int = 2) -> str:
    """這一面的一句話。推薦先講好的，偏弱先講不好的；普通而兩邊都有，就一好一壞各講一件。p＝{因子: 同池位置 0～1}。"""
    up, dn = _SAY[key](x, p)
    v = level(pos)
    if v == "lo":
        q = dn[:n] + up[:max(0, n - len(dn))]
    elif v == "hi" or not dn:
        q = up[:n] + (dn[:1] if len(up) < n else [])
    else:
        q = up[:1] + dn[:1] if up else dn[:n]
    return "；".join(q[:n]) if q else _NONE[key]


def cautions(x: dict, peers: int = 0, sector: str = "", calm: float | None = None, n: int = 2) -> list[str]:
    """要注意的事，照嚴重程度排；沒有就老實說「沒有明顯的警訊」不等於沒有風險。"""
    q = []
    if ok(x.get("yoy")) and x["yoy"] < 0:
        q.append((3.4, f"{x['ym'] % 100} 月營收比去年同期少 {_p(x['yoy'])}"))
    if peers >= 3 and sector:
        q.append((3.3, f"名單裡有 {peers} 檔{sector}，會一起漲跌"))
    if ok(x.get("d240")) and x["d240"] >= .4:
        q.append((3.2, f"高出年線 {_p(x['d240'])}，回檔通常比較深"))
    if ok(x.get("pe_pos")) and x["pe_pos"] >= .85:
        q.append((3.0, "本益比是自己兩年來最高" if x["pe_pos"] >= .99 else f"本益比高於自己兩年來 {_p(x['pe_pos'])} 的日子"))
    if ok(x.get("r20")) and x["r20"] >= .2:
        q.append((2.8, f"一個月已經漲了 {_p(x['r20'])}"))
    if ok(x.get("yoy")) and ok(x.get("yoy3")) and 0 <= x["yoy"] < x["yoy3"] - .1:
        q.append((2.6, f"營收成長放慢到 {_p(x['yoy'])}"))
    if ok(x.get("fi")) and x["fi"] <= -.05:
        q.append((2.5, f"外資 20 日賣超占成交 {_p(x['fi'])}"))
    if ok(x.get("mb")) and x["mb"] >= .15:
        q.append((2.4, f"融資 20 天增加 {_p(x['mb'])}"))
    if ok(x.get("amt")) and x["amt"] < 1e8:
        q.append((2.3, f"一天只成交 {x['amt'] / 1e8:.1f} 億元，進出要分批"))
    if ok(x.get("volx")) and (calm < LO if ok(calm) else x["volx"] >= 1.6):
        q.append((2.0, f"波動是 0050 的 {x['volx']:.1f} 倍"))
    return [t for _, t in sorted(q, key=lambda r: -r[0])[:n]] or ["沒有明顯的警訊；不代表沒有風險"]


# ------------------------------------------------------------------------------------------ 這一面在歷史上有沒有用
def _tstat(v: np.ndarray, overlap: float) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    n = len(v)
    if n < 12 or v.std(ddof=1) <= 0:
        return {"n": n, "mean": float(v.mean()) if n else None, "t": None, "hit": None, "half": None}
    k = n // 2
    return {"n": n, "mean": float(v.mean()), "t": float(v.mean() / v.std(ddof=1) * np.sqrt(n / max(overlap, 1.0))), "hit": float((v > 0).mean()), "half": [float(v[:k].mean()), float(v[k:].mean())]}


def history(B, h: str, rule: str, size: int) -> dict:
    """同一套規則套回每一個已到期的換股日：每一面「推薦」的那一群，之後 H 日比同池平均多多少；技術、基本、籌碼三面推薦幾面，後來差多少。
    開盤買進到開盤賣出，沒有扣成本。這是整段歷史的描述：門檻和指標事先寫死，沒有拿來挑。t 值照持有期重疊打折。"""
    F, cols = list(B.factors), _cols(B.factors)
    fwd = np.asarray(B.a["FWD"][HKEY[h]], float)
    hi, lo, cnt, base_ = [], [], [], []
    for i in range(fwd.shape[0]):
        m = members(B, rule, size, i)
        y = fwd[i, m] if len(m) else np.zeros(0)
        good = np.isfinite(y)
        if good.sum() < 30:
            continue
        u = _raw(B, i)[m]
        s = _score(_place(u, u), u, cols, F)
        q = 100 * _place(s, s)
        avg = float(y[good].mean())
        base_.append(avg)
        g = lambda mask: float(y[mask & good].mean() - avg) if (mask & good).sum() >= 5 else np.nan        # noqa: E731
        hi.append([g(q[:, n] >= HI) for n in range(len(FACETS))])
        lo.append([g(q[:, n] < LO) for n in range(len(FACETS))])
        c = (q[:, [list(FACETS).index(k) for k in MAIN]] >= HI).sum(1)
        cnt.append([g(c == n) for n in range(4)] + [float((c == n).mean()) for n in range(4)])
    out = {"h": h, "dates": len(base_), "first": str(B.sig_dates[0])[:10], "last": str(B.sig_dates[-1])[:10], "pool": f"{rule}{size}", "facets": {}, "count": []}
    if not base_:
        return out
    H_, L_, C_ = np.array(hi), np.array(lo), np.array(cnt)
    ov = OVERLAP[h]
    for n, k in enumerate(FACETS):
        out["facets"][k] = {"hi": _tstat(H_[:, n], ov), "gap": _tstat(H_[:, n] - L_[:, n], ov)}
    for n in range(4):
        out["count"].append({"k": n, **_tstat(C_[:, n], ov), "share": float(np.nanmean(C_[:, 4 + n]))})
    return out


def proof_word(x: dict | None) -> tuple[str, str]:
    """（短句, 等級）：這一面在歷史上有沒有用。t ≥ 2 才說有效，≤ −2 說相反，其他一律看不出來。"""
    t = ((x or {}).get("hi") or {}).get("t")
    if t is None:
        return "歷史：樣本不足", "na"
    if t >= 2:
        return "歷史：有效", "ok"
    if t <= -2:
        return "歷史：相反", "bad"
    return "歷史：看不出效果", "no"


# ------------------------------------------------------------------------------------------ 給畫面的一整列
def rows(B, lt: dict, rule: str, size: int, sectors=None, names=None) -> list[dict]:
    """名單每一檔：位置、結論、理由、要注意的事、逐指標位置。"""
    tix = {str(t): j for j, t in enumerate(B.tickers)}
    ps = [p for p in lt.get("picks") or [] if str(p["ticker"]) in tix]
    if not ps:
        return []
    js = [tix[str(p["ticker"])] for p in ps]
    return [{**r, "rank": n, "kept": bool(p.get("kept"))} for n, (p, r) in enumerate(zip(ps, stocks(B, js, rule, size, sectors, names)), 1)]


def stocks(B, js: list[int], rule: str, size: int, sectors=None, names=None) -> list[dict]:
    P, pj = positions(B, rule, size, js=js)
    F, b = list(B.factors), base(B)
    fz = dict(zip(F, B.meta.get("factor_zh") or F))
    sec = [str(sectors[j]) if sectors is not None else "" for j in js]
    out = []
    for n, j in enumerate(js):
        x = facts(B, j, b)
        pos = {k: (float(P[n, q]) if np.isfinite(P[n, q]) else None) for q, k in enumerate(FACETS)}
        ind = {k: [(f, fz.get(f, f), float(pj[n, F.index(f)]) if np.isfinite(pj[n, F.index(f)]) else None) for f in fs if f in F] for k, (_, fs) in FACETS.items()}
        p = {f: v for q in ind.values() for f, _, v in q}
        out.append({"t": str(B.tickers[j]), "j": int(j), "name": str(names[j]) if names is not None else "", "sector": sec[n], "pos": pos, "line": verdict_line(pos),
                    "say": {k: say(k, x, pos[k], p) for k in FACETS}, "care": cautions(x, sec.count(sec[n]) if sec[n] else 0, sec[n], pos["calm"]), "x": x, "ind": ind})
    return out


def tally(rs: list[dict]) -> dict:
    """名單整體：每一面有幾檔推薦、三面都推薦幾檔、最集中的產業。"""
    n = {k: sum(level(r["pos"].get(k)) == "hi" for r in rs) for k in FACETS}
    sec: dict[str, int] = {}
    for r in rs:
        if r.get("sector"):
            sec[r["sector"]] = sec.get(r["sector"], 0) + 1
    top = max(sec.items(), key=lambda q: q[1], default=("", 0))
    return {"n": len(rs), "facets": n, "all3": sum(all(level(r["pos"].get(k)) == "hi" for k in MAIN) for r in rs), "top_sector": top[0], "top_n": top[1]}
