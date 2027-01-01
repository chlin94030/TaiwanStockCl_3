"""五個面向：技術面、基本面、籌碼面、估值、穩定度（v3.52.0；v3.53.0 依 RC18 與另一份審查改寫）。

先看「模型真的加了幾分」，再看「在同池排哪裡」，兩件事分開寫：
· 貢獻  每個因子（同池百分位 − 50%）× 係數 × 100，照面向相加；六塊（五個面向＋公司規模）合計就是模型分數。這是排名的真正原因。
· 位置  這一面的幾個指標取平均、再在同一個母池裡排一次，0～100。只描述現況：指標比模型用的多，可能和貢獻方向相反，相反時畫面會寫出來。
位置的分段事先寫死（docs/v3.52.0_protocol.md 第 2 節，2026-12-28），沒有照績效調過：前 30%、中段、後 40%。3.52.0 叫「推薦／普通／偏弱」，兩位審查者都指出
會被當成買進指示，3.53.0 改成中性的名次詞。模型係數是 0 的面向只當參考，不列為排名理由。
面向只負責說明。名單、名次、權重仍然只由模型決定，這個檔案不改任何一個。
有沒有用另外量：history() 把同一套規則套回每一個換股日；confirm() 對三個期間 27 個比較一起檢定並做 Holm 校正，沒過就只列數字，不下結論。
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
WORDS = {"value": ("便宜", "中段", "偏貴"), "calm": ("平穩", "中段", "波動大")}
SIZE_ZH = "公司規模"
BLOCKS = (*FACETS, "size")                                               # 分數的六塊；合計＝模型分數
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
    w = WORDS.get(key, ("前 30%", "中段", "後 40%"))
    return w[0] if pos >= HI else w[2] if pos < LO else w[1]


def level(pos: float | None) -> str:
    """畫面用的等級：hi／md／lo／na。"""
    return "na" if pos is None or not np.isfinite(pos) else "hi" if pos >= HI else "lo" if pos < LO else "md"


def risk_word(pos: float | None) -> str:
    """風險的說法：越平穩風險越低。"""
    return "不明" if pos is None or not np.isfinite(pos) else RISK[0] if pos >= HI else RISK[2] if pos < LO else RISK[1]


def verdict_line(pos: dict, on=MAIN) -> str:
    """一檔的位置總結。on＝要看哪幾面（預設技術、基本、籌碼；模型沒有給係數的面向由呼叫端拿掉）。只講名次，不講該不該買。"""
    on = tuple(on)
    up = [SHORT[k] for k in on if level(pos.get(k)) == "hi"]
    if len(up) == len(on) and len(on) > 1:
        return f"{'、'.join(up)}都在前 30%"
    if up:
        return f"{'、'.join(up)}在前 30%"
    lo = [SHORT[k] for k in on if level(pos.get(k)) == "lo"]
    return "沒有一面在前 30%" + (f"，{'、'.join(lo)}在後 40%" if lo else "")


# ------------------------------------------------------------------------------------------ 模型真的加了幾分
def points(detail: list[dict] | None) -> dict:
    """{六塊: 貢獻（分）, total: 合計}。detail＝frontpage.explain() 的逐因子底帳；合計等於模型分數 × 100。"""
    out = {k: 0.0 for k in BLOCKS}
    for d in detail or []:
        k = facet_of(d["factor"])
        out[k if k in out else "size"] = out.get(k, 0.0) + 100 * float(d["contrib"])
    out["total"] = sum(out[k] for k in BLOCKS)
    c = max(1.0, sum(abs(float(d.get("coef") or 0.0)) for d in detail or []))     # v3.56.0 滿分 100：同池平均＝50。模型係數合計 1，所以就是「每一項贏過同池多少」照重要性平均；缺值的那一項算 50。
    out["k"], out["s100"] = 1 / c, 50 + out["total"] / c                         # 每一檔都用同一把尺（不照缺幾項放大），名次才不會變
    return out


def pool_scores(B, weights: dict, rule: str, size: int) -> dict:
    """同池每一檔現在的分數（滿分 100）：{代號: 分數}。算法和名單上的總分相同（frontpage.explain → points）。"""
    from .optimize import pool_view
    F, rl = list(B.factors), list(B.meta["rules"])
    rk = np.asarray(B.a["RANKS"][rl.index(rule)][-1:])
    v = pool_view(np.asarray(B.a["U"][-1:]), (rk >= 1) & (rk <= size), np.asarray(B.a["TRADE"][-1:], bool))
    w = np.array([float((weights or {}).get(f, 0.0)) for f in F])
    c = max(1.0, float(np.abs(w).sum()))
    s = 50 + 100 * (np.asarray(v.Z[0]) @ w) / c
    return {str(B.tickers[int(j)]): float(x) for j, x in zip(v.members[0], s)}


def scored(share_: dict | None) -> list[str]:
    """模型真的有給係數的面向（依占分數多少排）。其餘只當參考。"""
    s = share_ or {}
    return sorted((k for k in FACETS if s.get(k, 0) > 1e-6), key=lambda k: -s[k])


def pool_word(rule: str) -> str:
    """法人資料有沒有參與選池：KOSTO 與法人買超池有用到，市值與成交金額池沒有。"""
    return {"KOSTO": "選池含法人", "INST2Y": "選池用法人買超", "BLEND": "選池含法人", "MCAP": "市值選池", "ADV": "成交金額選池"}.get(rule, "選池可能用到")


def conflict(key: str, pos: float | None, pt: float) -> str:
    """位置和貢獻方向相反時要講出來（RC18 第 8.1 節）：指標比模型用的多，兩者本來就可能不同。"""
    if pos is None or not np.isfinite(pos):
        return ""
    if pos >= HI and pt < -.05:
        return "位置在前 30%，但模型看的那幾項反而扣分"
    if pos < LO and pt > .05:
        return "位置在後 40%，但模型看的那幾項有加分"
    return ""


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
    """這一面的一句話。前 30% 先講好的，後 40% 先講不好的；中段而兩邊都有，就一好一壞各講一件。p＝{因子: 同池位置 0～1}。"""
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
    """同一套規則套回每一個已到期的換股日：每一面在同池前 30% 的那一群，之後 H 日比同池平均多多少；技術、基本、籌碼有幾面在前 30%，後來差多少。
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
    out["raw"] = {**{k: H_[:, n].tolist() for n, k in enumerate(FACETS)}, **{f"n{n}": C_[:, n].tolist() for n in range(4)}}
    for n, k in enumerate(FACETS):
        out["facets"][k] = {"hi": _tstat(H_[:, n], ov), "gap": _tstat(H_[:, n] - L_[:, n], ov)}
    for n in range(4):
        out["count"].append({"k": n, **_tstat(C_[:, n], ov), "share": float(np.nanmean(C_[:, 4 + n]))})
    return out


def confirm(hist: dict[str, dict]) -> dict:
    """三個期間、五個面向＋四種「幾面在前 30%」＝27 個比較，一起檢定（RC18 第 8.1 節、另一份審查第 4 節第 2 點）。
    每一個先用 stats.mean_test（容許持有期重疊），再對整組做 Holm 校正；校正後 p < 0.05 才算「站得住」，其他一律只列方向與區間。
    期間不到三個就不校正、也不下結論。"""
    from .stats import holm, mean_test
    nm = [(h, k) for h, x in hist.items() if (x or {}).get("raw") for k in (*FACETS, *(f"n{q}" for q in range(4)))]
    t = [mean_test(hist[h]["raw"][k], OVERLAP[h]) for h, k in nm]
    full = len({h for h, _ in nm}) == 3
    adj = holm([x["p"] for x in t]) if full else [None] * len(t)
    return {"n": len(nm), "full": full, "rows": {k: {**x, "holm": a, "ok": bool(full and a < .05)} for k, x, a in zip(nm, t, adj)}}


def pack(hist: dict[str, dict]) -> dict:
    """存進研究結果的版本（鍵是字串，原始序列不存）。"""
    c = confirm(hist)
    return {"n": c["n"], "full": c["full"], "h": {h: {k: v for k, v in (x or {}).items() if k != "raw"} for h, x in hist.items()},
            "rows": {f"{h}|{k}": v for (h, k), v in c["rows"].items()}}


def proof_word(x: dict | None) -> tuple[str, str]:
    """（短句, 等級）：這一面以前在前 30% 的那一群，後來比同池多或少多少。只有通過 27 項一起校正的才加註，其餘只列數字。"""
    if not x or x.get("mean") is None:
        return "過去：樣本不足", "na"
    f = lambda v: f"{100 * v:+.2f}".replace("-", "−")                                                      # noqa: E731
    s = f"過去比同池 {f(x['mean'])}" + (f"（{f(x['lo'])}～{f(x['hi'])}）" if x.get("lo") is not None else "")
    return (s + "，校正後仍成立", "ok" if x["mean"] > 0 else "bad") if x.get("ok") else (s, "no")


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
    """名單整體：每一面有幾檔在同池前 30%、三面都在的有幾檔、最集中的產業。"""
    n = {k: sum(level(r["pos"].get(k)) == "hi" for r in rs) for k in FACETS}
    sec: dict[str, int] = {}
    for r in rs:
        if r.get("sector"):
            sec[r["sector"]] = sec.get(r["sector"], 0) + 1
    top = max(sec.items(), key=lambda q: q[1], default=("", 0))
    return {"n": len(rs), "facets": n, "all3": sum(all(level(r["pos"].get(k)) == "hi" for k in MAIN) for r in rs), "top_sector": top[0], "top_n": top[1]}
