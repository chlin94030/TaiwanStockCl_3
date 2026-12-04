"""v3.30 ETF 配息日曆、配息頻率變更、除息前後買進、本金＋配息、年化報酬最佳組合（只做顯示與試算，不進選股模型）。

使用者的問題與這裡的做法：
1. 「配息時間會變（半年配改季配），要掌握確切時間與金額」：用證交所除息紀錄（研究資料包 etf_divs，近 5 年）逐筆列出除息日與每單位金額；
   相鄰兩次除息的間隔分類（≤45 天＝月配、≤135＝季配、≤270＝半年配、其餘＝年配），最近兩個間隔決定「目前頻率」，
   往回找第一個不同的間隔 → 「自 YYYY-MM 起由半年配改為季配」。下一次除息：證交所「除權除息預告表」（TWT48U）已公告就用公告的日期與金額，
   否則用目前頻率推估（一年前同一次＋1 年）。
2. 「剛過除息日是不是不適合買」：除息當天股價扣掉配息，含息報酬不受影響；用歷史資料檢驗「除息後買進」的後續 20／60 日表現（扣 0050 同期），
   看有沒有系統性吃虧或占便宜。差別主要在稅：除息前買＝馬上領到配息（併入所得、單次 ≥2 萬元扣 2.11% 二代健保補充保費）。
3. 「本金＋利息最高」「配息可能來自本金」：配息領現金不再投入時，本金（股價市值）＋累積領到的配息；股價一路往下＝配息吃掉本金，
   之後每單位配息也會跟著變少 → 用「每年每單位配息」看趨勢。
4. 「年化報酬最佳組合」：候選 ETF 的含息日報酬，2～4 檔、每檔 10% 一格、單檔最多 60%，挑訓練期年化最高（或年化÷回撤最高、或 12 個月都有配息）；
   用走勢前推（前 2 年挑、下 1 年驗）檢查樣本外是不是真的比 0050、等權好，避免只是挑到過去最強的。
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

FREQS = ((45, "月配", 12), (135, "季配", 4), (270, "半年配", 2), (10 ** 9, "年配", 1))
PAY_LAG_DAYS = 30                 # 台股 ETF 除息後約 3～4 週發放
NHI_RATE, NHI_MIN = 0.0211, 20_000  # 二代健保補充保費：單次股利 ≥ 2 萬元扣 2.11%


def freq_of(gap_days: float) -> tuple[str, int]:
    for lim, lab, n in FREQS:
        if gap_days <= lim:
            return lab, n
    return "年配", 1


def events(dv: pd.DataFrame, code: str) -> pd.DataFrame:
    """某檔 ETF 的除息紀錄：date, cash（同一天多筆合計）。"""
    if dv is None or not len(dv):
        return pd.DataFrame(columns=["date", "cash"])
    d = dv[dv["ticker"].astype(str) == str(code)]
    if not len(d):
        return pd.DataFrame(columns=["date", "cash"])
    g = d.groupby("date", as_index=False)["cash"].sum().sort_values("date").reset_index(drop=True)
    return g[g["cash"] > 0].reset_index(drop=True)


def cadence(ev: pd.DataFrame, asof, announced: dict | None = None, today=None) -> dict:
    """配息節奏：目前頻率、是否變更（自何時、之前是什麼）、目前的除息月份、最近一次、近幾次金額、近 12 月合計、下一次除息。
    announced＝{"date": Timestamp, "cash": float|None}（證交所預告表；cash＝None 表示「待公告」）。
    asof＝除息資料的日期（近 12 月用）；today＝今天（下一次除息、距今天數用；預設＝asof）。"""
    asof = pd.Timestamp(asof)
    now = max(pd.Timestamp(today), asof) if today is not None else asof
    out = {"n": int(len(ev)), "freq": "無配息紀錄", "per_year": 0, "changed": False, "change_from": "", "change_at": None,
           "suspect": False, "months": [], "last_date": None, "last": np.nan, "recent": [], "ttm": 0.0, "ttm_prev": np.nan,
           "next": None, "next_cash": np.nan, "next_src": "", "days_since": None, "days_to": None, "first": None, "gap_med": np.nan}
    if not len(ev):
        if announced and announced.get("date") is not None:
            out.update({"next": pd.Timestamp(announced["date"]), "next_cash": _f(announced.get("cash")), "next_src": "公告"})
            out["days_to"] = int((out["next"] - now).days)
        return out
    dates = pd.DatetimeIndex(pd.to_datetime(ev["date"]))
    cash = ev["cash"].astype(float).to_numpy()
    out["first"] = dates[0]
    out["last_date"], out["last"] = dates[-1], float(cash[-1])
    out["recent"] = [(d, float(c)) for d, c in zip(dates[-8:], cash[-8:])]
    out["days_since"] = int((now - dates[-1]).days)
    m12 = dates > asof - pd.Timedelta(days=365)
    out["ttm"] = float(cash[m12].sum())
    p12 = (dates > asof - pd.Timedelta(days=730)) & ~m12
    out["ttm_prev"] = float(cash[p12].sum()) if dates[0] <= asof - pd.Timedelta(days=700) else np.nan
    gaps = np.diff(dates.asi8) / 86_400e9 if len(dates) >= 2 else np.array([])
    labs = [freq_of(g) for g in gaps]
    if len(labs):
        cur = labs[-1]
        if len(labs) >= 2 and labs[-2] != cur:              # 最後一個間隔和前一個不同：可能剛變更（或一次性），先標「疑似」
            out["suspect"] = True
        k = len(labs) - 1
        while k >= 0 and labs[k] == cur:
            k -= 1
        regime = gaps[k + 1:]
        out["freq"], out["per_year"] = cur
        out["gap_med"] = float(np.median(regime))
        if k >= 0:
            run = len(labs) - 1 - k                         # 新節奏已經連續幾個間隔
            prev = labs[k]
            if run >= 2:
                out.update({"changed": True, "change_from": prev[0], "change_at": dates[k + 2] if k + 2 < len(dates) else dates[-1]})
            else:
                out["suspect"] = True
                out["change_from"] = prev[0]
    else:
        out["freq"], out["per_year"] = "年配", 1             # 只有一次紀錄：先當年配
        out["gap_med"] = 365.0
    per = max(out["per_year"], 1)
    reg_start = out["change_at"] if out["changed"] else dates[0]
    recent = dates[(dates >= pd.Timestamp(reg_start)) & (dates > dates[-1] - pd.Timedelta(days=370))]
    out["months"] = sorted({int(d.month) for d in recent})
    # ---- 下一次除息：公告 > 一年前同一次＋1 年 > 最近一次＋中位間隔
    nxt, src, ncash = None, "", np.nan
    if announced and announced.get("date") is not None and pd.Timestamp(announced["date"]) >= now - pd.Timedelta(days=1):
        nxt, src, ncash = pd.Timestamp(announced["date"]), "公告", _f(announced.get("cash"))
    else:
        cand = []
        same = dates[(dates >= pd.Timestamp(reg_start))]
        if len(same) >= per:
            cand.append(same[-per] + pd.DateOffset(years=1))
        cand.append(dates[-1] + pd.Timedelta(days=float(out["gap_med"]) if np.isfinite(out["gap_med"]) else 365.0))
        nxt = min(cand)
        step = pd.Timedelta(days=float(out["gap_med"]) if np.isfinite(out["gap_med"]) else 365.0)
        guard = 0
        while nxt < now - pd.Timedelta(days=20) and guard < 24:    # 已經過了很久還沒除息 → 往後推（可能停配或延後）
            nxt += step
            guard += 1
        src = "預估"
        ncash = float(np.mean(cash[-min(per, len(cash)):])) if len(cash) else np.nan
    out["next"], out["next_src"], out["next_cash"] = nxt, src, ncash
    out["days_to"] = int((nxt - now).days) if nxt is not None else None
    return out


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def cadence_text(c: dict) -> str:
    """一句話：目前頻率（變更）＋下一次。"""
    if not c.get("n") and c.get("next") is None:
        return "近 5 年沒有除息紀錄"
    s = c["freq"]
    if c.get("changed"):
        s += f"（{c['change_at']:%Y-%m} 起由{c['change_from']}改為{c['freq']}）"
    elif c.get("suspect") and c.get("change_from"):
        s += f"（最近一次間隔與先前的{c['change_from']}不同，待下一次確認）"
    if c.get("next") is not None:
        when = f"{pd.Timestamp(c['next']):%Y-%m-%d}"
        amt = f"{c['next_cash']:.3f} 元" if np.isfinite(c.get("next_cash", np.nan)) else "金額待公告"
        if c["next_src"] == "公告":
            s += f"；下次除息 {when}（已公告，{amt}）"
        elif (c.get("days_to") or 0) < 0:
            s += f"；預估的除息日 {when} 已過，資料還沒看到這一次（可能延後、停配，或資料尚未更新）"
        else:
            s += f"；下次除息約 {when}（依過去節奏推估，約 {amt}）"
    return s


def buy_hint(c: dict, asof) -> str:
    """現在買進：最快哪一次領到、入帳月份；剛除息的提醒（只是現金流時間，不是吃虧）。"""
    if c.get("next") is None:
        return ""
    asof = pd.Timestamp(asof)
    nxt = pd.Timestamp(c["next"])
    pay = nxt + pd.Timedelta(days=PAY_LAG_DAYS)
    s = f"現在買，{nxt - pd.Timedelta(days=1):%m/%d} 收盤前持有就能參加 {nxt:%m/%d} 那次除息（約 {pay:%Y-%m} 入帳）"
    if c.get("days_since") is not None and c["days_since"] <= 20 and c.get("per_year", 0) <= 2:
        s += f"；剛在 {c['days_since']} 天前除息，{c['freq']}要等約 {max(c['days_to'] or 0, 0)} 天才領下一次——含息總報酬不吃虧，只是現金流晚到"
    elif c.get("days_to") is not None and 0 <= c["days_to"] <= 14:
        s += "；快除息了：除息前買進＝馬上領到配息（要併入所得、單次 ≥2 萬元扣 2.11% 補充保費），在意稅的人可以等除息後再買"
    return s


# ---------------------------------------------------------------------------------------------- 除息前後買進（事件研究）
def ex_study(tr: pd.Series, bench: pd.Series | None, ex_dates, horizons=(20, 60), pre: int = 20) -> dict:
    """每次除息：除息日收盤買進後 h 個交易日的含息報酬（扣 0050 同期）、除息前 pre 日的超額報酬；和「任何一天買進」的平均比較。"""
    s = tr.dropna()
    if len(s) < 80:
        return {"n": 0}
    b = bench.reindex(s.index).ffill() if bench is not None else None
    idx = s.index
    pos = sorted({p for p in (_pos(idx, d) for d in ex_dates) if p is not None})
    v = s.to_numpy()
    bv = b.to_numpy() if b is not None else None

    def ex_ret(a, z):
        r = v[z] / v[a] - 1
        if bv is not None and np.isfinite(bv[a]) and np.isfinite(bv[z]) and bv[a] > 0:
            r -= bv[z] / bv[a] - 1
        return r
    out = {"n": len(pos)}
    for h in horizons:
        xs = [ex_ret(p, p + h) for p in pos if p + h < len(v)]
        base = [ex_ret(a, a + h) for a in range(0, len(v) - h, 5)]
        out[f"post{h}"] = float(np.mean(xs)) if xs else np.nan
        out[f"post{h}_n"] = len(xs)
        out[f"post{h}_t"] = _t(xs)
        out[f"base{h}"] = float(np.mean(base)) if base else np.nan
        out[f"post{h}_hit"] = float(np.mean([x > 0 for x in xs])) if xs else np.nan
    xs = [ex_ret(p - pre, p - 1) for p in pos if p - pre >= 0]
    out["pre"] = float(np.mean(xs)) if xs else np.nan
    out["pre_t"] = _t(xs)
    return out


def _pos(idx: pd.DatetimeIndex, d) -> int | None:
    """除息日在交易日序列中的位置（除息日當天或之後 5 天內的第一個交易日）。"""
    p = int(idx.searchsorted(pd.Timestamp(d)))
    if 0 < p < len(idx) and (idx[p] - pd.Timestamp(d)).days <= 5:
        return p
    return None


def _t(xs) -> float:
    x = np.asarray([a for a in xs if np.isfinite(a)], float)
    if len(x) < 4 or x.std(ddof=1) == 0:
        return np.nan
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))))


def pooled_study(tr: pd.DataFrame, bench: pd.Series | None, dv: pd.DataFrame, codes, horizons=(20, 60)) -> dict:
    """多檔配息 ETF 合在一起的除息後表現（樣本較多）：每次除息一筆。"""
    rows = {f"post{h}": [] for h in horizons}
    rows["pre"] = []
    for c in codes:
        if c not in tr:
            continue
        ev = events(dv, c)
        if len(ev) < 2:
            continue
        s = tr[c].dropna()
        b = bench.reindex(s.index).ffill() if bench is not None else None
        idx, v = s.index, s.to_numpy()
        bv = b.to_numpy() if b is not None else None
        for d in ev["date"]:
            p = _pos(idx, d)
            if p is None or p <= 20:
                continue
            for h in horizons:
                if p + h < len(v):
                    r = v[p + h] / v[p] - 1 - ((bv[p + h] / bv[p] - 1) if bv is not None else 0.0)
                    rows[f"post{h}"].append(r)
            rows["pre"].append(v[p - 1] / v[p - 21] - 1 - ((bv[p - 1] / bv[p - 21] - 1) if bv is not None else 0.0))
    out = {}
    for k, xs in rows.items():
        x = [a for a in xs if np.isfinite(a)]
        out[k] = float(np.mean(x)) if x else np.nan
        out[k + "_n"] = len(x)
        out[k + "_t"] = _t(x)
        out[k + "_hit"] = float(np.mean([a > 0 for a in x])) if x else np.nan
    return out


def study_verdict(st: dict, h: int = 60) -> str:
    n, m, t = st.get(f"post{h}_n", 0), st.get(f"post{h}", np.nan), st.get(f"post{h}_t", np.nan)
    if not n or not np.isfinite(m):
        return "除息紀錄太少，無法判斷。"
    sig = np.isfinite(t) and abs(t) >= 2
    s = f"除息後買進、持有 {h} 個交易日，平均比 0050 {'多' if m >= 0 else '少'} {abs(m) * 100:.1f}%（{n} 次除息"
    s += f"，t={t:.1f}）" if np.isfinite(t) else "）"
    s += ("——統計上有差，可以參考。" if sig else "——統計上看不出差別：剛除息後買不吃虧、也不占便宜。")
    return s + "真正的差別是稅：除息前買＝馬上領息（併入所得、單次 ≥2 萬元扣 2.11% 補充保費）；除息後買＝把領息往後延。"


# ---------------------------------------------------------------------------------------------- 本金＋配息
def principal_track(tr: pd.Series, ev: pd.DataFrame, close_end: float, start, amount: float = 100_000.0) -> pd.DataFrame | None:
    """配息領現金（不再投入）：每天的本金市值（股價 × 單位數）、累積領到的配息、兩者合計。
    股價由含息淨值與除息金額往回推（income.price_path），除息紀錄要涵蓋整段期間。"""
    from .income import price_path
    s = tr.dropna()
    s = s[s.index >= pd.Timestamp(start)]
    if len(s) < 15 or not np.isfinite(_f(close_end)):
        return None
    cash = ev.set_index("date")["cash"] if len(ev) else pd.Series(dtype=float)
    cash.index = pd.DatetimeIndex(cash.index)
    px = price_path(s, cash, float(close_end))
    if px.empty or px.iloc[0] <= 0:
        return None
    units = amount / float(px.iloc[0])
    c = cash.reindex(s.index).fillna(0.0)
    c.iloc[0] = 0.0
    out = pd.DataFrame({"principal": units * px, "dividends": units * c.cumsum()}, index=s.index)
    out["total"] = out["principal"] + out["dividends"]
    out["reinvest"] = amount * s / s.iloc[0]
    return out


def principal_summary(pt: pd.DataFrame, ev: pd.DataFrame, amount: float = 100_000.0) -> dict:
    """本金變化、累積配息、合計、每年每單位配息（看配息會不會跟著本金縮水）。"""
    if pt is None or not len(pt):
        return {}
    yrs = max((pt.index[-1] - pt.index[0]).days / 365.25, 1e-9)
    p0, p1 = float(pt["principal"].iloc[0]), float(pt["principal"].iloc[-1])
    tot = float(pt["total"].iloc[-1])
    e = ev[(ev["date"] > pt.index[0]) & (ev["date"] <= pt.index[-1])] if len(ev) else ev
    by_year = e.groupby(pd.DatetimeIndex(e["date"]).year)["cash"].sum() if len(e) else pd.Series(dtype=float)
    out = {"principal_ret": p1 / p0 - 1, "div": float(pt["dividends"].iloc[-1]), "total": tot, "total_ret": tot / amount - 1,
           "cagr": (tot / amount) ** (1 / yrs) - 1 if yrs >= 0.9 and tot > 0 else np.nan, "years": yrs,
           "reinvest": float(pt["reinvest"].iloc[-1]), "by_year": {int(k): float(v) for k, v in by_year.items()}}
    out["erosion"] = out["principal_ret"] < -0.02
    return out


def principal_verdict(sm: dict) -> str:
    if not sm:
        return ""
    s = (f"本金 {sm['principal_ret'] * 100:+.1f}%、領到配息 {sm['div']:,.0f} 元、合計 {sm['total']:,.0f} 元"
         + (f"（年化 {sm['cagr'] * 100:.1f}%）" if np.isfinite(sm.get("cagr", np.nan)) else ""))
    if sm.get("erosion"):
        s += "——股價往下，配息有一部分是拿本金在發，之後每單位配息也可能變少。"
    else:
        s += "——本金沒有被配息吃掉。"
    return s


def rank_cash_mode(tr: pd.DataFrame, dv: pd.DataFrame, close: dict, codes, start, amount: float = 100_000.0) -> pd.DataFrame:
    """「本金＋利息最高」：同一段時間、同樣 amount、配息領現金不再投入，期末本金＋累積配息由高到低。"""
    rows = []
    for c in codes:
        if c not in tr:
            continue
        s = tr[c].dropna()
        if not len(s) or s.index[0] > pd.Timestamp(start) + pd.Timedelta(days=10):
            continue                                        # 期間內才上市 → 不能直接比
        ev = events(dv, c)
        pt = principal_track(tr[c], ev, close.get(c, np.nan), start, amount)
        sm = principal_summary(pt, ev, amount)
        if sm:
            rows.append({"ticker": c, **{k: v for k, v in sm.items() if k != "by_year"}})
    out = pd.DataFrame(rows)
    return out.sort_values("total", ascending=False).reset_index(drop=True) if len(out) else out


# ---------------------------------------------------------------------------------------------- 最佳組合
def compositions(n: int, steps: int, wmax_steps: int):
    """n 檔、每檔至少 1 格、合計 steps 格、單檔最多 wmax_steps 格的所有分法。"""
    for cut in itertools.combinations(range(1, steps), n - 1):
        parts = np.diff((0,) + cut + (steps,))
        if parts.max() <= wmax_steps:
            yield parts


def _metrics(P: np.ndarray, ppy: float = 252.0) -> tuple[np.ndarray, np.ndarray]:
    """P: T × M 日報酬 → (年化, 最大回撤) 各 M。"""
    lg = np.log1p(np.clip(P, -0.95, None))
    cum = np.cumsum(lg, axis=0)
    cagr = np.expm1(cum[-1] * ppy / len(P))
    peak = np.maximum.accumulate(np.vstack([np.zeros((1, P.shape[1])), cum]), axis=0)[1:]
    mdd = np.expm1((cum - peak).min(axis=0))
    return cagr, mdd


def best_mix(R: pd.DataFrame, cands, objective: str = "cagr", max_n: int = 4, step: float = 0.1, wmax: float = 0.6,
             months: dict | None = None, need_all_months: bool = False, min_n: int = 2) -> dict | None:
    """在 R（日報酬，欄＝代號）的期間內，挑年化最高（objective="cagr"）或年化÷|回撤| 最高（"calmar"）的組合。
    need_all_months=True：組合的除息月份（months＝{代號: 月份清單}）要涵蓋 12 個月（月月有配息）。"""
    cands = [c for c in cands if c in R and R[c].notna().all()]
    if len(cands) < max(min_n, 1):
        return None
    X = R[cands].to_numpy(float)
    steps, wmax_steps = int(round(1 / step)), int(round(wmax / step))
    best = None
    for n in range(min_n, max_n + 1):
        W = np.array(list(compositions(n, steps, wmax_steps)), float) / steps if n > 1 else np.ones((1, 1))
        if not len(W):
            continue
        for combo in itertools.combinations(range(len(cands)), n):
            if need_all_months and months is not None:
                cov = set().union(*[set(months.get(cands[i], [])) for i in combo])
                if len(cov) < 12:
                    continue
            P = X[:, combo] @ W.T
            cagr, mdd = _metrics(P)
            score = cagr if objective == "cagr" else cagr / np.maximum(np.abs(mdd), 0.02)
            k = int(np.argmax(score))
            if best is None or score[k] > best["score"] + 1e-12:
                best = {"score": float(score[k]), "w": {cands[i]: float(W[k, j]) for j, i in enumerate(combo)},
                        "cagr": float(cagr[k]), "mdd": float(mdd[k])}
    return best


def mix_returns(R: pd.DataFrame, w: dict) -> pd.Series:
    cols = [c for c in w if c in R]
    if not cols:
        return pd.Series(dtype=float)
    ww = np.array([w[c] for c in cols], float)
    return pd.Series(R[cols].fillna(0.0).to_numpy(float) @ (ww / ww.sum()), index=R.index)


def walk_forward(R: pd.DataFrame, cands, objective: str = "cagr", train: int = 504, test: int = 252, bench: str = "0050",
                 months: dict | None = None, need_all_months: bool = False, max_n: int = 4) -> dict:
    """走勢前推驗證：每一段先用前 train 天挑組合、再用接下來 test 天驗（不偷看），串起來的樣本外報酬和 0050、候選等權比。"""
    T = len(R)
    ends = list(range(T, train, -test))[::-1]
    segs, oos, eq, bm = [], [], [], []
    for e in ends:
        s0 = e - test
        if s0 - train < 0:
            continue
        tr = R.iloc[s0 - train:s0]
        ok = [c for c in cands if c in tr and tr[c].notna().all()]
        b = best_mix(tr, ok, objective, max_n=max_n, months=months, need_all_months=need_all_months)
        if not b:
            continue
        te = R.iloc[s0:e]
        r = mix_returns(te, b["w"])
        oos.append(r)
        eq.append(te[ok].fillna(0.0).mean(axis=1))
        if bench in te:
            bm.append(te[bench].fillna(0.0))
        c1, m1 = _metrics(r.to_numpy()[:, None])
        segs.append({"train": f"{tr.index[0]:%Y-%m}～{tr.index[-1]:%Y-%m}", "test": f"{te.index[0]:%Y-%m}～{te.index[-1]:%Y-%m}",
                     "w": b["w"], "in_cagr": b["cagr"], "oos_ret": float(np.prod(1 + r.to_numpy()) - 1),
                     "bench_ret": float(np.prod(1 + te[bench].fillna(0).to_numpy()) - 1) if bench in te else np.nan,
                     "eq_ret": float(np.prod(1 + eq[-1].to_numpy()) - 1)})
    out = {"segs": segs}
    for k, xs in (("oos", oos), ("eq", eq), ("bench", bm)):
        if xs:
            s = pd.concat(xs)
            c, m = _metrics(s.to_numpy()[:, None])
            out[k] = {"cagr": float(c[0]), "mdd": float(m[0]), "nav": (1 + s).cumprod()}
    out["beat"] = sum(1 for g in segs if np.isfinite(g["bench_ret"]) and g["oos_ret"] > g["bench_ret"])
    return out


def universe(table: pd.DataFrame, tr: pd.DataFrame, days: int, min_amt: float = 0.5, cap: int = 14,
             must=(), types=("國內股票", "主動式")) -> list:
    """組合候選：國內股票型（含主動式）、成交額 ≥ min_amt 億、在最近 days 個交易日都有資料；必含 must 中有資料的；依成交額取前 cap 檔。"""
    if table is None or not len(table) or tr is None or not len(tr):
        return []
    seg = tr.iloc[-days:]
    have = {c for c in seg.columns if seg[c].notna().all()}
    t = table[table["ticker"].isin(have) & table["type"].isin(types) & (table["成交額"].fillna(0) >= min_amt)]
    t = t[~t["type"].isin(["槓桿反向", "期貨商品", "債券"])]
    out = [c for c in must if c in have]
    for c in t.sort_values("成交額", ascending=False)["ticker"]:
        if c not in out:
            out.append(c)
        if len(out) >= cap:
            break
    return out


# ---------------------------------------------------------------------------------------------- 現金流月曆
def cash_calendar(w: dict, amount: float, dv: pd.DataFrame, close: dict, asof) -> pd.DataFrame:
    """依目前的配息節奏（近 12 個月的除息、頻率變更後的那一段），每個月約入帳多少（列＝代號，欄＝1～12 月入帳月）。"""
    asof = pd.Timestamp(asof)
    rows = {}
    for c, wt in w.items():
        px = _f(close.get(c))
        if not np.isfinite(px) or px <= 0:
            continue
        units = amount * wt / px
        ev = events(dv, c)
        cd = cadence(ev, asof)
        e = ev[ev["date"] > asof - pd.Timedelta(days=365)] if len(ev) else ev
        if cd.get("changed") and cd.get("change_at") is not None:
            e = e[e["date"] >= cd["change_at"]]
            if cd["per_year"] and len(e) < cd["per_year"] and len(e):   # 新節奏還不滿一年：用新節奏的平均金額補滿
                avg = float(e["cash"].mean())
                last = pd.Timestamp(e["date"].iloc[-1])
                extra = [last + pd.Timedelta(days=cd["gap_med"] * (k + 1)) - pd.DateOffset(years=1) for k in range(cd["per_year"] - len(e))]
                e = pd.concat([e, pd.DataFrame({"date": extra, "cash": avg})], ignore_index=True)
        v = np.zeros(12)
        for d, x in zip(pd.DatetimeIndex(e["date"]) if len(e) else [], e["cash"] if len(e) else []):
            pm = (d + pd.Timedelta(days=PAY_LAG_DAYS)).month
            v[pm - 1] += float(x) * units
        rows[c] = v
    return pd.DataFrame(rows, index=range(1, 13)).T if rows else pd.DataFrame()


def nhi_note(cal: pd.DataFrame) -> str:
    """二代健保：單筆股利 ≥ 2 萬元扣 2.11%。"""
    if cal is None or not len(cal):
        return ""
    big = int((cal.to_numpy() >= NHI_MIN).sum())
    return (f"有 {big} 筆單次配息 ≥2 萬元，會被扣 2.11% 二代健保補充保費（每筆約 {cal.to_numpy()[cal.to_numpy() >= NHI_MIN].mean() * NHI_RATE:,.0f} 元）。"
            if big else "每一筆配息都在 2 萬元以下，不會被扣二代健保補充保費。")
