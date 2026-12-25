"""v3.44 放風箏策略（打工型／上班族型／老闆型）：大盤風度、進場條件、出場規則檢查。

規則來源：使用者「台股亂流中的打工型選股」與放風箏盯盤的策略文（小朋友學投資 VIP 策略），這裡只把文字規則寫成固定程式：
* 風度：收盤 ≥ 20MA 且 MACD 柱 > 前一天＝強風；≥ 20MA、柱 ≤ 前一天＝亂流；< 20MA、柱 > 前一天＝陣風；< 20MA、柱 ≤ 前一天＝無風。
* 循環（估算）：近 15 日在 20MA 上方的比例 ≥ 60% 且 20MA 上升＝強風循環；≤ 40% 且 20MA 下降＝無風循環；其餘＝循環交界。
* 櫃買指數不在資料包裡 → 用「上櫃股票等權指數」代理（標示清楚）；上櫃股看櫃買代理、上市股看加權。
進場條件寫成矩陣（screens.py 的「策略」類），出場規則只做檢查與提醒，不是投資建議。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

WIND_COLOR = {"強風": "#2743d3", "亂流": "#ffd21f", "陣風": "#8fa2ff", "無風": "#c9ccd3"}      # v3.49.9 紅綠只留給漲跌；風度用藍（有風）、黃（亂）、灰（沒風）
WIND_TEXT = {"強風": "#fff", "亂流": "#16171b", "陣風": "#16171b", "無風": "#16171b"}


def chip(w: str) -> str:
    return f"<span class='kq-wd' style='background:{WIND_COLOR.get(w, '#e8e9ec')};color:{WIND_TEXT.get(w, '#16171b')}'>{w or '–'}</span>"


CYCLE_COLOR = {"強風循環": "#2743d3", "循環交界": "#8a6400", "無風循環": "#5f636c"}
STRATS = {"w1": "打工強勢日", "w2": "打工日拉回", "o1": "上班族強勢週", "o2": "上班族週趨勢", "b": "老闆型"}
BATCHES = {"強風循環": "3～5 批", "循環交界": "5～10 批", "無風循環": "10～15 批"}


def macd_hist(c: pd.Series) -> pd.Series:
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    dif = e12 - e26
    return dif - dif.ewm(span=9, adjust=False).mean()


def wind_frame(close: pd.Series) -> pd.DataFrame:
    c = pd.Series(close, dtype=float).dropna()
    ma20 = c.rolling(20, min_periods=20).mean()
    osc = macd_hist(c)
    up = c >= ma20
    inc = osc > osc.shift(1)
    wind = np.where(ma20.isna(), "", np.where(up & inc, "強風", np.where(up, "亂流", np.where(inc, "陣風", "無風"))))
    above = up.astype(float).where(ma20.notna()).rolling(15, min_periods=10).mean()
    m20up = ma20 >= ma20.shift(1)
    cyc = np.where(above.isna(), "", np.where((above >= 0.6) & m20up, "強風循環", np.where((above <= 0.4) & ~m20up, "無風循環", "循環交界")))
    return pd.DataFrame({"close": c, "ma20": ma20, "osc": osc, "wind": wind, "cycle": cyc}, index=c.index)


def otc_proxy(B) -> pd.Series | None:
    """上櫃股票等權指數（櫃買指數代理）：每天上櫃股（20 日均量 ≥ 300 張）報酬平均，用還原價。"""
    boards = np.array(B.meta.get("boards") or [])
    if "Q_C" not in B.a or not len(boards):
        return None
    C = np.asarray(B.a["Q_C"], float).copy()
    C[~(C > 0)] = np.nan
    if "Q_RF" in B.a:
        from .ta import adjust_factor
        RF = np.asarray(B.a["Q_RF"], float).copy()
        RF[~(RF > 0)] = np.nan
        C = C * adjust_factor(C, RF)
    m = boards[: C.shape[1]] == "TPEX"
    if m.sum() < 10:
        return None
    V = np.asarray(B.a["Q_V"], float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = C[1:, m] / C[:-1, m] - 1
        vma = pd.DataFrame(V[:, m]).rolling(20, min_periods=5).mean().to_numpy()[:-1]
        r = np.where((np.nan_to_num(vma) >= 300) & (np.abs(r) < 0.11), r, np.nan)
        rr = np.nanmean(r, axis=1)
    idx = 100 * np.cumprod(np.r_[1.0, 1 + np.nan_to_num(rr)])
    return pd.Series(idx, index=pd.DatetimeIndex(B.meta["q_days"]))


def taiex_close(B) -> pd.Series | None:
    days = pd.DatetimeIndex(B.meta.get("q_days", []))
    if "Q_MKT" in B.a and B.meta.get("q_mkt_cols") and "close" in B.meta["q_mkt_cols"]:
        x = np.asarray(B.a["Q_MKT"], float)[:, B.meta["q_mkt_cols"].index("close")]
    elif "Q_TAIEX" in B.a:
        x = np.asarray(B.a["Q_TAIEX"], float).ravel()
    else:
        return None
    return pd.Series(x[: len(days)], index=days[: len(x)]).where(lambda s: s > 0)


def market(B) -> dict:
    """{'twse': wind_frame, 'otc': wind_frame}（有資料的才放）。"""
    out = {}
    tx = taiex_close(B)
    if tx is not None and tx.notna().sum() > 40:
        out["twse"] = wind_frame(tx)
    ox = otc_proxy(B)
    if ox is not None:
        out["otc"] = wind_frame(ox)
    return out


def today_play(otc: dict | None, twse: dict | None) -> list[str]:
    """依風度給今天的打法提醒（規則原文的白話版）。"""
    w = (otc or twse or {}).get("wind", "")
    cy = (otc or twse or {}).get("cycle", "")
    out = []
    if w in ("強風", "陣風"):
        out.append(f"{w}：打工／上班族的強勢股可以照規則進場（打工 10:00 後、上班族 9:30 後），第 3 根以上紅 K 不追。")
    elif w in ("亂流", "無風"):
        out.append(f"{w}：短線持股有賺先落袋，新的打工單先不進場。")
    if cy == "無風循環":
        out.append("無風循環：老闆型暫停加碼、可以先離場；短線只做最強的。")
    elif cy == "循環交界":
        out.append("循環交界：放慢腳步、降低每批金額（老闆型分 5～10 批）。")
    elif cy == "強風循環":
        out.append("強風循環：上班族週趨勢可以找拉回 5 日線的機會；老闆型分 3～5 批。")
    return out


# ------------------------------------------------------------------ 進場條件（[日, 股] 矩陣；screens.conditions 呼叫）
def revenue_yoy_daily(B, days: pd.DatetimeIndex, cols) -> tuple[np.ndarray, np.ndarray]:
    """每天「已公布」的最新月營收年增率與是否創新高（每月 10 日前公布上個月，保守用次月 11 日起才算知道）。"""
    D = len(days)
    tk = np.asarray(B.tickers)[cols]
    yoy = np.full((D, len(tk)), np.nan)
    rec = np.zeros((D, len(tk)), bool)
    if "REV_M" not in B.a or not B.meta.get("rev_ym"):
        return yoy, rec
    rm = np.asarray(B.a["REV_M"], float)[:, cols]
    ym = list(B.meta["rev_ym"])
    known = []
    for k, x in enumerate(ym):
        y, m = divmod(int(x), 100)
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        known.append(pd.Timestamp(ny, nm, 11))
    for k in range(12, len(ym)):
        with np.errstate(invalid="ignore", divide="ignore"):
            g = np.where(rm[k - 12] > 0, rm[k] / rm[k - 12] - 1, np.nan)
            hi = rm[k] >= np.nanmax(rm[:k], axis=0)
        s = int(days.searchsorted(known[k]))
        if s >= D:
            continue
        yoy[s:] = g
        rec[s:] = np.nan_to_num(hi).astype(bool) & np.isfinite(g)
    return yoy, rec


def conditions(a: dict, mk: dict, cols, B) -> dict:
    """a＝techcard.matrix_indicators 的結果（還原價）；mk＝screens.market_inputs（含 kite 需要的大盤風度與成交值排名）。"""
    from .techcard import _gt, _lt, lag
    o, c, v = a["o"], a["c"], a["v"]
    ma5, ma10, ma20, ma60 = a["ma5"], a["ma10"], a["ma20"], a["ma60"]
    D = c.shape[0]
    boards = np.array(B.meta.get("boards") or ["TWSE"] * len(B.tickers))[cols]
    wind_ok = np.where(boards[None, :] == "TPEX", mk["kite_ok_otc"][:, None], mk["kite_ok_twse"][:, None])
    strong_cycle = np.where(boards[None, :] == "TPEX", mk["kite_cyc_otc"][:, None], mk["kite_cyc_twse"][:, None])
    red = np.nan_to_num(c > o).astype(bool)
    redk = np.zeros_like(c)
    run = np.zeros(c.shape[1])
    for i in range(D):
        run = np.where(red[i], run + 1, 0)
        redk[i] = run
    align = _gt(c, ma5) & _gt(ma5, ma10) & _gt(ma10, ma20)
    yoy, rec = revenue_yoy_daily(B, pd.DatetimeIndex(mk["days"]), cols)
    top_amt = mk["kite_amt_top"][:, cols]
    strong = _gt(yoy, 0.30) | top_amt
    with np.errstate(invalid="ignore", divide="ignore"):
        r1 = c / lag(c) - 1
        r20 = c / lag(c, 20) - 1
        vma20 = pd.DataFrame(v).shift(1).rolling(20, min_periods=10).mean().to_numpy()
        hi20 = pd.DataFrame(a["h"]).rolling(20, min_periods=15).max().to_numpy()
        lo20 = pd.DataFrame(a["l"]).rolling(20, min_periods=15).min().to_numpy()
    out = {}
    out["k_w1"] = wind_ok & align & (redk >= 1) & (redk <= 2) & strong
    was_align = (pd.DataFrame(align.astype(float)).shift(1).rolling(5, min_periods=1).max().to_numpy() > 0)
    out["k_w2"] = wind_ok & was_align & _gt(r20, 0.10) & ~_gt(a["l"], ma5 * 1.01) & ~_lt(c, ma5 * 0.98) & _lt(r1, 0)
    near5 = ~_gt(np.abs(c / ma5 - 1), 0.015)
    # 週 MACD 柱 > 0：用日資料近似（12／26／9 週 ≈ 60／130／45 日的指數均線）
    e12 = pd.DataFrame(c).ewm(span=60, adjust=False).mean().to_numpy()    # 12 週 ≈ 60 日
    e26 = pd.DataFrame(c).ewm(span=130, adjust=False).mean().to_numpy()   # 26 週 ≈ 130 日
    dif = e12 - e26
    whist = dif - pd.DataFrame(dif).ewm(span=45, adjust=False).mean().to_numpy()
    out["k_o2"] = strong_cycle & _gt(ma20, lag(ma20, 5)) & _gt(c, ma20) & _gt(whist, 0) & _lt(r20, 0.15) & (near5 | _lt(r1, -0.02))
    lo_ma, hi_ma = np.fmin(ma20, ma60), np.fmax(ma20, ma60)
    between = ~_lt(c, lo_ma) & ~_gt(c, hi_ma) & np.isfinite(ma60)
    quiet = _lt(v, 0.6 * vma20) | _lt(hi20 / lo20 - 1, 0.10) | _lt(r1, -0.05)
    out["k_b"] = _gt(yoy, 0.30) & between & quiet & (_lt(c, o) | _lt(r1, 0))
    out["_yoy"], out["_rec"], out["_redk"] = yoy, rec, redk
    return out


def market_arrays(B, days) -> dict:
    """screens.market_inputs 用：每天大盤（加權、櫃買代理）是否強風／陣風、是否強風循環；成交值前 100 名。"""
    D = len(days)
    out = {"kite_ok_twse": np.zeros(D, bool), "kite_ok_otc": np.zeros(D, bool),
           "kite_cyc_twse": np.zeros(D, bool), "kite_cyc_otc": np.zeros(D, bool), "days": list(days)}
    mk = market(B)
    for key, sfx in (("twse", "twse"), ("otc", "otc")):
        f = mk.get(key)
        if f is None:
            continue
        f = f.reindex(pd.DatetimeIndex(days))
        out[f"kite_ok_{sfx}"] = f["wind"].isin(["強風", "陣風"]).to_numpy()
        out[f"kite_cyc_{sfx}"] = (f["cycle"] == "強風循環").to_numpy()
    if "otc" not in mk:                                         # 沒有上櫃資料 → 上櫃股也看加權
        out["kite_ok_otc"], out["kite_cyc_otc"] = out["kite_ok_twse"], out["kite_cyc_twse"]
    C = np.asarray(B.a["Q_C"], float)
    V = np.asarray(B.a["Q_V"], float)
    amt = np.where(C > 0, C * V, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rk = pd.DataFrame(amt).rank(axis=1, ascending=False, method="first").to_numpy()
    out["kite_amt_top"] = np.nan_to_num(rk, nan=1e9) <= 100
    return out


# ------------------------------------------------------------------ 出場規則檢查（持股）
def _ma(c: pd.Series, n: int) -> float:
    return float(c.tail(n).mean()) if len(c) >= n else np.nan


def exit_check(df: pd.DataFrame, buy_date, price: float, strategy: str, wind: dict | None = None) -> dict:
    """df＝個股日 K（原始價，含 open/close）。回傳 {'pl', 'days', 'rows': [(規則, 觸發?, 說明)], 'advice', 'level'}。"""
    d = df[df.index >= pd.Timestamp(buy_date)]
    if df.empty or not price or price <= 0:
        return {}
    c = df["close"].astype(float)
    last = float(c.iloc[-1])
    pl = last / float(price) - 1
    days = max(0, len(d) - 1)                                    # 買進日之後的交易日數
    ma5, ma10, ma20, ma60 = _ma(c, 5), _ma(c, 10), _ma(c, 20), _ma(c, 60)
    rows = []

    def add(name, hit, note=""):
        rows.append((name, bool(hit), note))
    big = pl >= 0.10
    if strategy in ("w1", "w2", "o1"):
        lim, band = (3, 0.02) if strategy != "o1" else (4, 0.03)
        if strategy == "w2":
            add("3 天內沒發動（還在 ±2% 內）", days >= 3 and abs(pl) <= 0.02, f"已過 {days} 個交易日")
            add("跌破 5 日線走人", last < ma5, f"5 日線 {ma5:.2f}")
        else:
            add(f"{lim} 個交易日內損益在 ±{band:.0%} 內 → 賣", days >= lim and abs(pl) <= band, f"已過 {days} 個交易日")
            if strategy == "w1":
                add("虧損 ≥ 7% → 考慮走人", pl <= -0.07)
            else:
                add("收盤跌破 5 日線", last < ma5, f"5 日線 {ma5:.2f}")
        add("有賺就賣（短線不戀棧）", pl > 0 and not big, f"目前 {pl:+.1%}")
        if big:
            add("獲利 ≥ 10%：改看收盤跌破 5 日／10 日線", last < ma5 or last < ma10, f"5 日 {ma5:.2f}、10 日 {ma10:.2f}")
    elif strategy == "o2":
        wk = c.resample("W-FRI").last().dropna()
        from .sessions import period_end
        confirmed = period_end(c.index[-1])
        lower_week = confirmed and len(wk) >= 2 and wk.iloc[-1] < wk.iloc[-2]
        if not big:
            add("週五收盤低於上週五", lower_week, "每週最後一個交易日判斷")
            add("跌破 10 日線", last < ma10, f"10 日線 {ma10:.2f}")
            add("有賺就賣", pl > 0, f"目前 {pl:+.1%}")
        else:
            h = macd_hist(wk) if len(wk) > 30 else pd.Series(dtype=float)
            add("週 MACD 柱往下（週五）", confirmed and len(h) >= 2 and h.iloc[-1] < h.iloc[-2])
            add("跌破 5 日／10 日線", last < ma5 or last < ma10, f"5 日 {ma5:.2f}、10 日 {ma10:.2f}")
    elif strategy == "b":
        from .sessions import period_end
        mo = c.resample("ME").last().dropna()
        mh = macd_hist(mo) if len(mo) > 12 else pd.Series(dtype=float)
        add("停損：跌破季線（60 日線）", last < ma60, f"季線 {ma60:.2f}")
        add("停損：月 MACD 紅柱縮短（月底看）", period_end(c.index[-1], "month") and len(mh) >= 2 and mh.iloc[-1] > 0 and mh.iloc[-1] < mh.iloc[-2], "資料約兩年，月線 MACD 僅供參考")
        add("停利：跌破 10 日線或月線", last < ma10 or last < ma20, f"10 日 {ma10:.2f}、月線 {ma20:.2f}")
        add("可加碼區：成本 −5%～−15%（已上漲不加碼）", -0.15 <= pl <= -0.05, f"目前 {pl:+.1%}")
    w = (wind or {}).get("wind", "")
    cy = (wind or {}).get("cycle", "")
    if strategy in ("w1", "w2", "o1", "o2") and w in ("亂流", "無風") and pl > 0:
        add(f"風度{w}：短線有賺先落袋", True)
    if strategy == "b" and cy == "無風循環":
        add("無風循環：暫停加碼、可先離場", True)
    hits = [r for r in rows if r[1]]
    stop = [r for r in hits if any(k in r[0] for k in ("停損", "走人", "跌破", "沒發動", "±", "低於", "離場", "往下"))]
    take = [r for r in hits if any(k in r[0] for k in ("有賺", "落袋", "停利"))]
    add_ = [r for r in hits if "加碼" in r[0] and "暫停" not in r[0]]
    if stop:
        advice, level = "出場訊號：" + stop[0][0], "dn"
    elif take:
        advice, level = "可以獲利了結：" + take[0][0], "warn"
    elif add_:
        advice, level = "在可加碼區（分批：" + BATCHES.get(cy, "依循環") + "）", "up"
    else:
        advice, level = "續抱：還沒碰到出場條件", "flat"
    return {"pl": pl, "days": days, "last": last, "rows": rows, "advice": advice, "level": level,
            "ma": {"ma5": ma5, "ma10": ma10, "ma20": ma20, "ma60": ma60}}
