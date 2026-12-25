"""v3.42 技術面總結卡：標籤（綜合偏多／偏空、均線排列、KD、MACD）、指標小卡、60 日區間、反轉訊號、KD／MACD 交叉，
以及「這些技術訊號有沒有用」的全市場回測（近 2 年、隔天開盤買、扣掉同期全市場平均）。

只供參考、不在選股模型裡（主模型不變）。條件判斷用同一組函式，單一個股（1 維）與全市場矩陣（[日, 股]）都適用，
畫面上的訊號與回測統計用的是完全相同的定義。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BOTTOM = {"b_kd": "KD 低檔黃金交叉", "b_macd": "MACD 綠柱連續縮小", "b_ma20": "站回月線", "b_rsi": "RSI 超賣回升",
          "b_div": "底背離（價破底、DIF 沒破）", "b_tail": "長下影線"}
TOP = {"t_kd": "KD 高檔死亡交叉", "t_macd": "MACD 紅柱連續縮小", "t_ma20": "跌破月線", "t_rsi": "RSI 超買回落",
       "t_div": "頂背離（價創高、DIF 沒創高）", "t_tail": "長上影線"}
STAT_SIGNALS = {"bottom2": "底部反轉（≥2 條件）", "top2": "頭部反轉（≥2 條件）", "kd_gold_low": "KD 低檔黃金交叉",
                "kd_dead_high": "KD 高檔死亡交叉", "macd_gold": "MACD 黃金交叉", "macd_dead": "MACD 死亡交叉",
                "bull_new": "剛轉多頭排列", "bear_new": "剛轉空頭排列"}
PATTERNS = {"p_3red": ("紅三兵", True), "p_3black": ("黑三兵", False), "p_engulf_up": ("長紅吞噬", True),
            "p_engulf_dn": ("長黑吞噬", False), "p_mstar": ("晨星", True), "p_estar": ("夜星", False),
            "p_island_bot": ("孤島晨星", True), "p_island_top": ("孤島夜星", False),
            "p_low_red": ("低檔長紅", True), "p_high_black": ("高檔長黑", False), "p_hammer": ("低檔槌子", True),
            "p_hanging": ("高檔吊人", False), "p_1s2y": ("一星二陽", True), "p_1s2n": ("一星二陰", False)}
STAT_SIGNALS.update({k: v[0] for k, v in PATTERNS.items()})
STAT_SIGNALS.update({"power_up": "趨勢 K 空翻多", "power_dn": "趨勢 K 多翻空"})
BULLISH = ("bottom2", "kd_gold_low", "macd_gold", "bull_new", "power_up") + tuple(k for k, v in PATTERNS.items() if v[1])
POWER_FAST, POWER_SLOW = 5, 40                     # v3.44 趨勢 K 線：5MA（短期、約一週）vs 40MA（中期、約兩個月），簡單移動平均
POWER_STATE = {"flip_up": ("空翻多", "up"), "flip_dn": ("多翻空", "dn"), "bull_up": ("多方轉強", "up"), "bull_dn": ("多方轉弱", "warn"),
               "bear_dn": ("空方轉強", "dn"), "bear_up": ("空方轉弱", "warn")}
TREND_LEVEL = {1: "短線大跌", 2: "弱勢", 3: "趨勢不明", 4: "強勢", 5: "短線大漲"}
HORIZONS = (5, 20)
MIN_LOTS = 300            # 回測股票池：20 日均量 ≥ 300 張（太冷門的股票訊號雜訊大、也不好買）


# ------------------------------------------------------------------ 共用小工具（1 維或 [日, 股] 都可）
def lag(x: np.ndarray, k: int = 1) -> np.ndarray:
    x = np.asarray(x, float)
    out = np.full_like(x, np.nan)
    if k < len(x):
        out[k:] = x[:-k] if k > 0 else x
    return out


def _gt(a, b):
    with np.errstate(invalid="ignore"):
        return np.greater(a, b) & np.isfinite(a) & np.isfinite(b)


def _lt(a, b):
    with np.errstate(invalid="ignore"):
        return np.less(a, b) & np.isfinite(a) & np.isfinite(b)


def _anylag(x: np.ndarray, n: int) -> np.ndarray:
    """最近 n 天（含今天）任一天為真。"""
    out = np.asarray(x, bool).copy()
    for k in range(1, n):
        lx = np.zeros_like(out)
        lx[k:] = out[:-k] if k < len(out) else lx[k:]
        out |= lx
    return out


def _lagb(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, bool)
    out = np.zeros_like(x)
    out[1:] = x[:-1]
    return out


def _roll(x: np.ndarray, n: int, fn: str, shift: int = 0) -> np.ndarray:
    df = pd.DataFrame(np.asarray(x, float).reshape(len(x), -1))
    r = getattr(df.rolling(n, min_periods=max(2, n // 2)), fn)()
    if shift:
        r = r.shift(shift)
    out = r.to_numpy()
    return out.reshape(np.shape(x))


# ------------------------------------------------------------------ 指標（矩陣版，公式與 kosto.ta 相同）
def matrix_indicators(O, H, L, C, V) -> dict:
    """全市場 [日, 股] 指標：ma5/10/20/60、KD(9,3,3)、MACD(12,26,9)、RSI(14)、20 日均量。缺值保持 NaN。"""
    C = np.asarray(C, float)
    dfc = pd.DataFrame(C)
    out = {"o": np.asarray(O, float), "h": np.asarray(H, float), "l": np.asarray(L, float), "c": C, "v": np.asarray(V, float)}
    for n in (5, 10, 20, 60):
        out[f"ma{n}"] = dfc.rolling(n, min_periods=n).mean().to_numpy()
    lo = pd.DataFrame(out["l"]).rolling(9, min_periods=1).min().to_numpy()
    hi = pd.DataFrame(out["h"]).rolling(9, min_periods=1).max().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        rsv = (C - lo) / np.where(hi - lo == 0, np.nan, hi - lo) * 100
    rsv = np.where(np.isfinite(rsv), rsv, np.where(np.isfinite(C), 50.0, np.nan))
    k = np.full_like(C, np.nan)
    d = np.full_like(C, np.nan)
    kp = np.full(C.shape[1], 50.0)
    dp = np.full(C.shape[1], 50.0)
    for i in range(C.shape[0]):
        r = rsv[i]
        m = np.isfinite(r)
        kp = np.where(m, kp * 2 / 3 + np.where(m, r, 0) / 3, kp)
        dp = np.where(m, dp * 2 / 3 + kp / 3, dp)
        k[i] = np.where(m, kp, np.nan)
        d[i] = np.where(m, dp, np.nan)
    out["k"], out["d"] = k, d
    e12 = dfc.ewm(span=12, adjust=False).mean().to_numpy()
    e26 = dfc.ewm(span=26, adjust=False).mean().to_numpy()
    dif = e12 - e26
    dem = pd.DataFrame(dif).ewm(span=9, adjust=False).mean().to_numpy()
    out["dif"], out["dem"], out["osc"] = dif, dem, dif - dem
    dd = dfc.diff()
    up = dd.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-dd.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    out["rsi"] = (100 - 100 / (1 + up / dn.replace(0, np.nan))).to_numpy()
    out["vma20"] = pd.DataFrame(out["v"]).rolling(20, min_periods=5).mean().to_numpy()
    out["ma40"] = dfc.rolling(POWER_SLOW, min_periods=POWER_SLOW).mean().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["power"] = 100 * (out["ma5"] - out["ma40"]) / out["ma40"]
    for key in ("ma5", "ma10", "ma20", "ma40", "ma60", "k", "d", "dif", "dem", "osc", "rsi", "power"):
        out[key] = np.where(np.isfinite(C), out[key], np.nan)
    return out


def frame_arrays(ind: pd.DataFrame) -> dict:
    """單一個股的 ta.indicators 結果 → 與矩陣版相同鍵名的 1 維陣列。"""
    g = lambda c: ind[c].to_numpy(float) if c in ind else np.full(len(ind), np.nan)    # noqa: E731
    return {"o": g("open"), "h": g("high"), "l": g("low"), "c": g("close"), "v": g("volume"),
            "ma5": g("ma5"), "ma10": g("ma10"), "ma20": g("ma20"), "ma60": g("ma60"), "k": g("k"), "d": g("d"),
            "dif": g("dif"), "dem": g("dem"), "osc": g("osc"), "rsi": g("rsi"), "vma20": g("vma20"), "power": g("power"),
            "ma40": g("ma40")}


def power_series(close: pd.Series) -> pd.Series:
    """多空力道（趨勢 K 線）＝100 ×（5MA − 40MA）÷ 40MA：短期均線比中期均線高（紅柱）或低（綠柱）幾 %。"""
    m5 = close.rolling(POWER_FAST, min_periods=POWER_FAST).mean()
    m40 = close.rolling(POWER_SLOW, min_periods=POWER_SLOW).mean()
    return 100 * (m5 - m40) / m40


def power_state(p: np.ndarray) -> str:
    """六種狀態：顏色看方向、柱子長短看力道。空翻多／多翻空＝今天換顏色；多方／空方轉強＝柱子比昨天長；轉弱＝比昨天短。"""
    p = np.asarray(p, float)
    if len(p) < 2 or not np.isfinite(p[-1]) or not np.isfinite(p[-2]):
        return ""
    a, b = p[-1], p[-2]
    if a > 0 >= b:
        return "flip_up"
    if a < 0 <= b:
        return "flip_dn"
    if a >= 0:
        return "bull_up" if a > b else "bull_dn"
    return "bear_dn" if a < b else "bear_up"


def trend_level(p: float) -> int:
    """1～5 格的趨勢強弱（多空力道）：≤−10 短線大跌、−10～−3 弱勢、±3 內不明、3～10 強勢、≥10 短線大漲。"""
    if p is None or not np.isfinite(p):
        return 3
    return 1 if p <= -10 else 2 if p <= -3 else 3 if p < 3 else 4 if p < 10 else 5


# ------------------------------------------------------------------ 條件（同一套定義）
def conditions(a: dict) -> dict:
    o, h, l, c = a["o"], a["h"], a["l"], a["c"]
    k, d, osc, dif, dem, rsi, ma20 = a["k"], a["d"], a["osc"], a["dif"], a["dem"], a["rsi"], a["ma20"]
    lk, ld, lc = lag(k), lag(d), lag(c)
    kd_up = _gt(k, d) & ~_gt(lk, ld) & np.isfinite(lk) & np.isfinite(ld)
    kd_dn = _lt(k, d) & ~_lt(lk, ld) & np.isfinite(lk) & np.isfinite(ld)
    macd_up = _gt(dif, dem) & ~_gt(lag(dif), lag(dem)) & np.isfinite(lag(dif))
    macd_dn = _lt(dif, dem) & ~_lt(lag(dif), lag(dem)) & np.isfinite(lag(dif))
    out = {"kd_up": kd_up, "kd_dn": kd_dn, "macd_up": macd_up, "macd_dn": macd_dn}
    out["kd_gold_low"] = kd_up & _lt(lk, 30)
    out["kd_dead_high"] = kd_dn & _gt(lk, 70)
    out["macd_gold"], out["macd_dead"] = macd_up, macd_dn
    lo1, lo2 = lag(osc), lag(osc, 2)
    out["b_kd"] = _anylag(out["kd_gold_low"], 3)
    out["t_kd"] = _anylag(out["kd_dead_high"], 3)
    out["b_macd"] = _lt(osc, 0) & _gt(osc, lo1) & _gt(lo1, lo2)
    out["t_macd"] = _gt(osc, 0) & _lt(osc, lo1) & _lt(lo1, lo2)
    out["b_ma20"] = _anylag(_gt(c, ma20) & ~_gt(lc, lag(ma20)) & np.isfinite(lag(ma20)), 2)
    out["t_ma20"] = _anylag(_lt(c, ma20) & ~_lt(lc, lag(ma20)) & np.isfinite(lag(ma20)), 2)
    rmin = _roll(lag(rsi), 5, "min")
    rmax = _roll(lag(rsi), 5, "max")
    out["b_rsi"] = _lt(rmin, 30) & _gt(rsi, lag(rsi))
    out["t_rsi"] = _gt(rmax, 70) & _lt(rsi, lag(rsi))
    low20, low_prev = _roll(l, 20, "min"), _roll(l, 20, "min", shift=20)
    dmin20, dmin_prev = _roll(dif, 20, "min"), _roll(dif, 20, "min", shift=20)
    out["b_div"] = _lt(low20, low_prev) & _gt(dmin20, dmin_prev) & _gt(c, low20)
    hi20, hi_prev = _roll(h, 20, "max"), _roll(h, 20, "max", shift=20)
    dmax20, dmax_prev = _roll(dif, 20, "max"), _roll(dif, 20, "max", shift=20)
    out["t_div"] = _gt(hi20, hi_prev) & _lt(dmax20, dmax_prev) & _lt(c, hi20)
    with np.errstate(invalid="ignore"):
        body = np.abs(c - o)
        rng = h - l
        big = rng >= 0.02 * lc
        lower = np.minimum(o, c) - l
        upper = h - np.maximum(o, c)
        out["b_tail"] = np.nan_to_num((lower >= 2 * body) & (lower >= 0.5 * rng) & big).astype(bool)
        out["t_tail"] = np.nan_to_num((upper >= 2 * body) & (upper >= 0.5 * rng) & big).astype(bool)
    # ---- v3.43 K 線型態（請用還原權息後的價格，除權息缺口才不會被當成跳空）
    with np.errstate(invalid="ignore", divide="ignore"):
        bp = (c - o) / lc                                   # 實體占前一日收盤的比例（正＝紅、負＝黑）
    lbp, l2bp = lag(bp), lag(bp, 2)
    lo_, lc_ = lag(o), lc
    up3 = _gt(bp, 0.01) & _gt(lbp, 0.01) & _gt(l2bp, 0.01) & _gt(c, lc) & _gt(lc, lag(c, 2)) & _gt(o, lo_) & _gt(lo_, lag(o, 2))
    dn3 = _lt(bp, -0.01) & _lt(lbp, -0.01) & _lt(l2bp, -0.01) & _lt(c, lc) & _lt(lc, lag(c, 2)) & _lt(o, lo_) & _lt(lo_, lag(o, 2))
    out["p_3red"] = up3 & ~_lagb(up3)
    out["p_3black"] = dn3 & ~_lagb(dn3)
    out["p_engulf_up"] = _gt(bp, 0.02) & _lt(lbp, 0) & ~_gt(o, lc_) & ~_lt(c, lo_)
    out["p_engulf_dn"] = _lt(bp, -0.02) & _gt(lbp, 0) & ~_lt(o, lc_) & ~_gt(c, lo_)
    o2, c2 = lag(o, 2), lag(c, 2)
    small = _lt(np.abs(lbp), 0.006)
    with np.errstate(invalid="ignore"):
        mid2 = (o2 + c2) / 2
        body1_top, body1_bot = np.maximum(lo_, lc_), np.minimum(lo_, lc_)
    out["p_mstar"] = _lt(l2bp, -0.02) & small & _lt(body1_top, c2) & _gt(bp, 0.015) & _gt(c, mid2)
    out["p_estar"] = _gt(l2bp, 0.02) & small & _gt(body1_bot, c2) & _lt(bp, -0.015) & _lt(c, mid2)
    lh, ll = lag(h), lag(l)
    out["p_island_bot"] = _lt(lh, lag(l, 2)) & _gt(l, lh)
    out["p_island_top"] = _gt(ll, lag(h, 2)) & _lt(h, ll)
    # v3.44 位置型態：低檔／高檔看「前一天」在 60 日區間的位置（≤30%＝低檔、≥70%＝高檔）
    lo60, hi60 = _roll(l, 60, "min"), _roll(h, 60, "max")
    with np.errstate(invalid="ignore", divide="ignore"):
        pos = (lc - lag(lo60)) / (lag(hi60) - lag(lo60))
        body_ = np.abs(c - o)
        rng_ = h - l
        low_sh = np.minimum(o, c) - l
        up_sh = h - np.maximum(o, c)
    low_zone, high_zone = _lt(pos, 0.3), _gt(pos, 0.7)
    out["p_low_red"] = _gt(bp, 0.04) & low_zone
    out["p_high_black"] = _lt(bp, -0.04) & high_zone
    hammer = _gt(low_sh, 2 * body_) & ~_gt(up_sh, 0.5 * body_ + 0.002 * lc) & _gt(rng_, 0.03 * lc)
    out["p_hammer"] = hammer & low_zone
    out["p_hanging"] = hammer & high_zone
    out["p_1s2y"] = _gt(l2bp, 0.02) & _lt(np.abs(lbp), 0.01) & _gt(bp, 0.02) & _gt(c, c2) & ~_lt(np.minimum(lo_, lc_), c2 * 0.99)
    out["p_1s2n"] = _lt(l2bp, -0.02) & _lt(np.abs(lbp), 0.01) & _lt(bp, -0.02) & _lt(c, c2) & ~_gt(np.maximum(lo_, lc_), c2 * 1.01)
    pw = a.get("power")
    if pw is not None:
        out["power_up"] = _gt(pw, 0) & ~_gt(lag(pw), 0) & np.isfinite(lag(pw))
        out["power_dn"] = _lt(pw, 0) & ~_lt(lag(pw), 0) & np.isfinite(lag(pw))
    else:
        out["power_up"] = out["power_dn"] = np.zeros_like(np.asarray(c), dtype=bool)
    nb = sum(out[x].astype(int) for x in BOTTOM)
    nt = sum(out[x].astype(int) for x in TOP)
    out["n_bottom"], out["n_top"] = nb, nt
    out["bottom2"] = (nb >= 2) & ~_lagb(nb >= 2)          # 只算第一天，避免同一波訊號重複計數
    out["top2"] = (nt >= 2) & ~_lagb(nt >= 2)
    bull = _gt(a["ma5"], a["ma10"]) & _gt(a["ma10"], ma20) & _gt(ma20, a["ma60"])
    bear = _lt(a["ma5"], a["ma10"]) & _lt(a["ma10"], ma20) & _lt(ma20, a["ma60"])
    out["bull"], out["bear"] = bull, bear
    out["bull_new"] = bull & ~_lagb(bull)
    out["bear_new"] = bear & ~_lagb(bear)
    return out


# ------------------------------------------------------------------ 單一個股的總結卡
def _last(x):
    x = np.asarray(x, float)
    return float(x[-1]) if len(x) and np.isfinite(x[-1]) else np.nan


def summary(ind: pd.DataFrame) -> dict | None:
    """ind：ta.indicators(日K)。回傳標籤、指標值、60 日區間、反轉訊號、最近交叉。"""
    if ind is None or len(ind) < 30 or "k" not in ind:
        return None
    a = frame_arrays(ind)
    cd = conditions(a)
    c, ma5, ma10, ma20, ma60 = (_last(a[x]) for x in ("c", "ma5", "ma10", "ma20", "ma60"))
    k, d, dif, dem, osc, rsi = (_last(a[x]) for x in ("k", "d", "dif", "dem", "osc", "rsi"))
    osc1 = float(a["osc"][-2]) if len(a["osc"]) > 1 else np.nan
    tags, score = [], 0
    if bool(cd["bull"][-1]):
        tags.append(("多頭排列", "up"))
        score += 2
    elif bool(cd["bear"][-1]):
        tags.append(("空頭排列", "dn"))
        score -= 2
    elif all(np.isfinite([ma5, ma10, ma20, ma60])) and (max(ma5, ma10, ma20, ma60) / min(ma5, ma10, ma20, ma60) - 1) < 0.03:
        tags.append(("均線糾結", ""))
    for ma, nm in ((ma20, "月線"), (ma60, "季線")):
        if np.isfinite(ma) and np.isfinite(c):
            score += 1 if c > ma else -1
    if np.isfinite(k) and np.isfinite(d):
        score += 1 if k > d else -1
        if k >= 80:
            tags.append(("KD 超買", "warn"))
        elif k <= 20:
            tags.append(("KD 超賣", "warn"))
    if np.isfinite(osc):
        score += 1 if osc > 0 else -1
    kd_x = ""
    if bool(cd["kd_up"][-1]):
        kd_x = "KD 黃金交叉"
    elif bool(cd["kd_dn"][-1]):
        kd_x = "KD 死亡交叉"
    elif np.isfinite(k) and np.isfinite(d) and abs(k - d) < 3:
        g0, g1 = k - d, float(a["k"][-2] - a["d"][-2]) if len(a["k"]) > 1 else np.nan
        if np.isfinite(g1) and abs(g0) < abs(g1):
            kd_x = "KD 即將黃金交叉" if g0 < 0 else "KD 即將死亡交叉"
    if kd_x:
        tags.append((kd_x, "up" if "黃金" in kd_x else "dn"))
    if bool(cd["macd_up"][-1]):
        tags.append(("MACD 黃金交叉", "up"))
    elif bool(cd["macd_dn"][-1]):
        tags.append(("MACD 死亡交叉", "dn"))
    tone = "綜合偏多" if score >= 3 else ("綜合偏空" if score <= -3 else "多空拉鋸")
    if np.isfinite(osc) and np.isfinite(osc1):
        macd_txt = ("紅柱放大" if osc > 0 and osc > osc1 else "紅柱縮小" if osc > 0 else
                    "綠柱縮小" if osc > osc1 else "綠柱放大")
    else:
        macd_txt = ""
    tail = ind.tail(60)
    lo60, hi60 = float(tail["low"].min()), float(tail["high"].max())
    pos60 = (c - lo60) / (hi60 - lo60) if hi60 > lo60 and np.isfinite(c) else np.nan
    v = a["v"]
    v5 = np.nanmean(v[-6:-1]) if len(v) > 6 else np.nan
    vol_ratio = float(v[-1] / v5) if np.isfinite(v5) and v5 > 0 and np.isfinite(v[-1]) else np.nan
    bot = [BOTTOM[x] for x in BOTTOM if bool(cd[x][-1])]
    top = [TOP[x] for x in TOP if bool(cd[x][-1])]
    crosses = []
    idx = pd.DatetimeIndex(ind.index)
    for key, nm in (("kd_up", "KD 黃金交叉"), ("kd_dn", "KD 死亡交叉"), ("macd_up", "MACD 黃金交叉"), ("macd_dn", "MACD 死亡交叉")):
        w = np.flatnonzero(cd[key][-20:])
        if len(w):
            i = len(idx) - 20 + int(w[-1]) if len(idx) >= 20 else int(w[-1])
            crosses.append((idx[i], nm))
    crosses.sort(reverse=True)
    exd = ex_dates(ind)
    pw = a["power"]
    pst = power_state(pw)
    pats = []
    for key, (nm, bull) in PATTERNS.items():
        w = np.flatnonzero(cd[key][-5:])
        if len(w):
            pats.append((idx[len(idx) - 5 + int(w[-1])] if len(idx) >= 5 else idx[int(w[-1])], nm, bull))
    pats.sort(reverse=True)
    for dt, nm, bull in pats[:2]:
        tags.append((f"{nm}（{pd.Timestamp(dt):%m/%d}）", "up" if bull else "dn"))
    return {"tone": tone, "score": score, "tags": tags, "close": c, "ma20": ma20, "ma60": ma60,
            "power": _last(pw), "power_state": pst, "level": trend_level(_last(pw)), "patterns": pats,
            "bias20": c / ma20 - 1 if np.isfinite(ma20) and ma20 > 0 else np.nan,
            "bias60": c / ma60 - 1 if np.isfinite(ma60) and ma60 > 0 else np.nan,
            "k": k, "d": d, "dif": dif, "dem": dem, "osc": osc, "macd_txt": macd_txt, "rsi": rsi,
            "lo60": lo60, "hi60": hi60, "pos60": pos60, "vol_ratio": vol_ratio,
            "bottom": bot, "top": top, "rev": ("bottom" if len(bot) >= 2 else "top" if len(top) >= 2 else ""),
            "crosses": crosses[:3], "exdiv": exd[-1] if exd else None,
            "align": "多頭" if bool(cd["bull"][-1]) else ("空頭" if bool(cd["bear"][-1]) else "糾結/整理")}


def ex_dates(ind: pd.DataFrame, days: int = 90, thr: float = 0.004) -> list:
    """近 days 天的除權息日：證交所參考價明顯低於前一日收盤（差 > 0.4%）。沒有參考價欄位就回空。"""
    if "ref" not in ind or "close" not in ind:
        return []
    t = ind.tail(days)
    raw_c = t["close"] / t["adj"] if "adj" in t else t["close"]        # 還原過的價格要先換回原始價格再比
    pc = raw_c.shift(1)
    m = (t["ref"] > 0) & (pc > 0) & (t["ref"] < pc * (1 - thr))
    return list(pd.DatetimeIndex(t.index[m.fillna(False).to_numpy()]))


def cross_points(ind: pd.DataFrame, bars: int) -> dict:
    """K 線圖用：最近 bars 根內 KD／MACD 交叉的位置（日期字串、值、方向）。"""
    if ind is None or len(ind) < 3 or "k" not in ind:
        return {}
    a = frame_arrays(ind)
    cd = conditions(a)
    x = [t.strftime("%Y-%m-%d") for t in pd.DatetimeIndex(ind.index)]
    n0 = max(0, len(x) - bars)
    out = {}
    for key, val in (("kd_up", "k"), ("kd_dn", "k"), ("macd_up", "dif"), ("macd_dn", "dif"), ("power_up", "power"), ("power_dn", "power")):
        w = [i for i in np.flatnonzero(cd[key]) if i >= n0]
        out[key] = ([x[i] for i in w], [float(a[val][i]) for i in w])
    pts = []
    for key, (nm, bull) in PATTERNS.items():
        for i in np.flatnonzero(cd[key]):
            if i >= n0:
                pts.append((x[i], nm, bull, float(a["l"][i] if bull else a["h"][i])))
    out["patterns"] = pts
    return out


# ------------------------------------------------------------------ 全市場回測：這些訊號有沒有用？
def _fwd(O, C, RF, h: int) -> np.ndarray:
    """訊號日 t → 隔天開盤買、持有到 t+h 收盤的報酬（以參考價還原除權息）。[日, 股]。"""
    D = C.shape[0]
    with np.errstate(invalid="ignore", divide="ignore"):
        prev = lag(C)
        base = np.where(np.isfinite(RF) & (RF > 0), RF, prev)
        r = C / base                                       # 每日還原後的 1＋報酬
        first = C / O                                      # 隔天：開盤買到收盤
    r = np.where(np.isfinite(r) & (r > 0.5) & (r < 1.6), r, np.nan)
    first = np.where(np.isfinite(first) & (first > 0.8) & (first < 1.25), first, np.nan)
    out = np.full_like(C, np.nan)
    lr = np.log(np.nan_to_num(r, nan=1.0))
    miss = (~np.isfinite(r)).astype(float)
    cs = np.vstack([np.zeros((1, C.shape[1])), np.cumsum(lr, axis=0)])
    cm = np.vstack([np.zeros((1, C.shape[1])), np.cumsum(miss, axis=0)])
    for t in range(D - h):
        a, b = t + 2, t + h + 1                            # 日 t+2..t+h 的每日報酬
        g = np.exp(cs[b] - cs[a]) if b > a else np.ones(C.shape[1])
        bad = (cm[b] - cm[a]) > 0 if b > a else np.zeros(C.shape[1], bool)
        v = first[t + 1] * g - 1
        out[t] = np.where(bad | ~np.isfinite(v), np.nan, v)
    return out


def signal_stats(B, horizons=HORIZONS, min_lots: float = MIN_LOTS, chunk: int = 300) -> dict:
    """看盤資料包（近 500 日）全市場回測。每個訊號：次數、h 日後平均超額（扣同日全池平均）、勝率、t 值（依日期分群）。
    v3.42 省記憶體：指標與條件按股票分批（chunk 檔一批）計算，尖峰只有幾十 MB。"""
    import warnings
    need = ("Q_O", "Q_H", "Q_L", "Q_C", "Q_V")
    if not all(x in B.a for x in need):
        return {}

    def arr(key, cols=slice(None)):
        x = np.asarray(B.a[key][:, cols], float)
        if key in ("Q_O", "Q_H", "Q_L", "Q_C", "Q_RF"):
            x[~(x > 0)] = np.nan
        return x
    N = B.a["Q_C"].shape[1]
    days = list(B.meta.get("q_days", []))
    res = {"from": str(days[0])[:10] if days else "", "to": str(days[-1])[:10] if days else "", "min_lots": min_lots,
           "horizons": list(horizons), "signals": {}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        C_all, O_all = arr("Q_C"), arr("Q_O")
        RF_all = arr("Q_RF") if "Q_RF" in B.a else np.full_like(C_all, np.nan)
        vma = pd.DataFrame(np.asarray(B.a["Q_V"], float)).rolling(20, min_periods=5).mean().to_numpy()
        pool = np.isfinite(C_all) & (np.nan_to_num(vma) >= min_lots)
        del vma
        X = {}
        for h in horizons:
            F = _fwd(O_all, C_all, RF_all, h)
            ok = pool & np.isfinite(F)
            Fm = np.where(ok, F, np.nan)
            X[h] = (Fm - np.nanmean(Fm, axis=1, keepdims=True)).astype(np.float32)      # 超額（NaN＝不在池內）
            del F, Fm, ok
        del C_all, O_all, RF_all, pool
        D = len(days) or B.a["Q_C"].shape[0]
        acc = {k: {h: {"xs": [], "s": np.zeros(D), "n": np.zeros(D)} for h in horizons} for k in STAT_SIGNALS}
        for c0 in range(0, N, chunk):
            cols = slice(c0, min(N, c0 + chunk))
            Cc = arr("Q_C", cols)
            if "Q_RF" in B.a:                                  # v3.43 指標與型態用還原權息後的價格（除權息缺口不算跳空）
                from .ta import adjust_factor
                kf = adjust_factor(Cc, arr("Q_RF", cols))
            else:
                kf = 1.0
            a = matrix_indicators(arr("Q_O", cols) * kf, arr("Q_H", cols) * kf, arr("Q_L", cols) * kf, Cc * kf,
                                  np.asarray(B.a["Q_V"][:, cols], float))
            cd = conditions(a)
            del a
            for k in STAT_SIGNALS:
                sig = cd[k]
                for h in horizons:
                    xh = X[h][:, cols]
                    m = sig & np.isfinite(xh)
                    if not m.any():
                        continue
                    acc[k][h]["xs"].append(xh[m].astype(float))
                    acc[k][h]["s"] += np.where(m, xh, 0).sum(axis=1)
                    acc[k][h]["n"] += m.sum(axis=1)
            del cd
    for k in STAT_SIGNALS:
        row = res["signals"].setdefault(k, {"name": STAT_SIGNALS[k], "bull": k in BULLISH})
        for h in horizons:
            g = acc[k][h]
            xs = np.concatenate(g["xs"]) if g["xs"] else np.array([])
            n = int(len(xs))
            row[f"n{h}"] = n
            if n < 30:
                row[f"ex{h}"] = row[f"hit{h}"] = row[f"t{h}"] = np.nan
                continue
            dm = g["s"][g["n"] > 0] / g["n"][g["n"] > 0]
            se = dm.std(ddof=1) / np.sqrt(len(dm)) if len(dm) > 2 else np.nan
            row[f"ex{h}"] = float(xs.mean())
            row[f"hit{h}"] = float(np.mean(xs > 0))
            row[f"t{h}"] = float(dm.mean() / se) if np.isfinite(se) and se > 0 else np.nan
            row[f"days{h}"] = int(len(dm))
    return res


def verdict(row: dict, h: int = 20) -> tuple[str, str]:
    """(短評, 顏色)：依方向判斷有沒有用。偏多訊號要超額 > 0 且 t ≥ 2；偏空訊號要超額 < 0 且 t ≤ −2。"""
    ex, t = row.get(f"ex{h}"), row.get(f"t{h}")
    if ex is None or not np.isfinite(ex) or t is None or not np.isfinite(t):
        return "樣本不足", "#5f636c"
    good = (ex > 0 and t >= 2) if row.get("bull") else (ex < 0 and t <= -2)
    wrong = (ex < 0 and t <= -2) if row.get("bull") else (ex > 0 and t >= 2)
    if good:
        return "有參考價值", "#2743d3"
    if wrong:
        return "方向相反", "#a3246f"
    return "跟擲硬幣差不多", "#5f636c"


# ------------------------------------------------------------------ HTML（看盤 App 風格）
TONE_COLOR = {"綜合偏多": "#d3262f", "綜合偏空": "#12804a", "多空拉鋸": "#5f636c"}


def _f(x, d=2, sign=False):
    if x is None or not np.isfinite(x):
        return "–"
    return f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"


def _pc(x, d=1):
    from . import ui
    if x is None or not np.isfinite(x):
        return "–"
    return f"<span style='color:{ui.color_of(x)}'>{x * 100:+.{d}f}%</span>"


def stat_line(stats: dict, key: str, h: int = 20) -> str:
    """一行：這個訊號過去全市場的表現。"""
    row = ((stats or {}).get("signals") or {}).get(key)
    if not row or not row.get(f"n{h}"):
        return ""
    v, col = verdict(row, h)
    ex, hit, t = row.get(f"ex{h}"), row.get(f"hit{h}"), row.get(f"t{h}")
    if ex is None or not np.isfinite(ex):
        return f"<span class='kq-muted'>{row['name']}：樣本不足</span>"
    return (f"<span class='kq-muted'>{row['name']}｜全市場近 2 年 {row[f'n{h}']:,} 次，{h} 日後平均超額 {_pc(ex, 2)}、"
            f"勝率 {hit * 100:.0f}%（t={t:+.1f}）</span> <span class='kq-tt' style='color:{col};border-color:{col}'>{v}</span>")


def card_html(s: dict, stats: dict | None = None, name: str = "") -> str:
    """技術面總結卡。s＝summary()。"""
    from . import ui
    if not s:
        return ""
    tc = TONE_COLOR.get(s["tone"], "#5f636c")
    tags = "".join(f"<span class='kq-tt {k}'>{ui.esc(t)}</span>" for t, k in s["tags"])
    if s.get("exdiv") is not None:
        tags += f"<span class='kq-tt warn'>除權息 {pd.Timestamp(s['exdiv']):%m/%d}</span>"
    hd = (f"<div class='hd'><span class='t'>技術面總結{('｜' + ui.esc(name)) if name else ''}</span>"
          f"<span class='kq-tt big' style='background:{tc}'>{s['tone']}</span>{tags}"
          f"<span class='kq-muted' style='margin-left:auto'>分數 {s['score']:+d}（均線、月季線、KD、MACD）{ui.evidence('ref')}</span></div>")
    osc_c = ui.color_of(s["osc"])
    k, d = s["k"], s["d"]
    kd_c = ui.color_of(k - d) if np.isfinite(k) and np.isfinite(d) else ui.FLAT
    rsi = s["rsi"]
    rsi_s = "超買" if np.isfinite(rsi) and rsi >= 70 else ("超賣" if np.isfinite(rsi) and rsi <= 30 else "中性")
    vr = s["vol_ratio"]
    vr_s = "爆量" if np.isfinite(vr) and vr >= 2 else ("量增" if np.isfinite(vr) and vr >= 1.2 else ("量縮" if np.isfinite(vr) and vr < 0.7 else "持平"))
    tiles = [("MACD 柱", f"<span style='color:{osc_c}'>{_f(s['osc'], 2, True)}</span>", s["macd_txt"]),
             ("DIF／MACD", f"<span style='font-size:13.5px'>{_f(s['dif'])} / {_f(s['dem'])}</span>", "DIF 在上" if np.isfinite(s["dif"]) and s["dif"] > s["dem"] else "DIF 在下"),
             ("KD（9）", f"<span style='color:{kd_c};font-size:14.5px'>{_f(k, 1)} / {_f(d, 1)}</span>", "K 在 D 上，偏多" if np.isfinite(k) and k > d else "K 在 D 下，偏弱"),
             ("RSI（14）", _f(rsi, 1), rsi_s),
             ("月線乖離", _pc(s["bias20"]), f"MA20 {ui.price(s['ma20'])}"),
             ("季線乖離", _pc(s["bias60"]), f"MA60 {ui.price(s['ma60'])}"),
             ("量比（今／5日均）", _f(vr, 2) + "×" if np.isfinite(vr) else "–", vr_s),
             ("均線排列", s["align"], "MA5／10／20／60")]
    grid = "<div class='kq-tgrid'>" + "".join(
        f"<div class='x'><div class='l'>{lab}</div><div class='v'>{val}</div><div class='s'>{sub}</div></div>" for lab, val, sub in tiles) + "</div>"
    pos = s["pos60"]
    zone = ("低檔" if pos < 0.25 else "偏低" if pos < 0.45 else "中段" if pos < 0.6 else "偏高" if pos < 0.8 else "高檔") if np.isfinite(pos) else ""
    rng = (f"<div class='kq-rng'><div class='kq-muted' style='margin-bottom:4px'>60 日區間位置：<b style='color:var(--strong)'>"
           f"{pos * 100:.0f}%（{zone}）</b></div><div class='bar'><i style='left:{np.clip(pos, 0, 1) * 100:.1f}%'></i></div>"
           f"<div class='lb'><span>低 {ui.price(s['lo60'])}</span><span>現價 {ui.price(s['close'])}</span><span>高 {ui.price(s['hi60'])}</span></div></div>"
           if np.isfinite(pos) else "")

    def sig_row(title, cond, active, cls):
        chips = "".join(f"<span class='c {'on ' + cls if nm in active else ''}'>{'✓ ' if nm in active else ''}{ui.esc(nm)}</span>"
                        for nm in cond.values())
        flag = (f"<span class='kq-tt {'up' if cls == 'b' else 'dn'}'>{len(active)}/6 成立{'・訊號出現' if len(active) >= 2 else ''}</span>")
        return f"<div class='kq-sig'><span class='h'>{title}</span>{flag}{chips}</div>"
    sig = sig_row("底部反轉", BOTTOM, s["bottom"], "b") + sig_row("頭部反轉", TOP, s["top"], "t")
    cr = ("<div class='kq-muted' style='margin-top:4px'>近 20 日交叉：" + "、".join(f"{pd.Timestamp(dt):%m/%d} {ui.esc(nm)}" for dt, nm in s["crosses"])
          + "</div>") if s["crosses"] else ""
    lines = []
    if stats:
        keys = []
        if s["rev"] == "bottom":
            keys.append("bottom2")
        if s["rev"] == "top":
            keys.append("top2")
        for _, nm in s["crosses"][:2]:
            keys.append({"KD 黃金交叉": "kd_gold_low", "KD 死亡交叉": "kd_dead_high", "MACD 黃金交叉": "macd_gold",
                         "MACD 死亡交叉": "macd_dead"}[nm])
        if not keys:
            keys = ["bull_new" if s["align"] == "多頭" else "bear_new" if s["align"] == "空頭" else "bottom2"]
        for key in dict.fromkeys(keys):
            ln = stat_line(stats, key)
            if ln:
                lines.append(f"<div style='margin-top:3px'>{ln}</div>")
    foot = ("<div style='margin-top:6px;border-top:1px dashed var(--line);padding-top:6px'><span class='kq-muted'>這些訊號以前有沒有用？</span>"
            + "".join(lines) + "</div>") if lines else ""
    return f"<div class='kq-tc'>{hd}{grid}{rng}{sig}{cr}{foot}</div>"


def stats_table_rows(stats: dict) -> list:
    """回測表的列：[訊號, 方向, 次數, 5日超額, 20日超額, 20日勝率, t, 判讀]。"""
    from . import ui
    rows = []
    for key, row in ((stats or {}).get("signals") or {}).items():
        v, col = verdict(row, 20)
        rows.append([ui.esc(row["name"]), "偏多" if row.get("bull") else "偏空", f"{row.get('n20', 0):,}",
                     _pc(row.get("ex5"), 2), _pc(row.get("ex20"), 2),
                     f"{row['hit20'] * 100:.0f}%" if np.isfinite(row.get("hit20", np.nan)) else "–",
                     f"{row['t20']:+.1f}" if np.isfinite(row.get("t20", np.nan)) else "–",
                     f"<span class='kq-tt' style='color:{col};border-color:{col}'>{v}</span>"])
    return rows


def trend_bars(level: int, w: int = 34, h: int = 22) -> str:
    """5 格訊號強弱圖示（看盤 App 的「昨日趨勢」）：亮幾格＝強弱，紅偏多、綠偏空、灰不明。"""
    col = "#d3262f" if level >= 4 else ("#12804a" if level <= 2 else "#8b8f98")
    n = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5}.get(int(level), 3)
    bw = w / 5 - 2
    rects = "".join(f"<rect x='{i * (bw + 2):.1f}' y='{h - (i + 1) * h / 5:.1f}' width='{bw:.1f}' height='{(i + 1) * h / 5:.1f}' rx='1'"
                    f" fill='{col if i < n else 'var(--track)'}'/>" for i in range(5))
    return f"<svg width='{w}' height='{h}' viewBox='0 0 {w} {h}' style='vertical-align:middle'>{rects}</svg>"


def focus_of(row: dict | None, min_share: float = 0.05, min_lots: float = 100) -> tuple[str, str]:
    """今日焦點：三大法人中買賣超占成交量最大的那一個（≥5% 且 ≥100 張）→ 外資搶／投信拋…；不夠就「焦點不明」。"""
    if not row:
        return "焦點不明", ""
    v = row.get("volume")
    best, bv = None, 0.0
    for k, nm in (("foreign", "外資"), ("trust", "投信"), ("dealer", "自營")):
        x = row.get(k)
        if x is None or not np.isfinite(x) or not v or not np.isfinite(v) or v <= 0:
            continue
        if abs(x) >= min_lots and abs(x) / v >= min_share and abs(x) / v > bv:
            best, bv = (nm, x), abs(x) / v
    if not best:
        return "焦點不明", ""
    return f"{best[0]}{'搶' if best[1] > 0 else '拋'}", ("up" if best[1] > 0 else "dn")


def trend_svg(close, ma5=None, ma40=None, power=None, w: int = 240, h: int = 64, bars: int = 60) -> str:
    """迷你「趨勢 K 線」：上方收盤（灰）＋5MA（黃）＋40MA（青），下方多空力道柱（紅＝5MA 在 40MA 上、綠＝下）。可縮放（寬 100%）。"""
    c = np.asarray(close, float)[-bars:]
    if len(c) < 3 or not np.isfinite(c).any():
        return ""
    s = pd.Series(np.asarray(close, float))
    m5 = (np.asarray(ma5, float) if ma5 is not None else s.rolling(POWER_FAST).mean().to_numpy())[-bars:]
    m40 = (np.asarray(ma40, float) if ma40 is not None else s.rolling(POWER_SLOW).mean().to_numpy())[-bars:]
    pw = (np.asarray(power, float) if power is not None else 100 * (m5 - m40) / m40)[-bars:]
    top, gap = h * 0.66, 3
    allv = np.r_[c, m5, m40]
    allv = allv[np.isfinite(allv)]
    lo, hi = float(allv.min()), float(allv.max())
    span = (hi - lo) or 1.0
    n = len(c)
    xs = np.linspace(1, w - 1, n)

    def path(y, col, wd):
        pts = [f"{xs[i]:.1f},{top - 2 - (y[i] - lo) / span * (top - 4):.1f}" for i in range(n) if np.isfinite(y[i])]
        return f"<polyline points='{' '.join(pts)}' fill='none' stroke='{col}' stroke-width='{wd}' vector-effect='non-scaling-stroke'/>" if len(pts) > 1 else ""
    pm = np.nanmax(np.abs(pw)) if np.isfinite(pw).any() else 0
    bh = h - top - gap
    mid = top + gap + bh / 2
    bw = max(1.0, (w - 2) / n - 0.8)
    rects = []
    for i in range(n):
        v = pw[i]
        if not np.isfinite(v) or pm <= 0:
            continue
        hh = abs(v) / pm * bh / 2
        rects.append(f"<rect x='{xs[i] - bw / 2:.1f}' y='{(mid - hh) if v >= 0 else mid:.1f}' width='{bw:.1f}' height='{max(hh, 0.6):.1f}'"
                     f" fill='{'#d3262f' if v >= 0 else '#12804a'}'/>")
    return (f"<svg viewBox='0 0 {w} {h}' preserveAspectRatio='none' style='width:100%;height:{h}px;display:block'>"
            + path(c, "#8b8f98", 1.1) + path(m40, "#159a90", 1.4) + path(m5, "#e0a100", 1.4)
            + f"<line x1='0' x2='{w}' y1='{mid:.1f}' y2='{mid:.1f}' stroke='var(--line2)' stroke-width='0.6'/>" + "".join(rects) + "</svg>")


def watch_card(code: str, name: str, px, chg, closes, s: dict | None, href: str = "", extra: str = "",
               intraday: dict | None = None, event: dict | None = None, focus: tuple | None = None,
               live: bool = True, day_word: str = "昨日", chart_html: str | None = None, photo: str = "") -> str:
    """自選股卡片（v3.43 參考看盤 App）：名稱／代號、大字價格與漲跌、分時（平盤虛線）或近 60 日走勢；
    盤中＝「即時強弱」（最新盤中訊號）＋「昨日趨勢」（5 格）；盤後＝「今日焦點」（法人）＋「今日趨勢」；下方一列技術數字。"""
    from . import ui
    from .isignal import STYLE
    c = ui.color_of(chg)
    if chart_html:
        chart = chart_html
    elif intraday:
        chart = ui.intraday_mini(intraday, h=46, labels=False)
    else:
        chart = ui.spark(closes, w=220, h=40, fluid=True) if closes is not None and len(closes) > 2 else ""
    if live:
        if event:
            col = STYLE["stale"] if not event.get("valid", True) else STYLE[event["kind"]]
            left = (f"<span class='kq-wbox' style='color:{col};border-color:{col};background:color-mix(in srgb,{col} 12%,transparent)'>"
                    f"{ui.esc(event['label'])}</span>")
        else:
            left = "<span class='kq-wbox' style='color:var(--muted)'>尚無訊號</span>"
        lt, rt = "即時強弱", f"{day_word}趨勢"
    else:
        txt, kind = focus or ("焦點不明", "")
        col = {"up": "#d3262f", "dn": "#12804a"}.get(kind, "#8b8f98")
        left = (f"<span class='kq-wbox pill' style='color:{col};border-color:{col};background:color-mix(in srgb,{col} 12%,transparent)'>"
                f"{ui.esc(txt)}</span>")
        lt, rt = f"{day_word}焦點", f"{day_word}趨勢"
    lvl = s.get("level", 3) if s else 3
    lcol = "#d3262f" if lvl >= 4 else ("#12804a" if lvl <= 2 else "var(--muted)")
    right = f"<div class='tr'>{trend_bars(lvl)}<b style='color:{lcol}'>{TREND_LEVEL.get(lvl, '')}</b></div>"
    row = ""
    if s:
        pst = POWER_STATE.get(s.get("power_state", ""), ("", ""))
        tc = TONE_COLOR.get(s["tone"], "#5f636c")
        pos = s["pos60"]
        row = (f"<div class='row'><span>多空力道<b style='color:{ui.color_of(s.get('power'))}'>{_f(s.get('power'), 1, True)}</b>"
               f"<i>{pst[0]}</i></span><span>KD<b>{_f(s['k'], 0)}/{_f(s['d'], 0)}</b></span>"
               f"<span>60日位置<b>{pos * 100:.0f}%</b></span></div>" if np.isfinite(pos) else "")
        row += (f"<div class='tg'><span class='kq-tt big' style='background:{tc};font-size:12px;padding:1px 8px'>{s['tone']}</span>"
                + "".join(f"<span class='kq-tt {k}' style='font-size:12px;padding:1px 7px'>{ui.esc(t)}</span>" for t, k in s["tags"][:2])
                + "</div>")
    a0, a1 = (f"<a class='kq-wc' href='{href}' target='_self'>", "</a>") if href else ("<div class='kq-wc'>", "</div>")
    return (f"{a0}{photo}<div class='top'><span class='nm'>{ui.esc(name)}</span><span class='cd2'>{ui.esc(code)}</span></div>"
            f"<div class='pxrow'><span class='big' style='color:{c}'>{ui.price(px)}</span>"
            f"<span class='ch' style='color:{c}'>{ui.chg(chg, px=px)}</span></div>{extra and f'<div>{extra}</div>'}"
            f"<div class='ch2'>{chart}</div>"
            f"<div class='duo'><div><div class='lb'>{lt}</div>{left}</div><div><div class='lb'>{rt}</div>{right}</div></div>"
            f"{row}{a1}")
