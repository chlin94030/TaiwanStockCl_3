"""技術指標（台股慣用參數）與日／週／月 K 重組。所有函式只用 pandas，輸入為單一個股的日資料 DataFrame。

欄位：open high low close volume(張) foreign trust dealer(張，買超為正) mbal sbal mlimit(張)
      fr(外資持股%) big400 big1000 retail50(集保持股%) holders(股東人數)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

MA_LINES = {5: "週線(5)", 10: "雙週線(10)", 20: "月線(20)", 40: "中期線(40)", 60: "季線(60)", 120: "半年線(120)", 240: "年線(240)"}
FIELDS = {"Q_O": "open", "Q_H": "high", "Q_L": "low", "Q_C": "close", "Q_V": "volume", "Q_FI": "foreign",
          "Q_TR": "trust", "Q_DL": "dealer", "Q_MB": "mbal", "Q_SB": "sbal", "Q_ML": "mlimit", "Q_FR": "fr",
          "Q_H400": "big400", "Q_H1000": "big1000", "Q_HR": "retail50", "Q_HN": "holders", "Q_RF": "ref"}


def stock_frame(B, j: int) -> pd.DataFrame:
    """One ticker's daily chart data from the bundle's 看盤資料包 (empty frame if the bundle has none)."""
    if "q_days" not in B.meta or "Q_C" not in B.a:
        return pd.DataFrame()
    idx = pd.DatetimeIndex(B.meta["q_days"])
    df = pd.DataFrame({col: B.a[k][:, j].astype(float) for k, col in FIELDS.items() if k in B.a}, index=idx)
    return df[df["close"].notna() & (df["close"] > 0)]


F_RANGE = (0.05, 20.0)                                               # 參考價 ÷ 前一日收盤的合理範圍；超出就不換算（多半是壞資料）
F_ASK = (0.2, 5.0)                                                   # 超出這個範圍就提醒人核對


def big_moves(df: pd.DataFrame) -> list[dict]:
    """這檔有沒有面額變更、大幅減資或分割：[{day, f, used}]。used＝False 是超出合理範圍、沒有拿來換算。"""
    if df is None or df.empty or "ref" not in df:
        return []
    c, r = df["close"].to_numpy(float), df["ref"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        f = r[1:] / c[:-1]
    ix = np.flatnonzero(np.isfinite(f) & ((f <= F_ASK[0]) | (f >= F_ASK[1])))
    return [{"day": str(pd.Timestamp(df.index[k + 1]).date()), "f": float(f[k]), "used": bool(F_RANGE[0] < f[k] < F_RANGE[1])} for k in ix]


def adjust_factor(close, ref) -> np.ndarray:
    """v3.43 還原權息（向後還原）：每個除權息／減資日 f＝參考價÷前一日收盤，日期 t 的係數＝t 之後所有 f 的乘積；
    最新一天係數＝1（現價不變，只有過去的價格被等比例調整）。close、ref 可為 1 維或 [日, 股]。
    v3.51.0（第二份審查 NEW-P2-02）：合理範圍從 0.2～5 倍放寬到 0.05～20 倍。面額 10 元改 1 元（係數 0.1）以前會被默默丟掉，畫成假的 −90% 崩跌；
    超出 0.2～5 倍的照樣換算，但由 big_moves() 列出來請人核對。"""
    C = np.asarray(close, float)
    RF = np.asarray(ref, float)
    prev = np.full_like(C, np.nan)
    prev[1:] = C[:-1]
    with np.errstate(invalid="ignore", divide="ignore"):
        f = RF / prev
    f = np.where(np.isfinite(f) & (f > F_RANGE[0]) & (f < F_RANGE[1]) & (np.abs(f - 1) > 0.002), f, 1.0)
    # 係數(t)＝∏_{s>t} f(s)：反向累乘後往前移一格
    rev = np.cumprod(f[::-1], axis=0)[::-1]
    out = np.ones_like(f)
    out[:-1] = rev[1:]
    return out


def adj_close(B) -> np.ndarray:
    """[日, 股] 還原權息後的收盤（看盤資料包的那 500 天；最新一天等於原始收盤）。
    v3.50.0：凡是跨日比較（漲跌幅、離均線、離高點）都要用這個；直接用原始收盤，除權息或面額分割那天會變成假跌幅。"""
    C = np.asarray(B.a["Q_C"], float)
    return C * adjust_factor(C, np.asarray(B.a["Q_RF"], float)) if "Q_RF" in B.a else C


def adjust(df: pd.DataFrame) -> pd.DataFrame:
    """日 K 的開高低收乘上還原係數（量不變）；沒有參考價欄位就原樣回傳。"""
    if df is None or df.empty or "ref" not in df or df["ref"].notna().sum() == 0:
        return df
    k = adjust_factor(df["close"].to_numpy(float), df["ref"].to_numpy(float))
    if np.allclose(k, 1.0):
        return df
    out = df.copy()
    for c in ("open", "high", "low", "close"):
        if c in out:
            out[c] = out[c].to_numpy(float) * k
    out["adj"] = k
    return out


def resample(df: pd.DataFrame, period: str = "D") -> pd.DataFrame:
    """D 日K／W 週K／M 月K。價：開高低收；量與法人：加總；餘額與持股比例：期末值。"""
    if period == "D" or df.empty:
        return df
    rule = {"W": "W-FRI", "M": "ME"}[period]
    agg = {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
           "foreign": "sum", "trust": "sum", "dealer": "sum", "mbal": "last", "sbal": "last", "mlimit": "last",
           "fr": "last", "big400": "last", "big1000": "last", "retail50": "last", "holders": "last"}
    out = df.resample(rule).agg({k: v for k, v in agg.items() if k in df})
    out = out[out["close"].notna()]
    last = df.index[-1]
    out.index = [min(i, last) for i in out.index]     # label each bar with its last real trading day
    return out


def ema(x: pd.Series, n: int) -> pd.Series:
    return x.ewm(span=n, adjust=False).mean()


def kd(df: pd.DataFrame, n: int = 9) -> tuple[pd.Series, pd.Series]:
    """台股 KD(9,3,3)：RSV=(C−9日低)/(9日高−9日低)×100；K=⅔K前+⅓RSV；D=⅔D前+⅓K；起始 50。"""
    lo, hi = df["low"].rolling(n, min_periods=1).min(), df["high"].rolling(n, min_periods=1).max()
    rsv = ((df["close"] - lo) / (hi - lo).replace(0, np.nan) * 100).fillna(50).to_numpy()
    k = np.empty(len(rsv))
    d = np.empty(len(rsv))
    kp = dp = 50.0
    for i, r in enumerate(rsv):
        kp = kp * 2 / 3 + r / 3
        dp = dp * 2 / 3 + kp / 3
        k[i], d[i] = kp, dp
    return pd.Series(k, df.index), pd.Series(d, df.index)


def macd(close: pd.Series, fast=12, slow=26, sig=9):
    dif = ema(close, fast) - ema(close, slow)
    dem = ema(dif, sig)
    return dif, dem, dif - dem


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["close"].shift(1)
    tr = pd.concat([df["high"] - df["low"], (df["high"] - pc).abs(), (df["low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def indicators(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    c = out["close"]
    for n in MA_LINES:
        out[f"ma{n}"] = c.rolling(n, min_periods=n).mean()
    out["k"], out["d"] = kd(out)
    out["dif"], out["dem"], out["osc"] = macd(c)
    mid, sd = c.rolling(20, min_periods=20).mean(), c.rolling(20, min_periods=20).std(ddof=0)
    out["bb_mid"], out["bb_up"], out["bb_dn"] = mid, mid + 2 * sd, mid - 2 * sd
    out["rsi"] = rsi(c)
    out["atr"] = atr(out)
    out["power"] = 100 * (out["ma5"] - out["ma40"]) / out["ma40"]   # v3.44 多空力道（趨勢 K 線）＝5MA 與 40MA 的差距 %
    out["vma5"] = out["volume"].rolling(5, min_periods=1).mean()
    out["vma20"] = out["volume"].rolling(20, min_periods=1).mean()
    return out


# ------------------------------------------------------------------ 台股升降單位
def tick(p: float, etf: bool = False) -> float:
    """證交所升降單位。股票：<10 0.01、10–50 0.05、50–100 0.1、100–500 0.5、500–1000 1、≥1000 5；
    ETF／ETN／REITs：<50 0.01、≥50 0.05。"""
    if etf:
        return 0.01 if p < 50 else 0.05
    if p < 10:
        return 0.01
    if p < 50:
        return 0.05
    if p < 100:
        return 0.1
    if p < 500:
        return 0.5
    if p < 1000:
        return 1.0
    return 5.0


def round_tick(p: float, mode: str = "near", etf: bool = False) -> float:
    if p is None or not np.isfinite(p) or p <= 0:
        return np.nan
    t = tick(p, etf)
    f = {"near": np.round, "down": np.floor, "up": np.ceil}[mode]
    # 浮點容差：剛好落在有效價位上的價格不可被推到下一檔（v2.3.1：110.0 往下取不再變成 109.5）
    v = f(p / t + 1e-9 * (-1 if mode == "up" else 1)) * t
    return float(round(v, 2))


def limit_prices(prev: float, etf: bool = False) -> tuple[float, float]:
    """漲跌停價：昨收 ×1.1 往下、×0.9 往上對齊升降單位（台股 ±10%）。"""
    if prev is None or not np.isfinite(prev) or prev <= 0:
        return np.nan, np.nan
    return round_tick(prev * 1.1, "down", etf), round_tick(prev * 0.9, "up", etf)
