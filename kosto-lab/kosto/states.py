"""v3.49.8 籌碼資料的狀態代碼（RC15 第 8 頁）：沒有檔案、檔案不完整、當天零交易、沒有信用資格，四件事不能都寫成 0 或空白。

原始明細、最後可用值、可交易的輸入分開保存：原始值只用來算正式因子，沿用值只給畫面看。缺件可以放在觀察區，不能自動取得正式排名。

代碼（每一檔每一天）
  OK         檔案有這一檔
  ZERO       檔案在、交易日有成交，但沒有這一檔 → 三大法人當天沒有買賣＝真的 0
  NO_FILE    那個市場當天沒有檔案（或來源沒有回應）
  PARTIAL    那個市場當天的檔案列數不到近期一半 → 沒列到的不能當 0
  NOT_LISTED 檔案在、從來沒有出現在信用交易清單 → 還沒取得信用資格
  SUSPENDED  檔案在、以前有、現在沒有 → 停止信用交易；不論停多久都不會變成「從來沒有」
  UNKNOWN    沒有來源日期紀錄（舊版資料）→ 分不出來，一律當缺件
"""
from __future__ import annotations

import numpy as np
import pandas as pd

OK, ZERO, NO_FILE, PARTIAL, NOT_LISTED, SUSPENDED, UNKNOWN = range(7)
ZH = {OK: "有資料", ZERO: "當天零交易", NO_FILE: "沒有檔案", PARTIAL: "檔案不完整", NOT_LISTED: "未取得信用資格", SUSPENDED: "停止信用交易", UNKNOWN: "沒有來源紀錄"}
LOST = (NO_FILE, PARTIAL, UNKNOWN)                                  # 來源缺件（不是公司的狀態）
HALF = 0.5


def file_state(rows: pd.DataFrame | None, dates, tickers, boards) -> np.ndarray:
    """每天每檔所屬市場的檔案狀態：OK（檔案在）／NO_FILE／PARTIAL。rows 需要 date、ticker。沒有任何來源紀錄 → 全部 UNKNOWN。"""
    D, N = len(dates), len(tickers)
    if rows is None or not len(rows):
        return np.full((D, N), UNKNOWN, np.int8)
    b = pd.Series([str(x) for x in boards], index=[str(t) for t in tickers])
    r = pd.DataFrame({"date": pd.to_datetime(rows["date"].to_numpy()), "board": b.reindex(rows["ticker"].astype(str)).to_numpy()}).dropna()
    cnt = r.groupby(["date", "board"], observed=True).size().unstack("board").reindex(pd.DatetimeIndex(dates))
    out = np.full((D, N), NO_FILE, np.int8)
    for name in cnt.columns:
        c = cnt[name]
        typ = c.rolling(60, min_periods=1).median().shift(1).fillna(c)                              # 只和以前比，不用未來的列數判斷過去
        st = np.where(c.isna() | (c <= 0), NO_FILE, np.where(c < HALF * typ, PARTIAL, OK)).astype(np.int8)
        out[:, (b == name).to_numpy()] = st[:, None]
    return out


def inst_state(seen: np.ndarray, fs: np.ndarray) -> np.ndarray:
    """seen：當天檔案裡有沒有這一檔。fs：file_state。"""
    return np.where(fs == UNKNOWN, UNKNOWN, np.where(seen, OK, np.where(fs == OK, ZERO, fs))).astype(np.int8)


def margin_state(raw: np.ndarray, fs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """raw：融資餘額原始值（沒有沿用）。回傳 (狀態, 距離最後一次真的有資料幾天；從來沒有＝−1)。資格由每天的信用交易清單判斷，不用「最近一年有沒有值」猜。"""
    f = np.isfinite(raw)
    D = len(raw)
    row = np.arange(D)[:, None]
    last = np.maximum.accumulate(np.where(f, row, -1), axis=0)
    ever = last >= 0
    st = np.where(fs == UNKNOWN, UNKNOWN, np.where(f, OK, np.where(fs != OK, fs, np.where(ever, SUSPENDED, NOT_LISTED))))
    return st.astype(np.int8), np.where(ever, row - last, -1).astype(np.int32)


def values(raw: np.ndarray, st: np.ndarray, trad: np.ndarray) -> np.ndarray:
    """正式計算用的數值：有資料＝原值、當天零交易＝0、其餘缺值；沒有成交的日子也是缺值。"""
    return np.where(trad & (st == OK), raw, np.where(trad & (st == ZERO), 0.0, np.nan))


def _roll(x: np.ndarray, n: int) -> np.ndarray:
    return pd.DataFrame(x).rolling(n, min_periods=1).sum().to_numpy()


def ratio(x: np.ndarray, v: np.ndarray, n: int, need: int) -> tuple[np.ndarray, np.ndarray]:
    """n 日 Σx ÷ Σv，分子分母只用「同一天兩邊都有」的日期；共同有效日少於 need → 缺值。回傳 (比率, 共同有效日數)。"""
    c = np.isfinite(x) & np.isfinite(v)
    k = _roll(c.astype(float), n)
    a, b = _roll(np.where(c, x, 0.0), n), _roll(np.where(c, v, 0.0), n)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where((k >= need) & (b > 0), a / np.where(b > 0, b, np.nan), np.nan), k.astype(np.int16)


def total(x: np.ndarray, n: int, need: int) -> tuple[np.ndarray, np.ndarray]:
    k = _roll(np.isfinite(x).astype(float), n)
    return np.where(k >= need, _roll(np.nan_to_num(x), n), np.nan), k.astype(np.int16)


def streak(x: np.ndarray, cap: int = 10) -> np.ndarray:
    """連買（正）／連賣（負）天數。真的 0 → 中斷歸零；缺值那天＝未知（NaN），之後從看得到的日子重新數起（保守下限），不跨過缺檔接起來。
    例：正、正、缺、零、正 → 1、2、未知、0、1（舊算法是 1、2、2、2、3）。"""
    x = np.asarray(x, float)
    out, run = np.full(x.shape, np.nan), np.zeros(x.shape[1])
    for t in range(len(x)):
        v = x[t]
        run = np.where(v > 0, np.maximum(run, 0) + 1, np.where(v < 0, np.minimum(run, 0) - 1, 0.0))
        out[t] = np.where(np.isfinite(v), run, np.nan)
        run = np.where(np.isfinite(v), run, 0.0)
    return np.clip(out, -cap, cap)


def endpoint(raw: np.ndarray, st: np.ndarray, n: int, factor: np.ndarray | None = None) -> np.ndarray:
    """n 日變化（張）：兩個端點都要真的有資料才算，不接受沿用值。factor＝累積股數倍率（配股）。"""
    F = np.ones_like(raw) if factor is None else factor
    a = np.where(st == OK, raw, np.nan)
    b = np.full_like(a, np.nan)
    b[n:] = (a / F)[:-n]
    return a - b * F


def tally(st: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """某一天的狀態張數，給畫面與報告用。"""
    s = st if mask is None else st[mask]
    return {ZH[k]: int((s == k).sum()) for k in ZH if (s == k).any()}
