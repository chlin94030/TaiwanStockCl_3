"""v3.49.8 逐席記帳（RC15 第 13 頁）：同一份名單，逐份統計、明細、分批淨值、正式重播用同一套缺席規則。

3.49.7 以前三個地方各算各的：逐份統計先刪掉缺行情的股票，再把剩下的權重重新分配（A 缺 B：+3.33% 變 +5%）；開盤沒有成交的股票當成「買到了、當天沒漲沒跌」；
全部缺行情的名單整列消失。現在每一席都有狀態，買不到或查不到的那一席留現金，名次權重不重分配。

狀態
  可評價          進場、出場都照規則成交
  等待賣出        出場日開盤跌停或沒有成交 → 之後第一個能賣的開盤賣（和回測的 sell_block 相同），已賣掉
  未成交          進場日開盤漲停或沒有開盤價 → 留現金（報酬 0，算完整）
  賣不掉          到資料最後一天都賣不掉 → 以最後價格估，列為「未估值」，不進正式統計
  缺行情          資料包沒有這檔 → 留現金估算，列為「缺件」，不進正式統計
  持有中          還沒到期
"""
from __future__ import annotations

import numpy as np

COST_BUY = 0.001425 * 0.6 + 0.001                                   # 個股單邊：手續費 6 折＋滑價 0.1%
COST_SELL = COST_BUY + 0.003                                         # 賣出再加證交稅
COST_STOCK = COST_BUY + COST_SELL                                    # 個股來回 0.671%
COST_ETF = 2 * (0.001425 * 0.6 + 0.0005) + 0.001                     # 0050 來回 0.371%（單邊滑價 0.05%、證交稅 0.1%）
TILTS = {"等權": 0.0, "半斜率": 0.5, "現行": 1.0}                      # 八席：12.5%｜15.625%→9.375%｜18.75%→6.25%
LIM = 0.095
HAIRCUT = 0.30                                                       # 賣不掉的席位在保守值裡，最後價再打七折
FINAL = ("可評價", "等待賣出", "未成交")


def tilt_weights(n: int, tilt: float = 1.0) -> np.ndarray:
    """名次權重；tilt＝1 是正式規則（第一席 1.5、最後一席 0.5），0 是等權。合計 1。"""
    if n <= 0:
        return np.zeros(0)
    w = np.linspace(1 + 0.5 * tilt, 1 - 0.5 * tilt, n) if n > 1 else np.ones(1)
    return w / w.sum()


def tradable_arrays(B) -> dict:
    """開盤能不能買、能不能賣。資料包有精確漲跌停旗標（X_BUY、X_SELL）就用，沒有才退回 9.5% 近似。"""
    R, OC = np.asarray(B.a["R"], float), np.asarray(B.a["OC"], float)
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(np.isfinite(OC), (1 + R) / (1 + OC) - 1, np.nan)
    fin = np.isfinite(OC)
    buy = np.asarray(B.a["X_BUY"], bool) if "X_BUY" in B.a else (np.asarray(B.a["OK"], bool) & fin if "OK" in B.a else fin & ~(np.nan_to_num(gap) >= LIM))
    sell = np.asarray(B.a["X_SELL"], bool) if "X_SELL" in B.a else fin & (np.nan_to_num(gap, nan=-1.0) > -LIM)
    return {"R": np.nan_to_num(R), "OC": OC, "GAP": gap, "buy": buy, "sell": sell, "exact": "X_BUY" in B.a}


def seat(A: dict, j: int | None, t: int, H: int) -> dict:
    """一席：第 t 天名單 → t+1 開盤買 → t+H+1 開盤賣。回傳 {state, ret, exit}；ret 是未扣成本的報酬。"""
    D = len(A["R"])
    if j is None:
        return {"state": "缺行情", "ret": 0.0, "exit": None}
    e, x = t + 1, t + H + 1
    if e >= D:
        return {"state": "持有中", "ret": np.nan, "exit": None}
    if not A["buy"][e, j] or not np.isfinite(A["OC"][e, j]):
        return {"state": "未成交", "ret": 0.0, "exit": None}
    v = 1 + A["OC"][e, j]
    if x >= D:
        return {"state": "持有中", "ret": float(v * np.prod(1 + A["R"][e + 1:, j]) - 1), "exit": None}
    s = np.flatnonzero(A["sell"][x:, j])
    if not len(s):
        return {"state": "賣不掉", "ret": float(v * np.prod(1 + A["R"][e + 1:, j]) - 1), "exit": None}
    d = x + int(s[0])
    return {"state": "可評價" if d == x else "等待賣出", "ret": float(v * np.prod(1 + A["R"][e + 1: d, j]) * (1 + A["GAP"][d, j]) - 1), "exit": d}


def positions(B, x: dict, days=None) -> int | None:
    """名單日在資料包的第幾天；不是交易日＝None。"""
    import pandas as pd
    days = pd.DatetimeIndex(B.days) if days is None else days
    d = pd.Timestamp(x["date"])
    t = int(days.searchsorted(d))
    return t if t < len(days) and days[t] == d else None


def score_list(B, x: dict, A: dict | None = None, tix: dict | None = None) -> dict | None:
    """一份名單的完整帳：每席狀態、三種斜率的毛報酬與費後、同期 0050（毛、扣 0050 自己的來回成本）、能不能進正式統計。"""
    from .benchwin import window
    A = A or tradable_arrays(B)
    tix = tix or {t: k for k, t in enumerate(B.tickers)}
    t = positions(B, x)
    if t is None:
        return None
    H, D, picks = int(x.get("days", 20)), len(A["R"]), list(x.get("picks") or [])
    S = [{"ticker": s, "seat": k + 1, **seat(A, tix.get(s), t, H)} for k, s in enumerate(picks)]
    done = t + H + 1 < D
    b, basis = (window(B, t + 1, t + H + 1) if done else window(B, t + 1, last=D - 1)) if t + 1 < D else (float("nan"), "未到期")
    n = len(S)
    r = np.array([s["ret"] for s in S], float)
    got = np.array([s["state"] not in ("未成交", "缺行情") for s in S], bool)
    cnt = {k: sum(s["state"] == k for s in S) for k in ("缺行情", "未成交", "賣不掉", "等待賣出")}
    out = {"seats": S, "n_seats": n, "matured": bool(done), "held_days": min(t + H, D - 1) - t, "bench": b, "basis": basis, "missing": cnt["缺行情"], "unfilled": cnt["未成交"],
           "stuck": cnt["賣不掉"], "delayed": cnt["等待賣出"], "bench_net": b - (COST_ETF if done else 0.0)}
    for nm, tilt in TILTS.items():
        w = tilt_weights(n, tilt)
        g = float(w @ r) if n and np.isfinite(r).all() else np.nan
        out[{"等權": "eq", "半斜率": "half", "現行": "w"}[nm]] = (g, g - (COST_STOCK * float(w[got].sum()) if done else 0.0))
    if done and n:                                                       # v3.49.9：排除「賣不掉」的名單會剛好排掉最糟的情況 → 另外算一個保守值：賣不掉的以最後價再打七折
        w, rs = tilt_weights(n), np.array([(1 + s["ret"]) * (1 - HAIRCUT) - 1 if s["state"] == "賣不掉" else s["ret"] for s in S], float)
        out["stress_net"] = float(w @ rs) - COST_STOCK * float(w[got].sum())
    else:
        out["stress_net"] = float("nan")
    why = []
    if not n:
        why.append("空名單")
    if cnt["缺行情"]:
        why.append(f"缺行情 {cnt['缺行情']} 席")
    if cnt["賣不掉"]:
        why.append(f"賣不掉 {cnt['賣不掉']} 席")
    if done and basis != "開盤對開盤":
        why.append("0050 只有收盤近似")
    out["comparable"] = bool(done and n and not why)
    out["excluded_why"] = "、".join(why) if done else "還沒到期"
    return out
