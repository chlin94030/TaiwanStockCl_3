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

v3.51.0（RC17 P0-B、P0-E）三件事改正：
  * 每一席和「同一段時間」的 0050 比。以前出場日賣不掉、順延好幾天的席位，股票算到真正賣掉那天，0050 卻停在原訂出場日；
    只有一席、延後五天、這五天股票和 0050 都漲 5% 的例子，會得到 +4.70 個百分點，正確是 −0.30。
  * 正式成績用封存時存下的權重（x["w"]，可以小於 1，其餘是現金）。以前一律用名次重建，配置改過就會改寫舊績效。
    沒有存權重的舊紀錄才重建，weight_source 會寫明。等權、半斜率、現行三種斜率只是情境比較。
  * 到期（過了原訂出場日）、結清（每一席都真的賣掉或確定沒買到）、可比（結清、行情完整、0050 同樣開盤對開盤）分三欄。
費後超額分兩種口徑，名字寫清楚：excess_net_net＝兩邊都扣成本（全 App 判斷輸贏只用這個）；excess_net_gross＝只有個股扣成本（舊口徑，偏低約 0.37 個百分點）。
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
    """一席：第 t 天名單 → t+1 開盤買 → t+H+1 開盤賣。回傳 {state, ret, exit, entry, plan, known}；ret 是未扣成本的報酬。
    entry／plan／exit＝進場、原訂出場、真正出場是第幾天；known＝結果在哪一天才確定（沒買到＝進場日就知道；賣掉那天才知道；還沒賣掉＝None）。"""
    D = len(A["R"])
    e, x = t + 1, t + H + 1
    base = {"exit": None, "entry": e if e < D else None, "plan": x, "known": None}
    if j is None:
        return {**base, "state": "缺行情", "ret": 0.0, "entry": None}
    if e >= D:
        return {**base, "state": "持有中", "ret": np.nan}
    if not A["buy"][e, j] or not np.isfinite(A["OC"][e, j]):
        return {**base, "state": "未成交", "ret": 0.0, "entry": None, "known": e}
    v = 1 + A["OC"][e, j]
    if x >= D:
        return {**base, "state": "持有中", "ret": float(v * np.prod(1 + A["R"][e + 1:, j]) - 1)}
    s = np.flatnonzero(A["sell"][x:, j])
    if not len(s):
        return {**base, "state": "賣不掉", "ret": float(v * np.prod(1 + A["R"][e + 1:, j]) - 1)}
    d = x + int(s[0])
    return {**base, "state": "可評價" if d == x else "等待賣出", "ret": float(v * np.prod(1 + A["R"][e + 1: d, j]) * (1 + A["GAP"][d, j]) - 1), "exit": d, "known": d}


def positions(B, x: dict, days=None) -> int | None:
    """名單日在資料包的第幾天；不是交易日＝None。"""
    import pandas as pd
    days = pd.DatetimeIndex(B.days) if days is None else days
    d = pd.Timestamp(x["date"])
    t = int(days.searchsorted(d))
    return t if t < len(days) and days[t] == d else None


def weights_of(x: dict, n: int | None = None) -> tuple[np.ndarray, str]:
    """這份名單的正式權重與來源。封存時有存就用存的（可以小於 1，其餘是現金）；沒有存、或長度對不上，才照名次重建。"""
    n = len(x.get("picks") or []) if n is None else n
    w = x.get("w")
    if w is not None and len(w) == n and n:
        v = np.asarray(w, float)
        if np.isfinite(v).all() and (v >= 0).all() and 0 < v.sum() <= 1 + 1e-6:
            return v, "封存"
    return tilt_weights(n), "重建"


def score_list(B, x: dict, A: dict | None = None, tix: dict | None = None) -> dict | None:
    """一份名單的完整帳：每席狀態與同一段時間的 0050、正式權重與三種斜率的毛報酬與費後、能不能進正式統計。
    回傳的 w、eq、half、full＝（毛報酬, 費後）；bench／bench_net＝用正式權重加總的同窗 0050；ex＝{口徑: 兩邊都扣成本的超額}。"""
    from .benchwin import window
    A = A or tradable_arrays(B)
    tix = tix or {t: k for k, t in enumerate(B.tickers)}
    t = positions(B, x)
    if t is None:
        return None
    H, D, picks = int(x.get("days", 20)), len(A["R"]), list(x.get("picks") or [])
    S = [{"ticker": s, "seat": k + 1, **seat(A, tix.get(s), t, H)} for k, s in enumerate(picks)]
    e, plan = t + 1, t + H + 1
    done = plan < D
    n = len(S)
    memo: dict = {}

    def bw(end: int | None) -> tuple[float, str]:                       # 進場日開盤 → 第 end 天開盤（None＝到最後一天收盤）
        if end not in memo:
            memo[end] = (float("nan"), "未到期") if e >= D else window(B, e, end) if end is not None else window(B, e, last=D - 1)
        return memo[end]
    b0, basis = bw(plan if done else None)
    for s in S:
        s["bench"], s["basis"] = bw(s["exit"] if s["exit"] is not None else None if s["state"] in ("賣不掉", "持有中") else plan if done else None)
    r, br = np.array([s["ret"] for s in S], float), np.array([s["bench"] for s in S], float)
    got = np.array([s["state"] not in ("未成交", "缺行情") for s in S], bool)
    cnt = {k: sum(s["state"] == k for s in S) for k in ("缺行情", "未成交", "賣不掉", "等待賣出")}
    settled = bool(done and n and not cnt["缺行情"] and not cnt["賣不掉"])
    outs = [s["exit"] for s in S if s["exit"] is not None]
    last = (max(outs) if outs else plan) if done and not cnt["賣不掉"] else (D - 1 if done else None)
    wf, src = weights_of(x, n)
    out = {"seats": S, "n_seats": n, "matured": bool(done), "settled": settled, "entry_i": e, "plan_i": plan, "exit_i": last, "held_days": (last - e) if last is not None else min(t + H, D - 1) - t,
           "known_i": max((s["known"] for s in S), default=None) if settled else None, "basis": basis, "missing": cnt["缺行情"], "unfilled": cnt["未成交"],
           "stuck": cnt["賣不掉"], "delayed": cnt["等待賣出"], "weight_source": src, "weights": wf.tolist(), "cash_weight": float(max(1 - wf.sum(), 0.0)) if n else 1.0, "ex": {}}
    ce = COST_ETF if done else 0.0
    for nm, w in {"w": wf, **{{"等權": "eq", "半斜率": "half", "現行": "full"}[k]: tilt_weights(n, v) for k, v in TILTS.items()}}.items():
        g = float(w @ r) if n and np.isfinite(r).all() else np.nan
        b = float(w @ br + (1 - w.sum()) * b0) if n and np.isfinite(br).all() else b0
        out[nm] = (g, g - (COST_STOCK * float(w[got].sum()) if done else 0.0))
        out["ex"][nm] = out[nm][1] - (b - ce)
        if nm == "w":
            out["bench"], out["bench_net"] = b, b - ce
    if not n:
        out["bench"], out["bench_net"] = b0, b0 - ce
    if done and n:                                                       # v3.49.9：排除「賣不掉」的名單會剛好排掉最糟的情況 → 另外算一個保守值：賣不掉的以最後價再打七折
        rs = np.array([(1 + s["ret"]) * (1 - HAIRCUT) - 1 if s["state"] == "賣不掉" else s["ret"] for s in S], float)
        out["stress_net"] = float(wf @ rs) - COST_STOCK * float(wf[got].sum())
    else:
        out["stress_net"] = float("nan")
    why = []
    if not n:
        why.append("空名單")
    if cnt["缺行情"]:
        why.append(f"缺行情 {cnt['缺行情']} 席")
    if cnt["賣不掉"]:
        why.append(f"賣不掉 {cnt['賣不掉']} 席")
    if done and any(q["basis"] != "開盤對開盤" for q in S if q["state"] != "賣不掉"):
        why.append("0050 只有收盤近似")
    out["comparable"] = bool(done and n and not why)
    out["excluded_why"] = "、".join(why) if done else "還沒到期"
    return out


def windows(B, log: list[dict]):
    """逐席時鐘（seat_windows.csv）：每一席的進場、原訂出場、真正出場、什麼時候知道結果、佔多少資金、同一段時間的 0050。"""
    import pandas as pd
    A, tix, rows = tradable_arrays(B), {t: k for k, t in enumerate(B.tickers)}, []
    day = lambda i: str(pd.DatetimeIndex(B.days)[i].date()) if i is not None and i < len(B.days) else ""      # noqa: E731
    for x in log or []:
        s = score_list(B, x, A, tix)
        if s is None:
            continue
        for q, w in zip(s["seats"], s["weights"]):
            rows.append({"名單日": str(x["date"])[:10], "期間": x.get("h"), "名次": q["seat"], "代號": q["ticker"], "狀態": "延後已賣" if q["state"] == "等待賣出" and q["exit"] is not None else q["state"], "資金比重": w, "權重來源": s["weight_source"], "進場": day(q["entry"]), "原訂出場": day(q["plan"]),
                         "真正出場": day(q["exit"]), "得知結果": day(q["known"]), "延後天數": q["exit"] - q["plan"] if q["exit"] is not None else None, "個股毛報酬": q["ret"], "同窗0050": q["bench"],
                         "同窗費後差": (q["ret"] - (COST_STOCK if q["entry"] is not None else 0.0)) - (q["bench"] - COST_ETF) if q["exit"] is not None or q["state"] == "未成交" else None, "這份可比": s["comparable"]})
    return pd.DataFrame(rows)


def reconcile(B, log: list[dict]):
    """資金去向（cash_reconcile.csv）：每份名單從 1 元開始，每一席買了多少、賣了多少、付了多少成本、留了多少現金；加起來要等於費後報酬。"""
    import pandas as pd
    A, tix, rows = tradable_arrays(B), {t: k for k, t in enumerate(B.tickers)}, []
    for x in log or []:
        s = score_list(B, x, A, tix)
        if s is None or not s["matured"] or not s["n_seats"]:
            continue
        w = np.asarray(s["weights"])
        fill = np.array([q["state"] not in ("未成交", "缺行情") for q in s["seats"]])
        buy, out = float(w[fill].sum()), float(sum(k * (1 + q["ret"]) for k, q, f in zip(w, s["seats"], fill) if f))
        fee, idle = COST_STOCK * buy, 1 - buy
        rows.append({"名單日": str(x["date"])[:10], "期間": x.get("h"), "權重來源": s["weight_source"], "起始": 1.0, "買進": buy, "沒買到留現金": float(w[~fill].sum()), "原本就是現金": s["cash_weight"], "賣出或估值": out, "成本": fee,
                     "期末": out - fee + idle, "費後報酬": s["w"][1], "對帳差": out - fee + idle - 1 - s["w"][1], "結清": s["settled"]})
    return pd.DataFrame(rows)
