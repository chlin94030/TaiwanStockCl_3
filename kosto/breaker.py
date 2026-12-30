"""v3.54.0 失效預警與三級熔斷（多週期規格書第 4.1、4.3 節）。只降權、停新增、發警示；不自動加碼，也不自動換上近期表現最好的模型。

黃燈 1  單一因子最近 60 個交易日的淨 IC 平均 < 0，而且成本侵蝕率超過警戒（短 45%、中 25%、長 10%） → 權重減半、換股門檻提高 1.5 倍；連續 20 日淨 IC > 0.02 才解除
橙燈 2  連續兩個檢視期的淨資訊比率 < −0.5 → 鎖在權重下限（下限 0＝停用），要人工看過或紙上連續 40 日回正
紅燈 3  整條線扣成本後的回撤超過自己歷史 99% 分位，或執行落差連續 5 日超過 2 個標準差 → 停止新增，曝險降到一半，人工重新校準滑價
樣本不夠時回報「資料不足」，不當成綠燈。"""
from __future__ import annotations

import numpy as np

CDR_WARN = {"short": .45, "mid": .25, "long": .10}
ZH = {0: "正常", 1: "黃燈：減半", 2: "橙燈：鎖在下限", 3: "紅燈：停止新增、曝險減半", None: "資料不足"}
WINS = {"short": 12, "mid": 24, "long": 48}                           # 檢視期（換股日數）：60、120、240 個交易日。v3.55.0（RC21）：以前三個期間都看 60 日，長線等於只有一份獨立樣本
WIN = WINS["short"]


def cost_drag(gross: float, net: float) -> float | None:
    """成本 ÷ 毛報酬。毛報酬本身是零或負的＝沒有東西可以侵蝕，回傳 None，另外判斷（以前分母接近 0 會爆成幾百倍）。"""
    g, c = float(gross), float(gross) - float(net)
    return None if not g > 1e-6 else c / g


def factor_state(ic, turnover, slope, h: str, overlap: float = 1.0, round_trip: float = .0067) -> int | None:
    """ic、slope＝每個換股日的淨 IC 與每 1 分的淨報酬（舊到新）。成本侵蝕率＝換手 × 來回成本 ÷ 毛報酬。round_trip 由呼叫的人傳帳本現在的來回成本。"""
    WIN = WINS.get(h, 12)
    ic = np.asarray(ic, float)
    ic = ic[np.isfinite(ic)]
    if len(ic) < 2 * WIN:
        return None
    a, b = ic[-WIN:], ic[-2 * WIN: -WIN]
    ir = lambda x: x.mean() / x.std(ddof=1) * np.sqrt(245 / 5 / max(overlap, 1.0)) if x.std(ddof=1) > 0 else 0.0            # noqa: E731
    if ir(a) < -.5 and ir(b) < -.5:
        return 2
    s = np.asarray(slope, float)
    s = s[np.isfinite(s)][-WIN:]
    cost = float(np.nan_to_num(turnover, nan=1.0)) * round_trip
    net = float(s.mean()) if len(s) else 0.0
    d = cost_drag(net + cost, net)
    if a.mean() < 0 and (d is None or d > CDR_WARN[h]):                 # 毛報酬就不是正的：比「被成本吃掉」更糟，一樣減半
        return 1
    return 0


def sleeve_state(nav, shortfall=None, need: int = 252) -> dict:
    """整條線：現在的回撤和自己歷史（不含最近 20 日）的 99% 分位比；執行落差連續 5 日超過 2 個標準差。"""
    v = np.asarray(nav, float)
    if len(v) < need:
        return {"level": None, "why": f"淨值只有 {len(v)} 天，不到 {need} 天"}
    dd = 1 - v / np.maximum.accumulate(v)
    lim = float(np.quantile(dd[:-20], .99))
    why = [f"回撤 {dd[-1]:.1%} 超過歷史 99% 分位 {lim:.1%}"] if dd[-1] > lim else []
    x = np.asarray(shortfall if shortfall is not None else [], float)
    x = x[np.isfinite(x)]
    if len(x) >= 30:
        mu, sd = x[:-5].mean(), x[:-5].std(ddof=1)
        if sd > 0 and (x[-5:] > mu + 2 * sd).all():
            why.append("執行落差連續 5 日超過 2 個標準差")
    return {"level": 3 if why else 0, "why": "；".join(why) or "正常", "dd": float(dd[-1]), "limit": lim, "shortfall_days": int(len(x))}


def released(level: int, ic, paper=None) -> bool:
    """解除條件：黃燈＝最近 4 個換股日（20 日）淨 IC 都 > 0.02；橙燈＝紙上連續 8 個換股日（40 日）為正；紅燈一律人工。"""
    x = np.asarray(ic if level == 1 else paper if paper is not None else [], float)
    k = {1: 4, 2: 8}.get(level)
    return bool(k and len(x) >= k and (x[-k:] > (.02 if level == 1 else 0)).all())
