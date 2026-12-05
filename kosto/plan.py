"""交易計畫：建議買進區、追價上限、警戒價、壓力參考、盤中狀態、籌碼短評、資金配置。

重要：模型回測的進出場是「訊號日收盤後決定 → 隔日開盤價成交 → 下次檢查日依排名續抱或換股」。
本模組的價位（買進區、追價上限、警戒價）是執行層面的風險控管建議，未納入回測；買進價位以「不追高、分批」為原則。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .ta import round_tick

HZ_ZH = {"short": "短線", "mid": "中線", "long": "長線"}
CHECK_EVERY = {"short": "每 5 個交易日（建議每週固定一天）", "mid": "每週調整 1/4 資金（每份抱約 4 週）",
               "long": "每 4 週調整 1/3 資金（每份抱約 12 週）"}
ALERT = {"short": (2.0, 0.07), "mid": (3.0, 0.10), "long": (4.0, 0.15)}   # (ATR 倍數, 最大跌幅)


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


@dataclass
class Plan:
    close: float
    buy_low: float          # 建議買進區下緣（拉回承接）
    buy_high: float         # 建議買進區上緣（開盤或盤中可掛的價位）
    chase: float            # 追價上限（開盤或盤中高於此價不追）
    alert: float            # 警戒價（跌破請重新檢視；模型回測不設停損）
    support: float          # 支撐參考
    resist: float           # 壓力參考
    atr_pct: float
    rsi: float
    bias20: float
    hot: bool               # 短線過熱（RSI>80 或 月線乖離>15%）
    base_from: float = np.nan   # v2.3.2 依今日參考價換算時，原本計畫的收盤價（未換算＝NaN）

    def as_dict(self):
        return self.__dict__.copy()


def trade_plan(ind: pd.DataFrame, horizon: str) -> Plan | None:
    """ind = ta.indicators(日K)。"""
    if ind is None or ind.empty:
        return None
    r = ind.iloc[-1]
    c = _f(r["close"])
    if not np.isfinite(c):
        return None
    a = _f(r.get("atr"))
    a = a if np.isfinite(a) and a > 0 else c * 0.02
    ap = a / c
    ma5, ma20, ma60 = _f(r.get("ma5")), _f(r.get("ma20")), _f(r.get("ma60"))
    lo20 = _f(ind["low"].tail(20).min())
    hi60 = _f(ind["high"].tail(60).max())
    bb_up = _f(r.get("bb_up"))
    buy_high = c * (1 + min(0.015, 0.3 * ap))
    pull = c - 1.0 * a
    if np.isfinite(ma5) and ma5 < c:
        pull = max(pull, ma5)
    buy_low = max(pull, c * 0.95)
    chase = c * (1 + min(0.035, 0.6 * ap))
    k_atr, cap = ALERT.get(horizon, (3.0, 0.10))
    alert = max(c - k_atr * a, c * (1 - cap))
    sup = [x for x in (ma20, lo20, ma60) if np.isfinite(x) and x < c]
    support = max(sup) if sup else c - 2 * a
    res = [x for x in (bb_up, hi60) if np.isfinite(x) and x > c * 1.005]
    resist = min(res) if res else c + 2 * a
    rs = _f(r.get("rsi"))
    bias = c / ma20 - 1 if np.isfinite(ma20) and ma20 > 0 else np.nan
    hot = bool((np.isfinite(rs) and rs > 80) or (np.isfinite(bias) and bias > 0.15))
    return Plan(c, round_tick(buy_low, "down"), round_tick(buy_high, "down"), round_tick(chase, "down"),
                round_tick(alert, "down"), round_tick(support, "down"), round_tick(resist, "up"), ap, rs, bias, hot)


def rebase(p: Plan | None, ref: float) -> Plan | None:
    """v2.3.2 盤前／盤中以「今天的參考價」為基準：
    計畫是用研究資料最後一天的收盤算的；若今天證交所的參考價（昨收；除權息日為除權息參考價）與它不同
    （除權息、或研究資料不是前一個交易日），所有價位依比例換算並重新對齊升降單位。相同時原樣回傳。"""
    r = _f(ref)
    if p is None or not np.isfinite(r) or r <= 0 or not np.isfinite(p.close) or p.close <= 0 or abs(r / p.close - 1) < 5e-4:
        return p
    k = r / p.close
    return Plan(r, round_tick(p.buy_low * k, "down"), round_tick(p.buy_high * k, "down"), round_tick(p.chase * k, "down"),
                round_tick(p.alert * k, "down"), round_tick(p.support * k, "down"), round_tick(p.resist * k, "up"),
                p.atr_pct, p.rsi, p.bias20, p.hot, base_from=p.close)


# ------------------------------------------------------------------ 盤中狀態
STATUS_STYLE = {"buy": "#2563eb", "dip": "#0891b2", "wait": "#d97706", "warn": "#dc2626", "lock": "#6b7280",
                "hold": "#7c3aed", "none": "#6b7280"}


STATUS_HELP = {"buy": "現價在建議買進區（或略高但未超過追價上限）→ 可分批進場",
               "dip": "現價回到拉回買點 → 適合承接／加碼", "wait": "現價高於追價上限 → 不追，等拉回",
               "warn": "跌破警戒價 → 空手暫緩；持有者重新檢視籌碼與基本面", "lock": "漲停鎖住 → 買不到不追",
               "hold": "排名仍在續抱門檻內 → 持有者續抱，空手者不新買", "none": "不在模型名單／非交易時段"}


def live_status(price: float, plan: Plan | None, role: str = "pick", limit_up: float = np.nan) -> tuple[str, str]:
    """role: pick(推薦名單) / keep(續抱門檻內，持有者續抱) / none(不在名單)。回傳 (代碼, 簡短狀態)。"""
    p = _f(price)
    if plan is None or not np.isfinite(p):
        return "none", "無報價"
    if np.isfinite(limit_up) and p >= limit_up - 1e-9:
        return "lock", "漲停不追"
    if p <= plan.alert:
        return "warn", "跌破警戒"
    if role == "none":
        return "none", "非模型名單"
    if role == "keep":
        return "hold", "續抱（不新買）"
    if p > plan.chase:
        return "wait", "等拉回"
    if p <= plan.buy_low:
        return "dip", "拉回買點"
    if p <= plan.buy_high:
        return "buy", "可進場"
    return "buy", "可進場（小量）"


def price_pos(price: float, plan: Plan | None) -> float:
    """v3.31 價位計的位置 0～1：0～0.35＝警戒價到買進區下緣（便宜）、0.35～0.65＝買進區、0.65～0.85＝到追價上限、0.85～1＝追價上限之上。"""
    p = _f(price)
    if plan is None or not np.isfinite(p):
        return np.nan
    lo, b0, b1, ch = float(plan.alert), float(plan.buy_low), float(plan.buy_high), float(plan.chase)

    def seg(x, a, b):
        return float(np.clip((x - a) / (b - a), 0, 1)) if b > a else 0.5
    if p <= b0:
        return 0.35 * seg(p, lo, b0)
    if p <= b1:
        return 0.35 + 0.30 * seg(p, b0, b1)
    if p <= ch:
        return 0.65 + 0.20 * seg(p, b1, ch)
    return 0.85 + 0.15 * seg(p, ch, ch * 1.05)


FIT = {"buy": ("適合（買進區內）", "#15803d"), "dip": ("便宜（拉回買點）", "#15803d"), "buy_s": ("略高・可小量", "#a16207"),
       "wait": ("偏高・等拉回", "#b45309"), "warn": ("跌破警戒", "#b91c1c"), "lock": ("漲停不追", "#b91c1c"), "none": ("無報價", "#64748b")}


def price_fit(price: float, plan: Plan | None, limit_up: float = np.nan) -> tuple[str, str, str]:
    """v3.14（同儕評審第 5 章）：「價格適合度」與「模型排名」分開——排名說明這檔值不值得買，價格適合度說明現在這個價位適不適合進場。
    回傳 (代碼, 中文, 顏色)；短線過熱另外加註。"""
    code, txt = live_status(price, plan, "pick", limit_up)
    if code == "buy" and "小量" in txt:
        code = "buy_s"
    lab, col = FIT.get(code, FIT["none"])
    if plan is not None and getattr(plan, "hot", False) and code in ("buy", "buy_s", "dip"):
        lab += "・短線過熱"
    return code, lab, col


def concentration(weights, groups) -> dict:
    """組合集中度：最大單檔比重、有效檔數（1／Σw²）、最大族群（依資金比重）。"""
    w = np.asarray([float(x) for x in weights], float)
    if not len(w) or w.sum() <= 0:
        return {}
    w = w / w.sum()
    g = pd.Series(w, index=list(groups)).groupby(level=0).agg(["sum", "size"]).sort_values("sum", ascending=False)
    return {"top_w": float(w.max()), "eff_n": float(1 / (w ** 2).sum()), "n": int(len(w)), "n_groups": int(len(g)),
            "top_group": str(g.index[0]), "top_group_w": float(g["sum"].iloc[0]), "top_group_n": int(g["size"].iloc[0])}


# ------------------------------------------------------------------ 籌碼短評
def _streak(x: pd.Series) -> int:
    """連續買超(+)/賣超(−)天數（最近一日起算）。"""
    v = np.sign(x.fillna(0).to_numpy())
    if len(v) == 0 or v[-1] == 0:
        return 0
    s = v[-1]
    n = 0
    for z in v[::-1]:
        if z != s:
            break
        n += 1
    return int(n * s)


def chip_summary(df: pd.DataFrame) -> dict:
    """三大法人、融資券、大戶（集保）短評。df = 日資料（未重組）。"""
    out = {"lines": [], "score": 0, "table": None, "tone": "中性"}
    if df is None or df.empty or "foreign" not in df:
        return out
    d = df.tail(260)
    rows = []
    for col, nm in (("foreign", "外資"), ("trust", "投信"), ("dealer", "自營商")):
        s = d[col].fillna(0)
        rows.append({"法人": nm, "今日(張)": s.iloc[-1], "近5日(張)": s.tail(5).sum(), "近20日(張)": s.tail(20).sum(),
                     "連續": _streak(s)})
    tot = d[["foreign", "trust", "dealer"]].fillna(0).sum(axis=1)
    rows.append({"法人": "三大法人合計", "今日(張)": tot.iloc[-1], "近5日(張)": tot.tail(5).sum(),
                 "近20日(張)": tot.tail(20).sum(), "連續": _streak(tot)})
    out["table"] = pd.DataFrame(rows)
    f5, t5, d5 = (rows[i]["近5日(張)"] for i in range(3))
    lines, sc = [], 0
    if f5 > 0 and t5 > 0 and d5 > 0:
        lines.append("三大法人近 5 日同步買超 → 籌碼偏多")
        sc += 2
    elif f5 < 0 and t5 < 0 and d5 < 0:
        lines.append("三大法人近 5 日同步賣超 → 籌碼偏空")
        sc -= 2
    elif f5 > 0 and t5 > 0:
        lines.append("外資、投信同步買超（自營商反向）")
        sc += 1
    elif f5 < 0 and t5 < 0:
        lines.append("外資、投信同步賣超")
        sc -= 1
    elif f5 < 0 < t5:
        lines.append("土洋對作：投信買、外資賣")
    elif t5 < 0 < f5:
        lines.append("土洋對作：外資買、投信賣")
    fs = rows[0]["連續"]
    if abs(fs) >= 3:
        lines.append(f"外資連續{'買' if fs > 0 else '賣'}超 {abs(fs)} 日")
        sc += 1 if fs > 0 else -1
    ts = rows[1]["連續"]
    if abs(ts) >= 3:
        lines.append(f"投信連續{'買' if ts > 0 else '賣'}超 {abs(ts)} 日")
        sc += 1 if ts > 0 else -1
    v20 = d["volume"].tail(20).sum()
    if v20 > 0:
        conc = tot.tail(20).sum() / v20
        out["conc20"] = conc
        if abs(conc) >= 0.05:
            lines.append(f"法人 20 日{'買' if conc > 0 else '賣'}超占成交量 {abs(conc):.0%}（{'主力進駐' if conc > 0 else '主力調節'}）")
    # 融資券（散戶＝猶豫者）
    if "mbal" in d and d["mbal"].notna().sum() > 25:
        mb = d["mbal"].ffill()
        c = d["close"]
        m20 = mb.iloc[-1] / mb.iloc[-21] - 1 if mb.iloc[-21] > 0 else np.nan
        p20 = c.iloc[-1] / c.iloc[-21] - 1
        out["m20"], out["p20"] = m20, p20
        out["mbal"] = float(mb.iloc[-1])
        if "sbal" in d:
            out["sbal"] = float(d["sbal"].ffill().iloc[-1])
        if np.isfinite(m20):
            if m20 > 0.05 and p20 < 0:
                lines.append(f"融資 20 日增 {m20:.0%} 但股價跌 → 散戶攤平、籌碼凌亂（股票流向猶豫者）")
                sc -= 1
            elif m20 < -0.05 and p20 > 0:
                lines.append(f"融資 20 日減 {-m20:.0%}、股價漲 → 籌碼沉澱（股票流向固執者）")
                sc += 1
            elif m20 > 0.15 and p20 > 0.10:
                lines.append(f"融資 20 日大增 {m20:.0%} 追價 → 留意過熱")
        if "mlimit" in d and d["mlimit"].iloc[-1] > 0:
            out["usage"] = mb.iloc[-1] / d["mlimit"].iloc[-1]
        if mb.iloc[-1] > 0 and "sbal" in d:
            ratio = d["sbal"].ffill().iloc[-1] / mb.iloc[-1]
            out["short_ratio"] = ratio
            if ratio > 0.3:
                lines.append(f"券資比 {ratio:.0%} 偏高（軋空題材／放空壓力並存）")
    # 大戶（集保，每週）
    if "big400" in d and d["big400"].notna().sum() >= 2:
        w = d["big400"].dropna()
        w = w[w.diff().fillna(1) != 0]                     # one value per published week
        if len(w) >= 2:
            ch = w.iloc[-1] - w.iloc[-2]
            out["big400"], out["big400_ch"] = w.iloc[-1], ch
            if ch >= 0.3:
                lines.append(f"大戶（≥400 張）持股 {w.iloc[-1]:.1f}%，較上週 +{ch:.1f}pp → 大戶加碼")
                sc += 1
            elif ch <= -0.3:
                lines.append(f"大戶（≥400 張）持股 {w.iloc[-1]:.1f}%，較上週 {ch:.1f}pp → 大戶減碼")
                sc -= 1
        elif len(w) == 1:
            out["big400"] = w.iloc[-1]
    out["lines"] = lines or ["籌碼無明顯方向"]
    out["score"] = sc
    out["tone"] = "偏多" if sc >= 2 else ("偏空" if sc <= -2 else "中性")
    return out


# ------------------------------------------------------------------ 資金配置
PROFILES = {
    "保守型": {"0050": 0.50, "mid": 0.20, "long": 0.30},
    "穩健型": {"0050": 0.20, "mid": 0.40, "long": 0.40},
    "積極型": {"short": 0.60, "long": 0.40},
}
PROFILE_NOTE = {
    "保守型": "一半放 0050 當核心，另一半用中、長線模型增強；每月看一次即可。",
    "穩健型": "中線＋長線為主、0050 兩成；每週花 10 分鐘調整中線的一份資金。",
    "積極型": "短線每週檢查換股＋長線抱趨勢；報酬與回撤都最大。",
}


def blend_nav(navs: dict, weights: dict, rebalance: str = "ME") -> pd.Series:
    """各子策略日淨值依權重組合，每月再平衡。navs: {'short'|'mid'|'long'|'0050': Series}."""
    keys = [k for k, w in weights.items() if w > 0 and k in navs]
    if not keys:
        return pd.Series(dtype=float)
    df = pd.concat({k: navs[k] for k in keys}, axis=1).dropna()
    rets = df.pct_change().fillna(0)
    w = np.array([weights[k] for k in keys], float)
    w = w / w.sum()
    val, hold = 1.0, w.copy()
    out = []
    months = df.index.to_period("M")
    for t in range(len(df)):
        if t > 0 and months[t] != months[t - 1]:
            hold = val * w
        hold = hold * (1 + rets.iloc[t].to_numpy())
        val = hold.sum()
        out.append(val)
    return pd.Series(out, index=df.index)


def stock_weights(n: int, horizon: str, weighting: str | None = None, vols=None) -> np.ndarray:
    """每檔資金比重，與回測一致：rank＝名次加權 1.5→0.5（v3.0 起三個期間都用；長線自 v1.x）、equal＝等權；
    rank_invvol＝名次加權 × 近 60 日波動倒數、單檔上限 2/n（v3.1 選用「回撤較小」分配，需要 vols）。
    weighting 沒給時依 v3.0 預設（三個期間都是 rank）。"""
    if n <= 0:
        return np.zeros(0)
    if weighting == "rank_invvol" and vols is not None and n > 1:
        v = np.asarray(vols, dtype=float)
        v = np.where(np.isfinite(v) & (v > 0), v, np.nanmedian(v) if np.isfinite(v).any() else 0.03)
        w = np.linspace(1.5, 0.5, n) / np.clip(v, 0.005, None)
        w = w / w.sum()
        cap = 2.0 / n
        for _ in range(20):                                   # 單檔上限：超出部分平均分給其他檔
            over = w > cap + 1e-12
            if not over.any():
                break
            extra = float((w[over] - cap).sum())
            w[over] = cap
            w[~over] += extra * w[~over] / w[~over].sum()
        return w
    if (weighting or "rank") in ("rank", "rank_invvol") and n > 1:          # rank_invvol 沒有波動資料 → 退回名次加權
        w = np.linspace(1.5, 0.5, n)
    else:
        w = np.ones(n)
    return w / w.sum()


def lots(amount: float, price: float) -> tuple[int, int]:
    """金額 → (整張, 零股)。"""
    if not (np.isfinite(price) and price > 0 and amount > 0):
        return 0, 0
    sh = int(amount // price)
    return sh // 1000, sh % 1000


# ------------------------------------------------------------------ v3.11 個股診斷：空手／持有的處理建議
HOLD_STYLE = {"add": "#2563eb", "hold": "#5b21b6", "trim": "#d97706", "sell": "#dc2626", "own": "#6b7280"}


def entry_advice(code: str, plan: Plan | None) -> str:
    """空手者：依 live_status 代碼給一句具體做法（價位取自交易計畫）。"""
    if plan is None:
        return "沒有報價或技術資料，先不動作。"
    p = lambda x: f"{x:,.2f}".rstrip("0").rstrip(".")          # noqa: E731
    return {"buy": f"可分批進場：買進區 {p(plan.buy_low)}～{p(plan.buy_high)}，高於 {p(plan.chase)} 不追。",
            "dip": f"回到拉回買點（{p(plan.buy_low)} 以下）：可以承接，分 2～3 批。",
            "wait": f"已高於追價上限 {p(plan.chase)}：不追，等拉回 {p(plan.buy_low)}～{p(plan.buy_high)}。",
            "warn": f"跌破警戒價 {p(plan.alert)}：空手先不買，等站回警戒價之上、或止跌訊號出現。",
            "lock": "漲停鎖住：買不到不追，明天再看。",
            "hold": "模型在續抱門檻內但不是推薦名單：空手不新買，等它進入推薦名單。",
            "none": "模型沒有推薦：空手不建議新買。"}.get(code, "先觀察。")


def holding_advice(px: float, cost: float, plan: Plan | None, model: str, entry_code: str = "") -> tuple[str, str, list[str]]:
    """持有者：model＝pick（推薦中）／keep（續抱門檻內）／out（跌出門檻或風控排除）／na（不在選股範圍）。
    第一層照模型規則（回測驗證過：排名在門檻內續抱、跌出門檻在檢查日換股；機械式停損在 v1.1 測試中拖累績效）；
    第二層是資金控管提醒（成本、損益、警戒價；未經回測，只是紀律）。回傳（代碼, 標題, 說明）。"""
    p = lambda x: f"{x:,.2f}".rstrip("0").rstrip(".")          # noqa: E731
    pnl = px / cost - 1 if (np.isfinite(_f(cost)) and cost > 0 and np.isfinite(_f(px))) else np.nan
    below = plan is not None and np.isfinite(_f(px)) and px <= plan.alert
    notes = []
    if model in ("pick", "keep"):
        code, head = "hold", "續抱"
        notes.append("模型排名仍在續抱門檻內 → 照模型規則續抱，等下次檢查日再看排名。")
        if model == "pick" and entry_code in ("buy", "dip") and not below:
            code, head = "add", "續抱，可在買進區小量加碼"
            notes.append(f"模型推薦中、現價在買進區：要加碼就在 {p(plan.buy_low)}～{p(plan.buy_high)} 分批，單檔不要超過資金的 15%。")
    elif model == "out":
        code, head = "sell", "下次檢查日換股"
        notes.append("模型排名已跌出續抱門檻（或被風控排除）→ 照模型規則在下次檢查日賣出、換成名單內的股票；不要攤平。")
    else:
        code, head = "own", "非模型標的，照自己的紀律"
        notes.append("成交量或規模不在模型選股範圍，模型不評分；建議依自己的停損停利紀律處理，或換成名單內的股票。")
    if below:
        notes.append(f"已跌破警戒價 {p(plan.alert)}：短期轉弱。模型回測不設停損（停損反而拖累績效），"
                     + ("仍在門檻內可續抱，但不要加碼；部位比計畫重的，先減回正常比例。" if model in ("pick", "keep")
                        else "已跌出門檻的這檔優先處理。"))
        if code == "hold":
            code, head = "trim", "續抱但不加碼（跌破警戒）"
    if np.isfinite(pnl):
        if pnl >= 0.295:
            notes.append(f"目前獲利 {pnl:+.0%}：" + ("模型轉弱，可先賣一半鎖住獲利。" if model in ("out", "na")
                                                   else f"續抱，可把心理停利線設在 {p(max(cost, plan.alert) if plan else cost)}（不讓大賺變小賺）。"))
            if model in ("out", "na"):
                code, head = "trim", "分批停利"
        elif pnl <= -0.195:
            notes.append(f"目前虧損 {pnl:+.0%}：" + ("模型也轉弱 → 停損換股，不要攤平。" if model in ("out", "na")
                                                   else "模型仍看好，但虧損已大：不加碼，確認單檔部位在資金的 10%～15% 以內。"))
            if model in ("out", "na"):
                code, head = "sell", "停損換股"
        elif pnl <= -0.095:
            notes.append(f"目前虧損 {pnl:+.0%}：" + ("模型轉弱，換股時一併處理，不攤平。" if model in ("out", "na") else "模型仍看好，續抱但不要攤平。"))
        else:
            notes.append(f"目前損益 {pnl:+.0%}：在正常波動範圍內。")
    return code, head, notes
