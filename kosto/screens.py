"""v3.44 線型選股（盤後選股：多方／空方）＋「線型的秘密」全市場回測＋模型 × 線型。

定義都寫在這裡（docs/v3.44_protocol.md 同一份），用還原權息後的日 K；股票池＝20 日均量 ≥ 300 張、股價 ≥ 10 元。
* 每一種線型都回測：訊號隔天開盤買、持有 5／20 個交易日、扣同日全池平均（超額）；t 值依日期分群；
  另外拆「前半段／後半段」看是否穩定，拆「大盤在 60 日線之上／之下」看是不是只在多頭市場有用。
* 模型 × 線型：過去兩年模型真的選出的名單裡，被偏空線型標到的股票是不是比較差、被偏多線型標到的是不是比較好；
  預先寫好的規則決定要不要開影子模型（不直接改選股模型）。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from . import techcard as TC

MIN_LOTS, MIN_PRICE, TOP_N = 300, 10.0, 30
FORWARD_FROM = "2026-12-16"

# key: (名稱, 方向 bull/bear, 分類, 白話說明)
SCREENS = {
    "s_flip_up": ("趨勢 K 轉多", "bull", "趨勢K", "多空力道（5MA 與 40MA 的差距）今天由負轉正：短期均線剛站上中期均線。"),
    "s_rank5": ("近 5 日強勢股", "bull", "強勢股", "近 5 日漲幅全市場前 30 名，而且站在月線之上。"),
    "s_rank10": ("近 10 日強勢股", "bull", "強勢股", "近 10 日漲幅全市場前 30 名，而且站在月線之上。"),
    "s_rank1": ("昨日強勢股", "bull", "強勢股", "最新一天漲幅全市場前 30 名（漲幅至少 4%）。"),
    "s_trust_buy": ("投信加碼（主動式 ETF 代理）", "bull", "投信", "投信近 5 日買超 ≥ 20 日均量的 3%，而且最新一天也買超。主動式 ETF 由投信操作，買進會算在投信買超。"),
    "s_bull_trend": ("多頭趨勢股", "bull", "趨勢", "中期均線（40MA）近 5 日上升 ≥ 1%，而且 5MA 在 40MA 之上。"),
    "s_surge": ("短線急漲股", "bull", "趨勢", "5MA 比 40MA 高 15% 以上，而且 5MA 還在上升。"),
    "s_boll_up": ("開布林強勢股", "bull", "布林", "布林通道從收窄張開（寬度 ≥ 近 20 日最窄的 1.5 倍），當天上漲 ≥ 3%、收在中線之上。"),
    "s_ma_break": ("突破均線", "bull", "均線", "收盤由月線下方站上月線，當天上漲 ≥ 2%。"),
    "s_near_ma20": ("股價在月線附近", "bull", "均線", "收盤離月線 2% 以內，而且月線還在上升（回測月線）。"),
    "s_vol_up": ("爆量上攻", "bull", "量", "成交量 ≥ 20 日均量 3 倍（且 ≥ 1,000 張），當天上漲 ≥ 3%。"),
    "s_flip_dn": ("趨勢 K 轉空", "bear", "趨勢K", "多空力道今天由正轉負：短期均線剛跌破中期均線。"),
    "s_weak5": ("近 5 日弱勢股", "bear", "弱勢股", "近 5 日跌幅全市場前 30 名，而且在月線之下。"),
    "s_trust_sell": ("投信減碼（主動式 ETF 代理）", "bear", "投信", "投信近 5 日賣超 ≥ 20 日均量的 3%，而且最新一天也賣超。"),
    "s_surge_fade": ("急漲轉弱股", "bear", "趨勢", "近 20 日漲幅 ≥ 20%，最新收盤卻跌破 5 日線（前一天還在 5 日線上）。"),
    "s_boll_dn": ("開布林弱勢股", "bear", "布林", "布林通道張開，當天下跌 ≥ 3%、收在中線之下。"),
    "s_ma_lose": ("跌破均線", "bear", "均線", "收盤由月線上方跌破月線，當天下跌 ≥ 2%。"),
    "s_vol_down": ("爆量下跌", "bear", "量", "成交量 ≥ 20 日均量 3 倍（且 ≥ 1,000 張），當天下跌 ≥ 3%。"),
}
SCREENS.update({                                      # v3.44 放風箏策略（kosto/kite.py；規則原文見 docs/v3.44_protocol.md 第七節）
    "s_k_w1": ("打工／上班族強勢", "bull", "策略", "大盤強風或陣風（上櫃看櫃買、上市看加權）；多頭排列（收盤 > 5 日 > 10 日 > 20 日線）；"
               "第 1～2 根紅 K（第 3 根以上不追）；月營收年增 ≥ 30% 或成交值前 100 名。打工 10:00 後、上班族 9:30 後進場。"),
    "s_k_w2": ("打工日拉回", "bull", "策略", "大盤強風或陣風；近 5 日曾多頭排列、近 20 日漲 ≥ 10% 的強勢股，今天拉回 5 日線附近"
               "（低點碰到 5 日線、收盤沒跌破 5 日線 2%、今天收跌）。分 2 筆。"),
    "s_k_o2": ("上班族週趨勢", "bull", "策略", "大盤強風循環；月線上升、收盤在月線上、週 MACD 柱 > 0；近 20 日漲幅 < 15%（還沒大漲）；"
               "今天拉回 5 日線附近或下跌 ≥ 2%。不追漲。"),
    "s_k_b": ("老闆型（營收成長）", "bull", "策略", "最新月營收年增 ≥ 30%（創新高最好）；股價在月線和季線之間；量縮、20 日整理平台或單日大跌 ≥ 5% 擇一；"
              "當天收黑或下跌（買綠不買紅）。依循環分批：強風 3～5 批、交界 5～10 批、無風 10～15 批。"),
})
for _k, (_nm, _bull) in TC.PATTERNS.items():          # K 棒型態也是線型選股的一類
    SCREENS["s_" + _k] = (_nm, "bull" if _bull else "bear", "K棒型態", "")
PATTERN_DESC = {
    "紅三兵": "連續三天收紅、每天實體 ≥1%，收盤和開盤一天比一天高。", "黑三兵": "連續三天收黑、每天實體 ≥1%，一天比一天低。",
    "長紅吞噬": "前一天收黑，今天長紅（≥2%）的實體把前一天整根包住。", "長黑吞噬": "前一天收紅，今天長黑（≥2%）把前一天整根包住。",
    "晨星": "長黑之後一根小實體（往下），再一根長紅收過第一天實體一半。", "夜星": "長紅之後一根小實體（往上），再一根長黑收破第一天實體一半。",
    "孤島晨星": "跳空往下的一根，隔天又跳空往上，中間那根像孤島（底部反轉）。", "孤島夜星": "跳空往上的一根，隔天又跳空往下（頭部反轉）。",
    "低檔長紅": "前一天在 60 日區間的低檔（≤30%），今天實體漲 ≥4% 的長紅。", "高檔長黑": "前一天在 60 日區間的高檔（≥70%），今天實體跌 ≥4% 的長黑。",
    "低檔槌子": "低檔出現長下影線（≥ 實體 2 倍）、幾乎沒有上影線的 K 棒：下面有人接。",
    "高檔吊人": "高檔出現同樣形狀（長下影線）的 K 棒：高檔有人在倒貨的警訊。",
    "一星二陽": "長紅、一根小星、再一根長紅收得更高：休息一天後續攻。", "一星二陰": "長黑、一根小星、再一根長黑收得更低：休息一天後續跌。",
}
for _k in list(SCREENS):
    if SCREENS[_k][2] == "K棒型態":
        nm = SCREENS[_k][0]
        SCREENS[_k] = (nm, SCREENS[_k][1], "K棒型態", PATTERN_DESC.get(nm, ""))
GROUPS = {"bull": ["策略", "趨勢K", "強勢股", "投信", "K棒型態", "趨勢", "布林", "均線", "量"],
          "bear": ["趨勢K", "弱勢股", "投信", "K棒型態", "趨勢", "布林", "均線", "量"]}
GROUP_ZH = {"策略": "放風箏策略（打工・上班族・老闆）", "趨勢K": "趨勢 K 轉向", "強勢股": "強勢股排行", "弱勢股": "弱勢股排行", "投信": "投信（主動式 ETF）", "K棒型態": "K 棒型態",
            "趨勢": "趨勢／急漲", "布林": "開布林", "均線": "均線", "量": "爆量"}


def _arr(B, key, cols=slice(None)):
    x = np.asarray(B.a[key][:, cols], float)
    if key in ("Q_O", "Q_H", "Q_L", "Q_C", "Q_RF"):
        x[~(x > 0)] = np.nan
    return x


def _adjusted(B, cols=slice(None)):
    C = _arr(B, "Q_C", cols)
    k = 1.0
    if "Q_RF" in B.a:
        from .ta import adjust_factor
        k = adjust_factor(C, _arr(B, "Q_RF", cols))
    return _arr(B, "Q_O", cols) * k, _arr(B, "Q_H", cols) * k, _arr(B, "Q_L", cols) * k, C * k


def _ret(C, n):
    out = np.full_like(C, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[n:] = C[n:] / C[:-n] - 1
    return out


def _xrank(X, pool, top: int, desc: bool = True) -> np.ndarray:
    """每一天在股票池內排名（前 top 名＝True）。"""
    Y = np.where(pool & np.isfinite(X), X, np.nan)
    if not desc:
        Y = -Y
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = pd.DataFrame(Y).rank(axis=1, ascending=False, method="first").to_numpy()
    return np.nan_to_num(r, nan=1e9) <= top


def market_inputs(B) -> dict:
    """全市場需要的排名與股票池（整個矩陣算一次，之後分批用）。"""
    _, _, _, C = _adjusted(B)
    V = np.asarray(B.a["Q_V"], float)
    vma = pd.DataFrame(V).rolling(20, min_periods=5).mean().to_numpy()
    pool = np.isfinite(C) & (np.nan_to_num(vma) >= MIN_LOTS) & (np.nan_to_num(_arr(B, "Q_C")) >= MIN_PRICE)
    ma20 = pd.DataFrame(C).rolling(20, min_periods=20).mean().to_numpy()
    with np.errstate(invalid="ignore"):
        above = C > ma20
    r1, r5, r10 = _ret(C, 1), _ret(C, 5), _ret(C, 10)
    out = {"pool": pool, "rank5": _xrank(r5, pool & above, TOP_N), "rank10": _xrank(r10, pool & above, TOP_N),
           "rank1": _xrank(r1, pool, TOP_N) & (np.nan_to_num(r1) >= 0.04),
           "weak5": _xrank(r5, pool & ~above, TOP_N, desc=False)}
    try:                                                      # v3.44 放風箏：大盤風度、成交值前 100
        from . import kite
        out.update(kite.market_arrays(B, pd.DatetimeIndex(B.meta["q_days"])))
    except Exception:  # noqa: BLE001
        pass
    return out


def conditions(B, cols, mk: dict) -> dict:
    """某一批股票（cols）的所有線型條件 [日, 股]。"""
    O, H, L, C = _adjusted(B, cols)
    V = np.asarray(B.a["Q_V"][:, cols], float)
    a = TC.matrix_indicators(O, H, L, C, V)
    cd = TC.conditions(a)
    out = {"s_" + k: cd[k] for k in TC.PATTERNS}
    pw = a["power"]
    out["s_flip_up"], out["s_flip_dn"] = cd["power_up"], cd["power_dn"]
    for k in ("rank5", "rank10", "rank1"):
        out["s_" + k] = mk[k][:, cols]
    out["s_weak5"] = mk["weak5"][:, cols]
    ma5, ma20, ma40 = a["ma5"], a["ma20"], a["ma40"]
    lag = TC.lag
    r1, r20 = _ret(C, 1), _ret(C, 20)
    gt, lt = TC._gt, TC._lt
    with np.errstate(invalid="ignore", divide="ignore"):
        out["s_bull_trend"] = gt(ma40, lag(ma40, 5) * 1.01) & gt(ma5, ma40)
        out["s_surge"] = gt(ma5, ma40 * 1.15) & gt(ma5, lag(ma5))
        sd = pd.DataFrame(C).rolling(20, min_periods=20).std(ddof=0).to_numpy()
        width = 4 * sd / ma20
        wmin = pd.DataFrame(width).shift(1).rolling(20, min_periods=10).min().to_numpy()
        opening = gt(width, wmin * 1.5)
        out["s_boll_up"] = opening & gt(r1, 0.03) & gt(C, ma20)
        out["s_boll_dn"] = opening & lt(r1, -0.03) & lt(C, ma20)
        out["s_ma_break"] = gt(C, ma20) & ~gt(lag(C), lag(ma20)) & gt(r1, 0.02)
        out["s_ma_lose"] = lt(C, ma20) & ~lt(lag(C), lag(ma20)) & lt(r1, -0.02)
        out["s_near_ma20"] = lt(np.abs(C / ma20 - 1), 0.02) & gt(ma20, lag(ma20, 5))
        out["s_surge_fade"] = gt(r20, 0.20) & lt(C, ma5) & ~lt(lag(C), lag(ma5))
        vma20 = pd.DataFrame(V).shift(1).rolling(20, min_periods=5).mean().to_numpy()
        spike = gt(V, vma20 * 3) & gt(V, 1000)
        out["s_vol_up"] = spike & gt(r1, 0.03)
        out["s_vol_down"] = spike & lt(r1, -0.03)
        if "Q_TR" in B.a:
            TR = np.nan_to_num(np.asarray(B.a["Q_TR"][:, cols], float))
            t5 = pd.DataFrame(TR).rolling(5, min_periods=5).sum().to_numpy()
            vm = pd.DataFrame(V).rolling(20, min_periods=5).mean().to_numpy()
            out["s_trust_buy"] = gt(t5, 0.03 * vm) & gt(TR, 0)
            out["s_trust_sell"] = lt(t5, -0.03 * vm) & lt(TR, 0)
        else:
            out["s_trust_buy"] = out["s_trust_sell"] = np.zeros_like(C, dtype=bool)
    if "kite_ok_twse" in mk:
        try:
            from . import kite
            kc = kite.conditions(a, mk, cols, B)
            for k in ("k_w1", "k_w2", "k_o2", "k_b"):
                out["s_" + k] = kc[k]
            out["_yoy"], out["_redk"] = kc["_yoy"], kc["_redk"]
        except Exception:  # noqa: BLE001
            pass
    pool = mk["pool"][:, cols]
    for k in SCREENS:
        out[k] = np.asarray(out.get(k, np.zeros_like(C, dtype=bool)), bool) & pool
    out["_power"], out["_close"], out["_r1"], out["_r5"] = pw, C, r1, _ret(C, 5)
    return out


# ------------------------------------------------------------------ 今日焦點（盤後）與最新名單
def focus_tag(ind: pd.DataFrame, row: dict | None) -> tuple[str, str]:
    """今日焦點（盤後，v3.44）。ind＝還原權息後的日 K 指標（close/ma5/ma20），row＝最新一天的法人與成交量。
    優先順序：資料期間新高／新低（約兩年）→ 一年新高／新低 → 外資／投信／自營搶或拋（≥5% 成交量）→ 法人合計搶拋（≥10%）
    → 上／破月線 → 上／破週線 → 焦點不明。"""
    if ind is None or len(ind) < 6:
        return TC.focus_of(row)
    c = ind["close"].to_numpy(float)
    x = c[-1]
    if np.isfinite(x):
        past = c[:-1][np.isfinite(c[:-1])]
        if len(past) >= 480:
            if x >= past.max():
                return "兩年新高", "up"
            if x <= past.min():
                return "兩年新低", "dn"
        if len(past) >= 240:
            p1 = past[-250:]
            if x >= p1.max():
                return "一年新高", "up"
            if x <= p1.min():
                return "一年新低", "dn"
    txt, kind = TC.focus_of(row)
    if txt != "焦點不明":
        return txt, kind
    row = row or {}
    v = row.get("volume")
    tot = sum(float(np.nan_to_num(row.get(k, 0) or 0)) for k in ("foreign", "trust", "dealer"))
    if v and np.isfinite(v) and v > 0 and abs(tot) >= 100 and abs(tot) / v >= 0.10:
        return ("法人搶" if tot > 0 else "法人拋"), ("up" if tot > 0 else "dn")
    for col, up, dn in (("ma20", "上月線", "破月線"), ("ma5", "上週線", "破週線")):
        if col not in ind:
            continue
        m = ind[col].to_numpy(float)
        if all(np.isfinite(z) for z in (c[-1], c[-2], m[-1], m[-2])):
            if c[-1] > m[-1] and c[-2] <= m[-2]:
                return up, "up"
            if c[-1] < m[-1] and c[-2] >= m[-2]:
                return dn, "dn"
    return "焦點不明", ""


class _View:
    """只取最後 rows 天的輕量版 Bundle（App 裡算最新名單用，記憶體小很多）。"""
    KEYS = ("Q_O", "Q_H", "Q_L", "Q_C", "Q_V", "Q_RF", "Q_TR", "Q_FI", "Q_DL", "Q_MKT", "Q_TAIEX")

    def __init__(self, B, rows: int):
        self.a = {k: B.a[k][-rows:] for k in self.KEYS if k in B.a}
        if "REV_M" in B.a:
            self.a["REV_M"] = B.a["REV_M"]
        self.tickers = B.tickers
        self.meta = {"q_days": list(B.meta.get("q_days", []))[-rows:]}
        for k in ("boards", "rev_ym", "q_mkt_cols"):
            if k in B.meta:
                self.meta[k] = B.meta[k]


def latest(B, chunk: int = 300, rows: int = 0) -> dict:
    """最新一天：每個線型的名單（含排序用的數字）＋每檔股票所在的線型。只用最後 rows 天（60 日區間、40MA、20 日量都夠）。"""
    if not all(k in B.a for k in ("Q_O", "Q_H", "Q_L", "Q_C", "Q_V")):
        return {}
    if rows and B.a["Q_C"].shape[0] > rows:
        B = _View(B, rows)
    N = B.a["Q_C"].shape[1]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mk = market_inputs(B)
        members = {k: [] for k in SCREENS}
        for c0 in range(0, N, chunk):
            cols = slice(c0, min(N, c0 + chunk))
            cd = conditions(B, cols, mk)
            for k in SCREENS:
                for jj in np.flatnonzero(cd[k][-1]):
                    j = c0 + int(jj)
                    m_ = {"j": j, "ticker": B.tickers[j], "r1": float(cd["_r1"][-1, jj]),
                          "r5": float(cd["_r5"][-1, jj]), "power": float(cd["_power"][-1, jj])}
                    if "_yoy" in cd:
                        m_["yoy"], m_["redk"] = float(cd["_yoy"][-1, jj]), int(cd["_redk"][-1, jj])
                    members[k].append(m_)
            del cd
    by_stock = {}
    for k, ms in members.items():
        if k == "s_k_b":                                                     # 老闆型：營收年增高的排前面
            ms.sort(key=lambda m: -(m.get("yoy") if np.isfinite(m.get("yoy", np.nan)) else -9))
            for m in ms:
                by_stock.setdefault(m["ticker"], []).append(k)
            continue
        key = "r5" if k in ("s_rank5", "s_weak5", "s_rank10") else "r1"
        sgn = -1 if SCREENS[k][1] == "bull" else 1                          # 偏多：漲最多的排前面；偏空：跌最多的排前面
        ms.sort(key=lambda m, key=key, sgn=sgn: sgn * m[key] if np.isfinite(m[key]) else 9)
        for m in ms:
            by_stock.setdefault(m["ticker"], []).append(k)
    days = list(B.meta.get("q_days", []))
    return {"date": str(days[-1])[:10] if days else "", "members": members, "by_stock": by_stock,
            "counts": {k: len(v) for k, v in members.items()}}


# ------------------------------------------------------------------ 線型的秘密：全市場回測
def _t_from_days(sm: np.ndarray, cn: np.ndarray) -> tuple[float, int]:
    ok = cn > 0
    if ok.sum() < 3:
        return np.nan, int(ok.sum())
    dm = sm[ok] / cn[ok]
    se = dm.std(ddof=1) / np.sqrt(len(dm))
    return (float(dm.mean() / se) if se > 0 else np.nan), int(ok.sum())


def stats(B, horizons=(5, 20), chunk: int = 300) -> dict:
    """全市場回測。分批計算、每個線型只累計「每天的總和／個數／上漲數」，記憶體很小（App 裡也能算）。"""
    need = ("Q_O", "Q_H", "Q_L", "Q_C", "Q_V")
    if not all(x in B.a for x in need):
        return {}
    days = list(B.meta.get("q_days", []))
    D, N = B.a["Q_C"].shape
    res = {"from": str(days[0])[:10] if days else "", "to": str(days[-1])[:10] if days else "", "horizons": list(horizons),
           "min_lots": MIN_LOTS, "rows": {}}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mk = market_inputs(B)
        Craw, Oraw = _arr(B, "Q_C"), _arr(B, "Q_O")
        RF = _arr(B, "Q_RF") if "Q_RF" in B.a else np.full_like(Craw, np.nan)
        X = {}
        for h in horizons:
            F = TC._fwd(Oraw, Craw, RF, h)
            Fm = np.where(mk["pool"] & np.isfinite(F), F, np.nan)
            X[h] = (Fm - np.nanmean(Fm, axis=1, keepdims=True)).astype(np.float32)
            del F, Fm
        del Craw, Oraw, RF
        mkt = None
        if "Q_TAIEX" in B.a:
            tx = pd.Series(np.asarray(B.a["Q_TAIEX"], float).ravel()[:D])
            mkt = (tx > tx.rolling(60, min_periods=40).mean()).to_numpy()
        acc = {k: {h: np.zeros((3, D)) for h in horizons} for k in SCREENS}      # 每天：總和、個數、上漲個數
        for c0 in range(0, N, chunk):
            cols = slice(c0, min(N, c0 + chunk))
            cd = conditions(B, cols, mk)
            for k in SCREENS:
                for h in horizons:
                    xh = X[h][:, cols]
                    m = cd[k] & np.isfinite(xh)
                    if m.any():
                        z = np.where(m, xh, 0.0)
                        acc[k][h][0] += z.sum(axis=1)
                        acc[k][h][1] += m.sum(axis=1)
                        acc[k][h][2] += (m & (z > 0)).sum(axis=1)
            del cd
    half = np.arange(D) < D // 2
    for k, (nm, side, grp, desc) in SCREENS.items():
        row = {"name": nm, "side": side, "group": grp, "desc": desc, "bull": side == "bull"}
        for h in horizons:
            sm, cn, up = acc[k][h]
            n = int(cn.sum())
            row[f"n{h}"] = n
            if n < 30:
                for f in ("ex", "hit", "t", "ex_a", "ex_b", "t_a", "t_b", "ex_up", "ex_dn"):
                    row[f"{f}{h}"] = np.nan
                continue
            row[f"ex{h}"], row[f"hit{h}"] = float(sm.sum() / n), float(up.sum() / n)
            row[f"t{h}"], row[f"days{h}"] = _t_from_days(sm, cn)
            sels = [("a", half), ("b", ~half)] + ([("up", mkt), ("dn", ~mkt)] if mkt is not None else [])
            for tag, sel in sels:
                cs = cn[sel].sum()
                row[f"ex_{tag}{h}"] = float(sm[sel].sum() / cs) if cs >= 15 else np.nan
                if tag in ("a", "b"):
                    row[f"t_{tag}{h}"] = _t_from_days(np.where(sel, sm, 0), np.where(sel, cn, 0))[0] if cs >= 15 else np.nan
            if mkt is None:
                row[f"ex_up{h}"] = row[f"ex_dn{h}"] = np.nan
        res["rows"][k] = row
    return res


def verdict(row: dict, h: int = 20) -> tuple[str, str]:
    """預先寫好的判讀：方向對、t ≥ 2、前後兩半同方向 → 有參考價值；只有大盤某一邊對 → 註明；方向反 → 方向相反。"""
    ex, t = row.get(f"ex{h}"), row.get(f"t{h}")
    if ex is None or not np.isfinite(ex) or t is None or not np.isfinite(t):
        return "樣本不足", "#64748b"
    sgn = 1 if row.get("bull") else -1
    a, b = row.get(f"ex_a{h}", np.nan), row.get(f"ex_b{h}", np.nan)
    stable = np.isfinite(a) and np.isfinite(b) and a * sgn > 0 and b * sgn > 0
    if ex * sgn > 0 and t * sgn >= 2 and stable:
        return "有參考價值", "#15803d"
    if ex * sgn < 0 and t * sgn <= -2:
        return "方向相反", "#b91c1c"
    up, dn = row.get(f"ex_up{h}", np.nan), row.get(f"ex_dn{h}", np.nan)
    if np.isfinite(up) and np.isfinite(dn) and (up * sgn > 0.005) != (dn * sgn > 0.005):
        return "只在" + ("多頭" if up * sgn > dn * sgn else "空頭") + "市場有用", "#a16207"
    return "跟擲硬幣差不多", "#64748b"


# ------------------------------------------------------------------ 模型 × 線型
GATE_DIFF, GATE_T = 0.003, 2.0


def overlay(B, setups: dict, chunk: int = 300) -> dict:
    """setups＝{h: (tranches, H)}。歷史名單裡：被偏空／偏多線型標到的股票表現如何；「排除偏空線型」濾網的效果。
    判定（v3.44 預先寫好）：濾網讓每份名單平均多 ≥0.3 個百分點、前後兩半都為正、t（依重疊打折）≥2 → 開影子模型前瞻追蹤；否則不採用。"""
    if not all(x in B.a for x in ("Q_O", "Q_C", "Q_V")) or "q_days" not in B.meta:
        return {}
    qd = pd.DatetimeIndex(B.meta["q_days"])
    days = pd.DatetimeIndex(B.days)
    pos = {int(p): k for k, p in enumerate(days.get_indexer(qd)) if p >= 0}
    sp = np.asarray(B.sig_pos, int)
    tix = {t: j for j, t in enumerate(B.tickers)}
    N = B.a["Q_C"].shape[1]
    out = {"gate": {"diff": GATE_DIFF, "t": GATE_T}, "forward_from": FORWARD_FROM}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mk = market_inputs(B)
        flags = {}
        for c0 in range(0, N, chunk):
            cols = slice(c0, min(N, c0 + chunk))
            cd = conditions(B, cols, mk)
            for k in SCREENS:
                flags.setdefault(k, np.zeros((len(qd), N), bool))[:, cols] = cd[k]
            del cd
        Craw, Oraw = _arr(B, "Q_C"), _arr(B, "Q_O")
        RF = _arr(B, "Q_RF") if "Q_RF" in B.a else np.full_like(Craw, np.nan)
        bear = np.zeros((len(qd), N), bool)
        bull = np.zeros((len(qd), N), bool)
        for k, (_, side, _, _) in SCREENS.items():
            (bear if side == "bear" else bull)[...] |= flags[k]
        for h, (tr, H) in setups.items():
            try:
                F = TC._fwd(Oraw, Craw, RF, int(H))
                Fm = np.where(mk["pool"] & np.isfinite(F), F, np.nan)
                X = Fm - np.nanmean(Fm, axis=1, keepdims=True)
                rows = []
                for _, r in tr.iterrows():
                    i = int(r["i"])
                    s = pos.get(int(sp[i])) if i < len(sp) else None
                    if s is None or s < 60 or s + int(H) + 1 >= len(qd):
                        continue
                    js = [tix[t] for t in r["picks"] if t in tix]
                    for j in js:
                        x = X[s, j]
                        if not np.isfinite(x):
                            x = F[s, j] - np.nanmean(Fm[s]) if np.isfinite(F[s, j]) else np.nan
                        if not np.isfinite(x):
                            continue
                        rows.append({"i": i, "date": qd[s], "j": j, "x": float(x), "bear": bool(bear[s, j]), "bull": bool(bull[s, j]),
                                     **{k: bool(flags[k][s, j]) for k in SCREENS}})
                df = pd.DataFrame(rows)
                if df.empty:
                    out[h] = {"n": 0}
                    continue
                out[h] = _overlay_summary(df, int(H), sp)
            except Exception as e:  # noqa: BLE001
                out[h] = {"error": f"{type(e).__name__}: {e}"}
    return out


def _overlay_summary(df: pd.DataFrame, H: int, sp) -> dict:
    step = max(1, int(np.median(np.diff(sorted(df["i"].unique())))) if df["i"].nunique() > 1 else 5)
    shrink = np.sqrt(min(1.0, step / max(H, 1)))                # 名單重疊 → t 值打折
    per = []
    for i, g in df.groupby("i"):
        keep = g[~g["bear"]]
        per.append({"i": i, "date": g["date"].iloc[0], "orig": g["x"].mean(), "filt": keep["x"].mean() if len(keep) else 0.0,
                    "n": len(g), "n_bear": int(g["bear"].sum())})
    P = pd.DataFrame(per).sort_values("i")
    P["diff"] = P["filt"] - P["orig"]
    half = len(P) // 2
    d = P["diff"].to_numpy()
    t = float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) * shrink) if len(d) > 2 and d.std(ddof=1) > 0 else np.nan
    a, b = float(P["diff"].iloc[:half].mean()) if half else np.nan, float(P["diff"].iloc[half:].mean()) if len(P) - half else np.nan
    fwd = P[P["date"] >= pd.Timestamp(FORWARD_FROM)]
    passed = bool(np.isfinite(t) and d.mean() >= GATE_DIFF and t >= GATE_T and a > 0 and b > 0)
    by = []
    for k, (nm, side, grp, _) in SCREENS.items():
        m = df[k]
        if m.sum() < 5:
            continue
        xin, xout = df.loc[m, "x"], df.loc[~m, "x"]
        by.append({"key": k, "name": nm, "side": side, "n": int(m.sum()), "ex_in": float(xin.mean()), "ex_out": float(xout.mean()),
                   "gap": float(xin.mean() - xout.mean()), "hit_in": float((xin > 0).mean())})
    return {"n_lists": int(len(P)), "n_picks": int(len(df)), "share_bear": float(df["bear"].mean()), "share_bull": float(df["bull"].mean()),
            "ex_bear": float(df.loc[df["bear"], "x"].mean()) if df["bear"].any() else np.nan,
            "ex_clean": float(df.loc[~df["bear"], "x"].mean()) if (~df["bear"]).any() else np.nan,
            "ex_bull": float(df.loc[df["bull"], "x"].mean()) if df["bull"].any() else np.nan,
            "filter": {"orig": float(P["orig"].mean()), "filt": float(P["filt"].mean()), "diff": float(d.mean()), "t": t,
                       "half_a": a, "half_b": b, "pass": passed, "since": str(P["date"].min().date()),
                       "fwd_n": int(len(fwd)), "fwd_diff": float(fwd["diff"].mean()) if len(fwd) else np.nan},
            "by_screen": sorted(by, key=lambda r: r["gap"])}


def overlay_verdict(o: dict) -> str:
    f = (o or {}).get("filter") or {}
    if not f:
        return ""
    if f.get("pass"):
        return (f"「排除偏空線型」濾網：每份名單平均 {f['diff'] * 100:+.2f} 個百分點（t={f['t']:.1f}，前後兩半都為正）→ 依預先寫好的規則，"
                "開影子模型前瞻追蹤 120 個交易日，勝過才考慮改模型。")
    return (f"「排除偏空線型」濾網：每份名單平均 {f['diff'] * 100:+.2f} 個百分點（t={f['t']:.1f}；前半 {f['half_a'] * 100:+.2f}、後半 {f['half_b'] * 100:+.2f}）"
            "→ 沒有通過預先寫好的門檻（≥ +0.3 個百分點、t ≥ 2、前後兩半都為正），模型不改。")
