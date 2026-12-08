"""v3.35 跌深反彈的績優股（docs/v3.35_protocol.md；只顯示、不進選股模型）。

三道門檻（同一天、同一份資料包，條件在看結果之前寫好）：
1. 績優（品質）：ROE、EPS 年增、營收 3 個月年增三項的全市場百分位平均 ≥ 0.55，且 ROE 百分位 ≥ 0.4（有在賺錢），
   市值在研究範圍的前 50%（避開太小、太冷門的股票）。
2. 跌深：距 60 日最高收盤跌 ≥ 15%，或近 20 日跌 ≥ 10%。
3. 開始反彈（可關掉）：從近 10 日最低收盤反彈 ≥ 3%，而且最近一天沒有再創 10 日新低。
排序：品質分數 × 0.5 ＋ 跌深程度（百分位）× 0.5。

歷史檢驗（同一套規則、每個換股日）：之後 5／20／60 個交易日的平均超額（相對研究範圍等權平均）與勝率，
並和「只看跌深」「跌深＋績優（不看反彈）」比較——判斷「績優」與「反彈訊號」有沒有幫上忙。
判定（預先寫好）：「跌深＋績優＋反彈」20 日平均超額 > 0、勝率 > 50%、有效換股日 ≥ 30 → 「歷史支持」；否則「歷史不支持／樣本不足」。

v3.37（docs/v3.37_protocol.md）：使用者要求「除了跌深，也要看預期績效、業績成長、展望」→ 加一道「展望佳」門檻：
展望分數（獲利上修、營收驚喜、營收成長加速、營收年增相對同業、營收創新高、EPS 年增的百分位平均，kosto.holdcheck.outlook）≥ 0.6。
新增兩個變體「跌深＋績優＋展望佳」「…＋開始反彈」，排序＝品質、展望、跌深程度各三分之一；判定沿用同一套門檻（看 …＋展望佳＋開始反彈 的 20 日）。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

RULE = {"q_min": 0.55, "roe_min": 0.40, "cap_top": 0.50, "dd60": -0.15, "ret20": -0.10, "bounce": 0.03, "min_dates": 30}
QUALITY = ("f_roe", "f_eps_yoy", "f_rev_yoy3")
VARIANTS = [("drop", "只看跌深"), ("drop_q", "跌深＋績優"), ("drop_q_b", "跌深＋績優＋開始反彈"),
            ("drop_q_g", "跌深＋績優＋展望佳"), ("drop_q_g_b", "跌深＋績優＋展望佳＋開始反彈")]          # v3.37 後兩個
OUT_MIN = 0.6


def price_index(R: np.ndarray) -> np.ndarray:
    """日報酬 → 還原價格指數（沒交易的日子當 0%）。"""
    return np.cumprod(1 + np.nan_to_num(np.asarray(R, float), nan=0.0), axis=0)


def features(P: np.ndarray, i: int) -> dict:
    """第 i 個交易日：距 60 日高、近 20 日、距 10 日低、是否創 10 日新低。"""
    lo = max(0, i - 59)
    px = P[i]
    hi60 = P[lo:i + 1].max(axis=0)
    r20 = px / P[i - 20] - 1 if i >= 20 else np.full(px.shape, np.nan)
    lo10 = P[max(0, i - 9):i + 1].min(axis=0)
    prev_lo = P[max(0, i - 9):i].min(axis=0) if i >= 1 else px
    return {"dd60": px / hi60 - 1, "ret20": r20, "bounce": px / lo10 - 1, "newlow": px <= prev_lo * (1 + 1e-9)}


def quality(U_k: np.ndarray, factors: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """(品質分數 0～1, ROE 百分位)；U＝uint16 百分位（0＝缺）。"""
    warnings.filterwarnings("ignore", "Mean of empty slice")
    cols = []
    for f in QUALITY:
        if f in factors:
            x = U_k[:, factors.index(f)].astype(float)
            cols.append(np.where(x > 0, (x - 1) / 65534, np.nan))
    if not cols:
        n = U_k.shape[0]
        return np.full(n, np.nan), np.full(n, np.nan)
    M = np.vstack(cols)
    ok = np.isfinite(M).sum(axis=0)
    q = np.where(ok >= 2, np.nanmean(np.where(np.isfinite(M), M, np.nan), axis=0), np.nan) if M.size else np.full(U_k.shape[0], np.nan)
    roe = cols[0] if QUALITY[0] in factors else np.full(U_k.shape[0], np.nan)
    return q, roe


def _outlook(B, k):
    from .holdcheck import outlook
    return outlook(B.a["U"][k], list(B.factors))[0]


def screen(feat: dict, q: np.ndarray, roe: np.ndarray, cap: np.ndarray, elig: np.ndarray, rule: dict = RULE, out: np.ndarray | None = None) -> dict:
    """各變體的布林遮罩＋排序分數（out＝展望分數；沒有就當沒資料）。"""
    capr = pd.Series(np.where(elig & np.isfinite(cap), cap, np.nan)).rank(pct=True, ascending=False).to_numpy()
    big = np.isfinite(capr) & (capr <= rule["cap_top"])
    drop = elig & ((np.nan_to_num(feat["dd60"], nan=0) <= rule["dd60"]) | (np.nan_to_num(feat["ret20"], nan=0) <= rule["ret20"]))
    good = (np.nan_to_num(q, nan=0) >= rule["q_min"]) & (np.nan_to_num(roe, nan=0) >= rule["roe_min"]) & big
    bounce = (np.nan_to_num(feat["bounce"], nan=0) >= rule["bounce"]) & ~feat["newlow"]
    depth = pd.Series(np.where(drop, -np.fmin(np.nan_to_num(feat["dd60"], nan=0), np.nan_to_num(feat["ret20"], nan=0)), np.nan)).rank(pct=True).to_numpy()
    score = 0.5 * np.nan_to_num(q, nan=0) + 0.5 * np.nan_to_num(depth, nan=0)
    o = np.full(len(q), np.nan) if out is None else np.asarray(out, float)
    bright = np.nan_to_num(o, nan=0) >= OUT_MIN
    score_g = (np.nan_to_num(q, nan=0) + np.nan_to_num(o, nan=0) + np.nan_to_num(depth, nan=0)) / 3
    return {"drop": drop, "drop_q": drop & good, "drop_q_b": drop & good & bounce, "drop_q_g": drop & good & bright,
            "drop_q_g_b": drop & good & bright & bounce, "score": score, "score_g": score_g, "good": good, "bounce": bounce, "outlook": o}


def latest(B, top: int = 20, need_bounce: bool = True, rule: dict = RULE, use_outlook: bool = False) -> list[dict]:
    """最新一天的清單（用最新一個換股日的因子百分位＋最新一天的價格）。"""
    R = B.a["R"]
    P = price_index(R)
    i = len(B.days) - 1
    feat = features(P, i)
    k = len(B.sig_dates) - 1
    q, roe = quality(B.a["U"][k], list(B.factors))
    cap = B.a["MCAP"][k].astype(float)
    elig = B.a["TRADE"][k].astype(bool) if "TRADE" in B.a else np.isfinite(cap)
    sc = screen(feat, q, roe, cap, elig, rule, _outlook(B, k))
    key = ("drop_q_g" if use_outlook else "drop_q") + ("_b" if need_bounce else "")
    m = sc[key]
    score = sc["score_g"] if use_outlook else sc["score"]
    idx = np.where(m)[0]
    idx = idx[np.argsort(-score[idx])][:top]
    names, sectors, tick = B.meta.get("names") or [], B.meta.get("sectors") or [], list(B.tickers)
    rk = B.a["RANKS"] if "RANKS" in B.a else None
    out = []
    for j in idx:
        out.append({"j": int(j), "ticker": tick[j], "name": names[j] if j < len(names) else tick[j], "sector": sectors[j] if j < len(sectors) else "",
                    "dd60": float(feat["dd60"][j]), "ret20": float(feat["ret20"][j]), "bounce": float(feat["bounce"][j]),
                    "quality": float(q[j]), "roe_pct": float(roe[j]), "score": float(score[j]), "bounced": bool(sc["bounce"][j]),
                    "outlook": float(sc["outlook"][j]),
                    "rsi": float(B.a["RSI14"][k][j]) if "RSI14" in B.a else np.nan,
                    "model_rank": int(rk[0, k, j]) if rk is not None and rk[0, k, j] > 0 else None})
    return out


def counts(B, rule: dict = RULE) -> dict:
    """最新一天各階段的檔數（漏斗）。"""
    P = price_index(B.a["R"])
    feat = features(P, len(B.days) - 1)
    k = len(B.sig_dates) - 1
    q, roe = quality(B.a["U"][k], list(B.factors))
    cap = B.a["MCAP"][k].astype(float)
    elig = B.a["TRADE"][k].astype(bool) if "TRADE" in B.a else np.isfinite(cap)
    sc = screen(feat, q, roe, cap, elig, rule, _outlook(B, k))
    return {"universe": int(elig.sum()), **{v: int(sc[v].sum()) for v, _ in VARIANTS}}


def backtest(B, rule: dict = RULE, horizons=(("5 日", 0), ("20 日", 1), ("60 日", 2)), min_n: int = 3) -> dict:
    """每個換股日套用同一套規則 → 之後 5／20／60 日的平均超額（相對等權平均）、勝率、有效換股日數。
    FWD＝[期間, 換股日, 股票] 的之後報酬（隔日開盤進場，含交易成本前的原始報酬）。"""
    warnings.filterwarnings("ignore", "Mean of empty slice")
    FWD = B.a["FWD"]
    P = price_index(B.a["R"])
    pos = np.asarray(B.sig_pos, int)
    out = {v: {} for v, _ in VARIANTS}
    per_date = {v: [] for v, _ in VARIANTS}
    for k, i in enumerate(pos):
        if i < 60:
            continue
        feat = features(P, i)
        q, roe = quality(B.a["U"][k], list(B.factors))
        cap = B.a["MCAP"][k].astype(float)
        elig = B.a["TRADE"][k].astype(bool) if "TRADE" in B.a else np.isfinite(cap)
        sc = screen(feat, q, roe, cap, elig, rule, _outlook(B, k))
        for v, _ in VARIANTS:
            m = sc[v]
            row = {"date": B.sig_dates[k], "n": int(m.sum())}
            for hz, h in horizons:
                f = FWD[h, k].astype(float)
                base = np.nanmean(np.where(elig, f, np.nan))
                sel = f[m & np.isfinite(f)]
                row[hz] = float(np.nanmean(sel) - base) if len(sel) >= min_n and np.isfinite(base) else np.nan
            per_date[v].append(row)
    for v, _ in VARIANTS:
        df = pd.DataFrame(per_date[v])
        if df.empty:
            out[v] = {hz: {"mean": np.nan, "hit": np.nan, "dates": 0} for hz, _ in horizons}
            continue
        out[v] = {hz: {"mean": float(df[hz].mean()), "hit": float((df[hz].dropna() > 0).mean()) if df[hz].notna().any() else np.nan,
                       "dates": int(df[hz].notna().sum())} for hz, _ in horizons}
        out[v]["avg_n"] = float(df["n"].mean())
    out["verdict"] = verdict(out)
    out["verdict_g"] = verdict(out, key="drop_q_g_b")
    out["per_date"] = per_date
    return out


def verdict(bt: dict, rule: dict = RULE, key: str = "drop_q_b") -> tuple[str, str]:
    r = (bt.get(key) or {}).get("20 日") or {}
    if not r or r.get("dates", 0) < rule["min_dates"]:
        return "wait", f"樣本不足（有效換股日 {r.get('dates', 0)} 個，需要 ≥ {rule['min_dates']}）"
    if r["mean"] > 0 and r["hit"] > 0.5:
        return "pass", f"歷史支持：之後 20 日平均超額 {r['mean']:+.1%}、勝率 {r['hit']:.0%}（{r['dates']} 個換股日）"
    return "fail", f"歷史不支持：之後 20 日平均超額 {r['mean']:+.1%}、勝率 {r['hit']:.0%}（{r['dates']} 個換股日）"
