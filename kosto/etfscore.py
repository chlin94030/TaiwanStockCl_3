"""v3.44 台股 ETF 綜合分（docs/v3.44_composite_protocol.md 第六節）。

資料：每日研究資料包裡的 ETF 含息淨值（ETF_TR，約 5 年）＋指標表（etf_table）＋配息紀錄（etf_divs）。
族：動能、趨勢、穩健、收益（只算配息型）；各期間固定權重、不擬合。分類各自排名。
驗證：每 5 個交易日，股票型 ETF 取分數前 5 名，持有 20／60／120 個交易日，對 0050 與同類等權；五分組單調性。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

W = {"short": {"mom": 0.50, "trend": 0.35, "risk": 0.15},
     "mid": {"mom": 0.40, "trend": 0.30, "risk": 0.30},
     "long": {"mom": 0.35, "trend": 0.15, "risk": 0.30, "inc": 0.20}}
H = {"short": 20, "mid": 60, "long": 120}
FAM_ZH = {"mom": "動能", "trend": "趨勢", "risk": "穩健", "inc": "收益"}
CATS = ("市值型", "台股配息", "台股主題", "主動式", "海外股票", "債券")
EQUITY = ("市值型", "台股配息", "台股主題", "主動式", "海外股票")
TOP = 5


def category(row: dict) -> str | None:
    t = row.get("type")
    if t in ("槓桿反向", "期貨商品"):
        return None
    if t == "債券":
        return "債券"
    if t == "主動式":
        return "主動式"
    if t == "海外股票":
        return "海外股票"
    if row.get("大盤型"):
        return "市值型"
    return "台股配息" if row.get("配息") else "台股主題"


def frame(B) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(含息淨值寬表, 指標表＋分類)。"""
    if "ETF_TR" not in B.a or not B.meta.get("etf_tickers"):
        return pd.DataFrame(), pd.DataFrame()
    tr = pd.DataFrame(np.asarray(B.a["ETF_TR"], float), index=pd.DatetimeIndex(B.meta["etf_days"]), columns=B.meta["etf_tickers"])
    tb = pd.DataFrame(B.meta.get("etf_table") or [])
    if tb.empty:
        return tr, tb
    tb["cat"] = [category(r) for r in tb.to_dict("records")]
    return tr, tb.set_index("ticker")


def price_series(tr: pd.DataFrame, tb: pd.DataFrame, divs: list) -> pd.DataFrame:
    """由含息淨值、最新收盤、配息紀錄往回推「當時的股價」（算歷史殖利率用）：P(t−1)＝(P(t)＋D(t)) ÷ (TR(t)/TR(t−1))。"""
    cash = pd.DataFrame(0.0, index=tr.index, columns=tr.columns)
    for d, t, c in divs or []:
        d = pd.Timestamp(d)
        if t in cash.columns and d in cash.index:
            cash.at[d, t] += float(c)
    g = (tr / tr.shift(1)).to_numpy()
    P = np.full(tr.shape, np.nan)
    last = tb["close"].reindex(tr.columns).to_numpy(float) if "close" in tb else np.full(tr.shape[1], np.nan)
    P[-1] = last
    cv = cash.to_numpy()
    for i in range(len(tr) - 1, 0, -1):
        with np.errstate(invalid="ignore", divide="ignore"):
            P[i - 1] = np.where(np.isfinite(g[i]) & (g[i] > 0), (P[i] + cv[i]) / g[i], P[i])
    return pd.DataFrame(P, index=tr.index, columns=tr.columns), cash


def _pct(x: pd.Series) -> pd.Series:
    return x.rank(pct=True)


def families_at(tr: pd.DataFrame, i: int, members, yld: pd.Series | None = None) -> pd.DataFrame:
    """第 i 天（含）以前的資料算各族百分位（members 內排名）。"""
    x = tr.iloc[: i + 1][list(members)]
    r = x / x.shift(1) - 1

    def ret(n, skip=0):
        if i - n < 0:
            return pd.Series(np.nan, x.columns)
        return x.iloc[-1 - skip] / x.iloc[-1 - n] - 1
    out = pd.DataFrame(index=x.columns)
    out["mom_s"] = _pct(ret(21))
    out["mom_m"] = pd.concat([_pct(ret(63)), _pct(ret(126))], axis=1).mean(axis=1)
    out["mom_l"] = _pct(ret(252, 21))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        out["trend"] = pd.concat([_pct(x.iloc[-1] / x.tail(50).mean() - 1), _pct(x.iloc[-1] / x.tail(200).mean() - 1)], axis=1).mean(axis=1)
        seg = x.tail(252)
        out["risk"] = pd.concat([_pct(-r.tail(252).std()), _pct((seg / seg.cummax() - 1).min())], axis=1).mean(axis=1)
    if yld is not None:
        y = yld.reindex(x.columns)
        out["inc"] = _pct(y.where(y > 0))
    return out


def combine(fam: pd.DataFrame, h: str) -> pd.Series:
    m = {"short": "mom_s", "mid": "mom_m", "long": "mom_l"}[h]
    parts = {"mom": fam[m], "trend": fam["trend"], "risk": fam["risk"]}
    if "inc" in W[h] and "inc" in fam:
        parts["inc"] = fam["inc"]
    w = {k: v for k, v in W[h].items() if k in parts}
    num = sum(parts[k].fillna(0) * v for k, v in w.items())
    den = sum(parts[k].notna().astype(float) * v for k, v in w.items())
    return (100 * num / den.replace(0, np.nan)).where(den >= 0.6 * sum(W[h].values()) - 1e-9)


def latest(B, h: str = "mid", min_days: int = 252, min_amt: float = 0.05) -> pd.DataFrame:
    """最新排名（每個分類各自排名）。"""
    tr, tb = frame(B)
    if tr.empty or tb.empty:
        return pd.DataFrame()
    ok = tb[(tb["cat"].notna()) & (tb["days"] >= min_days) & (tb["成交額"].fillna(0) >= min_amt)].index
    ok = [t for t in ok if t in tr.columns]
    rows = []
    for cat in CATS:
        mem = [t for t in ok if tb.at[t, "cat"] == cat]
        if len(mem) < 2:
            continue
        yld = tb["殖利率"].astype(float) if cat in ("台股配息", "主動式", "債券", "市值型") else None
        fam = families_at(tr, len(tr) - 1, mem, yld)
        s = combine(fam, h)
        m = {"short": "mom_s", "mid": "mom_m", "long": "mom_l"}[h]
        df = pd.DataFrame({"score": s, "mom": fam[m] * 100, "trend": fam["trend"] * 100, "risk": fam["risk"] * 100,
                           "inc": (fam["inc"] * 100) if "inc" in fam else np.nan})
        df["cat"] = cat
        df = df.sort_values("score", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows)
    keep = ["name", "close", "1月", "3月", "1年", "殖利率", "頻率", "成交額", "波動", "最大回撤"]
    out = out.join(tb[[c for c in keep if c in tb]], how="left")
    return out.round({"score": 1, "mom": 0, "trend": 0, "risk": 0, "inc": 0})


def validate(B, h: str, step: int = 5, min_hist: int = 252) -> dict:
    """股票型 ETF：前 5 名 vs 0050、vs 同類等權；五分組。歷史殖利率用往回推的股價。"""
    tr, tb = frame(B)
    if tr.empty or tb.empty:
        return {}
    eq = [t for t in tb.index if tb.at[t, "cat"] in EQUITY and t in tr.columns]
    P, cash = price_series(tr, tb, B.meta.get("etf_divs") or [])
    c12 = cash.rolling(250, min_periods=1).sum()
    Hd = H[h]
    rows, ex0, exu, quint = [], [], [], [[] for _ in range(5)]
    hist = tr.notna().cumsum()
    for i in range(min_hist, len(tr) - Hd, step):
        mem = [t for t in eq if hist.iloc[i][t] >= min_hist and np.isfinite(tr.iloc[i][t])]
        if len(mem) < 8:
            continue
        yld = (c12.iloc[i][mem] / P.iloc[i][mem]).where(P.iloc[i][mem] > 0)
        s = combine(families_at(tr, i, mem, yld if "inc" in W[h] else None), h).dropna()
        if len(s) < 8:
            continue
        f = (tr.iloc[i + Hd][s.index] / tr.iloc[i][s.index] - 1).dropna()
        s = s.reindex(f.index)
        top = s.sort_values(ascending=False).index[:TOP]
        ex_u = float(f[top].mean() - f.mean())
        ex_0 = float(f[top].mean() - (tr.iloc[i + Hd]["0050"] / tr.iloc[i]["0050"] - 1)) if "0050" in tr else np.nan
        exu.append(ex_u)
        ex0.append(ex_0)
        q = np.minimum(4, (s.rank(pct=True).to_numpy() * 5).astype(int))
        y = (f - f.mean()).to_numpy()
        for k in range(5):
            if (q == k).any():
                quint[k].append(float(y[q == k].mean()))
        rows.append(str(tr.index[i].date()))
    if not rows:
        return {}

    def st(x):
        x = np.array(x, float)
        x = x[np.isfinite(x)]
        if len(x) < 4 or x.std(ddof=1) <= 0:
            return {"mean": float(x.mean()) if len(x) else np.nan, "t": np.nan, "hit": float((x > 0).mean()) if len(x) else np.nan}
        return {"mean": float(x.mean()), "t": float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) * np.sqrt(min(1, step / Hd))),
                "hit": float((x > 0).mean())}
    qd = [float(np.mean(a)) if a else np.nan for a in quint]
    mono = float(pd.Series(qd).corr(pd.Series(np.arange(5)), method="spearman")) if pd.Series(qd).notna().sum() >= 4 else np.nan
    return {"H": Hd, "lists": len(rows), "from": rows[0], "to": rows[-1], "vs_ew": st(exu), "vs_0050": st(ex0), "quint": qd, "mono": mono,
            "n_univ": len(eq)}


def look_through(holdings: list[dict], comp_latest: pd.DataFrame) -> dict:
    """成分股綜合分：依持股權重平均（只算有分數的成分股）；回傳平均分、涵蓋權重、前幾大持股的分數。"""
    if not holdings or comp_latest is None or comp_latest.empty:
        return {}
    sc = comp_latest.set_index("ticker")["score"]
    tot, ws, rows = 0.0, 0.0, []
    for x in holdings:
        t, w = str(x.get("ticker") or x.get("code") or ""), float(x.get("weight") or 0)
        if w <= 0:
            continue
        tot += w
        if t in sc.index and np.isfinite(sc[t]):
            ws += w
            rows.append((t, w, float(sc[t])))
    if ws <= 0:
        return {"cover": 0.0}
    avg = sum(w * s for _, w, s in rows) / ws
    return {"score": float(avg), "cover": float(ws / tot) if tot > 0 else np.nan, "top": sorted(rows, key=lambda r: -r[1])[:5]}
