"""v3.44 台股 ETF 綜合分（docs/v3.44_composite_protocol.md 第六節）。

資料：每日研究資料包裡的 ETF 含息淨值（ETF_TR，約 5 年）＋指標表（etf_table）＋配息紀錄（etf_divs）。
族：動能、趨勢、穩健、收益（只算配息型）；各期間固定權重、不擬合。分類各自排名。
驗證（v3.49.8 重寫）：每 5 個交易日、每個分類各自凍結前五名，次日開盤買、持有 20／60／120 個交易日，對同類等權；台股類另比 0050。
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


MIN_DAYS, MIN_AMT, SPLIT_W = 252, 0.05, 252                         # 上市滿 252 個交易日、近 60 日均成交額 ≥ 0.05 億元；大盤型＝近 252 日與 0050 相關 ≥ 0.95
LANE = {"市值型": "0050", "台股配息": "0050", "台股主題": "0050", "主動式": "0050", "海外股票": None, "債券": None}      # 同類基準：台股類另比 0050；海外、債券只和同類比
MIN_N = 3                                                          # 一個分類至少 3 檔有分數才排名（最新排名與歷史驗證相同；以前最新排名允許 2 檔）
MIN_IND = 12                                                       # 不重疊份數不到 12 份、或有任何無法估值的席位 → 不顯示勝率
HAIRCUT = 0.20                                                     # 敏感度：最後報價之後再跌 20%


def corr_0050(tr: pd.DataFrame) -> pd.DataFrame:
    """每一天往前 252 日與 0050 日報酬的相關（至少 60 日）；0050 自己＝1。"""
    r = tr.pct_change(fill_method=None)
    if "0050" not in r:
        return pd.DataFrame(np.nan, index=tr.index, columns=tr.columns)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        c = r.rolling(SPLIT_W, min_periods=60).corr(r["0050"])
    c["0050"] = 1.0
    return c[tr.columns]


def category_at(row: dict, corr: float, paid: bool) -> str | None:
    """當時的分類：大盤型用當時往前 252 日與 0050 的相關、配息用當時往前約 550 天有沒有配過，不用今天的標籤。"""
    return category({**row, "大盤型": row.get("type") == "國內股票" and bool(corr >= 0.95), "配息": bool(paid)})


def n_top(n: int) -> int:
    """一個分類取幾檔：前五名，但不超過一半（同類不到 10 檔時，前五名就幾乎是全部）。"""
    return min(TOP, max(1, n // 2))


def pick(tr: pd.DataFrame, i: int, h: str, members: dict, yld: pd.Series | None) -> dict:
    """最新排名與歷史驗證共用的選股函式：每個分類各自排名。members＝{分類: [代號]}；只用第 i 天（含）以前的資料。回傳 {分類: (各族百分位, 綜合分由高到低)}。"""
    out = {}
    for cat, mem in members.items():
        if len(mem) < MIN_N:
            continue
        y = yld.reindex(mem) if yld is not None and cat in ("台股配息", "主動式", "債券", "市值型") else None
        fam = families_at(tr, i, mem, y)
        s = combine(fam, h).dropna().sort_values(ascending=False, kind="stable")
        if len(s) >= MIN_N:
            out[cat] = (fam, s)
    return out


def latest(B, h: str = "mid", min_days: int = MIN_DAYS, min_amt: float = MIN_AMT) -> pd.DataFrame:
    """最新排名（每個分類各自排名）。"""
    tr, tb = frame(B)
    if tr.empty or tb.empty:
        return pd.DataFrame()
    ok = tb[(tb["cat"].notna()) & (tb["days"] >= min_days) & (tb["成交額"].fillna(0) >= min_amt)].index
    ok = [t for t in ok if t in tr.columns]
    mem = {cat: [t for t in ok if tb.at[t, "cat"] == cat] for cat in CATS}
    m = {"short": "mom_s", "mid": "mom_m", "long": "mom_l"}[h]
    rows = []
    for cat, (fam, s) in pick(tr, len(tr) - 1, h, mem, tb["殖利率"].astype(float)).items():
        df = pd.DataFrame({"score": combine(fam, h), "mom": fam[m] * 100, "trend": fam["trend"] * 100, "risk": fam["risk"] * 100,
                           "inc": (fam["inc"] * 100) if "inc" in fam else np.nan})
        df["cat"] = cat
        df = df.sort_values("score", ascending=False)
        df["rank"] = np.where(df["score"].notna(), np.arange(1, len(df) + 1), np.nan)                 # v3.50.0：資料不足算不出分數的列在最後，但沒有名次（RC16 P0-07）
        df["top"] = df["rank"] <= n_top(len(s))
        rows.append(df)
    if not rows:
        return pd.DataFrame()
    out = pd.concat(rows)
    keep = ["name", "close", "1月", "3月", "1年", "殖利率", "頻率", "成交額", "波動", "最大回撤"]
    out = out.join(tb[[c for c in keep if c in tb]], how="left")
    return out.round({"score": 1, "mom": 0, "trend": 0, "risk": 0, "inc": 0})


def _universe(B) -> dict:
    """驗證用的完整母體：現在還在交易的＋已下市的（資料包 ETFD_*；舊資料包沒有就標明倖存者偏差）。"""
    tr, tb = frame(B)
    idx = tr.index
    f = lambda k, cols: pd.DataFrame(np.asarray(B.a[k], float), index=idx, columns=cols) if k in B.a else pd.DataFrame(np.nan, index=idx, columns=cols)      # noqa: E731
    cols = list(tr.columns)
    op, cl, am = f("ETF_OPEN", cols), f("ETF_CLOSE", cols), f("ETF_AMOUNT", cols)
    rows = {t: (tb.loc[t].to_dict() if t in tb.index else {}) for t in cols}
    dead = list(B.meta.get("etf_dead") or [])
    if dead and "ETFD_TR" in B.a:
        dc = [d["ticker"] for d in dead]
        tr = pd.concat([tr, f("ETFD_TR", dc)], axis=1)
        op, cl, am = (pd.concat([x, f(k, dc)], axis=1) for x, k in ((op, "ETFD_OPEN"), (cl, "ETFD_CLOSE"), (am, "ETFD_AMOUNT")))
        rows |= {d["ticker"]: d for d in dead}
    has_open = bool(np.isfinite(op.to_numpy(float)).any() and np.isfinite(cl.to_numpy(float)).any())
    otr = tr * (op / cl.where(cl > 0)) if has_open else pd.DataFrame(np.nan, index=idx, columns=tr.columns)                       # 含息淨值換算到開盤
    quoted = (cl > 0) if has_open else tr.notna()                                                                                  # 含息淨值在停牌時會沿用前值，有沒有報價要看收盤欄
    return {"col": {t: j for j, t in enumerate(tr.columns)}, "cq": tr.where(quoted).to_numpy(float), "oq": otr.to_numpy(float), "tr": tr, "tb": tb, "quoted": quoted, "otr": otr, "amt": am, "rows": rows, "dead": len(dead), "has_open": has_open, "has_amt": bool(np.isfinite(am.to_numpy(float)).any())}


def _hold(U: dict, t: str, i: int, H: int) -> dict:
    """凍結的一席：第 i 天收盤後選出 → 第 i＋1 天開盤買 → 第 i＋1＋H 天開盤賣。沒有開盤價的資料包用次日收盤近似。
    到期沒有報價時不換人，標明狀態：之後又有報價＝「暫停交易」（用第一個能賣的價格）；之後都沒有＝「無法估值」（用最後報價，另列再跌 20% 的敏感度）。"""
    j = U["col"][t]
    c = U["cq"][:, j]
    px = U["oq"][:, j] if U["has_open"] else c
    e, x = i + 1, i + 1 + H
    if not np.isfinite(px[e]) or px[e] <= 0:
        return {"ticker": t, "state": "未成交", "ret": 0.0, "low": 0.0, "traded": False}
    if np.isfinite(px[x]):
        r = px[x] / px[e] - 1
        return {"ticker": t, "state": "可評價", "ret": r, "low": r, "traded": True}
    later = np.flatnonzero(np.isfinite(px[x:]))
    if len(later):
        r = px[x + int(later[0])] / px[e] - 1
        return {"ticker": t, "state": "暫停交易", "ret": r, "low": r, "traded": True}
    k = np.flatnonzero(np.isfinite(c[e: x + 1]))
    last = c[e + int(k[-1])] if len(k) else px[e]
    r = last / px[e] - 1
    return {"ticker": t, "state": "無法估值", "ret": r, "low": (1 + r) * (1 - HAIRCUT) - 1, "traded": True}


def validate(B, h: str, step: int = 5, min_hist: int = MIN_DAYS) -> dict:
    """v3.49.8 重寫（RC15 第 12 頁）。以前先把到期沒有報價的 ETF 拿掉、再從剩下的重新排前五名＝拿未來資料換掉輸家；例：前五名裡一檔跌 50% 後下市，超額從 −10% 變 0%。

    現在：① 選股當天就凍結前五名，之後不換；② 和最新排名共用同一個選股函式（分類各自排名、上市天數、當時的成交額）；③ 訊號隔天開盤買、開盤賣，扣 0050 級的來回成本；
    ④ 含已下市的 ETF；⑤ 到期沒有報價的標明狀態、附敏感度，策略、同類或 0050 有任何一席無法估值就不顯示勝率；⑥ 各分類只和自己的同類比，台股類另比 0050。費用已經反映在淨值裡，不再扣一次。
    v3.50.0（RC16 P0-07）：比較改成「淨對淨」——同類與 0050 也照同一條規則扣一次來回成本，完全相同的 ETF 會得到 0（以前是 −0.371 個百分點）。「策略扣成本、基準不扣」保留在 strict_*，名稱寫清楚。"""
    from .evidence import block_ci
    from .seatbook import COST_ETF
    tr, tb = frame(B)
    if tr.empty or tb.empty:
        return {}
    U = _universe(B)
    tr = U["tr"]
    cash = pd.DataFrame(0.0, index=tr.index, columns=tr.columns)
    for d, t, c in B.meta.get("etf_divs") or []:
        if t in cash.columns and pd.Timestamp(d) in cash.index:
            cash.at[pd.Timestamp(d), t] += float(c)
    P, _ = price_series(tr[[c for c in tb.index if c in tr]], tb, B.meta.get("etf_divs") or [])
    P = P.reindex(columns=tr.columns)
    c12, paid = cash.rolling(250, min_periods=1).sum(), cash.rolling(375, min_periods=1).sum() > 0
    a60 = U["amt"].rolling(60, min_periods=20).mean() / 1e8
    q, Hd = U["quoted"].to_numpy(bool), H[h]
    hist, am, cor, pay, recs = q.cumsum(0), a60.to_numpy(float), corr_0050(tr).to_numpy(float), paid.to_numpy(bool), []
    for i in range(min_hist, len(tr) - Hd - 1, step):
        mem = {c: [] for c in CATS}
        for j, t in enumerate(tr.columns):
            if hist[i, j] < min_hist or not q[i, j] or (U["has_amt"] and not am[i, j] >= MIN_AMT):
                continue
            c = category_at(U["rows"].get(t) or {}, cor[i, j], pay[i, j])
            if c:
                mem[c].append(t)
        yld = (c12.iloc[i] / P.iloc[i]).where(P.iloc[i] > 0)
        b0 = _hold(U, "0050", i, Hd) if "0050" in tr else None
        for cat, (_, s) in pick(tr, i, h, mem, yld).items():
            k = n_top(len(s))
            seats, peer = [_hold(U, t, i, Hd) for t in s.index[:k]], [_hold(U, t, i, Hd) for t in s.index]
            fee = lambda qs: COST_ETF * float(np.mean([z["traded"] for z in qs]))                       # noqa: E731
            tc = fee(seats)
            recs.append({"i": i, "date": str(tr.index[i].date()), "cat": cat, "n": len(s), "k": k, "ret": float(np.mean([q["ret"] for q in seats])) - tc, "low": float(np.mean([q["low"] for q in seats])) - tc,
                         "peer": float(np.mean([q["ret"] for q in peer])) - fee(peer), "peer_gross": float(np.mean([q["ret"] for q in peer])), "b0": b0["ret"] - fee([b0]) if b0 else np.nan, "b0_gross": b0["ret"] if b0 else np.nan,
                         "unknown": sum(z["state"] == "無法估值" for z in seats), "peer_unknown": sum(z["state"] == "無法估值" for z in peer), "b0_unknown": int(bool(b0) and b0["state"] in ("無法估值", "未成交")), "halted": sum(q["state"] == "暫停交易" for q in seats),
                         "unfilled": sum(q["state"] == "未成交" for q in seats), "picks": list(s.index[:k])})
    if not recs:
        return {}
    R = pd.DataFrame(recs)
    blk = max(1, int(np.ceil(Hd / step)))

    def st(x, unknown):
        x = np.asarray(x, float)
        x = x[np.isfinite(x)]
        ind = len(x) // blk
        lo, hi = block_ci(x, blk, overlap=True) if len(x) else (np.nan, np.nan)
        show = unknown == 0 and ind >= MIN_IND
        return {"mean": float(x.mean()) if len(x) else np.nan, "lo": lo, "hi": hi, "hit": float((x > 0).mean()) if show else np.nan, "independent": int(ind),
                "why_no_hit": "" if show else ("有席位或基準無法估值" if unknown else f"不重疊只有 {ind} 份")}
    cats = {}
    for cat, g in R.groupby("cat", sort=False):
        u, up, u0 = int(g["unknown"].sum()), int(g["peer_unknown"].sum()), int(g["b0_unknown"].sum())
        cats[cat] = {"lists": len(g), "from": g["date"].iloc[0], "to": g["date"].iloc[-1], "n_avg": float(g["n"].mean()), "k": int(g["k"].max()), "unknown": u, "halted": int(g["halted"].sum()), "unfilled": int(g["unfilled"].sum()),
                     "vs_peer": st(g["ret"] - g["peer"], u + up), "vs_peer_low": float((g["low"] - g["peer"]).mean()), "vs_0050": st(g["ret"] - g["b0"], u + u0) if LANE.get(cat) else None,
                     "strict_peer": float((g["ret"] - g["peer_gross"]).mean()), "strict_0050": float((g["ret"] - g["b0_gross"]).mean()) if LANE.get(cat) else None,
                     "last": {"date": g["date"].iloc[-1], "picks": g["picks"].iloc[-1]}}
    return {"H": Hd, "cats": {c: cats[c] for c in CATS if c in cats}, "lists": int(R["i"].nunique()), "from": R["date"].iloc[0], "to": R["date"].iloc[-1], "dead_included": U["dead"], "entry": "次日開盤" if U["has_open"] else "次日收盤近似",
            "amount_filter": U["has_amt"], "cost": COST_ETF, "version": 3, "min_n": MIN_N, "status": "歷史歸因：公式固定、不擬合，但資料已看過"}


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
