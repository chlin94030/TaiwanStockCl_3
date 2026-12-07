"""v3.34 模型全面體檢（docs/v3.34_protocol.md；規則先寫好再看結果）。

使用者問：最近回撤都是 0050 比較好，選股模型是不是不行？是不是都買台積電就好？
這裡用同一份資料把「模型、0050、台積電一檔、0050 去掉台積電」放在一起比，拆解 0050 的報酬有多少來自台積電，
再檢驗 6 個「組合層級」的調整（不改選股因子：選股因子要改，必須走每日研究的走勢前進檢驗）：
  K2 穩健型（現行預設）、K4 核心衛星（0050 五成＋中線五成）、K5 台積電錨定（台積電四成＋中線六成）、
  K6 0050 六成＋台積電一成＋中線三成、K7 自動調整核心（近半年模型輸 0050 → 0050 七成，否則三成）、K8 0050 七成＋中線三成（v3.15 保守建議）。
  K1 中線模型、K3 台積電一檔只當參考（單一個股不列入推薦：集中風險）。
判斷規則（預先寫好，RULE）：全期年化 ≥ 0050、最大回撤不比 0050 深超過 2 個百分點、最近一年報酬不落後 0050 超過 3 個百分點；
過關的取 Calmar（年化 ÷ |最大回撤|）最高者＝「推薦組合」；都沒過 → 退回 K8（0050 七成＋中線三成）。
全部只用每日研究的回測淨值與研究資料包的日報酬計算；主模型（選股因子、權重）不變。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import TDAYS, perf

WINDOWS = [("1m", "近 1 個月", 21), ("3m", "近 3 個月", 63), ("6m", "近半年", 126), ("ytd", "今年以來", None), ("1y", "近 1 年", 250),
           ("2y", "近 2 年", 500), ("3y", "近 3 年", 750), ("all", "全期", None)]
RULE = {"mdd_tol": 0.02, "last1y_tol": 0.03}
CANDS = [("K1", "中線模型（全部資金）"), ("K2", "穩健型：0050 兩成＋中線四成＋長線四成（現行預設）"), ("K3", "台積電一檔"),
         ("K4", "核心衛星：0050 五成＋中線五成"), ("K5", "台積電錨定：台積電四成＋中線六成"),
         ("K6", "0050 六成＋台積電一成＋中線三成"), ("K7", "自動調整核心：近半年模型輸 0050 → 0050 七成，否則三成"),
         ("K8", "0050 七成＋中線三成（v3.15 保守建議）")]
REF_ONLY = {"K1", "K3"}
FALLBACK = "K8"


def nav_from_returns(r: pd.Series) -> pd.Series:
    r = pd.Series(r, dtype=float).fillna(0.0)
    r = r.where(r.abs() < 0.5, 0.0)
    return (1 + r).cumprod()


def anchor(B) -> tuple[str, int]:
    """台積電（2330）；資料包沒有時（示範資料）用最後一天市值最大的股票代替。"""
    tk = list(B.tickers)
    m = np.nan_to_num(np.asarray(B.a["MCAP"][-1], float))
    top5 = set(np.argsort(-m)[:5].tolist())
    if "2330" in tk and tk.index("2330") in top5:
        return "2330", tk.index("2330")
    j = int(np.argmax(m))
    return tk[j], j


def stock_nav(B, j: int) -> pd.Series:
    r = pd.Series(np.asarray(B.a["R"][:, j], float), index=pd.DatetimeIndex(B.days))
    first = r.first_valid_index()
    return nav_from_returns(r.loc[first:]) if first is not None else pd.Series(dtype=float)


def bench_nav(B) -> pd.Series:
    return nav_from_returns(pd.Series(np.asarray(B.a["BENCH"], float), index=pd.DatetimeIndex(B.days)))


def cap_index(B, top: int = 50, exclude: int | None = None) -> tuple[pd.Series, pd.Series]:
    """前 top 大市值（前一天決定）市值加權的日報酬（≈0050）；exclude＝去掉某一檔（例如台積電）。
    回傳（日報酬, 該檔在前 top 大裡的市值權重）。"""
    days = pd.DatetimeIndex(B.days)
    R = np.asarray(B.a["R"], float)
    R = np.where(np.isfinite(R) & (np.abs(R) < 0.5), R, 0.0)
    M = np.nan_to_num(np.asarray(B.a["MCAP"], float))
    sp = np.asarray(B.sig_pos, int)                                     # 市值只在訊號日（每週）有：用前一個訊號日的市值
    out, wa = np.zeros(len(days)), np.full(len(days), np.nan)
    for i in range(1, len(days)):
        k = int(np.searchsorted(sp, i - 1, side="right")) - 1
        if k < 0:
            continue
        m = M[k]
        if not (m > 0).any():
            continue
        idx = np.argsort(-m)[:top]
        idx = idx[m[idx] > 0]
        w = m[idx] / m[idx].sum()
        if exclude is not None:
            hit = idx == exclude
            wa[i] = float(w[hit].sum())
            if hit.any():
                keep = ~hit
                w, idx = w[keep] / w[keep].sum(), idx[keep]
        out[i] = float(np.dot(w, R[i, idx]))
    return pd.Series(out, index=days), pd.Series(wa, index=days)


def attribution(B, j: int, since=None, top: int = 50) -> dict:
    """0050 近似（前 50 大市值加權）的累積報酬，拆成「這一檔的貢獻」與「其他 49 檔的貢獻」（每日權重 × 報酬，再串起來的近似）。"""
    days = pd.DatetimeIndex(B.days)
    R = np.asarray(B.a["R"], float)
    R = np.where(np.isfinite(R) & (np.abs(R) < 0.5), R, 0.0)
    M = np.nan_to_num(np.asarray(B.a["MCAP"], float))
    sp = np.asarray(B.sig_pos, int)
    a = int(np.searchsorted(days, pd.Timestamp(since))) if since is not None else 1
    a = max(a, 1)
    nav, ca, cr = 1.0, 0.0, 0.0
    w_last = np.nan
    for i in range(a, len(days)):
        k = int(np.searchsorted(sp, i - 1, side="right")) - 1
        if k < 0:
            continue
        m = M[k]
        idx = np.argsort(-m)[:top]
        idx = idx[m[idx] > 0]
        if not len(idx):
            continue
        w = m[idx] / m[idx].sum()
        hit = idx == j
        wa = float(w[hit].sum())
        ra = float(R[i, j]) if hit.any() else 0.0
        rr = float(np.dot(w[~hit], R[i, idx[~hit]]))
        ca += nav * wa * ra
        cr += nav * rr
        nav *= 1 + wa * ra + rr
        w_last = wa
    return {"total": nav - 1, "anchor": ca, "rest": cr, "anchor_share": ca / (nav - 1) if abs(nav - 1) > 1e-9 else np.nan, "w_now": w_last,
            "since": str(days[a].date()) if a < len(days) else None}


def active_start(nav: pd.Series):
    """回測淨值開始動的第一天（走勢前進法前 24 個月留現金，那段不算）。"""
    nav = nav.dropna()
    if not len(nav):
        return None
    moved = nav[(nav / nav.iloc[0] - 1).abs() > 1e-9]
    return moved.index[0] - pd.Timedelta(days=1) if len(moved) else nav.index[0]


def _mdd(nav: pd.Series) -> float:
    nav = nav.dropna()
    return float((nav / nav.cummax() - 1).min()) if len(nav) else np.nan


def window_stats(nav: pd.Series, end=None) -> dict:
    """各期間（近 1 個月～全期）的報酬與期間內最大回撤。"""
    nav = nav.dropna()
    if end is not None:
        nav = nav[nav.index <= pd.Timestamp(end)]
    out = {}
    if len(nav) < 2:
        return out
    for k, _, n in WINDOWS:
        if k == "ytd":
            y0 = pd.Timestamp(year=nav.index[-1].year, month=1, day=1)
            prev = nav[nav.index < y0]
            seg = nav[nav.index >= (prev.index[-1] if len(prev) else y0)]
        elif k == "all":
            seg = nav
        else:
            seg = nav.tail(n + 1)
            if len(nav) < n * 0.9:
                continue
        if len(seg) >= 2:
            out[k] = {"ret": float(seg.iloc[-1] / seg.iloc[0] - 1), "mdd": _mdd(seg / seg.iloc[0])}
    return out


def blend(navs: dict, weights: dict) -> pd.Series:
    from .plan import blend_nav
    return blend_nav(navs, weights)


def relswitch(model: pd.Series, core: pd.Series, look: int = 126, hi: float = 0.7, lo: float = 0.3) -> tuple[pd.Series, pd.Series]:
    """K7 自動調整核心：每月第一個交易日，用「前一天以前」近 look 日的報酬比較模型與 0050；模型落後 → 0050 占 hi，否則 lo。
    回傳（組合淨值, 每天的 0050 權重）。沒有用到當天以後的資料。"""
    df = pd.concat({"m": model, "c": core}, axis=1).dropna()
    if len(df) < look + 5:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    r = df.pct_change().fillna(0)
    months = df.index.to_period("M")
    wc, val = lo, 1.0
    hold = np.array([1 - wc, wc]) * val
    navs, ws = [], []
    for t in range(len(df)):
        if t > 0 and months[t] != months[t - 1] and t - 1 >= look:
            past = df.iloc[t - 1] / df.iloc[t - 1 - look] - 1
            wc = hi if past["m"] < past["c"] else lo
            hold = val * np.array([1 - wc, wc])
        hold = hold * (1 + r.iloc[t].to_numpy())
        val = float(hold.sum())
        navs.append(val)
        ws.append(wc)
    return pd.Series(navs, index=df.index), pd.Series(ws, index=df.index)


def candidates(model_navs: dict, bench: pd.Series, anchor_nav: pd.Series) -> dict:
    """{K 代號: 淨值}；model_navs＝{"short"|"mid"|"long": 回測淨值}。全部每月再平衡（K7 除外，見 relswitch）。"""
    base = {**model_navs, "0050": bench, "TSMC": anchor_nav}
    out = {}
    if "mid" in model_navs:
        out["K1"] = model_navs["mid"]
    if {"mid", "long"} <= set(model_navs):
        out["K2"] = blend(base, {"0050": 0.2, "mid": 0.4, "long": 0.4})
    if len(anchor_nav):
        out["K3"] = anchor_nav
    if "mid" in model_navs:
        out["K4"] = blend(base, {"0050": 0.5, "mid": 0.5})
        if len(anchor_nav):
            out["K5"] = blend(base, {"TSMC": 0.4, "mid": 0.6})
            out["K6"] = blend(base, {"0050": 0.6, "TSMC": 0.1, "mid": 0.3})
        k7, _ = relswitch(model_navs["mid"], bench)
        if len(k7):
            out["K7"] = k7
        out["K8"] = blend(base, {"0050": 0.7, "mid": 0.3})
    return {k: v.dropna() for k, v in out.items() if v is not None and len(v.dropna()) > 60}


def evaluate(cands: dict, bench: pd.Series, since=None) -> pd.DataFrame:
    """每個候選：全期（共同起點）年化、最大回撤、Sharpe、Calmar；最近一年報酬與回撤；與 0050 同期比較；是否過關。"""
    if not cands:
        return pd.DataFrame()
    start = max([v.index[0] for v in cands.values()] + ([pd.Timestamp(since)] if since is not None else []))
    b = bench[bench.index >= start]
    b = b / b.iloc[0]
    pb = perf(b)
    end = min(v.index[-1] for v in cands.values())
    n1y = dict((k, n) for k, _, n in WINDOWS)["1y"]          # 與 window_stats 同一個「近 1 年」＝最近 250 個交易日
    b1 = b[b.index <= end].tail(n1y + 1)
    rows = []
    for k, zh in CANDS:
        if k not in cands:
            continue
        n = cands[k][cands[k].index >= start]
        if len(n) < 60:
            continue
        n = n / n.iloc[0]
        p = perf(n, b)
        n1 = n[n.index <= end].tail(n1y + 1)
        r1 = float(n1.iloc[-1] / n1.iloc[0] - 1) if len(n1) > 1 else np.nan
        rb1 = float(b1.iloc[-1] / b1.iloc[0] - 1) if len(b1) > 1 else np.nan
        row = {"key": k, "zh": zh, "cagr": p.get("cagr"), "mdd": p.get("mdd"), "sharpe": p.get("sharpe"), "calmar": p.get("calmar"),
               "bench_cagr": pb.get("cagr"), "bench_mdd": pb.get("mdd"), "r1y": r1, "b1y": rb1, "mdd1y": _mdd(n1 / n1.iloc[0]) if len(n1) > 1 else np.nan,
               "bmdd1y": _mdd(b1 / b1.iloc[0]) if len(b1) > 1 else np.nan, "ref_only": k in REF_ONLY, "since": str(start.date())}
        row["pass_cagr"] = bool(np.isfinite(row["cagr"]) and row["cagr"] >= row["bench_cagr"])
        row["pass_mdd"] = bool(np.isfinite(row["mdd"]) and row["mdd"] >= row["bench_mdd"] - RULE["mdd_tol"])
        row["pass_1y"] = bool(np.isfinite(r1) and np.isfinite(rb1) and r1 >= rb1 - RULE["last1y_tol"])
        row["pass"] = row["pass_cagr"] and row["pass_mdd"] and row["pass_1y"]
        rows.append(row)
    return pd.DataFrame(rows)


def choose(ev: pd.DataFrame) -> dict:
    """推薦組合：過關（且不是單純參考）的候選中 Calmar 最高者；都沒過 → FALLBACK。"""
    if ev is None or not len(ev):
        return {"key": FALLBACK, "zh": dict(CANDS)[FALLBACK], "passed": False, "why": "還沒有回測淨值，先用保守建議。"}
    ok = ev[(ev["pass"]) & (~ev["ref_only"])]
    if len(ok):
        r = ok.sort_values("calmar", ascending=False).iloc[0]
        return {"key": r["key"], "zh": r["zh"], "passed": True,
                "why": f"過關的組合中 Calmar 最高（年化 {r['cagr'] * 100:.1f}%、最大回撤 {r['mdd'] * 100:.1f}%；0050 {r['bench_cagr'] * 100:.1f}%、{r['bench_mdd'] * 100:.1f}%）。"}
    return {"key": FALLBACK, "zh": dict(CANDS)[FALLBACK], "passed": False,
            "why": "沒有組合同時通過「年化不輸 0050、回撤不深超過 2 個百分點、近一年不落後超過 3 個百分點」：先用 0050 七成＋中線三成。"}


WEIGHTS = {"K1": {"mid": 1.0}, "K2": {"0050": 0.2, "mid": 0.4, "long": 0.4}, "K3": {"TSMC": 1.0}, "K4": {"0050": 0.5, "mid": 0.5},
           "K5": {"TSMC": 0.4, "mid": 0.6}, "K6": {"0050": 0.6, "TSMC": 0.1, "mid": 0.3}, "K8": {"0050": 0.7, "mid": 0.3}}


def weights_of(key: str, model_nav: pd.Series | None = None, bench: pd.Series | None = None) -> dict:
    """推薦組合現在的比例；K7 依目前「近半年模型 vs 0050」決定。"""
    if key == "K7":
        if model_nav is not None and bench is not None:
            df = pd.concat({"m": model_nav, "c": bench}, axis=1).dropna()
            if len(df) > 130:
                past = df.iloc[-1] / df.iloc[-127] - 1
                wc = 0.7 if past["m"] < past["c"] else 0.3
                return {"0050": wc, "mid": 1 - wc}
        return {"0050": 0.5, "mid": 0.5}
    return dict(WEIGHTS.get(key, WEIGHTS[FALLBACK]))


def rolling_excess(model: pd.Series, bench: pd.Series, n: int = 126) -> pd.Series:
    """近 n 日（預設半年）模型相對 0050 的超額（滾動）。"""
    df = pd.concat({"m": model, "b": bench}, axis=1).dropna()
    return (df["m"] / df["m"].shift(n) - 1) - (df["b"] / df["b"].shift(n) - 1)


def cagr(nav: pd.Series) -> float:
    nav = nav.dropna()
    if len(nav) < 20:
        return np.nan
    yrs = (len(nav) - 1) / TDAYS
    return float((nav.iloc[-1] / nav.iloc[0]) ** (1 / yrs) - 1) if yrs > 0 else np.nan
