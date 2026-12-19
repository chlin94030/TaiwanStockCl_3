"""v3.44 美股綜合分（docs/v3.44_composite_protocol.md 第五節）。

只有價量資料：動能、趨勢、穩健、短期反轉 4 族，各期間固定權重（不擬合，依 v3.5 美股研究的方向：短線偏穩健＋反轉、中長線偏動能）。
驗證只做描述（資料包只有約 2 年、母池是現在的成分股）：十分組、門檻 70 的名單對母池平均的超額。
盤中可以把即時價當作今天收盤重算（live）。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from ..stats import rank_corr

from . import model as M

FAMS = {"mom": ("動能", ("RS120", "MOM12_1", "MOM120x20", "MOMVOL")),
        "trend": ("趨勢", ("HIGH252", "TREND")),
        "risk": ("穩健", ("LOWVOL", "LOWIDIO", "MAX21")),
        "rev": ("短期反轉", ("REV5",))}
FAM_ZH = {k: v[0] for k, v in FAMS.items()}
HZ_W = {"short": {"rev": 0.35, "risk": 0.35, "trend": 0.15, "mom": 0.15},
        "mid": {"mom": 0.35, "trend": 0.25, "risk": 0.20, "rev": 0.20},
        "long": {"mom": 0.45, "trend": 0.30, "risk": 0.25}}
HZ_FAMS = {h: tuple(w) for h, w in HZ_W.items()}
HZ_DAYS = {"short": 5, "mid": 20, "long": 60}
T = 70
NEED = sorted({f for _, fs in FAMS.values() for f in fs})


def _pct(X: pd.DataFrame, U: pd.DataFrame) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return X.where(U).rank(axis=1, pct=True)


def family_pct(F: dict, U: pd.DataFrame) -> dict:
    out = {}
    for k, (_, fs) in FAMS.items():
        parts = [_pct(F[f], U) for f in fs if f in F]
        if not parts:
            continue
        m = sum(p.fillna(0) for p in parts) / sum(p.notna().astype(float) for p in parts).replace(0, np.nan)
        out[k] = _pct(m, U)
    return out


def scores(P: dict, h: str) -> pd.DataFrame:
    w = {k: v for k, v in HZ_W[h].items() if k in P}
    num = sum(P[k].fillna(0) * v for k, v in w.items())
    den = sum(P[k].notna().astype(float) * v for k, v in w.items())
    s = 100 * (num + .5*(1-den))
    return s.where(den >= 0.8 * sum(HZ_W[h].values()) - 1e-9)


def validate(C: pd.DataFrame, S: pd.DataFrame, U: pd.DataFrame, H: int, step: int = 5) -> dict:
    """每 step 天一次：分數十分組與門檻 70 名單（隔天收盤到 H 天後收盤，對母池平均的超額）。"""
    c = C.to_numpy(float)
    s = S.to_numpy(float)
    u = U.reindex_like(S).fillna(False).to_numpy(bool)
    rows = [i for i in range(0, len(S) - H - 1, step) if np.isfinite(s[i]).sum() >= 20]
    dec = [[] for _ in range(10)]
    ex, n = [], []
    for i in rows:
        with np.errstate(invalid="ignore", divide="ignore"):
            f = c[i + 1 + H] / c[i + 1] - 1
        m = u[i] & np.isfinite(s[i]) & np.isfinite(f)
        if m.sum() < 20:
            continue
        y = f[m] - f[m].mean()
        q = np.minimum(9, (pd.Series(s[i, m]).rank(pct=True).to_numpy() * 10).astype(int))
        for d in range(10):
            if (q == d).any():
                dec[d].append(float(y[q == d].mean()))
        sel = s[i, m] >= T
        if sel.sum() < 3:
            sel = np.zeros(m.sum(), bool)
            sel[np.argsort(-s[i, m])[:3]] = True
        ex.append(float(y[sel].mean()))
        n.append(int(sel.sum()))
    d = [float(np.mean(a)) if a else np.nan for a in dec]
    dd = pd.Series(d)
    mono = rank_corr(dd, np.arange(10)) if dd.notna().sum() >= 8 else np.nan
    e = np.array(ex)
    t = float(e.mean() / (e.std(ddof=1) / np.sqrt(len(e))) * np.sqrt(min(1, step / H))) if len(e) > 3 and e.std(ddof=1) > 0 else np.nan
    return {"deciles": d, "mono": mono, "ex": float(e.mean()) if len(e) else np.nan, "t": t, "hit": float((e > 0).mean()) if len(e) else np.nan,
            "n_avg": float(np.mean(n)) if n else np.nan, "lists": len(e),
            "from": str(S.index[rows[0]].date()) if rows else "", "to": str(S.index[rows[-1]].date()) if rows else ""}


def build(Cs: pd.DataFrame, Vs: pd.DataFrame, U: pd.DataFrame, F: dict | None = None) -> dict:
    """美股資料包用：最新排名（各期間）＋描述性驗證。"""
    F = F if F is not None else M.factors(Cs, Vs, NEED)
    P = family_pct(F, U)
    out = {"T": T, "fam_zh": FAM_ZH, "hz_fams": {h: list(v) for h, v in HZ_FAMS.items()}, "hz_w": HZ_W, "latest": {}, "valid": {}}
    for h in HZ_FAMS:
        S = scores(P, h)
        last = S.iloc[-1]
        df = pd.DataFrame({"score": last})
        for k in HZ_FAMS[h]:
            if k in P:
                df[k] = (P[k].iloc[-1] * 100).round(0)
        df["delta"] = last - S.iloc[-6] if len(S) > 6 else np.nan
        df = df[np.isfinite(df["score"])].sort_values("score", ascending=False)
        df["rank"] = np.arange(1, len(df) + 1)
        df["pass"] = df["score"] >= T
        out["latest"][h] = df.round(1)
        try:
            out["valid"][h] = validate(Cs, S, U, HZ_DAYS[h])
        except Exception as e:  # noqa: BLE001
            out["valid"][h] = {"error": str(e)}
    return out


def live(B: dict, prices: dict, h: str = "mid") -> pd.DataFrame:
    """盤中：把即時價當今天收盤，重算價量因子與綜合分（母池＝資料包的 all）。"""
    from .engine import mask
    C = B["C"][B["tickers"]].astype("float64")
    RAW = B["RAW"][B["tickers"]].astype("float64")
    ratio = (C.iloc[-1] / RAW.iloc[-1]).replace([np.inf, -np.inf], np.nan).fillna(1.0)
    last = pd.Series(np.nan,index=C.columns)
    for t,p in prices.items():
        if t in last.index and pd.notna(p) and np.isfinite(p) and p>0:
            last[t]=p*ratio[t]
    base=B["composite"]["latest"][h].copy()
    if not last.reindex(base.index).notna().all():
        base["live_chg"]=(last/C.iloc[-1]-1).reindex(base.index)
        base["pass"]=False
        base["live_complete"]=False
        base["quote_available"]=base["live_chg"].notna()
        return base
    nxt = C.index[-1] + pd.offsets.BDay(1)
    C2 = pd.concat([C, pd.DataFrame([last.values], index=[nxt], columns=C.columns)])
    F = M.factors(C2, None, NEED)
    F = {k: v.iloc[-2:] for k, v in F.items()}
    m = mask(B, "all").reindex(C.columns).fillna(False).to_numpy()
    U = pd.DataFrame([m, m], index=C2.index[-2:], columns=C.columns)
    P = family_pct(F, U)
    s = scores(P, h).iloc[-1]
    df = pd.DataFrame({"score": s, "live_chg": last / C.iloc[-1] - 1})
    for k in HZ_FAMS[h]:
        if k in P:
            df[k] = (P[k].iloc[-1] * 100).round(0)
    df = df[np.isfinite(df["score"])].sort_values("score", ascending=False)
    df["rank"] = np.arange(1, len(df) + 1)
    df["pass"] = df["score"] >= T
    df["live_complete"]=True
    return df


def etf_build(C: pd.DataFrame, etfs: list) -> pd.DataFrame:
    """美股 ETF：動能（近 3／6 個月、一年扣最近一個月）、趨勢（相對 50／200 日線）、穩健（一年波動低）三族等權。"""
    x = C[[t for t in etfs if t in C.columns]].astype(float)
    if x.shape[1] < 3 or len(x) < 130:
        return pd.DataFrame()
    r = x / x.shift(1) - 1
    last = len(x) - 1

    def at(n):
        return x.iloc[-1] / x.iloc[-1 - n] - 1 if last >= n else pd.Series(np.nan, x.columns)
    mom = pd.concat([at(63).rank(pct=True), at(126).rank(pct=True),
                     ((x.iloc[-22] / x.iloc[-253] - 1) if last >= 253 else at(126)).rank(pct=True)], axis=1).mean(axis=1)
    trend = pd.concat([(x.iloc[-1] / x.tail(50).mean() - 1).rank(pct=True),
                       (x.iloc[-1] / x.tail(200).mean() - 1).rank(pct=True)], axis=1).mean(axis=1)
    risk = (-r.tail(252).std()).rank(pct=True)
    df = pd.DataFrame({"mom": mom.rank(pct=True) * 100, "trend": trend.rank(pct=True) * 100, "risk": risk.rank(pct=True) * 100})
    df["score"] = df[["mom", "trend", "risk"]].mean(axis=1)
    df["r63"], df["r252"] = at(63), at(252)
    df = df.sort_values("score", ascending=False)
    df["rank"] = np.arange(1, len(df) + 1)
    return df.round(3)
