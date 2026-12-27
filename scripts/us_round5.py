"""v3.49.9 美股第五輪（docs/v3.49.9_protocol.md A 節；先登錄再跑）：台灣投資人扣掉股息預扣稅、成本之後，美元與台幣兩本帳的結果；以及 B0 價格因子的跨市場檢查。
v3.51.0（RC17 P0-D）：前一成改在訊號日就鎖定，缺未來價格的不遞補；判斷「支持」的規則不變，只把算法改對（kosto/us/locked.py）。

    python scripts/us_round5.py --cache /某個資料夾      # 下載約 245 MB（有快取就不重抓）、計算約 6 分鐘 → kosto/data/us_round5.json
只供研究，不影響名單。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kosto.evidence import block_ci  # noqa: E402
from kosto.us import backtest as BT  # noqa: E402
from kosto.us import locked as LK  # noqa: E402
from kosto.us import model as M  # noqa: E402

REL = "https://github.com/Johnbrick123/sp500-data/releases/download/data/"
FX = "https://raw.githubusercontent.com/datasets/exchange-rates/main/data/daily.csv"
PER = {"dev": ("2004-01-01", "2021-12-31"), "val": ("2022-01-01", "2024-12-31"), "blind": ("2025-01-01", None)}
REP = {"2004–2013": ("2004-01-01", "2013-12-31"), "2014–2021": ("2014-01-01", "2021-12-31"), "2022–2026": ("2022-01-01", None), "全期": ("2004-01-01", None)}
LINES = {"短線": ("MINVOL", 100, "short"), "中線": ("BAL_REV", 200, "mid"), "長線": ("BAL_REV", 200, "long"), "動能觀察": ("SPMO", 200, "mid")}
B0_PRICE = {"RS120": 18.9, "MOM120x20": 12.4, "HIGH252": 9.9, "LOWIDIO": 7.2}
TAX, COST, STRESS = 0.30, 0.0020, 0.0035


def get(cache: Path, name: str, url: str) -> Path:
    p = cache / name
    if not p.is_file():
        r = requests.get(url, timeout=900)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def after_tax(C: np.ndarray, RAW: np.ndarray, tax: float = TAX) -> np.ndarray:
    """還原與未還原收盤的日變化差＝當天的股息；0.02%～15% 當股息扣稅，其餘（分割、合併、除錯）不扣。回傳扣稅後的還原價（起點相同）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        g, r = C[1:] / C[:-1], RAW[1:] / RAW[:-1]
        f = g / r - 1
    d = np.isfinite(f) & (f > 2e-4) & (f < .15)
    g = np.where(d, r * (1 + (1 - tax) * np.where(d, f, 0)), g)
    out = np.full_like(C, np.nan)
    for j in range(C.shape[1]):                                                     # 中間有缺日的股票：逐段接續，缺日之後以原還原價的比例接回
        k = np.flatnonzero(np.isfinite(C[:, j]))
        if not len(k):
            continue
        x = np.ones(len(k))
        gg = np.where(np.diff(k) == 1, g[k[1:] - 1, j], C[k[1:], j] / C[k[:-1], j])
        x[1:] = np.cumprod(np.where(np.isfinite(gg), gg, 1.0))
        out[k, j] = C[k[0], j] * x
    return out


def panel(cache: Path):
    iv = pd.read_parquet(get(cache, "membership_intervals.parquet", REL + "membership_intervals.parquet"))
    iv["end"] = iv["end"].fillna(pd.Timestamp("2100-01-01"))
    iv = iv[iv["end"] >= "2002-01-01"]
    p = pd.read_parquet(get(cache, "prices.parquet", REL + "prices.parquet"), columns=["date", "ticker", "open", "close", "adj_close", "volume"])
    p = p[(p.date >= "2001-01-01") & p.ticker.isin(set(iv.ticker) | {"SPY"})]
    idx = pd.DatetimeIndex(sorted(p.loc[p.ticker == "SPY", "date"].unique()))
    wide = lambda c: p.pivot_table(index="date", columns="ticker", values=c, aggfunc="last").reindex(idx)              # noqa: E731
    C, RAW, OP, V = wide("adj_close"), wide("close"), wide("open"), wide("volume")
    mem, NT = pd.DataFrame(False, idx, C.columns), pd.DataFrame(False, idx, C.columns)
    for r in iv.itertuples():
        if r.ticker in mem.columns:
            mem.loc[(idx >= r.start) & (idx < r.end), r.ticker] = True
    nt = pd.read_csv(get(cache, "no_trade_days.csv", REL + "no_trade_days.csv"), parse_dates=["date"])
    for r in nt[nt.date >= "2001-01-01"].itertuples():
        if r.ticker in NT.columns and r.date in NT.index:
            NT.at[r.date, r.ticker] = True
    fx = pd.read_csv(get(cache, "fx.csv", FX), parse_dates=["Date"])
    fx = fx[fx["Country"] == "Taiwan"].set_index("Date")["Exchange rate"].astype(float)
    fx = fx.reindex(idx.union(fx.index)).ffill().reindex(idx)
    return C, RAW, OP, V, mem, NT, fx


def _st(r: pd.Series, b: pd.Series, a, z) -> dict:
    s = BT.stats(r, b, a, z)
    x = (np.log1p(r) - np.log1p(b)).dropna()
    x = x[(x.index >= a) & ((x.index <= z) if z else True)]
    lo, hi = block_ci(x.to_numpy(), 60)
    return {k: round(float(v), 4) for k, v in s.items() if k != "n"} | {"days": len(x), "log_ex_lo": round(lo * 252, 4), "log_ex_hi": round(hi * 252, 4)}


def ok(s: dict, stress: dict) -> bool:
    return s["excess"] >= .03 and s["ir"] >= .4 and s["mdd"] - s["bench_mdd"] >= -.10 and s["fold_win"] >= .5 and stress["excess"] > 0


def ranks(x: np.ndarray) -> np.ndarray:
    return pd.Series(x).rank().to_numpy()


def factors_study(F: dict, U: pd.DataFrame, O: np.ndarray, C: np.ndarray, start: int, spy_open: np.ndarray | None = None, fx: np.ndarray | None = None) -> list[dict]:
    T, u = len(U), U.to_numpy(bool)
    px = np.where(np.isfinite(O), O, np.nan)
    last = pd.DataFrame(C).ffill().to_numpy()                                         # 中途下市：最後收盤價
    rows = []
    for H in (5, 20, 60):
        sig = np.arange(start, T - H - 1, 5)
        res = {f: ([], np.full(len(sig), np.nan)) for f in B0_PRICE}
        for q, s in enumerate(sig):
            e, x = s + 1, s + 1 + H
            y, st = LK.outcomes(px, last, e, x)
            for f in B0_PRICE:
                X = F[f].to_numpy(float) if hasattr(F[f], "to_numpy") else F[f]
                pool, front = LK.lock(X[s], u[s])                                     # 只用訊號日以前的資訊
                if len(pool) < LK.MIN_N:
                    res[f][0].append(None)
                    continue
                r = LK.spread(y, st, pool, front)
                r["old"], was = LK.old_way(X[s], u[s], y, st)
                r["swap"] = len(was - set(front.tolist()))
                if spy_open is not None:
                    r["net_usd"], r["net_twd"] = LK.net_vs_spy(r["gross"], 2 * COST, spy_open, fx, e, x)
                res[f][0].append(r)
                known = st[pool] != 1
                res[f][1][q] = np.corrcoef(ranks(X[s, pool])[known], ranks(np.where(known, y[pool], np.nan))[known])[0, 1]
        d, od = U.index[sig], U.index[np.minimum(sig + 1 + H, T - 1)]
        for f, (R, ic) in res.items():
            r = {"factor": f, "H": H, **LK.summary(d, od, R, REP, max(1, H // 5), block_ci, {"ic": ic})}
            r["support"] = all(r[p]["top"] > 0 for p in list(REP)[:3]) and r["全期"]["lo"] > 0
            rows.append(r)
            print(f, H, r["全期"], r["support"], flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args(argv)
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    C, RAW, OP, V, mem, NT, fx = panel(cache)
    N = pd.DataFrame(after_tax(C.to_numpy(float), RAW.to_numpy(float)), C.index, C.columns)
    O = OP * (N / RAW)
    DV = RAW * V
    spy_g, spy = C["SPY"].pct_change(), N["SPY"].pct_change()
    spy_o = O["SPY"].to_numpy(float)
    twd = fx.pct_change().fillna(0)
    to = lambda r: (1 + r) * (1 + twd.reindex(r.index)) - 1                             # noqa: E731
    cols = [c for c in C.columns if c != "SPY"]
    C, N, O, DV, mem, NT = (x[cols] for x in (C, N, O, DV, mem, NT))
    F = M.factors(C, None)                                                             # 訊號和 App 一樣用含息還原價；報酬用扣稅後
    start = int(np.searchsorted(C.index, pd.Timestamp("2003-01-02")))
    out = {"built": pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d"), "asof": str(C.index[-1].date()), "tax": TAX, "cost": COST, "stress": STRESS,
           "div_drag": {p: round(float((BT.stats(spy_g, spy_g, *PER[p])["cagr"] - BT.stats(spy, spy, *PER[p])["cagr"])), 4) for p in PER},
           "fx": {"from": float(fx[fx.index >= "2004-01-01"].iloc[0]), "to": float(fx.iloc[-1])}, "lines": [], "factors": []}

    def add(name, S, U, h, k, wt=None):
        hz = M.HORIZONS[h]
        r = BT.run(N, O, S, U, hz["days"], k=k, hyst=hz["hyst"], cost=COST, start=start, **({"weighting": wt} if wt else {}))
        q = BT.run(N, O, S, U, hz["days"], k=k, hyst=hz["hyst"], cost=STRESS, start=start, **({"weighting": wt} if wt else {}))
        row = {"line": name}
        for cur, g in (("USD", lambda x: x), ("TWD", to)):
            for p, (x, z) in PER.items():
                s, t = _st(g(r), g(spy.reindex(r.index)), x, z), BT.stats(g(q), g(spy.reindex(q.index)), x, z)
                row[f"{cur}_{p}"] = {**s, "stress_excess": round(t["excess"], 4), "pass": bool(ok(s, t))}
        row["pass"] = all(row[f"TWD_{p}"]["pass"] for p in PER)
        out["lines"].append(row)
        print(name, {k: v["excess"] for k, v in row.items() if isinstance(v, dict)}, row["pass"], flush=True)
        return r
    for nm, (m, top, h) in LINES.items():
        U = M.sp_universe(C, DV, mem, top=top, no_trade=NT)
        add(f"{nm}（{m}／前 {top}）", M.score(F, U, M.MODELS[m]), U, h, M.TOP_K)
    U = M.sp_universe(C, DV, mem, top=None, no_trade=NT)
    w = {k: v / sum(B0_PRICE.values()) for k, v in B0_PRICE.items()}
    add("B0 價格部位搬到標普 500", M.score(F, U, w), U, "mid", 8)
    ew = BT.run(N, O, None, U, 20, bench=True, start=start)
    out["ew"] = {f"{cur}_{p}": _st(g(ew), g(spy.reindex(ew.index)), *PER[p]) for cur, g in (("USD", lambda x: x), ("TWD", to)) for p in PER}
    out["factors"] = factors_study(F, U, O.to_numpy(float), N.to_numpy(float), int(np.searchsorted(C.index, pd.Timestamp("2004-01-02"))), spy_o, fx.to_numpy(float))
    out["locked"] = "訊號日鎖定母池、人數與同分規則；缺進場價＝現金、不遞補；出場缺價用最後收盤；依真正退出日分段"
    out["tests"], out["supported"] = len(out["factors"]), sum(r["support"] for r in out["factors"])
    f = Path(__file__).resolve().parents[1] / "kosto" / "data" / "us_round5.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("支持", out["supported"], "／", out["tests"], "→", f)


if __name__ == "__main__":
    main()
