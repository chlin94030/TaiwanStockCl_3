"""v3.58.0 美股第八輪：只用 ETF 的七個固定規則（docs/v3.58.0_protocol.md 第 9 節；先寫規則再跑）。

    python scripts/us_round8.py --cache <第七輪的快取資料夾>        → kosto/data/us_round8.json
月底收盤決定，下一個交易日開盤換；含息還原價；單邊成本 0.1%（壓力 0.2%）。全部是看過的歷史，只描述。"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kosto.rc21_stats import holm  # noqa: E402

ETF, SAFE = ("SPY", "QQQ", "SOXX"), "SHY"
PER = {"all": ("2004-01-01", None), "p1": ("2004-01-01", "2013-12-31"), "p2": ("2014-01-01", "2021-12-31"), "p3": ("2022-01-01", None)}
COST, STRESS, BLOCK, DRAWS = .001, .002, 60, 4000
NAME = {"T.SPY": "SPY：200 日均線上才抱", "T.QQQ": "QQQ：200 日均線上才抱", "T.SOXX": "SOXX：200 日均線上才抱", "M1": "三選一：12 個月動能最強", "M2": "三選二：報酬除以波動", "FIX": "固定 60／25／15", "VOL": "QQQ：波動壓到 15%"}
REF = {"SPY": "直接抱 SPY", "QQQ": "直接抱 QQQ", "SOXX": "直接抱 SOXX"}


def load(cache: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = pd.read_parquet(cache / "prices.parquet", filters=[("ticker", "in", [*ETF, SAFE])], columns=["date", "ticker", "open", "close", "adj_close"])
    d["date"] = pd.to_datetime(d["date"])
    d["ao"] = d["open"] * d["adj_close"] / d["close"]                                                       # 還原開盤
    C = d.pivot(index="date", columns="ticker", values="adj_close").dropna()
    return C, d.pivot(index="date", columns="ticker", values="ao").reindex(C.index)


def targets(C: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """每個規則在月底收盤決定的權重（欄＝SPY、QQQ、SOXX、SHY，合計 1）。只用當天以前的價格。"""
    cols = [*ETF, SAFE]
    me = C.index[pd.Series(C.index.to_period("M"), index=C.index).ne(pd.Series(C.index.to_period("M"), index=C.index).shift(-1))]
    me = me[:-1] if C.index[-1].to_period("M") == me[-1].to_period("M") and (C.index[-1] + pd.offsets.BDay(1)).to_period("M") == me[-1].to_period("M") else me      # 最後一個月還沒走完就不算月底
    ma, r12, v = C.rolling(200).mean(), C.shift(21) / C.shift(252) - 1, np.log(C).diff().rolling(126).std() * np.sqrt(252)
    r126, v60 = C / C.shift(126) - 1, np.log(C).diff().rolling(60).std() * np.sqrt(252)
    out = {k: pd.DataFrame(0.0, index=me, columns=cols) for k in NAME}
    for d in me:
        for e in ETF:
            out[f"T.{e}"].loc[d, e if C.at[d, e] > ma.at[d, e] else SAFE] = 1.0
        b = max(ETF, key=lambda e: r12.at[d, e])
        out["M1"].loc[d, b if r12.at[d, b] > r12.at[d, SAFE] else SAFE] = 1.0
        for e in sorted(ETF, key=lambda e: -r126.at[d, e] / v.at[d, e])[:2]:
            out["M2"].loc[d, e if r126.at[d, e] > r126.at[d, SAFE] else SAFE] += .5
        out["FIX"].loc[d, list(ETF)] = (.60, .25, .15)
        w = min(1.0, .15 / v60.at[d, "QQQ"])
        out["VOL"].loc[d, ["QQQ", SAFE]] = (w, 1 - w)
    ok = ma.loc[me].notna().all(axis=1) & r12.loc[me].notna().all(axis=1)
    return {k: x[ok] for k, x in out.items()}


def play(W: pd.DataFrame, C: pd.DataFrame, O: pd.DataFrame, cost: float) -> pd.Series:
    """每天收盤的淨值。月底決定、隔天開盤換；成本＝換手金額 × cost（賣一次、買一次各算）。"""
    cols, n = list(W.columns), len(C)
    c, o = C[cols].to_numpy(float), O[cols].to_numpy(float)
    at = {C.index.get_loc(d) + 1: w for d, w in zip(W.index, W.to_numpy(float)) if C.index.get_loc(d) + 1 < n}
    first = min(at)
    val, nav = None, np.full(n, np.nan)
    for t in range(first, n):
        if t in at:
            v0 = 1.0 if val is None else None
            vo = np.zeros(len(cols)) if val is None else val * o[t] / c[t - 1]
            tot = v0 if val is None else vo.sum()
            tgt = at[t] * tot
            fee = cost * np.abs(tgt - vo).sum()
            val = at[t] * (tot - fee) * c[t] / o[t]
        else:
            val = val * c[t] / c[t - 1]
        nav[t] = val.sum()
    return pd.Series(nav, index=C.index).dropna()


def stats(x: pd.Series) -> dict:
    return {"cagr": float((x.iloc[-1] / x.iloc[0]) ** (252 / max(1, len(x) - 1)) - 1), "mdd": float((1 - x / x.cummax()).max())}


def boot(x: np.ndarray, rng) -> dict:
    """年化對數超額的區間與單尾 p（在零假設下置中）。"""
    n, m = len(x), x.mean()
    s = rng.integers(0, n, (DRAWS, int(np.ceil(n / BLOCK))))
    c = np.r_[0.0, np.cumsum(np.r_[x, x[:BLOCK]])]
    b = (c[s + BLOCK] - c[s]).sum(1) / (s.shape[1] * BLOCK)
    return {"ex": 252 * float(m), "lo": 252 * float(np.quantile(b, .05)), "hi": 252 * float(np.quantile(b, .95)), "p": float((np.sum(b - m >= m) + 1) / (DRAWS + 1))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    C, O = load(Path(ap.parse_args().cache))
    T = targets(C)
    hold = {e: pd.DataFrame([[float(q == e) for q in (*ETF, SAFE)]], index=[next(iter(T.values())).index[0]], columns=[*ETF, SAFE]) for e in ETF}
    s0 = pd.Timestamp("2003-12-31")
    use = {k: w[w.index >= w.index[w.index <= s0][-1]] if (w.index <= s0).any() else w for k, w in {**T, **{e: hold[e].set_axis([T["FIX"].index[T["FIX"].index <= s0][-1]]) for e in ETF}}.items()}
    nav, nav2 = {k: play(w, C, O, COST) for k, w in use.items()}, {k: play(w, C, O, STRESS) for k, w in use.items()}
    rng, rows = np.random.default_rng(20270101), []
    lr = lambda x: np.log(x).diff()                                                                      # noqa: E731
    for k in [*NAME, *REF]:
        d = (lr(nav[k]) - lr(nav["SPY"])).dropna()
        r = {"id": k, "name": {**NAME, **REF}[k], "ref": k in REF, **stats(nav[k]), "per": {}, "stress_ex": 252 * float((lr(nav2[k]) - lr(nav2["SPY"])).dropna().mean())}
        for p, (a, b) in PER.items():
            q = nav[k][(nav[k].index >= a) & (nav[k].index <= (b or "2100-01-01"))]
            e = d[(d.index >= a) & (d.index <= (b or "2100-01-01"))]
            r["per"][p] = {**stats(q), "ex": 252 * float(e.mean())}
        w = use[k]
        r["turnover"] = float(w.diff().abs().sum(axis=1).iloc[1:].mean() * 12 / 2) if len(w) > 1 else 0.0
        r["now"] = {c: round(float(v), 4) for c, v in w.iloc[-1].items() if v > 0}
        if k != "SPY":
            r |= {"test": boot(d.to_numpy(), rng)}
        rows.append(r)
    adj = holm({r["id"]: r["test"]["p"] for r in rows if not r["ref"]})
    spy = next(r for r in rows if r["id"] == "SPY")
    for r in rows:
        if not r["ref"]:
            r["p_holm"] = adj[r["id"]]
            r["checks"] = {"統計": adj[r["id"]] <= .05, "三段都不輸": all(r["per"][p]["ex"] >= 0 for p in ("p1", "p2", "p3")), "回撤": r["mdd"] <= spy["mdd"] + .10, "成本加倍": r["stress_ex"] > 0}
            r["pass"] = all(r["checks"].values())
    ma = C.rolling(200).mean().iloc[-1]
    out = {"spec": "US-R8", "asof": str(C.index[-1].date()), "from": str(nav["SPY"].index[0].date()), "signal": str(T["FIX"].index[-1].date()), "rows": rows, "passed": sum(bool(r.get("pass")) for r in rows), "of": len(NAME),
           "trend": {e: {"above": float(C[e].iloc[-1] / ma[e] - 1), "r12": float(C[e].iloc[-1] / C[e].iloc[-253] - 1), "off_high": float(C[e].iloc[-1] / C[e].iloc[-252:].max() - 1)} for e in ETF},
           "curve": {k: [round(float(v), 4) for v in (nav[k] / nav[k].iloc[0]).resample("QE").last()] for k in [*NAME, *REF]}, "dates": [str(d.date()) for d in nav["SPY"].resample("QE").last().index]}
    f = Path(__file__).resolve().parents[1] / "kosto" / "data" / "us_round8.json"
    f.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    for r in rows:
        t = r.get("test") or {}
        print(f"{r['name']:<18} 年化 {r['cagr']:.1%} 回撤 {r['mdd']:.0%} 對SPY {100 * t.get('ex', 0):+.1f}[{100 * t.get('lo', 0):+.1f},{100 * t.get('hi', 0):+.1f}] p {r.get('p_holm')} 三段 {[round(100 * r['per'][p]['ex'], 1) for p in ('p1', 'p2', 'p3')]} 換手 {r['turnover']:.1f} 過 {r.get('pass')} 現在 {r['now']}")


if __name__ == "__main__":
    main()
