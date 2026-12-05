"""v3.5 美股第二輪研究重現腳本（docs/v3.5_protocol.md）：
下載標普 500 時點成分股資料集 → 4 母池 × 9 模型 × 3 期間 → 對 SPY 的驗收規則；並跑 5 個 ETF 策略。

    python scripts/us_research.py            # 下載約 240 MB、計算約 10 分鐘
    python scripts/us_research.py --audit    # v3.32：App 用的參考名單模型做隨機進場（D+O）檢驗 → artifacts/us_audit.json
資料：GitHub Johnbrick123/sp500-data（含被剔除、下市的成分股；1996 年後逐日核對）。只供研究，不影響 App。
（第一輪 v3.4 用的是 eshaanmattoo/us_stocks，只有目前仍掛牌的股票，結論見 docs/v3.4_us_protocol.md。）
"""
from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kosto.us import backtest as BT  # noqa: E402
from kosto.us import model as M  # noqa: E402

REL = "https://github.com/Johnbrick123/sp500-data/releases/download/data/"
PER = {"dev": ("2004-01-01", "2021-12-31"), "val": ("2022-01-01", "2024-12-31"), "blind": ("2025-01-01", None),
       "dev1": ("2004-01-01", "2013-12-31"), "dev2": ("2014-01-01", "2021-12-31")}
UNI = {"SP500": None, "SP300": 300, "SP200": 200, "SP100": 100}


def get(name: str) -> bytes:
    r = requests.get(REL + name, timeout=600)
    r.raise_for_status()
    return r.content


def panel():
    iv = pd.read_parquet(io.BytesIO(get("membership_intervals.parquet")))
    iv["end"] = iv["end"].fillna(pd.Timestamp("2100-01-01"))
    iv = iv[iv["end"] >= "2002-01-01"]
    p = pd.read_parquet(io.BytesIO(get("prices.parquet")), columns=["date", "ticker", "open", "close", "adj_close", "volume"])
    p = p[(p.date >= "2001-01-01") & p.ticker.isin(set(iv.ticker) | {"SPY"})]
    idx = pd.DatetimeIndex(sorted(p.loc[p.ticker == "SPY", "date"].unique()))

    def wide(c):
        return p.pivot_table(index="date", columns="ticker", values=c, aggfunc="last").reindex(idx)
    C, RAW, OP, V = wide("adj_close"), wide("close"), wide("open"), wide("volume")
    mem = pd.DataFrame(False, idx, C.columns)
    for _, r in iv.iterrows():
        if r.ticker in mem.columns:
            mem.loc[(idx >= r.start) & (idx < r.end), r.ticker] = True
    nt = pd.read_csv(io.BytesIO(get("no_trade_days.csv")), parse_dates=["date"])
    NT = pd.DataFrame(False, idx, C.columns)
    for _, r in nt[nt.date >= "2001-01-01"].iterrows():
        if r.ticker in NT.columns and r.date in NT.index:
            NT.at[r.date, r.ticker] = True
    return C, OP * (C / RAW), RAW * V, mem, NT


def main():
    C, O, DV, mem, NT = panel()
    spy = C.pop("SPY").pct_change()
    O, DV, mem, NT = (x.drop(columns="SPY", errors="ignore") for x in (O, DV, mem, NT))
    F = M.factors(C, None)
    start = int(np.searchsorted(C.index, pd.Timestamp("2003-01-02")))
    rows = []
    for un, top in UNI.items():
        U = M.sp_universe(C, DV, mem, top=top, no_trade=NT)
        for h, hc in M.HORIZONS.items():
            for m, w in M.MODELS.items():
                S = M.score(F, U, w)
                r = BT.run(C, O, S, U, hc["days"], k=M.TOP_K, hyst=hc["hyst"], cost=0.001, start=start)
                r2 = BT.run(C, O, S, U, hc["days"], k=M.TOP_K, hyst=hc["hyst"], cost=0.0025, start=start)
                for p, (a, z) in PER.items():
                    rows.append({"uni": un, "h": h, "model": m, "period": p, **BT.stats(r, spy, a, z),
                                 "excess_stress": BT.stats(r2, spy, a, z).get("excess")})
                print(un, h, m, flush=True)
    df = pd.DataFrame(rows)

    def passes(x):
        return x.excess >= 0.03 and x.ir >= 0.4 and x.mdd - x.bench_mdd >= -0.10 and x.fold_win >= 0.5 and x.excess_stress > 0
    df["pass"] = df.apply(passes, axis=1)
    pd.set_option("display.width", 220)
    print(df[df.period.isin(["dev", "val", "blind"])].pivot_table(index=["h", "uni", "model"], columns="period",
                                                                     values=["excess", "ir"]).round(3).to_string())
    print("開發期與驗證期都通過的組合：", df[df.period.isin(["dev", "val"])].groupby(["h", "uni", "model"])["pass"].all().sum())


def audit(out: str = "artifacts/us_audit.json"):
    """v3.32 內部稽核（docs/v3.32_audit.md）：App 實際用的美股參考名單模型（engine.REFERENCE）與動能觀察名單，
    對 SPY 做隨機進場（D+O）檢驗；「最近 3 年」與「2004～2021 開發期」分開列，App 讀 us_audit.json 顯示。"""
    import json
    from kosto import audit as AU
    from kosto.us import engine as UE
    C, O, DV, mem, NT = panel()
    spy = C.pop("SPY").pct_change()
    O, DV, mem, NT = (x.drop(columns="SPY", errors="ignore") for x in (O, DV, mem, NT))
    F = M.factors(C, None)
    start = int(np.searchsorted(C.index, pd.Timestamp("2003-01-02")))
    plan = dict(UE.REFERENCE)
    plan["watch"] = UE.WATCH
    hz = {"short": "短線", "mid": "中線", "long": "長線", "watch": "動能觀察"}
    ser_recent, ser_dev = {}, {}
    bn = (1 + spy.fillna(0)).cumprod()
    for h, (m, top) in plan.items():
        U = M.sp_universe(C, DV, mem, top=top, no_trade=NT)
        S = M.score(F, U, M.MODELS[m])
        days = M.HORIZONS.get(h, M.HORIZONS["mid"])
        r = BT.run(C, O, S, U, days["days"], k=M.TOP_K, hyst=days["hyst"], cost=0.001, start=start)
        nav = (1 + r.fillna(0)).cumprod()
        nm = f"美股個股・{hz[h]}（{m}）"
        ser_recent[nm + "・最近 3 年"] = (nav, bn, "SPY", "美股個股")
        ser_dev[nm + "・開發期 2004–2021"] = (nav, bn, "SPY", "美股個股")
        print("audit", h, m, top, flush=True)
    a = AU.matrix(ser_recent, years=3.0)
    b = AU.matrix(ser_dev, years=18.0, end="2021-12-31")
    df = pd.concat([a, b], ignore_index=True).drop(columns=["sample", "sample_dates"], errors="ignore")
    df["q"] = AU.bh_q(df["p_boot"].tolist())
    v = [AU.verdict(r) for r in df.to_dict("records")]
    df["code"], df["verdict"] = [x for x, _ in v], [y for _, y in v]
    js = {"built": pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d %H:%M"), "asof": str(C.index[-1].date()),
          "source": "Johnbrick123/sp500-data（標普 500 時點成分股、含已下市）", "rule": AU.RULE,
          "cells": json.loads(df.replace({np.nan: None}).to_json(orient="records", force_ascii=False))}
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(js, ensure_ascii=False), encoding="utf-8")
    print(df[["name", "O", "mean", "win", "t", "p_boot", "q", "verdict"]].round(3).to_string())


if __name__ == "__main__":
    audit() if "--audit" in sys.argv else main()
