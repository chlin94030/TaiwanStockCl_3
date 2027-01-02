"""v3.57.0 美股第七輪（docs/v3.57.0_protocol.md 第 2 節；先登錄再跑）：以標普 500、那斯達克 100、半導體的「龍頭」為母池，四個固定候選 × 三個母池 × 三個期間。

    python scripts/us_round7.py --cache /某個資料夾       # 第一次下載約 240 MB；計算約 10 分鐘 → kosto/data/us_round7.json
只供研究；App 依協定 2.5 的規則決定顯示哪一個候選。"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from kosto.us import backtest as BT  # noqa: E402
from kosto.us import leaders as LD  # noqa: E402
from kosto.us import model as M  # noqa: E402

SNAP = "https://github.com/Johnbrick123/sp500-data/releases/download/snapshot-2026-12/"          # 每月不再更動的快照，誰來跑都一樣
LIVE = "https://github.com/Johnbrick123/sp500-data/releases/download/data/"
NDX = "https://raw.githubusercontent.com/jmccarrell/n100tickers/main/src/nasdaq_100_ticker_history/n100-ticker-changes-{y}.yaml"
PER = {"dev": ("2004-01-01", "2021-12-31"), "dev1": ("2004-01-01", "2013-12-31"), "dev2": ("2014-01-01", "2021-12-31"), "val": ("2022-01-01", "2024-12-31"), "recent": ("2025-01-01", None), "all": ("2004-01-01", None)}
COST, STRESS, BLOCK, DRAWS = .001, .002, 60, 4000
ALIAS = {"PCLN": "BKNG", "YHOO": "AABA", "FB": "META", "HANS": "MNST", "ERTS": "EA", "SYMC": "GEN", "DISCA": "WBD", "JDSU": "VIAV", "WLTW": "WTW", "TMUS": "TMUS", "LINTA": "QRTEA", "QVCA": "QRTEA", "MYL": "VTRS",
         "SIRI": "SIRI", "VIA": "PARA", "VIAB": "PARA", "CTRX": "CTRX", "ANTM": "ELV", "LMCA": "FWONK", "UAUA": "UAL", "SBUX": "SBUX", "CMCSK": "CMCSA", "WFMI": "WFM", "KRFT": "KHC", "FISV": "FI"}
# 半導體（設計、製造、設備）：標普 500 或那斯達克 100 曾經的成分股；固定名單，不依結果調整
SEMI = ("ADI ALTR AMAT AMCC AMD ASML AVGO BRCM CNXT CRUS ENTG FSLR_NO GFS INTC KLAC LLTC LRCX LSCC LSI MCHP MPWR MRVL MU MXIM NSM NVDA NVLS NXPI ON PMCS QCOM QRVO SNDK SWKS TER TXN VTSS XLNX ATML IDTI ISIL MCRL RFMD "
        "TQNT ARM ALAB CRDO TSEM MTSI SITM").split()


def get(cache: Path, name: str, url: str) -> Path:
    p = cache / name
    if not p.is_file():
        r = requests.get(url, timeout=900)
        r.raise_for_status()
        p.write_bytes(r.content)
    return p


def ndx_members(cache: Path) -> list[tuple[pd.Timestamp, set]]:
    """那斯達克 100 的時點成分股：[(生效日, 代號集合)]。YAML 會把代號 ON 讀成 True，這裡改回來。"""
    fix = lambda xs: {"ON" if x is True else "NO" if x is False else str(x) for x in (xs or [])}                   # noqa: E731
    out = []
    for y in range(2001, 2027):
        d = yaml.safe_load(get(cache, f"ndx_{y}.yaml", NDX.format(y=y)).read_text(encoding="utf-8"))
        cur = fix(d["tickers_on_Jan_1"])
        out.append((pd.Timestamp(f"{y}-01-01"), set(cur)))
        for k, c in sorted((d.get("changes") or {}).items()):
            cur = (cur - fix(c.get("difference"))) | fix(c.get("union"))
            out.append((pd.Timestamp(k), set(cur)))
    return sorted(out, key=lambda x: x[0])


def panel(cache: Path) -> dict:
    iv = pd.read_parquet(get(cache, "membership_intervals.parquet", SNAP + "membership_intervals.parquet"))
    iv["end"] = iv["end"].fillna(pd.Timestamp("2100-01-01"))
    p = pd.read_parquet(get(cache, "prices.parquet", SNAP + "prices.parquet"), columns=["date", "ticker", "open", "close", "adj_close", "volume"])
    p = p[p["date"] >= "2001-01-01"]
    etf = [t for t in ("SPY", "QQQ", "SOXX") if t in set(p["ticker"])]
    idx = pd.DatetimeIndex(sorted(p.loc[p["ticker"] == "SPY", "date"].unique()))
    labels = set(p["ticker"])
    dead = {}
    for t in labels:
        m = re.fullmatch(r"(.+)-(\d{6})", t)
        if m:
            dead.setdefault(m.group(1), []).append((m.group(2), t))

    def label(t: str, day: pd.Timestamp) -> str | None:
        """當時的代號 → 資料裡的標籤：已下市的帶年月尾碼；改名的查表。"""
        for a in (t, ALIAS.get(t, "")):
            for ym, lab in sorted(dead.get(a, [])):
                if ym >= f"{day:%Y%m}":
                    return lab
            if a in labels:
                return a
        return None
    snaps = ndx_members(cache)
    ndx_lab, cover = [], []
    for day, s in snaps:
        got = {t: label(t, day) for t in s}
        ndx_lab.append((day, {v for v in got.values() if v}))
        if day.month == 1 and day.day == 1:
            cover.append({"year": day.year, "members": len(s), "priced": sum(v is not None for v in got.values()), "missing": sorted(t for t, v in got.items() if v is None)})
    semi = {t for t in labels if t.split("-")[0] in SEMI}
    want = set(iv.loc[iv["end"] >= "2002-01-01", "ticker"]) | set().union(*(s for _, s in ndx_lab)) | semi
    p = p[p["ticker"].isin(want | set(etf))]
    wide = lambda c: p.pivot_table(index="date", columns="ticker", values=c, aggfunc="last").reindex(idx).astype("float64")      # noqa: E731
    C = wide("adj_close")
    RAW, OP, V = (wide(c).reindex(columns=C.columns) for c in ("close", "open", "volume"))
    O = OP * (C / RAW)                                                                                                  # 還原開盤
    f = lambda: pd.DataFrame(False, idx, C.columns)                                                                      # noqa: E731
    sp, nd, NT = f(), f(), f()
    for r in iv.itertuples():
        if r.ticker in sp.columns:
            sp.loc[(idx >= r.start) & (idx < r.end), r.ticker] = True
    for (a, s), b in zip(ndx_lab, [d for d, _ in ndx_lab[1:]] + [pd.Timestamp("2100-01-01")]):
        cols = [t for t in s if t in nd.columns]
        nd.loc[(idx >= a) & (idx < b), cols] = True
    nt = pd.read_csv(get(cache, "no_trade_days.csv", LIVE + "no_trade_days.csv"), parse_dates=["date"])
    for r in nt[nt["date"] >= "2001-01-01"].itertuples():
        if r.ticker in NT.columns and r.date in NT.index:
            NT.at[r.date, r.ticker] = True
    return {"C": C, "O": O, "RAW": RAW, "V": V, "sp": sp, "ndx": nd, "NT": NT, "semi": semi, "cover": cover, "etf": etf}


def boot_p(r: pd.Series, b: pd.Series, a: str) -> tuple[float, float, float]:
    """逐日對數超額的環狀區塊重抽：單尾 p 與 90% 區間（年化）。3.58.0（RC23-18）：p 在「平均超額是 0」的假設下算——先把序列減掉自己的平均再重抽，
    看有多少次會大到觀察值；以前算的是重抽平均小於等於 0 的比例，那是區間的另一種寫法，不是檢定。"""
    x = (np.log1p(r) - np.log1p(b)).dropna()
    x = x[x.index >= a].to_numpy()
    n, k = len(x), int(np.ceil(len(x) / BLOCK))
    g = np.random.default_rng(357)
    st = g.integers(0, n, (DRAWS, k))
    m = np.array([x[(s[:, None] + np.arange(BLOCK)) % n].ravel()[:n].mean() for s in st])
    return float((1 + (m - x.mean() >= x.mean()).sum()) / (1 + DRAWS)), float(np.quantile(m, .05) * 252), float(np.quantile(m, .95) * 252)


def holm(p: list[float]) -> list[float]:
    o = np.argsort(p)
    out, run = np.empty(len(p)), 0.0
    for i, k in enumerate(o):
        run = max(run, min(1.0, (len(p) - i) * p[k]))
        out[k] = run
    return out.tolist()


def main(cache: Path, out: Path) -> dict:
    P = panel(cache)
    a_ = P["sp"] & P["C"].notna()
    volcov = {int(y): round(float(x), 3) for y, x in ((a_ & (P["V"] > 0)).sum(axis=1) / a_.sum(axis=1)).groupby(a_.index.year).mean().items() if y >= 2004}
    C, O, V = P["C"], P["O"], P["V"]
    etf = P["etf"]
    stk = [t for t in C.columns if t not in etf]
    DV = (P["RAW"] * V)[stk]
    adv = DV.rolling(60, min_periods=40).mean()
    F = {**M.factors(C[stk], V[stk], need={"MOMVOL", "HIGH252", "LOWIDIO", "LOWVOL", "REV5", "MOM12_1", "RS120", "MOM120x20"}), "SIZE": adv}
    up = LD.uptrend(C[stk])
    ok = (P["RAW"][stk] >= 5) & (C[stk].notna().cumsum() >= 260) & adv.notna() & ~P["NT"][stk].rolling(5, min_periods=1).max().astype(bool)
    ok = LD.one_class(ok, adv)                                                                      # 協定 2.7：同公司兩種股票只留一種
    semi = pd.Series([t in P["semi"] for t in stk], index=stk)
    U = {"SPX": LD.top(ok & P["sp"][stk], adv, 100), "NDX": LD.top(ok & P["ndx"][stk], adv, 50), "SEMI": (ok & (P["sp"][stk] | P["ndx"][stk])).loc[:, :] & semi}
    bench = {"SPX": "SPY", "NDX": "QQQ", "SEMI": "SOXX"}
    k_of = {"SPX": 10, "NDX": 10, "SEMI": 5}
    rows, cur = [], {}
    advr = adv.where(ok & (P["sp"][stk] | P["ndx"][stk])).rank(axis=1, ascending=False)
    for pool in ("SPX", "NDX", "SEMI"):
        b = C[bench[pool]].pct_change().dropna()
        u, K = U[pool], k_of[pool]
        for cand in LD.CANDS:
            S, mask = LD.scores(cand, F, u, up)
            for h, v in M.HORIZONS.items():
                res = {}
                for tag, cost in (("", COST), ("stress", STRESS)):
                    if cand == "LEAD":
                        CC, OO = C[stk + [bench[pool]]], O[stk + [bench[pool]]]
                        UU = mask.reindex(columns=CC.columns).fillna(False).astype(bool)
                        ch = LD.chooser(mask.to_numpy(bool), adv.to_numpy(), stk, bench[pool], K)
                        r, log = BT.run(CC, OO, None, UU | True, v["days"], K, v["hyst"], cost=cost, chooser=ch, track=True)
                    else:
                        r, log = BT.run(C[stk], O[stk], S, mask, v["days"], K, v["hyst"], cost=cost, track=True)
                    res[tag] = (r, log)
                r, log = res[""]
                row = {"pool": pool, "cand": cand, "h": h}
                for per, (a, z) in PER.items():
                    s = BT.stats(r, b, a, z)
                    s2 = BT.stats(res["stress"][0], b, a, z)
                    row[per] = {kk: round(float(s[kk]), 4) for kk in ("cagr", "bench", "excess", "ir", "mdd", "bench_mdd", "fold_win")} | {"stress": round(float(s2["excess"]), 4)}
                p, lo, hi = boot_p(r, b, "2004-01-01")
                yrs = (r.index[-1] - pd.Timestamp("2004-01-01")).days / 365.25
                lg = log[log["date"] >= "2004-01-01"]
                nm = [t for ns in lg["names"].iloc[-60:] for t in ns if t in advr.columns]
                row |= {"p": round(p, 4), "lo": round(lo, 4), "hi": round(hi, 4), "turn_yr": round(float(lg["turnover"].sum() / yrs / max(1, v["days"] // 5)), 2), "adv_rank": round(float(np.nanmedian([advr.iloc[-1].get(t, np.nan) for t in nm])), 1)}
                d, vv = row["dev"], row["val"]
                row["pass"] = bool(d["excess"] >= .03 and vv["excess"] >= .03 and d["ir"] >= .4 and vv["ir"] >= .4 and d["mdd"] >= d["bench_mdd"] - .1 and vv["mdd"] >= vv["bench_mdd"] - .1 and d["fold_win"] >= .5 and vv["fold_win"] >= .5
                                   and d["stress"] > 0 and vv["stress"] > 0 and row["dev1"]["excess"] > 0 and row["dev2"]["excess"] > 0)
                row["economic_pass"] = row["pass"]
                row["worst"] = round(min(row["dev1"]["excess"], row["dev2"]["excess"], vv["excess"]), 4)
                rows.append(row)
                cur[f"{pool}|{cand}|{h}"] = list(log["names"].iloc[-1])
                print(pool, cand, h, {k2: row[k2]["excess"] for k2 in ("dev1", "dev2", "val", "recent")}, "p", row["p"], "通過" if row["pass"] else "", flush=True)
    for r_, q in zip(rows, holm([x["p"] for x in rows])):
        r_["p_holm"] = round(q, 4)
        r_["stat_pass"] = bool(q <= .10)
        r_["coverage_pass"] = bool(min(volcov.values()) >= .9 and (r_["pool"] != "NDX" or min(c["priced"] / max(1, c["members"]) for c in P["cover"]) >= .9))      # 每一年都要九成以上的成分股有價有量
        r_["pass"] = bool(r_["economic_pass"] and r_["stat_pass"] and r_["coverage_pass"])
    show = {}
    for pool in ("SPX", "NDX", "SEMI"):
        for h in M.HORIZONS:
            x = max((r_ for r_ in rows if r_["pool"] == pool and r_["h"] == h), key=lambda q: q["worst"])
            show[f"{pool}|{h}"] = x["cand"]
    js = {"built": "2027-01-01", "asof": str(C.index[-1].date()), "source": "Johnbrick123/sp500-data snapshot-2026-12；jmccarrell/n100tickers（MIT）", "periods": PER, "cost": COST, "stress": STRESS, "k": k_of, "bench": bench, "rows": rows, "show": show,
          "ndx_cover": P["cover"], "volume_cover": volcov, "pool_size": {k: int(v.loc["2004-01-01":].sum(axis=1).median()) for k, v in U.items()}, "last_picks": cur, "tests": len(rows), "passed": sum(r_["pass"] for r_ in rows)}
    out.write_text(json.dumps(js, ensure_ascii=False, indent=0), encoding="utf-8")
    print("顯示：", show, "｜通過", js["passed"], "／", js["tests"])
    return js


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parents[1] / "kosto" / "data" / "us_round7.json"))
    a = ap.parse_args()
    main(Path(a.cache), Path(a.out))
