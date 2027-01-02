"""真實台股歷史 → App 的原始資料庫（3.58.0，RC23）。

    git clone --depth 1 https://github.com/maxhse/tw-stock-data
    git clone --depth 1 https://github.com/yangzhijie0204/tw-stock-extra
    python verification/real_store.py <tw-stock-data> <tw-stock-extra> <輸出資料夾> [起年]

兩個公開專案都是把證交所、櫃買中心、公開資訊觀測站的官方資料逐日存檔，2014 年起，含後來下市的股票。
原始檔註明僅供研究，所以這裡只放轉檔程式與版本編號，不放資料本身。轉完以後就能用 cli.py bundle、research、rc21-replay 在部署前跑真實歷史。

時點規則（寧可晚，不可早）：
· 月營收用「第一次公布的數字」rev0；沒有更正紀錄才用目前的數字。可用日沿用 App 的規則（次月 10 日後）。
· 財報只有更正後的版本，可用日用法定期限，不用會計師核閱日。
· 產業別只有今天的分類，已下市的寫 NA（和使用者正式環境相同）。
· 2014～2024 年上市股票的更名、下市照當天的檔案，不往回補。"""
from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto.sources.official import revenue_available_date  # noqa: E402
from kosto.store import Store  # noqa: E402

# 0050 配息不在上面的資料裡。2021 年起由使用者正式環境的每日報酬反推、和證交所公告相同；更早的照基金公告，再用加權報酬指數檢查。
DIV_0050 = {"2014-10-24": 1.55, "2015-10-26": 2.0, "2016-07-28": .85, "2017-02-08": 1.7, "2017-07-31": .7, "2018-01-29": 2.2, "2018-07-23": .7, "2019-01-22": 2.3, "2019-07-19": .7, "2020-01-31": 2.9, "2020-07-21": .7,
            "2021-01-22": 3.05, "2021-07-21": .35, "2022-01-21": 3.2, "2022-07-18": 1.8, "2023-01-30": 2.6, "2023-07-18": 1.9, "2024-01-17": 3.0, "2024-07-16": 1.0, "2025-01-17": 2.7, "2025-07-21": .36, "2026-01-22": 1.0, "2026-07-21": .6}
STOCK = r"^[1-9]\d{3}$"


def _j(p: Path) -> dict:
    with gzip.open(p) as f:
        return json.load(f)


def _rows(d: dict, cols: list[str]) -> pd.DataFrame:
    out = []
    for m in ("twse", "tpex"):
        x = d.get(m) or {}
        if x:
            f = pd.DataFrame.from_dict(x, orient="index", columns=cols)
            f["board"] = m.upper()
            out.append(f)
    if not out:
        return pd.DataFrame(columns=[*cols, "board", "ticker"])
    f = pd.concat(out)
    f["ticker"] = f.index.astype(str)
    return f.reset_index(drop=True)


def main(a: str, b: str, out: str, y0: int = 2014) -> None:
    A, B, st = Path(a) / "data", Path(b) / "data", Store(out)
    names = json.loads((A / "ohlcv/names.json").read_text(encoding="utf-8"))
    names = {k: (v if isinstance(v, str) else (v.get("name") or v.get("n") or k)) for k, v in names.items()}
    ref = pd.read_csv(A / "ohlcv/ref.csv", dtype={"code": str}).set_index(["date", "code"])["ref"]
    ex = pd.read_csv(A / "market/exdiv.csv", dtype={"code": str})
    tw = pd.concat([pd.read_csv(A / "public/twii.csv"), pd.read_csv(A / "public/twii_extra.csv")]).drop_duplicates("date").sort_values("date")
    tw["change"] = tw["close"].diff()
    ys = [y for y in range(y0, 2100) if (A / f"ohlcv/{y}").is_dir()]
    px50 = {}
    for y in ys:
        P, I, S = [], [], []
        seen_month: set = set()
        for p in sorted((A / f"ohlcv/{y}").glob("*.json.gz")):
            day = p.name[:10]
            f = _rows(_j(p), ["open", "high", "low", "close", "volume", "amount", "n"])
            f = f[f["ticker"].str.match(STOCK) | (f["ticker"] == "0050")]
            f.insert(0, "date", day)
            P.append(f.drop(columns="n"))
            q = A / f"insti/{y}/{p.name}"
            if q.is_file():
                g = _rows(_j(q), ["foreign", "trust", "dealer", "total"])
                g = g[g["ticker"].str.match(STOCK)]
                g.insert(0, "date", day)
                I.append(g.drop(columns="board"))
            q = A / f"mcap/{y}/{p.name}"
            if day[:7] not in seen_month and q.is_file():
                g = _rows(_j(q), ["shares", "fshares", "mcap"])
                g = g[g["ticker"].str.match(STOCK) & (g["shares"] > 0)]
                if len(g) > 800:
                    seen_month.add(day[:7])
                    g.insert(0, "date", day)
                    g["foreign_ratio"] = g["fshares"] / g["shares"] * 100
                    S.append(g[["date", "ticker", "shares", "foreign_ratio"]])
        f = pd.concat(P, ignore_index=True)
        f["name"] = f["ticker"].map(names).fillna(f["ticker"])
        k = pd.MultiIndex.from_arrays([f["date"], f["ticker"]])
        r = ref.reindex(k).to_numpy(float)                                                       # 減資、面額變更、分割的恢復買賣參考價
        f["change"] = np.where(np.isfinite(r), f["close"].to_numpy(float) - r, np.nan)
        f["event"], f["shares"] = "", np.nan
        b50 = f[f["ticker"] == "0050"].set_index("date")["close"].astype(float)
        px50.update(b50.to_dict())
        t = tw[tw["date"].str[:4] == str(y)]
        ix = pd.DataFrame({"date": t["date"], "ticker": "TAIEX", "board": "INDEX", "name": "加權指數", "close": t["close"], "change": t["change"], "event": ""})
        st.append("price", pd.concat([f, ix], ignore_index=True))
        for nm, L in (("institutional", I), ("shares", S)):
            if L:
                st.append(nm, pd.concat(L, ignore_index=True))
        for nm, cols in (("margin", ["mbal", "mlimit", "sbal"]), ("valuation", ["pe", "pb", "yield"])):
            L = []
            for p in sorted((B / f"{nm}/{y}").glob("*.csv")) if (B / f"{nm}/{y}").is_dir() else []:
                g = pd.read_csv(p, dtype={"code": str})
                g = g[g["code"].str.match(STOCK)]
                if len(g):
                    g = g[["code", *cols]].rename(columns={"code": "ticker", "yield": "dy"})
                    g.insert(0, "date", f"{p.stem[:4]}-{p.stem[4:6]}-{p.stem[6:8]}")
                    L.append(g)
            if L:
                st.append(nm, pd.concat(L, ignore_index=True))
        print(y, "價", len(f), "法人", sum(map(len, I)), "股數", sum(map(len, S)), flush=True)
    ex = ex[ex["code"].str.match(STOCK)]
    kind = ex["type"].map({"息": "息", "權": "權", "權息": "權息"}).fillna(ex["type"])
    e = pd.DataFrame({"date": ex["date"], "ticker": ex["code"], "board": "", "before": ex["before"], "ref": ex["ref"], "xkind": kind, "cash": ex["cash"], "stock": ex["stock"]})
    s50 = pd.Series(px50).sort_index()
    d50 = [(d, s50[:d].iloc[-2]) for d in DIV_0050 if d in s50.index and d[:4] >= str(y0)]
    e = pd.concat([e, pd.DataFrame([{"date": d, "ticker": "0050", "board": "TWSE", "before": b0, "ref": b0 - DIV_0050[d], "xkind": "息", "cash": DIV_0050[d], "stock": 0.0} for d, b0 in d50])], ignore_index=True)
    st.append("exright", e)
    R = []
    for p in sorted((A / "rev/month").glob("*.csv.gz")):
        g = pd.read_csv(p, dtype={"co": str}, keep_default_na=False, na_values=[""])
        g = g[g["co"].str.match(STOCK) & g["market"].isin(["上市", "上櫃", "興櫃"])]
        v = g["rev0"].where(g["rev0"].notna(), g["rev"]).astype(float) * 1000
        R.append(pd.DataFrame({"ticker": g["co"], "ym": int(p.name[:6]), "revenue": v, "avail_date": revenue_available_date(int(p.name[:6]))}))
    st.append("revenue", pd.concat(R, ignore_index=True).dropna(subset=["revenue"]))
    ind = pd.read_csv(A / "industry/official.csv", dtype=str)
    st.append("info", pd.DataFrame({"ticker": ind["代號"], "name": ind["名稱"], "sector": ind["產業"], "board": ind["市場"].map({"上市": "TWSE", "上櫃": "TPEX"})}))
    F, BS = [], []
    for p in sorted((A / "fin/core").glob("*.csv.gz")):
        g = pd.read_csv(p, dtype={"co": str})
        g = g[g["co"].str.match(STOCK)]
        yq = int(p.name[:4]) * 10 + int(p.name[5])
        F.append(pd.DataFrame({"ticker": g["co"], "yq": yq, "revenue": g["revenue"], "gross": g["gross"], "op": g["op_income"], "net": g["ni_parent"].fillna(g["ni"]), "eps": g["eps"]}))
        x = pd.DataFrame({"ticker": g["co"], "yq": yq})
        for c, k in (("assets", "assets"), ("liab", "liabilities"), ("equity", "equity"), ("ca", "cur_assets"), ("cl", "cur_liab"), ("cfo", "cfo"), ("cfi", "cfi"), ("cff", "cff"), ("cash", "cash"), ("receivable", "receivable"), ("inventory", "inventory"), ("capex", "capex"), ("st_debt", "st_debt"), ("bonds", "bonds"), ("lt_loans", "lt_loans")):
            x[c] = g[k].to_numpy(float) if k in g else np.nan
        x["ncl"] = x["liab"] - x["cl"]
        BS.append(x)
    st.append("fin", pd.concat(F, ignore_index=True))
    st.append("bs", pd.concat(BS, ignore_index=True))
    W = []
    for key, fn, col in (("SOX", "sox.csv", "sox"), ("IXIC", "nasdaq.csv", "nasdaq"), ("TWD", "fx.csv", "usdtwd")):
        g = pd.read_csv(A / f"public/{fn}")
        W.append(pd.DataFrame({"date": g["date"], "ticker": key, "close": g[col].astype(float)}))
    new = json.loads((A / "us/k_new.json").read_text(encoding="utf-8")) if (A / "us/k_new.json").is_file() else {}
    for key, fn in (("TSM", "TSM"), ("VIX", "_VIX"), ("GSPC", "_GSPC")):
        p = A / f"us/k/{fn}.json"
        if p.is_file():
            g = json.loads(p.read_text(encoding="utf-8"))
            W.append(pd.DataFrame({"date": pd.to_datetime(np.array(g["t"]), unit="D").strftime("%Y-%m-%d"), "ticker": key, "close": np.array(g["c"], float)}))
            n = new.get(fn.replace("_", "^")) or []
            if n:
                W.append(pd.DataFrame({"date": pd.to_datetime([q[0] for q in n], unit="D").strftime("%Y-%m-%d"), "ticker": key, "close": [float(q[4]) for q in n]}))
    st.append("world", pd.concat(W, ignore_index=True).dropna())
    tv = pd.read_csv(A / "public/market.csv")[["date", "turnover"]]
    ix = tw.merge(tv, on="date", how="left")
    st.append("index", pd.DataFrame({"date": ix["date"], "ticker": "TAIEX", "open": ix["open"], "high": ix["high"], "low": ix["low"], "close": ix["close"], "volume": np.nan, "amount": ix["turnover"] * 1e8}))
    print(st.summary().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4], *(int(x) for x in sys.argv[4:5]))
