"""Wide date × ticker matrices built from the raw store.

Total-return construction (verified against real TWSE/TPEx/FinMind payloads):
    reference price  ref_t = close_t - signed change_t         (normal days, splits, capital reductions)
                     ref_t = 除權息參考價 from TWT49U / exDailyQ   (ex-right / ex-dividend days: 'X', '除息')
    daily return     r_t   = close_t / ref_t - 1                (dividend reinvested, split-safe)
    entry-day return oc_t  = close_t / open_t - 1               (buy at the open after the signal)
    limit-up open    lu_t  = open_t / ref_t - 1 >= 9.5%          (cannot be bought → no fill)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .sources.official import revenue_available_date
from .store import Store

STOCK_RE = r"^[1-9]\d{3}$"
F32 = np.float32


@dataclass
class Panel:
    dates: pd.DatetimeIndex
    tickers: pd.Index
    m: dict = field(default_factory=dict)            # name -> DataFrame (dates × tickers)
    info: pd.DataFrame = None                        # index ticker: name, sector, board
    bench: pd.Series = None                          # 0050 daily total return
    taiex: pd.Series = None                          # TAIEX close
    rev_m: pd.DataFrame = None                       # monthly revenue (index ym int, columns ticker)
    world: pd.DataFrame = None                       # v1.7 國際市場收盤，已對齊到「台股 T 日收盤後可知」（見 align_world）
    index_daily: pd.DataFrame = None                 # v1.9 加權指數日 K：open high low close volume(股) amount(元)
    etf_px: pd.DataFrame = None                      # v2.0 ETF 日行情（long format；只給 ETF 頁）
    etf_div: pd.DataFrame = None                     # v2.0 ETF 除息
    mkt_off: pd.DataFrame = None                     # v2.0 上市官方合計（三大法人買賣金額、融資金額）index=date
    fin: pd.DataFrame = None                         # v2.1 每季綜合損益（累計至該季）：ticker yq revenue gross op net eps
    corp: pd.DataFrame = None                        # v3.49.6 公司行動（除權息類別、現金、配股率）；只供交易帳重播，不進因子
    src_days: dict = field(default_factory=dict)     # v3.49.7 各來源「有檔案」的日子；分得出沒有資料與真的 0（只給 B1b 用）
    bs: pd.DataFrame = None                          # v3.54.0 每季資產負債表與現金流量表
    holders_ver: pd.DataFrame = None                 # v3.54.0 集保每一版與第一次收到的時間（kosto/firstseen.py）
    holders_raw: pd.DataFrame = None                 # v3.49.8 集保股權分散（每週原始列，date＝資料日，不是公布日）
    src_rows: dict = field(default_factory=dict)     # v3.49.8 各來源每天每檔有沒有原始列（DataFrame bool）
    src_files: dict = field(default_factory=dict)    # v3.49.8 各來源的 date、ticker（算每個市場每天的檔案狀態）
    synthetic: bool = False
    quality: dict = field(default_factory=dict)

    def __getitem__(self, k):
        return self.m[k]

    def has(self, k) -> bool:
        return k in self.m and np.isfinite(self.m[k].to_numpy(dtype=float)).any()


def _pivot(f: pd.DataFrame, col: str, dates, tickers) -> pd.DataFrame:
    if f is None or f.empty or col not in f:
        return pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=F32)
    g = f[["date", "ticker", col]].drop_duplicates(["date", "ticker"], keep="last")
    p = g.set_index(["date", "ticker"])[col].astype(F32).unstack("ticker")
    p.columns = p.columns.astype(str)
    return p.reindex(index=dates, columns=tickers).astype(F32)


def align_world(w: pd.DataFrame, dates: pd.DatetimeIndex, stale_days: int = 10) -> pd.DataFrame:
    """國際市場收盤 → 台股交易日 T 在收盤後（研究時間）已知的值（不偷看未來）。
    美股/匯率：美國（倫敦）日期 ≤ T−1 的最後收盤（T 日晚上的美股在台北凌晨才收盤）；
    日韓：T 日收盤（台北 14:30 前已收）。超過 stale_days 沒有新資料 → NaN。"""
    from .sources.world import US
    if w is None or w.empty:
        return pd.DataFrame(index=dates)
    out = {}
    for k, g in w.groupby("ticker"):
        s = g.dropna(subset=["close"]).drop_duplicates("date", keep="last").set_index("date")["close"].astype(float).sort_index()
        if s.empty:
            continue
        look = dates - pd.Timedelta(days=1) if k in US else dates
        pos = s.index.searchsorted(look, side="right") - 1
        val = np.where(pos >= 0, s.to_numpy()[np.clip(pos, 0, None)], np.nan)
        age = np.where(pos >= 0, (look - s.index[np.clip(pos, 0, None)]).days, 9999)
        out[str(k)] = np.where(age <= stale_days, val, np.nan)
    return pd.DataFrame(out, index=dates)


def build_panel(store: Store, start=None, end=None, min_names_per_day: int = 50) -> Panel:
    price = store.read("price", start, end)
    if price.empty:
        raise ValueError("沒有價格資料：請先執行資料建置（或 demo）")
    price["ticker"] = price["ticker"].astype(str)
    for c in ("board", "event", "name"):
        if c in price:
            price[c] = price[c].astype("category")   # memory: ~4.5M rows on the full market
    stocks = price[price["ticker"].str.match(STOCK_RE)]
    counts = stocks.dropna(subset=["close"]).groupby("date").size()
    dates = pd.DatetimeIndex(sorted(counts[counts >= min(min_names_per_day, counts.max() * 0.5)].index))
    tickers = pd.Index(sorted(stocks["ticker"].unique()))
    P = Panel(dates=dates, tickers=tickers)
    P.synthetic = (store.root / "SYNTHETIC_DEMO_DATA").exists()

    for c in ("open", "high", "low", "close", "volume", "amount", "change"):
        P.m[c] = _pivot(stocks, c, dates, tickers)
    for c in ("open", "high", "low", "close"):
        P.m[c] = P.m[c].where(P.m[c] > 0)
    ev = stocks.assign(ev=(stocks["event"].astype(str).replace({"nan": ""}) != "").astype(F32))
    event = _pivot(ev, "ev", dates, tickers).fillna(0) > 0

    exr = store.read("exright", start, end)
    exref = _pivot(exr, "ref", dates, tickers) if not exr.empty else _pivot(None, "ref", dates, tickers)
    P.corp = exr[[c for c in ("date", "ticker", "xkind", "cash", "stock") if c in exr]].copy() if not exr.empty and "xkind" in exr else None
    close = P.m["close"]
    prev_close = close.ffill().shift(1)
    ref = close - P.m["change"]
    ref = ref.where(exref.isna(), exref)                      # official ex-rights reference wins
    # TWSE also prints 'X' on non-dividend days (創新板, 全額交割, first day after a halt…). Real dividend days are
    # in the ex-rights table; for the rest the previous close IS the reference (verified: 97% move < ±10%).
    ref = ref.where(ref.notna() | ~close.notna(), prev_close)  # missing change → previous close
    ratio = ref / prev_close
    ref = ref.where((ratio > 0.02) & (ratio < 50) | prev_close.isna())
    ret = close / ref - 1
    first_days = close.notna().cumsum() <= 5                  # IPO honeymoon: no price limit
    bad = (ret.abs() > 0.105) & ~first_days & exref.isna()
    P.quality["suspicious_returns"] = int(bad.to_numpy().sum())
    P.quality["x_days_using_prev_close"] = int((event & exref.isna() & close.notna()).to_numpy().sum())
    ret = ret.where(~bad)
    P.m["ref"] = ref.astype(F32)
    P.m["ret"] = ret.fillna(0).astype(F32)                    # non-trading day = 0 return
    P.m["oc"] = (close / P.m["open"] - 1).astype(F32)
    P.m["gap"] = (P.m["open"] / ref - 1).astype(F32)
    P.m["tradable"] = (close.notna() & (P.m["volume"] > 0)).astype(bool)
    P.m["adj"] = (1 + P.m["ret"].astype(float)).cumprod().where(close.ffill().notna()).astype(F32)
    P.m["listed_days"] = close.notna().cumsum().astype(F32)

    # benchmark / index
    b = price[price["ticker"] == "0050"].set_index("date").reindex(dates)
    if not b.empty and b["close"].notna().any():
        bref = b["close"] - b["change"]
        bex = exr[exr["ticker"] == "0050"].set_index("date")["ref"].reindex(dates) if not exr.empty else None
        if bex is not None:
            bref = bref.where(bex.isna(), bex)
        bref = bref.fillna(b["close"].ffill().shift(1))      # 'X' without a dividend → previous close
        br = (b["close"] / bref - 1).fillna(0)
        badb = br.abs() > 0.105                               # v3.32 稽核：0050 一天最多漲跌 10%，超過＝分割／除息沒處理好或資料錯誤
        P.quality["bench_bad_days"] = int(badb.sum())
        P.quality["bench_bad_dates"] = [str(x.date()) for x in br.index[badb]][:10]
        P.bench = br.where(~badb, 0.0)
    t = price[price["ticker"] == "TAIEX"].set_index("date").reindex(dates)
    if not t.empty and t["close"].notna().any():
        P.taiex = t["close"].ffill()

    # shares: TPEx from daily quotes, TWSE from MI_QFIIS monthly (or FinMind) → forward fill
    sh = store.read("shares", None, end)
    sh_daily = _pivot(stocks, "shares", dates, tickers) if "shares" in stocks else None
    sh_m = None
    if not sh.empty:
        sh_m = sh.pivot_table(index="date", columns="ticker", values="shares", aggfunc="last")
        sh_m = sh_m.reindex(columns=tickers)
        sh_m = sh_m.reindex(sh_m.index.union(dates)).ffill().reindex(dates).astype(F32)
        fr = sh.pivot_table(index="date", columns="ticker", values="foreign_ratio", aggfunc="last").reindex(columns=tickers)
        P.m["foreign_ratio"] = fr.reindex(fr.index.union(dates)).ffill(limit=40).reindex(dates).astype(F32)
    shares = sh_daily if sh_daily is not None else pd.DataFrame(np.nan, index=dates, columns=tickers, dtype=F32)
    if sh_m is not None:
        shares = shares.fillna(sh_m)
    shares = shares.ffill().bfill(limit=60)
    P.m["shares"] = shares.astype(F32)
    P.m["mcap"] = (close.ffill() * shares).astype(F32)

    # chips
    inst = store.read("institutional", start, end)
    for c in ("foreign", "trust", "dealer", "total"):
        P.m[c] = _pivot(inst, c, dates, tickers).where(P.m["tradable"]).fillna(0).astype(F32)
    P.src_days["institutional"] = pd.DatetimeIndex(inst["date"].unique()) if not inst.empty else None
    P.src_rows["institutional"] = _pivot(inst, "total", dates, tickers).notna()      # v3.49.8 當天檔案裡有沒有這一檔（只給 B1c 與狀態表用）
    P.quality["institutional_coverage"] = float((inst["date"].nunique() / len(dates)) if not inst.empty else 0)
    P.quality["institutional_last"] = str(pd.Timestamp(inst["date"].max()).date()) if not inst.empty else None
    mg = store.read("margin", start, end)
    for c in ("mbal", "mlimit", "sbal"):
        P.m[c] = _pivot(mg, c, dates, tickers).ffill(limit=5).astype(F32)
    P.src_days["margin"] = pd.DatetimeIndex(mg["date"].unique()) if not mg.empty else None
    P.m["mbal_raw"] = _pivot(mg, "mbal", dates, tickers)                             # v3.49.8 原始餘額（沒有沿用前值）
    P.src_files = {"institutional": inst[["date", "ticker"]] if not inst.empty else None, "margin": mg[["date", "ticker"]] if not mg.empty else None}
    P.quality["margin_coverage"] = float((mg["date"].nunique() / len(dates)) if not mg.empty else 0)
    P.quality["margin_last"] = str(pd.Timestamp(mg["date"].max()).date()) if not mg.empty else None

    # TDCC weekly big holders (optional; forward-filled up to 3 weeks)
    ho = store.read("holders", start, end)
    P.holders_raw = ho if not ho.empty else None                 # v3.49.8 每週原始列（資料日）；研究因子依公布時間另外對齊
    try:                                                         # v3.54.0 每週資料的每一版（附第一次收到的時間）；修訂只能從收到那天起生效
        from .firstseen import FirstSeen
        hv = FirstSeen(store.raw).read("holders")
        P.holders_ver = hv if len(hv) else None
    except Exception:  # noqa: BLE001
        P.holders_ver = None
    for c in ("big400", "big1000", "retail50", "holders"):
        P.m[c] = _pivot(ho, c, dates, tickers).reindex(dates)
        if not ho.empty:
            hp = ho[["date", "ticker", c]].drop_duplicates(["date", "ticker"], keep="last")
            hp = hp.set_index(["date", "ticker"])[c].astype(F32).unstack("ticker").reindex(columns=tickers)
            P.m[c] = hp.reindex(hp.index.union(dates)).ffill(limit=25).reindex(dates).astype(F32)

    # valuation
    va = store.read("valuation", start, end)
    for c in ("pe", "pb", "dy"):
        P.m[c] = _pivot(va, c, dates, tickers).ffill(limit=5).astype(F32)
    P.m["pe"] = P.m["pe"].where(P.m["pe"] > 0)
    P.quality["valuation_coverage"] = float((va["date"].nunique() / len(dates)) if not va.empty else 0)
    P.quality["valuation_last"] = str(pd.Timestamp(va["date"].max()).date()) if not va.empty else None

    # monthly revenue (point-in-time mapping happens in factors)
    rv = store.read("revenue")
    if not rv.empty:
        rv["ticker"] = rv["ticker"].astype(str)
        rm = rv.pivot_table(index="ym", columns="ticker", values="revenue", aggfunc="last").reindex(columns=tickers)
        per = pd.period_range(pd.Period(f"{rm.index.min() // 100}-{rm.index.min() % 100:02d}", "M"),
                              pd.Period(f"{rm.index.max() // 100}-{rm.index.max() % 100:02d}", "M"), freq="M")
        P.rev_m = rm.reindex([p.year * 100 + p.month for p in per])  # contiguous months for YoY shifts
    P.quality["revenue_months"] = 0 if rv.empty else int(rv["ym"].nunique())

    wraw = store.read("world")
    P.world = align_world(wraw, dates)
    if not wraw.empty:
        sox = wraw[wraw["ticker"].astype(str) == "SOX"]
        P.quality["world_last"] = str(pd.Timestamp((sox if len(sox) else wraw)["date"].max()).date())
    ix = store.read("index")
    if not ix.empty:
        ix = ix[ix["ticker"].astype(str) == "TAIEX"].drop_duplicates("date", keep="last").set_index("date").sort_index()
        P.index_daily = ix[[c for c in ("open", "high", "low", "close", "volume", "amount") if c in ix]].astype(float)
    P.quality["world_series"] = int(P.world.shape[1])
    for key, attr in (("etf", "etf_px"), ("etf_div", "etf_div")):              # v2.0 ETF（不進選股模型）
        try:
            f = store.read(key, None, end)
        except Exception:  # noqa: BLE001
            f = pd.DataFrame()
        if not f.empty:
            f = f.copy()
            f["ticker"] = f["ticker"].astype(str)
            for c in ("name", "board", "event"):
                if c in f:
                    f[c] = f[c].astype(object)
            setattr(P, attr, f)
    try:
        fi = store.read("fin")
        if not fi.empty:
            fi = fi.copy()
            fi["ticker"] = fi["ticker"].astype(str)
            P.fin = fi
    except Exception:  # noqa: BLE001
        pass
    try:
        bs = store.read("bs")                                    # v3.54.0 資產負債與現金流量；還沒蒐集到就沒有
        P.bs = bs.assign(ticker=bs["ticker"].astype(str)) if not bs.empty else None
    except Exception:  # noqa: BLE001
        P.bs = None
    try:
        mo = store.read("mkt", None, end)
        if not mo.empty:
            P.mkt_off = mo.drop_duplicates("date", keep="last").set_index("date").sort_index().drop(columns=["ticker"], errors="ignore")
    except Exception:  # noqa: BLE001
        pass

    info = store.read("info")
    names = price.dropna(subset=["name"]).groupby("ticker")["name"].last() if "name" in price else pd.Series(dtype=str)
    boards = price.groupby("ticker")["board"].last()
    P.info = pd.DataFrame(index=tickers)
    # plain strings (categoricals from the memory-saving read break fillna on pandas 2.x)
    P.info["name"] = names.astype(object).reindex(tickers)
    P.info["board"] = boards.astype(object).reindex(tickers)
    P.info["sector"] = "NA"
    if not info.empty:
        inf = info.drop_duplicates("ticker", keep="last").set_index("ticker")
        P.info["name"] = P.info["name"].fillna(inf["name"].astype(object).reindex(tickers))
        P.info["sector"] = inf["sector"].astype(object).reindex(tickers).fillna("NA")
    P.info["name"] = P.info["name"].fillna(pd.Series(tickers, index=tickers))
    P.info = P.info.astype(object)
    return P


def day_after_deadline(dates: pd.DatetimeIndex, due: pd.Timestamp) -> pd.Timestamp:
    """期限遇假日順延到第一個營業日；公司可以在期限當天深夜才申報，所以再下一個交易日才算「一定看得到」。"""
    if len(dates) and due < dates[0]:
        return due + pd.offsets.BDay(1)
    i = int(np.searchsorted(dates, due))
    if i + 1 < len(dates):
        return dates[i + 1]
    d = dates[i] if i < len(dates) else pd.offsets.BDay(0).rollforward(due)                    # 還沒到的期限：先跳過週末；真正的休市日等有行情才知道
    return d + pd.offsets.BDay(1)


def revenue_daily(P: Panel, func) -> pd.DataFrame:
    """Map a monthly revenue-derived matrix (index ym) to trading days using the filing deadline."""
    if P.rev_m is None or P.rev_m.empty:
        return pd.DataFrame(np.nan, index=P.dates, columns=P.tickers, dtype=F32)
    table = func(P.rev_m.sort_index())
    exact = getattr(P, "rev_exact", False)                                # v3.49.9 修正基準 B1c：展延與保險業的真正期限；B0 維持「次月 10 日」

    def spread(monthly, due):
        monthly = monthly.copy()
        monthly.index = pd.DatetimeIndex([due(ym) for ym in monthly.index])
        monthly = monthly[~monthly.index.duplicated(keep="last")]
        # a value is usable on the first trading day >= its availability date
        out = monthly.reindex(monthly.index.union(P.dates)).ffill(limit=None).reindex(P.dates)
        # Availability is per security. An unrelated filing must not refresh stale values.
        stamp = pd.DataFrame(np.broadcast_to(monthly.index.to_numpy()[:,None], monthly.shape),
                             index=monthly.index, columns=monthly.columns).where(monthly.notna())
        stamp = stamp.reindex(monthly.index.union(P.dates)).ffill().reindex(P.dates)
        return out.where(stamp.ge(P.dates - pd.Timedelta(days=75), axis="index"))
    if not exact:
        return spread(table, revenue_available_date).astype(F32)
    from .sources.official import INSURERS, revenue_due
    out = spread(table, lambda ym: day_after_deadline(P.dates, revenue_due(ym)))
    ins = [c for c in table.columns if str(c) in INSURERS]
    if ins:
        out[ins] = spread(table[ins], lambda ym: day_after_deadline(P.dates, revenue_due(ym, True)))
    return out.astype(F32)
