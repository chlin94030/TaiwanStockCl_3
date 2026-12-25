"""v3.27 存股配息檢驗＋「同樣 10 萬元」比較（台股 ETF、選股模型、美股 ETF）。只做顯示與試算，不進選股模型。

為什麼要做：社群常見「高股息三本柱月月配」「880 萬月領 16～20 萬」這類說法。要回答三件事：
1. 數字是不是真的：用證交所除息資料算「近 12 個月實際領到多少」，再和「用最近一次配息年化」比——兩者差很多時，說法通常是拿最高的一次乘上去。
2. 配息不等於賺錢：ETF 配息是從淨值拿出來發（除息當天股價扣掉配息），真正的報酬是「含息總報酬」＝股價變化＋配息。
3. 跟 0050、選股模型、美股 ETF 比：同樣 10 萬元、同一段時間，最後變多少（含息再投入；美股換成台幣並扣 30% 股利預扣稅）。
資料：台股 ETF 含息淨值與除息紀錄（研究資料包 ETF_TR、etf_divs、etf_table）；選股模型＝每日研究的中線回測（含成本）；
美股＝Yahoo 日線（還原收盤）＋美元兌台幣（TWD=X）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TW_CORE = ["0050", "006208", "00922"]
TW_DIV = ["0056", "00878", "00919", "00713", "00918", "00929", "00939", "00927", "00881", "00406A"]
TW_GROUP = {**{c: "台股市值型" for c in TW_CORE}, **{c: "台股高股息" for c in ("0056", "00878", "00919", "00713", "00918", "00929", "00939")},
            "00927": "台股科技主題（配息）", "00881": "台股科技主題（配息）", "00406A": "台股主動式（月配）"}
US = [("VOO", "Vanguard 標普 500"), ("QQQ", "那斯達克 100"), ("VT", "全球股市"), ("SCHD", "美國高股息"),
      ("VYM", "美國高股息（大型）"), ("JEPI", "掩護性買權收益（類似 00406A）"), ("SMH", "半導體")]
FX = "TWD=X"
WHT = 0.30                        # 台灣居民領美股股利：美國預扣 30%（無租稅協定）
PERIODS = {"1年": 252, "3年": 756, "5年": 1260}
PRESETS = [
    {"key": "post", "name": "貼文：0056＋00878＋00919＋00406A（各 1 張）", "lots": {"0056": 1, "00878": 1, "00919": 1, "00406A": 1},
     "claim_text": "高股息三本柱先幫我打底月月配，再搭一檔 00406A"},
    {"key": "c1", "name": "留言：00927 50 張、00878 150 張、00919 150 張、00922 30 張、00881 30 張",
     "lots": {"00927": 50, "00878": 150, "00919": 150, "00922": 30, "00881": 30}, "cost": 8_800_000, "claim": (160_000, 200_000),
     "claim_text": "成本 880 萬左右，平均月月領 16～20 萬"},
    {"key": "c2", "name": "留言：退休配置（季配 0056、00878、00918、00919、00713＋月配 00406A、00929，各 10 萬元）",
     "amount": {c: 100_000 for c in ("0056", "00878", "00918", "00919", "00713", "00406A", "00929")},
     "claim_text": "季配高股息五檔＋月配息兩檔"},
]


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


# ---------------------------------------------------------------------------------------------- 配息紀錄
def divs_frame(meta: dict) -> pd.DataFrame:
    """研究資料包的除息紀錄 → (date, ticker, cash)。"""
    rows = meta.get("etf_divs") or []
    if not rows:
        return pd.DataFrame(columns=["date", "ticker", "cash"])
    d = pd.DataFrame(rows, columns=["date", "ticker", "cash"])
    d["date"] = pd.to_datetime(d["date"])
    d["cash"] = d["cash"].astype(float)
    return d[d["cash"] > 0].sort_values("date").reset_index(drop=True)


def schedule(dv: pd.DataFrame, code: str, asof, days: int = 365) -> dict:
    """近 days 天的除息：月份、次數、合計、最近一次（日期、金額）。"""
    asof = pd.Timestamp(asof)
    d = dv[(dv["ticker"] == code) & (dv["date"] > asof - pd.Timedelta(days=days)) & (dv["date"] <= asof)] if len(dv) else dv
    out = {"n": int(len(d)), "sum": float(d["cash"].sum()) if len(d) else 0.0, "months": sorted({int(m) for m in d["date"].dt.month}) if len(d) else [],
           "last_date": None, "last": np.nan, "first_seen": None}
    if len(d):
        out["last_date"], out["last"] = str(d["date"].iloc[-1].date()), float(d["cash"].iloc[-1])
    allc = dv[dv["ticker"] == code] if len(dv) else dv
    if len(allc):
        out["first_seen"] = str(allc["date"].iloc[0].date())
    return out


def pay_months(months: list) -> list:
    """台股 ETF 除息後約 3～4 週發放 → 入帳多半在下一個月。"""
    return sorted({m % 12 + 1 for m in months})


# ---------------------------------------------------------------------------------------------- 說法檢驗
def check(holdings: dict, table: pd.DataFrame, dv: pd.DataFrame, asof, prices: dict | None = None, by: str = "lots",
          cost: float | None = None, claim: tuple | None = None) -> dict:
    """holdings＝{代號: 張數}（by="lots"）或 {代號: 投入金額}（by="amount"）。
    近 12 個月實領＝近 12 個月每單位配息合計 × 單位數；用最近一次年化＝最近一次配息 × 近 12 個月次數 × 單位數。"""
    tb = table.set_index("ticker") if len(table) else table
    rows = []
    for code, q in holdings.items():
        px = _f((prices or {}).get(code))
        if not np.isfinite(px) and code in tb.index:
            px = _f(tb.loc[code, "close"])
        sc = schedule(dv, code, asof)
        units = q * 1000.0 if by == "lots" else (q / px if np.isfinite(px) and px > 0 else np.nan)
        val = units * px if np.isfinite(px) else np.nan
        run = sc["last"] * sc["n"] * units if sc["n"] else 0.0
        rows.append({"ticker": code, "name": str(tb.loc[code, "name"]) if code in tb.index else "", "units": units, "lots": units / 1000.0,
                     "price": px, "value": val, "n12": sc["n"], "sum12": sc["sum"], "cash12": sc["sum"] * units, "last_date": sc["last_date"],
                     "last": sc["last"], "run": run, "months": sc["months"], "pay": pay_months(sc["months"]),
                     "yield12": sc["sum"] / px if np.isfinite(px) and px > 0 else np.nan,
                     "run_yield": sc["last"] * sc["n"] / px if sc["n"] and np.isfinite(px) and px > 0 else np.nan,
                     "missing": code not in tb.index})
    val = float(np.nansum([r["value"] for r in rows]))
    cash12 = float(np.nansum([r["cash12"] for r in rows]))
    run = float(np.nansum([r["run"] for r in rows]))
    months = sorted({m for r in rows for m in r["months"]})
    out = {"rows": rows, "value": val, "cash12": cash12, "run": run, "m12": cash12 / 12, "mrun": run / 12,
           "y_value": cash12 / val if val > 0 else np.nan, "run_y_value": run / val if val > 0 else np.nan, "months": months,
           "pay_months": pay_months(months), "every_month": len(pay_months(months)) == 12, "cost": cost, "claim": claim,
           "missing": [r["ticker"] for r in rows if r["missing"]]}
    if cost:
        out["y_cost"] = cash12 / cost
        out["run_y_cost"] = run / cost
    out["verdict"] = verdict(out)
    return out


def verdict(c: dict) -> list:
    """說法對照（白話）。"""
    v = []
    lo_hi = c.get("claim")
    if lo_hi:
        lo, hi = lo_hi
        if c["m12"] >= lo:
            v.append(f"近 12 個月實領平均每月 {c['m12']:,.0f} 元，達到說法的 {lo / 1e4:.0f}～{hi / 1e4:.0f} 萬。")
        elif c["mrun"] >= lo:
            v.append(f"近 12 個月實領平均每月只有 {c['m12']:,.0f} 元；要用「最近一次配息 × 次數」年化（每月 {c['mrun']:,.0f} 元）才到 "
                     f"{lo / 1e4:.0f}～{hi / 1e4:.0f} 萬 → 說法是拿最近、最高的一次乘上去，不是過去一年的實際。")
        else:
            v.append(f"近 12 個月實領平均每月 {c['m12']:,.0f} 元、用最近一次年化每月 {c['mrun']:,.0f} 元，都不到說法的 {lo / 1e4:.0f} 萬。")
    if c.get("cost"):
        v.append(f"以成本 {c['cost'] / 1e4:,.0f} 萬算，近 12 個月現金殖利率 {c['y_cost']:.1%}（用最近一次年化 {c['run_y_cost']:.1%}）；"
                 f"以現在市值 {c['value'] / 1e4:,.0f} 萬算 {c['y_value']:.1%}。")
    elif c["value"] > 0:
        v.append(f"以現在市值 {c['value'] / 1e4:,.1f} 萬算，近 12 個月現金殖利率 {c['y_value']:.1%}（用最近一次年化 {c['run_y_value']:.1%}）。")
    if c["months"]:
        v.append(("除息月份涵蓋 12 個月 → 月月配說法成立" if len(c["months"]) == 12 else
                  f"近 12 個月除息月份：{'、'.join(str(m) for m in c['months'])} 月（共 {len(c['months'])} 個月）")
                 + "；入帳多半在除息後的下一個月。")
    if c["missing"]:
        v.append("資料包沒有：" + "、".join(c["missing"]) + "（未計入）。")
    return v


def need_capital(monthly: float, yld: float) -> float:
    """每月想領 monthly 元，以殖利率 yld 需要的本金。"""
    return monthly * 12 / yld if yld and yld > 0 else np.nan


# ---------------------------------------------------------------------------------------------- 10 萬元成長
def growth(idx: pd.Series, start, amount: float = 100_000.0) -> dict | None:
    """含息淨值（或任何累積指數）從 start（含之後第一個有值的日子）到最後：10 萬變多少、年化、最大回撤。"""
    s = idx.dropna()
    if not isinstance(s.index, pd.DatetimeIndex):
        return None
    s = s[s.index >= pd.Timestamp(start)]
    if len(s) < 15 or s.iloc[0] <= 0:
        return None
    n = s / s.iloc[0]
    yrs = max((s.index[-1] - s.index[0]).days / 365.25, 1e-9)
    tot = float(n.iloc[-1] - 1)
    return {"final": amount * float(n.iloc[-1]), "ret": tot, "cagr": (1 + tot) ** (1 / yrs) - 1 if yrs >= 0.9 and tot > -1 else np.nan,
            "mdd": float((n / n.cummax() - 1).min()), "start": str(s.index[0].date()), "end": str(s.index[-1].date()), "years": yrs}


def price_path(tr: pd.Series, cash: pd.Series, close_end: float) -> pd.Series:
    """由含息淨值與除息金額，從最後收盤往回推每天的收盤價：前一日收盤＝今日收盤 ÷ (1＋今日含息報酬)＋今日除息金額。"""
    s = tr.dropna()
    if len(s) < 2 or not np.isfinite(close_end):
        return pd.Series(dtype=float)
    r = (s / s.shift(1) - 1).to_numpy()
    c = cash.reindex(s.index).fillna(0.0).to_numpy()
    p = np.empty(len(s))
    p[-1] = close_end
    for k in range(len(s) - 1, 0, -1):
        p[k - 1] = p[k] / (1 + r[k]) + c[k]
    return pd.Series(p, index=s.index)


def cash_mode(tr: pd.Series, dv: pd.DataFrame, code: str, close_end: float, start, amount: float = 100_000.0,
              div_from=None) -> dict | None:
    """不再投入（配息領現金）：買進單位數、期間領到的現金、期末股價市值。
    除息紀錄（從 div_from 起）要涵蓋整段期間才算，否則回推的股價會錯 → 回傳 None。"""
    s = tr.dropna()
    s = s[s.index >= pd.Timestamp(start)]
    if len(s) < 15 or not np.isfinite(close_end) or (div_from is not None and s.index[0] < pd.Timestamp(div_from)):
        return None
    d = dv[dv["ticker"] == code] if len(dv) else dv
    cash = d.groupby("date")["cash"].sum() if len(d) else pd.Series(dtype=float)
    px = price_path(s, cash, close_end)
    if px.empty or px.iloc[0] <= 0:
        return None
    units = amount / float(px.iloc[0])
    got = float(cash[(cash.index > s.index[0]) & (cash.index <= s.index[-1])].sum() * units)
    return {"units": units, "cash": got, "value": units * float(px.iloc[-1]), "total": units * float(px.iloc[-1]) + got,
            "buy_px": float(px.iloc[0])}


# ---------------------------------------------------------------------------------------------- 美股 ETF（台幣、扣預扣稅）
def us_parse(payload: dict) -> pd.DataFrame:
    """Yahoo chart（日線、還原收盤）→ DataFrame(close, adj)，index＝美東日期。"""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        return pd.DataFrame(columns=["close", "adj"])
    r = res[0]
    ts = r.get("timestamp") or []
    off = int((r.get("meta") or {}).get("gmtoffset") or 0)
    ind = r.get("indicators") or {}
    q = (ind.get("quote") or [{}])[0] or {}
    adj = ((ind.get("adjclose") or [{}])[0] or {}).get("adjclose") or q.get("close") or []
    n = len(ts)
    cl = [_f(x) for x in (list(q.get("close") or []) + [None] * n)[:n]]
    aj = [_f(x) for x in (list(adj) + [None] * n)[:n]]
    f = pd.DataFrame({"close": cl, "adj": aj}, index=pd.to_datetime(np.asarray(ts, dtype="int64") + off, unit="s").normalize())
    f = f[(f["close"] > 0) & (f["adj"] > 0)]
    return f[~f.index.duplicated(keep="last")].sort_index()


def us_net(df: pd.DataFrame, wht: float = WHT) -> pd.Series:
    """美元日報酬：還原收盤（股利再投入）扣掉股利預扣稅。除息日的股利率＝1 − 前一日還原比例 ÷ 當日還原比例（不受分割影響）。"""
    if df is None or len(df) < 3:
        return pd.Series(dtype=float)
    f = df["adj"] / df["close"]
    dy = (1 - f.shift(1) / f).where(lambda x: x > 1e-6, 0.0).fillna(0.0)
    gross = df["adj"].pct_change().fillna(0.0)
    return gross - wht * dy


def to_twd(r_usd: pd.Series, fx: pd.Series) -> pd.Series:
    """美元報酬 → 台幣報酬：(1＋r) × 匯率變化 − 1（匯率＝1 美元兌台幣，往前補值）。"""
    if not len(r_usd) or fx is None or not len(fx):
        return pd.Series(dtype=float)
    x = fx.sort_index()
    x = x[~x.index.duplicated(keep="last")].reindex(r_usd.index.union(x.index)).ffill().reindex(r_usd.index)
    return ((1 + r_usd) * (x / x.shift(1)).fillna(1.0) - 1).where(x.notna())


def us_index(df: pd.DataFrame, fx: pd.Series | None, wht: float = WHT) -> pd.Series:
    """台幣計價、扣預扣稅後的累積指數（從 1 開始）。fx 為 None → 美元計價。"""
    r = us_net(df, wht)
    if fx is not None:
        r = to_twd(r, fx)
    r = r.dropna()
    return (1 + r).cumprod() if len(r) else r


def fetch_us(syms: list, rng: str = "10y", timeout: float = 15) -> dict:
    """Yahoo 日線（還原收盤）；抓不到的略過。"""
    import requests
    from .intraday import UA, YAHOO
    from .netsafe import source_ok
    if not source_ok("yahoo"):
        return {}
    s = requests.Session()
    out = {}
    for sym in syms:
        try:
            r = s.get(YAHOO + requests.utils.quote(sym, safe=""), headers=UA, timeout=timeout,
                      params={"range": rng, "interval": "1d", "includeAdjustedClose": "true", "events": "div,split"})
            r.raise_for_status()
            d = us_parse(r.json())
            if len(d) > 20:
                out[sym] = d
        except Exception:  # noqa: BLE001
            continue
    return out


# ---------------------------------------------------------------------------------------------- 一張表
def compare(start, tw_tr: pd.DataFrame, names: dict, codes: list, model: pd.Series | None, us: dict, dv: pd.DataFrame | None = None,
            close: dict | None = None, amount: float = 100_000.0, div_from=None) -> pd.DataFrame:
    """同一段時間、同樣 amount：台股 ETF（含息再投入；另算「配息領現金」的現金部分）、選股模型（回測）、美股 ETF（台幣、扣稅）。"""
    rows = []
    for c in codes:
        if c not in tw_tr:
            continue
        g = growth(tw_tr[c], start, amount)
        if not g:
            continue
        cm = cash_mode(tw_tr[c], dv, c, _f((close or {}).get(c)), start, amount, div_from) if dv is not None else None
        rows.append({"key": c, "name": names.get(c, ""), "group": TW_GROUP.get(c, "台股 ETF"), **g,
                     "cash": cm["cash"] if cm else np.nan, "price_value": cm["value"] if cm else np.nan})
    if model is not None and len(model.dropna()):
        g = growth(model, start, amount)
        if g:
            rows.append({"key": "模型", "name": "選股模型・中線（回測，含成本）", "group": "選股模型", **g, "cash": np.nan, "price_value": np.nan})
    for sym, (idx, nm) in us.items():
        g = growth(idx, start, amount)
        if g:
            rows.append({"key": sym, "name": nm, "group": "美股 ETF（台幣、扣 30% 股利稅）", **g, "cash": np.nan, "price_value": np.nan})
    out = pd.DataFrame(rows)
    if not len(out):
        return out
    out["late"] = pd.to_datetime(out["start"]) > pd.Timestamp(start) + pd.Timedelta(days=10)    # 上市較晚（期間較短，不能直接比）
    return out.sort_values("final", ascending=False).reset_index(drop=True)
