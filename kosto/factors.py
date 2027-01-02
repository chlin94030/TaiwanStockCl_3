"""Factor registry: 技術面 T / 籌碼面 C / 基本面 F / 科斯托蘭尼 K.

Every factor is computed from information available at the close of date t (no look-ahead):
rolling windows end at t, revenue is mapped by its legal filing deadline, and nothing uses
returns after t. `direction` is the economic prior (+1 higher is better, 0 = let data decide);
the optimiser never flips a prior sign — if training data disagree, the factor weight goes to 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .panel import Panel, revenue_daily

F32 = np.float32


@dataclass(frozen=True)
class Factor:
    name: str
    family: str          # T C F K
    direction: int       # +1 / 0
    horizons: tuple      # subset of ("short","mid","long")
    zh: str
    func: Callable


REGISTRY: dict[str, Factor] = {}
ALL_H = ("short", "mid", "long")


def factor(name, family, direction, horizons, zh):
    def deco(fn):
        REGISTRY[name] = Factor(name, family, direction, tuple(horizons), zh, fn)
        return fn
    return deco


# ------------------------------------------------------------------ cached intermediates
class Ctx:
    """Lazy cache of shared intermediate matrices (float64 for numerical safety)."""

    def __init__(self, P: Panel):
        self.P = P
        self._c = {}

    def get(self, key, fn):
        if key not in self._c:
            v = fn()
            if isinstance(v, pd.DataFrame) and len(v.dtypes) and (v.dtypes == np.float64).all():
                v = v.astype(np.float32)  # halves peak memory on the full market (≈1,900 × 2,400)
            self._c[key] = v
        return self._c[key]

    def slim(self, keep=()) -> None:
        """v3.51.0 因子都算完以後，放掉後面用不到的共用中間值（全市場約 0.9 GB）。之後真的又用到會照原來的公式重算，數值相同。"""
        self._c = {k: v for k, v in self._c.items() if k in keep}

    @property
    def adj(self):
        return self.get("adj", lambda: self.P["adj"].astype(float).ffill())

    @property
    def scale(self):  # adjusted / raw price ratio (for adjusting high/low)
        return self.get("scale", lambda: self.adj / self.P["close"].astype(float).ffill())

    @property
    def hi(self):
        return self.get("hi", lambda: (self.P["high"].astype(float) * self.scale).fillna(self.adj))

    @property
    def lo(self):
        return self.get("lo", lambda: (self.P["low"].astype(float) * self.scale).fillna(self.adj))

    @property
    def vol(self):
        return self.get("vol", lambda: self.P["volume"].astype(float).where(self.P["tradable"]))

    def ma(self, n):
        return self.get(f"ma{n}", lambda: self.adj.rolling(n, min_periods=max(2, int(n * 0.8))).mean())

    def vma(self, n):
        return self.get(f"vma{n}", lambda: self.vol.rolling(n, min_periods=max(2, int(n * 0.6))).mean())

    def amt(self, n):
        return self.get(f"amt{n}", lambda: self.P["amount"].astype(float).where(self.P["tradable"])
                        .rolling(n, min_periods=max(2, int(n * 0.6))).mean())

    def mom(self, n, skip=0):
        return self.get(f"mom{n}_{skip}", lambda: self.adj.shift(skip) / self.adj.shift(n) - 1)

    def rsum(self, name, n):
        return self.get(f"sum_{name}{n}", lambda: self.P[name].astype(float).rolling(n, min_periods=max(1, n // 2)).sum())

    @property
    def mbal(self):
        return self.get("mbal", lambda: self.P["mbal"].astype(float))

    @property
    def shares(self):
        return self.get("shares", lambda: self.P["shares"].astype(float).where(self.P["shares"] > 0))


def ema(df, span):
    return df.ewm(span=span, adjust=False, min_periods=span).mean()


# ================================================================== 技術面 Technical
@factor("t_mom20", "T", 1, ("mid", "long"), "20日動能")
def _t_mom20(c): return c.mom(20)


@factor("t_mom60", "T", 1, ("mid", "long"), "60日動能")
def _t_mom60(c): return c.mom(60)


@factor("t_mom120x20", "T", 1, ("mid", "long"), "中期動能(120日扣近20日)")
def _t_mom120(c): return c.mom(120, 20)


@factor("t_rs120", "T", 1, ("mid", "long"), "相對0050強度(120日)")
def _t_rs120(c): return c.mom(120)   # cross-sectional rank = rank of (stock − 0050) 120-day return (V23.1 rs_0050_120)


@factor("t_rev5", "T", 1, ("short",), "短期反轉(近5日跌多)")
def _t_rev5(c): return -c.mom(5)


@factor("t_ma_align", "T", 1, ALL_H, "均線多頭排列")
def _t_ma_align(c):
    a = c.adj
    s = ((a > c.ma(5)).astype(float) + (c.ma(5) > c.ma(10)).astype(float) + (c.ma(10) > c.ma(20)).astype(float)
         + (c.ma(20) > c.ma(60)).astype(float)) / 4
    return s + 5 * (c.ma(20) / c.ma(20).shift(5) - 1)


@factor("t_above_ma60", "T", 1, ("mid", "long"), "站上季線幅度")
def _t_ma60(c): return c.adj / c.ma(60) - 1


@factor("t_high20", "T", 1, ("short", "mid"), "接近20日新高")
def _t_high20(c): return c.adj / c.hi.rolling(20, min_periods=15).max()


@factor("t_high252", "T", 1, ("long",), "接近一年新高")
def _t_high252(c): return c.adj / c.adj.rolling(252, min_periods=120).max()


@factor("t_kd", "T", 1, ("short",), "KD(9) K-D")
def _t_kd(c):
    lo9, hi9 = c.lo.rolling(9, min_periods=9).min(), c.hi.rolling(9, min_periods=9).max()
    rsv = ((c.adj - lo9) / (hi9 - lo9).where(hi9 > lo9)).fillna(0.5)
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean()
    d = k.ewm(alpha=1 / 3, adjust=False).mean()
    return (k - d).where(c.adj.notna())


@factor("t_macd", "T", 1, ("short", "mid"), "MACD柱狀體")
def _t_macd(c):
    m = ema(c.adj, 12) - ema(c.adj, 26)
    return (m - ema(m, 9)) / c.adj


@factor("t_rsi_health", "T", 1, ("short", "mid"), "RSI健康區(接近60)")
def _t_rsi(c):
    d = c.adj.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = 100 * up / (up + dn).where(up + dn > 0)
    return -(rsi - 60).abs()


@factor("t_lowvol", "T", 1, ("mid", "long"), "低波動")
def _t_lowvol(c): return -c.P["ret"].astype(float).where(c.P["tradable"]).rolling(60, min_periods=40).std()


@factor("t_lowidio", "T", 1, ("mid", "long"), "低特異波動(60日，扣除大盤)")
def _t_lowidio(c):
    """V23.1 residual_lowvol60: volatility of the part of daily returns not explained by the equal-weight market."""
    ret = c.P["ret"].astype(float).where(c.P["tradable"])
    mkt = ret.mean(axis=1)
    mm, mv = mkt.rolling(60, min_periods=40).mean(), mkt.rolling(60, min_periods=40).var()
    beta = (ret.mul(mkt, axis=0).rolling(60, min_periods=40).mean() - ret.rolling(60, min_periods=40).mean().mul(mm, axis=0)).div(mv, axis=0)
    return -ret.sub(beta.mul(mkt, axis=0)).rolling(60, min_periods=40).std()


@factor("t_vol_surge", "T", 0, ("short",), "量能放大(5/60日量比)")
def _t_vsurge(c): return np.log(c.vma(5) / c.vma(60))


# ================================================================== 籌碼面 Chips
def _per_volume(c, col, n):
    return c.rsum(col, n) / (c.vma(20) * n)


@factor("c_foreign5", "C", 1, ("short", "mid"), "外資5日買超(占量)")
def _c_f5(c): return _per_volume(c, "foreign", 5)


@factor("c_foreign20", "C", 1, ALL_H, "外資20日買超(占量)")
def _c_f20(c): return _per_volume(c, "foreign", 20)


@factor("c_trust5", "C", 1, ("short", "mid"), "投信5日買超(占量)")
def _c_t5(c): return _per_volume(c, "trust", 5)


@factor("c_trust20", "C", 1, ALL_H, "投信20日買超(占量)")
def _c_t20(c): return _per_volume(c, "trust", 20)


@factor("c_dealer5", "C", 0, ("short",), "自營商5日買賣超")
def _c_d5(c): return _per_volume(c, "dealer", 5)


@factor("c_inst60", "C", 1, ("mid", "long"), "三大法人60日累計買超(占股本)")
def _c_i60(c): return c.rsum("total", 60) / c.shares


@factor("c_inst_streak", "C", 1, ("short", "mid"), "外資/投信連續買超天數")
def _c_streak(c):
    """B0 凍結用的舊算法：真的 0 與缺檔都沿用前一天的連續數（RC20 6.1 指出的瑕疵）。B0 要逐位元不變，所以不改；
    修正版在 states.streak（B1c、B0R、競賽、畫面都用那一個），「兩者同一天都買」另有自己的代號 c_both_streak（kosto/signals20.py）。"""
    x = (c.P["foreign"].astype(float) + c.P["trust"].astype(float)).to_numpy()
    out = np.zeros_like(x)
    run = np.zeros(x.shape[1])
    for t in range(x.shape[0]):
        v = x[t]
        run = np.where(v > 0, np.maximum(run, 0) + 1, np.where(v < 0, np.minimum(run, 0) - 1, run))
        out[t] = run
    return pd.DataFrame(np.clip(out, -10, 10), index=c.P.dates, columns=c.P.tickers).where(c.adj.notna())


@factor("c_margin_chg20", "C", 1, ("short", "mid"), "融資20日減少(占量)")
def _c_mchg(c):
    m = c.mbal
    return -((m - m.shift(20)) * 1000 / (c.vma(20) * 20))


@factor("c_short_ratio", "C", 0, ("short", "mid"), "券資比")
def _c_sr(c): return c.P["sbal"].astype(float) / c.mbal.where(c.mbal > 0)


@factor("c_foreign_hold", "C", 1, ("mid", "long"), "外資持股比率60日變化")
def _c_fh(c):
    if "foreign_ratio" not in c.P.m:
        return pd.DataFrame(np.nan, index=c.P.dates, columns=c.P.tickers)
    fr = c.P["foreign_ratio"].astype(float)
    return fr - fr.shift(60)


@factor("c_inst2y", "C", 1, ("long",), "近2年法人累計買超(占市值)")
def _c_i2y(c):
    val = (c.P["total"].astype(float) * c.P["close"].astype(float).ffill()).rolling(500, min_periods=120).sum()
    return val / c.P["mcap"].astype(float).rolling(250, min_periods=60).mean()


# ================================================================== 基本面 Fundamental
def _rev(c, fn, key):
    return c.get(key, lambda: revenue_daily(c.P, fn).astype(float))


def _yoy(r, n=1):
    s = r.rolling(n, min_periods=n).sum()
    return (s / s.shift(12) - 1).where(s.shift(12) > 0).clip(-1, 5)


@factor("f_rev_yoy", "F", 1, ("mid", "long"), "月營收年增率")
def _f_yoy(c): return _rev(c, lambda r: _yoy(r, 1), "rev_yoy1")


@factor("f_rev_yoy3", "F", 1, ("mid", "long"), "近3月營收年增率")
def _f_yoy3(c): return _rev(c, lambda r: _yoy(r, 3), "rev_yoy3")


@factor("f_rev_accel", "F", 1, ("mid", "long"), "營收成長加速")
def _f_acc(c): return _rev(c, lambda r: _yoy(r, 3) - _yoy(r, 12), "rev_acc")


@factor("f_rev_streak", "F", 1, ("mid", "long"), "月營收連續年增月數")
def _f_streak(c):
    def fn(r):
        y = _yoy(r, 1).to_numpy(dtype=float)
        out = np.full_like(y, np.nan)
        run = np.zeros(y.shape[1])
        for i in range(len(y)):
            v = y[i]
            ok = np.isfinite(v)
            run = np.where(ok, np.where(v > 0, run + 1, 0), 0)
            out[i] = np.where(ok, np.minimum(run, 12), np.nan)
        return pd.DataFrame(out, index=r.index, columns=r.columns)
    return _rev(c, fn, "rev_streak")


@factor("f_rev_high", "F", 1, ("mid", "long"), "營收創新高程度(3月/24月高)")
def _f_high(c):
    return _rev(c, lambda r: r.rolling(3, min_periods=3).sum() / r.rolling(3, min_periods=3).sum()
                .rolling(24, min_periods=12).max(), "rev_high")


def _valuation_present(c):
    return c.P["pb"].notna()


@factor("f_ep", "F", 1, ("mid", "long"), "盈餘殖利率(1/本益比)")
def _f_ep(c): return (1 / c.P["pe"].astype(float)).where(c.P["pe"].notna(), -0.05).where(_valuation_present(c))


@factor("f_bp", "F", 1, ("long",), "淨值股價比(1/PB)")
def _f_bp(c): return 1 / c.P["pb"].astype(float).where(c.P["pb"] > 0)


@factor("f_dy", "F", 1, ("long",), "現金殖利率")
def _f_dy(c): return c.P["dy"].astype(float)


@factor("f_roe", "F", 1, ("mid", "long"), "ROE(=PB/PE)")
def _f_roe(c):
    pe, pb = c.P["pe"].astype(float), c.P["pb"].astype(float)
    return (pb / pe).where(pe.notna(), -0.05).where(_valuation_present(c)).clip(-0.5, 1.0)


def eps_ttm(c):
    """Trailing-4Q EPS implied by the exchange's daily P/E (close / PE). PE is blank when EPS ≤ 0 → NaN.
    The exchange updates PE after each quarterly report, so this is point-in-time without a separate
    financial-statement feed (v1.3, idea taken from Alpha Radar V23.1's eps_growth_yoy)."""
    return c.get("eps_ttm", lambda: (c.P["close"].astype(float) / c.P["pe"].astype(float)).where(c.P["pe"] > 0))


@factor("f_eps_yoy", "F", 1, ("mid", "long"), "EPS年增(由本益比推算)")
def _f_eps_yoy(c):
    e = eps_ttm(c)
    prev = e.shift(250)
    return (e / prev - 1).where((prev > 0) & (e > 0)).clip(-1, 5)


def rsi14(c):
    d = c.adj.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    return c.get("rsi14", lambda: 100 * up / (up + dn).where(up + dn > 0))


@factor("f_size", "F", 0, ("mid", "long"), "小市值(−log市值)")
def _f_size(c): return -np.log(c.P["mcap"].astype(float).where(c.P["mcap"] > 0))


# ================================================================== v1.7 國際連動／產業鏈輪動（研究候選；未通過驗收者由 sparse_exclude 排除）
def _wser(c, key):
    W = c.P.world
    if W is None or key not in W or not np.isfinite(W[key].to_numpy(dtype=float)).any():
        return None
    return W[key].astype(float)


def _nan_like(c):
    return pd.DataFrame(np.nan, index=c.P.dates, columns=c.P.tickers)


def _beta_to(c, key, n=120):
    """個股日報酬對「同一交易日已發生」的國際市場報酬的滾動 β（美股＝前一夜，日韓＝同日）。"""
    def calc():
        w = _wser(c, key)
        if w is None:
            return None
        x = w.pct_change(fill_method=None).where(lambda v: v.abs() < 0.25)
        ret = c.P["ret"].astype(float).where(c.P["tradable"])
        m = ret.notna() & x.notna().to_numpy()[:, None]
        r0, x0 = ret.where(m), m.mul(x, axis=0).where(m)
        mp = max(40, int(n * 0.6))
        ex, er = x0.rolling(n, min_periods=mp).mean(), r0.rolling(n, min_periods=mp).mean()
        cov = (r0 * x0).rolling(n, min_periods=mp).mean() - ex * er
        var = (x0 * x0).rolling(n, min_periods=mp).mean() - ex * ex
        return cov / var.where(var > 1e-10)
    return c.get(f"beta_{key}{n}", calc)


@factor("g_us_beta", "T", 0, ALL_H, "對美股費半連動(β)")
def _g_us_beta(c):
    b = _beta_to(c, "SOX")
    return _nan_like(c) if b is None else b


@factor("g_us_lead", "T", 1, ALL_H, "美股費半趨勢×連動(β×費半20日)")
def _g_us_lead(c):
    b, w = _beta_to(c, "SOX"), _wser(c, "SOX")
    return _nan_like(c) if b is None else b.mul(w / w.shift(20) - 1, axis=0)


@factor("g_asia_lead", "T", 1, ALL_H, "韓股趨勢×連動(β×KOSPI 20日)")
def _g_asia_lead(c):
    b, w = _beta_to(c, "KS11"), _wser(c, "KS11")
    return _nan_like(c) if b is None else b.mul(w / w.shift(20) - 1, axis=0)


@factor("g_fx_flow", "T", 1, ALL_H, "台幣升值×外資持股(熱錢流向)")
def _g_fx_flow(c):
    w = _wser(c, "TWD")
    if w is None or "foreign_ratio" not in c.P.m:
        return _nan_like(c)
    return c.P["foreign_ratio"].astype(float).mul(-(w / w.shift(20) - 1), axis=0)


def chain_groups(P: Panel) -> pd.Series:
    """每檔股票的產業鏈族群（電子上游-半導體…；同 App 標籤）。"""
    from .chain import label
    sec = P.info["sector"] if P.info is not None and "sector" in P.info else pd.Series("NA", index=P.tickers)
    return pd.Series([label(t, s)["group"] for t, s in zip(P.tickers, sec.reindex(P.tickers).fillna("NA"))], index=P.tickers)


@factor("t_ind_mom", "T", 1, ("mid", "long"), "族群動能(同產業鏈其他股60日)")
def _t_ind_mom(c):
    g = c.get("chain_groups", lambda: chain_groups(c.P))
    m = c.mom(60).astype(float).replace([np.inf,-np.inf],np.nan)
    ok = m.notna()
    out = _nan_like(c)
    for grp, cols in g.groupby(g).groups.items():
        if len(cols) < 3:
            continue
        sub, k = m[cols], ok[cols]
        tot, n = sub.sum(axis=1, min_count=1), k.sum(axis=1)
        peers = n.to_numpy()[:, None] - k.to_numpy()
        delta = tot.to_numpy()[:, None] - sub.fillna(0).to_numpy()
        ex = np.divide(delta, peers, out=np.full_like(delta, np.nan), where=peers>=2)
        out[cols] = ex
    return out.where(c.adj.notna())


# ================================================================== v1.9 候選因子（預先宣告研究；未通過者由 inactive_factors 排除）
def _ret(c):
    return c.get("ret_tr", lambda: c.P["ret"].astype(float).where(c.P["tradable"]))


def _listed_mask(c):
    """v3.32 稽核：當天「已經上市（櫃）交易過」的股票。未上市前的資料（例如興櫃時期的月營收）不能當同業。
    沒有上市天數資料（例如單元測試的簡化物件）→ None＝全部視為已上市。"""
    if hasattr(c, "get"):
        return c.get("listed_mask", lambda: c.P["listed_days"].astype(float) > 0)
    try:
        return c.P["listed_days"].astype(float) > 0
    except Exception:  # noqa: BLE001
        return None


def _peer_rel(x: pd.DataFrame, groups: pd.Series, listed: pd.DataFrame, min_n: int = 5) -> pd.DataFrame:
    """x 減去同組「當天已上市且有值」的中位數；當天同組有值的股票 < min_n 檔 → 缺值。
    v3.32 修正：原本用「整段資料期間出現過的股票」決定同組有幾檔、也把之後才上市公司的營收算進中位數（前視）。"""
    xx = x.where(listed) if listed is not None else x
    out = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    for grp, cols in groups.groupby(groups).groups.items():
        cols = list(cols)
        if grp == "NA":
            continue
        sub = xx[cols]
        n = sub.notna().sum(axis=1)
        med = sub.median(axis=1).where(n >= min_n)
        out[cols] = sub.sub(med, axis=0)
    return out


def _group_rel(c, x: pd.DataFrame) -> pd.DataFrame:
    """x 減去同產業鏈族群（當天已上市且有值 ≥5 檔）的當日中位數。"""
    g = c.get("chain_groups", lambda: chain_groups(c.P))
    return _peer_rel(x, g.reindex(c.P.tickers).fillna("NA").astype(str), _listed_mask(c))


@factor("t_max20", "T", 1, ("short", "mid"), "近20日無暴漲(MAX效應)")
def _t_max20(c): return -_ret(c).rolling(20, min_periods=15).max()


@factor("t_rmom240", "T", 1, ("mid", "long"), "風險調整動能(240日扣近20日÷波動)")
def _t_rmom240(c):
    """v3.5（docs/v3.5_protocol.md T1）：美股 SPMO／MTUM 的選股法——一年動能扣最近一個月，除以一年日報酬波動。
    15% 疊加測試：開發期通過門檻，但最近 12 個月全部落後、整段樣本外 −0.6pp → 不採用；列在 inactive_factors 照常計算。"""
    r = _ret(c)
    lc = np.log1p(r.fillna(0)).cumsum()
    return (np.exp(lc.shift(20) - lc.shift(240)) - 1) / r.rolling(240, min_periods=180).std()


@factor("t_skew60", "T", 1, ("mid", "long"), "報酬偏態低(非彩券股)")
def _t_skew60(c): return -_ret(c).rolling(60, min_periods=40).skew()


@factor("t_limitup20", "T", 0, ("short", "mid"), "近20日漲停次數(注意力)")
def _t_lu20(c): return (_ret(c) >= 0.095).astype(float).where(c.P["tradable"]).rolling(20, min_periods=15).sum()


@factor("t_high60", "T", 1, ("short", "mid"), "接近60日新高")
def _t_high60(c): return c.adj / c.hi.rolling(60, min_periods=45).max()


@factor("t_bbw", "T", 0, ("short", "mid"), "布林帶寬收斂(相對120日)")
def _t_bbw(c):
    sd = c.adj.rolling(20, min_periods=15).std()
    bw = (4 * sd / c.ma(20)).where(c.ma(20) > 0)
    return -(bw / bw.rolling(120, min_periods=80).median())


@factor("f_rev_surprise", "F", 1, ("mid", "long"), "營收驚喜(年增率相對近12月常態)")
def _f_rev_surprise(c):
    def fn(r):
        y = _yoy(r, 1)
        m, s_ = y.shift(1).rolling(12, min_periods=8).mean(), y.shift(1).rolling(12, min_periods=8).std()
        return ((y - m) / s_.where(s_ > 0.02)).clip(-5, 5)
    return _rev(c, fn, "rev_surprise")


def _sector_rel(c, x: pd.DataFrame) -> pd.DataFrame:
    """v3.14：x 減去同「官方產業別」（證交所／櫃買中心的產業分類，≥5 檔）的當日中位數；產業別不明者不算。
    取代原本用 2026 年產業鏈族群（事後依題材整理，有前視風險；同儕評審 3.1）。"""
    sec = c.P.info["sector"] if c.P.info is not None and "sector" in c.P.info else pd.Series("NA", index=c.P.tickers)
    sec = sec.reindex(c.P.tickers).fillna("NA").astype(str)
    return _peer_rel(x, sec, _listed_mask(c))                 # v3.32：同業＝當天已上市、每天至少 5 檔有值


@factor("f_rev_rel", "F", 1, ("mid", "long"), "營收年增率相對同業（官方產業別）")
def _f_rev_rel(c): return _sector_rel(c, _rev(c, lambda r: _yoy(r, 3), "rev_yoy3"))


@factor("t_mom_secrel", "T", 1, ("mid", "long"), "產業調整後動能(120日扣近20日，減同產業中位數)")
def _t_mom_secrel(c):
    """v3.15 N3（第二份評審策略 B）：中期動能減去同官方產業別（≥5 檔）的當日中位數；不進稀疏模型，
    由 research.momentum_split 把相對強度與中期動能的一部分權重移過來（docs/v3.15_protocol.md）。"""
    return _sector_rel(c, c.mom(120, 20).astype(float))


@factor("c_trust60", "C", 1, ("mid", "long"), "投信60日累計買超(占股本)")
def _c_trust60(c): return c.rsum("trust", 60) / c.shares


@factor("c_fr_high", "C", 1, ("mid", "long"), "外資持股比率接近半年高點")
def _c_fr_high(c):
    if "foreign_ratio" not in c.P.m:
        return _nan_like(c)
    fr = c.P["foreign_ratio"].astype(float)
    return fr - fr.rolling(120, min_periods=60).max()


@factor("f_pe_self", "F", 1, ("mid", "long"), "本益比低於自身兩年水準")
def _f_pe_self(c):
    pe = c.P["pe"].astype(float)
    return -(pe / pe.rolling(500, min_periods=250).median() - 1)


@factor("f_dy_rel", "F", 1, ("long",), "殖利率相對同業")
def _f_dy_rel(c): return _group_rel(c, c.P["dy"].astype(float))


# ================================================================== v2.1 同族群連動候選（預先宣告研究 docs/v2.1_linkage_protocol.md）
def chain_segments(P: Panel) -> pd.Series:
    """細產業（記憶體、貨櫃航運…）；同細產業不足 5 檔時退回產業鏈族群。"""
    from .chain import label
    sec = P.info["sector"] if P.info is not None and "sector" in P.info else pd.Series("NA", index=P.tickers)
    lab = [label(t, s) for t, s in zip(P.tickers, sec.reindex(P.tickers).fillna("NA"))]
    seg = pd.Series([x.get("segment") or x["group"] for x in lab], index=P.tickers)
    grp = pd.Series([x["group"] for x in lab], index=P.tickers)
    n = seg.map(seg.value_counts())
    return seg.where(n >= 5, grp)


def chain_levels(P: Panel) -> tuple[pd.Series, pd.Series]:
    """（細產業, 產業鏈族群），不管現在有幾檔；要退到哪一層由每一天自己決定（_seg_loo）。"""
    from .chain import label
    sec = P.info["sector"] if P.info is not None and "sector" in P.info else pd.Series("NA", index=P.tickers)
    lab = [label(t, s) for t, s in zip(P.tickers, sec.reindex(P.tickers).fillna("NA"))]
    return pd.Series([x.get("segment") or x["group"] for x in lab], index=P.tickers), pd.Series([x["group"] for x in lab], index=P.tickers)


def _seg_loo(c, x: pd.DataFrame, how: str = "mean") -> pd.DataFrame:
    """同細產業「其他股票」的平均（不含自己；其他 ≥3 檔）。當天有資料的同細產業不足 5 檔，退回產業鏈族群。
    v3.58.0：「不足 5 檔」改成看當天。以前用整段資料的檔數決定，之後才上市的公司會改變過去的分組——把真實資料截到 2022-09-28 重建時抓到，
    三千多格不同；只影響 g_seg_*、sc_* 六個因子（都列在前視清單、不能靠歷史晉級），B0 沒有用到。"""
    seg, grp = c.get("chain_levels", lambda: chain_levels(c.P))
    a, n = _loo(c, x, seg)
    b, _ = _loo(c, x, grp)
    return a.where(n >= 5, b)


def _loo(c, x: pd.DataFrame, g: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """照 g 分組的「不含自己」平均，以及當天那一組有資料的檔數。"""
    out, cnt = _nan_like(c), _nan_like(c)
    ok = x.notna()
    for _, cols in g.groupby(g).groups.items():
        if len(cols) < 4:
            continue
        sub, k = x[cols], ok[cols]
        tot, n = sub.sum(axis=1, min_count=1), k.sum(axis=1)
        cnt[cols] = np.repeat(n.to_numpy(float)[:, None], len(cols), axis=1)
        other = n.to_numpy()[:, None] - k.to_numpy()
        with np.errstate(invalid="ignore", divide="ignore"):
            ex = (tot.to_numpy()[:, None] - sub.fillna(0).to_numpy()) / other
        ex[other < 3] = np.nan
        out[cols] = ex
    return out, cnt.fillna(0)


@factor("g_seg_mom20", "T", 1, ("short", "mid", "long"), "同細產業其他股近20日動能")
def _g_seg_mom20(c): return _seg_loo(c, c.mom(20).astype(float))


@factor("g_seg_lag5", "T", 1, ("short", "mid"), "落後同業補漲(同業5日−自己5日)")
def _g_seg_lag5(c):
    m5 = c.mom(5).astype(float)
    return _seg_loo(c, m5) - m5


@factor("g_seg_breadth5", "T", 1, ("short", "mid"), "同細產業近5日上漲家數比例")
def _g_seg_breadth5(c):
    up = (c.mom(5) > 0).astype(float).where(c.mom(5).notna())
    return _seg_loo(c, up)


V21_CANDIDATES = ["g_seg_mom20", "g_seg_lag5", "g_seg_breadth5"]

V19_CANDIDATES = ["t_max20", "t_skew60", "t_limitup20", "t_high60", "t_bbw", "f_rev_surprise", "f_rev_rel", "c_trust60",
                  "c_fr_high", "f_pe_self", "f_dy_rel"]


def compute(P: Panel, names=None, sample_idx=None, log=None) -> tuple[dict, Ctx]:
    """Compute factors; returns {name: ndarray[n_sample, n_tickers] float32} and the context cache."""
    from . import kostolany  # noqa: F401  (import registers the K factors)
    ctx = Ctx(P)
    out = {}
    for name, f in REGISTRY.items():
        if names and name not in names:
            continue
        v = f.func(ctx)
        v = v.replace([np.inf, -np.inf], np.nan) if isinstance(v, pd.DataFrame) else v
        arr = v.to_numpy(dtype=float) if isinstance(v, pd.DataFrame) else np.asarray(v, float)
        if sample_idx is not None:
            arr = arr[sample_idx]
        out[name] = arr.astype(F32)
        if log:
            log(f"  factor {name}: coverage {np.isfinite(arr).mean():.0%}")
    return out, ctx


# ------------------------------------------------------------------ v3.9 前瞻基本面候選（docs/v3.9_protocol.md）：測試未採用，照常計算供觀察
def _net_margin(c):
    """近四季淨利率＝近四季 EPS（收盤 ÷ 本益比）× 股數 ÷ 近 12 個月營收（往前錯開 2 個月，對齊財報期間）；虧損＝缺值。"""
    def calc():
        rev12 = revenue_daily(c.P, lambda r: r.rolling(12, min_periods=12).sum().shift(2)).astype(float)
        ni = eps_ttm(c) * c.P["shares"].astype(float)
        return (ni / rev12.where(rev12 > 0)).clip(-1, 1)
    return c.get("net_margin", calc)


@factor("f_margin_chg", "F", 1, ("mid", "long"), "淨利率年增(三率三升代理)")
def _f_margin_chg(c):
    """Q1：近四季淨利率 − 一年前；15% 疊加開發期中線 −6.0pp → 未採用。"""
    m = _net_margin(c)
    return (m - m.shift(250)).clip(-0.5, 0.5)


@factor("f_eps_rev", "F", 1, ("mid", "long"), "獲利上修(近四季EPS 60日變化÷股價)")
def _f_eps_rev(c):
    """Q2：新一季財報比去年同季好 → 近四季 EPS 上升；15% 疊加開發期中線 −1.3pp → 未採用（2024 年後 IC 轉正，持續觀察）。"""
    e = eps_ttm(c)
    return ((e - e.shift(60)) / c.P["close"].astype(float)).clip(-0.5, 0.5)


@factor("f_garp", "F", 1, ("mid", "long"), "成長合理價(營收成長與本益比都好)")
def _f_garp(c):
    """Q3：min（近 3 月營收年增百分位, 盈餘殖利率百分位）；單獨 IC 最高（60 日 0.06），但與現有營收、本益比因子重疊，
    15% 疊加開發期中線 −1.0pp、最近 12 個月 −72pp → 未採用。"""
    trad = c.P["tradable"].astype(bool)
    g = _rev(c, lambda r: _yoy(r, 3), "rev_yoy3").where(trad).rank(axis=1, pct=True)
    v = _f_ep(c).where(trad).rank(axis=1, pct=True)
    return np.minimum(g, v).where(g.notna() & v.notna())


# ================================================================== v3.49 RC11：R2′ 專用因子（docs/v3.49_protocol.md 第 4 節）
# direction 0 → 綜合分（只用 direction=+1）不會納入；config research.inactive_factors 也列出 → 正式模型 B0 不會挑到。
# 只給 kosto/r349.py 的 R2′ 影子模型使用。
RC11_BETA_WIN, RC11_BETA_MIN, RC11_THIN, RC11_GAP, RC11_TRADE_MIN = 250, 120, 0.10, 5, 0.80
RC11_IDIO_WIN, RC11_IDIO_MIN = 60, 40


@factor("c_foreign20s", "C", 0, ("mid", "long"), "外資20日買超(占股本)")
def _c_f20s(c): return c.rsum("foreign", 20) / c.shares


@factor("c_trust20s", "C", 0, ("mid", "long"), "投信20日買超(占股本)")
def _c_t20s(c): return c.rsum("trust", 20) / c.shares


def _bench_frame(c):
    """含息 0050 日報酬（依交易日對齊），沒有資料時回傳 None。"""
    b = getattr(c.P, "bench", None)
    if b is None:
        return None
    b = pd.Series(b).reindex(c.P.dates).astype(float)
    return None if not np.isfinite(b.to_numpy()).any() else b


def rc11_trade_state(c):
    """每日狀態：listed（已上市過）、traded（有成交）、notrade（已上市但確認無成交）。缺值不補 0（只用來判斷，不進報酬）。"""
    def calc():
        close = c.P["close"].astype(float)
        listed = close.ffill().notna()
        traded = c.P["tradable"].astype(bool) & listed
        return {"listed": listed, "traded": traded, "notrade": listed & ~traded}
    return c.get("rc11_trade_state", calc)


def _max_run_rolling(flag: pd.DataFrame, win: int) -> pd.DataFrame:
    """視窗內最長連續 True 天數（逐欄）。"""
    f = flag.to_numpy(dtype=bool)
    run = np.zeros(f.shape, np.float32)
    cur = np.zeros(f.shape[1], np.float32)
    for t in range(f.shape[0]):
        cur = np.where(f[t], cur + 1, 0)
        run[t] = cur
    return pd.DataFrame(run, index=flag.index, columns=flag.columns).rolling(win, min_periods=1).max()


def rc11_beta(c):
    """RC11 低 β：確認無成交日占比 > 10% 用 Dimson β（當日＋前一日市場報酬係數和），否則一般 β；
    250 日內至少 120 組有效報酬；最長連續無成交 ≥ 5 日或成交日 < 80% 記為無效；
    再向全池平均做 Vasicek 收縮（V＝max(截面變異 − 平均標準誤平方, 0.0001)）。回傳 dict(beta, se, vas, thin, valid)。"""
    def calc():
        m = _bench_frame(c)
        nan = _nan_like(c)
        if m is None:
            return {"beta": nan, "se": nan, "vas": nan, "thin": nan, "valid": nan.notna()}
        st = rc11_trade_state(c)
        listed = st["listed"]
        r = c.P["ret"].astype(float).where(listed)
        ok = r.notna() & np.isfinite(m.to_numpy())[:, None]
        r = r.where(ok)
        x0 = pd.DataFrame(np.broadcast_to(m.to_numpy()[:, None], r.shape), index=r.index, columns=r.columns).where(ok)
        x1 = pd.DataFrame(np.broadcast_to(m.shift(1).fillna(0).to_numpy()[:, None], r.shape), index=r.index, columns=r.columns).where(ok)
        W, MP = RC11_BETA_WIN, RC11_BETA_MIN

        def S(a):
            return a.rolling(W, min_periods=MP).sum()
        n = ok.astype(float).rolling(W, min_periods=MP).sum()
        n = n.where(n >= MP)
        sy, s0, s1 = S(r), S(x0), S(x1)
        s00, s11, s01 = S(x0 * x0), S(x1 * x1), S(x0 * x1)
        sy0, sy1, syy = S(r * x0), S(r * x1), S(r * r)
        c00, c11, c01 = s00 - s0 * s0 / n, s11 - s1 * s1 / n, s01 - s0 * s1 / n
        c0y, c1y, cyy = sy0 - s0 * sy / n, sy1 - s1 * sy / n, syy - sy * sy / n
        # 一般 β
        b_ols = c0y / c00.where(c00 > 1e-12)
        rss_ols = (cyy - b_ols * c0y).clip(lower=0)
        se_ols = np.sqrt(rss_ols / (n - 2) / c00.where(c00 > 1e-12))
        # Dimson（兩個係數相加；變異含兩倍共變異）
        det = (c00 * c11 - c01 * c01).where(lambda v: v > 1e-16)
        b0 = (c11 * c0y - c01 * c1y) / det
        b1 = (c00 * c1y - c01 * c0y) / det
        b_dim = b0 + b1
        rss_dim = (cyy - b0 * c0y - b1 * c1y).clip(lower=0)
        se_dim = np.sqrt(rss_dim / (n - 3) * (c11 + c00 - 2 * c01) / det)
        lst = listed.astype(float).rolling(W, min_periods=1).sum()
        notrade_frac = st["notrade"].astype(float).rolling(W, min_periods=1).sum() / lst.where(lst > 0)
        trade_frac = st["traded"].astype(float).rolling(W, min_periods=1).sum() / lst.where(lst > 0)
        thin = notrade_frac > RC11_THIN
        gap = _max_run_rolling(st["notrade"], W) >= RC11_GAP
        valid = n.notna() & ~gap & (trade_frac >= RC11_TRADE_MIN)
        beta = b_ols.where(~thin, b_dim).where(valid)
        se = se_ols.where(~thin, se_dim).where(valid)
        valid = valid & beta.notna() & se.notna() & (se > 0)
        beta, se = beta.where(valid), se.where(valid)
        # Vasicek：每天對全部有效股票做截面收縮
        mu = beta.mean(axis=1)
        v = (beta.var(axis=1, ddof=1) - (se * se).mean(axis=1)).clip(lower=1e-4)
        w = 1.0 / (1.0 + (se * se).div(v, axis=0))
        vas = w * beta + (1 - w).mul(mu, axis=0)
        return {"beta": beta, "se": se, "vas": vas.where(valid), "thin": thin.where(valid), "valid": valid}
    return c.get("rc11_beta", calc)


@factor("t_lowbeta_rc11", "T", 0, ("mid", "long"), "低β(RC11：稀疏交易用Dimson＋Vasicek收縮)")
def _t_lowbeta_rc11(c): return -rc11_beta(c)["vas"]


@factor("t_lowidio_rc11", "T", 0, ("mid", "long"), "低特異波動(60日，對含息0050)")
def _t_lowidio_rc11(c):
    m = _bench_frame(c)
    if m is None:
        return _nan_like(c)
    st = rc11_trade_state(c)
    r = c.P["ret"].astype(float).where(st["listed"])
    ok = r.notna() & np.isfinite(m.to_numpy())[:, None]
    r = r.where(ok)
    x = pd.DataFrame(np.broadcast_to(m.to_numpy()[:, None], r.shape), index=r.index, columns=r.columns).where(ok)
    W, MP = RC11_IDIO_WIN, RC11_IDIO_MIN
    n = ok.astype(float).rolling(W, min_periods=MP).sum()
    n = n.where(n >= MP)
    sy, sx = r.rolling(W, min_periods=MP).sum(), x.rolling(W, min_periods=MP).sum()
    cxx = (x * x).rolling(W, min_periods=MP).sum() - sx * sx / n
    cxy = (r * x).rolling(W, min_periods=MP).sum() - sx * sy / n
    cyy = (r * r).rolling(W, min_periods=MP).sum() - sy * sy / n
    b = cxy / cxx.where(cxx > 1e-12)
    rss = (cyy - b * cxy).clip(lower=0)
    return -np.sqrt(rss / (n - 2))


# ================================================================== v3.49.1 同儕審查 R-06：負淨值排最後（R2′ 專用）
# 原 f_bp 把「股價淨值比 ≤ 0（負淨值）」與「沒有資料」都記成缺值；R2′ 規格要求負淨值在估值族排最後。
# 這裡另立 R2′ 專用版本（direction 0、列在 inactive_factors）：正式模型 B0 的 f_bp 完全不變。
# 限制：若官方資料把負淨值公司的淨值比直接留空，仍無法與缺值區分（P1 以財報淨值欄位補）。
@factor("f_bp_rc11", "F", 0, ("mid", "long"), "淨值股價比(負淨值排最後；R2′ 專用)")
def _f_bp_rc11(c):
    pb = c.P["pb"].astype(float)
    return (1 / pb.where(pb > 0)).where(~(pb <= 0), -1.0)
