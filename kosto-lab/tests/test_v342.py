"""v3.42：技術面總結卡（含全市場訊號回測）、分價量、大戶散戶買賣超、上線以來真實驗效、因子可參考性。"""
import io
import json
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import bigsmall as BS
from kosto import forward
from kosto import livecheck as LC
from kosto import ta
from kosto import techcard as TC
from kosto import vprofile as VP
from kosto import vreport as VR
from kosto import vstatus as VS

ROOT = Path(__file__).resolve().parents[1]


def _ohlc(n=300, seed=1):
    rng = np.random.default_rng(seed)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, n)))
    o = c * (1 + rng.normal(0, 0.005, n))
    h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.01, n)))
    l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.01, n)))
    v = rng.integers(500, 3000, n).astype(float)
    return pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": v,
                         "ref": np.r_[np.nan, c[:-1]]}, index=pd.bdate_range("2025-01-01", periods=n))


# ------------------------------------------------------------------ techcard
def test_matrix_indicators_and_conditions_match_single_stock():
    df = _ohlc()
    ind = ta.indicators(df)
    a = TC.matrix_indicators(df[["open"]].to_numpy(), df[["high"]].to_numpy(), df[["low"]].to_numpy(),
                             df[["close"]].to_numpy(), df[["volume"]].to_numpy())
    for k in ("k", "d", "dif", "dem", "osc", "rsi", "ma20", "ma60"):
        x, y = a[k][:, 0], ind[k].to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        assert m.sum() > 200 and np.abs(x[m] - y[m]).max() < 1e-9, k
    c1 = TC.conditions(TC.frame_arrays(ind))
    c2 = TC.conditions({k: v[:, 0] for k, v in a.items()})
    for k in list(TC.BOTTOM) + list(TC.TOP) + list(TC.STAT_SIGNALS):
        assert np.array_equal(np.asarray(c1[k]), np.asarray(c2[k])), k


def test_summary_tags_and_card():
    df = _ohlc()
    s = TC.summary(ta.indicators(df))
    assert s["tone"] in TC.TONE_COLOR and -6 <= s["score"] <= 6
    assert 0 <= s["pos60"] <= 1 and s["lo60"] <= s["close"] <= s["hi60"]
    assert s["rev"] in ("", "bottom", "top")
    html = TC.card_html(s, {"signals": {"bottom2": {"name": "底部反轉", "bull": True, "n20": 100, "ex20": 0.01, "hit20": 0.55, "t20": 2.5}}}, "測試")
    assert "技術面總結" in html and "60 日區間" in html and "底部反轉" in html
    wc = TC.watch_card("2330", "台積電", 1000.0, 0.01, df["close"].tail(60).to_numpy(), s, "./stock?s=2330")
    assert "kq-wc" in wc and "2330" in wc and "60日位置" in wc
    cp = TC.cross_points(ta.indicators(df), 120)
    assert {"kd_up", "kd_dn", "macd_up", "macd_dn"} <= set(cp)


def test_ex_dates_detects_reference_drop():
    df = _ohlc(80)
    df.loc[df.index[-5], "ref"] = df["close"].iloc[-6] * 0.97
    assert pd.Timestamp(df.index[-5]) in TC.ex_dates(df)


def test_verdict_directional():
    assert TC.verdict({"bull": True, "ex20": 0.01, "t20": 2.5})[0] == "有參考價值"
    assert TC.verdict({"bull": True, "ex20": -0.01, "t20": -2.5})[0] == "方向相反"
    assert TC.verdict({"bull": False, "ex20": -0.01, "t20": -2.1})[0] == "有參考價值"
    assert TC.verdict({"bull": True, "ex20": 0.002, "t20": 0.4})[0] == "跟擲硬幣差不多"
    assert TC.verdict({"bull": True, "ex20": np.nan, "t20": np.nan})[0] == "樣本不足"


def test_signal_stats_on_small_bundle_chunked_equals_unchunked():
    rng = np.random.default_rng(5)
    D, N = 260, 40
    C = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (D, N)), axis=0))
    O = C * (1 + rng.normal(0, 0.004, (D, N)))
    H = np.maximum(O, C) * 1.01
    L = np.minimum(O, C) * 0.99
    V = rng.integers(400, 5000, (D, N)).astype(float)
    B = SimpleNamespace(a={"Q_O": O, "Q_H": H, "Q_L": L, "Q_C": C, "Q_V": V},
                        meta={"q_days": list(pd.bdate_range("2025-01-01", periods=D))})
    r1 = TC.signal_stats(B, chunk=7)
    r2 = TC.signal_stats(B, chunk=1000)
    assert r1["signals"].keys() == set(TC.STAT_SIGNALS)
    for k in TC.STAT_SIGNALS:
        a, b = r1["signals"][k], r2["signals"][k]
        assert a["n20"] == b["n20"]
        if np.isfinite(a.get("ex20", np.nan)):
            assert abs(a["ex20"] - b["ex20"]) < 1e-9
    assert TC.stats_table_rows(r1)


def test_forward_entry_uses_next_open_and_reference_price():
    C = np.array([[10.0], [10.0], [11.0], [12.1], [12.1]])
    O = np.array([[10.0], [10.0], [10.5], [12.0], [12.0]])
    RF = np.full_like(C, np.nan)
    F = TC._fwd(O, C, RF, 2)
    # 訊號日 0 → 日 1 開盤 10 買、日 2 收 11 → +10%
    assert abs(F[0, 0] - 0.10) < 1e-12
    # 訊號日 1 → 日 2 開盤 10.5 買到收 11，日 3 收 12.1（+10%）→ 11/10.5×1.1−1
    assert abs(F[1, 0] - (11 / 10.5 * 1.1 - 1)) < 1e-12


# ------------------------------------------------------------------ vprofile
def test_daily_profile_conserves_volume_and_value_area():
    df = _ohlc()
    p = VP.from_daily(df, 63, 40, ta.tick(df["close"].iloc[-1]))
    assert abs((p["up"] + p["dn"]).sum() - df["volume"].tail(63).sum()) < 1e-6
    assert p["val"] <= p["poc"] <= p["vah"]
    v = p["vol"]
    poc, a, b = VP.value_area(v)
    assert v[a:b + 1].sum() >= 0.7 * v.sum() - 1e-9 and a <= poc <= b
    assert VP.read(p)


def test_fugle_and_intraday_profiles():
    fp = VP.from_fugle({"data": [{"price": 574, "volume": 7309, "volumeAtBid": 0, "volumeAtAsk": 524},
                                 {"price": 573, "volume": 3000, "volumeAtBid": 1500, "volumeAtAsk": 1400},
                                 {"price": 572, "volume": 2000, "volumeAtBid": 1200, "volumeAtAsk": 800}]}, 573)
    assert fp["poc"] == 574 and fp["src"] == "fugle"
    assert abs(fp["buy_share"] - (524 + 1400 + 800) / (524 + 1400 + 800 + 1500 + 1200)) < 1e-12
    assert fp["rest"][-1] == 7309 - 524                       # 開盤那筆不分內外盤
    assert VP.from_fugle({"data": []}) is None
    d = {"v": np.array([100, 101, 101, 100.5, 102, 101.5]), "vol": np.array([10, 20, 5, 7, 30, 8.]), "last": 101.5}
    pi = VP.from_intraday(d, 0.5, vol_div=1.0)
    assert pi["up"].sum() == 10 + 20 + 5 + 30 and pi["dn"].sum() == 7 + 8


# ------------------------------------------------------------------ bigsmall
def _trades(base=1765760400 * 10 ** 6):
    return [{"price": 568, "size": 32, "serial": 99999999, "time": base + 5 * 3600 * 10 ** 6},
            {"price": 570, "size": 300, "serial": 1, "time": base},
            {"bid": 569, "ask": 570, "price": 570, "size": 10, "serial": 2, "time": base + 60 * 10 ** 6},
            {"bid": 569, "ask": 570, "price": 569, "size": 800, "serial": 3, "time": base + 120 * 10 ** 6},
            {"bid": 569, "ask": 570, "price": 569.5, "size": 1, "serial": 4, "time": base + 400 * 10 ** 6},
            {"bid": 569, "ask": 570, "price": 570, "size": 20, "serial": 5, "time": base + 700 * 10 ** 6}]


def test_classify_trades_sides_and_classes():
    df = BS.frame_from_arrays([BS.page_array(_trades())])
    assert len(df) == 5 and df["time"].iloc[0] == pd.Timestamp("2025-12-15 09:00")      # 盤後定價那筆排除、台北時間
    d = BS.classify(df, 3e6)
    assert list(d["side"]) == [0, 1, -1, 1, 1]                  # 開盤不分、外盤、內盤、tick rule 上漲、外盤
    assert list(d["cls"]) == ["big", "big", "big", "mid", "big"]
    tt = BS.totals(d)
    assert tt["big"]["buy"] == 30 and tt["big"]["sell"] == 800 and tt["big"]["net"] == -770
    bu = BS.buckets(d, "5min")
    assert bu["big_net"].sum() == -770 and bu["mid_net"].sum() == 1
    assert BS.parse_trades(_trades())["serial"].tolist() == [1, 2, 3, 4, 5]


def test_tradebook_incremental_dedupe_and_day_reset():
    tb = BS.TradeBook(max_symbols=2)
    base = 1765760400 * 10 ** 6
    pages = {0: {"date": "2026-12-14", "data": [{"price": 1, "size": 1, "serial": i, "time": base + i} for i in range(500)]},
             500: {"date": "2026-12-14", "data": [{"price": 1, "size": 1, "serial": 500 + i, "time": base + 500 + i} for i in range(20)]}}
    calls = []

    def fp(off):
        calls.append(off)
        return 200, pages.get(off, {"date": "2026-12-14", "data": []})
    bk = tb.update("2330", fp, "2026-12-14")
    assert bk["n"] == 520 and bk["done"] and calls == [0, 500]
    bk = tb.update("2330", fp, "2026-12-14")
    assert bk["n"] == 520 and calls[-1] == 520                  # 只抓新的一頁
    bk = tb.update("2330", lambda off: (429, None), "2026-12-14")
    assert "速率" in bk["err"] and bk["n"] == 520
    bk = tb.update("2330", lambda off: (200, {"date": "2026-12-15", "data": []}), "2026-12-15")
    assert bk["n"] == 0 and bk["day"] == "2026-12-15"
    tb.update("2317", fp, "2026-12-14")
    tb.update("2454", fp, "2026-12-14")
    assert len(tb.books) <= 2


def test_daily_and_weekly_proxies():
    idx = pd.bdate_range("2026-10-01", periods=40)
    df = pd.DataFrame({"foreign": np.arange(40.0), "trust": 1.0, "dealer": -1.0, "mbal": np.arange(40.0) * 10,
                       "big400": np.repeat(np.linspace(50, 52, 8), 5), "retail50": np.repeat(np.linspace(30, 29, 8), 5)}, index=idx)
    dp = BS.daily_proxy(df, 20)
    assert len(dp) == 20 and (dp["margin"] == 10).all() and dp["inst"].iloc[-1] == 39
    wk = BS.weekly_holders(df, 12)
    assert len(wk) >= 5 and (wk["big"] > 0).all() and (wk["retail"] < 0).all()
    assert "集中" in BS.weekly_read(wk)


# ------------------------------------------------------------------ livecheck
def _live_bundle(D=60, N=6, seed=3):
    rng = np.random.default_rng(seed)
    R = rng.normal(0.001, 0.02, (D, N))
    OC = R * 0.6
    bench = rng.normal(0.0005, 0.01, D)
    # v3.49.8：正式統計只收 0050 開盤對開盤的名單，測試資料補上 0050 開收盤（開到收＝當天報酬的 0.6 倍，與個股相同）
    days = pd.bdate_range("2026-10-01", periods=D)
    c = np.cumprod(1 + bench)
    return SimpleNamespace(days=days, tickers=[f"T{j}" for j in range(N)], meta={"etf_tickers": ["0050"], "etf_days": [str(d.date()) for d in days]},
                           a={"R": R, "OC": OC, "BENCH": bench, "ETF_CLOSE": c[:, None], "ETF_OPEN": (c / (1 + bench * 0.6))[:, None]})


def test_tranche_nav_and_list_stats_split():
    B = _live_bundle()
    log = [{"date": str(d.date()), "h": h, "days": H, "picks": ["T0", "T1", "T2"]}
           for d in B.days[20:40] for h, H in (("short", 5), ("mid", 20))]
    nv = LC.tranche_nav(B, log, "short")
    assert len(nv) > 10 and nv["n"].max() <= 6
    st = LC.nav_stats(nv)
    assert {"ret", "bench", "mdd", "beta", "up_cap", "down_cap"} <= set(st)
    ls = LC.list_stats(B, log)
    assert ls["short"]["matured"] + ls["short"]["open"] == ls["short"]["n"] == 20
    assert ls["mid"]["open"] > 0 and ls["short"]["eff_n"] > ls["mid"]["eff_n"]
    se = LC.stock_entries(B, log, "short")
    er = forward.entry_returns(B, log)
    a = se.groupby("date")["ret"].mean()
    b = er[er["h"] == "short"].set_index(pd.to_datetime(er[er["h"] == "short"]["date"]))["ret"]
    assert (a - b.reindex(a.index)).abs().max() < 1e-12      # 每檔明細平均＝名單報酬
    cc = LC.concentration(log, "short")
    assert cc["unique"] == 3 and cc["same_as_prev"] == 3
    sm = LC.summary(B, log, str(B.days[20].date()))
    assert LC.verdict(sm)


def test_forward_summary_splits_matured_and_open():
    B = _live_bundle()
    log = [{"date": str(d.date()), "h": "mid", "days": 20, "picks": ["T0", "T1"]} for d in B.days[20:50]]
    sm = forward.summary(B, log)
    assert {"已到期平均超額", "已到期勝率", "持有中平均超額"} <= set(sm.columns)
    v = VS.status(B.days[-1], B.days[-1], sm, None, None, str(B.days[20].date()), 30)
    line = next(x for x in v["lines"] if "前瞻紀錄" in x)
    assert "已到期" in line and "持有中" in line
    assert v["forward"]["m_excess"] == sm.loc["mid", "已到期平均超額"]


def test_factor_matrix_categories():
    fh = pd.DataFrame({"factor": ["a", "b", "c", "d", "e", "f"], "weight": [0.2, 0.2, -0.1, 0.1, 0.0, 0.1],
                       "t_all": [4.0, 3.0, -3.0, 2.5, 1.0, 0.5], "t_1y": [1.5, 0.2, 1.2, -1.0, 2.5, 0.1],
                       "reverse": [False, False, True, True, False, False], "reverse2": [False, False, False, True, False, False],
                       "unused_strong": [False, False, False, False, True, False], "ic_all": 0.02, "ic_holdout": 0.01})
    fm = LC.factor_matrix(fh, np.array([0.02, 0.01, 0.0, -0.01, 0.05, 0.0]), np.full(6, 13))
    cat = dict(zip(fm["factor"], fm["cat"]))
    assert cat == {"a": "core", "b": "weak", "c": "rev", "d": "rev2", "e": "new", "f": "noise"}
    assert LC.factor_counts(fm)["core"] == 1
    ic = np.array([[0.1, np.nan], [0.2, 0.1], [np.nan, np.nan]])
    m, n = LC.window_ic(ic, pd.bdate_range("2026-11-02", periods=3), start="2026-11-03")
    assert m[0] == 0.2 and n[0] == 1


def test_report_includes_live_and_factor_ref():
    B = _live_bundle()
    log = [{"date": str(d.date()), "h": "short", "days": 5, "picks": ["T0", "T1"]} for d in B.days[20:40]]
    live = LC.summary(B, log, str(B.days[20].date()))
    live["_stocks"] = LC.stock_entries(B, log)
    fm = LC.factor_matrix(pd.DataFrame({"factor": ["a"], "weight": [0.2], "t_all": [3.0], "t_1y": [1.0], "reverse": [False],
                                        "reverse2": [False], "unused_strong": [False]}), np.array([0.01]), np.array([13]))
    z = zipfile.ZipFile(io.BytesIO(VR.build({"version": "3.42.0", "data_last": "2026-12-14", "live": live, "factor_ref": {"mid": fm}})))
    names = z.namelist()
    assert "csv/上線以來.csv" in names and "csv/上線以來明細.csv" in names and "csv/因子可參考性.csv" in names
    js = json.loads(z.read("validation_summary.json"))
    assert js["live"]["lists"]["short"]["n"] == 20 and js["factor_ref"]["mid"][0]["cat"] == "core"
    assert "上線以來" in z.read("validation_report.html").decode("utf-8")


def test_version():
    assert '__version__ = "3.5' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
