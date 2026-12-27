"""v3.43：盤中即時訊號、多空力道、K 線型態、還原權息、自選股卡片 v2、短線趨勢。"""
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import charts
from kosto import isignal as IS
from kosto import ta
from kosto import techcard as TC

ROOT = Path(__file__).resolve().parents[1]


def _d(prices, vols=None, prev=100.0, start="2026-12-15 09:00", step="2min"):
    t = pd.date_range(start, periods=len(prices), freq=step)
    v = np.asarray(prices, float)
    return {"t": t, "v": v, "vol": np.asarray(vols if vols is not None else [1000.0] * len(v), float), "prev": prev,
            "open": float(v[0]), "last": float(v[-1]), "high": float(v.max()), "low": float(v.min()),
            "date": t[0].date(), "start": t[0], "end": t[-1]}


def test_adjust_factor_backward():
    c = np.array([100, 101, 102, 96, 97, 98.])
    ref = np.array([np.nan, 100, 101, 97, 96, 97])
    k = ta.adjust_factor(c, ref)
    assert np.allclose(k[3:], 1.0) and abs(c[2] * k[2] - 97) < 1e-9          # 除息前一天還原後＝除息參考價
    df = pd.DataFrame({"open": c, "high": c, "low": c, "close": c, "volume": 1.0, "ref": ref},
                      index=pd.bdate_range("2026-12-01", periods=6))
    a = ta.adjust(df)
    assert a["close"].iloc[-1] == 98 and a["close"].iloc[0] < 100 and "adj" in a
    assert TC.ex_dates(a) == [df.index[3]] == TC.ex_dates(df)                  # 還原後也找得到除權息日
    m = ta.adjust_factor(np.column_stack([c, c]), np.column_stack([ref, np.full(6, np.nan)]))
    assert np.allclose(m[:, 0], k) and np.allclose(m[:, 1], 1.0)


def test_intraday_events_order_and_validity():
    daily = pd.DataFrame({"open": [99, 100, 101], "high": [101, 102, 103], "low": [98, 99, 99.5], "close": [100, 101, 100.0],
                          "volume": [5000, 6000, 4000.0]}, index=pd.to_datetime(["2026-12-10", "2026-12-11", "2026-12-12"]))
    lv = IS.levels(daily, pd.Timestamp("2026-12-15"), 100.0)
    assert lv["yh"] == 103 and lv["yl"] == 99.5 and lv["h3"] == 103 and lv["l3"] == 98 and lv["vy"] == 4000 and lv["v3"] == 6000
    d = _d([100.5, 99.8, 100.5, 103.5, 104, 99.0, 97.0], vols=[1e6] * 7)     # 1,000 張一根
    evs = IS.events(d, lv)
    keys = [e["key"] for e in evs]
    assert keys.index("x_prev_dn") < keys.index("x_prev_up") < keys.index("x_yh")
    assert {"up3", "x_h3", "x_h5", "long_red", "dn3", "x_yl", "x_l3", "x_l5", "vol_y", "vol_3"} <= set(keys)
    up3 = next(e for e in evs if e["key"] == "up3")
    assert not up3["valid"]                                                  # 後來跌回去 → 失效（灰色）
    assert next(e for e in evs if e["key"] == "dn3")["valid"]
    vy = next(e for e in evs if e["key"] == "vol_y")
    assert vy["time"] == d["t"][4]                                           # 第 5 根累計 5,000 張 > 昨量 4,000
    assert IS.latest(evs)["kind"] == "bear"
    assert "今日盤中訊號" in IS.timeline_html(evs) and "還沒有" in IS.timeline_html([])
    w = IS.vwap(d)
    assert abs(w[-1] - np.mean(d["v"])) < 1e-9
    lu = IS.events(_d([100, 105, 110], prev=100.0), {})
    assert "limit_up" in [e["key"] for e in lu]


def test_levels_scale_on_ex_dividend_day():
    daily = pd.DataFrame({"open": [100.0], "high": [110.0], "low": [90.0], "close": [100.0], "volume": [1.0]},
                         index=pd.to_datetime(["2026-12-12"]))
    lv = IS.levels(daily, pd.Timestamp("2026-12-15"), 95.0)                  # 今天平盤 95（除息 5 元）
    assert abs(lv["yh"] - 104.5) < 1e-9 and abs(lv["adj"] - 0.95) < 1e-12
    lv2 = IS.levels(daily, pd.Timestamp("2026-12-12"), 95.0)                 # 研究資料已含今天 → 不用今天的
    assert lv2 == {}


def _cand(rows):
    o, h, l, c = (np.array(x, float) for x in zip(*rows))
    return {"o": o, "h": h, "l": l, "c": c, "v": np.ones(len(o)), "ma5": np.nan * o, "ma10": np.nan * o, "ma20": np.nan * o,
            "ma60": np.nan * o, "k": np.nan * o, "d": np.nan * o, "dif": np.nan * o, "dem": np.nan * o, "osc": np.nan * o,
            "rsi": np.nan * o, "vma20": np.nan * o, "power": np.nan * o}


def test_candlestick_patterns():
    base = [(100, 101, 99, 100)] * 3
    up3 = _cand(base + [(100, 102.5, 99.8, 102), (101, 104.5, 100.8, 104), (102.5, 106.5, 102, 106)])
    assert TC.conditions(up3)["p_3red"][-1] and not TC.conditions(up3)["p_3black"].any()
    eng = _cand(base + [(101, 101.5, 99, 99.5), (99, 102.5, 98.8, 102)])     # 前黑、今長紅包住
    assert TC.conditions(eng)["p_engulf_up"][-1]
    ms = _cand(base + [(100, 100.2, 97, 97.5), (96.5, 96.9, 96.0, 96.6), (97, 99.5, 96.8, 99.2)])
    assert TC.conditions(ms)["p_mstar"][-1]
    isl = _cand(base + [(100, 100.5, 98, 98.5), (96, 97, 95, 96.5), (98.5, 100, 98, 99.5)])   # 跳空下、跳空上
    cd = TC.conditions(isl)
    assert cd["p_island_bot"][-1] and not cd["p_island_top"].any()
    assert set(TC.PATTERNS) <= set(TC.STAT_SIGNALS) and {"power_up", "power_dn"} <= set(TC.STAT_SIGNALS)


def test_power_state_and_level():
    c = pd.Series(np.r_[np.linspace(100, 120, 60), np.linspace(120, 100, 30)])
    p = TC.power_series(c)
    cv = c.to_numpy()
    df = pd.DataFrame({"open": cv, "high": cv * 1.01, "low": cv * 0.99, "close": cv, "volume": 1000.0},
                      index=pd.bdate_range("2026-01-01", periods=len(c)))
    assert np.allclose(ta.indicators(df)["power"].to_numpy(), p.to_numpy(), equal_nan=True)
    assert TC.power_state(p.to_numpy()) in ("bear_dn", "bull_dn")
    assert TC.power_state(np.array([-5, -4, -3, -2.0])) == "bear_up" and TC.power_state(np.array([1, 2, 3, 4.0])) == "bull_up"
    assert TC.power_state(np.array([-1, 0.5])) == "flip_up" and TC.power_state(np.array([1, -0.5])) == "flip_dn"
    assert [TC.trend_level(x) for x in (-12, -5, 0, 5, 12, np.nan)] == [1, 2, 3, 4, 5, 3]
    assert TC.trend_bars(1).count("var(--track)") == 4


def test_focus_and_watch_card_modes():
    assert TC.focus_of({"foreign": 5000, "trust": -100, "dealer": 0, "volume": 26000}) == ("外資搶", "up")
    assert TC.focus_of({"foreign": 100, "trust": -900, "dealer": 0, "volume": 8000}) == ("投信拋", "dn")
    assert TC.focus_of({"foreign": 10, "trust": 0, "dealer": 0, "volume": 8000})[0] == "焦點不明"
    rng = np.random.default_rng(2)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 200)))
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1000.0},
                      index=pd.bdate_range("2026-01-01", periods=200))
    s = TC.summary(ta.indicators(df))
    assert {"power", "power_state", "level", "patterns"} <= set(s)
    ev = {"label": "突破昨量", "kind": "vol", "valid": True}
    live = TC.watch_card("2303", "聯電", 82.5, -0.0108, c[-60:], s, "./stock?s=2303", intraday=_d([83, 82, 82.5], prev=83.4),
                         event=ev, live=True, day_word="昨日")
    assert "即時強弱" in live and "突破昨量" in live and "昨日趨勢" in live
    aft = TC.watch_card("2330", "台積電", 2050, 0.0199, c[-60:], s, focus=("外資搶", "up"), live=False, day_word="今日")
    assert "今日焦點" in aft and "外資搶" in aft and "今日趨勢" in aft


def test_charts_accept_new_layers():
    rng = np.random.default_rng(4)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 150)))
    df = pd.DataFrame({"open": c * 0.995, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1000.0,
                       "ref": np.r_[np.nan, c[:-1]]}, index=pd.bdate_range("2026-01-01", periods=150))
    ind = ta.indicators(df)
    cp = TC.cross_points(ind, 120)
    cp["patterns"] = [(ind.index[-3].strftime("%Y-%m-%d"), "晨星", True, float(ind["low"].iloc[-3]))]
    fig = charts.kline(ind, panels=["volume", "power", "kd"], crosses=cp, exdiv=[ind.index[-10]], bars=120)
    names = {tr.name for tr in fig.data}
    assert any(str(n).startswith("多空力道") for n in names) and "除權息" in names
    assert any(a.text == "晨星" for a in fig.layout.annotations)
    d = _d([100, 101, 99, 102])
    f2 = charts.intraday_figure(d, events=[{"time": d["t"][1], "kind": "bull", "label": "突破昨收", "price": 101.0}],
                                vwap=IS.vwap(d))
    assert any(tr.name == "均價" for tr in f2.data) and any(tr.name == "訊號" for tr in f2.data)


def test_app_wiring():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def intraday_events" in src and "ISG.timeline_html(evs)" in src and "def short_trend_html" in src
    assert "def strategy_tags" in src and '"power": "多空力道"' in src and 'ind_frame(BID, j, per, adj)' in src
    assert '__version__ = "3.5' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
