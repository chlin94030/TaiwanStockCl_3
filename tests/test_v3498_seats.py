"""v3.49.8 逐席記帳與真市值的反例：每一項在 3.49.7 都會得到不同的數字。只用 3.49.7 就有的入口，方便直接放回舊版驗證。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import composite as CP
from kosto import forward as FW
from kosto import livecheck as LC
from kosto import shock, uslink, xmarket


def flat(n=12, tick=("A", "B", "C"), moves=None, bench=0.0):
    """每檔每天開盤＝前收、只在盤中漲跌；moves＝{(天, 檔): 盤中報酬}。0050 有開盤與收盤價。"""
    days = pd.bdate_range("2026-11-02", periods=n)
    oc = np.zeros((n, len(tick)))
    for (d, j), v in (moves or {}).items():
        oc[d, j] = v
    b = np.full(n, bench)
    c = 100 * np.cumprod(1 + b)
    a = {"R": oc.copy(), "OC": oc, "BENCH": b, "ETF_CLOSE": c[:, None], "ETF_OPEN": (c / (1 + b))[:, None]}
    return SimpleNamespace(a=a, meta={"etf_tickers": ["0050"], "etf_days": [str(d.date()) for d in days]}, days=days, tickers=list(tick))


def one(B, picks, H=5, k=0, h="short"):
    return FW.entry_returns(B, [{"date": str(B.days[k].date()), "h": h, "days": H, "picks": picks}])


# ---------------------------------------------------------------- RC15 第 13 頁
def test_missing_seat_stays_cash_and_weights_are_not_redistributed():
    B = flat(moves={(2, 0): .10, (2, 1): -.10})
    e = one(B, ["A", "缺", "B"]).iloc[0]                                                  # 名次權重 50%／33.3%／16.7%
    assert e["ret_w"] == pytest.approx(.10 * .5 - .10 / 6, abs=1e-12)                      # +3.33%；3.49.7 是 +5%
    assert e["ret"] == pytest.approx(0.0, abs=1e-12) and e["missing"] == 1 and not e["comparable"] and "缺行情" in e["excluded_why"]


def test_list_with_no_prices_at_all_does_not_vanish():
    e = one(flat(), ["甲", "乙"])
    assert len(e) == 1 and e.iloc[0]["missing"] == 2 and not e.iloc[0]["comparable"]       # 3.49.7：整列消失
    s = FW.summary(flat(), [{"date": "2026-11-02", "h": "short", "days": 5, "picks": ["甲"]}, {"date": "2026-11-03", "h": "short", "days": 5, "picks": ["A"]}])
    assert s.loc["short", "原始已到期"] == 2 and s.loc["short", "完整可比"] == 1 and s.loc["short", "勝率分母"] == 1


def test_no_open_print_is_not_a_fill():
    B = flat(moves={(3, 0): .08})
    B.a["OC"][1, 0] = np.nan                                                                # 進場日沒有開盤成交
    B.a["R"][1, 0] = .05
    e = one(B, ["A"]).iloc[0]
    assert e["unfilled"] == 1 and e["ret"] == 0 and e["comparable"]                          # 沒買到就沒有之後的 +8%；席位留現金仍算完整
    assert e["net_w"] == 0                                                                   # 沒成交就沒有成本


def test_exit_locked_limit_down_waits_for_first_sellable_open():
    B = flat(n=14)
    r = B.a["R"]
    r[6, 0], B.a["OC"][6, 0] = -.10, 0.0                                                     # 出場日開盤就鎖跌停
    r[7, 0], B.a["OC"][7, 0] = -.05, -.02
    e = one(B, ["A"]).iloc[0]
    want = .90 * (.95 / .98) - 1                                                             # 第 7 天開盤才賣得掉
    assert e["ret"] == pytest.approx(want, abs=1e-12) and e["delayed"] == 1


def test_formal_average_excludes_lists_without_a_true_0050_open():
    B = flat(moves={(2, 0): .10})
    B.a["ETF_OPEN"][8:, 0] = np.nan                                                          # 後面幾天 0050 沒有開盤價 → 只剩收盤近似
    log = [{"date": str(d.date()), "h": "short", "days": 5, "picks": ["A"]} for d in B.days[:5]]
    e, s = FW.entry_returns(B, log), FW.summary(B, log)
    assert (e.loc[~e["comparable"], "excluded_why"].str.contains("收盤近似")).all() and 0 < e["comparable"].sum() < e["matured"].sum()
    assert s.loc["short", "已到期平均超額"] == pytest.approx((e["ret"] - e["bench"])[e["comparable"]].mean())


def test_three_views_of_the_same_list_agree():
    B = flat(n=20, moves={(2, 0): .10, (4, 1): -.06, (5, 2): .03})
    log = [{"date": str(d.date()), "h": "short", "days": 5, "picks": ["A", "缺", "B", "C"]} for d in B.days[:9]]
    e, s = FW.entry_returns(B, log), LC.stock_entries(B, log)
    for d, g in s.groupby("date"):
        x = e[e["date"].astype(str) == str(d)[:10]].iloc[0]
        assert g["ret"].fillna(0).sum() / 4 == pytest.approx(x["ret"], abs=1e-12)            # 逐席相加＝逐份


# ---------------------------------------------------------------- 市值與成交額（RC15 第 13 頁、規格 2.2）
def _caps():
    days = pd.bdate_range("2026-01-05", periods=60)
    sig = np.arange(4, 60, 5)
    mcap = np.tile([9e11, 8e11, 7e11, 1e10, 2e10], (len(sig), 1))
    turn = np.tile([1e8, 1e8, 1e8, 9e9, 8e9], (len(sig), 1))                                  # 小型熱門股成交額是大型股的 90 倍
    return SimpleNamespace(a={"MCAP": mcap, "CAP": turn, "R": np.zeros((60, 5)), "OC": np.zeros((60, 5))}, days=days, sig_dates=days[sig], sig_pos=sig, S=len(sig), tickers=list("ABCDE"), meta={})


def test_large_cap_pools_use_market_value_not_turnover():
    B = _caps()
    assert set(uslink.universe_at(B, "2026-02-27", 3)) == {0, 1, 2}
    assert set(shock._liquid(B, 3)) == {0, 1, 2}


def test_dates_before_the_first_market_value_are_refused_not_filled_from_the_future():
    B = _caps()
    with pytest.raises(LookupError):
        uslink.universe_at(B, "2026-01-05", 3)
    assert len(shock._liquid(B, 3, 0)) == 0


def test_stock_links_universe_is_market_value_too():
    B = _caps()
    r = np.random.default_rng(0)
    lv = 100 * np.cumprod(1 + r.normal(0, .02, 60))
    B.a |= {"WORLD": np.column_stack([lv, lv]), "R": np.outer(np.r_[0, np.diff(lv) / lv[:-1]], [.5] * 5), "BENCH": np.zeros(60)}
    B.meta = {"world_keys": ["SOX", "IXIC"], "groups": [""] * 5}
    t = xmarket.stock_links(B, ["SOX"], top=3, days=50, min_n=20)
    assert set(t["ticker"]) <= {"A", "B", "C"} and len(t) == 3


# ---------------------------------------------------------------- 綜合分門檻：缺一席不能讓整天消失、也不能換人
def test_composite_threshold_keeps_the_day_and_books_cash_for_a_halted_pick():
    n = 60
    S = np.tile(np.linspace(100, 1, n), (3, 1))
    f = np.zeros((3, n))
    f[:, 0], f[:, 1] = np.nan, .20                                                            # 第一名停牌沒有報酬
    ex, cnt = CP.threshold_series(S, f, np.ones((3, n), bool), 97.0)[:2]
    m = int((S[0] >= 97.0).sum())
    assert np.isfinite(ex).all() and ex[0] == pytest.approx(.20 / m - .20 / (n - 1), abs=1e-12)
