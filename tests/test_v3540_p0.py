"""3.54.0 第一組：RC20 第 6.1 節的四個反例（先在 3.53.0 重現，再修）。全部是人工小樣本，不是績效。"""
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from kosto import extra, factors, states, watch

CHIPS = ["c_foreign20", "c_trust20", "c_inst_streak", "c_short_ratio", "base"]


def lab(ic, S=60, holdout=48, lag=4):
    """最小的研究物件：第 i 期的標籤要到 i+lag 才結清。"""
    return NS(B=NS(factors=CHIPS, meta={"families": ["C"] * 4 + ["T"], "horizons": [["mid"]] * 5, "directions": [0] * 5}), cfg={"research": {}}, S=S, first_oos=0, holdout=holdout,
              ic=lambda *a: ic, train_rows=lambda i, h: np.arange(max(0, min(i, S) - lag)), panic_signals=lambda *_: np.ones(S, bool))


def series(R, key):
    return watch.variant(R, key, "mid", "BLEND", 500, NS(label_h=None), [np.eye(5, dtype=np.float32)[4]] * R.S, None)[0]


@pytest.mark.parametrize("key", ["W2", "W4"])
def test_changing_later_results_never_changes_an_earlier_list(key):
    ic = np.tile(np.array([.03, .02, .01, .004, 0.0]), (60, 1)) + np.random.default_rng(0).normal(0, 1e-3, (60, 5))
    a = series(lab(ic), key)
    ic2 = ic.copy()
    ic2[36:48, 3] = -.40                                              # 只改第 36～47 期的結果
    b = series(lab(ic2), key)
    first = next(i for i in range(60) if not np.array_equal(a[i], b[i]))
    assert first >= 36 + 4                                            # 第 36 期的結果要到第 40 期才知道
    assert all(np.array_equal(x, y) for x, y in zip(a[:40], b[:40]))


def test_the_original_probe_no_longer_moves():
    ic = np.tile(np.array([.03, .02, .01, .0, .0]), (40, 1))
    R = NS(B=NS(factors=CHIPS, meta={"families": ["C"] * 4 + ["T"], "horizons": [["mid"]] * 5}), cfg={"research": {}}, S=40, first_oos=0, holdout=32, ic=lambda *a: ic, train_rows=lambda *a: np.arange(32))
    before = [w.copy() for w in series(R, "W2")]
    ic[16:32, 3] = .20
    after = series(R, "W2")
    assert all(np.array_equal(x, y) for x, y in zip(before[:17], after[:17]))


def test_forward_period_still_uses_the_registered_signs():
    """上線以後（留出期）的方向＝登錄時的開發期平均；修歷史不能改掉已經累積的前瞻紀錄。"""
    ic = np.random.default_rng(1).normal(.01, .02, (60, 5))
    R = lab(ic)
    dev = watch._dev_ic(R, "BLEND", 500, "mid")
    k = watch._known_ic(R, "BLEND", 500, "mid")
    assert all(np.array_equal(x, dev) for x in k[48:]) and k[0] is None and k[29] is None and k[30] is not None


def gap_world(k=61, n=450):
    days = pd.bdate_range(end="2024-11-29", periods=n)
    te = np.asarray(days > pd.Timestamp("2024-06-30"))
    sox, b = np.linspace(-.02, .02, n), np.linspace(.5, 1.2, k)
    g = np.where(te[:, None], sox[:, None] * (b - .85) + np.linspace(-.04, .04, k), sox[:, None] * b)
    oc = np.zeros_like(g)
    oc[te, 6] = .06
    return days, te, sox, g, oc


def study(days, te, sox, g, oc, buy=None, sell=None):
    from kosto import benchwin, gapcast, seatbook, uslink, xmarket
    T = {"buy": np.ones_like(g, bool) if buy is None else buy, "sell": np.ones_like(g, bool) if sell is None else sell}
    with patch.object(xmarket, "driver_returns", lambda B, X: pd.DataFrame({"SOX": sox})), patch.object(xmarket, "tw_arrays", lambda B: (g, g, oc)), patch.object(benchwin, "arrays", lambda B: {"gap": sox * .4, "oc": sox * .1}), \
            patch.object(uslink, "universe_at", lambda *a: np.arange(g.shape[1])), patch.object(seatbook, "tradable_arrays", lambda B: T), patch.object(gapcast, "_test", lambda x, cost: {"x": np.asarray(x)[te], "gross": None}):
        z = gapcast.study(NS(days=days), g.shape[1])
    return {r["key"]: r["x"] for r in z["rows"]}, z


def test_a_missing_close_never_changes_who_was_bought():
    d, te, sox, g, oc = gap_world()
    a, _ = study(d, te, sox, g, oc)
    oc2 = oc.copy()
    oc2[te, 0] = np.nan                                               # 第 0 檔每天都在最落後的一成裡，只把它的收盤報酬改成缺值
    b, z = study(d, te, sox, g, oc2)
    assert a["O3"][0] == pytest.approx(b["O3"][0], abs=1e-12)         # 3.53.0：−0.103% 變 +0.897%
    assert z["missing"]["O3"] == int(te.sum())


def test_unfilled_seats_keep_their_cash_and_blocked_sales_wait():
    d, te, sox, g, oc = gap_world()
    a, _ = study(d, te, sox, g, oc)
    i = int(np.where(te & (sox >= .015))[0][0])
    top = np.argsort(-np.array([np.polyfit(sox[~te], g[~te, j], 1)[0] for j in range(61)]))[:6]
    oc3 = oc.copy()
    oc3[i, top] = .06
    buy = np.ones_like(g, bool)
    buy[i, top[:3]] = False
    full, _ = study(d, te, sox, g, oc3)
    half, _ = study(d, te, sox, g, oc3, buy=buy)
    k = i - int(np.where(te)[0][0])
    b0 = sox[i] * .1
    assert full["O5"][k] == pytest.approx(.06 - b0) and half["O5"][k] == pytest.approx(.03 - b0)               # 買不到的一半是現金，不是改買另外三檔
    sell = np.ones_like(g, bool)
    sell[i + 1] = False
    c, z = study(d, te, sox, g, oc, sell=sell)
    assert z["missing"]["O4"] > 0 and np.isfinite(c["O4"][k])


def test_rules_that_need_the_open_price_cannot_be_called_usable():
    d, te, sox, g, oc = gap_world()
    _, z = study(d, te, sox, g, oc)
    rows = {r["key"]: r for r in z["rows"]}
    assert [k for k, r in rows.items() if r["can_do"]] == ["O1", "O5"] and "NO_INTRADAY_TEST" in rows["O3"]["why_not"] and "費半" in rows["O6"]["why_not"]


def test_streak_stops_at_zero_and_does_not_guess_a_missing_day():
    x = np.array([1, 1, 0, np.nan, 1], float)[:, None]
    assert np.array_equal(states.streak(x).ravel(), [1, 2, 0, np.nan, 1], equal_nan=True)
    y = np.array([-1, -1, 0, -1, 1], float)[:, None]
    assert np.array_equal(states.streak(y).ravel(), [-1, -2, 0, -1, 1])
    assert "凍結" in factors._c_streak.__doc__                          # 舊函式只給 B0


def holders(rows):
    return pd.DataFrame(rows, columns=["date", "ticker", "holders", "big1000", "big400", "retail50"]).assign(date=lambda t: pd.to_datetime(t["date"]))


def test_a_later_revision_never_rewrites_an_old_snapshot():
    days = pd.bdate_range("2024-06-10", periods=8)
    first, second = ("2024-06-07", "t", 3, 5.0, 0, 3), ("2024-06-07", "t", 6, 12.0, 0, 6)
    P = NS(dates=days, tickers=["t"], holders_raw=holders([first]))
    a = extra.weekly(P)["v"]["big1000"][0][:, 0]
    P.holders_raw = holders([first, second])                          # 沒有收到時間：不能證明第二筆當時看得到
    assert np.array_equal(extra.weekly(P)["v"]["big1000"][0][:, 0], a, equal_nan=True)
    P.holders_raw = holders([second])                                 # 庫裡只剩新版，但有逐版紀錄
    P.holders_ver = pd.concat([holders([first]).assign(first_seen="2024-06-10T18:00:00+08:00", version=1, backfill=False), holders([second]).assign(first_seen="2024-06-13T18:00:00+08:00", version=2, backfill=False)])
    z = extra.weekly(P)
    v = pd.Series(z["v"]["big1000"][0][:, 0], days)
    assert z["revisions"] == 1 and v["2024-06-11":"2024-06-13"].eq(5).all() and v["2024-06-14":].eq(12).all()   # 6/13 晚上收到，6/14 才生效


def test_a_revised_old_week_only_moves_the_change_from_the_day_it_arrived():
    days, wk = pd.bdate_range("2024-06-10", periods=40), pd.date_range("2024-05-03", periods=12, freq="7D")
    rows = [(w, "t", 100 - i, 10.0 + i, 20.0, 30.0) for i, w in enumerate(wk)]
    P = NS(dates=days, tickers=["t"], holders_raw=holders(rows))
    a = [x[:, 0].copy() for x in extra.weekly(P)["v"]["big1000"]]
    base = holders(rows).assign(first_seen="", version=0, backfill=True)
    old = holders([(wk[2], "t", 98, 99.0, 20.0, 30.0)]).assign(first_seen="2024-06-20T10:00:00+08:00", version=1, backfill=False)
    P.holders_ver = pd.concat([base, old])
    b = [x[:, 0] for x in extra.weekly(P)["v"]["big1000"]]
    k = int(np.searchsorted(days, pd.Timestamp("2024-06-21")))
    assert np.array_equal(a[1][:k], b[1][:k], equal_nan=True) and np.array_equal(a[0], b[0], equal_nan=True)
    assert (b[1][k:] == 99).any()
