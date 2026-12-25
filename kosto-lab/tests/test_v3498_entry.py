"""v3.49.8 進場方式：等到期滿才知道買不到，不能回頭拿第一天的 0050 報酬（RC15 第 13 頁）。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import entry as EN
from kosto.seatbook import COST_ETF, COST_STOCK


def arrays(path):
    """path：0050 的開盤價；收盤＝隔天開盤。股票一檔，價格恆為 100。"""
    n = len(path)
    o = np.asarray(path, float)
    c = np.r_[o[1:], o[-1]]
    f = np.full((n, 1), 100.0)
    return {"pos": np.arange(n), "O": f, "H": f, "L": f, "C": f, "K": np.full((n, 1), .01), "win": lambda a, b: o[b] / o[a] - 1, "to_close": lambda a, b: c[b] / o[a] - 1}


def test_unfilled_wait_only_earns_the_etf_after_the_wait_ends():
    o = np.r_[np.full(1, 100.0), np.linspace(110, 110, 19)]                  # 0050 第一天就漲 10%，之後不動
    A = arrays(o)
    r = EN._outcome(A, None, np.nan, 0, 15, 4, A["win"](0, 15))
    assert r["ret_bound"] == pytest.approx(.10)                              # 3.49.7 的算法：憑空拿到第一天的 +10%
    assert r["ret_0050"] == pytest.approx(-COST_ETF) and r["ret_cash"] == 0
    assert r["ret_swap"] == pytest.approx(.10 - COST_ETF)                    # 真的先買 0050 才拿得到，也要付成本


def test_swap_pays_both_legs_and_only_holds_the_etf_until_the_fill_day_close():
    o = np.array([100, 101, 102, 103, 104, 105, 106, 107.0])
    A = arrays(o)
    r = EN._outcome(A, (2, 100.0), .05, 0, 7, 4, A["win"](0, 7))
    assert r["ret_cash"] == r["ret_0050"] == pytest.approx(.05 - COST_STOCK)
    assert r["ret_swap"] == pytest.approx(.05 - COST_STOCK + (103 / 100 - 1) - COST_ETF)
    now = EN._outcome(A, (0, 100.0), .05, 0, 7, 4, .07)
    assert len({round(v, 12) for v in now.values()}) == 1                    # 第一天就買到：四種帳相同，沒有 0050 腿


def test_no_time_left_after_the_wait_means_cash():
    A = arrays(np.linspace(100, 120, 8))
    assert EN._outcome(A, None, np.nan, 0, 5, 4, .1)["ret_0050"] == 0


def test_decision_uses_the_executable_number():
    s = pd.DataFrame([{"rule": "B", "zh": "", "avg_0050": .010, "avg_bound": .010, "h1": .01, "h2": .01}, {"rule": "C", "zh": "", "avg_0050": .009, "avg_bound": .030, "h1": .02, "h2": .02}])
    assert EN.decide(s)["rule"] == "B"
    from tests.test_v339 import _bundle, _tranches
    B = _bundle(jump=.04)
    sim = EN.simulate(B, _tranches(B), "mid", 20)
    u = sim[(sim["rule"] == "C") & ~sim["filled"]]
    assert len(u) and np.allclose(u["ret_0050"], (1.0005 ** 15) - 1 - COST_ETF, atol=2e-4)          # 20 天只剩 15 天持有 0050
