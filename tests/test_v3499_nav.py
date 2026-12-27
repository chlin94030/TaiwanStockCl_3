"""v3.49.9 第一次檢視：上線以來淨值與首頁燈號。以前最大的數字是扣成本前的等權，而且每天把 8 檔拉回等權。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import forward as FW
from kosto import livecheck as LC
from kosto import seatbook as SB
from kosto import vstatus as VS


def rnd(seed, D=None, N=None, sellp=.1):
    r = np.random.default_rng(seed)
    D, N = D or int(r.integers(14, 60)), N or int(r.integers(1, 9))
    oc = r.normal(0, .02, (D, N))
    R = (1 + r.normal(0, .02, (D, N))) * (1 + oc) - 1
    b = r.normal(0, .01, D)
    c = 100 * np.cumprod(1 + b)
    days = pd.bdate_range("2026-01-05", periods=D)
    return SimpleNamespace(a={"R": R, "OC": oc, "X_BUY": r.random((D, N)) > .08, "X_SELL": r.random((D, N)) > sellp, "BENCH": b, "ETF_OPEN": (c / (1 + r.normal(0, .005, D)))[:, None], "ETF_CLOSE": c[:, None]},
                           days=days, tickers=[str(i) for i in range(N)], meta={"etf_tickers": ["0050"], "etf_days": [str(d.date()) for d in days]})


def lst(B, H, k=0, h="short"):
    return {"date": str(B.days[k].date()), "h": h, "days": H, "picks": list(B.tickers)}


@pytest.mark.parametrize("seed", range(60))
def test_one_list_net_value_equals_the_per_list_return(seed):
    B = rnd(seed)
    H = 3 + seed % 6
    e, nv = FW.entry_returns(B, [lst(B, H)]).iloc[0], LC.tranche_nav(B, [lst(B, H)], "short")
    if not e["matured"] or e["delayed"] or e["stuck"]:
        return
    g = lambda c: float(np.prod(1 + nv[c].iloc[: H + 1]) - 1)                                    # noqa: E731
    assert g("strat") == pytest.approx(e["ret_w"], abs=1e-12) and g("equal") == pytest.approx(e["ret"], abs=1e-12)
    assert g("bench") == pytest.approx(e["bench"], abs=1e-9)
    assert g("net") == pytest.approx(e["net_w"], abs=2e-3)                                       # 賣出費按賣出金額算，和「進出都按本金」差一點點
    assert g("net") < g("strat") or not (nv["net"] != nv["strat"]).any()


def test_costs_are_charged_only_for_seats_that_traded():
    B = rnd(1, 20, 2)
    B.a |= {"R": np.zeros((20, 2)), "OC": np.zeros((20, 2)), "X_BUY": np.ones((20, 2), bool), "X_SELL": np.ones((20, 2), bool), "BENCH": np.zeros(20)}
    B.a["X_BUY"][1, 1] = False                                                                    # 第二席進場日買不到
    nv = LC.tranche_nav(B, [lst(B, 5)], "short")
    w = SB.tilt_weights(2)
    assert np.prod(1 + nv["net"]) == pytest.approx(w[0] * (1 - SB.COST_BUY) * (1 - SB.COST_SELL) + w[1], abs=1e-12)
    assert np.prod(1 + nv["strat"]) == 1


def test_a_locked_seat_keeps_only_its_share_after_the_exit_day():
    B = rnd(2, 20, 2)
    B.a |= {"R": np.zeros((20, 2)), "OC": np.zeros((20, 2)), "X_BUY": np.ones((20, 2), bool), "X_SELL": np.ones((20, 2), bool), "BENCH": np.full(20, .01)}
    B.a["ETF_OPEN"] = B.a["ETF_CLOSE"] = (100 * np.cumprod(np.full(20, 1.01)))[:, None]
    B.a["X_SELL"][6:9, 0] = False                                                                 # 第一席到期後鎖三天
    nv = LC.tranche_nav(B, [lst(B, 5)], "short")
    assert nv["n"].iloc[5] == 1 and nv["n"].iloc[6] == pytest.approx(SB.tilt_weights(2)[0])       # 進場日是第 0 列；第 6 列起只剩第一席
    assert nv["bench"].iloc[6] == pytest.approx(.01) and nv["bench"].iloc[7] == pytest.approx(.01)       # 0050 不再被拿 0 平均稀釋


def test_summary_reports_a_conservative_total_that_includes_excluded_lists():
    B = rnd(3, 30, 2)
    B.a |= {"R": np.zeros((30, 2)), "OC": np.zeros((30, 2)), "X_BUY": np.ones((30, 2), bool), "X_SELL": np.ones((30, 2), bool), "BENCH": np.zeros(30)}
    B.a["ETF_OPEN"] = B.a["ETF_CLOSE"] = np.full((30, 1), 100.0)
    B.a["X_SELL"][:, 1] = False                                                                   # 第二檔從此賣不掉
    log = [lst(B, 5), {**lst(B, 5, 1), "picks": ["0"]}]
    s = FW.summary(B, log).loc["short"]
    assert s["完整可比"] == 1 and s["排除"] == 1
    assert s["全部到期、保守值（兩邊都扣成本）"] < s["到期費後超額（兩邊都扣成本）"] - .02           # 只看可比的會漏掉最糟的那份


def test_green_light_needs_a_win_after_costs():
    f = pd.DataFrame([{"筆數": 200, "已到期": 180, "平均報酬": .01, "0050同期": .006, "平均超額": .004, "勝過0050比例": .55, "已到期平均超額": .004, "已到期勝率": .55, "持有中平均超額": .001,
                       "完整可比": 180, "到期費後超額（名次權重）": -.003, "到期費後超額（兩邊都扣成本）": -.001, "不重疊已到期份數": 9.0}], index=["mid"])
    v = VS.status("2026-12-24", "2026-12-24", f, None, None, "2026-01-01", 240)
    assert v["lamp"] != "green" and any("兩邊都扣成本平均比 0050 -0.1%" in x for x in v["lines"])      # 3.49.8：扣成本前 +0.4% 就亮綠燈
    f["到期費後超額（兩邊都扣成本）"] = .002
    assert VS.status("2026-12-24", "2026-12-24", f, None, None, "2026-01-01", 240)["lamp"] == "green"
