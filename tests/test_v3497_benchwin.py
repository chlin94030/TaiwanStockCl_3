"""v3.49.7 同期 0050 的起訖點：和名單同樣「隔天開盤 → 第 H＋1 天開盤」。用證交所公開價的真實片段核對。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import benchwin as BW
from kosto import forward as FW
from kosto import livecheck as LC

F = pd.read_csv(Path(__file__).resolve().parents[1] / "docs" / "v3497" / "real" / "0050_twse_2026-11_12.csv", parse_dates=["date"])


def bundle(stock_open=None, with_open=True):
    """真實 0050（2026-10-30 收 104.95 起）＋一檔合成股票：開盤價完全等於 0050 → 超額必須是 0。"""
    days = pd.DatetimeIndex([pd.Timestamp("2026-10-30"), *F["date"]])
    c = np.r_[104.95, F["close"]]
    o = np.r_[np.nan, F["open"]]
    r = np.r_[0.0, c[1:] / c[:-1] - 1]
    oc = np.r_[np.nan, F["close"] / F["open"] - 1]
    a = {"BENCH": r, "R": r[:, None], "OC": oc[:, None]}
    meta = {"etf_tickers": ["0050"], "etf_days": [str(d.date()) for d in days]}
    if with_open:
        a |= {"ETF_OPEN": o[:, None], "ETF_CLOSE": c[:, None]}
    return SimpleNamespace(a=a, meta=meta, days=days, tickers=["1101"])


def test_public_prices_open_to_open():
    B = bundle()
    v, basis = BW.window(B, 1, 6)
    assert basis == "開盤對開盤" and v == pytest.approx(95.65 / 103.40 - 1, abs=1e-12)                       # 10/30 名單、5 日：−7.50%；舊算法 −11.86%
    assert np.prod(1 + B.a["BENCH"][1:6]) - 1 == pytest.approx(92.50 / 104.95 - 1)
    v, _ = BW.window(B, 1, 21)
    assert v == pytest.approx(95.35 / 103.40 - 1, abs=1e-12)
    k = B.days.get_loc(pd.Timestamp("2026-12-21"))
    v, basis = BW.window(B, k, last=len(B.days) - 1)
    assert basis == "開盤對收盤" and v == pytest.approx(87.05 / 91.50 - 1)
    v, basis = BW.window(bundle(with_open=False), 1, 6)
    assert basis == "收盤近似" and v == pytest.approx(92.50 / 104.95 - 1)


def test_a_stock_identical_to_the_index_has_zero_excess_everywhere():
    B = bundle()
    log = [{"date": str(d.date()), "h": h, "days": H, "picks": ["1101"]} for d in B.days[:36] for h, H in (("short", 5), ("mid", 20))]
    e = FW.entry_returns(B, log)
    e = e.dropna(subset=["ret"])
    f = e[e["unfilled"] == 0]                                                                                # v3.49.8：2026-11-24 真的整天漲停，那天要進場的名單買不到 → 留現金
    assert len(e) > 60 and (f["ret"] - f["bench"]).abs().max() < 1e-12                                        # 3.49.6：最大差 9 個百分點以上
    assert set(e.loc[e["unfilled"] > 0, "date"]) == {"2026-11-23"} and (e.loc[e["unfilled"] > 0, "ret"] == 0).all()
    s = LC.stock_entries(B, log)
    assert s.loc[s["state"] != "未成交", "excess"].abs().max() < 1e-12
    n = LC.tranche_nav(B, [x for x in log if x["date"] != "2026-11-23"], "short")
    assert (n["strat"] - n["bench"]).abs().max() < 1e-12
    old = [np.prod(1 + B.a["BENCH"][t + 1: t + 6]) - 1 - x for t, x in zip(range(36), e[e["h"] == "short"]["ret"])]
    assert max(abs(x) for x in old[:30]) > .09


def test_net_and_rank_weighted_columns():
    B = bundle()
    e = FW.entry_returns(B, [{"date": "2026-10-30", "h": "short", "days": 5, "picks": ["1101"]}]).iloc[0]
    assert e["ret_w"] == pytest.approx(e["ret"]) and e["net_w"] == pytest.approx(e["ret"] - FW.COST_RT) and FW.COST_RT == pytest.approx(.00671)
