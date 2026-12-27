"""v3.49.7 用真實行情片段檢查升降單位、漲跌停價與鎖死判準（docs/v3497/real；來源：證交所個股日成交資訊與 stockanalysis.com，2026-12-23 擷取）。
這只驗證規則套在真實價格上是對的，不是績效證據。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import replay as RP
from kosto.books import Fees, cents, on_tick

F = pd.read_csv(Path(__file__).resolve().parents[1] / "docs" / "v3497" / "real" / "real_ohlc_excerpt.csv", dtype={"ticker": str})


@pytest.mark.parametrize("r", F.to_dict("records"), ids=lambda r: f"{r['ticker']}-{r['date']}")
def test_every_real_price_is_on_tick_and_inside_the_limits(r):
    etf = r["ticker"] == "0050"
    up, dn = RP.limits(r["prev_close"], etf, r["date"])
    for k in ("open", "high", "low", "close"):
        assert on_tick(cents(r[k]), etf, r["date"]), (k, r[k])
        assert dn <= cents(r[k]) <= up, (k, r[k], dn / 100, up / 100)
    assert r["low"] <= min(r["open"], r["close"]) and r["high"] >= max(r["open"], r["close"])


def row(t, d):
    return F[(F["ticker"] == t) & (F["date"] == d)].iloc[0]


def test_real_locked_days():
    for t in ("0050", "2344"):                                                                 # 2026-11-24：0050 與華邦電整天鎖漲停，開高低收同價
        r = row(t, "2026-11-24")
        up, _ = RP.limits(r["prev_close"], t == "0050", r["date"])
        assert cents(r["open"]) == up and RP.locked(r["open"], r["high"], r["low"], up, "open") and RP.locked(r["open"], r["high"], r["low"], up, "allday")
        assert not RP.locked(r["open"], r["high"], r["low"], up, "open", against=12) and RP.locked(r["open"], r["high"], r["low"], up, "allday", against=0)
    for t, d in (("2344", "2026-11-03"), ("1303", "2026-12-07"), ("1303", "2026-12-11")):       # 收在跌停，但開盤時還賣得掉
        r = row(t, d)
        _, dn = RP.limits(r["prev_close"], False, d)
        assert cents(r["close"]) == dn and not RP.locked(r["open"], r["high"], r["low"], dn, "open")


def test_replay_refuses_the_locked_buy_on_the_real_day():
    x = F[F["ticker"].isin(["0050", "2344"]) & F["date"].isin(["2026-11-24", "2026-11-25"])]
    days = ["2026-11-20", "2026-11-23", "2026-11-24", "2026-11-25"]
    pv = {("2026-11-20", "2344"): 89.2, ("2026-11-23", "2344"): 95.5, ("2026-11-20", "0050"): 84.45, ("2026-11-23", "0050"): 87.0}
    A = {k: np.array([[pv[(d, t)] if (d, t) in pv else float(x[(x["ticker"] == t) & (x["date"] == d)][k].iloc[0]) for t in ("2344", "0050")] for d in days]) for k in ("open", "high", "low", "close")}
    m = RP.make_market(days, ["2344", "0050"], A["open"], A["high"], A["low"], A["close"], np.full((4, 2), 5e7))
    r = RP.replay(m, [{"date": "2026-11-23", "tickers": ["2344"], "w": [1.0]}], 20, 20, 1_000_000, Fees(), RP.Policy(idle="cash"))
    assert r["summary"]["fills"] == 0 and r["log"]["unfilled"][0]["why"] == "開盤漲停，買不到" and r["summary"]["net_pnl"] == 0
