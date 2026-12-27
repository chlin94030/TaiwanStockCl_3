"""v3.49.7 成交回報閉環、現金增資帳務（同儕規格 P0；RC14 第 12～14 頁）。合成成交，沒有任何真實帳戶資料。"""
import random

import numpy as np
import pandas as pd
import pytest

from kosto import broker as BR
from kosto.books import BookError, Books, Fees
from kosto.replay import Policy

CSV = """成交日期,股票代號,買賣別,成交股數,成交價,手續費,交易稅,委託股數,下單時價格
2026/12/21,2330,買,1000,"2,000",1710,0,1000,1995
2026/12/21,2603,買,500,200,85,0,800,199.5
2026/12/21,2882,買,2000,60,102,0,2000,60
"""


def test_parse_and_private_columns_are_refused():
    f = BR.parse(CSV.encode("utf-8-sig"))
    assert f["shares"].tolist() == [1000, 500, 2000] and f["price"].iloc[0] == 2000 and f["odd"].tolist() == [False, True, False] and set(f["side"]) == {"B"}
    assert BR.parse(CSV.encode("cp950")).equals(f)
    with pytest.raises(BR.PrivateColumn, match="帳號"):
        BR.parse(CSV.replace("成交日期,", "帳號,成交日期,").replace("2026/12/21,2", "123,2026/12/21,2"))
    for bad in ("買賣別,股票代號\n買,2330\n", CSV.replace("500,200", "-5,200"), CSV.replace("2603,買", "2603,？")):
        with pytest.raises(BookError):
            BR.parse(bad)


def test_attribution_adds_up_to_the_cent():
    f = BR.parse(CSV)
    plan = [{"ticker": "2330", "side": "B", "shares": 1000, "ref": 1990}, {"ticker": "2603", "side": "B", "shares": 1000, "ref": 199}, {"ticker": "1301", "side": "B", "shares": 3000, "ref": 40}]
    a = BR.attribute(plan, f, {"2330": 2050, "2603": 195, "1301": 44, "2882": 61})
    assert a["check"] and a["missed"] == ["1301"] and a["extra"] == ["2882"] and a["fees_known"] and a["fill_rate"] == pytest.approx(3500 / 3800)
    fee = Fees()
    real = 1000 * 50 + 500 * -5 + 2000 * 1 - (1710 + 85 + 102)
    assert a["rows"][-1]["pnl"] == real and a["rows"][0]["pnl"] + a["total"] == pytest.approx(real)
    d = {r["step"]: r["diff"] for r in a["rows"]}
    assert d["沒成交"] == pytest.approx(-(300 * (195 - 199)) + (fee.commission(800 * 19900, True) - fee.commission(500 * 19900, True)) / 100)          # 跌的股票沒買到，反而少虧
    assert "等待（決策價到參考價）" in d and d["成交價差"] < 0
    b = BR.attribute(plan, f.drop(columns=["decision_price"]), {"2330": 2050, "2603": 195, "1301": 44, "2882": 61})
    assert b["check"] and "執行差（沒有決策價，等待與價差不拆）" in {r["step"] for r in b["rows"]} and b["total"] == a["total"]


def test_attribution_identity_holds_for_random_trades():
    R = random.Random(5)
    for _ in range(200):
        T = [str(1101 + k) for k in range(8)]
        end = {t: R.randrange(2000, 60000) / 100 for t in T}
        plan = [{"ticker": t, "side": R.choice("BS"), "shares": R.randrange(1, 4000), "ref": R.randrange(2000, 60000) / 100} for t in R.sample(T, 5)]
        rows = [{"date": "2026-12-21", "ticker": t, "side": R.choice("BS"), "shares": R.randrange(1, 4000), "price": R.randrange(2000, 60000) / 100, "fee": R.choice([np.nan, 20.0, 33.0]), "tax": R.choice([0.0, 12.0]),
                 "ordered": R.choice([np.nan, 5000.0]), "decision_price": R.choice([np.nan, 100.0])} for t in R.sample(T, 5)]
        a = BR.attribute(plan, pd.DataFrame(rows), end)
        assert a["check"] and a["rows"][0]["pnl"] + a["total"] == pytest.approx(a["rows"][-1]["pnl"], abs=1e-6)


def test_real_book_reconciles_with_given_fees():
    f = BR.parse(CSV)
    b = BR.real_book(f, 3_000_000, prices={"2026-12-21": {"2330": 2010, "2603": 201, "2882": 60.5}})
    assert b.st.fees == (1710 + 85 + 102) * 100 and b.rows[-1]["nav"] == (3_000_000 - 1897 + 10_000 + 500 + 1000) * 100


def obs(n=400, slip=8.0, seed=1, start="2026-01-05"):
    r = np.random.default_rng(seed)
    d = pd.bdate_range(start, periods=n // 4)
    ref = np.round(r.uniform(55, 95, n), 1)
    side = r.choice(["B", "S"], n)
    s = np.where(side == "B", 1, -1)
    px = ref * (1 + s * (slip + r.normal(0, 6, n)) / 1e4)
    od = r.integers(100, 3000, n)
    return pd.DataFrame({"date": [str(d[k // 4].date()) for k in range(n)], "ticker": "1101", "side": side, "shares": (od * np.where(r.random(n) < .9, 1, .5)).astype(int), "ordered": od.astype(float), "price": px, "ref": ref,
                         "odd": od % 1000 != 0})


def test_calibration_recovers_slippage_is_locked_and_feeds_the_policy():
    o = obs()
    cut = o["date"].iloc[300]
    c = BR.calibrate(o, cut)
    assert c["state"] == "可用" and c["all"]["bps_mean"] == pytest.approx(8, abs=1.2)
    late = o.copy()
    k = late["date"] > cut
    late.loc[k, "price"] *= np.where(late.loc[k, "side"] == "B", 1.02, .98)                                                            # 估計期之後的資料不影響校準
    assert BR.calibrate(late, cut) == c
    p, t = BR.to_policy(c, Policy())
    q, _ = BR.to_policy(c, Policy(), stress=True)
    assert p.slip_stock == pytest.approx(max(v["bps_mean"] for k, v in c["group"].items() if k.startswith("整股")) / 1e4 if any(k.startswith("整股") for k in c["group"]) else c["all"]["bps_mean"] / 1e4)
    assert q.slip_stock > p.slip_stock and q.odd_ticks >= p.odd_ticks and Policy().slip_stock == .001 and "bps" in t
    m = BR.monitor(o, c)
    assert len(m) and m["error"].abs().max() < 4 and (BR.monitor(late, c)["error"].abs() > 50).any()        # 之後真的變差，監測看得出來
    few = BR.calibrate(o.iloc[:40], "2099-01-01")
    assert few["state"] == "樣本不足" and BR.to_policy(few, Policy())[0] == Policy()


def test_promotion_stops_when_the_edge_dies_in_any_stress():
    ok = [{"情境": n, "對數超額": .01} for n in ("基準", "滑價加倍", "晚一天成交", "可成交量減半", "零股全不成交", "移除最佳 5 日")]
    assert BR.promotion_gate(ok)["ok"]
    assert BR.promotion_gate([{**x, "對數超額": -.001} if x["情境"] == "晚一天成交" else x for x in ok])["fail"] == ["晚一天成交"]
    assert not BR.promotion_gate(ok[:-1])["ok"]                                                              # 沒算的不能當成過


def test_rights_issue_taken_and_lapsed():
    def book():
        b = Books()
        b.flow("2026-12-07", 1_000_000)
        b.order("2026-12-07", "o", "1101", "B", 10_000, 50, False)
        b.fill("2026-12-07", "f", "o", 10_000, 50)
        b.mark("2026-12-07", {"1101": 50})
        return b
    b = book()                                                                                               # 每股認 0.2 股、認購價 40；除權參考價 (50＋0.2×40)/1.2＝48.33
    b.corp("2026-12-10", "1101", "rights", ratio="0.2", price="40", take=2000, pay="2026-12-21", list_day="2027-01-05")
    b.mark("2026-12-10", {"1101": 48.33})
    r = b.rows[-1]
    assert b.st.pos["1101"] == 12_000 and r["transit"] == -80_000_00 and b.st.sellable("1101") == 10_000      # 新股上市前不能賣
    assert abs(r["nav"] - b.rows[0]["nav"]) <= 60_00                                                         # 認購＝價值中性（只差參考價取到分的尾差）
    b.mark("2026-12-21", {"1101": 48.33})
    assert b.rows[-1]["transit"] == 0 and b.rows[-1]["nav"] == r["nav"]
    b.mark("2027-01-05", {"1101": 48.33})
    assert b.st.sellable("1101") == 12_000 and b.verify_chain() and b.restated().rows == b.rows
    c = book()
    c.corp("2026-12-10", "1101", "rights", ratio="0.2", price="40", take=0, pay="2026-12-21")
    c.mark("2026-12-10", {"1101": 48.33})
    assert c.rows[-1]["nav"] - c.rows[0]["nav"] == -16_700_00                                                # 放棄認購：除權跌價就是真的損失
    with pytest.raises(BookError, match="可認"):
        book().corp("2026-12-10", "1101", "rights", ratio="0.2", price="40", take=2001, pay="2026-12-21")
    d = book()
    d.order("2026-12-08", "p", "1102", "B", 11_000, 43, False)
    d.fill("2026-12-08", "p", "p", 11_000, 43)
    d.mark("2026-12-08", {"1101": 50, "1102": 43})
    with pytest.raises(BookError, match="股款"):
        d.corp("2026-12-10", "1101", "rights", ratio="0.2", price="40", take=2000, pay="2026-12-21")


def test_merger_and_cash_buyout_keep_the_identity():
    b = Books()
    b.flow("2026-12-07", 1_000_000)
    b.order("2026-12-07", "o", "2888", "B", 10_000, 12, False)
    b.fill("2026-12-07", "f", "o", 10_000, 12)
    b.mark("2026-12-07", {"2888": 12})
    b.corp("2026-12-10", "2888", "exchange", ratio="0.672", to="2887", cash="0.5", pay="2026-12-24", frac_price="18")
    b.mark("2026-12-10", {"2887": 17})
    assert b.st.pos["2887"] == 6720 and b.st.pos["2888"] == 0 and b.rows[-1]["other_recv"] == 5000_00 and b.st.cost["2887"] == 120_000_00 - 5000_00
    b.corp("2026-12-15", "2887", "delist", payout="17.5", pay="2026-12-28")
    b.mark("2026-12-28", {})
    assert b.rows[-1]["mv"] == 0 and b.rows[-1]["settled"] == b.rows[-1]["nav"] and b.restated().rows == b.rows
