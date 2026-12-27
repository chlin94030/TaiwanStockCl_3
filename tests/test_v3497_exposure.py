"""v3.49.7 合併曝險與新增順序（RC14 第 13 頁「合併風險」）。"""
import pytest

from kosto import exposure as X

ETF = {"0050": {"2330": .60, "2454": .06, "2317": .03}}
G = {"2330": "半導體", "2454": "半導體", "3443": "半導體", "2317": "組裝"}


def test_three_horizons_batches_and_etf_are_added_up():
    r = X.look_through([{"ticker": "2330", "value": 5e4, "h": "short"}, {"ticker": "2330", "value": 5e4, "h": "mid"}, {"ticker": "3443", "value": 1e5, "h": "long"},
                        {"ticker": "0050", "value": 4e5}], 1e6, ETF, G)
    a = {x["ticker"]: x for x in r["company"]}
    assert a["2330"]["direct"] == pytest.approx(.10) and a["2330"]["via_etf"] == pytest.approx(.24) and a["2330"]["total"] == pytest.approx(.34)
    assert {c["chain"]: c["total"] for c in r["chain"]}["半導體"] == pytest.approx(.34 + .1 + .024)
    assert r["overlap"] == ["2330"] and r["unknown"] == pytest.approx(.4 * .31) and r["worst_company"] == pytest.approx(.34 + .124)
    assert any("2330" in w for w in r["warnings"]) and any("半導體" in w for w in r["warnings"]) and any("成分不明" in w for w in r["warnings"])
    u = X.look_through([{"ticker": "00999", "value": 3e5, "etf": True}], 1e6)
    assert u["unknown"] == pytest.approx(.3) and not u["company"]                                    # 沒有成分資料＝未知，不當成 0


def test_same_ticker_orders_are_netted():
    n = X.net_orders([{"ticker": "2330", "side": "B", "shares": 700}, {"ticker": "2330", "side": "S", "shares": 500}, {"ticker": "2317", "side": "B", "shares": 10},
                      {"ticker": "2317", "side": "S", "shares": 10}])
    assert n == [{"ticker": "2330", "side": "B", "shares": 200, "gross": 1200, "legs": 2}]


def test_new_buys_come_after_settlement_pending_and_locked():
    kw = dict(nav=1e6, cash=4e5, held=[{"ticker": "0050", "value": 1e5}], pending=[{"ticker": "1101", "value": 5e4}], locked=[{"ticker": "3443", "value": 5e4}], settle_due=1.5e5, etf=ETF, groups=G)
    r = X.gate([{"ticker": "2330", "value": 1.5e5}, {"ticker": "1303", "value": 1.5e5}], **kw)
    o = {x["ticker"]: x for x in r["orders"]}
    assert o["2330"]["ok"] == pytest.approx(9e4 - 0.031 * 1e6) and o["2330"]["why"] == "單一公司上限"   # 15% − 已由 0050 間接持有 6% − 未知成分 3.1%
    assert o["1303"]["ok"] == pytest.approx(2e5 - o["2330"]["ok"]) and "可用現金" in o["1303"]["why"]
    assert r["cash_left"] == pytest.approx(0)
    r = X.gate([{"ticker": "1303", "value": 1e5}], **{**kw, "risk_left": .04}, stress=.5)
    assert r["orders"][0]["ok"] == pytest.approx((.04 * 1e6 - 2.5e4) / .5) and r["orders"][0]["why"] == "剩餘風險額度"
    r = X.gate([{"ticker": "2454", "value": 1e5}], **{**kw, "held": [{"ticker": "3443", "value": 2.8e5}]})
    assert r["orders"][0]["why"] == "同一供應鏈上限" and r["orders"][0]["ok"] == pytest.approx(2e4)
