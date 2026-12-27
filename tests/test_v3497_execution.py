"""v3.49.7 組合執行：RC14 第 13 頁每個反例先寫成會失敗的測試，再修程式。"""
import numpy as np
import pandas as pd
import pytest

from kosto import replay as RP
from kosto.books import Fees


def flat_market(tickers=("AAA", "BBB", "0050"), n=20, price=100.0, vol=5_000_000, **kw):
    days = [str(d.date()) for d in pd.bdate_range("2026-08-03", periods=n)]
    P = np.full((n, len(tickers)), price)
    V = None if vol is None else np.full((n, len(tickers)), float(vol))
    return RP.make_market(days, list(tickers), P, P, P, P, V, **kw)


NOFEE = Fees.of(0.6, 0, 0, nhi=False)


def weights_after(r, day_i=1):
    """第一批成交後各檔市值占淨值。"""
    st = r["books"].st
    nav = r["books"].rows[-1]["nav"]
    return {t: q * st.last_px[t] / nav for t, q in st.pos.items() if q}


def test_missing_ticker_keeps_its_weight_in_cash_and_is_counted():
    m = flat_market()
    e = [{"date": m.days[6], "tickers": ["AAA", "缺件", "BBB"], "w": [0.5, 0.3, 0.2]}]
    r = RP.replay(m, e, 20, 20, 1_000_000, NOFEE, RP.Policy(idle="cash", slip_stock=0, band=0))
    w = weights_after(r)
    assert w["AAA"] == pytest.approx(0.5, abs=0.02) and w["BBB"] == pytest.approx(0.2, abs=0.02)          # 3.49.6 會變成 62.5%／37.5%
    assert r["summary"]["missing_tickers"] == 1 and r["log"]["missing_ticker"][0]["ticker"] == "缺件"
    # 閒置資金規則是 0050 時，缺件的 30% 也不得被掃進 ETF
    r = RP.replay(m, e, 20, 20, 1_000_000, NOFEE, RP.Policy(idle="0050", slip_stock=0, slip_etf=0, band=0))
    assert weights_after(r).get("0050", 0) < 0.03
    # 整批拒絕是另一個明確的選項
    r = RP.replay(m, e, 20, 20, 1_000_000, NOFEE, RP.Policy(idle="cash", on_unknown="reject"))
    assert not weights_after(r) and r["summary"]["rejected_lists"] == 1


@pytest.mark.parametrize("bad", [
    {"tickers": ["AAA", "BBB"], "w": [0.5]}, {"tickers": ["AAA", "AAA"], "w": [0.5, 0.5]}, {"tickers": ["AAA", "BBB"], "w": [0.8, 0.4]},
    {"tickers": ["AAA", "BBB"], "w": [1.2, -0.2]}, {"tickers": ["AAA", "BBB"], "w": [0.5, float("nan")]}])
def test_malformed_list_is_refused_not_repaired(bad):
    m = flat_market()
    with pytest.raises(RP.EntryError):
        RP.replay(m, [{"date": m.days[6], **bad}], 20, 20)


def test_underweight_list_is_not_scaled_up():
    m = flat_market()
    r = RP.replay(m, [{"date": m.days[6], "tickers": ["AAA", "BBB"], "w": [0.3, 0.2]}], 20, 20, 1_000_000, NOFEE, RP.Policy(idle="cash", slip_stock=0))
    w = weights_after(r)
    assert w["AAA"] == pytest.approx(0.3, abs=0.02) and w["BBB"] == pytest.approx(0.2, abs=0.02)


def test_drawdown_starts_from_the_initial_nav():
    m = flat_market(n=9)
    r = RP.replay(m, [{"date": m.days[6], "tickers": ["AAA"], "w": [1.0]}], 20, 20, 1_000_000, Fees(), RP.Policy(idle="cash"), until=m.days[7])
    s = r["summary"]
    assert s["days"] == 1 and s["twr"] < 0
    assert s["mdd"] == pytest.approx(s["twr"], abs=1e-12)                                                  # 3.49.6 顯示 0


def test_unknown_capacity_is_flagged_and_not_tradable_grade():
    e = lambda m: [{"date": m.days[6], "tickers": ["AAA", "BBB"], "w": [0.5, 0.5]}]                         # noqa: E731
    m = flat_market(vol=None)
    r = RP.replay(m, e(m), 20, 20)
    assert not np.isinf(m.AMT20).any() and r["summary"]["capacity_unknown"] == 2 and r["summary"]["grade"] == "僅供參考"
    m = flat_market()
    assert RP.replay(m, e(m), 20, 20)["summary"]["grade"] == "可成交試算"
    m = flat_market(vol=None)
    r = RP.replay(m, e(m), 20, 20, pol=RP.Policy(unknown_capacity="skip"))
    assert not {t for t in weights_after(r)} - {"0050"}


class FakeB:
    def __init__(self, days):
        self.sig_dates = pd.DatetimeIndex(days[::5])


def test_sealed_entries_keep_empty_lists_check_weights_and_start_never_drifts():
    days = [str(d.date()) for d in pd.bdate_range("2026-08-03", periods=40)]
    B = FakeB(days)
    lin = [0.75, 0.25]
    log = [{"date": days[0], "h": "mid", "sealed": True, "picks": [], "state": "空手"},
           {"date": days[5], "h": "mid", "sealed": True, "picks": ["AAA", "BBB"], "w": lin},
           {"date": days[10], "h": "mid", "sealed": True, "picks": ["AAA", "BBB"], "w": [0.4, 0.6]},
           {"date": days[15], "h": "mid", "sealed": True, "picks": [], "state": "來源故障", "why": "融資未到"},
           {"date": days[20], "h": "mid", "sealed": True, "picks": ["BBB"]}]
    e = RP.sealed_entries(B, log, "mid")
    assert [x["date"] for x in e] == [days[0], days[5], days[10], days[15], days[20]]
    assert [x["state"] for x in e] == ["空手", "ok", "權重不符", "來源故障", "ok"]
    assert e[1]["w"] == lin and not e[2]["tickers"]                                                        # 40／60 不得改成 75／25 後照跑
    # 舊紀錄被截掉之後，排程起點仍是原來那一天（輪換批次不變）
    kept = RP.sealed_entries(B, log[3:], "mid", start=days[0])
    assert kept[0]["start"] == days[0]
    m = flat_market(n=40)
    a = RP.replay(m, e, 20, 5, start=days[0])
    b = RP.replay(m, kept, 20, 5, start=days[0])
    sa = {d["day"]: d["slot"] for d in a["log"]["decisions"] if d["ticker"] == "BBB"}
    sb = {d["day"]: d["slot"] for d in b["log"]["decisions"] if d["ticker"] == "BBB"}
    assert sb and all(sa[k] == v for k, v in sb.items())
    s = a["summary"]
    assert (s["flat_lists"], s["source_fail_lists"], s["rejected_lists"]) == (1, 1, 1) and s["missing_lists"] >= 1    # 排程日沒有任何紀錄＝未產生


def test_odd_lots_have_their_own_book_session_and_price():
    m = flat_market(price=101.0)
    e = [{"date": m.days[6], "tickers": ["AAA"], "w": [0.5]}]                                              # 50 萬 → 4 張＋零股
    px = {}
    for k in (0, 1, 2):
        r = RP.replay(m, e, 20, 20, 1_000_000, NOFEE, RP.Policy(idle="cash", slip_stock=0, odd_ticks=k, odd_regime="2020-01-01"))
        o = [x for x in r["books"].st.orders.values() if x["odd"] and x["filled"]][0]
        px[k] = o["fills"][0]["price"] / 100
    assert px == {0: 101.0, 1: 101.5, 2: 102.0}
    # 2026-12-07 之前零股 09:10 才第一次撮合：拿不到整股開盤價，多加一檔並標示代理
    r = RP.replay(m, e, 20, 20, 1_000_000, NOFEE, RP.Policy(idle="cash", slip_stock=0, odd_ticks=1))
    o = [x for x in r["books"].st.orders.values() if x["odd"] and x["filled"]][0]
    assert o["fills"][0]["price"] / 100 == 102.0 and r["summary"]["odd_proxy_fills"] >= 1
    r = RP.replay(m, e, 20, 20, 1_000_000, NOFEE, RP.Policy(idle="cash", slip_stock=0, odd_fill=False))
    assert not [x for x in r["books"].st.orders.values() if x["odd"] and x["filled"]] and r["summary"]["unfilled"] >= 1
    names = {x["情境"] for x in RP.stress(m, e, 20, 20)}
    assert {"零股 0 檔", "零股 1 檔", "零股 2 檔", "零股全不成交", "移除最佳 5 日"} <= names
