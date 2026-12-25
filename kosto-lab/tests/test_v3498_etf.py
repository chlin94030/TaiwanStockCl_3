"""v3.49.8 ETF 排名驗證：選出來就不能換人；下市、暫停、無法估值照實標明；分類與名單一致；費用不重扣（RC15 第 12 頁）。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import etf as E
from kosto import etfscore as ES

N = 282


def ten(last=None, dead=None, H=20, amount=1e8):
    """RC15 的反例：十檔 ETF，分數由動能決定（J 最低…），持有期只有 I 跌 50%，其餘與基準持平。A＝0050。"""
    tk = ["0050"] + [f"00{900 + k}" for k in range(1, 10)]
    days = pd.bdate_range("2025-06-02", periods=N)
    tr = np.ones((N, 10))
    for k in range(10):
        tr[:, k] = np.linspace(1, 1 + .02 * k, N) if k else 1.0
    i = ES.MIN_DAYS
    tr[i + 1:] = tr[i]
    tr[i + 2:, 9] *= .5
    op, cl = tr.copy() * 20, tr.copy() * 20
    am = np.full((N, 10), amount)
    if last is not None:
        op[last:, 9] = cl[last:, 9] = np.nan
        am[last:, 9] = np.nan
        if dead is not None:
            op[dead:, 9] = cl[dead:, 9] = tr[dead:, 9] * 20
    table = [{"ticker": t, "name": t, "close": float(tr[-1, k] * 20), "days": N, "type": "國內股票", "配息": False, "大盤型": k == 0, "成交額": 1.0, "殖利率": 0.0} for k, t in enumerate(tk)]
    B = SimpleNamespace(a={"ETF_TR": tr, "ETF_OPEN": op, "ETF_CLOSE": cl, "ETF_AMOUNT": am}, meta={"etf_tickers": tk, "etf_days": [str(d.date()) for d in days], "etf_table": table, "etf_divs": []})
    return B, i


def one(B):
    v = ES.validate(B, "short", step=1000)
    assert v["lists"] == 1
    return v["cats"]["台股主題"]


def test_a_missing_exit_price_never_replaces_the_loser():
    B, i = ten()
    full = one(B)
    gone = one(ten(last=i + 5)[0])                                       # 跌完之後就沒有報價，一直到最後
    assert full["last"]["picks"] == gone["last"]["picks"] and full["last"]["picks"][0] == "00909"          # 名單在選股當天凍結
    assert full["vs_peer"]["mean"] < -.05 and gone["vs_peer"]["mean"] == pytest.approx(full["vs_peer"]["mean"])
    assert gone["unknown"] == 1 and full["unknown"] == 0
    assert gone["vs_peer_low"] == pytest.approx(gone["vs_peer"]["mean"] - .5 * ES.HAIRCUT / full["k"])     # 敏感度：最後報價再跌 20%
    assert np.isnan(gone["vs_peer"]["hit"]) and "無法估值" in gone["vs_peer"]["why_no_hit"]


def test_suspension_uses_the_first_price_after_it_resumes():
    B, i = ten(last=i_susp(), dead=i_susp() + 20)
    x = one(B)
    assert x["halted"] == 1 and x["unknown"] == 0 and x["vs_peer"]["mean"] < -.05


def i_susp():
    return ES.MIN_DAYS + 5


def test_unfilled_entry_stays_in_cash_and_pays_no_cost():
    B, i = ten()
    B.a["ETF_OPEN"][i + 1, 9] = np.nan
    x = one(B)
    assert x["unfilled"] == 1 and x["strict_peer"] == pytest.approx(-ES_cost() * (x["k"] - 1) / x["k"])      # v3.50.0 定義更正（RC16 P0-07）：「策略扣成本、同類不扣」改放 strict_peer；vs_peer 是淨對淨


def ES_cost():
    from kosto.seatbook import COST_ETF
    return COST_ETF


def test_illiquid_etfs_are_excluded_with_the_turnover_of_that_day():
    B, i = ten()
    B.a["ETF_AMOUNT"][: i + 1, 9] = 1e5                                  # 選股當天以前成交很少，之後才變熱門
    B.a["ETF_AMOUNT"][i + 1:, 9] = 1e9
    assert "00909" not in one(B)["last"]["picks"]


def test_future_prices_cannot_change_a_past_list_or_category():
    rng = np.random.default_rng(3)
    B, i = ten()
    B.a["ETF_TR"][: i + 1] *= np.cumprod(1 + rng.normal(0, .004, (i + 1, 10)), axis=0)
    a = one(B)["last"]["picks"]
    C = SimpleNamespace(a={k: v.copy() for k, v in B.a.items()}, meta=B.meta)
    C.a["ETF_TR"][i + 1:] *= np.linspace(3, .3, 10)
    assert one(C)["last"]["picks"] == a


def test_latest_and_validation_share_the_same_selection():
    B, _ = ten()
    k = N - 1
    tr, tb = ES.frame(B)
    x = ES.pick(tr, k, "mid", {"台股主題": [t for t in tr if t != "0050"]}, tb["殖利率"].astype(float))["台股主題"][1]
    L = ES.latest(B, "mid")
    assert L[L["cat"] == "台股主題"].index.tolist() == x.index.tolist()


def test_delisted_etfs_are_kept_for_validation_only():
    days = pd.bdate_range("2024-01-01", periods=600)
    rows = []
    for t, z in (("0050", 600), ("00901", 600), ("00902", 400)):
        for k in range(z):
            rows.append({"date": days[k], "ticker": t, "name": f"E{t}", "board": "TWSE", "open": 20.0, "high": 20.0, "low": 20.0, "close": 20.0 + .001 * k, "change": .001 if k else 0.0, "volume": 1e6, "amount": 2e7})
    a, m = E.pack(pd.DataFrame(rows), None)
    assert "00902" not in m["etf_tickers"] and [d["ticker"] for d in m["etf_dead"]] == ["00902"] and a["ETFD_CLOSE"].shape == (600, 1)
    B = SimpleNamespace(a=a, meta=m)
    U = ES._universe(B)
    assert "00902" in U["tr"] and U["dead"] == 1 and not U["quoted"]["00902"].iloc[-1]
    assert "00902" not in ES.latest(B, "mid").index
