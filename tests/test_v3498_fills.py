"""v3.49.8 用當天封存名單自動對帳：沒有正式封存不代替、開盤鎖漲停標買不到、逐席狀態、滑價方向、損益拆解加總一致。"""
import numpy as np
import pandas as pd

from kosto import broker as BR


class _B:
    pass


def _b():
    b = _B()
    b.days = pd.DatetimeIndex(["2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31"])
    b.tickers = ["1101", "1102", "1103"]
    b.meta = {"q_days": [str(d.date()) for d in b.days]}
    o = np.array([[50, 20, 10], [50, 22, 10], [51, 22, 10], [52, 22, 10]], float)
    buy = np.ones((4, 3), bool)
    buy[1, 1] = False                                                                    # 12/29 開盤 1102 鎖漲停（20 → 22）
    b.a = {"Q_O": o, "Q_C": o + 1, "R": np.zeros((4, 3)), "OC": np.zeros((4, 3)), "X_BUY": buy, "X_SELL": np.ones((4, 3), bool)}
    return b


LOG = [{"date": "2026-12-28", "h": "mid", "picks": ["1101", "1102", "1103"], "days": 20, "sealed": True, "at": "2026-12-28T23:05:00+08:00"}, {"date": "2026-12-29", "h": "mid", "picks": ["1101"], "days": 20}]


def test_plan_uses_sealed_list_open_price_and_marks_locked_limit_up():
    p = BR.sealed_plan(_b(), LOG, "mid", "2026-12-29", 30_000)
    r = {x["ticker"]: x for x in p["rows"]}
    assert p["list_date"] == "2026-12-28" and p["settle"] == "2026-12-31"
    assert r["1101"]["shares"] == 300 and r["1103"]["shares"] == 500                      # 權重 1.5：1：0.5 → 15,000、10,000、5,000
    assert not r["1102"]["buyable"] and r["1102"]["shares"] == 0                         # 買不到的席位留現金，不補位


def test_unsealed_list_is_refused():
    assert "正式封存" in BR.sealed_plan(_b(), LOG, "mid", "2026-12-30", 1e5)["error"]
    assert "error" in BR.sealed_plan(_b(), LOG, "short", "2026-12-29", 1e5) and "error" in BR.sealed_plan(_b(), LOG, "mid", "2027-01-04", 1e5)


def test_seat_states_and_slippage_sign():
    f = BR.parse("日期,代號,買賣,股數,價格\n2026-12-29,1101,買,200,50.25\n2026-12-29,2330,買,10,1000\n2026-12-30,1103,買,500,10\n")
    p = BR.sealed_plan(_b(), LOG, "mid", "2026-12-29", 30_000)
    x = BR.sealed_check(p, f)
    s = {r["ticker"]: r for r in x["rows"]}
    assert s["1101"]["state"] == "部分買到" and s["1101"]["slip_bp"] == 50.0               # 買貴＝正
    assert s["1102"]["state"] == "開盤買不到" and s["1103"]["state"] == "沒下單"              # 隔天才買不算同一天
    assert x["extra"] == ["2330"] and x["fills"] == 1 and x["count"]["部分買到"] == 1
    pl = [{"ticker": r["ticker"], "side": "B", "shares": r["shares"], "ref": r["ref"]} for r in p["rows"] if r["shares"]]
    g = f[f["date"] == "2026-12-29"]
    a = BR.attribute(pl, g, {"1101": 53.0, "1103": 11.0, "2330": 1000.0})
    assert a["check"]
