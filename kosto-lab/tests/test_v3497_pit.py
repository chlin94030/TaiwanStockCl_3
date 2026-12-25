"""v3.49.7 時點：改動截止日之後的資料，不得改寫任何已估的係數、事件與候選股（RC14 第 7、9、10 頁）。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import bigsmall as BS
from kosto import news, shock as SH, uslink as UL, xmarket as X


def fake(D=900, N=60, seed=0, start="2023-01-02"):
    r = np.random.default_rng(seed)
    days = pd.bdate_range(start, periods=D)
    f = r.normal(0, .012, (D, 4))
    keys = ["SOX", "IXIC", "NVDA", "TSM"]
    m = f[:, [0]]
    us = np.c_[m + f[:, [1]] * .3, m, 1.5 * m + f[:, [2]], m + f[:, [3]]]
    W = 100 * np.cumprod(1 + us, axis=0)
    gap = .5 * us[:, [0]] + r.normal(0, .006, (D, N))
    oc = r.normal(0, .012, (D, N))
    R = (1 + gap) * (1 + oc) - 1
    sp = np.arange(4, D, 5)
    cap = np.tile(np.arange(N, 0, -1, dtype=float), (len(sp), 1))
    return SimpleNamespace(a={"R": R, "OC": oc, "WORLD": W, "MCAP": cap, "BENCH": .5 * us[:, 1]}, meta={"world_keys": keys, "groups": ["甲"] * (N // 2) + ["乙"] * (N - N // 2)},
                           days=days, tickers=[str(1000 + i) for i in range(N)], sig_pos=sp, sig_dates=days[sp])


def clone(B):
    return SimpleNamespace(**{**B.__dict__, "a": {k: v.copy() for k, v in B.a.items()}})


def test_transmission_labels_must_mature_before_the_cutoff():
    B = fake()
    g = {"甲": list(range(30))}
    cut = 600
    a = X.transmission(B, g, until=str(B.days[cut].date()))
    C = clone(B)
    C.a["R"][cut + 1:] += .03                                                    # 截止日之後全部改掉
    C.a["OC"][cut + 1:] -= .02
    C.a["WORLD"][cut + 1:] *= 1.2
    b = X.transmission(C, g, until=str(B.days[cut].date()))
    pd.testing.assert_frame_equal(a, b)                                          # 3.49.6 的 next／d5 會變
    full = X.transmission(B, g)
    assert (full["n"] >= a["n"]).all()


def test_nvda_events_do_not_move_when_the_future_changes():
    B = fake()
    a = SH.nvda_news(B)
    C = clone(B)
    C.a["WORLD"][-60:, 2] *= np.linspace(1, 2, 60)
    b = SH.nvda_news(C)
    pd.testing.assert_series_equal(a["e"].iloc[:-60], b["e"].iloc[:-60])
    assert a["e"].iloc[:61].isna().all() and a["e"].iloc[80:].notna().mean() > .9
    # 第 t 天的係數等於只給到 t−1 的資料重估
    t = 500
    D = clone(B)
    D.a = {k: v[:t] if len(v) == len(B.days) else v for k, v in D.a.items()}
    D.days = B.days[:t]
    assert SH.nvda_news(D)["b"].iloc[0] == pytest.approx(SH.nvda_news(B)["b_pit"].iloc[t + 0], abs=.02)


def test_event_list_is_locked_once_and_drift_is_reported_not_rewritten():
    B = fake()
    thr = float(SH.nvda_news(B)["e"].abs().quantile(.99))
    one = SH.lock_events(None, B, thr, now="2026-12-23")
    assert one["new"] and not one["drift"]
    assert SH.lock_events(one["events"], B, thr)["new"] == []
    C = clone(B)
    i = B.days.get_loc(pd.Timestamp(one["events"][0]["date"]))
    C.a["WORLD"][i:, 2] *= .97                                                    # 來源事後改歷史
    two = SH.lock_events(one["events"], C, thr)
    assert two["drift"] and {e["date"]: e["e"] for e in two["events"] if e["date"] in {x["date"] for x in one["events"]}} == {e["date"]: e["e"] for e in one["events"]}


def test_uslink_universe_and_model_choice_cannot_see_the_test_period():
    B = fake()
    kw = dict(top=30, train=("2023-01-02", "2024-12-31"), select=("2025-01-01", "2025-06-30"), test_from="2025-07-01")
    a = UL.study(B, **kw)
    C = clone(B)
    C.a["MCAP"][-1] = C.a["MCAP"][-1][::-1]                                        # 只交換最後一天市值
    b = UL.study(C, **kw)
    assert a["ok"] and list(a["links"]["ticker"]) == list(b["links"]["ticker"]) and a["links"]["ticker"].iloc[0] == "1000"
    D = clone(B)
    k = int(D.days.searchsorted(pd.Timestamp("2025-07-01")))
    D.a["OC"][k:], D.a["R"][k:] = -D.a["OC"][k:], np.random.default_rng(9).normal(0, .02, D.a["R"][k:].shape)
    c = UL.study(D, **kw)
    assert c["chosen"] == a["chosen"] and a["select_eval"].equals(c["select_eval"])
    assert [x["M0"] for x in a["links"]["coef"]] == [x["M0"] for x in c["links"]["coef"]]
    ev = c["eval"].set_index("model")
    assert ev.loc[c["chosen"], "r2_gap"] < 0 and "-" in UL.verdict(c["eval"], c["chosen"]) and "還差" in UL.verdict(c["eval"], c["chosen"])      # 負 R² 照實寫
    assert UL.is_proxy("SOX", ["SOX"]) and not UL.is_proxy("SOX", ["SOX", "SOXX"]) and not UL.is_proxy("NVDA", [])


def test_forward_check_counts_paired_days_only():
    B = fake(start="2024-01-02")
    g = {"甲": list(range(30))}
    tr = X.transmission(B, g)
    drv = X.best_driver(tr).iloc[0]["driver"]
    sym = X.LIVE_SYM.get(drv, drv)
    ds = [str(d.date()) for d in B.days[700:760]]
    log = [{"date": d, sym: {"n": 0, "ret_1330": None}} for d in ds]
    log[7][sym] = {"n": 5, "ret_1330": .001}
    f = X.forward_check(B, log, tr, g, start=ds[0], min_days=60)
    assert f["days"] == 1 and f["days_logged"] == 60 and not f["ready"] and f["n"] == 1 and f["n_gaps"] >= 59 and f["coverage"] < .02 and f["synchronous"]


def test_flat_close_is_not_a_holiday_and_holiday_is_not_a_zero_return():
    days = pd.DatetimeIndex(["2026-11-24", "2026-11-25", "2026-11-26", "2026-11-27", "2026-11-30"])          # 11/26 感恩節
    W = np.array([[100, 50], [101, 50], [102, 51], [102, 51], [103, 51]], float)
    B = SimpleNamespace(a={"WORLD": W}, meta={"world_keys": ["GSPC", "NVDA"]}, days=days)
    r = X.driver_returns(B, ["GSPC", "NVDA"])
    assert r["NVDA"].iloc[1] == 0 and r["GSPC"].iloc[1] == pytest.approx(.01)                               # 個股剛好平盤＝真的 0
    assert r.iloc[3].isna().all()                                                                            # 11/27 台股開盤前，美股 11/26 休市
    assert r["NVDA"].iloc[4] == 0


def test_daily_flow_missing_is_not_zero_and_weekly_zero_change_is_kept():
    i = pd.bdate_range("2026-11-02", periods=6)
    d = pd.DataFrame({"foreign": [1, np.nan, 2, 3, np.nan, 4], "trust": [1, np.nan, np.nan, 1, np.nan, 1], "dealer": [0, np.nan, 1, 1, np.nan, 1]}, index=i, dtype=float)
    p = BS.daily_proxy(d, 5)
    assert np.isnan(p["inst"].iloc[0]) and p["parts"].iloc[0] == 0 and p["inst"].iloc[1] == 3 and p["parts"].iloc[1] == 2
    f = pd.date_range("2026-11-06", periods=4, freq="W-FRI")
    w = BS.weekly_holders(pd.DataFrame({"big400": [51., 52, 52, 53]}, index=f))
    assert list(w["big"]) == [1, 0, 1]
    w = BS.weekly_holders(pd.DataFrame({"big400": [51., 52, 52, 52], "tdcc_date": f}, index=f))
    assert list(w["big"]) == [1, 0, 0]                                                                       # 有公布日期時，最後一週零變動也算一筆


def test_locked_or_crossed_book_is_undetermined():
    t = pd.Timestamp("2026-12-22 09:01")
    d = pd.DataFrame({"time": [t] * 5, "price": [10, 10.1, 10.1, 10, 10.05], "size": [1, 2, 3, 4, 5], "bid": [9.95, 10.1, 10.2, 10, 10], "ask": [10, 10.1, 10.1, 10.05, 10.1], "serial": range(5)})
    c = BS.classify(d)
    assert c["side"].tolist() == [1, 0, 0, -1, 1] and c["known"].tolist() == [True, False, False, True, True]
    assert BS.totals(c)["unknown_vol"] == 5


@pytest.mark.parametrize("raw,want", [("90159", "09:01:59"), ("90101", "09:01:01"), ("143005", "14:30:05"), ("1615", "16:15"), ("905", "09:05"), ("9:01:59", "09:01:59"), ("256100", ""), ("99", ""), ("", ""),
                                      ("070000", "07:00:00")])
def test_speech_time_is_parsed_to_the_second(raw, want):
    assert news.clock_of(raw) == want


def test_material_rows_keep_seconds_and_sort_by_full_timestamp():
    f = news.parse_material([{"發言日期": "1151223", "發言時間": x, "公司代號": "2330", "主旨": x} for x in ("90159", "90101")])
    assert f["at"].tolist() == ["2026-12-23T09:01:59+08:00", "2026-12-23T09:01:01+08:00"] and f["time"].tolist() == ["09:01", "09:01"]


def test_no_announcement_is_different_from_no_answer(monkeypatch):
    import requests

    def get(mode):
        def f(url, **k):
            if mode[0 if "twse" in url else 1] == "x":
                raise requests.Timeout("t")
            return SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"a": 1} if mode[0 if "twse" in url else 1] == "?" else [])
        return f
    for mode, st in (("00", "ok"), ("0x", "partial"), ("xx", "unknown"), ("??", "unknown")):
        monkeypatch.setattr(news.requests, "get", get(mode))
        r = news.material_status()
        assert r["state"] == st and r["df"].empty and len(r["sources"]) == 2


def test_regular_session_beta_is_not_applied_to_overnight_alone():
    B = fake()
    tr = X.transmission(B, {"甲": list(range(30))})
    k = X.best_driver(tr).iloc[0]["driver"]
    both, reg, night = (X.live_rows(tr, a, b, {}, min_corr=0) for a, b in (({k: .02}, {k: .01}), ({k: .02}, {}), ({}, {k: .01})))
    assert "近似" in both[0]["basis"] and "無法確認" in reg[0]["basis"] and np.isfinite(reg[0]["exp"])
    assert np.isnan(night[0]["exp"]) and "沒有對應係數" in night[0]["basis"]
