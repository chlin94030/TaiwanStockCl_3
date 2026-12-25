"""v3.29：全 App 共用的即時報價（QuoteHub）——守證交所限流、退避、快取年齡、盤中軌跡補 Yahoo 延遲、富果備援、App 接線。"""
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import intraday as IDY
from kosto import quotehub as QH
from kosto import quotes as Q

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def _rows(chs, px=100.0, tm="10:30:00", day="20261204"):
    return pd.DataFrame([{"ticker": QH.code_of(c), "price": px + k, "src": "trade", "prev": 99.0, "time": tm, "date": day, "volume": 10.0 * k}
                         for k, c in enumerate(chs)])


def test_rate_limit_batch_and_priority():
    clk, calls = Clock(), []

    def fetch(chs):
        calls.append(list(chs))
        return _rows(chs)
    hub = QH.QuoteHub(fetch, clock=clk, batch=80)
    chs = [f"tse_{1000 + k}.tw" for k in range(300)]
    hub.request(chs)
    assert hub.tick() == 80 and hub.tick() == 80 and hub.tick() == 0          # 每 6 秒最多 2 個請求
    assert len(calls) == 2 and all(len(c) <= 80 for c in calls)
    clk.t += 6.1
    assert hub.tick(prefer=["tse_1299.tw"]) == 80 and calls[-1][0] == "tse_1299.tw"   # 頁面要的先拿
    clk.t += 6.1
    hub.tick()
    clk.t += 1
    df = hub.get(chs)
    assert len(df) == 300 and df["age"].min() >= 0 and "ticker" in df
    ages = df.set_index("ticker")["age"]
    assert ages[QH.code_of(hub.due()[0])] == ages.max()                          # 最久沒更新的先要
    h = hub.health()
    assert h["per_min"] == 4 and h["cached"] == 300 and h["wanted"] == 300 and h["blocked_for"] == 0
    small = QH.QuoteHub(lambda c: _rows(c), clock=clk)
    small.request(["tse_2330.tw", "tse_2317.tw"])
    small.tick()
    clk.t += 4
    assert small.due() == []                                                     # 5 秒內更新過 → 不用再要
    clk.t += 1.5
    assert len(small.due()) == 2


def test_backoff_keeps_cache_and_idle_stops():
    clk = Clock()
    state = {"fail": False}

    def fetch(chs):
        if state["fail"]:
            raise RuntimeError("403 Forbidden")
        return _rows(chs)
    hub = QH.QuoteHub(fetch, clock=clk)
    hub.request(["tse_2330.tw"])
    hub.tick()
    state["fail"] = True
    clk.t += 10
    assert hub.tick() == 0 and 19 < hub.health()["blocked_for"] <= 20 and "403" in hub.health()["last_err"]
    assert hub.tick() == 0                                                        # 退避期間不打證交所
    clk.t += 21
    hub.tick()
    assert 39 < hub.health()["blocked_for"] <= 40                                 # 20 → 40 秒
    df = hub.get(["tse_2330.tw"])
    assert len(df) == 1 and df["age"].iloc[0] > 30                                # 沿用快取（標示幾秒前）
    state["fail"] = False
    clk.t += 41
    assert hub.tick() == 1 and hub.health()["blocked_for"] == 0 and hub.fail_n == 0
    clk.t += 200                                                                  # 3 分鐘沒人要 → 不再更新
    assert hub.due() == [] and hub.health()["wanted"] == 0
    idle = QH.QuoteHub(lambda c: _rows(c), clock=clk, live_fn=lambda: False)
    idle.request(["tse_2330.tw"])
    idle.tick()
    clk.t += 60
    assert idle.due() == []                                                       # 盤後 2 分鐘才更新一次


def test_tracks_and_merge_track():
    clk = Clock()
    seq = iter([("10:30:00", 100.0), ("10:30:05", 101.0), ("10:30:05", 101.0), ("10:31:00", 102.0)])

    def fetch(chs):
        tm, px = next(seq)
        return _rows(chs, px, tm)
    hub = QH.QuoteHub(fetch, clock=clk, max_req=10)
    hub.request(["tse_2330.tw"])
    for _ in range(4):
        hub.tick()
        clk.t += 6
    pts = hub.track("tse_2330.tw")
    assert [p[0] for p in pts] == ["10:30:00", "10:30:05", "10:31:00"]           # 同一個時間不重複記
    t = pd.DatetimeIndex(pd.date_range("2026-12-04 09:00", periods=46, freq="2min"))      # Yahoo 到 10:30（延遲）
    d = {"t": t, "v": np.linspace(95, 99, 46), "vol": np.zeros(46), "prev": 98.0, "last": 99.0, "high": 99.0, "low": 95.0, "open": 95.0,
         "date": pd.Timestamp("2026-12-04").date(), "time": t[-1], "start": t[0], "end": pd.Timestamp("2026-12-04 13:30")}
    late = [("10:45:00", 103.0, 1, "20261204"), ("10:45:10", 103.5, 1, "20261204"), ("11:50:55", 104.0, 1, "20261204"),
            ("09:10:00", 90.0, 1, "20261204"), ("11:00:00", 1.0, 1, "20261203")]
    m = QH.merge_track(d, late)
    assert m["t"][-1] == pd.Timestamp("2026-12-04 11:50:55") and m["last"] == 104.0 and m["high"] == 104.0 and m["live_point"]
    assert len(m["t"]) == 46 + 2                                                  # 10:45:10 和 10:45:00 相隔不到 30 秒 → 合併；別天、舊的不接
    assert QH.merge_track(None, late) is None and QH.merge_track(d, []) is d


def test_fill_and_status_text():
    clk = Clock()
    sleeps = []

    def sl(x):
        sleeps.append(x)
        clk.t += x
    hub = QH.QuoteHub(lambda c: _rows(c), clock=clk, batch=2)
    hub.fill(["tse_1.tw", "tse_2.tw", "tse_3.tw", "tse_4.tw", "tse_5.tw"], wait=3.0, sleep=sl)
    assert len(hub.get(["tse_1.tw", "tse_2.tw", "tse_3.tw", "tse_4.tw"])) == 4 and sum(sleeps) <= 3.5
    assert QH.status_text({"ok_age": 3.0, "blocked_for": 0}, True) == ("green", "即時報價 3 秒前")
    assert QH.status_text({"ok_age": 50.0, "blocked_for": 0}, True)[0] == "amber"
    lv, tx = QH.status_text({"ok_age": 40.0, "blocked_for": 30}, True)
    assert lv == "red" and "擋住" in tx and "40 秒前" in tx
    assert QH.status_text({}, False) == ("green", "") and QH.code_of("otc_6488.tw") == "6488" and QH.code_of("tse_t00.tw") == "t00"


def test_get_batch_raises_on_empty_and_fugle_parse(monkeypatch):
    class R:
        def __init__(self, js, code=200):
            self.js, self.status_code = js, code

        def raise_for_status(self):
            if self.status_code >= 400:
                import requests
                raise requests.HTTPError(str(self.status_code))

        def json(self):
            return self.js
    q = Q.Quotes()
    q._warm = 1e18
    monkeypatch.setattr(q.s, "get", lambda *a, **k: R({"msgArray": [], "rtmessage": "Empty Query."}))
    try:
        q.get_batch(["tse_2330.tw"])
        raise AssertionError("should raise")
    except RuntimeError as e:
        assert "Empty Query" in str(e)
    monkeypatch.setattr(q.s, "get", lambda *a, **k: R({"msgArray": [{"c": "2330", "z": "1500.0", "y": "1490.0", "t": "11:51:05", "d": "20261204"}]}))
    df = q.get_batch(["tse_2330.tw"])
    assert df["price"].iloc[0] == 1500.0 and df["time"].iloc[0] == "11:51:05"

    class S:
        def get(self, url, headers=None, timeout=None):
            assert headers["X-API-KEY"] == "k" and url.endswith("/intraday/quote/2330")
            return R({"name": "台積電", "lastPrice": 1500.0, "previousClose": 1490.0, "openPrice": 1495, "highPrice": 1505, "lowPrice": 1488,
                      "total": {"tradeVolume": 12345}, "lastUpdated": 1796363465000000,
                      "lastTrade": {"price": 1500.0, "time": 1796363465000000, "serial": 1},             # v3.49.6 樣本補上官方欄位（lastPrice 含試撮，不再當成交價）
                       "bids": [{"price": 1499.5}], "asks": [{"price": 1500.0}]})
    f = Q.fugle_quotes(["2330"], "k", session=S())
    assert f["src"].iloc[0] == "fugle" and abs(f["chg"].iloc[0] - (1500 / 1490 - 1)) < 1e-12 and len(f["time"].iloc[0]) == 8
    bq = IDY.best_quote(f.iloc[0].to_dict(), None, 1490.0, 0.0, "2026-12-03", today="2026-12-04 "+f.iloc[0]["time"])
    assert bq["src_zh"] == "富果即時" and bq["newer_than_close"] and not bq["live"]  # 13:51 已收盤
    _e = lambda s: __import__("pandas").Timestamp(f"2026-12-04 {s}", tz="Asia/Taipei").timestamp()      # noqa: E731  v3.49.6：時間要給在四個時刻欄位
    q2 = dict(f.iloc[0], time="10:31:05", trade_ts=_e("10:31:05"), vendor_ts=_e("10:31:20"), age=5.0)
    assert IDY.best_quote(q2, None, 1490., 0., "2026-12-03", today="2026-12-04 10:31:30")["live"]


def test_app_wiring_v329():
    for s in ("def quote_hub", "hub.start()", "hub.fill(list(chs), wait=2.5)", 'secret("FUGLE_API_KEY")', "merge_track(out[t], hub.track(",
              "status_text(quote_hub().health(), True)", "@st.fragment(run_every=15 if auto else None)", "盤中每 15 秒自動更新",
              "全 App 共用、保守限流"):
        assert s in APP, s
    assert "@st.cache_data(ttl=15, show_spinner=False)\ndef live_quotes" not in APP
    doc = (ROOT / "docs" / "v3.29_notes.md").read_text(encoding="utf-8")
    for s in ("5 秒", "3 個", "20 分鐘", "QuoteHub", "FUGLE_API_KEY", "模型不變"):
        assert s in doc, s
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
