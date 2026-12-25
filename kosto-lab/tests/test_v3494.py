"""v3.49.4：即時報價來源重整（實機：證交所從 09:01 起被擋，09:50 仍用 2,917 秒前的報價）。全部是新測試；舊測試只改版本號。
本環境連不到證交所、Yahoo、富果，以下全部用模擬回應；實際格式與延遲要在部署環境用「系統狀態 → 即時報價來源」確認。"""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from kosto import feeds as FD
from kosto import intraday as IDY
from kosto import quotehub as QH
from kosto import quotes as Q

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TZ = "Asia/Taipei"


class Clock:
    def __init__(self, t):
        self.t = float(t)

    def __call__(self):
        return self.t


def ep(s: str) -> float:
    return float(pd.Timestamp(s).tz_localize(TZ).timestamp())


def mis_rows(chs, tm="09:01:00", day="20261221", px=1000.0):
    return pd.DataFrame([{"ticker": QH.code_of(c), "price": px, "src": "trade", "prev": 990.0, "time": tm, "date": day, "volume": 1.0}
                         for c in chs])


class R:
    def __init__(self, js=None, code=200, ct="application/json", text=""):
        self.js, self.status_code, self.headers, self.text = js, code, {"Content-Type": ct}, text

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))

    def json(self):
        if self.js is None:
            raise ValueError("not json")
        return self.js


# ---------------------------------------------------------------- 1. 錯誤分類
def test_check_response_and_classify():
    with pytest.raises(FD.FeedError) as e:
        FD.check_response(R(code=403), "證交所")
    assert e.value.kind == "blocked" and e.value.status == 403
    with pytest.raises(FD.FeedError) as e:
        FD.check_response(R(code=200, ct="text/html; charset=utf-8", text="<html>請稍後再試</html>"), "證交所")
    assert e.value.kind == "blocked" and "HTML" in str(e.value)
    FD.check_response(R({"msgArray": []}), "x")                                       # 正常 JSON 不丟例外
    assert FD.classify(requests.Timeout("t")) == "network" and FD.classify(ValueError("x")) == "parse"
    assert FD.classify(RuntimeError("403 Forbidden")) == "blocked"


def test_mis_get_batch_reports_block(monkeypatch):
    q = Q.Quotes()
    q._warm = 1e18
    monkeypatch.setattr(q.s, "get", lambda *a, **k: R(code=200, ct="text/html", text="<html>blocked</html>"))
    with pytest.raises(FD.FeedError) as e:
        q.get_batch(["tse_2330.tw"])
    assert e.value.kind == "blocked"
    q._warm = 1e18
    monkeypatch.setattr(q.s, "get", lambda *a, **k: R({"msgArray": [], "rtmessage": "Empty Query."}))
    with pytest.raises(RuntimeError, match="Empty Query"):                            # 舊行為（RuntimeError）照舊
        q.get_batch(["tse_2330.tw"])


# ---------------------------------------------------------------- 2. 備援來源的解析（寬鬆、fail-closed）
def test_parse_yahoo_tw_tolerant_and_fail_closed():
    js = {"meta": {}, "data": [
        {"symbol": "2330.TW", "symbolName": "台積電", "price": {"raw": 1505.0, "fmt": "1,505.00"}, "regularMarketPreviousClose": "1,490",
         "regularMarketTime": "2026-12-21T01:49:55Z", "regularMarketDayHigh": 1510, "regularMarketDayLow": 1488, "volume": 12345},
        {"symbol": "6488.TWO", "regularMarketPrice": 520.0, "previousClose": 515.0, "regularMarketTime": ep("2026-12-21 09:49:50") * 1000},
        {"symbol": "2317.TW", "price": 210.0},                                       # 沒有時間戳 → 丟掉
        {"symbol": "^TWII", "regularMarketPrice": 23001.5, "regularMarketPreviousClose": 22900, "regularMarketTime": "2026-12-21 09:49:58"}]}
    df = FD.parse_yahoo_tw(js).set_index("ticker")
    assert set(df.index) == {"2330", "6488", "t00"}
    assert df.loc["2330", "price"] == 1505.0 and df.loc["2330", "prev"] == 1490.0 and df.loc["2330", "time"] == "09:49:55"
    assert df.loc["6488", "time"] == "09:49:50" and df.loc["t00", "date"] == "20261221"
    assert abs(df.loc["2330", "chg"] - (1505 / 1490 - 1)) < 1e-12 and df.loc["2330", "src"] == "yahoo_tw"
    nested = [{"x": {"list": [{"symbol": "2330.TW", "regularMarketPrice": 1, "regularMarketTime": 1797000000}]}}]
    assert len(FD.parse_yahoo_tw(nested)) == 1
    assert FD.ychan("tse_2330.tw") == "2330.TW" and FD.ychan("otc_6488.tw") == "6488.TWO" and FD.ychan("tse_t00.tw") == "^TWII"
    assert FD.to_epoch(1796363465000000) == pytest.approx(1796363465.0) and FD.to_epoch("") is None


def test_yahoo_tw_quotes_http(monkeypatch):
    class S:
        def __init__(self, r):
            self.r = r

        def get(self, url, params=None, headers=None, timeout=None):
            assert "StockServices.stockList" in url and "symbols=2330.TW,6488.TWO" in url and headers["Referer"].startswith("https://tw.stock")
            return self.r
    ok = R({"data": [{"symbol": "2330.TW", "regularMarketPrice": 1500, "regularMarketTime": 1797000000}]})
    assert FD.yahoo_tw_quotes(["tse_2330.tw", "otc_6488.tw"], session=S(ok))["price"].iloc[0] == 1500
    with pytest.raises(FD.FeedError) as e:
        FD.yahoo_tw_quotes(["tse_2330.tw", "otc_6488.tw"], session=S(R({"data": [{"symbol": "2330.TW", "price": 1}]})))
    assert e.value.kind == "empty"                                                    # 有價格沒時間 → 不用
    with pytest.raises(FD.FeedError):
        FD.yahoo_tw_quotes(["tse_2330.tw", "otc_6488.tw"], session=S(R(code=429)))


def test_yahoo_chart_quotes_uses_source_time():
    t0 = int(ep("2026-12-21 09:00:00"))
    ts = [t0 + 60 * i for i in range(31)]                                             # 09:00～09:30（延遲 20 分鐘的分時）
    pay = {"chart": {"result": [{"meta": {"regularMarketPrice": 1501.0, "chartPreviousClose": 1490.0, "regularMarketTime": ts[-1],
                                          "currentTradingPeriod": {"regular": {"start": t0, "end": t0 + 16200}}},
                                 "timestamp": ts, "indicators": {"quote": [{"close": [1490 + i * 0.4 for i in range(31)],
                                                                            "open": [1490] * 31, "volume": [1] * 31}]}}]}}
    df = FD.yahoo_chart_quotes(["tse_2330.tw", "otc_o00.tw"], chart=lambda s: pay)
    assert list(df["ticker"]) == ["2330"] and df["time"].iloc[0] == "09:30:00" and df["qts"].iloc[0] == ts[-1]


# ---------------------------------------------------------------- 3. 來源限流、退避、延遲
def test_feed_rate_limit_backoff_and_lag():
    clk = Clock(ep("2026-12-21 09:50:00"))
    calls = []

    def fetch(chs):
        calls.append(list(chs))
        if len(calls) == 2:
            raise FD.FeedError("blocked", "HTTP 429", 429)
        return pd.DataFrame([{"ticker": QH.code_of(c), "price": 1.0, "time": "09:30:00", "date": "20261221", "qts": clk.t - 1200}
                             for c in chs])
    f = FD.Feed("yahoo", fetch, batch=2, max_req=1, window=8.0, clock=clk)
    assert len(f.run(["tse_1.tw", "tse_2.tw", "tse_3.tw"])) == 2 and f.run(["tse_1.tw"]) is None   # 每 8 秒 1 次
    clk.t += 9
    assert f.run(["tse_1.tw"]) is None and f.health()["kind"] == "blocked" and 29 < f.health()["blocked_for"] <= 30
    clk.t += 31
    assert f.run(["tse_1.tw"]) is not None and f.fail_n == 0
    assert 1199 <= f.lag() <= 1200 and f.health()["per_min"] == 2 and "blocked" in f.last_err


def test_make_feeds_order_and_key():
    # v3.49.5 依 RC12 Q4 修訂：兩個 Yahoo 自動路徑預設關閉，須明確設定 KOSTO_FEEDS 才啟用（3.49.4 原本預設開啟）
    assert [f.name for f in FD.make_feeds(None)] == []                                # 沒有富果金鑰、也沒有明確啟用 → 沒有備援
    assert [f.name for f in FD.make_feeds("k")] == ["fugle"]
    assert [f.name for f in FD.make_feeds("k", "fugle,yahoo_tw,yahoo")] == ["fugle", "yahoo_tw", "yahoo"]
    assert [f.name for f in FD.make_feeds("k", "yahoo,fugle")] == ["yahoo", "fugle"]
    assert FD.make_feeds("k")[0].snapshot and not FD.make_feeds("k", "fugle,yahoo_tw,yahoo")[2].snapshot


# ---------------------------------------------------------------- 4. 重現實機情境：證交所 09:01 起被擋
def _hub(clk, alts, state):
    def mis(chs):
        if state["blocked"]:
            raise FD.FeedError("blocked", "證交所 HTTP 403", 403)
        state["sizes"].append(len(chs))
        return mis_rows(chs)
    return QH.QuoteHub(mis, clock=clk, alts=alts, live_fn=lambda: True)


def test_incident_replay_fresh_alt_wins_and_status_says_so():
    clk = Clock(ep("2026-12-21 09:01:00"))
    state = {"blocked": False, "sizes": []}

    def ytw(chs):
        return pd.DataFrame([{"ticker": QH.code_of(c), "price": 1010.0, "src": "yahoo_tw", "prev": 990.0, "time": "09:49:58",
                              "date": "20261221", "qts": clk.t - 2} for c in chs])
    alt = FD.Feed("yahoo_tw", ytw, batch=40, max_req=1, window=4.0, clock=clk)
    hub = _hub(clk, [alt], state)
    chs = ["tse_2330.tw", "tse_t00.tw"]
    hub.request(chs)
    assert hub.tick() == 2
    state["blocked"] = True
    clk.t = ep("2026-12-21 09:50:00")
    hub.request(chs)
    hub.tick()                                                                        # 證交所失敗 → 退避
    assert hub.alt_tick() == 2
    df = hub.get(chs).set_index("ticker")
    assert (df["feed"] == "yahoo_tw").all() and df["age"].max() < 5 and df.loc["2330", "price"] == 1010.0
    h = hub.health()
    assert h["best_feed"] == "yahoo_tw" and h["best_age"] < 5 and h["feeds"][0]["name"] == "yahoo_tw"
    lvl, txt = QH.status_text(h, True)
    assert lvl == "green" and "擋住" in txt and "改用Yahoo 奇摩" in txt and "2917" not in txt


def test_incident_replay_delayed_alt_beats_2917s_cache_but_is_labelled():
    clk = Clock(ep("2026-12-21 09:01:00"))
    state = {"blocked": False, "sizes": []}

    def ychart(chs):                                                                  # 延遲 20 分鐘的分時
        return pd.DataFrame([{"ticker": QH.code_of(c), "price": 1004.0, "src": "yahoo", "prev": 990.0, "time": "09:30:00",
                              "date": "20261221", "qts": ep("2026-12-21 09:30:00")} for c in chs])
    alt = FD.Feed("yahoo", ychart, batch=8, max_req=1, window=8.0, clock=clk)
    hub = _hub(clk, [alt], state)
    hub.request(["tse_2330.tw"])
    hub.tick()
    state["blocked"] = True
    clk.t = ep("2026-12-21 09:49:37")                                                 # 證交所快取已是 2,917 秒前
    hub.request(["tse_2330.tw"])
    hub.tick()
    hub.alt_tick()
    r = hub.get(["tse_2330.tw"]).iloc[0]
    # v3.49.5 依 RC12 Q1／p.9 修訂：延遲分 K 沒有成交時間語意，不和證交所的成交時間比大小、不當現價（3.49.4 原本斷言 feed == "yahoo"）
    assert r["feed"] == "twse" and r["age"] > 2900 and not r["delayed_only"]
    assert len(hub.alt_cache["yahoo"]) == 1                                          # 分 K 仍留著給圖表（標 09:30）
    b = IDY.best_quote(r.to_dict(), None, 990.0, 0.0, "2026-12-18", today="2026-12-21 09:49:37")
    assert b["verdict"] == "incident" and np.isnan(b["px"]) and "09:01" in b["label"]  # 收件逾 10 分鐘＝事故：現價留空，另列最後成交時間
    lvl, txt = QH.status_text(hub.health(), True)
    assert lvl == "red" and "現價暫停" in txt


def test_probe_after_block_and_no_alt_when_primary_fresh_or_off_hours():
    clk = Clock(ep("2026-12-21 10:00:00"))
    state = {"blocked": False, "sizes": []}
    used = []
    alt = FD.Feed("yahoo_tw", lambda chs: used.append(chs) or pd.DataFrame(), batch=40, clock=clk)
    hub = _hub(clk, [alt], state)
    chs = [f"tse_{1000 + i}.tw" for i in range(10)]
    hub.request(chs)
    assert hub.tick() == 10 and hub.alt_tick() == 0 and not used                       # 證交所新鮮 → 不打備援
    state["blocked"] = True
    clk.t += 10
    hub.tick()
    state["blocked"] = False
    clk.t += 21
    assert hub.tick() == 1 and state["sizes"][-1] == 1                                 # 退避結束先用 1 檔探測
    clk.t += 7
    assert hub.tick() == 10 and state["sizes"][-1] == 10                              # 通了才恢復整批
    off = QH.QuoteHub(lambda c: mis_rows(c), clock=clk, alts=[alt], live_fn=lambda: False)
    off.request(chs)
    assert off.alt_tick() == 0                                                        # 盤後不用備援


# ---------------------------------------------------------------- 5. 顯示：舊報價不能蓋掉比較新的分時
def _d(last_time="2026-12-21 09:30:00", last=1004.0):
    t = pd.date_range("2026-12-21 09:00", last_time, freq="1min")
    return {"sym": "2330.TW", "t": t, "v": np.linspace(995, last, len(t)), "vol": np.ones(len(t)), "prev": 990.0, "last": last,
            "high": last, "low": 995.0, "open": 995.0, "start": pd.Timestamp("2026-12-21 09:00"), "end": pd.Timestamp("2026-12-21 13:30"),
            "date": pd.Timestamp("2026-12-21").date(), "time": pd.Timestamp(last_time), "tz": TZ, "live_point": False}


def test_merge_live_keeps_newer_yahoo_last():
    q_old = {"price": 999.0, "prev": 990.0, "time": "09:01:00", "date": "20261221", "src": "trade"}
    m = IDY.merge_live(_d(), q_old, now=pd.Timestamp("2026-12-21 09:50:00"))
    assert m["last"] == 1004.0 and m["time"] == pd.Timestamp("2026-12-21 09:30:00")   # 3.49.3 以前會變成 999（09:01 的價）
    q_new = {"price": 1010.0, "prev": 990.0, "time": "09:49:55", "date": "20261221", "src": "trade"}
    m2 = IDY.merge_live(_d(), q_new, now=pd.Timestamp("2026-12-21 09:50:00"))
    assert m2["last"] == 1010.0 and m2["live_point"]


def test_best_quote_drops_cache_older_than_intraday():
    q_old = {"price": 999.0, "prev": 990.0, "time": "09:01:00", "date": "20261221", "src": "trade", "age": 2917.0}
    b = IDY.best_quote(q_old, _d(), 990.0, 0.0, "2026-12-18", today="2026-12-21 09:49:37")
    # v3.49.5 依 RC12 p.9 修訂：只有 09:30 分 K 時「現價留空、圖表標明延遲」，不能把分 K 當現價（3.49.4 原本斷言 px == 1004）
    assert b["src"] == "yahoo" and np.isnan(b["px"]) and b["px_last"] == 1004.0 and b["verdict"] == "blank" and "09:30" in b["label"]
    # v3.49.6 修訂：成交時間必須有來源（累計量推定或逐筆時間），不能拿快照的 time 欄當成交時間；補上四個時刻與雙邊報價
    ep = lambda s: pd.Timestamp(f"2026-12-21 {s}", tz="Asia/Taipei").timestamp()                             # noqa: E731
    q_new = dict(q_old, time="09:49:30", age=7.0, price=1010.0, trade_ts=ep("09:49:25"), vendor_ts=ep("09:49:30"), bid=1009.0, ask=1010.0)
    b2 = IDY.best_quote(q_new, _d(), 990.0, 0.0, "2026-12-18", today="2026-12-21 09:49:37")
    assert b2["src"] == "trade" and b2["px"] == 1010.0 and b2["live"]
    q_nohub = {k: v for k, v in q_old.items() if k != "age"}                          # 舊呼叫方式（沒有 age）照舊
    assert IDY.best_quote(q_nohub, _d(), 990.0, 0.0, "2026-12-18", today="2026-12-21 09:49:37")["src"] == "trade"


# ---------------------------------------------------------------- 6. 接線
def test_app_wiring_v3494():
    for s in ("make_feeds(FUGLE_KEY, secret(\"KOSTO_FEEDS\") or None)", "alts=alts", "def feeds_section", 'safe_block("即時報價來源", feeds_section)',
              "檔報價已超過 10 分鐘", 'secret("FUGLE_API_KEY")', "hub.fill(list(chs), wait=2.5)"):
        assert s in APP, s
    assert "def fugle_live" not in APP                                                # 富果改由 QuoteHub 統一限流
    src = (ROOT / "kosto" / "quotehub.py").read_text(encoding="utf-8")
    assert "n += self.alt_tick()" in src and "STALE_AFTER = 30.0" in src
    assert QH.MAX_REQ == 2 and QH.WINDOW == 6.0 and QH.BACKOFF[:2] == (20, 40)          # 證交所的限流不放寬


def test_version():
    from kosto import __version__
    assert __version__ == "3.50.0"
