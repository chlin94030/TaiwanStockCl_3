"""v3.35：台美同步走勢、跌深反彈績優股、驗證現況、系統穩定（netsafe）、導覽整理。"""
import datetime as dt
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import netsafe as NS
from kosto import qrebound as QR
from kosto import sync as SY
from kosto import vstatus as VS

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ netsafe
class _Resp:
    def __init__(self, code, js=None):
        self.status_code, self._js = code, js

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self):
        return self._js


class _Sess:
    def __init__(self, plan):
        self.plan, self.calls = plan, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(url)
        k = url.split("/")[2]
        r = self.plan[k].pop(0) if self.plan.get(k) else _Resp(503)
        if isinstance(r, Exception):
            raise r
        return r


def test_get_json_retries_and_switches_host():
    NS._breaker.clear()
    s = _Sess({"a.test": [_Resp(503), _Resp(503)], "b.test": [_Resp(200, {"ok": 1})]})
    js = NS.get_json("x", hosts=["https://a.test/", "https://b.test/"], session=s, sleep=lambda *_: None, source="yahoo")
    assert js == {"ok": 1} and s.calls[:2] == ["https://a.test/x", "https://a.test/x"] and s.calls[-1] == "https://b.test/x"


def test_breaker_opens_after_three_failures_and_skips_host():
    NS._breaker.clear()
    s = _Sess({"a.test": [ConnectionError("x")] * 3, "b.test": [_Resp(200, {"v": 1})] * 3})
    NS.get_json("y", hosts=["https://a.test/", "https://b.test/"], session=s, sleep=lambda *_: None, tries=3)
    assert NS.breaker_open("https://a.test/y")
    n = len(s.calls)
    NS.get_json("y", hosts=["https://a.test/", "https://b.test/"], session=s, sleep=lambda *_: None)
    assert s.calls[n:] == ["https://b.test/y"]                       # 斷路中的主機被跳過


def test_last_good_and_health():
    NS.remember("k", {"a": 1}, now=100)
    assert NS.recall("k", 60, now=150) == ({"a": 1}, 50) and NS.recall("k", 30, now=150) == (None, None)
    NS.record("twse", False, 10, "boom", now=1000)
    h = {x["source"]: x for x in NS.health(now=1000)}
    assert h["twse"]["state"] in ("bad", "warn") and "boom" in h["twse"]["err"]


def test_is_control_lets_streamlit_rerun_through():
    class RerunException(Exception):
        pass
    assert NS.is_control(RerunException()) and not NS.is_control(ValueError())


# ------------------------------------------------------------------ 台美同步
def _payload(ts, closes, prev=100.0):
    return {"chart": {"result": [{"meta": {"regularMarketPreviousClose": prev}, "timestamp": ts,
                                  "indicators": {"quote": [{"close": closes}]}}]}}


def test_sessions_winter_times_and_overlap():
    start, end = pd.Timestamp("2026-12-07 11:00"), pd.Timestamp("2026-12-08 11:00")
    ss = SY.sessions(start, end)
    us = [o for o in ss if o["kind"] == "us"]
    assert any(o["a"] == pd.Timestamp("2026-12-07 22:30") and o["b"] == pd.Timestamp("2026-12-08 05:00") for o in us)   # 冬令正規盤
    on = [o for o in ss if o["kind"] == "on"]
    assert any(o["a"] == pd.Timestamp("2026-12-08 10:00") for o in on)                                             # 夜盤台北 10:00 起
    ov = SY.overlap(start, end)
    assert (pd.Timestamp("2026-12-08 10:00"), pd.Timestamp("2026-12-08 11:00")) in ov or any(a == pd.Timestamp("2026-12-08 10:00") for a, _ in ov)


def test_sessions_summer_shift():
    ss = SY.sessions(pd.Timestamp("2026-07-07 00:00"), pd.Timestamp("2026-07-08 12:00"))
    assert any(o["kind"] == "us" and o["a"] == pd.Timestamp("2026-07-07 21:30") for o in ss)                       # 夏令早一小時


def test_frame_gaps_and_changes():
    t0 = int(pd.Timestamp("2026-12-08 01:00", tz="Asia/Taipei").timestamp())
    ts = [t0 + 300 * i for i in range(10)] + [t0 + 3600 * 8 + 300 * i for i in range(5)]      # 中間休市 8 小時
    d = SY.parse(_payload(ts, [100 + i for i in range(15)], prev=98))
    f = SY.frame(d, pd.Timestamp("2026-12-08 00:30"), pd.Timestamp("2026-12-08 11:00"))
    assert f["pct"].isna().sum() == 1                                                         # 休市斷開一次
    assert abs(f["chg"] - (114 / 100 - 1)) < 1e-9 and abs(f["day"] - (114 / 98 - 1)) < 1e-9


def test_table_and_lead_note():
    start, end = pd.Timestamp("2026-12-07 11:00"), pd.Timestamp("2026-12-08 11:00")
    idx = pd.date_range(start - pd.Timedelta(hours=1), end, freq="5min")
    mk = lambda slope: {"s": pd.Series(100 * (1 + slope * np.arange(len(idx)) / len(idx)), index=idx), "prev": 100.0}  # noqa: E731
    data = {"^TWII": mk(-0.01), "NQ=F": mk(-0.02)}
    rows = SY.table(data, [x for x in SY.INDEX if x[0] in ("TWII", "NQ")], start, end)
    assert rows[0]["ok"] and rows[1]["us_seg"] < 0 and rows[0]["tw_seg"] < 0
    assert "方向一致" in SY.lead_note(rows)


def test_yahoo_sym_and_adr_guard():
    assert SY.yahoo_sym("2330") == "2330.TW" and SY.yahoo_sym("6488", "TPEX") == "6488.TWO" and SY.yahoo_sym("nvda") == "NVDA"
    assert SY.adr_ok(0.2) and not SY.adr_ok(3.7) and not SY.adr_ok(float("nan"))


def test_figure_builds():
    start, end = pd.Timestamp("2026-12-07 11:00"), pd.Timestamp("2026-12-08 11:00")
    idx = pd.date_range(start, end, freq="5min")
    data = {"^TWII": {"s": pd.Series(np.linspace(100, 101, len(idx)), index=idx), "prev": 100.0}}
    fig = SY.figure(data, SY.INDEX[:2], start, end)
    assert len(fig.data) == 1 and "暫時沒有資料" in fig.layout.annotations[1].text


# ------------------------------------------------------------------ 跌深反彈績優股
def _toy(n_days=200, n=40, seed=3):
    rng = np.random.default_rng(seed)
    R = rng.normal(0, 0.01, (n_days, n)).astype(np.float32)
    R[-20:, :8] -= 0.012                                   # 前 8 檔最近跌深
    R[-3:, :4] += 0.03                                     # 其中 4 檔開始反彈
    pos = np.arange(60, n_days, 5)
    S = len(pos)
    factors = ["f_roe", "f_eps_yoy", "f_rev_yoy3", "t_mom20"]
    U = np.zeros((S, n, 4), np.uint16)
    U[:, :, :3] = 50000
    U[:, :2, :3] = 60000
    U[:, 6:8, :3] = 5000                                   # 第 6、7 檔不是績優
    FWD = rng.normal(0.002, 0.03, (3, S, n)).astype(np.float32)
    days = pd.bdate_range("2026-01-01", periods=n_days)
    a = {"R": R, "U": U, "FWD": FWD, "MCAP": np.tile(np.linspace(2e11, 1e9, n), (S, 1)).astype(np.float32),
         "TRADE": np.ones((S, n), bool), "RSI14": np.full((S, n), 40, np.float32), "RANKS": np.ones((5, S, n), np.int16)}
    return SimpleNamespace(a=a, days=days, sig_dates=days[pos], sig_pos=pos, factors=factors, tickers=[f"{1000 + i}" for i in range(n)],
                           meta={"names": [f"股{i}" for i in range(n)], "sectors": ["電子"] * n})


def test_rebound_screen_latest_and_funnel():
    B = _toy()
    fn = QR.counts(B)
    assert fn["universe"] == 40 and fn["drop"] >= fn["drop_q"] >= fn["drop_q_b"]
    L = QR.latest(B, need_bounce=False)
    assert all(x["j"] not in (6, 7) for x in L)                      # 不是績優的被排除
    assert all(x["dd60"] <= -0.15 or x["ret20"] <= -0.10 for x in L)
    Lb = QR.latest(B, need_bounce=True)
    assert all(x["bounce"] >= 0.03 for x in Lb) and len(Lb) <= len(L)


def test_rebound_backtest_and_verdict():
    bt = QR.backtest(_toy())
    for v, _ in QR.VARIANTS:
        assert set(bt[v]) >= {"5 日", "20 日", "60 日"}
    assert bt["verdict"][0] in ("pass", "fail", "wait")
    assert QR.verdict({"drop_q_b": {"20 日": {"mean": 0.01, "hit": 0.6, "dates": 40}}})[0] == "pass"
    assert QR.verdict({"drop_q_b": {"20 日": {"mean": 0.01, "hit": 0.6, "dates": 10}}})[0] == "wait"
    assert QR.verdict({"drop_q_b": {"20 日": {"mean": -0.01, "hit": 0.6, "dates": 40}}})[0] == "fail"


# ------------------------------------------------------------------ 驗證現況
def test_vstatus_lamps():
    fwd = pd.DataFrame({"筆數": [30], "已到期": [20], "平均報酬": [0.02], "0050同期": [0.01], "平均超額": [0.01], "勝過0050比例": [0.6]}, index=["mid"])
    wins = {"中線模型": {"1y": {"ret": 0.3}, "1m": {"ret": 0.01}, "3m": {"ret": 0.05}}, "0050": {"1y": {"ret": 0.2}, "1m": {"ret": 0.0}, "3m": {"ret": 0.02}}}
    ok = VS.status("2026-12-07", "2026-12-07", fwd, wins, {"樣本外年化_平均": 0.2, "0050樣本外": 0.15}, "2026-10-23", 32)
    assert ok["lamp"] == "amber" and ok["model_evidence"]=="insufficient" and any("前瞻紀錄" in x for x in ok["lines"]) and any("滿 120 天" in x for x in ok["lines"])
    late = VS.status("2026-12-03", "2026-12-07", fwd, wins)
    assert late["lamp"] == "amber" and late["research"]["behind"] == 2
    stop = VS.status("2026-10-23", "2026-12-07")
    assert stop["lamp"] == "red" and "停了" in stop["title"]
    lose = VS.status("2026-12-07", "2026-12-07", fwd.assign(平均超額=[-0.02]), wins)
    assert lose["lamp"] == "amber"
    settled=VS.status("2026-12-07","2026-12-07",fwd.assign(已到期平均超額=[.01]),wins,fwd_days=120)
    assert settled["lamp"]=="green"


# ------------------------------------------------------------------ App 結構
def test_app_nav_and_guards():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for s in ('url_path="sync"', 'url_path="rebound"', 'url_path="health"', '"🎯 選股": [', "def guarded(fn)", "def safe_block(",
              "st.Page(guarded(page_home)", "safe_block(\"台美同步走勢\", sync_section, True)", "def cockpit()", "vstatus_card(", "SY.adr_ok(prem)",
              'NS.record("github"'):
        assert s in app, s
    top = app[app.index("pages = {") : app.index("_nav = st.navigation")]
    assert top.count("st.Page(") >= 19 and top.count('": [') == 5                           # 19 頁（v3.44 起 21 頁：綜合評分、線型選股）、2＋4 區
    for f in ("kosto/flash.py", "kosto/intraday.py", "kosto/overnight.py", "kosto/morning.py"):
        assert "NS.yahoo_chart(" in (ROOT / f).read_text(encoding="utf-8"), f
    assert (ROOT / "docs" / "v3.35_notes.md").exists() and (ROOT / "docs" / "v3.35_protocol.md").exists()
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
