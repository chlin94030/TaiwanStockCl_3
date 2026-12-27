"""v3.38：台指期（期交所 MIS）、列法一致、美股權值股 × 台股個股連動。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import flash as FL
from kosto import sync as SY
from kosto import taifex as TF
from kosto import ui
from kosto import uslink as UL

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 台指期
def test_session_and_market_type():
    t = lambda s: pd.Timestamp(s)                                      # noqa: E731
    assert TF.session(t("2026-12-10 09:00")) == "day" and TF.market_type(t("2026-12-10 09:00")) == "0"
    assert TF.session(t("2026-12-10 20:00")) == "night" and TF.market_type(t("2026-12-10 20:00")) == "1"
    assert TF.session(t("2026-12-11 02:00")) == "night"                                       # 週四夜盤跨到週五凌晨
    assert TF.session(t("2026-12-10 14:10")) == "closed" and TF.market_type(t("2026-12-10 14:10")) == "0"
    assert TF.session(t("2026-12-10 07:00")) == "closed" and TF.market_type(t("2026-12-10 07:00")) == "1"
    assert TF.session(t("2026-12-12 02:00")) == "night" and TF.session(t("2026-12-13 10:00")) == "closed"   # 週五夜盤到週六 05:00


def test_pick_front_skips_spreads_and_uses_volume():
    rows = [{"DispCName": "臺指期12/01", "CLastPrice": "5", "CRefPrice": "5", "CTotalVolume": "99999"},
            {"DispCName": "臺指期01", "CLastPrice": "23000", "CRefPrice": "22900", "CTotalVolume": "300"},
            {"DispCName": "臺指期12", "CLastPrice": "23035", "CRefPrice": "22950", "CTotalVolume": "45,678", "CDiff": "85", "SymbolID": "TXFL6-F"},
            {"DispCName": "臺指期03", "CLastPrice": "-", "CRefPrice": "22900", "CTotalVolume": "1"}]
    q = TF.pick_front(rows)
    assert q["DispCName"] == "臺指期12"
    x = TF.parse_quote(q, "1", pd.Timestamp("2026-12-10 00:15"))
    assert x["last"] == 23035 and x["diff"] == 85 and abs(x["chg"] - 85 / 22950) < 1e-12 and x["session"] == "夜盤" and x["sid"] == "TXFL6-F"
    assert TF.pick_front([]) is None


class _Resp:
    def __init__(self, js):
        self._js = js

    def raise_for_status(self):
        return None

    def json(self):
        return self._js


class _Sess:
    def __init__(self, quote_js, chart_js=None, fail=False):
        self.q, self.c, self.fail, self.calls = quote_js, chart_js, fail, []

    def post(self, url, json=None, headers=None, timeout=None):
        self.calls.append((url, json))
        if self.fail:
            raise ConnectionError("down")
        return _Resp(self.q if url.endswith("getQuoteList") else self.c)


def test_quote_records_and_falls_back(monkeypatch):
    TF._HIST.clear()
    js = {"RtData": {"QuoteList": [{"DispCName": "臺指期12", "CLastPrice": "23035", "CRefPrice": "22950", "CTotalVolume": "10"}]}}
    now = pd.Timestamp("2026-12-10 21:00")
    s = _Sess(js)
    q = TF.quote(now, session_=s)
    assert q["last"] == 23035 and q["stale"] == 0 and s.calls[0][1]["MarketType"] == "1" and s.calls[0][1]["CID"] == "TXF"
    q2 = TF.quote(now, session_=_Sess(js, fail=True))                    # 連不到 → 上一筆（標 stale）
    assert q2["last"] == 23035 and q2["stale"] is not None
    assert len(TF.accumulated()) == 1


def test_parse_chart_formats_and_midnight():
    now = pd.Timestamp("2026-12-11 00:20")
    js = {"RtData": {"Datas": [{"DateTime": "20261210235800", "Close": "23000"}, {"DateTime": "20261210235900", "Close": 23010},
                               {"DateTime": "20261211000000", "Close": 23020}, {"DateTime": "bad", "Close": 1}]}}
    s = TF.parse_chart(js, now)
    assert len(s) == 3 and s.iloc[-1] == 23020 and s.index[0] == pd.Timestamp("2026-12-10 23:58")
    js2 = {"x": [{"T": "235800", "C": 1}, {"T": "235900", "C": 2}, {"T": "001500", "C": 3}]}           # 只有時分秒 → 夜盤跨午夜
    s2 = TF.parse_chart(js2, now)
    assert list(s2.values) == [1, 2, 3] and s2.index[0] == pd.Timestamp("2026-12-10 23:58")
    assert TF.parse_chart({"nothing": 1}, now).empty


def test_sync_routes_taifex(monkeypatch):
    monkeypatch.setattr(TF, "sync_data", lambda now=None: {"s": pd.Series([1.0, 2.0], index=pd.date_range("2026-12-10", periods=2, freq="min")),
                                                           "prev": 1.0, "price": 2.0, "time": pd.Timestamp("2026-12-10 00:01"), "acc": True})
    d = SY.fetch("TAIFEX:TX")
    assert d["price"] == 2.0 and d["acc"]
    assert any(k == "TX" for k, *_ in SY.INDEX)


# ------------------------------------------------------------------ 列法一致
def test_quote_formats():
    assert SY.quote_txt(23035, 85 / 22950) == "23,035 ▲85 (0.37%)"
    assert SY.quote_txt(157.2, -0.0371).startswith("157.20 ▼6.06") and SY.quote_txt(float("nan"), 0.1) == "–"
    assert SY.quote_txt(101.21, 0.0041) == "101.21 ▲0.41 (0.41%)"
    h = ui.quote(26861, 0.006, digits=0)
    assert "26,861" in h and "▲" in h and "160" in h and "0.60%" in h
    assert "%" in ui.quote(float("nan"), 0.01)
    a = {"last": 21060.0, "move": -0.0119, "day": -0.0093, "kind": "index"}
    assert FL.fmt_move(a) == "-1.19%" and FL.move_pts(a).startswith("−25") and "(-0.93%)" in FL.fmt_day(a)
    assert FL.fmt_day({"day": 12.0, "kind": "yield", "last": 4.3}) == "+12bp" and FL.move_pts({"move": 3, "kind": "yield"}) == ""


# ------------------------------------------------------------------ 權值股 × 台股個股
def _toy_bundle(n_days=900, n=60, seed=11):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2022-06-01", periods=n_days)
    keys = ["SOX", "IXIC", "GSPC", "NVDA", "AAPL"]
    ret = rng.normal(0, 0.015, (n_days, len(keys)))
    W = np.cumprod(1 + ret, axis=0) * 100
    gap = np.zeros((n_days, n))
    noise = rng.normal(0, 0.01, (n_days, n))
    r_prev = np.vstack([np.full(len(keys), np.nan), ret[1:]])          # WORLD[t]/WORLD[t-1]−1＝ret[t]
    for j in range(n):
        k = 3 if j < 20 else 4 if j < 30 else 0                         # 前 20 檔跟輝達、10 檔跟蘋果、其他跟費半
        gap[:, j] = 0.5 * np.nan_to_num(r_prev[:, k]) + noise[:, j]
    oc = rng.normal(0, 0.01, (n_days, n))
    R = (1 + gap) * (1 + oc) - 1
    a = {"R": R.astype(np.float32), "OC": oc.astype(np.float32), "WORLD": W.astype(np.float32),
         "MCAP": np.tile(np.linspace(1e12, 1e9, n), (3, 1)).astype(np.float32)}
    return SimpleNamespace(a=a, days=days, tickers=[f"{2000 + i}" for i in range(n)], meta={"world_keys": keys}, sig_pos=[0, n_days // 2, n_days - 1],
                           sig_dates=days[[0, n_days // 2, n_days - 1]])


def test_uslink_study_finds_true_drivers_and_choice_rule():
    B = _toy_bundle()
    r = UL.study(B, top=60)
    assert r["ok"] and r["n_test"] > 40 and set(r["keys"]) == {"SOX", "IXIC", "GSPC", "NVDA", "AAPL"}
    lk = r["links"].set_index("ticker")
    assert (lk.loc[[f"{2000 + i}" for i in range(20)], "driver"] == "NVDA").mean() > 0.9
    assert (lk.loc[[f"{2000 + i}" for i in range(20, 30)], "driver"] == "AAPL").mean() > 0.9
    ev = r["eval"].set_index("model")
    assert ev.loc["M2", "r2_gap"] > ev.loc["M0", "r2_gap"] + 0.01 and r["chosen"] in ("M2", "M3")
    assert abs(ev.loc["M2", "r2_oc"]) < 0.05                           # 開盤→收盤和美股無關
    assert "開盤就反映完" in UL.verdict(r["eval"], r["chosen"])
    eg = UL.expected_gap(r["links"], {"SOX": 0.0, "NVDA": 0.04, "AAPL": 0.0, "IXIC": 0.0, "GSPC": 0.0}, "M2").set_index("ticker")
    assert eg.loc["2000", "exp_gap"] > 0.01 and abs(eg.loc["2025", "exp_gap"]) < 0.005 and eg.loc["2000", "via"] == "輝達"
    ht = UL.heavy_table(r["links"], "NVDA", 3)
    assert len(ht) == 3 and set(ht["driver"]) == {"NVDA"}


def test_choose_rule_and_live_move():
    ev = pd.DataFrame({"model": ["M0", "M1", "M2", "M3"], "r2_gap": [0.10, 0.105, 0.13, 0.135]})
    assert UL.choose(ev) == "M2"                                         # M1 沒多 0.01、M2 多 0.03、M3 只多 0.005
    assert UL.choose(pd.DataFrame({"model": ["M0", "M1", "M2", "M3"], "r2_gap": [0.1, 0.1, 0.1, 0.1]})) == "M0"
    assert abs(UL.live_move(0.02, 0.01) - 0.0302) < 1e-12 and abs(UL.live_move(0.02, float("nan")) - 0.02) < 1e-12
    assert UL.study(SimpleNamespace(a={"R": np.zeros((5, 2))}, days=pd.bdate_range("2024-01-01", periods=5), tickers=["a", "b"],
                                    meta={}))["ok"] is False


# ------------------------------------------------------------------ App 接線
def test_app_wiring_v338():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    for s in ("def tx_quote", "def tx_item", "def heavy_section", "def us_heavy_tab", "def heavy_universe", 'safe_block("美股權值股 × 台股個股", heavy_section',
              '"heavy": "權值股"', "FL.move_pts(v, dg)", "SY.quote_txt(tq['last'], tq['chg'], 0)"):
        assert s in src, s
    assert "ui.chg(snap[k]['chg'])}" not in src                          # 頁首不再只有幅度
    assert (ROOT / "docs" / "v3.38_protocol.md").exists() and '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
