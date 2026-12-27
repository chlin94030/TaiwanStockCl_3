"""v3.31 台美即時連動（美股 23 小時交易）＋消息→股價換算＋今日推薦儀表板。"""
import datetime as dt
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from kosto import charts as C
from kosto import overnight as OV
from kosto import plan as P
from kosto import ui
from kosto import xmarket as X

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def fake_bundle(n_days=700, n=40, seed=3, beta=0.5):
    """美國指標 NVDA 前一晚報酬 x → 台股前 20 檔當天 0.5x（開盤 0.3x＋盤中 0.2x）＋雜訊；後 20 檔不連動。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    x = rng.normal(0, 0.02, n_days)
    lvl = 100 * np.cumprod(1 + x)
    R = rng.normal(0, 0.008, (n_days, n))
    gap = np.zeros((n_days, n))
    gap[:, :20] = 0.6 * beta * x[:, None]
    oc = R.copy()
    oc[:, :20] += 0.4 * beta * x[:, None]
    R = (1 + gap) * (1 + oc) - 1
    W = np.column_stack([lvl, 50 * np.cumprod(1 + rng.normal(0, 0.01, n_days))])
    cap = np.arange(n, 0, -1.0)[None, :].repeat(n_days, 0)
    return SimpleNamespace(days=days, tickers=np.array([f"{1000 + j}" for j in range(n)]),
                           a={"R": R, "OC": oc, "WORLD": W, "MCAP": cap}, meta={"world_keys": ["NVDA", "IXIC"]}, sig_pos=np.arange(n_days), sig_dates=days)


def test_transmission_recovers_beta_and_timing():
    B = fake_bundle()
    tr = X.transmission(B, {"linked": list(range(20)), "flat": list(range(20, 40))})
    nv = tr[(tr["group"] == "linked") & (tr["driver"] == "NVDA")].iloc[0]
    assert abs(nv["b_day"] - 0.5) < 0.05 and abs(nv["b_gap"] - 0.3) < 0.02 and abs(nv["b_oc"] - 0.2) < 0.04
    assert nv["c_day"] > 0.8 and nv["t_day"] > 10 and abs(nv["b_next"]) < 0.05
    fl = tr[(tr["group"] == "flat") & (tr["driver"] == "NVDA")].iloc[0]
    assert abs(fl["b_day"]) < 0.05 and fl["c_day"] < 0.15
    bd = X.best_driver(tr)
    assert bd.iloc[0]["group"] == "linked" and bd.iloc[0]["driver"] == "NVDA"
    tp = X.timing_profile(tr, "NVDA")
    assert tp["n_groups"] == 1 and 0.5 < tp["share"]["開盤"] < 0.75 and abs(sum(tp["share"].values()) - 1) < 0.1
    assert np.isfinite(tp["big"]["day"]) and tp["big"]["day"] > 0.01                      # 大消息（|x|≥3%）順著方向
    fz = X.transmission(B, {"linked": list(range(20))}, until=str(B.days[300].date()))
    assert fz["n"].max() <= 301


def test_translate_and_direction():
    row = {"b_day": 0.5, "a_day": 0.0, "sd_day": 0.01, "b_gap": 0.3, "a_gap": 0.0, "sd_gap": 0.005}
    o = X.translate(row, 0.04)
    assert abs(o["day"]["exp"] - 0.02) < 1e-12 and abs(o["day"]["hi"] - (0.02 + 1.2816 * 0.01)) < 1e-9
    assert o["day"]["p_up"] > 0.97 and X.direction_text(o["day"]["p_up"], 0.02) == "偏漲"
    assert np.isnan(o["next"]["exp"])                                                         # 沒有係數的期間 → NaN
    assert X.direction_text(0.5, 0.0) == "方向不明" and X.direction_text(0.2, -0.01) == "偏跌"


def test_live_rows_and_status():
    B = fake_bundle()
    tr = X.transmission(B, {"linked": list(range(20)), "flat": list(range(20, 40))})
    assert abs(X.combine(0.02, 0.01) - 0.0302) < 1e-12 and abs(X.combine(np.nan, 0.01) - 0.01) < 1e-12
    rows = X.live_rows(tr, {"NVDA": 0.02, "IXIC": 0.0}, {"NVDA": 0.01}, {"linked": 0.002}, {"linked": "AI 伺服器"})
    r = rows[0]
    assert r["group"] == "linked" and r["name"] == "AI 伺服器" and abs(r["shock"] - 0.0302) < 1e-12
    assert 0.012 < r["exp"] < 0.018 and r["code"] == "behind" and "補漲" in r["status"]
    assert X.live_status(0.01, 0.03, 0.01)[0] == "ahead" and X.live_status(0.01, 0.012, 0.01)[0] == "sync"
    assert X.live_status(np.nan, 0.01, 0.01) == ("na", "–")
    assert X.live_status(-0.02, -0.05, 0.01)[1] == "落後（跌得比預期多）"


def test_stock_links_and_forward_check():
    B = fake_bundle()
    L = X.stock_links(B, top=40, days=600, min_n=200)
    top = X.top_linked(L, "NVDA", 5)
    assert len(top) == 5 and all(int(t) < 1020 for t in top["ticker"])
    bl = X.best_link_of(L, "1003")
    assert bl["driver"] == "NVDA" and 0.35 < bl["beta"] < 0.65 and X.best_link_of(L, "9999") is None
    tr = X.transmission(B, {"linked": list(range(20))})
    d0 = B.days[650]
    log = [{"date": str(d.date()), "NVDA": {"n": 10, "ret": 0.0, "ret_1330": 0.0}} for d in B.days[640:660]]
    fc = X.forward_check(B, log, tr, {"linked": list(range(20))}, start=str(B.days[640].date()), min_days=60)
    assert fc["n"] == 20 and fc["days"] == 20 and not fc["ready"] and abs(fc["mae_prev"] - fc["mae_ovn"]) < 1e-12   # 夜盤 0 → A＝B
    assert X.forward_check(B, [], tr, {})["n"] == 0
    assert str(d0.date()) in {x["date"] for x in log}


def _payload():
    ET = ZoneInfo("America/New_York")

    def ts(d, h, mi):
        return int(dt.datetime(2026, 12, d, h, mi, tzinfo=ET).timestamp())
    T, Cl = [], []
    for d, p0 in ((3, 100.0), (4, 101.0)):
        for k in range(78):
            T.append(ts(d, 9, 30) + 300 * k)
            Cl.append(p0 + 0.01 * k)
    T.append(ts(4, 17, 0))
    Cl.append(102.0)
    for k in range(24):
        T.append(ts(6, 21, 0) + 300 * k)
        Cl.append(103 + 0.05 * k)
    reg = [[{"start": ts(3, 9, 30), "end": ts(3, 16, 0)}], [{"start": ts(4, 9, 30), "end": ts(4, 16, 0)}]]
    return {"chart": {"result": [{"meta": {"tradingPeriods": {"regular": reg}}, "timestamp": T,
                                  "indicators": {"quote": [{"close": Cl, "volume": [1] * len(Cl)}]}}]}}


def test_overnight_prev_ext_and_symbols():
    d = OV.parse_ext(_payload())
    s = OV.stats(d, "2026-12-07", pd.Timestamp("2026-12-07 11:30"))
    assert abs(s["prev_ret"] - (101.77 / 100.77 - 1)) < 1e-9                                # 前一個正規時段
    assert abs(s["ext_ret"] - (103.9 / 101.77 - 1)) < 1e-9 and s["ext_time"] == "2026-12-07 11:30"   # 盤後＋夜盤到現在
    assert s["n"] == 19 and 10 <= len(s["spark"]) <= 61 and s["spark"][-1] == s["price"]
    syms = [x for x, _ in OV.SYMS]
    assert {"SOXX", "QQQ", "NVDA", "TSM"} <= set(syms) and len(syms) == len(set(syms))
    assert set(X.LIVE_SYM.values()) <= set(syms)
    rows = OV.live("2026-12-07", fetch=lambda sym: d, now=pd.Timestamp("2026-12-07 11:30"))
    assert len(rows) == len(syms) and all(r["n"] == 19 for r in rows)


def test_price_pos_and_dashboard_ui():
    pl = P.Plan(close=100, buy_low=96, buy_high=100, chase=104, alert=90, support=95, resist=110, atr_pct=0.02, rsi=55, bias20=0.01, hot=False)
    assert P.price_pos(90, pl) == 0 and abs(P.price_pos(96, pl) - 0.35) < 1e-12 and abs(P.price_pos(98, pl) - 0.5) < 1e-12
    assert abs(P.price_pos(104, pl) - 0.85) < 1e-12 and P.price_pos(200, pl) == 1.0 and np.isnan(P.price_pos(np.nan, pl))
    g = ui.gauge(0.75, "6/8", "止穩訊號", "#16a35f")
    assert "6/8" in g and "#16a35f" in g and "A 60 60" in g
    assert "--kc:#f00" in ui.kpi("x", "<b>1</b>", "s", "#f00")
    assert "left:30.0%" in ui.meter(0.3) and "left:50.0%" in ui.meter(np.nan)
    dv = ui.diverging([("a", 0.02), ("b", -0.01)])
    assert dv.count("class='r'") == 2 and "width:100.0%" in dv and "width:50.0%" in dv


def test_charts_v331():
    rows = [{"name": "AI 伺服器", "driver_zh": "輝達", "exp": 0.02, "lo": 0.0, "hi": 0.04, "actual": 0.005},
            {"name": "記憶體", "driver_zh": "美光", "exp": -0.01, "lo": -0.03, "hi": 0.01, "actual": np.nan}]
    f = C.linkage_figure(rows)
    names = [t.name for t in f.data]
    assert "預期（依美股）" in names and "台股實際（即時）" in names and len(f.data) == 4
    t = C.timing_figure({"開盤": 0.6, "盤中": 0.4, "隔天": -0.05, "之後 3 天": 0.05})
    assert len(t.data) == 4 and t.layout.barmode == "relative"
    m = C.pick_map([{"x": 1, "y": 0.8, "w": 0.18, "col": "#16a35f", "label": "2330 台積電", "hover": "h"}])
    assert m.data[0].text[0] == "2330 台積電" and any("現在最值得買" in a.text for a in m.layout.annotations)


def test_synthetic_world_leads_tw():
    from kosto.sources.synthetic import SYN_WORLD, generate, synthetic_world
    t = generate(150, "2021-01-04", "2024-12-31", 5)
    w = synthetic_world(t["price"])
    assert set(SYN_WORLD) | {"VIX", "TWD"} == set(w["ticker"].unique())
    px = t["price"].pivot_table(index="date", columns="ticker", values="close").sort_index()
    mkt = px.pct_change(fill_method=None).mean(axis=1)
    sox = w[w["ticker"] == "SOX"].set_index("date")["close"].pct_change()
    nxt = mkt.reindex(mkt.index)                                                             # 美國 d 日 → 台股下一個交易日
    pos = mkt.index.searchsorted(sox.index, side="right")
    ok = pos < len(mkt)
    c = np.corrcoef(sox.to_numpy()[ok][1:], nxt.to_numpy()[pos[ok]][1:])[0, 1]
    assert c > 0.5


def test_app_wiring_v331():
    for s in ("def xmarket_section", "def news_converter_section", "def home_dashboard", "def rank_card", "def pick_map_rows",
              "def xm_trans_frozen", 'order.insert(1, "台美連動")', "?tab=link", "home_dashboard()", "XM.forward_check(",
              "write_demo(stt, n, 11, world=True)", "rank_card(r, links, us) for r in top", "kq-top5", "ui.gauge(", "linkage_figure(rows",
              "timing_figure(tp[\"share\"]", 'st.expander("第一次使用'):
        assert s in APP, s
    assert "best_now_html(best_now(\"mid\"), compact=True)" not in APP                        # 總覽不再重複一行文字版
    css = ui.css(True)
    for s in (".kq-hero", ".kq-kpi", ".kq-top5", ".kq-rcard", ".kq-meter", ".kq-div", ".kq-xtile", 'button[role="tab"]', "nth-child(even)"):
        assert s in css, s
    doc = (ROOT / "docs" / "v3.31_notes.md").read_text(encoding="utf-8")
    for s in ("23 小時", "10:00", "β", "80%", "落後", "模型不變", "儀表板"):
        assert s in doc, s
    proto = (ROOT / "docs" / "v3.31_protocol.md").read_text(encoding="utf-8")
    assert "60 個台股交易日" in proto and "2026-12-04" in proto and X.FROZEN == "2026-12-04"
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
