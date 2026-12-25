"""v3.44：線型選股（screens）、多空力道 5MA/40MA、K 棒新型態、盤中新訊號、迷你趨勢 K 線。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import isignal as ISG
from kosto import screens as SC
from kosto import ta
from kosto import techcard as TC


def _bundle(D=220, N=36, seed=7):
    rng = np.random.default_rng(seed)
    C = 50 * np.exp(np.cumsum(rng.normal(0, 0.02, (D, N)), axis=0))
    O = C * (1 + rng.normal(0, 0.004, (D, N)))
    H = np.maximum(O, C) * 1.01
    L = np.minimum(O, C) * 0.99
    V = rng.integers(400, 5000, (D, N)).astype(float)
    TR = rng.normal(0, 60, (D, N))
    days = pd.bdate_range("2025-01-01", periods=D)
    tx = 20000 * np.exp(np.cumsum(rng.normal(0, 0.01, D)))
    return SimpleNamespace(a={"Q_O": O, "Q_H": H, "Q_L": L, "Q_C": C, "Q_V": V, "Q_TR": TR, "Q_TAIEX": tx},
                           meta={"q_days": list(days)}, tickers=[f"{1000 + i}" for i in range(N)], days=list(days),
                           sig_pos=list(range(60, D - 25, 5)), sig_dates=[days[i] for i in range(60, D - 25, 5)])


def test_power_is_5ma_vs_40ma():
    c = pd.Series(np.linspace(100, 140, 80))
    p = TC.power_series(c)
    m5, m40 = c.rolling(5).mean(), c.rolling(40).mean()
    assert np.allclose(p.dropna(), (100 * (m5 - m40) / m40).dropna())
    assert TC.POWER_FAST == 5 and TC.POWER_SLOW == 40


def test_new_patterns_single_day():
    # 低檔長紅：先跌一段（前一天在 60 日區間低檔），今天實體 +5%
    n = 80
    c = np.r_[np.linspace(120, 100, n - 1), 105.0]
    o = np.r_[c[:-1] * 1.001, 100.0]
    h, l = np.maximum(o, c) * 1.002, np.minimum(o, c) * 0.998
    a = TC.matrix_indicators(o[:, None], h[:, None], l[:, None], c[:, None], np.full((n, 1), 1000.0))
    cd = TC.conditions(a)
    assert cd["p_low_red"][-1, 0] and not cd["p_high_black"][-1, 0]
    # 槌子：長下影線、幾乎無上影線、全幅 ≥3%
    o2, c2 = o.copy(), c.copy()
    o2[-1], c2[-1] = 100.0, 100.4
    h2, l2 = np.maximum(o2, c2) * 1.0005, np.minimum(o2, c2) * 0.998
    l2[-1] = 96.5
    a2 = TC.matrix_indicators(o2[:, None], h2[:, None], l2[:, None], c2[:, None], np.full((n, 1), 1000.0))
    assert TC.conditions(a2)["p_hammer"][-1, 0]


def test_screens_latest_and_stats_consistent_by_chunk():
    B = _bundle()
    L1, L2 = SC.latest(B, chunk=5), SC.latest(B, chunk=500)
    assert L1["counts"] == L2["counts"]
    assert set(L1["members"]) == set(SC.SCREENS)
    for k, ms in L1["members"].items():
        assert all(SC.SCREENS[x][0] for x in [k])
        for m in ms:
            assert k in L1["by_stock"][m["ticker"]]
    s1, s2 = SC.stats(B, chunk=5), SC.stats(B, chunk=500)
    for k in SC.SCREENS:
        a, b = s1["rows"][k], s2["rows"][k]
        assert a["n20"] == b["n20"]
        if np.isfinite(a.get("ex20", np.nan)):
            assert abs(a["ex20"] - b["ex20"]) < 1e-7 and abs(a["t20"] - b["t20"]) < 1e-6
    assert SC.verdict(s1["rows"]["s_flip_up"])[0] in ("有參考價值", "方向相反", "跟擲硬幣差不多", "樣本不足") or \
        SC.verdict(s1["rows"]["s_flip_up"])[0].startswith("只在")


def test_latest_view_equals_full_for_last_day():
    B = _bundle(D=220)
    full = SC.latest(B, rows=0)
    short = SC.latest(B, rows=140)
    for k in ("s_flip_up", "s_bull_trend", "s_surge", "s_boll_up", "s_p_3red", "s_trust_buy"):
        assert full["counts"][k] == short["counts"][k]


def test_verdict_rules():
    good = {"bull": True, "ex20": 0.01, "t20": 2.5, "ex_a20": 0.01, "ex_b20": 0.008}
    assert SC.verdict(good)[0] == "有參考價值"
    unstable = dict(good, ex_b20=-0.002)
    assert SC.verdict(unstable)[0] != "有參考價值"
    rev = {"bull": False, "ex20": 0.01, "t20": 2.4, "ex_a20": 0.01, "ex_b20": 0.01}
    assert SC.verdict(rev)[0] == "方向相反"
    reg = {"bull": True, "ex20": 0.002, "t20": 0.8, "ex_a20": 0.0, "ex_b20": 0.0, "ex_up20": 0.012, "ex_dn20": -0.01}
    assert SC.verdict(reg)[0] == "只在多頭市場有用"


def test_overlay_gate_and_summary():
    B = _bundle()
    rng = np.random.default_rng(3)
    tr = pd.DataFrame([{"i": i, "date": B.sig_dates[i], "picks": list(rng.choice(B.tickers, 8, replace=False))}
                       for i in range(len(B.sig_pos))])
    o = SC.overlay(B, {"mid": (tr, 20)})
    m = o["mid"]
    assert m["n_lists"] > 5 and 0 <= m["share_bear"] <= 1
    f = m["filter"]
    assert isinstance(f["pass"], bool)
    assert f["pass"] == bool(f["diff"] >= SC.GATE_DIFF and f["t"] >= SC.GATE_T and f["half_a"] > 0 and f["half_b"] > 0)
    assert "模型不改" in SC.overlay_verdict(m) or "影子模型" in SC.overlay_verdict(m)


def test_focus_tag_priority():
    idx = pd.bdate_range("2025-01-01", periods=300)
    c = np.r_[np.linspace(100, 90, 299), 130.0]
    ind = pd.DataFrame({"close": c, "ma5": pd.Series(c).rolling(5).mean().to_numpy(),
                        "ma20": pd.Series(c).rolling(20).mean().to_numpy()}, index=idx)
    assert SC.focus_tag(ind, {"foreign": 9000, "volume": 10000}) == ("一年新高", "up")
    c2 = np.r_[np.linspace(100, 110, 298), 100.0, 108.0]
    ind2 = pd.DataFrame({"close": c2, "ma5": pd.Series(c2).rolling(5).mean().to_numpy(),
                         "ma20": pd.Series(c2).rolling(20).mean().to_numpy()}, index=idx)
    assert SC.focus_tag(ind2, {"foreign": 2000, "trust": 0, "dealer": 0, "volume": 10000}) == ("外資搶", "up")
    assert SC.focus_tag(ind2, {"foreign": 30, "trust": 0, "dealer": 0, "volume": 10000})[0] in ("上月線", "上週線", "焦點不明")


def _intraday(px, vol=None, prev=100.0, opn=None):
    t = pd.date_range("2026-12-16 09:01", periods=len(px), freq="min")
    return {"t": list(t), "v": list(px), "vol": list(vol if vol is not None else [1000] * len(px)), "prev": prev,
            "open": opn if opn is not None else px[0]}


def test_new_intraday_signals():
    daily = pd.DataFrame({"open": [100] * 70, "high": [101] * 70, "low": [99] * 70, "close": [98.0] * 66 + [99, 99, 100, 100],
                          "volume": [5.0] * 70}, index=pd.bdate_range("2026-09-01", periods=70))
    lv = ISG.levels(daily, pd.Timestamp("2026-12-16"), 100.0)
    assert abs(lv["m4"] - 99.5) < 1e-9 and lv["v60"] == 5.0
    d = _intraday([99.0, 99.4, 100.2, 104.0, 110.0, 110.0, 107.0, 100.5], vol=[1000] * 8)
    evs = ISG.events(d, lv)
    keys = {e["key"] for e in evs}
    assert {"x_ma5_up", "limit_up", "lu_open", "upper3", "vol_5", "vol_20", "vol_60"} <= keys
    d2 = _intraday([100.0, 96.0, 90.0, 90.0, 93.5])
    keys2 = {e["key"] for e in ISG.events(d2, lv)}
    assert {"limit_dn", "ld_open", "lower3", "x_ma5_dn"} <= keys2


def test_trend_svg_and_watch_card_chart():
    c = 100 * np.exp(np.cumsum(np.random.default_rng(1).normal(0, 0.02, 120)))
    svg = TC.trend_svg(c)
    assert svg.startswith("<svg") and "polyline" in svg and "rect" in svg
    df = pd.DataFrame({"open": c, "high": c * 1.01, "low": c * 0.99, "close": c, "volume": 1000.0},
                      index=pd.bdate_range("2026-01-01", periods=120))
    s = TC.summary(ta.indicators(df))
    html = TC.watch_card("2330", "台積電", c[-1], 0.01, None, s, href="./stock?s=2330", focus=("一年新高", "up"), live=False,
                         day_word="今日", chart_html=svg)
    assert "一年新高" in html and "polyline" in html
    assert "ma40" in ta.indicators(df)


def test_protocol_written_and_page_registered():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "v3.44_protocol.md").read_text(encoding="utf-8")
    assert "看到任何結果之前" in doc and "0.3 個百分點" in doc
    app = (root / "app.py").read_text(encoding="utf-8")
    assert 'url_path="screens"' in app and "def page_screens" in app
    cli = (root / "cli.py").read_text(encoding="utf-8")
    assert '"screens")' in cli and "screens.overlay" in cli


# ------------------------------------------------------------------ 全因子綜合評分（docs/v3.44_composite_protocol.md）
def _cbundle(S=140, N=120, seed=11):
    """小型「研究資料包」：U（全市場百分位）、FWD、TRADE、CAP；第 0 個因子真的有預測力。"""
    rng = np.random.default_rng(seed)
    facs = ["t_mom60", "t_rs120", "t_rev5", "t_lowvol", "c_foreign20", "c_trust20", "f_rev_yoy", "f_ep", "g_us_lead", "k_egg", "t_vol_surge"]
    dirs = [1] * 10 + [0]
    hz = [["short", "mid", "long"]] * len(facs)
    X = rng.normal(size=(S, N, len(facs)))
    U = np.zeros((S, N, len(facs)), np.uint16)
    for i in range(S):
        for k in range(len(facs)):
            r = pd.Series(X[i, :, k]).rank().to_numpy()
            U[i, :, k] = (1 + np.round((r - 1) * 65534 / (N - 1))).astype(np.uint16)
    noise = rng.normal(0, 0.05, (3, S, N))
    FWD = (0.02 * X[None, :, :, 0] + noise).astype(np.float32)
    FWD[:, -4:, :] = np.nan
    days = pd.bdate_range("2019-01-01", periods=S * 5)
    sig_pos = np.arange(0, S * 5, 5)
    cfg = {"research": {"signal_step": 5, "train_min_months": 12, "holdout_months": 6, "retrain_months": 6}}
    return SimpleNamespace(a={"U": U, "FWD": FWD, "TRADE": np.ones((S, N), bool), "CAP": np.full((S, N), 5e7, np.float32)},
                           factors=facs, tickers=[f"{2000 + j}" for j in range(N)], sig_dates=days[sig_pos], sig_pos=sig_pos, days=days,
                           meta={"directions": dirs, "horizons": hz, "names": [f"N{j}" for j in range(N)], "config": cfg,
                                 "horizon_days": {"short": 5, "mid": 20, "long": 60}})


def test_composite_families_and_score_range():
    from kosto import composite as CP
    B = _cbundle()
    fi = CP.family_index(B, "mid")
    assert "t_vol_surge" not in [B.factors[j] for ix in fi.values() for j in ix]      # direction 0 不放
    assert set(fi) == {"mom", "tech", "risk", "chip", "rev", "fund", "link", "kosto"}
    P, fams = CP.family_pct(B, "mid")
    assert P.shape == (140, 120, len(fams)) and np.nanmin(P) > 0 and np.nanmax(P) <= 1
    s = CP.combine(P[-1], np.full(len(fams), 1 / len(fams)))
    assert np.nanmin(s) >= 0 and np.nanmax(s) <= 100
    w = np.array([0.5, 0.5] + [0.0] * (len(fams) - 2))
    p2 = P[-1].copy()
    p2[0, :2] = np.nan
    assert np.isnan(CP.combine(p2, w)[0])                                          # 有資料的權重 < 60% → 不給分


def test_composite_weights_walk_forward_no_lookahead():
    from kosto import composite as CP
    B = _cbundle()
    cal = CP.Calendar(B)
    a = cal.retrain[1]
    rows = cal.train_rows(a, 20)
    assert rows.max() * 5 + 20 + 1 <= B.sig_pos[a]                                  # 只用已到期的標籤
    ic = np.random.default_rng(0).normal(0.02, 0.05, (cal.S, 4))
    ic[:, 1] = -0.05
    w = CP.fam_weights(ic, rows, "C1")
    assert abs(w.sum() - 1) < 1e-9 and w.max() <= CP.CAP + 1e-9 and w[1] == w.min() and w[1] < 0.25
    assert np.allclose(CP.fam_weights(ic, rows, "C2"), 0.25)


def test_composite_run_finds_signal_and_reports():
    from kosto import composite as CP
    B = _cbundle()
    tr = pd.DataFrame([{"i": i, "picks": [B.tickers[j] for j in range(8)]} for i in range(0, 136, 4)])
    out = CP.run(B, {"horizons": {"mid": {"tranches": tr}}}, horizons=("mid",))
    o = out["mid"]
    assert "error" not in o, o.get("error")
    assert o["fam_ic"]["mom"]["all"] > 0.1                                         # 有預測力的因子所在的族 IC 最高
    assert o["weights"]["mom"] == max(o["weights"].values())
    assert o["T"] in CP.THRESHOLDS and len(o["table"]) == len(CP.THRESHOLDS)
    assert o["deciles"][-1] > o["deciles"][0] and o["valid"]["mono"] > 0.8
    assert np.isfinite(o["cmp"]["dev_main"]["mean"])
    L = o["latest"]
    assert L["rank"].iloc[0] == 1 and L["score"].is_monotonic_decreasing and set(o["fams"]) <= set(L.columns)
    lg = CP.log_lists([], out)
    assert lg and lg[0]["h"] == "mid" and len(lg[0]["picks"]) <= 15
    assert lg[0]["picks"] == (L.loc[L["pass"],"ticker"].head(15).tolist() if o["valid"]["pass"] else [])
    q = CP.quick_latest(B, "mid", o["weights"], o["T"])
    assert abs(q["score"].iloc[0] - L["score"].iloc[0]) < 0.2


def test_composite_pool_weights_for_shadow():
    from kosto import composite as CP
    B = _cbundle()
    R = SimpleNamespace(B=B)
    W = CP.pool_weights(R, "mid", "C2")
    assert len(W) == 140 and abs(W[-1].sum() - 1) < 1e-6 and W[-1][B.factors.index("t_vol_surge")] == 0
    from kosto import watch
    assert {"W15", "W16"} <= {x["key"] for x in watch.ITEMS}


def test_us_composite_and_live():
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_v34 import _bundle
    from kosto.us import composite as UC
    B, C = _bundle()
    c = B["composite"]
    assert set(c["latest"]) == {"short", "mid", "long"}
    for h, df in c["latest"].items():
        assert df["score"].between(0, 100).all() and df["rank"].iloc[0] == 1
        assert abs(sum(UC.HZ_W[h].values()) - 1) < 1e-9
    assert not c["latest"]["short"]["score"].equals(c["latest"]["mid"]["score"])
    t = B["tickers"][0]
    lv0, lv1 = UC.live(B, {}, "mid"), UC.live(B, {t: float(B["RAW"][t].iloc[-1]) * 1.25}, "mid")
    assert lv1.loc[t, "live_chg"] > 0.2 and lv1.loc[t, "score"] == lv0.loc[t, "score"]
    assert not lv1["pass"].any() and lv1["live_chg"].notna().sum()==1


def test_etf_score_latest_validate_and_look_through():
    from kosto import etfscore as ES
    rng = np.random.default_rng(4)
    n, k = 600, 12
    tk = ["0050"] + [f"00{900 + i}" for i in range(k - 1)]
    tr = np.cumprod(1 + rng.normal(0.0004, 0.01, (n, k)), axis=0)
    days = pd.bdate_range("2023-01-02", periods=n)
    table = [{"ticker": t, "name": f"E{t}", "close": 20.0, "days": n, "type": "國內股票", "配息": i % 2 == 0, "大盤型": i < 3,
              "成交額": 1.0, "殖利率": 0.05 if i % 2 == 0 else 0.0, "1月": 0.01, "1年": 0.1, "頻率": "季配", "波動": 0.2, "最大回撤": -0.1}
             for i, t in enumerate(tk)]
    divs = [[str(days[d].date()), tk[2], 0.3] for d in range(100, n, 60)]
    B = SimpleNamespace(a={"ETF_TR": tr}, meta={"etf_tickers": tk, "etf_days": [str(d.date()) for d in days], "etf_table": table,
                                                  "etf_divs": divs, "etf_asof": str(days[-1].date())})
    L = ES.latest(B, "long")
    assert set(L["cat"]) <= set(ES.CATS) and L.groupby("cat")["rank"].min().eq(1).all()
    P, cash = ES.price_series(*ES.frame(B)[:1], ES.frame(B)[1], divs) if False else ES.price_series(ES.frame(B)[0], ES.frame(B)[1], divs)
    assert abs(P[tk[0]].iloc[-1] - 20) < 1e-9 and (P[tk[0]] > 0).all()
    v = ES.validate(B, "mid")                                            # v3.49.8：各分類凍結名單，不再合池
    assert v["lists"] > 10 and set(v["cats"]) <= set(ES.CATS) and all(np.isfinite(x["vs_peer"]["mean"]) for x in v["cats"].values())
    comp = pd.DataFrame({"ticker": ["2330", "2317"], "score": [80.0, 60.0]})
    lt = ES.look_through([{"ticker": "2330", "weight": 30}, {"ticker": "2317", "weight": 10}, {"ticker": "XXXX", "weight": 60}], comp)
    assert abs(lt["score"] - 75) < 1e-9 and abs(lt["cover"] - 0.4) < 1e-9


def test_composite_protocol_and_wiring():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "v3.44_composite_protocol.md").read_text(encoding="utf-8")
    assert "還沒看到任何結果" in doc and "W15" in doc and "60, 65, 70, 75, 80" in doc
    app = (root / "app.py").read_text(encoding="utf-8")
    assert 'url_path="score"' in app and "def page_score" in app and "stock_comp_html" in app
    cli = (root / "cli.py").read_text(encoding="utf-8")
    assert "composite.run(B, res" in cli and "composite_log" in cli
    eng = (root / "kosto" / "us" / "engine.py").read_text(encoding="utf-8")
    assert "UC.build(" in eng


def test_version():
    from kosto import __version__
    assert __version__ == "3.50.0"


# ------------------------------------------------------------------ 放風箏策略
def test_kite_wind_states_and_cycle():
    from kosto import kite as KT
    up = pd.Series(np.r_[np.linspace(100, 90, 40), np.linspace(90, 120, 40)], index=pd.bdate_range("2026-01-01", periods=80))
    f = KT.wind_frame(up)
    assert f["wind"].iloc[-1] in ("強風", "亂流") and f["cycle"].iloc[-1] == "強風循環"
    dn = pd.Series(np.r_[np.linspace(100, 130, 40), np.linspace(130, 95, 40)], index=up.index)
    g = KT.wind_frame(dn)
    assert g["wind"].iloc[-1] in ("無風", "陣風") and g["cycle"].iloc[-1] == "無風循環"
    assert set(f["wind"].iloc[25:]) <= set(KT.WIND_COLOR)
    assert any("老闆型" in x for x in KT.today_play({"wind": "強風", "cycle": "強風循環"}, None))


def test_kite_screens_and_otc_proxy():
    from kosto import kite as KT
    B = _bundle()
    B.meta["boards"] = ["TPEX" if i % 2 else "TWSE" for i in range(36)]
    ox = KT.otc_proxy(B)
    assert ox is not None and (ox > 0).all() and abs(ox.iloc[0] - 100) < 1e-9
    L = SC.latest(B)
    assert {"s_k_w1", "s_k_w2", "s_k_o2", "s_k_b"} <= set(L["counts"])
    S = SC.stats(B)
    assert "s_k_w1" in S["rows"] and S["rows"]["s_k_w1"]["group"] == "策略"


def test_kite_revenue_known_only_after_filing():
    from kosto import kite as KT
    days = pd.bdate_range("2025-01-01", "2026-03-31")
    B = SimpleNamespace(tickers=["A"], a={"REV_M": np.array([[100.0]] * 12 + [[150.0]] + [[100.0]] * 2, np.float32)},
                        meta={"rev_ym": [202401 + k if k < 12 else 202501 + (k - 12) for k in range(15)]})
    yoy, rec = KT.revenue_yoy_daily(B, days, [0])
    i_before = days.searchsorted(pd.Timestamp("2025-02-10"))
    i_after = days.searchsorted(pd.Timestamp("2025-02-11"))
    assert np.isnan(yoy[i_before, 0]) and abs(yoy[i_after, 0] - 0.5) < 1e-6 and rec[i_after, 0]


def test_kite_exit_rules():
    from kosto import kite as KT
    idx = pd.bdate_range("2026-11-02", periods=60)
    c = np.r_[np.linspace(100, 110, 55), [110.5, 110.8, 111.0, 111.2, 110.9]]
    df = pd.DataFrame({"open": c, "close": c}, index=idx)
    r = KT.exit_check(df, idx[-4], float(c[-4]) * 0.995, "w1", {"wind": "強風", "cycle": "強風循環"})
    assert r["days"] == 3 and any(h and "±2%" in n for n, h, _ in r["rows"]) and r["level"] == "dn"
    r2 = KT.exit_check(df, idx[-2], 100.0, "w1", {"wind": "亂流", "cycle": "循環交界"})
    assert r2["pl"] > 0.10 and any("落袋" in n and h for n, h, _ in r2["rows"])
    r3 = KT.exit_check(df, idx[-30], float(c[-1]) / 0.9, "b", {"wind": "強風", "cycle": "強風循環"})
    assert any("加碼" in n and h for n, h, _ in r3["rows"]) and r3["level"] == "up"
