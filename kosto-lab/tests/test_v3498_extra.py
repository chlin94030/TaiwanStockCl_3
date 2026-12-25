"""v3.49.8 研究候選因子：公布時間、覆蓋率、同業內比較、虧損與缺報分開；正式模型的因子表不變。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import extra as X


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.research import Research
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    st = Store(tmp_path_factory.mktemp("extra"))
    write_demo(st, 80, 5, holders=True, fin=True)
    cfg = load_config()
    cfg["research"]["start"] = "2022-01-03"
    P = build_panel(st, start="2020-06-01")
    B = build_bundle(P, cfg, log=lambda *_: None)
    return P, B, Research(B, cfg, log=lambda *_: None)


def panel(weeks, days):
    f = pd.DataFrame([{"date": w, "ticker": "1101", "big1000": 40.0 + k, "big400": 50.0 + k, "retail50": 30.0 - k, "holders": 1000.0 - 10 * k} for k, w in enumerate(weeks)])
    return SimpleNamespace(dates=pd.DatetimeIndex(days), tickers=pd.Index(["1101"]), holders_raw=f)


def test_weekly_data_is_not_visible_before_it_is_published():
    wk = pd.date_range("2026-10-02", periods=8, freq="7D")                    # 每週五
    d = pd.bdate_range("2026-10-26", "2026-11-25")
    a, b = X.weekly(panel(wk, d))["v"]["big1000"]
    s = pd.Series(a[:, 0], index=d)
    assert s["2026-10-30"] == 43 and s["2026-11-02"] == 44                     # 10/30（五）的資料，當天收盤還沒公布；週一才看得到
    assert pd.Series(b[:, 0], index=d)["2026-11-02"] == 40                     # 四週前＝10/2
    late = X.weekly(panel(wk[:5], pd.bdate_range("2026-11-02", "2026-12-04")))["v"]["big1000"][0][:, 0]
    assert np.isfinite(late[0]) and np.isnan(late[-1])                         # 太久沒有新資料＝缺值，不一直沿用


def test_missing_weeks_do_not_become_a_four_week_change():
    wk = pd.DatetimeIndex(["2026-08-07", "2026-10-30"])
    a, b = X.weekly(panel(wk, pd.bdate_range("2026-11-02", "2026-11-04")))["v"]["big1000"]
    assert np.isfinite(a).all() and np.isnan(b).all()


def test_industry_relative_needs_five_peers_and_known_industry():
    x = np.arange(12, dtype=float)[None]
    s = np.array(["A"] * 6 + ["B"] * 4 + ["NA"] * 2)
    r = X.industry_rel(x, s, np.ones((1, 12), bool))[0]
    assert r[:6].tolist() == [-2.5, -1.5, -.5, .5, 1.5, 2.5] and np.isnan(r[6:]).all()


def test_residual_has_no_linear_trace_of_the_controls():
    r = np.random.default_rng(0)
    a, b, e = (r.random((3, 200)) for _ in range(3))
    y = .7 * a + .2 * b + .1 * e
    z = X.residual(y, [a, b], np.ones((3, 200), bool))
    assert abs(np.corrcoef(z[0], a[0])[0, 1]) < 1e-9 and np.corrcoef(z[0], e[0])[0, 1] > .99


def test_candidates_are_stored_apart_from_the_official_factor_table(lab):
    P, B, R = lab
    assert set(B.meta["x1_factors"]) == set(X.NAMES) and not set(X.NAMES) & set(B.factors)
    assert B.a["X1_U"].shape == (len(B.sig_pos), len(B.tickers), len(X.NAMES))
    c = B.meta["x1"]["cover_last"]
    assert c["h_conc"] > .6 and c["v_ep_ind"] > .3 and c["q_gm_yoy"] > .6
    from kosto import b1c as C
    s = C.value_state(P["pe"].to_numpy(float), P["pb"].to_numpy(float), C.eps_ttm(P))
    assert (s == C.LOSS).any() and (s == C.UNCLEAR).any()                      # 本益比空白：有財報佐證才認定虧損，其餘標原因不明


def test_no_look_ahead_when_the_future_changes(lab):
    P, B, R = lab
    from kosto.bundle import build_bundle
    k = len(P.dates) - 60
    f = P.holders_raw.copy()
    f.loc[f["date"] > P.dates[k] - pd.Timedelta(days=X.LAG_DAYS), ["big1000", "big400"]] = 1.0
    g = P.fin.copy()
    y = P.dates[k].year * 10 + (P.dates[k].month - 1) // 3 + 1
    g.loc[g["yq"] >= y, ["gross", "op", "eps"]] = -1.0
    import copy
    C = copy.copy(P)
    C.holders_raw, C.fin = f, g
    B2 = build_bundle(C, R.cfg, log=lambda *_: None)
    i = np.asarray(B.sig_pos) + list(P.dates).index(B.days[0]) <= k
    assert np.array_equal(B.a["X1_U"][i], B2.a["X1_U"][i]) and not np.array_equal(B.a["X1_U"], B2.a["X1_U"])


def test_add_column_ranks_inside_the_pool_and_refuses_when_empty(lab):
    P, B, R = lab
    v = R.view("KOSTO", 100)
    w = X.add_column(R, v, [("h_conc", 1.0)])
    assert w.Z[-1].shape[1] == v.Z[-1].shape[1] + 1 and abs(w.Z[-1][:, -1].mean()) < .05 and w.Z[-1][:, -1].std() > .1
    from kosto.bundle import Bundle
    E = SimpleNamespace(B=Bundle(B.meta, {**B.a, "X1_U": np.zeros_like(B.a["X1_U"])}))
    assert X.add_column(E, v, [("h_conc", 1.0)]) is None and X.add_column(R, v, [("不存在", 1.0)]) is None
