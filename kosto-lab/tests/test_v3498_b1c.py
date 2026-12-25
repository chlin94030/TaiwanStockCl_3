"""v3.49.8 修正基準 B1c：從原始列重做；資料庫裡挖洞，看正式輸入會不會被補值蓋掉。B0 的陣列不受影響。"""
import numpy as np
import pandas as pd
import pytest

from kosto import b1c as C
from kosto import states as S


def cut(st, ds, keep):
    """直接改測試資料庫的年檔（只刪列）。"""
    for p in sorted((st.raw / ds).glob("*.parquet")):
        f = pd.read_parquet(p)
        f[keep(f)].to_parquet(p, index=False)


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.research import Research
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    st = Store(tmp_path_factory.mktemp("b1c"))
    write_demo(st, 60, 3)
    cfg = load_config()
    cfg["research"]["start"] = "2023-01-02"
    P0 = build_panel(st, start="2021-06-01")
    B0 = build_bundle(P0, cfg, log=lambda *_: None)
    days = P0.dates
    bd = P0.info["board"].astype(str)
    tw = set(bd.index[bd == "TWSE"])
    mg = st.read("margin")
    one = next(t for t in B0.tickers if t in tw and (mg["ticker"] == t).any())
    gone = pd.DatetimeIndex(days[-5:])                                                       # 末五日沒有融資檔
    cut(st, "margin", lambda f: ~f["date"].isin(gone) & ~((f["ticker"] == one) & (f["date"] > days[-40])))
    cut(st, "institutional", lambda f: ~((f["date"] == days[-3]) & f["ticker"].isin(tw)))        # 前三日證交所沒有法人檔
    P = build_panel(st, start="2021-06-01")
    B = build_bundle(P, cfg, log=lambda *_: None)
    return {"P0": P0, "B0": B0, "P": P, "B": B, "cfg": cfg, "one": one, "tw": tw, "st": st, "R0": Research(B0, cfg, log=lambda *_: None)}


def col(B, nm):
    return B.a["B1C_U"][:, :, list(B.meta["b1c_factors"]).index(nm)]


def test_exact_limits_match_the_ledger_rule():
    from types import SimpleNamespace

    from kosto.replay import limits
    r = np.random.default_rng(0)
    ref = np.round(np.exp(r.uniform(np.log(5), np.log(3000), (1, 400))), 2)
    lim = np.array([limits(float(x), False, "2026-12-28") for x in ref[0]]) / 100
    f = lambda a: pd.DataFrame(np.asarray(a), index=pd.DatetimeIndex(["2026-12-28"]))                       # noqa: E731
    P = SimpleNamespace(dates=pd.DatetimeIndex(["2026-12-28"]))
    for o, want in ((lim[:, 0], (False, True)), (lim[:, 0] - .01, (True, True)), (lim[:, 1], (True, False)), (lim[:, 1] + .01, (True, True))):
        m = {"ref": f(ref), "open": f(o[None]), "tradable": f(np.ones((1, 400), bool)), "listed_days": f(np.full((1, 400), 99.))}
        X = type("X", (), {"dates": P.dates, "__getitem__": lambda self, k: m[k]})()
        b, s = C.exact_limits(X)
        assert (b[0] == want[0]).all() and (s[0] == want[1]).all()


def test_labels_wait_for_a_sellable_open():
    D = 12
    R, OC = np.zeros((D, 3)), np.zeros((D, 3))
    buy, sell = np.ones((D, 3), bool), np.ones((D, 3), bool)
    R[7, 0], R[8, 0] = -.10, -.10                                          # 出場日開盤就跌停，隔天再跌 10%
    sell[7, 0] = False
    buy[2, 1] = False
    OC[7, 2] = np.nan
    f = C.forward_exec(R, OC, buy, sell, [1], 5)[0]
    from kosto.bundle import forward_returns
    old = forward_returns(R, OC, np.array([1]), 5)[0]
    assert f[0] == pytest.approx(.9 * .9 - 1, abs=1e-6) and old[0] == pytest.approx(-.1, abs=1e-6)       # 舊標籤在跌停價就「賣掉」
    assert np.isnan(f[1]) and old[1] == 0 and f[2] == 0                    # 進場日買不到＝沒有標籤
    sell[7:, 0] = False
    assert np.isnan(C.forward_exec(R, OC, buy, sell, [1], 5)[0][0])


def test_loss_needs_filed_earnings_and_blank_is_not_a_loss():
    s = C.value_state([10, np.nan, np.nan, np.nan, 12], [2, 1.5, 1.5, np.nan, -1], [1., -2., np.nan, 3., 1.])
    assert s.tolist() == [0, C.LOSS, C.UNCLEAR, C.UNREPORTED, C.NEG]
    x = C.worst_last(np.array([[.1, -.3, np.nan]]), np.array([[False, False, True]]))[0]
    assert x[2] < x[1] < x[0]


def test_ttm_eps_needs_four_consecutive_filed_quarters():
    from types import SimpleNamespace
    fin = pd.DataFrame([{"ticker": "1101", "yq": q, "eps": e} for q, e in ((20254, 4.0), (20251, 1.0), (20252, 2.0), (20253, 3.0), (20261, -5.0))])
    P = SimpleNamespace(dates=pd.bdate_range("2026-03-02", "2026-05-29"), tickers=pd.Index(["1101"]), fin=fin)
    v = pd.Series(C.eps_ttm(P)[:, 0], index=P.dates)
    assert np.isnan(v[pd.Timestamp("2026-03-31")]) and v[pd.Timestamp("2026-04-01")] == 4 and v[pd.Timestamp("2026-05-15")] == 4 and v[pd.Timestamp("2026-05-18")] == -2


def test_suspended_margin_stock_goes_to_the_watch_list():
    n = 6
    one, el = np.ones((1, n)), np.ones((1, n), bool)
    mst = np.array([[S.OK, S.OK, S.OK, S.NOT_LISTED, S.SUSPENDED, S.OK]], np.int8)
    sc, w = C.kosto_score(one, one, one, np.array([[.1, .2, .3, np.nan, np.nan, .4]]), mst, one * .1, np.zeros((1, n), np.int8), el)
    assert np.isnan(sc[0, 4]) and w[0].tolist() == [False] * 4 + [True, False] and sc[0, 0] > sc[0, 3] > sc[0, 5]
    sc, w = C.kosto_score(one, one, one, one * np.nan, np.full((1, n), S.NO_FILE, np.int8), one * .1, np.zeros((1, n), np.int8), el)
    assert np.isfinite(sc).all() and not w.any() and np.ptp(sc) < 1e-12                       # 整個市場都沒有檔案：那一項對全體拿掉，不獎不罰


def test_egg_scores_are_ranked_inside_their_own_formula_group():
    x = np.array([[5., 4., 3., 90., 80., 70.]])
    r = C.group_rank(x, np.array([[1, 1, 1, 2, 2, 2]]), np.ones((1, 6), bool))[0]
    assert r.tolist() == [1, .5, 0, 1, .5, 0]


def test_panel_fill_cannot_leak_into_formal_inputs(lab):
    P, B, P0 = lab["P"], lab["B"], lab["P0"]
    j = list(P.tickers).index(next(t for t in B.tickers if t != lab["one"] and np.isfinite(P0["mbal_raw"][t].iloc[-1])))
    assert np.isfinite(P["mbal"].iloc[-1, j]) and np.isnan(P["mbal_raw"].iloc[-1, j])          # 畫面用的沿用值還在；原始值是空的
    k = B.meta["b1c"]
    assert k["source_known"] and k["files_missing"]["融資融券"] >= 5 and k["files_missing"]["三大法人"] >= 1
    assert k["margin"].get("沒有檔案", 0) > 0 and k["hands_ok"] == 0                           # 末端沒有原始融資 → 籌碼轉移不給數字
    assert (col(B, "k_hands")[-1] == 0).all() and (col(lab["B0"], "k_hands")[-1] > 0).any()
    b0 = B.a["U"][:, :, list(B.factors).index("k_hands")]
    assert (b0[-1] > 0).any()                                                                 # 對照：B0 照樣有數字（沿用五日）


def test_missing_institutional_file_is_unknown_not_zero(lab):
    B, B0 = lab["B"], lab["B0"]
    t = [i for i, x in enumerate(B.tickers) if x in lab["tw"]]
    o = [i for i, x in enumerate(B.tickers) if x not in lab["tw"]]
    a = col(B, "c_foreign5")
    assert (a[-1][t] == 0).all() and (not o or (a[-1][o] > 0).any())                          # 五日裡缺一天檔案 → 不給；櫃買不受影響
    assert (col(B0, "c_foreign5")[-1][t] > 0).any()
    assert (B.a["B1C_LOST"][-1][t] & 2).all()                                                 # 末端沒有融資檔


def test_b0_arrays_do_not_move(lab):
    B = lab["B0"]
    before = {k: v.copy() for k, v in B.a.items()}
    X = C.make(B)
    assert all(np.array_equal(before[k], B.a[k], equal_nan=before[k].dtype.kind == "f") for k in before) and "ic_missing" not in B.meta
    assert X.meta["ic_missing"] == "skip" and X.a["FWD"] is B.a["B1C_FWD"] and X.a["OK"] is B.a["X_BUY"]
    one = C.make(B, ("母池",))
    assert np.array_equal(one.a["U"], B.a["U"]) and one.a["FWD"] is B.a["FWD"] and not np.array_equal(one.a["RANKS"], B.a["RANKS"])


def test_no_daily_file_record_refuses_to_produce(lab):
    from kosto.bundle import Bundle
    B = Bundle({**lab["B0"].meta, "b1c": {**lab["B0"].meta["b1c"], "source_known": False}}, lab["B0"].a)
    assert not C.available(B)
    with pytest.raises(ValueError, match="沒有逐日檔案紀錄"):
        C.make(B)


def test_estimation_skips_days_without_data():
    from kosto.optimize import fit_sparse
    r = np.random.default_rng(1)
    ic = r.normal(.03, .05, (120, 2))
    ic[:60, 1] = np.nan                                                    # 第二個因子歷史只有一半，但一樣好
    m = {"families": ["T", "T"], "directions": [1, 1], "horizons": [["mid"], ["mid"]], "factors": ["a", "b"]}
    old = fit_sparse(ic, np.arange(120), m, "mid", 5, 20, k=2, tmin=0)
    new = fit_sparse(ic, np.arange(120), {**m, "ic_missing": "skip"}, "mid", 5, 20, k=2, tmin=0)
    x = ic[60:, 1]
    assert new.stats["mean_ic"][1] == pytest.approx(x.mean()) and old.stats["mean_ic"][1] == pytest.approx(x.sum() / 120)
    assert new.weights[1] > old.weights[1] and new.stats["t"][1] == pytest.approx(x.mean() / x.std(ddof=1) * np.sqrt(60 * 5 / 20))
    full = r.normal(.02, .05, (80, 2))
    a, b = fit_sparse(full, np.arange(80), m, "mid", 5, 20, k=2, tmin=0), fit_sparse(full, np.arange(80), {**m, "ic_missing": "skip"}, "mid", 5, 20, k=2, tmin=0)
    assert np.allclose(a.weights, b.weights, atol=1e-6)                                       # 沒有缺值時兩種算法相同


def test_waterfall_and_line_run_end_to_end(lab):
    from kosto import tournament as T
    R = lab["R0"]
    v = T.variant_of(R, "mid", T.base_params(R.cfg, "mid"))
    res = {"horizons": {"mid": {"days": 20, "chosen_pool": {"rule": "KOSTO", "size": 100}, "latest": R.latest("mid", "KOSTO", 100, v)}}, "protocol": {"last_date": "2026-10-23"}}
    o = C.run(R, res)
    assert not o["errors"], o["errors"]
    w = o["waterfall"]["rows"]
    assert [x["step"] for x in w] == ["B0（正式）"] + ["＋" + s for s in C.STEPS] and w[0]["swap_total"] == 0
    assert o["h"]["mid"]["picks_b1c"] and len(o["horizons"]["mid"]["latest"]["picks"]) == len(o["h"]["mid"]["picks_b1c"])
    assert C.seal({}, o, res) == {}                                                           # SINCE 之前不記前瞻
