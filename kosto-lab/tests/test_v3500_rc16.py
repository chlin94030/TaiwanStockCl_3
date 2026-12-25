"""v3.50.0：RC16 P0-01～P0-09 的反例，加上自己找到的「近一年 IC 貼錯列」。每一項先在 3.49.9 失敗，再改到通過（docs/v3.50.0_protocol.md）。"""
import csv
import json
import math
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest
import yaml

from kosto import b1c, catalog, etfscore, extra, kostolany, lines350, optimize, watch  # noqa: F401
from kosto import evidence as EV
from kosto import evidence2 as E2
from kosto import vreport as VR
from kosto.factors import REGISTRY
from kosto.research import Research

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))


def _csv(p):
    with (ROOT / p).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _health(p="docs/v3498/real/factor_health.csv"):
    out: dict = {}
    for r in _csv(p):
        out.setdefault(r["h"], {})[r["factor"]] = {k: float(v) for k, v in r.items() if k not in ("h", "factor") and v}
    return out


# ================================================================ 自己找到的：近一年 IC 貼錯列
def test_recent_ic_is_matched_by_factor_name_not_by_row_position():
    F = ["t_a", "c_b", "f_c", "t_d"]
    ft = pd.DataFrame({"factor": F, "family": ["T", "C", "F", "T"], "weight": [.1, .2, .3, .4], "ic_all": .01, "ic_holdout": .01}).sort_values(["family", "weight"], ascending=[True, False])
    one, prev = np.array([.01, .02, .03, .04]), np.array([-.01, -.02, -.03, -.04])
    for kw in ({"factors": F}, {}):                                                                       # 有給名字、或只靠保留下來的列號
        h = VR.factor_health(ft, one, one * 10, prev, **kw).set_index("factor")
        assert h["ic_1y"].to_dict() == dict(zip(F, one)) and h["ic_prev"].to_dict() == dict(zip(F, prev)) and h["t_1y"].to_dict() == pytest.approx(dict(zip(F, one * 10)))
    with pytest.raises(ValueError):
        VR.factor_health(ft.iloc[:3], one, one, prev)
    with pytest.raises(KeyError):
        VR.factor_health(ft, one, factors=["t_a", "c_b", "f_c", "x"])


def test_real_report_columns_are_put_back_and_the_proof_is_reproducible():
    from verification.realign_health import main
    p = json.loads((ROOT / "docs/v3500/real/realign_proof.json").read_text(encoding="utf-8"))
    before = (ROOT / "docs/v3500/real/factor_health.csv").read_bytes()
    assert main() == p and (ROOT / "docs/v3500/real/factor_health.csv").read_bytes() == before
    for h in ("short", "mid", "long"):
        assert abs(p[h]["corr_1y_holdout"]["原表"]) < .1 and p[h]["corr_1y_holdout"]["還原"] > .7
    rev = {h: p[h]["正式權重不是 0、近一年方向相反"] for h in ("short", "mid", "long")}                              # 用正式權重（含固定假說）算，不是報告裡那一欄
    assert set(rev["short"]["還原"]) == set(rev["mid"]["還原"]) == {"f_eps_yoy"} and not rev["long"]["還原"] and set(rev["long"]["原表"]) == {"t_high252", "f_size", "t_rs120"}
    x = p["兩份報告（12/08、12/15）近一年 IC 的相關"]                                                                # 隔 5 個交易日的兩份報告，各自還原後才會一致
    assert all(x[h]["原表"]["線性相關"] < .3 and x[h]["還原"]["線性相關"] > .8 for h in rev)
    g = _health("docs/v3500/real/factor_health.csv")
    assert g["long"]["t_high252"]["ic_1y"] > .15 and g["mid"]["f_size"]["ic_1y"] < -.05 and g["mid"]["t_lowidio"]["ic_1y"] > .04


def test_recent_t_uses_the_overlap_of_each_horizon():
    x = np.random.default_rng(0).normal(.02, .1, (50, 3))
    m4, t4 = VR.recent_ic(x, 50)
    m12, t12 = VR.recent_ic(x, 50, overlap=12)
    assert np.allclose(m4, m12) and np.allclose(t12, t4 / math.sqrt(3))
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert app.count("VR.recent_ic(ic, 50, overlap=R.H(h)") == 2 and app.count("VR.factor_health(ft, m, t, mp, B.factors)") == 2
    assert 'enumerate(ft["factor"])' not in app


# ================================================================ P0-02、P0-04 標籤成熟、配對等級相關
def _path(v):
    """第 0 檔在第 6～10 天跌停賣不掉，第 11 天才賣掉，賣價差 v。其餘 49 檔第 6 天正常賣掉。"""
    n = 50
    r = np.zeros((15, n))
    r[2:6, 1:] = np.linspace(-.02, .02, n - 1)
    oc, buy, sell = np.zeros((15, n)), np.ones((15, n), bool), np.ones((15, n), bool)
    sell[6:11, 0] = False
    r[11, 0] = v
    return b1c.forward_state(r, oc, buy, sell, [0], 5)


def test_label_state_records_when_each_outcome_becomes_known():
    lab, known, state = _path(-.1)
    assert known[0, 0] == 11 and (known[0, 1:] == 6).all() and (state == b1c.OK_).all() and lab[0, 0] == pytest.approx(-.1)
    r = np.zeros((9, 4))
    buy, sell = np.ones((9, 4), bool), np.ones((9, 4), bool)
    buy[1, 1] = False
    sell[6:, 2] = False
    lab, known, state = b1c.forward_state(r, r, buy, sell, [0, 4], 5)
    assert state[0].tolist() == [b1c.OK_, b1c.UNFILLED, b1c.UNSOLD, b1c.OK_] and known[0].tolist() == [6, 1, -1, 6] and np.isnan(lab[0, 1:3]).all()
    assert (state[1] == b1c.IMMATURE).all() and (known[1] == -1).all()
    assert np.array_equal(b1c.forward_exec(r, r, buy, sell, [0, 4], 5), lab, equal_nan=True)


def _lab(fwd, known, z):
    """最小的 Research：一個母池、兩個因子。"""
    S, N = fwd.shape
    R = object.__new__(Research)
    a = {"FWD": np.stack([fwd] * 3), "FWD_KNOWN": np.stack([known] * 3)}
    R.B = NS(a=a, meta={"ic_def": "paired", "ic_missing": "skip"}, sig_pos=np.arange(S) * 5, factors=["x", "y"])
    R.S, R._ics, R.cfg = S, {}, CFG
    v = optimize.PoolView([np.arange(N)] * S, [z.astype(np.float32)] * S, [np.zeros(z.shape, bool)] * S)
    R.view, R.H = (lambda *_: v), (lambda h: 5)
    return R


def test_delayed_exit_does_not_change_prior_fit():
    """第 0 期第 0 檔延到第 11 天才賣掉：第 10 天估權重時，不管之後賣多少，IC 都要一樣；第 11 天以後才可以不同。"""
    z = np.c_[np.linspace(-.5, .5, 50), np.linspace(.5, -.5, 50)]
    got = {}
    for v in (-.1, .1):
        lab, known, _ = _path(v)
        fwd, kn = np.vstack([lab, np.full((2, 50), np.nan)]), np.vstack([known, np.full((2, 50), -1)])
        R = _lab(fwd, kn, z)
        assert Research.train_rows(R, 2, "short").tolist() == [0]
        got[v] = {c: R.ic_at("P", 50, "short", c)[0] for c in (10, 11)}
        raw = R.ic("P", 50, "short")[0]
        assert np.allclose(got[v][11], raw) and (v < 0 or not np.allclose(got[v][10], raw))                 # 沒有修之前，第 10 天就會用到 raw
        assert np.isnan(R.fwd_at("short", 10)[0, 0]) and np.isfinite(R.fwd_at("short", 11)[0, 0])
    assert np.array_equal(got[-.1][10], got[.1][10]) and not np.allclose(got[-.1][11], got[.1][11])


def test_b0_labels_have_no_delay_and_use_the_frozen_definition():
    z = np.c_[np.linspace(-.5, .5, 50), np.zeros(50)]
    f = np.arange(50, dtype=float)
    f[:40] = np.nan
    R = _lab(np.vstack([f, f]), np.full((2, 50), 6), z)
    del R.B.a["FWD_KNOWN"], R.B.meta["ic_def"]
    assert R.ic("P", 50, "short")[0, 0] == pytest.approx(.14215557, abs=1e-6)                              # B0 舊定義：凍結
    assert R.ic_at("P", 50, "short", 3) is R.ic("P", 50, "short") and np.shares_memory(R.fwd_at("short", 0), R.B.a["FWD"])
    assert R.ic_report("P", 50, "short")[0, 0] == pytest.approx(1.0)                                       # 報表：配對


def test_pairwise_rank_ic_with_ties_and_holes():
    r = np.random.default_rng(5)
    Z, M, fwd = [], [], np.full((6, 80), np.nan)
    for i in range(6):
        z = np.round(r.normal(size=(80, 4)), 1).astype(np.float32)                                          # 很多同分
        m = r.random((80, 4)) < (.0, .2, .5, .0)
        z[:, 3] = .25                                                                                       # 常數
        fwd[i] = np.where(r.random(80) < .3, np.nan, np.round(r.normal(size=80), 1))
        Z.append(np.where(m, 0, z))
        M.append(m)
    out = optimize.paired_ic_matrix(optimize.PoolView([np.arange(80)] * 6, Z, M), fwd)
    for i in range(6):
        for j in range(3):
            a, b = pd.Series(np.where(M[i][:, j], np.nan, Z[i][:, j])), pd.Series(fwd[i])
            ok = a.notna() & b.notna()
            assert out[i, j] == pytest.approx(a[ok].rank().corr(b[ok].rank()), abs=1e-6)
    assert np.isnan(out[:, 3]).all()
    few = np.full((1, 80), np.nan)
    few[0, :9] = np.arange(9)
    assert np.isnan(optimize.paired_ic_matrix(optimize.PoolView([np.arange(80)], Z[:1], M[:1]), few)).all()


# ================================================================ P0-03 前段名單先固定
def _tops(monkeypatch, y, W=None, z=None):
    n = y.shape[1]
    B = NS(factors=["test"], meta={"factor_zh": ["x"]}, a={"CAP": np.ones((4, n)) * 100, "U": np.ones((4, n, 1))})
    R = NS(B=B, first_oos=0, holdout=2, S=4, H=lambda h: 5, cfg={"research": {"signal_step": 5}})
    v = NS(members=[np.arange(n)] * 4, Z=[np.arange(1, n + 1).reshape(-1, 1) if z is None else z] * 4)
    spec = NS(max_participation=1, capital=1, top_k=8, block_dtop=False)
    monkeypatch.setattr(E2, "base", lambda *_: (None, None, spec, v, W or [[1.0]] * 4))
    monkeypatch.setattr(E2, "labels", lambda *_: y)
    return E2.tops(R, {})["rows"][0]


def test_missing_winner_never_replaces_frozen_top(monkeypatch):
    """50 檔取前 5；第 50 名（分數最高）沒有報酬時，第 6 名（報酬 +25%）不能補上來。"""
    y = np.zeros((4, 50))
    y[:, 44], y[:, 0] = .25, .01
    a = _tops(monkeypatch, y)
    y[:, 49] = np.nan
    b = _tops(monkeypatch, y)
    assert a["dev_top"] == pytest.approx(-.0052) and b["dev_top"] == pytest.approx(-.26 / 49) and b["dev_missing"] == pytest.approx(.2) and a["dev_missing"] == 0


def test_todays_weights_and_weights_at_the_time_are_reported_separately(monkeypatch):
    y = np.tile(np.linspace(-.1, .1, 50), (4, 1))
    r = _tops(monkeypatch, y, W=[None, [0.0], [-1.0], [1.0]])
    assert r["dev_top"] > 0 and r["then_dates"] == 2 and r["then_top"] == pytest.approx(0, abs=1e-12)        # 當時一次做多、一次做空：抵銷
    assert r["holdout_dates"] == 2


# ================================================================ P0-01 證據分
def test_future_data_never_changes_development_grade():
    base = {"ic_dev": .05, "t_dev": 1.2, "ic_holdout": .04, "ic_1y": .03, "coverage": .6}
    g = {catalog.grade("t_high252", {**base, "t_all": t, "ic_all": i}, 1) for t in (-9, 0, 1.5, 9) for i in (-.1, .1)}
    assert len(g) == 1 and g.pop()[0] == 7
    assert catalog.grade("t_high252", {**base, "t_dev": 2.5, "t_all": 0}, 1)[0] == 8
    for h, d in _health().items():
        for k, s in d.items():
            assert "t_dev" in s and catalog.grade(k, s, REGISTRY[k].direction) == catalog.grade(k, {**s, "t_all": 99}, REGISTRY[k].direction)


def test_old_rule_changed_six_ten_and_eighteen_grades():
    n = {}
    for h, d in _health().items():
        old = {k: catalog.grade(k, {x: v for x, v in s.items() if x != "t_dev"}, REGISTRY[k].direction)[0] for k, s in d.items()}
        n[h] = sum(old[k] != catalog.grade(k, s, REGISTRY[k].direction)[0] for k, s in d.items())
    assert n == {"short": 6, "mid": 10, "long": 18}                                                        # RC16 第 3 節的數字，逐格重現


def test_current_industry_factors_are_marked_as_lookahead():
    assert {"f_rev_rel", "t_mom_secrel", "f_dy_rel", "t_ind_mom"} <= catalog.LOOKAHEAD
    s = _health()["mid"]["f_rev_rel"]
    assert "前視" in catalog.grade("f_rev_rel", s, 1)[1]


def test_second_grade_never_fills_in_missing_evidence():
    s = {"ic_dev": .05, "t_dev": 4, "ic_holdout": .04, "coverage": .9}
    v, why = catalog.grade2("t_high252", s, 1)
    assert v == 4.5 and "正式前瞻" in why and "條件增量" in why
    assert catalog.grade2("t_high252", s, 1, top=True, inc=True)[0] == 6.0 and catalog.grade2("f_rev_rel", s, 1)[0] == 2.5 and catalog.grade2("x", None, 1)[0] is None


# ================================================================ P0-05 缺件閘門
def _gate(w, lost, u, F):
    return b1c.gate(NS(a={"B1C_LOST": np.array([[lost]]), "U": np.array([[u]])}, factors=F), [np.asarray(w, np.float32)])[0, 0]


def test_gate_counts_missing_revenue_and_each_factor_once():
    F = ["f_rev_rel", "f_rev_accel", "t_rs120"]
    assert _gate([.15, .10, .75], b1c.SRC_REV, [0, 0, 1], F)                                               # 3.49.9 回傳 False
    assert not _gate([.15, .10, .75], b1c.SRC_INST, [0, 0, 1], F)                                          # 缺的是別的來源：不是因為營收缺件而沒有值
    G = ["f_garp", "k_hands", "t_rs120"]                                                                    # 兩個因子都用到兩個來源
    B = NS(a={"B1C_LOST": np.array([[15]]), "U": np.array([[[0, 0, 1]]])}, factors=G)
    assert b1c.missing_weight(B, [np.array([.10, .10, .80])])[0, 0] == pytest.approx(.20)                   # 只計一次，不是 0.40


@pytest.mark.parametrize("a,b,block", [(.15, .05, False), (.15, .0501, True), (.10, .0999, False), (.21, 0, True)])
def test_gate_boundary_is_strictly_more_than_twenty_percent(a, b, block):
    assert _gate([a, b, 1 - a - b], b1c.SRC_REV, [0, 0, 1], ["f_rev_rel", "f_rev_accel", "t_rs120"]) == block


def test_every_official_factor_has_a_known_source_or_only_needs_prices():
    price = {k for k in REGISTRY if k.startswith(("t_", "g_"))} | {"k_vp", "k_mw", "k_resilience", "f_dy", "f_dy_rel", "f_size", "f_bp_rc11", *b1c.FOREIGN}
    assert set(REGISTRY) == set(b1c.SOURCES) & set(REGISTRY) | price
    assert set(b1c.SOURCES) <= set(REGISTRY) and b1c.SOURCES["f_garp"] == b1c.SRC_REV | b1c.SRC_VALUE


def test_revenue_state_tells_late_from_young_from_source_failure():
    days = pd.bdate_range("2024-01-02", "2024-06-28")
    tick = ["1101", "1102", "1103", "1104"]
    ld = pd.DataFrame(np.tile([900.0, 900, 900, 100], (len(days), 1)), days, tick)
    rev = pd.DataFrame(1.0, index=[202401, 202402, 202403, 202404], columns=tick)
    rev.loc[202403, "1102"] = np.nan
    P = type("P", (), {"dates": days, "tickers": np.array(tick), "rev_m": rev, "__getitem__": lambda s, k: ld})()
    i = days.get_loc("2024-04-15")                                                                          # 三月營收 4/10 截止
    st = b1c.revenue_state(P, [i])[0]
    assert st.tolist() == [b1c.REV_OK, b1c.REV_LATE, b1c.REV_OK, b1c.REV_YOUNG]
    rev.loc[202403, ["1101", "1102", "1103"]] = np.nan                                                       # 整個月幾乎沒收到＝來源失敗
    st = b1c.revenue_state(P, [i])[0]
    assert st[:3].tolist() == [b1c.REV_NONE] * 3 and st[3] == b1c.REV_YOUNG
    P2 = type("P", (), {"dates": days, "tickers": np.array(tick), "rev_m": None, "__getitem__": lambda s, k: ld})()
    assert (b1c.revenue_state(P2, [i]) == b1c.REV_NONE).all()


# ================================================================ P0-06、P0-07 成本日曆、ETF 淨對淨
def test_cost_calendar_uses_the_first_day_strictly_after_the_list_date():
    from verification import cost_drag as CD
    days = pd.DatetimeIndex(["2026-10-30", "2026-11-02", "2026-11-03", "2026-11-04"])
    assert [CD.entry_day(days, d) for d in ("2026-10-30", "2026-10-31", "2026-11-02", "2026-11-04")] == [1, 1, 2, 4]
    with pytest.raises(ValueError):
        CD.entry_day(days, "2026-10-29")
    with pytest.raises(ValueError, match="2026-11-03"):
        CD.calendar(["2026-11-02", "2026-11-04"], ["2026-10-30"])
    r = CD.main()
    assert [r[h]["drag"] for h in ("short", "mid", "long")] == [-.0376, -.0113, -.0075]
    assert r == json.loads((ROOT / "docs/v3500/real/cost_drag.json").read_text(encoding="utf-8"))


def _etf(tick, p, days, amt=1e7):
    tb = [dict(ticker=k, type="國內股票", close=x, days=len(days), 成交額=1.0, 殖利率=np.nan) for k, x in zip(tick, p[-1])]
    return NS(a=dict(ETF_TR=p, ETF_OPEN=p, ETF_CLOSE=p, ETF_AMOUNT=p * amt), meta=dict(etf_tickers=tick, etf_days=days, etf_table=tb))


def test_identical_etfs_have_zero_difference():
    days = pd.bdate_range("2020-01-01", periods=400)
    p = np.tile(100 * np.cumprod(1 + np.random.default_rng(116).normal(0, .01, (400, 1)), axis=0), (1, 4))
    z = etfscore.validate(_etf(["0050", "B", "C", "D"], p, days), "short")["cats"]["市值型"]
    assert z["lists"] == 26 and z["vs_peer"]["mean"] == pytest.approx(0, abs=1e-15) and z["vs_0050"]["mean"] == pytest.approx(0, abs=1e-15)
    assert z["strict_peer"] == pytest.approx(-.00371) and z["strict_0050"] == pytest.approx(-.00371)        # 保守口徑另外保留、名稱寫清楚


def test_latest_and_validation_need_the_same_number_of_etfs_and_no_score_means_no_rank():
    tr = pd.DataFrame(100 * np.cumprod(1 + np.random.default_rng(1).normal(0, .01, (300, 4)), axis=0), columns=list("ABCD"))
    assert etfscore.pick(tr, 299, "mid", {"市值型": ["A", "B"]}, None) == {} and "市值型" in etfscore.pick(tr, 299, "mid", {"市值型": ["A", "B", "C"]}, None)
    assert [etfscore.n_top(n) for n in (3, 5, 8, 10, 40)] == [1, 2, 4, 5, 5]
    days = pd.bdate_range("2024-01-01", periods=300)
    p = tr.to_numpy()
    B = _etf(list("ABCD"), p, days)
    for r in B.meta["etf_table"]:
        r["大盤型"] = True
    B.a["ETF_TR"] = np.where(np.array([0, 0, 0, 1], bool)[None], np.nan, p)                                  # D 沒有任何含息淨值：算不出分數
    t = etfscore.latest(B, "mid")
    assert t.loc["D", "score"] != t.loc["D", "score"] and t.loc["D", "rank"] != t.loc["D", "rank"] and sorted(t.drop("D")["rank"]) == [1, 2, 3]


# ================================================================ P0-08 名稱與定義
def test_quarters_must_be_consecutive():
    q = [202304, 202401, 202402, 202403]
    f = pd.DataFrame([{"ticker": "1101", "yq": y // 100 * 10 + y % 100, "revenue": 100.0 * (y % 100), "gross": 30.0 * (y % 100), "op": 10.0 * (y % 100), "net": 10.0 * (y % 100)} for y in q])
    days = pd.bdate_range("2024-01-02", "2024-12-31")
    info = pd.DataFrame({"name": ["台泥"], "sector": ["水泥工業"]}, index=["1101"])
    P = NS(dates=days, tickers=np.array(["1101"]), fin=f, info=info)
    at = [days.get_loc("2024-08-20")]
    assert extra.quarterly(P, at)["q_core"][0, 0] == pytest.approx(1.0)
    P.fin = f[f["yq"] != 20241]                                                                               # 中間缺一季 → 不跨越
    assert np.isnan(extra.quarterly(P, at)["q_core"][0, 0])
    g = pd.DataFrame([{"ticker": "1101", "yq": y, "revenue": 100.0 * (y % 10), "gross": 30.0 * (y % 10), "op": 0.0 if y == 20241 else 10.0 * (y % 10), "net": 10.0 * (y % 10)} for y in (20231, 20232, 20233, 20234, 20241)])
    P.fin, t = g, [days.get_loc("2024-05-20")]
    assert extra.quarterly(P, t)["q_core"][0, 0] == pytest.approx(.5)                                          # 去年第四季＋今年第一季：本業只賺一半
    P.fin = g[g["yq"] != 20234]                                                                               # 少了去年第四季：舊版拿去年第三季和今年第一季相加得到 0.5；正確是沿用還在有效期內的上一個完整值
    assert extra.quarterly(P, t)["q_core"][0, 0] == pytest.approx(1.0)


@pytest.mark.parametrize("n,ok", [(4, False), (5, True), (6, True)])
def test_industry_relative_needs_five_names(n, ok):
    x = np.arange(12, dtype=float)[None]
    sec = np.array(["甲"] * n + ["乙"] * (12 - n))
    y = extra.industry_rel(x, sec, np.ones((1, 12), bool))
    assert np.isfinite(y[0, :n]).all() == ok and (not ok or np.median(y[0, :n]) == 0)


def test_news_cache_key_covers_thresholds_and_data_version():
    src = (ROOT / "kosto/watch.py").read_text(encoding="utf-8")
    k = src[src.index("    key = (id(B), len(B.days)"):].split("\n")[0]
    assert all(x in k for x in ("lookback", "window", "thr", 'B.meta.get("built")'))


# ================================================================ P0-09 區間
def _persistent(q, share, n, reps, seed):
    r = np.random.default_rng(seed)
    e = r.standard_t(5, (reps, n + q - 1)) * math.sqrt(3 / 5)
    y = np.lib.stride_tricks.sliding_window_view(e, q, axis=1).sum(2) / math.sqrt(q)
    u = r.normal(size=(reps, n))
    f = u.copy()
    for i in range(1, n):
        f[:, i] = .9 * f[:, i - 1] + math.sqrt(1 - .81) * u[:, i]
    return math.sqrt(1 - share) * y + math.sqrt(share) * f


def test_interval_stays_honest_when_risk_persists():
    X = _persistent(1, .5, 150, 250, 7)
    hit = {k: np.mean([lo <= 0 <= hi for lo, hi in (EV.block_ci(x, 1, boot=300, seed=i, overlap=True, robust=k) for i, x in enumerate(X))]) for k in (False, None)}
    assert hit[False] < .6 and hit[None] > .78                                                              # 3.49.9 的做法只蓋到約 47%


def test_interval_is_never_narrower_than_before():
    r = np.random.default_rng(2)
    for n, q in ((40, 1), (150, 4), (300, 12)):
        x = r.normal(size=n)
        a, b = EV.block_ci(x, q, overlap=True, robust=False), EV.block_ci(x, q, overlap=True)
        assert b[0] <= a[0] + 1e-12 and b[1] >= a[1] - 1e-12
    assert np.isnan(EV.block_ci(r.normal(size=6), 1, overlap=True)).all() and EV.block_ci(np.zeros(80), 1, overlap=True) == (0.0, 0.0)


def test_published_stress_table_covers_the_required_scenarios():
    t = _csv("docs/v3500/interval_stress.csv")
    assert len(t) == 30 and all(int(r["次數"]) >= 2000 for r in t) and {r["波動群聚"] for r in t} == {"0", "1"}
    long_ = [r for r in t if int(r["期數"]) >= EV.FIRM_N]
    assert min(float(r["新_涵蓋率"]) for r in long_) >= .85 and min(float(r["舊_涵蓋率"]) for r in long_) < .5
    assert max(float(r["新_假陽性"]) for r in long_) <= .08


def test_short_samples_only_describe_a_direction():
    assert not EV.firm(149, 1) and EV.firm(150, 12) and not EV.firm(150, 13)
    assert EV.reading(.1, .2, 300, 4, "好", "差", "分不出來") == "好" and EV.reading(-.1, .2, 300, 4, "好", "差", "分不出來") == "分不出來"
    s = EV.reading(.1, .2, 60, 4, "好", "差", "分不出來")
    assert "不下結論" in s and "不重疊 15 份" in s and EV.reading(np.nan, np.nan, 60, 4, "好", "差", "分不出來") == "分不出來"


# ================================================================ 四條新線與治理
def test_q16_weights_are_recomputed_from_the_real_development_t():
    d = _health()
    for h in ("short", "mid", "long"):
        for ks in lines350.FAM_Q[h]:
            a = np.array([1 + np.clip(d[h][k]["t_dev"], 0, 3) for k in ks])
            lo, hi = 0., 1.
            for _ in range(100):
                c = (lo + hi) / 2
                lo, hi = (c, hi) if np.minimum(c * a, .10).sum() < .25 else (lo, c)
            raw = 1e4 * np.minimum(hi * a, .10)
            bp = np.floor(raw + 1e-9).astype(int)
            bp[np.argsort(bp - raw, kind="stable")[:2500 - bp.sum()]] += 1
            assert [round(lines350.Q16[h][k] * 100) for k in ks] == bp.tolist()


def test_new_lines_are_normalised_and_differ_only_as_registered():
    for h in ("short", "mid", "long"):
        for k in ("Q-EQ", "Q16", "OPT-EHO"):
            w = lines350.weights(k, h)
            assert sum(abs(v) for v in w.values()) == pytest.approx(1) and set(w) - {"h_conc_res"} <= set(REGISTRY)
        assert set(lines350.weights("Q-EQ", h)) == set(lines350.weights("Q16", h))
        assert "t_rs120" not in lines350.weights("OPT-EHO", h) and "f_eps_yoy" not in lines350.weights("OPT-EHO", h)
    assert {f: round(sum(abs(v) for v in lines350.OPT[f].values())) for f in lines350.OPT} == {"short": 100, "mid": 100, "long": 100}


def test_kx_is_half_official_and_half_evidence():
    F = [*REGISTRY]
    w0 = np.zeros(len(F), np.float32)
    w0[F.index("t_rs120")], w0[F.index("f_rev_rel")] = 1.4, -.6                                               # B0 權重合計不是 1 也要先歸一
    view = optimize.PoolView([np.arange(3)], [np.zeros((3, len(F)), np.float32)])
    R = NS(B=NS(factors=F, a={}, meta={}), S=1, view=lambda *_: view)
    W, spec, v2 = lines350.build(R, "KX", "mid", "P", 300, "SPEC", [w0])
    o = lines350.weights("OPT-EHO", "mid")
    assert spec == "SPEC" and v2.Z[0].shape == (3, len(F) + 1) and np.abs(W[0]).sum() <= 1 + 1e-6
    assert W[0][F.index("t_rs120")] == pytest.approx(.35) and W[0][F.index("f_rev_rel")] == pytest.approx(-.15 + .5 * o["f_rev_rel"]) and W[0][-1] == pytest.approx(.5 * o["h_conc_res"])
    assert lines350.build(R, "KX", "mid", "P", 300, "SPEC", None) is None and lines350.build(R, "KX", "mid", "P", 300, "SPEC", [None])[0] == [None]


def test_cross_market_cap_and_rebirth_protocol():
    assert lines350.check_cap("新線", {"t_high252": .10, "t_mom120x20": .06, "f_ep": .84}) and lines350.check_cap("新線", {"t_high252": .10, "t_mom120x20": .05, "f_ep": .85}) is None
    for h in ("short", "mid", "long"):
        assert lines350.check_cap("OPT-EHO", lines350.weights("OPT-EHO", h)) is None and lines350.check_cap("Q16", lines350.weights("Q16", h)) is None
    ok = lines350.rebirth_ok
    assert not ok("2027-01-04", "2027-08-01", "W1", "W1", 99, "mid")[0] and not ok("2027-01-04", "2027-07-03", "W1", "W1b", 99, "mid")[0]
    assert not ok("2027-01-04", "2027-07-05", "W1", "W1b", 11, "mid")[0] and ok("2027-01-04", "2027-07-05", "W1", "W1b", 12, "mid")[0] and not ok("2027-01-04", "2027-07-05", "S", "Sb", 51, "short")[0]
    six = json.loads((ROOT / "kosto/data/us_round6.json").read_text(encoding="utf-8"))
    five = json.loads((ROOT / "kosto/data/us_round5.json").read_text(encoding="utf-8"))
    assert six["tests"] == 15 and six["supported"] == 0 and five["supported"] == 0 and {r["tw"] for r in six["factors"]} <= set(lines350.NOT_REPRODUCED)


def test_registry_has_every_new_line_and_the_corrected_reasons():
    reg = [json.loads(x) for x in (ROOT / "config/research_registry.jsonl").read_text(encoding="utf-8").splitlines() if x.startswith("{")]
    by = {r["variant_id"]: r for r in reg}
    assert len(by) == len(reg)
    for k in lines350.KEYS:
        it = next(w for w in watch.ITEMS if w["key"] == k)
        assert by[k]["counts_toward_N"] and by[k]["forward_start_date"] == it["since"] == lines350.SINCE and by[k]["preregistered_at"] < it["since"]
    for k in ("W17", "W19", "W20"):
        assert f"{k}.fix" in by and "更正" in next(w for w in watch.ITEMS if w["key"] == k)["why"]


def test_growth_weights_sum_to_one_for_display_and_config_stays_frozen():
    g = lines350.growth_norm(CFG)
    assert sum(g.values()) == pytest.approx(1.0, abs=1e-12) and sum(CFG["research"]["growth_hypothesis"].values()) == pytest.approx(.93)
    assert max(abs(g[k] - v / .93) for k, v in CFG["research"]["growth_hypothesis"].items()) < 2e-4


# ================================================================ 零成本候選
def test_smoothness_ranks_steady_risers_above_steady_fallers():
    """審查文件的式子會把「連續小跌」給最高分；這裡漲得平順最高、跌得平順最低。"""
    D = 160
    days = pd.bdate_range("2024-01-01", periods=D)
    r = np.zeros((D, 4))
    r[:, 0], r[:, 1] = .002, -.002
    r[::25, 2], r[::25, 3] = .06, -.06                                                                       # 幾天跳一大步、其他天沒動
    T = ["A", "B", "C", "E"]
    df = lambda x: pd.DataFrame(x, days, T)                                                                  # noqa: E731
    m = {"tradable": df(np.ones((D, 4), bool)), "ret": df(r), "gap": df(r / 2), "oc": df(r / 2), "amount": df(np.full((D, 4), 1e8)), "shares": df(np.full((D, 4), 1e7)), "volume": df(np.full((D, 4), 1e5))}
    P = type("P", (), {"dates": days, "tickers": np.array(T), "m": m, "__getitem__": lambda s, k: s.m[k]})()

    class Reg(dict):
        def __getitem__(self, k):
            return NS(func=lambda c: df(np.zeros((D, 4))))
    import kosto.factors as KF
    keep = KF.REGISTRY, KF.Ctx
    try:
        KF.REGISTRY, KF.Ctx = Reg(), lambda p: None
        f = extra.cheap(P, None, np.array([D - 1]), np.ones((1, 4), bool), np.array(["甲"] * 4))
    finally:
        KF.REGISTRY, KF.Ctx = keep
    s = f["n_smooth"][0]
    assert s[0] == 1 and s[1] == -1 and s[0] > s[2] > s[3] > s[1]
    assert f["n_overnight"][0, 0] < 0 < f["n_intraday"][0, 0] and np.isfinite(f["n_illiq"][0]).sum() == 4 and set(extra.NEW_350) == set(f)


# ------------------------------------------------------------------ T09 各條線實際押在哪裡、官方產業分類逐日紀錄
def test_influence_separates_written_weight_from_real_influence():
    from types import SimpleNamespace as NSp

    from kosto import influence as X
    r = np.random.default_rng(3)
    n = 400
    m = r.normal(size=n)
    pct = lambda x: (np.argsort(np.argsort(x)) / (n - 1) - .5).astype(np.float32)                         # noqa: E731
    Z = np.c_[pct(m + .2 * r.normal(size=n)), pct(m + .2 * r.normal(size=n)), pct(r.normal(size=n)), pct(r.normal(size=n))]
    F = ["t_rs120", "t_mom120x20", "f_rev_accel", "f_ep"]
    v = NSp(members=[np.arange(n)] * 3, Z=[Z] * 3)
    w = np.array([.25, .25, .25, .25])
    p = X.profile(v, [None, w, w], F, ["a", "b", "c"])
    a = p["avg"]
    i = X.FAMILIES.index
    assert len(p["daily"]) == 2 and sum(a["nominal"]) == pytest.approx(1, abs=1e-3) and sum(a["actual"]) == pytest.approx(1, abs=1e-3)
    assert a["nominal"][i("動能")] == pytest.approx(.5) and a["actual"][i("動能")] > .62                       # 兩個動能因子同方向，影響力比權重大
    assert a["eff_n"] == pytest.approx(4) and a["max"] == pytest.approx(.25)
    base = {k: (np.arange(n), q) for k, (_, q) in p["_scores"].items()}
    q = X.profile(v, [None, w, np.array([0, 0, 1., 0])], F, ["a", "b", "c"], base)
    assert q["daily"][0]["overlap"] == 8 and q["daily"][0]["corr"] == 1.0 and q["daily"][1]["corr"] < .7
    assert X.one(Z, np.zeros(4), np.zeros(4, int)) is None and X.profile(v, [None] * 3, F, ["a", "b", "c"]) == {}
    x = {"families": list(X.FAMILIES), "h": {"mid": {"B0": {"daily": p["daily"]}}}}
    assert len(X.rows(x)) == 2 and set(X.rows(x)[0]) >= {"名目_動能", "實際_動能", "前八名和B0重疊"}


def test_family_names_do_not_call_anti_lottery_momentum():
    from kosto.plates import family_of
    assert family_of("t_max20") == family_of("t_limitup20") == family_of("t_lowvol") == "規模與波動" and family_of("t_ma_gap") == family_of("t_rs120") == "動能"


def test_sector_log_keeps_first_sight_and_rebuilds_any_day():
    from kosto import sectorlog as SL
    a = SL.update(None, ["1101", "2330"], ["水泥", "半導體"], "2026-12-28")
    b = SL.update(a, ["1101", "2330", "6999"], ["水泥", "電子", "生技"], "2026-12-29")
    c = SL.update(b, ["1101", "2330"], ["水泥", "電子"], "2026-12-30")
    assert SL.update(c, ["1101"], ["改寫"], "2026-12-30") == c and SL.update(c, ["1101"], ["改寫"], "2026-12-29") == c          # 已經記過的日子不改寫
    assert SL.at(c, "2026-12-28") == {"1101": "水泥", "2330": "半導體"} and SL.at(c, "2026-12-29")["2330"] == "電子" and "6999" not in SL.at(c)
    assert SL.at(c, "2026-12-27") is None                                                                    # 開始記錄以前＝不知道，不拿後來的頂替
    assert SL.check(c) == [] and SL.summary(c)["moved"] == 2 and "full" not in c[1]
    bad = json.loads(json.dumps(c, ensure_ascii=False))
    bad[1]["set"]["2330"] = "半導體"
    assert SL.check(bad)
    from kosto import vault as VT
    assert VT.counts({"sector_log": c})["sector_log"] == 3 and "sectorlog.update" in (ROOT / "cli.py").read_text(encoding="utf-8")


def test_upgrade_recomputes_the_optional_research_once():
    """升級後在同一個資料日手動重跑：以前會沿用舊版算好的選用研究，新章節要等下一個交易日。"""
    import importlib.util
    from kosto import __version__
    sp = importlib.util.spec_from_file_location("kosto_cli_350", ROOT / "cli.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    old = {"extras": {"date": "2026-12-25", "complete": True}}
    assert m.upgraded(old) and m.upgraded({"extras": {**old["extras"], "version": "3.49.9"}}) and not m.upgraded({"extras": {**old["extras"], "version": __version__}}) and not m.upgraded({})
    src = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert src.index('if ex["fresh"] and upgraded(prev_res)') < src.index("已完整算過、名單沒變") and "influence" in m.EXTRA_KEYS
