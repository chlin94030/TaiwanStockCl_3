"""3.51.0 分族、登錄資格、評分器、美股鎖名、完整權重表、逐項移除、第二份審查的邊界問題（RC17 5～8 節與工單 05、07～09、11；NEW-P1-01～P2-09）。"""
import contextlib
import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kosto import catalog as C, gauges as GA, influence as INF, lines350 as L, loop as LP, sectorlog as SL, ta
from kosto import kostolany  # noqa: F401
from kosto.factors import REGISTRY

ROOT = Path(__file__).resolve().parents[1]


def script(name, sub="verification"):
    s = importlib.util.spec_from_file_location(name + "_t", ROOT / sub / f"{name}.py")
    m = importlib.util.module_from_spec(s)
    sys.path.insert(0, str(ROOT / sub))
    s.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- 分族
def test_residual_momentum_is_momentum_not_chips():
    """3.50.0 把 t_rmom240 記成籌碼，Q16 因此憑空出現 7～9% 的籌碼。"""
    f = ["t_rmom240", "h_conc_res", "t_max20", "t_lowidio_rc11", "k_paid"]
    assert [INF.FAMILIES[i] for i in INF._fam(f)] == ["動能", "籌碼", "規模與波動", "規模與波動", "籌碼"]


@pytest.mark.parametrize("key", ["Q16", "Q-EQ"])
@pytest.mark.parametrize("h", ["short", "mid", "long"])
def test_four_family_lines_are_a_quarter_each_with_no_chips(key, h):
    from kosto.families import share
    s = share(L.weights(key, h))
    assert s["籌碼"] == 0 and all(abs(s[k] - .25) < 1e-9 for k in ("動能", "營收", "估值獲利", "規模與波動"))


def test_every_factor_has_a_family_and_unknown_ones_fail():
    from kosto import extra, families as F
    assert not [k for k in [*REGISTRY, *extra.NAMES] if k not in F.FAMILY]
    with pytest.raises(KeyError, match="不在對照表"):
        F.of("t_new_thing")
    with pytest.raises(KeyError):
        INF._fam(["x_unknown"])                                                             # 3.50.0：默默算成籌碼
    with pytest.raises(ValueError, match="g_us_beta"):
        INF._fam(["g_us_beta", "t_rs120"], [.1, .9])                                        # 停用的連動族有了權重也要失敗


def test_attribution_never_changes_the_score():
    r = np.random.default_rng(0)
    Z, w = r.normal(size=(50, 3)), np.array([.5, .3, .2])
    a, b = INF.one(Z, w, INF._fam(["t_rs120", "t_rmom240", "f_ep"])), INF.one(Z, w, INF._fam(["t_rs120", "c_trust5", "f_ep"]))
    assert np.allclose(a["score"], Z @ w) and np.allclose(a["score"], b["score"])
    d = INF.dropped(a["parts"], a["score"], 8)
    assert len(d) == 5 and d[INF.FAMILIES.index("籌碼")] == 0 and d[0] > 0


# ---------------------------------------------------------------- 登錄資格
W = {"t_high252": .10, "t_mom120x20": .06, "f_ep": .84}


def test_a_line_over_the_limit_cannot_enter_the_registry():
    """RC17：把超限的規格直接加進登錄表，3.50.0 的 registry_check 照樣說沒問題。"""
    old = LP.load_registry()
    seen = LP.registry_check(old, [])["seen"]
    kx = next(r for r in old if r["variant_id"] == "KX")
    assert LP.registry_check(old, seen)["ok"]
    r = LP.registry_check([*old, {**kx, "variant_id": "TRY", "weights": W}], seen)
    assert not r["ok"] and "超過" in r["blocked"][0]["why"]
    ok = LP.registry_check([*old, {**kx, "variant_id": "TRY2", "weights": {"f_ep": .5, "f_rev_accel": .5}}], seen)
    assert ok["ok"]


def test_a_renamed_version_of_the_same_factor_still_counts():
    """第二份審查 NEW-P1-02：t_lowidio 換成 t_lowidio_rc11 就繞過 15%。"""
    assert L.check_cap("TRY", {"t_high252": .10, "t_lowidio_rc11": .06, "f_ep": .84})
    sh = {(k, h): round(L.cross_share(L.weights(k, h)), 4) for k in ("OPT-EHO", "Q-EQ", "Q16") for h in ("short", "mid", "long")}
    assert [sh[("OPT-EHO", h)] for h in ("short", "mid", "long")] == [.22, .24, .24] and sh[("Q-EQ", "mid")] == .25 and (sh[("Q16", "mid")], sh[("Q16", "long")]) == (.2516, .2682)


def test_exceptions_are_tied_to_the_registered_weights():
    from kosto import gatekeeper as G
    assert all(L.exempt(k) for k in L.KEYS)
    w = L.weights("Q16", "mid")
    assert L.check_cap("Q16", w) is None and L.check_cap("Q16", {**w, "t_high252": w["t_high252"] + .05})
    kx = {"variant_id": "Q16", "kind": "line", "counts_toward_N": True, "preregistered_at": "2026-12-25", "weights": {"mid": {**w, "t_high252": .2}}}
    x = G.check(kx)
    assert x["state"] == "blocked" and "內容改了就失效" in x["why"]


def test_exempt_and_retired_lines_are_watched_but_never_promoted():
    from kosto import gatekeeper as G
    r = {x["id"]: x for x in G.review(LP.load_registry())}
    assert {k: r[k]["state"] for k in ("KX", "OPT-EHO", "Q16", "Q-EQ", "W19", "W20")} == {"KX": "exempt", "OPT-EHO": "exempt", "Q16": "exempt", "Q-EQ": "exempt", "W19": "retired", "W20": "retired"}
    assert not any(r[k]["promotable"] for k in ("KX", "OPT-EHO", "Q16", "Q-EQ", "W19", "W20", "W17")) and not [x for x in r.values() if x["state"] == "blocked"]


def test_unknown_stopped_and_reused_ids_are_blocked():
    from kosto import gatekeeper as G
    from kosto import watch
    rows = LP.load_registry()
    keys = [it["key"] for it in watch.ITEMS]
    can, log = G.allowed(rows, keys)
    assert can == set(keys) and not log
    can, log = G.allowed(rows, [*keys, "NOBODY"])
    assert "NOBODY" not in can and log[0]["why"] == "登錄表裡沒有這條線"
    kx = next(r for r in rows if r["variant_id"] == "KX")
    assert G.review([kx, {**kx, "weights": {"f_ep": 1.0}}])[1]["state"] == "blocked"
    stop = {"W1": {"at": "2027-01-04", "lists": {"mid": 12}}}
    new = {"variant_id": "W1b", "rebirth_of": "W1", "kind": "line", "counts_toward_N": True, "preregistered_at": "2027-03-01", "h": "mid", "weights": {"f_ep": 1.0}}
    assert G.check(new, stop)["state"] == "blocked" and G.check({**new, "preregistered_at": "2027-07-05"}, stop)["state"] == "ok"


# ---------------------------------------------------------------- 第三版證據分
FULL = {"ic_dev": .05, "t_dev": 3.1, "ic_holdout": .04, "asof": "2026-12-15", "file": "x"}
BEST = {"pool": {"上市": .99, "上櫃": .97}, "front": True, "inc": True, "friction": True, "fwd": {"n": 12, "need": 12, "net_ok": True, "fills_ok": True}}


@pytest.mark.parametrize("k,s,ev,want", [("t_ind_mom", None, None, 0), ("t_rs120", FULL, {**BEST, "friction": None, "fwd": None}, 6), ("t_rs120", FULL, {**BEST, "fwd": {"n": 12, "need": 12, "net_ok": True}}, 9), ("t_rs120", FULL, BEST, 10)])
def test_the_scorer_can_actually_reach_every_level(k, s, ev, want):
    """3.50.0 的第二版就算全部通過也只能到 6 分。"""
    assert C.grade3(k, s, 1, ev)[0] == want


def test_nothing_is_scored_without_evidence_and_the_denominator_stays_ten():
    c = C.components("t_rs120", FULL, 1, {})
    assert sum(x["滿分"] for x in c) == 10 and [x["狀態"] for x in c] == ["已驗", "待證", "已驗", "待證", "待證"] and all(x["原因"] for x in c)
    assert C.components("t_rs120", {**FULL, "t_dev": None, "t_all": 9.0}, 1, {})[2]["實得"] is None     # 沒有開發期自己的 t，不退回全期 t
    assert C.components("t_rs120", FULL, 0, {})[2]["實得"] == 0                                        # 方向由資料決定，不給穩定分
    f = C.components("t_rs120", FULL, 1, {**BEST, "fwd": {"n": 11, "need": 12, "net_ok": True, "fills_ok": True}})[4]
    assert f["實得"] == 0                                                                             # 份數不夠，後面兩項不能先拿
    assert C.components("t_rs120", FULL, 1, {"pool": {"上市": .99, "上櫃": .60}})[1]["實得"] == 0
    assert not C.grade3("t_rs120", FULL, 1, {**BEST, "inc": False})[2] and not C.grade3("f_rev_rel", FULL, 1, BEST)[2] and C.grade3("t_rs120", FULL, 1, BEST)[2]


def test_the_shipped_scores_match_the_scorer():
    t = pd.read_csv(ROOT / "docs/v3580/score_components.csv", encoding="utf-8-sig")
    c = pd.read_csv(ROOT / "docs/v3580/factors/catalog.csv", encoding="utf-8-sig").set_index("id")
    assert set(t["因子"]) == set(REGISTRY) and len(t) == 73 * 3 * 5 and set(t["狀態"]) == {"已驗", "待證"}
    m = t[t["期間"] == "中線"].groupby("因子")["實得"].sum()
    assert all(abs(m[k] - c.at[k, "證據分三版"]) < 1e-9 for k in REGISTRY) and t[(t["欄"] == "正式前瞻")]["實得"].isna().all()


# ---------------------------------------------------------------- 驗證報告匯入
def health(n=40, seed=0, flip=False):
    from kosto import vreport as VR
    r, ks = np.random.default_rng(seed), list(REGISTRY)[:n]
    rows = []
    for z in ("短線", "中線", "長線"):
        for k in ks:
            x = r.normal(0, .03)
            rows.append({"期間": z, "factor": k, "ic_all": x, "t_all": 1.0, "ic_dev": x, "t_dev": 1.0, "ic_holdout": x, "ic_1y": (-x if flip else x) + r.normal(0, .001), "t_1y": 1.0, "weight": 0.0})
    d = pd.DataFrame(rows)
    return d, pd.DataFrame([{"表": "因子健康", "結構版本": VR.HEALTH_SCHEMA, "順序指紋": VR.health_print(d), "內容指紋": VR.health_row_print(d)}])


def test_a_report_is_accepted_by_its_structure_not_by_a_correlation():
    T = script("factor_table")
    d, m = health()
    assert T.accept(d, m) == []
    d2, m2 = health(flip=True)                                                                         # 真的風格反轉：相關很低，但結構正確 → 收下並提醒
    assert len(T.accept(d2, m2)) == 3
    bad = d.copy()
    bad["ic_1y"] = bad["ic_1y"].to_numpy()[::-1]                                                       # 欄位貼錯列 → 指紋不符
    for x, meta in ((bad, m), (d.iloc[::-1], m), (d, None), (d.drop(columns="t_dev"), m), (d, m.assign(結構版本=1)), (d.replace({"t_rs120": "t_what"}), m)):
        with pytest.raises(SystemExit):
            T.accept(x, meta)
    assert T.accept(d, None, realigned=True) == []


def test_the_app_report_ships_the_fingerprint():
    from kosto import vreport as VR
    d, _ = health()
    s = (ROOT / "kosto/vreport.py").read_text(encoding="utf-8")
    assert 'S["資料結構"]' in s and VR.HEALTH_SCHEMA == 2
    x = d.copy()
    x.loc[0, "ic_1y"] += .01
    assert VR.health_row_print(x) != VR.health_row_print(d) and VR.health_print(x) == VR.health_print(d)


# ---------------------------------------------------------------- 字典
def test_every_dictionary_row_points_at_code_or_says_why_not():
    t = pd.read_csv(ROOT / "docs/v3580/factors/factor_registry.csv", encoding="utf-8-sig", dtype=str).fillna("")
    c = pd.read_csv(ROOT / "docs/v3580/factors/catalog.csv", encoding="utf-8-sig")
    assert len(t) == len(c) >= 430 and t["factor_id"].is_unique and not t["code_ref"].str.contains("見總表").any() and (t["code_ref"] != "").all()
    has = t["module"] != ""
    for r in t[has].itertuples():
        f, n = r.code_ref.rsplit(":", 1)
        ln = (ROOT / f).read_text(encoding="utf-8").splitlines()[int(n) - 1]
        assert r.function.split(".")[-1] in ln or ln.startswith("@") or r.factor_id in ln, r.factor_id
        assert r.formula_fingerprint, r.factor_id
    assert t[~has]["code_ref"].str.contains("只有想法或缺資料|協定 docs/").all()
    by = t.set_index("factor_id")
    assert by.at["t_rs120", "used_for_ranking"] == by.at["t_rs120", "used_for_explain"] == "是" and by.at["Q16", "parent_ids"].count(";") >= 11 and by.at["KX_mix", "parent_ids"] == "B0;OPT_EHO"


# ---------------------------------------------------------------- 綜合 IC
def test_missing_factors_stay_in_the_denominator():
    t = pd.read_csv(ROOT / "kosto/data/composite_ic.csv", encoding="utf-8-sig").set_index(["期間", "版本"])
    r = t.loc[("中線", "KX")]
    k = "歷史留出｜同族 0.6、跨族 0"
    assert r["沒有真實 IC 的權重"] == .05 and "h_conc_res" in r["沒有真實 IC 的因子"] and r[k] < r[k + "｜缺項拿掉（舊）"] and r[k + "｜缺項 −0.05"] < r[k] < r[k + "｜缺項 +0.05"] and "三期共用" in r["相關是假設的"]


# ---------------------------------------------------------------- 美股鎖名
def demo(missing: bool):
    t, n = 66, 120
    idx = pd.bdate_range("2016-01-01", periods=t)
    px = np.full((t, n), 100.0)
    px[61, 107] = 130.0
    C0 = px.copy()
    if missing:
        px[1, 119] = np.nan
    ctl = [pd.DataFrame(np.random.default_rng(9 + k).normal(size=px.shape)) for k in range(4)]
    return ctl, pd.DataFrame(True, index=idx, columns=range(n)), px, C0, np.tile(np.arange(n), (t, 1))


def test_a_missing_future_price_does_not_change_who_was_picked(monkeypatch):
    """RC17 的反例：第 1 名隔天缺開盤價，3.50.0 讓第 13 名（漲 30%）遞補，前一成減母池從 −0.250% 變成 +2.248%。"""
    six = script("us_round6", "scripts")
    monkeypatch.setattr(six, "REP", {k: ("2016-01-01", None) for k in ("a", "b", "c", "全期")})
    got = []
    for m in (False, True):
        ctl, pool, px, C0, X = demo(m)
        with contextlib.redirect_stdout(io.StringIO()), np.errstate(all="ignore"):
            got.append(six.study({"SMOOTH": X}, ctl, pool, px, C0, 0)[-1]["全期"])
    assert got[0]["top"] == got[1]["top"] == -0.0025 and got[1]["miss"] == 1 and got[1]["cover"] < 1


def test_lock_uses_only_the_signal_day_and_a_fixed_tie_rule():
    from kosto.us import locked as K
    s = np.r_[np.zeros(95), np.ones(25), np.nan]
    pool, front = K.lock(s, np.ones(121, bool))
    assert len(pool) == 120 and front.tolist() == list(range(95, 107))                                # 同分照欄位順序，人數固定一成，不會全收
    y, st = K.outcomes(np.array([[np.nan, 100, 100], [100, np.nan, 120.0]]), np.array([[100, 100, 100], [100, 80, 120.0]]), 0, 1)
    assert st.tolist() == [1, 2, 0] and y.tolist() == pytest.approx([0, -.2, .2])                      # 沒開盤價＝現金；中途下市＝最後收盤


def test_the_rerun_keeps_the_verdict_and_the_old_numbers():
    b = pd.read_csv(ROOT / "docs/v3510/us_universe_bridge.csv", encoding="utf-8-sig")
    assert len(b) == 27 and b["差"].abs().max() < 1e-4 and not b["支持_鎖名後"].any() and not b["支持_3.50.0"].any() and (b["資金覆蓋"] > .999).all() and not (b["美元下"] > 0).any()
    assert b[b["因子"] == "VOLCV"]["代理測試的差異"].str.contains("發行股數").all()


# ---------------------------------------------------------------- 第二份審查的邊界問題
def test_a_par_value_split_is_adjusted_and_flagged():
    """面額 10 元改 1 元：參考價是前一天的 0.1 倍。3.50.0 默默丟掉，畫成 −90% 崩跌。"""
    c, r = np.array([100.0, 100, 10, 10.2]), np.array([np.nan, 100, 10, 10])
    k = ta.adjust_factor(c, r)
    assert np.allclose(c * k, [10, 10, 10, 10.2])
    df = pd.DataFrame({"close": c, "ref": r}, index=pd.bdate_range("2026-12-01", periods=4))
    assert ta.big_moves(df) == [{"day": "2026-12-03", "f": pytest.approx(.1), "used": True}]
    bad = np.array([np.nan, 100, .5, 10])
    assert np.allclose(ta.adjust_factor(c, bad)[:2], ta.adjust_factor(c, np.array([np.nan, 100, 100, 10]))[:2]) and not ta.big_moves(df.assign(ref=bad))[0]["used"]


def test_ic_without_a_missing_mask_refuses_to_guess():
    from kosto.optimize import PoolView, paired_ic_matrix
    r = np.random.default_rng(0)
    z, y = r.normal(size=(40, 2)).astype(np.float32), r.normal(size=(1, 40))
    with pytest.raises(ValueError, match="assume_complete"):
        paired_ic_matrix(PoolView([np.arange(40)], [z]), y)
    a = paired_ic_matrix(PoolView([np.arange(40)], [z]), y, assume_complete=True)
    assert np.allclose(a, paired_ic_matrix(PoolView([np.arange(40)], [z], [np.zeros((40, 2), bool)]), y))


def test_calendar_warns_before_it_runs_out():
    from kosto import sessions as S
    assert S.calendar_state("TW", "2026-12-26 10:00")["level"] == "ok" and S.calendar_state("TW", "2027-10-01 10:00")["level"] == "soon"
    x = S.calendar_state("TW", "2028-01-03 10:00")
    assert x["level"] == "out" and "2028" in x["text"] and S.calendar_state("US", "2028-01-03 10:00")["level"] == "ok"


def test_offsite_rows_check_the_hash_even_under_python_o(tmp_path):
    import subprocess
    f = tmp_path / "b.jsonl"
    f.write_text('{"date":"2026-12-01","sha256":"xyz","where":"a"}\n{"date":"2026-12-02","sha256":"' + "a" * 64 + '","where":"b"}\n', encoding="utf-8")
    assert [r["where"] for r in GA.offsite_rows(f)] == ["b"]
    o = subprocess.run([sys.executable, "-O", "-c", f"from pathlib import Path; from kosto import gauges as G; print(len(G.offsite_rows(Path({str(f)!r}))))"], cwd=ROOT, capture_output=True, text=True)
    assert o.stdout.strip() == "1", o.stderr[-300:]


def test_sector_log_keeps_the_full_hash_and_explains_skips():
    a = SL.update([], ["1", "2"], ["甲", "乙"], "2026-12-28")
    assert len(a[0]["sha"]) == 64 and SL.check(a) == []
    old = [{**a[0], "sha": a[0]["sha"][:16]}]
    assert SL.check(old) == [] and SL.check([{**old[0], "sha": "0" * 16}]) == ["2026-12-28"]
    assert SL.skipped(a, "2026-12-28") == "2026-12-28 已經記過了" and "還早" in SL.skipped(a, "2026-12-27") and SL.skipped(a, "2026-12-29") == ""


def test_the_interval_can_be_asymmetric():
    from kosto.evidence import fixed_b_ci
    x = np.random.default_rng(1).normal(0, 1, 200)
    a, b = fixed_b_ci(x, (.05, .95)), fixed_b_ci(x, (.05, .975))
    m = x.mean()
    assert m - a[0] == pytest.approx(a[1] - m) and b[0] == pytest.approx(a[0]) and b[1] > a[1]           # 3.50.0：只看上緣，左右一起放寬
    assert np.isnan(fixed_b_ci(x, (.01, .95))[0])


def test_the_daily_model_reports_both_conventions_without_loosening_the_gate():
    from kosto import daily_model as DM
    t = [{"net": .01, "stress": .008, "bench": .006, "diff": .004, "diff_net": .008, "fills": 1, "legs": [1], "abstain": False}, {"net": .0, "stress": -.002, "bench": .002, "diff": -.002, "diff_net": .002, "fills": 1, "legs": [1], "abstain": False}]
    s = DM.summarize(t)
    assert s["mean"] == pytest.approx(.001) and s["mean_net"] == pytest.approx(.005) and s["win"] == .5 and s["win_net"] == 1.0 and s["lower_net"] > s["lower"]


def test_missing_valuation_covers_the_new_book_value_factor():
    from kosto import b1c
    assert b1c.SOURCES["f_bp_rc11"] == b1c.SOURCES["f_bp"]


def test_the_handover_note_describes_the_etf_fields_correctly():
    s = (ROOT / "KOSTO_3510_Claude.md").read_text(encoding="utf-8")
    assert "`vs_peer`、`vs_0050` 兩邊都扣成本" in s and "`strict_peer`、`strict_0050` 只扣策略那一邊" in s
