"""v3.49.8 停用線、試行上限、折減夏普、過度擬合機率、歷史變體回補、開盤前封存與開盤後檢驗。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import gapcast as G
from kosto import verdicts as V

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 多重試驗
def test_trials_count_registry_plus_history():
    t = V.trials()
    reg = [json.loads(x) for x in (ROOT / "config/research_registry.jsonl").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    his = [json.loads(x) for x in (ROOT / "config/history_variants.jsonl").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    assert t["lines"] == sum(bool(x.get("counts_toward_N")) and x.get("kind") == "line" for x in reg) >= 43
    assert t["history_all"] == len(his) >= 300 and t["n"] == t["lines"] + t["history_tw"]
    assert len({(x["version"], x["target"], x["id"]) for x in his}) == len(his)                    # 不重複灌水
    assert all((ROOT / x["doc"]).is_file() for x in his)                                            # 每一筆都指得到原協議


def test_deflated_falls_with_trials_and_pure_noise_does_not_pass():
    r = np.random.default_rng(3)
    X = r.normal(0, .01, (1500, 60))
    best = X[:, X.mean(0).argmax()]
    assert V.deflated(best, 1)["dsr"] > .9 > V.deflated(best, 60)["dsr"]                            # 只看一條會以為顯著，扣掉 60 次試驗就不是
    assert V.deflated(best, 1800)["dsr"] < V.deflated(best, 60)["dsr"]
    assert V.deflated(best[:30], 5)["dsr"] is None


def test_pbo_half_for_noise_low_for_real_edge():
    r = np.random.default_rng(5)
    X = r.normal(0, .01, (1280, 30))
    a = V.pbo(X)
    X[:, 7] += .002
    b = V.pbo(X)
    assert a["pbo"] > .25 and b["pbo"] < .05 and a["splits"] == 12870
    assert V.pbo(X[:, :2])["pbo"] is None and V.pbo(X[:100])["pbo"] is None


def test_multiplicity_dedups_identical_lines():
    r = np.random.default_rng(1)
    d = pd.bdate_range("2021-01-04", periods=700)
    nav = lambda x: pd.Series(np.exp(np.cumsum(x)), index=d)                                        # noqa: E731
    b, base = r.normal(0, .01, 700), r.normal(0, .012, 700)
    m = V.multiplicity({"X1": nav(base), **{f"L{i}": nav(base + r.normal(0, .004, 700)) for i in range(5)}}, nav(base), nav(b), {"n": 100, "n_strict": 1800})
    assert m["lines"] == 6 and m["b0"]["dsr"] >= m["b0_strict"]["dsr"] and 1 <= m["rank_b0"] <= 6


# ---------------------------------------------------------------- 停用線
def test_kill_waits_for_checkpoint_and_ignores_early_look():
    bad = [-.03] * 11
    k = V.kill("mid", bad, 20)
    assert k["state"] == "還沒到檢查點" and not k["lines"][0]["hit"]
    x = np.r_[np.full(12, -.03) + np.linspace(-.005, .005, 12), [.5] * 11]                          # 第 13～23 份再好，也要等下一個檢查點
    assert V.kill("mid", x, 20)["state"] == "退回基準"


def test_kill_needs_ci_level_and_both_halves():
    r = np.random.default_rng(2)
    assert V.kill("mid", r.normal(-.002, .06, 12), 20)["state"] == "延長觀察"                        # 區間跨 0
    one = np.r_[np.full(6, -.09) + np.linspace(-.01, .01, 6), np.full(6, .001)]
    k = V.kill("mid", one, 20)
    assert k["state"] != "退回基準" and "不一致" in k["lines"][0]["text"]                            # 只有一半是壞的不算
    small = np.full(12, -.001) + np.linspace(-1e-4, 1e-4, 12)
    assert V.kill("mid", small, 20)["state"] == "延長觀察"                                          # 顯著但年化只差 1.2%，沒過 −5% 的門檻


def test_kill_immediate_for_dirty_data_and_floor_and_cost():
    assert V.kill("mid", [], 20, dirty=["封存鏈斷裂"])["state"] == "停用"
    assert V.kill("mid", [], 20, floor_hit=True)["state"] == "停用"
    f = {"n": 80, "slip_real": .0035, "slip_assumed": .001, "net": -.01}
    assert V.kill("mid", [], 20, fills=f)["state"] == "退回基準"
    assert V.kill("mid", [], 20, fills={**f, "n": 59})["state"] == "還沒到檢查點"
    assert V.kill("mid", [], 20, monthly_ic=[-.01] * 10 + [.02] * 2)["state"] == "人工檢視"


# ---------------------------------------------------------------- 試行上限
def test_cap_is_zero_without_evidence_and_climbs_only_with_it():
    ok6 = {k: True for k in V.SIX}
    assert V.pilot_cap([], 20)["cap"] == 0
    assert V.pilot_cap([], 20, pilot_opt_in=True)["cap"] == .05
    good = np.random.default_rng(0).normal(.03, .02, 26)
    assert V.pilot_cap(good[:12], 20)["cap"] == .10                                                 # 一個檢查點
    assert V.pilot_cap(good, 20, robust=ok6)["cap"] == .25
    assert V.pilot_cap(good, 20, robust={**ok6, "滑價加倍": False})["cap"] == .10                   # 六項有一項沒過就停在上一級
    assert V.pilot_cap(good, 20, robust=ok6, confirmed=True)["cap"] == .40
    assert V.pilot_cap(good, 20, robust=ok6, confirmed=True, killed=True)["cap"] == 0


def test_cap_binds_on_the_smallest_limit():
    x = V.pilot_cap([], 20, pilot_opt_in=True, stress_room=.02)
    assert x["cap"] == .02 and x["binding"] == "壓力後餘裕"


def test_posterior_shrinks_small_samples():
    a, b = V.posterior([.05, .06, .04], 20), V.posterior([.05, .06, .04] * 10, 20)
    assert 0 < a["mean_yr"] < b["mean_yr"] < b["raw_mean_yr"] and a["p_positive"] < b["p_positive"]


def test_robust_six_missing_counts_as_failed():
    assert not any(V.robust_six({}).values()) and len(V.robust_six({})) == 6


# ---------------------------------------------------------------- 開盤前封存
STOCKS = {str(1100 + i): {"beta": .1 + .01 * i, "group": "晶圓代工"} for i in range(40)}
MODEL = {"asof": "2026-12-22", "link": {"stocks": STOCKS, "gbeta": {"晶圓代工": .3}}}


def _q(day="2026-12-22", **k):
    return {x: {"chg": c, "bar_date": day} for x, c in {"SOX": .02, "IXIC": .01, "GSPC": .008, "TSM": .015, **k}.items()}


def test_seal_first_valid_wins_and_late_or_stale_is_kept_but_not_formal():
    a = G.seal([], MODEL, _q("2026-12-21"), "2026-12-23", "2026-12-23 05:43")
    assert not a[0]["formal"] and "2026-12-22" in a[0]["why"]                                       # 美股資料日還是前天
    a = G.seal(a, MODEL, _q(), "2026-12-23", "2026-12-23 06:13")
    assert a[1]["formal"] and a[1]["prev"] == a[0]["sha"] and len(a[1]["stocks"]) == 40
    assert G.seal(a, MODEL, _q(SOX=-.05), "2026-12-23", "2026-12-23 06:38") == a                     # 已有正式封存就不再寫
    late = G.seal([], MODEL, _q(), "2026-12-23", "2026-12-23 08:55")
    assert not late[0]["formal"] and "08:55" in late[0]["why"]
    assert not G.seal([], MODEL, {}, "2026-12-23", "2026-12-23 05:43")[0]["formal"]


def test_seal_chain_detects_edit():
    a = G.seal([], MODEL, _q(), "2026-12-23", "2026-12-23 05:43")
    a = G.seal(a, MODEL, _q("2026-12-23"), "2026-12-24", "2026-12-24 05:43")
    assert G.intact(a) and all(x["formal"] for x in a)
    a[0]["stocks"]["1100"][1] = .9
    assert not G.intact(a)


def test_us_session_before_skips_weekend_and_holiday():
    assert G.us_session_before("2026-12-28") == "2026-12-24"                                        # 週一台股：週五是聖誕節，最後一個美股交易日是 12/24
    assert G.us_session_before("2026-12-23") == "2026-12-22"


class _B:
    pass


def _bundle(n=900, k=80, oc_edge=0.0, seed=0):
    r = np.random.default_rng(seed)
    b = _B()
    b.days = pd.bdate_range("2023-07-03", periods=n)
    sox = r.normal(0, .02, n)
    beta = np.linspace(.1, .6, k)
    gap = beta * sox[:, None] + r.normal(0, .004, (n, k))
    oc = r.normal(0, .012, (n, k)) + oc_edge * (sox[:, None] >= .015) * (beta >= .5)
    bgap, boc = .35 * sox + r.normal(0, .002, n), r.normal(0, .008, n)
    b.tickers = [str(2000 + i) for i in range(k)]
    lv = 100 * np.cumprod(1 + sox)
    close = 100 * np.cumprod((1 + bgap) * (1 + boc))
    b.a = {"R": (1 + gap) * (1 + oc) - 1, "OC": oc, "BENCH": (1 + bgap) * (1 + boc) - 1, "WORLD": np.column_stack([lv, lv * 1.01]), "MCAP": np.tile(np.linspace(1e9, 9e9, k), (n, 1)),
           "ETF_CLOSE": close[:, None], "ETF_OPEN": (close / (1 + boc))[:, None]}
    b.meta = {"world_keys": ["SOX", "IXIC"], "etf_tickers": ["0050"], "etf_days": [str(d.date()) for d in b.days]}
    b.sig_dates = b.days
    return b


def test_study_finds_nothing_when_nothing_is_there_and_finds_a_planted_edge():
    z = G.study(_bundle())
    assert z["usable"] == [] and {r["key"] for r in z["rows"]} == {r[0] for r in G.RULES}
    assert all(r["net"] < r["gross"] for r in z["rows"] if r.get("gross") is not None)
    y = G.study(_bundle(oc_edge=.03))
    assert "O5" in y["usable"]


def test_score_needs_sixty_days_and_compares_with_sox_only():
    b = _bundle(n=300, k=60)
    r = np.random.default_rng(9)
    gap = (1 + b.a["R"]) / (1 + b.a["OC"]) - 1
    seals, last = [], ""
    for i in range(200, 290):
        d = str(b.days[i].date())
        body = {"target": d, "inputs": {}, "market": 0.0, "stocks": {t: [float(gap[i, j] + r.normal(0, .01)), float(gap[i, j] + r.normal(0, .002))] for j, t in enumerate(b.tickers)}, "model_asof": "", "want_us": ""}
        row = {**body, "at": d + "T05:43:00+08:00", "formal": True, "why": "", "prev": last}
        import hashlib
        row["sha"] = last = hashlib.sha256(json.dumps({**body, "at": row["at"], "prev": row["prev"]}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        seals.append(row)
    s = G.score(seals, b)
    assert s["n"] == 90 and s["lo"] > 0 and s["text"] == "比只看費半準"
    assert "滿 60 天" in G.score(seals[:30], b)["text"]
    seals[3]["market"] = 1.0
    assert G.score(seals, b)["n"] == 0


def test_us_research_file_says_nothing_passed():
    d = json.loads((ROOT / "kosto/data/us_research.json").read_text(encoding="utf-8"))
    assert set(d["passed"]) == {"short", "mid", "long"} and not any(d["passed"].values())           # 鍵名是期間，值全是 false：沒有任何美股個股模型通過


@pytest.mark.parametrize("wf", ["morning.yml"])
def test_workflow_uploads_gapcast(wf):
    t = (ROOT / ".github/workflows" / wf).read_text(encoding="utf-8")
    assert t.count("gapcast.json") >= 3
