"""3.54.0 第四組：選擇與檢定的方法，用答案已知的資料核對；內層篩選和審查者附的程式逐位元比對。"""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import rc20_validate as V, rc20_weights as W

ROOT = Path(__file__).parents[1]


def paths(n=260, seed=0, win=None, edge=.0004, J=8):
    r = np.random.default_rng(seed)
    m = r.normal(.0003, .011, n)
    a = np.zeros((n, 3 + J, 4))
    for j in range(3 + J):
        a[:, j, 0] = m + r.normal(0, .002, n) + (edge if win is not None and j == 3 + win else 0)
    for k, c in ((1, 1e-5), (2, 2e-5), (3, 3e-5)):
        a[:, :, k] = a[:, :, 0] - c
    return a


def test_inner_screen_is_the_reviewers_algorithm(tmp_path):
    sp = importlib.util.spec_from_file_location("rc20_ref", ROOT / "docs" / "v3540" / "review_rc20" / "rc20.py")
    R = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(R)
    des = dict(W.designs("mid", "CK"))
    ch = [k for k in des if k != W.ZERO]
    a = paths(win=2, edge=.002, J=len(ch))
    f = tmp_path / "inner.csv"
    days = pd.bdate_range("2024-01-01", periods=len(a))
    with open(f, "w", newline="") as o:
        w = csv.writer(o)
        w.writerow("date fit_end h stage source audit_ok id base s15 s20 plus50 turnover".split())
        for t, d in enumerate(days):
            for j, k in enumerate(["B0R", "ETF", W.ZERO, *ch]):
                w.writerow([d.date(), "2023-12-29", "mid", "inner", "PIT_REPLAY", "1", k, *(repr(float(x)) for x in a[t, j]), .01])
    ref = R.screen(f, "mid", "CK", "2025-12-31")
    me = V.screen("mid", ["B0R", "0050", "CORE", *ch], a, added={k: 1 - des[k]["core"] for k in ch})
    assert ref["selected"] == me["selected"] == ch[2] and ref["action"] == me["action"]
    x, y = {r["id"]: r for r in ref["rows"]}, {r["id"]: r for r in me["rows"]}
    for k in ch:
        assert y[k]["lower"] == pytest.approx(x[k]["lower"], abs=1e-12) and y[k]["stress"] == pytest.approx(x[k]["stress"], abs=1e-12) and y[k]["ok"] == x[k]["inner_ok"]
        assert y[k]["mdd"] == pytest.approx(x[k]["drawdown"]) and y[k]["es5"] == pytest.approx(x[k]["es05"])


def test_screen_keeps_the_control_when_nothing_is_better_and_rejects_bad_input():
    ids = ["B0R", "0050", "CORE", "a", "b"]
    a = paths(J=2)
    a[:, 3:] = a[:, :1]
    z = V.screen("mid", ids, a)
    assert z["action"] == "KEEP_CONTROL" and z["selected"] == "B0R" and all("把握" in r["why"] for r in z["rows"])
    assert V.screen("mid", ids, a[:200])["action"] == "TOO_SHORT"
    b = a.copy()
    b[:, 3, 2] += .01
    for bad in (b, np.where(np.arange(5)[None, :, None] == 4, np.nan, a)):
        with pytest.raises(ValueError):
            V.screen("mid", ids, bad)
    with pytest.raises(ValueError):
        V.screen("mid", ids[::-1], a)


def test_family_test_controls_the_chance_of_any_false_winner():
    """40 個候選其實都和對照一樣好：整個家族至少一次誤報要在 5% 左右，不是每個各 5%。"""
    hit = single = 0
    for s in range(120):
        a = paths(n=500, seed=s, J=40)
        f = V.family("short", ["B0R", "0050", "CORE", *(str(i) for i in range(40))], a, B=400)
        hit += any(r["p_B0R"] < .05 for r in f["rows"])
        single += sum(r["t_B0R"] > 1.645 for r in f["rows"]) > 0
    assert hit / 120 <= .12 and single / 120 > .5
    a = paths(n=900, seed=3, win=7, edge=.0012, J=40)
    assert V.family("short", ["B0R", "0050", "CORE", *(str(i) for i in range(40))], a, B=800)["passed"] == ["7"]


def test_pbo_is_half_for_noise_and_near_zero_for_a_real_winner():
    r = np.random.default_rng(0)
    x = np.mean([V.pbo(r.normal(0, .01, (600, 20)))["pbo"] for _ in range(12)])
    y = r.normal(0, .01, (600, 20))
    y[:, 4] += .003
    assert .3 < x < .7 and V.pbo(y)["pbo"] < .02


def test_outer_windows_never_overlap_what_was_used_to_choose():
    d = pd.bdate_range("2019-01-02", "2026-12-28")
    w = V.years(d, d[0], 3)
    assert [x[3] for x in w] == [True, False] and all(a + pd.DateOffset(years=3) == b < c for a, b, c, _ in w)       # 嚴格版：只有一個完整外窗、一個不滿一年
    assert len(V.years(d, d[0], 2)) == 3
    assert all(x[2] <= y[2] and x[1] < y[1] and y[1] == x[2] for x, y in zip(w, w[1:]))


def test_interaction_and_crisis_definitions():
    z = V.interaction({"0": .1, "a": .12, "b": .11, "ab": .125})
    assert z["I"] == pytest.approx(-.005) and z["over_best"] == pytest.approx(.005)
    b = np.r_[np.full(10, .01), np.full(5, -.05), np.full(30, .012), np.full(3, -.02), np.full(20, .01)]
    c = V.crises(pd.bdate_range("2024-01-01", periods=len(b)), b)
    assert len(c) == 1 and c[0]["bench"] == pytest.approx(.95 ** 5 - 1) and (c[0]["a"], c[0]["b"]) == (10, 15)
