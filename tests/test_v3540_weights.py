"""3.54.0 第三組：參賽者的權重。"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from kosto import rc20_weights as W, signals20 as N20

ROOT = Path(__file__).parents[1]


def reviewer():
    sp = importlib.util.spec_from_file_location("rc20_ref", ROOT / "docs" / "v3540" / "review_rc20" / "rc20.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_the_189_designs_are_exactly_the_reviewers():
    R, n = reviewer(), 0
    for h in W.HZ:
        a, b = dict(W.designs(h)), dict(R.designs(h))
        assert a == b
        assert json.loads((ROOT / "docs" / "v3540" / "review_rc20" / f"{h}.json").read_text(encoding="utf-8"))[W.ZERO]["coeff"] == pytest.approx(a[W.ZERO]["coeff"])
        n += len(a)
    assert n == 189 and len(dict(W.designs("mid", "CK"))) == 9 and len(dict(W.designs("long", "CKX"))) == 9


def test_every_factor_used_anywhere_has_a_theme_and_a_family():
    from kosto import families
    from kosto.factors import REGISTRY
    import kosto.kostolany  # noqa: F401
    used = set(REGISTRY) | set(N20.SPEC) | {f for h in W.HZ for d in W.designs(h) for f in d[1]["coeff"]} | {f for g in (W.SIX, W.NINE, W.NINE_SHORT) for v in g.values() for f, _ in v} | {f for s in W.SLEEVE.values() for c in s.values() for f, _ in c[3]}
    for f in used:
        assert N20.theme_of(f) in N20.THEME_ZH and families.of(f)
    with pytest.raises(KeyError):
        N20.theme_of("made_up")


def test_missing_factors_are_shared_inside_their_own_group():
    w = W.flat({"a": (("x", 1), ("y", -1)), "b": (("z", 1),)}, have={"x", "z"})
    assert w == {"x": .5, "z": .5}
    assert W.flat({"a": (("x", 1),), "b": (("z", 1),)}, weights={"a": 0, "b": 1}) == {"z": 1.0} and W.flat({"a": (("x", 1),)}, have=set()) == {}


@pytest.mark.parametrize("h", W.HZ)
def test_the_sleeve_update_never_breaks_its_limits(h):
    r = np.random.default_rng(3)
    c = list(W.SLEEVE[h].values())
    p, lo, hi = (np.array([x[k] for x in c]) for k in range(3))
    assert p.sum() == pytest.approx(1)
    w = p
    for _ in range(300):
        n = W.update_factor_weights(p, r.normal(0, .3, 5), r.uniform(0, 2, 5), W.TAU[h], W.STEP, lo, hi, w)
        assert n.sum() == pytest.approx(1) and (n >= lo - 1e-9).all() and (n <= hi + 1e-9).all() and np.abs(n - w).max() <= W.STEP + 1e-9
        w = n
    assert W.update_factor_weights(p, -np.ones(5), np.zeros(5), .3, .05, lo, hi) == pytest.approx(p)          # 全部沒用 → 回到先驗，不是亂給


def test_symmetric_orthogonalisation_removes_overlap_without_an_order():
    r = np.random.default_rng(0)
    b = r.normal(size=(800, 1))
    X = np.hstack([b + .3 * r.normal(size=(800, 1)) for _ in range(3)] + [r.normal(size=(800, 2))])
    Q = W.symmetric_orth(X, ridge=0.0)
    assert np.abs(np.corrcoef(Q.T) - np.eye(5)).max() < 1e-8
    p = [2, 0, 4, 1, 3]
    assert np.allclose(W.symmetric_orth(X[:, p], 0.0), Q[:, p])


def test_league_respects_direction_caps_and_can_return_nothing():
    m = np.array([.03, .028, -.05, .02, .01, 0.0])
    t = np.array([3.0, 2.9, -4.0, 2.0, 1.4, .1])
    c = np.eye(6)
    c[0, 1] = c[1, 0] = .95
    th = np.array(["a", "a", "b", "b", "c", "d"])
    w = W.league(m, t, c, th, np.array([1, 1, 1, 1, 1, 1]), max_theme=.6, max_one=.5)
    assert w[1] == 0 and w[2] == 0 and w[5] == 0 and w[0] > 0 and np.abs(w).sum() == pytest.approx(1)               # 重複的只留一個；方向和登錄相反＝零
    assert W.league(m, t, c, th, np.array([1, 1, 0, 1, 1, 1]), max_theme=.6, max_one=.5)[2] < 0                      # 方向由資料決定的，可以是負的
    assert not W.league(m, t * .2, c, th, np.ones(6)).any()


def test_free_and_nnls_known_answers():
    c = np.array([[1, .9, 0], [.9, 1, 0], [0, 0, 1.0]])
    w = W.free(np.array([.02, .02, .02]), np.array([5.0, 5, 5]), c, lam=.01, max_one=1.0)
    assert w[2] > w[0] + w[1] - .1 and w[0] == pytest.approx(w[1])                                                  # 兩個幾乎一樣的因子不會拿到兩倍權重
    x = W.nnls_mv(np.array([.1, -.1, .05]), np.diag([.04, .04, .01]), shrink=0)
    assert x == pytest.approx(np.array([2.5, 0, 5]) / 7.5) and not W.nnls_mv(-np.ones(3), np.eye(3)).any()


def test_tree_learns_an_interaction_that_no_straight_line_can():
    r = np.random.default_rng(1)
    Z = r.uniform(-.5, .5, (12000, 6))
    y = np.where((Z[:, 1] > 0) == (Z[:, 4] > 0), .02, -.02) + r.normal(0, .05, 12000)
    X = W.Tree.codes(Z)
    m = W.Tree(rounds=40, eta=.2).fit(X[:8000], y[:8000])
    p = m.predict(X[8000:])
    lin = Z[8000:] @ np.linalg.lstsq(Z[:8000], y[:8000], rcond=None)[0]
    assert np.corrcoef(p, y[8000:])[0, 1] > .25 > .05 > abs(np.corrcoef(lin, y[8000:])[0, 1])
    assert next(iter(m.pairs())) == (1, 4) and m.importance(6).sum() == pytest.approx(1)
