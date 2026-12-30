"""3.54.0 第五組：重新競爭的場地。重點只有一個：未來怎麼改，過去的權重、名單、訊號都不准動。合成行情，不是績效。"""
import copy
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kosto import rc20, rc20_ledger as L, rc20_replay as RP, rc20_weights as W, signals20 as N20


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    st = Store(tmp_path_factory.mktemp("arena"))
    write_demo(st, 90, 5, world=True, holders=True, fin=True)
    cfg = load_config()
    cfg["research"] |= {"start": "2021-01-04", "min_adv": 1e5, "train_min_months": 18}
    P = build_panel(st, start="2019-06-01")
    B = build_bundle(P, cfg, log=lambda *_: None)
    res = {"horizons": {h: {"chosen_pool": {"rule": "BLEND", "size": 200}} for h in W.HZ}}
    return P, B, cfg, res


@pytest.fixture(scope="module")
def arena(lab):
    _, B, cfg, res = lab
    return RP.Arena(B, cfg, res)


def test_new_signals_never_look_ahead(lab):
    P, B, cfg, _ = lab
    from kosto.bundle import build_bundle
    k = len(P.dates) - 80
    C = copy.copy(P)
    C.m = dict(P.m)
    r = np.random.default_rng(0)
    for c in ("ret", "oc", "gap", "volume", "amount", "foreign", "trust", "total", "mbal_raw", "mbal", "high", "low"):
        x = C.m[c].copy()
        z = x.to_numpy(float).copy()
        z[k + 1:] = z[k + 1:] * r.uniform(.3, 1.7, z[k + 1:].shape)
        C.m[c] = pd.DataFrame(z.astype(np.float32), index=x.index, columns=x.columns)
    C.m["adj"] = (1 + C.m["ret"].astype(float)).cumprod().where(C.m["close"].ffill().notna()).astype(np.float32)
    w = P.world.copy()
    w.iloc[k + 1:] *= r.uniform(.8, 1.2, w.iloc[k + 1:].shape)
    C.world, C.bench = w, P.bench.where(P.bench.index <= P.dates[k], -.02)
    rv = P.rev_m.copy()
    rv.loc[rv.index > P.dates[k].year * 100 + P.dates[k].month - 1] *= 3
    C.rev_m = rv
    B2 = build_bundle(C, cfg, log=lambda *_: None)
    assert B.meta["n20"].get("error") is None and B2.meta["n20"].get("error") is None
    d0 = list(P.dates).index(B.days[0])
    m = np.asarray(B.sig_pos) + d0 <= k
    cols = {t: j for j, t in enumerate(B2.tickers)}
    j = [cols[t] for t in B.tickers if t in cols]
    q = [i for i, t in enumerate(B.tickers) if t in cols]
    a, b = B.a["N20_U"][m][:, q], B2.a["N20_U"][m][:, j]
    bad = [f for n, f in enumerate(B.meta["n20_factors"]) if not np.array_equal(a[:, :, n], b[:, :, n])]
    assert bad == [] and np.array_equal(B.a["N20_MACRO"][m], B2.a["N20_MACRO"][m], equal_nan=True)
    assert not np.array_equal(B.a["N20_U"][~m][:, q], B2.a["N20_U"][~m][:, j])


def test_every_new_signal_has_values_or_says_it_has_no_data(lab):
    _, B, _, _ = lab
    c = B.meta["n20"]["cover_last"]
    none = {k for k, v in c.items() if v == 0}
    assert none <= {"q_accr", "q_roic", "v_fcf", "q_delever", "e_epsyoy", "e_sue", "e_season"} and set(c) == set(N20.SPEC)          # 示範資料沒有資產負債表與現金流量表：整欄缺值，不是 0 分；v3.55.0 兩個季報意外只在公布後 20 個交易日內有值
    assert len(N20.BLOCKED) >= 8 and all({"id", "lack", "why", "collect", "need"} <= set(x) for x in N20.BLOCKED)


def change_future(B, cut, seed=0):
    from kosto import b1c
    from kosto.bundle import Bundle
    r, a = np.random.default_rng(seed), {k: v for k, v in B.a.items()}
    for k in ("R", "OC", "BENCH"):
        x = np.array(a[k], copy=True)
        x[cut + 1:] = r.normal(0, .03, x[cut + 1:].shape)
        a[k] = x
    for k in ("X_BUY", "X_SELL"):
        x = np.array(a[k], copy=True)
        x[cut + 1:] = r.random(x[cut + 1:].shape) > .1
        a[k] = x
    late = np.asarray(B.sig_pos) > cut
    for k in ("U", "B1C_U", "X1_U", "N20_U"):
        x = np.array(a[k], copy=True)
        x[late] = r.integers(1, 65535, x[late].shape)
        a[k] = x
    x = np.array(a["WORLD"], copy=True)
    x[cut + 1:] *= 1.3
    a["WORLD"] = x
    lab_ = [b1c.forward_state(a["R"], a["OC"], a["X_BUY"], a["X_SELL"], np.asarray(B.sig_pos), n) for n in (5, 20, 60)]
    a["B1C_FWD"], a["B1C_KNOWN"], a["B1C_STATE"] = (np.stack([q[k] for q in lab_]) for k in range(3))
    return Bundle(B.meta, a)


@pytest.mark.parametrize("h", ["short", "mid"])
def test_changing_the_future_changes_no_past_weight_and_no_past_list(lab, arena, h):
    _, B, cfg, res = lab
    cut = int(B.sig_pos[-40]) + 1                                                                   # +1：盤前線（美股衝擊）用到隔天開盤前已收盤的美股
    A2 = RP.Arena(change_future(B, cut), cfg, res)
    e1, e2 = rc20.entrants(arena, h), rc20.entrants(A2, h)
    m1, m2 = arena.Z(h)[0], A2.Z(h)[0]
    last = arena.S - 40
    assert set(e1) == set(e2) and len(e1) > 30
    moved = 0
    for k in e1:
        kw = [dict(e[k].get("kw") or {}) for e in (e1, e2)]
        p1, p2 = arena.plan(h, e1[k]["scores"], m1, **kw[0]), A2.plan(h, e2[k]["scores"], m2, **kw[1])
        assert p1[1][: last + 1] == p2[1][: last + 1], k
        for a, b in zip(p1[0][: last + 1], p2[0][: last + 1]):
            assert (a is None and b is None) or (np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]) and a[2] == b[2]), k
        w1, w2 = e1[k].get("w"), e2[k].get("w")
        if isinstance(w1, list):
            assert all((a is None and b is None) or np.array_equal(a, b) for a, b in zip(w1[: last + 1], w2[: last + 1])), k
        moved += p1[1][last + 1:] != p2[1][last + 1:]
    assert moved == len(e1)                                                                          # 未來真的有被改到


def test_corrected_b0_matches_the_old_engine_when_costs_are_the_same(lab, arena):
    """B0R 在新帳本、舊成本口徑下，和 3.53.0 的回測引擎（同樣是修正資料）應該幾乎一樣；差別只有整股與先定預算。"""
    from kosto import b1c
    A, h = arena, "mid"
    rule, size = A.pool[h]
    _, _, r = b1c._line(A.R, h, rule, size, A.var[h], gated=True)
    s, _, g = A.b0r(h)
    big = 1e9
    A2 = copy.copy(A)
    A2.capital = float(A.cfg["research"]["capital"])
    pl, pk = A2.plan(h, s, A.Z(h)[0], no_new=g)
    old = r.tranches.set_index("i")["picks"]
    same = np.mean([set(old[i]) == {A.M.tickers[j] for j in pk[i]} for i in old.index if pk[i] is not None])
    assert same > .97
    x = L.simulate(A.M, pl, 20, 5, A.start, big, replace(L.LEGACY, participation=1e9))
    a, b = np.diff(np.log(x["nav"])), np.diff(np.log(r.nav.reindex(x["days"]).to_numpy()))
    n = 40                                                                                           # 建倉期兩邊起算點不同，跳過
    assert np.corrcoef(a[n:], b[n:])[0, 1] > .995 and abs(a[n:].sum() - b[n:].sum()) / (len(a) / 245) < .02


def test_layers_do_what_they_say(arena):
    A, h = arena, "mid"
    mem, Z = A.Z(h)
    s = A.linear(h, {"t_high252": 1.0})
    base = A.plan(h, s, mem)[1]
    N = A.M.R.shape[1]
    ban = np.zeros((A.S, N), bool)
    ban[:, base[-1][0]] = True
    p = A.plan(h, s, mem, no_new=ban, drop=ban)[1]
    assert all(base[-1][0] not in (x or []) for x in p)
    half = A.plan(h, s, mem, expo=np.full(A.S, .5), residual="cash")[0]
    assert half[-1][1].sum() == pytest.approx(.5) and half[-1][2] == 0 and A.plan(h, s, mem, expo=np.full(A.S, .5), residual="bench")[0][-1][2] == pytest.approx(.5)
    assert np.allclose(A.plan(h, s, mem, alloc="equal")[0][-1][1], 1 / 8)
    same = A.plan(h, s, mem, alloc="seat", seat_score=[z[:, 3] for z in Z])
    assert same[1] == base and not np.array_equal(same[0][-1][1], A.plan(h, s, mem)[0][-1][1])     # 股票不變，只換分錢的方式
    lim = A.plan(h, s, mem, max_sector=1)[1][-1]
    assert len({int(A.sector[j]) for j in lim}) == len(lim)


def test_no_trade_zone_trades_less(arena):
    A, h = arena, "mid"
    mem, _ = A.Z(h)
    s = A.linear(h, {"s_resid5": 1.0})
    c = rc20._round_trip(A, h)
    free = A.play(h, A.plan(h, s, mem, edge=(np.full(A.S, 1e9), c, 1.0))[0])
    tight = A.play(h, A.plan(h, s, mem, edge=(np.full(A.S, .001), c, 2.5))[0])
    assert tight["traded"] < .55 * free["traded"]                                                     # v3.55.0 賣出有量的上限以後，不設門檻的那一邊也換得比較慢（0.50 → 0.51）


def test_full_run_is_labelled_and_repeatable(lab):
    _, B, cfg, res = lab
    a = rc20.run_all(B, cfg, res, budget_min=6)
    assert a["errors"] == {} and set(a["h"]) == set(W.HZ) and a["synthetic"] is True
    for h, z in a["h"].items():
        assert z["errors"] == {} and z["skipped"] == [] and z["synthetic"] and len(z["contrib"]["rows"]) == 36
        ids = [r["id"] for r in z["rows"]]
        assert ids[:3] == ["B0R", "0050", "CORE"] and len(ids) == len(set(ids))
        bd = z["blocked_designs"]
        assert bd["all"] == (27 if h == "long" else 81) and bd["run"] == (9 if h == "long" else 27) and "BLOCKED_DATA" in bd["why"]
        for r in z["rows"]:
            assert all(np.isfinite(r[k]) for k in ("log_yr", "mdd", "es5", "cost_yr")) and r["log_yr_s20"] <= r["log_yr_s15"] <= r["log_yr"] + 1e-12
        assert a["verdict"][h]["broker"].startswith("NA") and a["verdict"][h]["forward"].startswith("NA")
    b = rc20.horizon(RP.Arena(B, cfg, res), "mid", lambda *_: None, __import__("time").time(), 300)
    assert [(r["id"], r["log_yr"], r["lower"]) for r in b["rows"]] == [(r["id"], r["log_yr"], r["lower"]) for r in a["h"]["mid"]["rows"]]


def test_placebo_same_layer_only_and_can_tell_a_real_signal(lab, arena):
    """打亂只在同一層互換：分數的集合不變。把答案塞進籌碼＋KOSTO 的位置，打亂後一定變差；本來就是亂數，就看不出差別。"""
    A, h = arena, "mid"
    mem, _ = A.Z(h)
    core = {"t_mom120x20": 1.0}
    y = A.IC(h)[2]
    r = np.random.default_rng(1)
    noise = [None if i < A.start else r.normal(size=len(m)) * .2 for i, m in enumerate(mem)]
    truth = [None if i < A.start else np.nan_to_num(pd.Series(y[i, m]).rank(pct=True).to_numpy() - .5) for i, m in enumerate(mem)]
    keep = A.linear
    try:
        for sig, good in ((truth, True), (noise, False)):
            A.linear = lambda hh, w, mem=None, s=sig: s if set(w) == {"x_true"} else keep(hh, w, mem)
            E = {"CORE": {"w": core}, "RC20.C1K1X0N0": {"w": {"t_mom120x20": .5, "x_true": .5}, "added": .5}}
            run = {"CORE": A.play(h, A.plan(h, keep(h, core), mem)[0])}
            p = rc20.placebo(A, h, E, run, mem, n=12)
            assert len(p["shuffled"]) == 12 and p["shuffled"] == sorted(p["shuffled"])
            assert (p["p"] <= 1 / 13 + 1e-9 and p["real"] > max(p["shuffled"]) + .2) if good else p["p"] > .05, (good, p)
    finally:
        A.linear = keep


def test_market_states_cover_every_day_once_and_defence_never_uses_leverage(arena):
    A, h = arena, "mid"
    mem, _ = A.Z(h)
    E = {k: v for k, v in rc20.entrants(A, h, light=True).items() if k in ("B0R", "CORE", "FIX.EW9")}
    run = {k: A.play(h, A.plan(h, v["scores"], mem, **(v.get("kw") or {}))[0]) for k, v in E.items()}
    s = pd.DataFrame(rc20.states(A, run, ["B0R", "CORE"])["rows"])
    c = s[s["id"] == "CORE"]
    assert abs(c["share"].sum() - 1) < 1e-9 and c["days"].sum() == len(run["B0R"]["days"]) and (s[s["id"] == "B0R"]["vs_b0r"] == 0).all()
    tot = (c["days"] * c["vs_b0r"]).sum() / c["days"].sum()
    assert tot == pytest.approx(L.stats(run["CORE"])["log_yr"] - L.stats(run["B0R"])["log_yr"], abs=5e-3)          # 四種市場加權回去＝整段的差
    for x in rc20.defense(h, run, E)["rows"]:
        assert 0 < x["scale"] <= 1 and 0 < x["scale_b0r"] <= 1 and max(x["scale"], x["scale_b0r"]) == 1
        assert not x["ok"] or (x["lo"] > rc20.DEFENSE_GIVE and x["mdd"] < x["mdd_b0r"] and x["es5"] < x["es5_b0r"])
