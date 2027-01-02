"""3.55.0 第二組：歷史逐日盲走與它的統計。慢而笨的獨立算法對快的算法；未來怎麼改，過去的名單都不變。合成行情，不是績效。"""
import numpy as np
import pandas as pd
import pytest

from kosto import rc20_ledger as L, rc21_forward as F, rc21_report as R, rc21_stats as T, rc21_walk as K, tradedays as TD
from tests.test_v3550_p0 import lab, market  # noqa: F401


def test_market_state_only_uses_the_past():
    r = np.random.default_rng(0).normal(.0004, .012, 1500)
    at = np.arange(300, 1200, 7)
    a = K.states(r, at)
    z = r.copy()
    z[1200:] = .2
    assert (a == K.states(z, at)).all() and set(a) <= set(range(-1, 6))
    i = 900
    m = np.prod(1 + r[i - 59: i + 1]) - 1
    v = pd.Series(r).rolling(20).std().to_numpy()
    up = 0 if m > .05 else 2 if m < -.05 else 1
    assert K.states(r, np.array([i]))[0] == 2 * up + (v[i] > np.quantile(v[i - 750: i], .75))
    assert K.states(r, np.array([100]))[0] == -1


def test_events_are_known_on_the_day_and_seasons_count_once():
    d = TD.official()
    r = np.zeros(len(d)); r[700] = -.04
    e = K.events(d, r, np.arange(len(d)))
    assert np.flatnonzero(np.isfinite(e["單日急跌 3% 以上"])).tolist() == list(range(700, 706))
    assert len(np.unique(e["6～8 月（除息旺季，日期是代理）"][np.isfinite(e["6～8 月（除息旺季，日期是代理）"])])) == 8                          # 2019～2026 每年一季
    assert len(np.unique(e["連假後開市"][np.isfinite(e["連假後開市"])])) >= 7


@pytest.mark.parametrize("seed", range(4))
def test_forward_returns_match_a_slow_hand_calculation(seed):
    M = market(seed, D=160)
    c = L.Cost()
    X = K.Fwd(M, 1e6, 8, c)
    r = np.random.default_rng(seed)
    for _ in range(250):
        i, j, q = int(r.integers(len(M.pos))), int(r.integers(M.R.shape[1])), int(r.integers(len(K.HS)))
        e, H = M.pos[i] + 1, K.HS[q]
        amt = 1e6 / 8
        if e + H >= len(M.br):
            assert not np.isfinite(X.net[q, i, j])
            continue
        x = next((t for t in range(e + H, len(M.br)) if M.sell[t, j]), None)
        g = 1 + M.OC[e, j]
        for t in range(e + 1, (x if x is not None else len(M.br))):
            g *= 1 + M.R[t, j]
        if x is not None:
            g *= 1 + M.GAP[x, j]
        ci = max(c.fee, 20 / amt) + 2 * max(c.floor, .5 * float(L.tick(M.px[i, j])) / M.px[i, j]) + M.vol[i, j] * np.sqrt(amt / M.adv[i, j])
        assert X.net[q, i, j] == pytest.approx(g * (1 - ci - .003) / (1 + ci) - 1, rel=1e-4, abs=1e-6)
        can = M.buy[e, j] and M.adv[i, j] * c.participation >= amt
        assert X.fill[i, j] == can and X.seat[q, i, j] == pytest.approx(X.net[q, i, j] if can else 0.0)


def test_matched_controls_are_the_same_kind_of_stock():
    r = np.random.default_rng(0)
    n = 120
    idx, sec = np.arange(n), r.integers(0, 6, n)
    sec[:3] = 9                                                                                   # 只有三檔的產業 → 放寬
    size, liq, ok = r.normal(size=n), r.normal(size=n), r.random(n) > .1
    b, loose = K.buckets(idx, ok, sec, size, liq)
    assert loose[:3].all() and not loose[3:].any()
    for a in range(n):
        assert a not in b[a] and ok[b[a]].all()
        if not loose[a]:
            assert (sec[b[a]] == sec[a]).all()
    z = K.draws(np.random.default_rng(1), b[:8], 1000)
    assert z.shape == (1000, 8) and np.mean([len(set(x)) == 8 for x in z]) > .97
    assert all(z[k, s] in b[s] for k in range(0, 1000, 97) for s in range(8))


def test_block_interval_covers_and_overlap_does_not_fake_precision():
    r = np.random.default_rng(5)
    hit = 0
    for k in range(120):
        e = r.normal(0, 1, 1020)
        x = np.convolve(e, np.ones(20) / 20, "valid")                                              # 20 天重疊的平均
        q = T.block_mean(x, 25, 400, seed=k)
        hit += q["lo95"] <= 0 <= q["hi95"]
        assert q["hi"] - q["lo"] > 3 * (1.645 * 2 * x.std() / np.sqrt(len(x)))                       # 當成獨立樣本會窄好幾倍
    assert hit >= 100


def test_spaced_lists_really_do_not_overlap():
    d = np.arange(0, 400)
    x = np.random.default_rng(0).normal(size=400)
    q = T.spaced(d, x, 20)
    assert q["n"] == int(np.ceil(400 / 21)) and q["worst"] <= q["median"] <= q["best"]
    assert T.spaced(d, np.full(400, np.nan), 5) == {"n": 0}


def test_stratified_draws_take_half_of_every_cell():
    d = pd.bdate_range("2019-01-01", periods=900)
    st = np.random.default_rng(0).integers(-1, 6, 900)
    c = T.cells(d, st)
    W, info = T.stratified(c, 500)
    for x in info["cells"]:
        assert (W[:, c == x["cell"]].sum(1) == max(1, x["days"] // 2)).all()
    assert not W[:, c < 0].any()
    y = np.where(st == 5, 1.0, 0.0)
    assert T.draw_means(W, c, y).mean() == pytest.approx((st == 5).sum() / (st >= 0).sum(), abs=1e-6)
    eq = T.draw_means(W, c, y, equal=True)
    assert eq == pytest.approx(np.full(500, 1 / 6), abs=1e-6)                                      # 六種市場一樣重
    assert (T.stratified(c, 500)[0] == W).all()


def test_scores_become_probabilities_only_if_they_beat_the_base_rate():
    r = np.random.default_rng(0)
    d = pd.to_datetime(r.choice(pd.bdate_range("2019-01-01", "2026-12-24"), 9000)).sort_values()
    s = r.random(9000)
    good = T.calibrate(d, d + pd.Timedelta(days=10), s, (r.random(9000) < .3 + .4 * s).astype(float))
    none = T.calibrate(d, d + pd.Timedelta(days=10), s, (r.random(9000) < .5).astype(float))
    back = T.calibrate(d, d + pd.Timedelta(days=10), s, (r.random(9000) < .7 - .4 * s).astype(float))
    assert good["usable"] and not none["usable"] and not back["usable"]


@pytest.fixture(scope="module")
def walk(lab):  # noqa: F811
    from kosto.rc20_replay import Arena
    _, _, B, cfg, res = lab
    A = Arena(B, cfg, res)
    return A, K.run(A, 0, 100, ("B0R", "CORE", "RC20.C1K1X0N0", "MOM"))


def test_walk_picks_match_a_naive_top_eight_and_random_picks_beat_nobody(walk):
    A, o = walk
    c, s = o["cohort"], o["seats"]
    assert set(c["model"]) == {"B0R", "CORE", "RC20.C1K1X0N0", "MOM"} and (c["n"] <= 8).all()
    h, mem = "mid", A.Z("mid")[0]
    E = K.lineup(A, h, ("CORE",), 0)
    for i in sorted(s[(s["h"] == h) & (s["model"] == "CORE")]["i"].unique())[::37]:
        sc, idx = E["CORE"]["scores"][i], mem[i]
        ok = [k for k, j in enumerate(idx) if A.M.adv[i, j] * A.cfg["research"]["max_participation"] >= A.capital / 8 and not A._dtop[i, j]]
        want = {A.M.tickers[idx[k]] for k in sorted(ok, key=lambda k: -sc[k])[:8]}
        assert set(s[(s["h"] == h) & (s["model"] == "CORE") & (s["i"] == i)]["ticker"]) == want
    f = c[(c["h"] == "mid") & c["ret20"].notna()]
    assert f["cp20"].dropna().between(0, 1).all() and f["cp20"].notna().mean() > .95 and (c["filled"] <= c["n"]).all()
    b = o["stats"]
    assert (b["min_cash"] >= -1e-6).all()


def test_changing_the_future_never_changes_past_picks(lab, walk):  # noqa: F811
    import copy
    from kosto.rc20_replay import Arena
    _, _, B, cfg, res = lab
    A, o = walk
    C = copy.copy(B)
    C.a = dict(B.a)
    cut = int(B.sig_pos[-30])
    r = np.random.default_rng(3)
    for k in ("R", "OC"):
        z = np.array(B.a[k], copy=True)
        z[cut + 1:] = z[cut + 1:] + r.normal(0, .02, z[cut + 1:].shape).astype(z.dtype)
        C.a[k] = z
    q = K.run(Arena(C, cfg, res), 0, 20, ("CORE",))
    f = lambda x: x[(x["model"] == "CORE") & (x["i"] <= A.S - 31)][["h", "i", "slot", "ticker"]].reset_index(drop=True)      # noqa: E731
    assert f(o["seats"]).equals(f(q["seats"]))


def test_the_report_counts_and_files_add_up(walk, tmp_path):
    A, o = walk
    s = R.summarise([o], A.H, A.M.days, A.M.br, True, B=300)
    m = s["h"]["mid"]["models"]["CORE"]
    c = o["cohort"]
    g = c[(c["h"] == "mid") & (c["model"] == "CORE") & c["ret20"].notna()]
    assert m["by"]["20"]["lists"] == len(g) and m["by"]["20"]["vs_b"]["mean"] == pytest.approx((g["ret20"] - g["b20"]).mean())
    assert not m["verdict"]["ok"] and "合成" in m["verdict"]["text"] and m["verdict"]["of"] == 8              # 合成資料永遠不能算通過
    z = R.write(s, [o], tmp_path, {"availability_by_year.csv": R.availability(A.B, {})}, {"synthetic": True})
    import hashlib
    import zipfile
    with zipfile.ZipFile(z) as f:
        names = set(f.namelist())
        assert {"predictions_all.parquet", "pool_history.parquet", "cohort_seats.csv", "nav_daily.csv", "stratified_dates.csv", "matched_controls.csv", "availability_by_year.csv", "vintage_manifest.json", "summary.json"} <= names
        for ln in f.read("SHA256SUMS").decode().splitlines():
            h, n = ln.split("  ")
            assert hashlib.sha256(f.read(n)).hexdigest() == h


# ---------------------------------------------------------------- 前瞻：同一本帳
def seal_all(rows):
    from kosto import sealtime as ST
    out = []
    for e in rows:
        q = ST.qualify(e["date"], True, ST.window(e["date"])["from"] + pd.Timedelta(minutes=30))
        out.append(e | ST.stamp(e, q, {}))
    return out


def test_forward_account_equals_the_replay_ledger(walk, lab):  # noqa: F811
    A, _ = walk
    B = A.B
    h, mem = "mid", A.Z("mid")[0]
    pl, _ = A.plan(h, K.lineup(A, h, ("CORE",))["CORE"]["scores"], mem)
    i0 = A.S - 30
    rows = []
    for i in range(i0, A.S - 1):
        js, w, etf = pl[i]
        rows.append({"date": str(B.sig_dates[i].date()), "h": h, "days": 20, "picks": [A.M.tickers[j] for j in js], "w": [1 / len(js)] * len(js),
                     "acct": {"stock": [float(x) for x in w], "etf": float(etf), "px": [float(A.M.px[i, j]) for j in js], "adv": [float(A.M.adv[i, j]) for j in js], "vol": [float(A.M.vol[i, j]) for j in js]}})
    a = F.account(B, seal_all(rows), 20, A.capital)
    p2 = [None] * i0 + pl[i0: A.S - 1] + [None]
    x = L.simulate(A.M, p2, 20, 5, i0, A.capital, A.cost)
    assert a["nav"] == pytest.approx(np.round(x["nav"], 6), abs=2e-6) and a["min_cash"] >= -1e-6 and not a["unsealed_days"][:-1]
    bad = seal_all(rows)
    bad[3]["picks"] = bad[4]["picks"]                                                                # 事後改名單：雜湊不符，那一批就是現金
    assert bad[3]["date"] in F.account(B, bad, 20, A.capital)["unsealed_days"]


def test_forward_states_are_kept_apart(walk):
    A, _ = walk
    Z = F.Tape(A.B)
    e = {"date": str(A.B.sig_dates[-3].date()), "picks": [A.M.tickers[0], "9999"], "w": [.5, .5]}
    s = pd.DataFrame(F.seats(Z, e, 1e6))
    assert set(s[s["ticker"] == "9999"]["state"]) == {"缺行情"}
    assert (s[s["H"] == 60]["state"].isin(["持有中", "缺行情", "未成交"])).all()
    t = F.lists(Z, {"X": {"mid": seal_all([e | {"h": "mid"}])}}, 1e6)
    assert set(t["state"]) <= {"持有中", "還有賣不掉或缺行情"} and F.summary(t, Z)[0]["done"] == 0


def test_recompute_pack_and_evidence_share_one_run_id(walk, lab, tmp_path):  # noqa: F811
    """證據包用原始資料包、重算包用修正過的那一份算編號，兩個永遠對不起來，審查者的重算程式會直接拒絕（全新環境重現時抓到）。"""
    import inspect
    import json
    from kosto import rc20, rc20_out as RO
    A, B = walk[0], lab[2]
    assert RO.run_id(A.B) != RO.run_id(B)                                                           # 兩份資料包本來就不同；編號一律從原始的那一份算
    RO.pack(A, tmp_path / "p.npz", B)
    with np.load(tmp_path / "p.npz") as z:
        assert json.loads(str(z["meta"]))["run_id"] == RO.run_id(B)
    src = inspect.getsource(rc20)
    assert "RO.save(out, B, art, raw)" in src and 'RO.pack(A, art / "rc20_pack.npz", B)' in src
