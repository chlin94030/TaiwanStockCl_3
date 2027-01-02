"""3.55.0 第一組：RC21 六項重大缺陷。每一項都有「3.54.0 會錯」的案例；紅燈紀錄在 docs/v3550/red_on_3540.txt。"""
import copy
import json
from pathlib import Path
from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kosto import rc20, rc20_events as EV, rc20_ledger as L, rc20_replay as RP, rc20_validate as V, rc20_weights as W, tradedays as TD


def market(seed=0, D=140, N=14, step=5, px=50.0, adv=3e7):
    r = np.random.default_rng(seed)
    gap, oc = r.normal(0, .015, (D, N)), r.normal(.0003, .02, (D, N))
    R = (1 + gap) * (1 + oc) - 1
    pos = np.arange(0, D - 6, step)
    S = len(pos)
    return L.Market(R, oc, gap, r.random((D, N)) > .06, r.random((D, N)) > .06, np.full((S, N), px) * r.uniform(.2, 9, (S, N)), np.full((S, N), adv) * r.uniform(.05, 3, (S, N)), r.uniform(.01, .05, (S, N)),
                    r.normal(.0002, .01, D), r.normal(0, .008, D), r.normal(0, .004, D), pos, pd.bdate_range("2021-01-04", periods=D), [f"{1000 + j}" for j in range(N)])


def plans(M, K=8, seed=0, etf=0.0):
    r = np.random.default_rng(seed)
    w = np.linspace(1.5, .5, K) / K * (1 - etf)
    return [(r.choice(M.R.shape[1], K, replace=False), w, etf) for _ in M.pos]


# ---------------------------------------------------------------- P0-1 帳本不能透支
def test_reviewers_overdraft_case_now_keeps_cash():
    a, v, d = np.zeros((6, 8)), np.ones((1, 8)), np.zeros(6)
    M = L.Market(a, a, a, a == 0, a == 0, v * 50, v * 26e6, v * .04, d, d, d, np.array([0]), pd.bdate_range("2025-01-01", periods=6), list("ABCDEFGH"))
    x = L.simulate(M, [(np.arange(8), np.linspace(1.5, .5, 8) / 8, 0.0)], 5, capital=1e6, log=True)
    t = x["orders"]
    left = 1e6 - t[t["方向"] == "買"][["金額", "手續費", "稅", "價差", "衝擊"]].to_numpy().sum()
    assert left >= -1e-6 and x["min_cash"] >= -1e-9                                           # 3.54.0：−1,567.61


@pytest.mark.parametrize("seed", range(12))
@pytest.mark.parametrize("H,cap,lot", [(5, 3e5, 1), (20, 1e6, 1), (60, 3e6, 1000)])
def test_cash_is_never_negative_in_random_markets(seed, H, cap, lot):
    M = market(seed)
    x = L.simulate(M, plans(M, seed=seed, etf=.3 * (seed % 3 == 0)), H, capital=cap, cost=replace(L.Cost(), lot=lot, min_fee=20.0 if seed % 2 else 0.0))
    assert x["min_cash"] >= -1e-6 and (x["nav"] > 0).all()
    assert x["traded_d"].sum() == pytest.approx(x["traded"])


def test_round_lots_are_thousands_and_odd_lots_pay_twice_the_spread():
    M = market(3)
    o = L.simulate(M, plans(M), 20, capital=3e6, cost=replace(L.Cost(), lot=1000), log=True)["orders"]
    b = o[(o["方向"] == "買") & (o["金額"] > 0) & (o["狀態"] != "沒買到") & (o["j"] >= 0)]
    j, d, i = (b[k].to_numpy(int) for k in ("j", "d", "i"))
    q = b["金額"].to_numpy() / (M.px[i, j] * (1 + M.GAP[d, j])) / 1000
    assert len(b) > 5 and np.abs(q - np.round(q)).max() < 1e-6
    a, c = (L.simulate(M, plans(M), 20, cost=replace(L.Cost(), odd=k))["cost"]["spread"] for k in (2.0, 1.0))
    assert a > 1.5 * c


def test_a_thin_stock_takes_several_days_to_sell():
    M = market(1, D=60, N=9, adv=2e6)
    M.sell[:] = True
    M.buy[:] = True
    pl = [None] * len(M.pos)
    pl[0] = (np.arange(8), np.full(8, 1 / 8), 0.0)
    fast, slow = (L.simulate(M, pl, 5, capital=1e5, cost=replace(L.Cost(), participation=1.0, exit_participation=k), log=True) for k in (1e9, .002))
    assert slow["stock"] > fast["stock"] and slow["n"]["orders"] > fast["n"]["orders"] + 8


# ---------------------------------------------------------------- P0-2 整年不見要看得出來
def test_a_year_with_no_data_is_not_a_complete_year():
    d = TD.official()
    det = []
    w = V.years(d, d[0], 3, detail=det)
    assert [x[3] for x in w][0] and det[0]["calendar_complete"]
    gone = d[d.year != 2025]
    assert not any(x[3] for x in V.years(gone, d[0], 3))                                       # 3.54.0：True
    hole = d.drop(d[(d >= "2025-06-02") & (d <= "2025-06-10")])
    det = []
    assert not V.years(hole, d[0], 3, detail=det)[0][3] and "缺" in det[0]["why"]


def test_calendar_rules_before_the_exact_list_begins():
    old = pd.bdate_range("2014-01-01", "2016-12-31")
    keep = old[np.random.default_rng(0).random(len(old)) > .05]
    assert TD.check(keep, "2014-01-01", "2015-01-01")["basis"] == "rule" and TD.check(keep, "2014-01-01", "2015-01-01")["complete"]
    assert not TD.check(keep[keep.year != 2015], "2015-01-01", "2016-01-01")["complete"]
    assert not TD.check(keep[(keep < "2015-03-01") | (keep > "2015-03-25")], "2015-01-01", "2016-01-01")["complete"]
    assert not TD.check(keep.append(keep[-1:]), "2014-01-01", "2015-01-01")["complete"]


# ---------------------------------------------------------------- P0-3、P0-4 共識
def snap(asof, seen, eps, **k):
    return {"ticker": "TEST", "yq": 20241, "as_of": asof, "first_seen": seen, "eps": eps, "source": "s", **k}


def test_the_latest_valid_consensus_wins_not_the_latest_received():
    rows = [snap("2024-04-21", "2024-04-22T12:00+08:00", 2.0), snap("2024-04-01", "2024-04-24T12:00+08:00", 1.0)]
    assert EV.consensus_before(rows, "TEST", 20241, "2024-05-01")["eps"] == 2.0               # 3.54.0：1.0（晚收到的舊版本蓋掉新的）
    rows.append(snap("2024-05-08", "2024-04-25T12:00+08:00", 9.0))
    why = []
    assert EV.consensus_before(rows, "TEST", 20241, "2024-05-01", rejected=why)["eps"] == 2.0  # 3.54.0：9.0（版本日期在公告之後）
    assert len(why) == 1
    assert EV.consensus_before([snap("2024-05-08", "2024-05-08T12:00+08:00", 9.0)], "TEST", 20241, "2024-05-01") is None


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    st = Store(tmp_path_factory.mktemp("p0"))
    write_demo(st, 90, 5, world=True, holders=True, fin=True)
    cfg = load_config()
    cfg["research"] |= {"start": "2021-01-04", "min_adv": 1e5, "train_min_months": 18}
    P = build_panel(st, start="2019-06-01")
    # 人工共識：每檔每季公告前 20 天一筆、當天就收到；實際值＝共識＋一點意外。只為了證明接線通，不是真資料
    r, act, con = np.random.default_rng(1), [], []
    for t in P.tickers:
        for y in range(2019, 2027):
            for q in (1, 2, 3, 4):
                pub = pd.Timestamp({1: f"{y}-05-10", 2: f"{y}-08-10", 3: f"{y}-11-10", 4: f"{y + 1}-03-20"}[q])
                if pub > P.dates[-1]:
                    continue
                e = float(r.uniform(.2, 5))
                act.append({"ticker": t, "yq": y * 10 + q, "eps": e + float(r.normal(0, .3)), "published_at": f"{pub.date()}T16:00:00+08:00"})
                d = (pub - pd.Timedelta(days=20)).date()
                con.append({"ticker": t, "yq": y * 10 + q, "eps": e, "as_of": str(d), "first_seen": f"{d}T20:00:00+08:00", "source": "test"})
    P0 = copy.copy(P)
    P.consensus, P.eps_actual = con, pd.DataFrame(act)
    q = lambda *_: None                                                                           # noqa: E731
    return P, build_bundle(P, cfg, log=q), build_bundle(P0, cfg, log=q), cfg, {"horizons": {h: {"chosen_pool": {"rule": "BLEND", "size": 200}} for h in W.HZ}}


def test_a_legal_consensus_file_unlocks_all_189_designs(lab):
    _, B, B0, cfg, res = lab
    assert B.meta["n_pit"]["state"] == "OK" and "N_earnings" in B.meta["n20_factors"]
    assert B0.meta["n_pit"]["state"] != "OK" and "N_earnings" not in B0.meta["n20_factors"]
    A, Z = RP.Arena(B, cfg, res), RP.Arena(B0, cfg, res)
    n = {h: rc20._blocked(h, A) for h in W.HZ}
    x = {h: A.xs.get(h) is not None for h in ("short", "mid")}
    assert all("N" in rc20.enabled(A, h) for h in W.HZ) and n["long"]["run"] == n["long"]["all"] == 27
    assert all(n[h]["run"] == (81 if x[h] else 27) for h in x) and sum(v["all"] for v in n.values()) == 189         # 3.54.0：放了共識檔還是 63
    m = {h: rc20._blocked(h, Z) for h in W.HZ}
    assert all("N" not in rc20.enabled(Z, h) for h in W.HZ) and m["long"]["blocked"] == 18 and m["long"]["substitute"] == 18
    assert "BLOCKED_DATA" in m["mid"]["why"]
    e = {k for k in rc20.entrants(Z, "long") if k.startswith("RC2")}
    assert sum(k.startswith("RC21.") and not k.endswith("+R") for k in e) == 18 and all(rc20.group_of(k) == "無共識替代" for k in e if k.startswith("RC21.") and not k.endswith("+R"))
    U0, U1 = B0.a["U"], B.a["U"]
    assert np.array_equal(U0, U1)                                                                 # B0 用的因子一個位元都沒動


# ---------------------------------------------------------------- P0-6 折內換手與隔離
def test_ties_are_broken_by_turnover_inside_the_fold_only():
    n = 500
    b = np.zeros((n, 5, 4))
    b[:, 3:, :] = 1e-4
    keys = [*V.CONTROLS, "A", "B"]
    inside = np.zeros((n, 5)); inside[:, 3], inside[:, 4] = 1, 2
    pick = {V.screen("short", keys, b, turnover=inside.sum(0) + f, B=200)["selected"] for f in (np.zeros(5),)}
    assert pick == {"A"}
    import inspect
    s = inspect.getsource(rc20.nested)
    assert "td[m][:, js].sum(0)" in s and "turn" not in inspect.signature(rc20.nested).parameters         # 換手只加總內層那幾天；3.54.0 傳的是全期總和


def fake_arena(pos, known, H=5):
    A = RP.Arena.__new__(RP.Arena)
    A.S, A.pos, A.H, A.capital, A.K, A.step, A.cost = len(pos), np.array(pos), {"short": H}, 1e6, 8, 5, L.Cost()
    A._ic, A._z = {}, {}
    A.B = NS(a={"FWD": np.full((3, len(pos), 1), .05), "FWD_KNOWN": np.full((3, len(pos), 1), known)})
    A.M = NS(px=np.full((len(pos), 1), 50.0), vol=np.full((len(pos), 1), .02), adv=np.full((len(pos), 1), 1e8), pos=np.array(pos), R=np.zeros((30, 1)))
    return A


def test_a_late_exit_is_embargoed_from_the_day_it_was_really_sold():
    A = fake_arena([0, 5, 10, 15], 10)                                                             # 原訂第 6 天賣，第 10 天才賣掉
    assert 0 in A.known(3, "short").tolist() and A.settled("short")[0] == 10
    B = fake_arena([0, 5, 10, 12], 10)
    assert 0 not in B.known(3, "short").tolist()                                                   # 3.54.0：第 12 天就拿去用，只隔了 2 天


# ---------------------------------------------------------------- 換股起點
def test_five_starts_cover_every_trading_day_exactly_once():
    from kosto.bundle import signal_positions
    d = TD.official()
    p = [signal_positions(d, "2021-01-04", 5, k) for k in range(5)]
    z = np.concatenate(p)
    first = int(d.searchsorted(pd.Timestamp("2021-01-04")))
    assert len(z) == len(set(z)) and sorted(z) == list(range(first, len(d)))
    cut = signal_positions(d[:-3], "2021-01-04", 5)
    assert set(cut) <= set(p[0])                                                                    # 3.54.0 以前的「平移」：拿掉最後幾天，其實是同一組換股日
    from kosto.rc20_daily import day_phase
    assert signal_positions(d, "2021-01-04", 5, day_phase(d, "2021-01-04", 5))[-1] == len(d) - 1


# ---------------------------------------------------------------- 一兩個主題有證據
def test_when_few_themes_have_evidence_the_rest_stays_in_cash():
    th, C = np.array([0, 0, 0, 1, 1, 2, 3]), np.eye(7)
    one = W.league(np.full(7, .02), np.array([5.0, 4, 3, 0, 0, 0, 0]), C, th, np.ones(7, int))
    two = W.league(np.full(7, .02), np.array([5.0, 4, 3, 4, 0, 0, 0]), C, th, np.ones(7, int))
    assert np.abs(one).sum() <= .35 + 1e-9 and W.cash_share(one) >= .65 - 1e-9                      # 3.54.0：100% 押在同一個主題
    assert np.abs(two)[:3].sum() <= .35 + 1e-9 and np.abs(two)[3] <= .12 + 1e-9 and W.cash_share(two) > .5
    four = W.league(np.full(7, .02), np.array([5.0, 4, 3, 4, 2, 4, 4]), C, th, np.ones(7, int), max_one=.35)
    assert np.abs(four).sum() == pytest.approx(1) and W.cash_share(four) == pytest.approx(0)
    assert W.cash_share(np.zeros(7)) == 0


def test_registry_keeps_old_rows_and_adds_the_new_lines():
    from kosto import rc20_daily as D
    rows = {json.loads(s)["variant_id"]: json.loads(s) for s in (Path(__file__).parents[1] / "config" / "research_registry.jsonl").read_text(encoding="utf-8").splitlines() if s.startswith("{")}
    for r in D.registry_rows():
        assert rows[r["variant_id"]] == r
    assert len([x for x in D.expected() if not x.startswith(("R22-", "R23-"))]) == 32 and len(D.expected()) == 41 and sum(x.split("|")[0] in D.NINE for x in D.expected()) == 23
    assert rows["R21-CKS"]["forward_start_date"] == "2026-12-31" and rows["R21-B0R"]["spec"] == "RC21-355-1"


def test_cumulative_statements_become_trailing_four_quarters():
    from kosto.signals20 import _ttm
    one = {20231: 10, 20232: 12, 20233: 8, 20234: 20, 20241: 11, 20242: 15, 20243: 9}
    w = pd.DataFrame({"x": pd.Series({k: sum(v for q, v in one.items() if q // 10 == k // 10 and q <= k) for k in one}, dtype=float)})
    t = _ttm(w)["x"]
    assert t[20243] == 20 + 11 + 15 + 9 and t[20234] == 50 and t[20241] == 12 + 8 + 20 + 11 and np.isnan(t[20232])
    assert np.isnan(_ttm(w.drop(20234))["x"][20243])                                               # 缺去年全年就不算，不拿四個累計相加


# ---------------------------------------------------------------- 券商成交對帳拿錯日子的開盤價
def test_fill_reference_open_is_that_days_open():
    from types import SimpleNamespace
    from kosto import loop as LP
    days = pd.bdate_range("2026-01-05", periods=60)
    pos = np.arange(4, 60, 5)                                                                       # 正式資料包：每 5 個交易日才存一列收盤
    close = np.linspace(100, 159, 60)[:, None]
    oc = np.full((60, 1), .01)
    raw_open = close / 1.01
    B = SimpleNamespace(days=days, sig_dates=days[pos], tickers=["2330"], a={"CLOSE": close[pos], "OC": oc, "Q_O": raw_open[30:]}, meta={"q_days": [str(d.date()) for d in days[30:]]})
    day = lambda k: str(days[k].date())
    assert LP._ref_open(B, day(9), "2330") == pytest.approx(raw_open[9, 0])                          # 訊號日：用開收比反推；3.54.0 拿成第 10 個訊號日（149）
    assert LP._ref_open(B, day(45), "2330") == pytest.approx(raw_open[45, 0])                        # 看盤資料包有逐日開盤價
    assert LP._ref_open(B, day(11), "2330") is None and LP._ref_open(B, "2026-01-03", "2330") is None and LP._ref_open(B, day(45), "9999") is None
    f = LP.read_fills(f"日期,代號,買賣,股數,價格\n{day(45)},2330,買,1000,{raw_open[45, 0] * 1.002:.6f}\n".encode("utf-8"))
    assert LP.drift(B, f)["rows"]["slip"].iloc[0] == pytest.approx(.002, abs=1e-6)
