"""3.54.0 第二組：逐單帳本引擎，用另一份完全獨立、一天一天慢慢記的帳核對。人工行情。"""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from kosto import rc20_ledger as L


def market(seed=0, D=120, N=30, block=.06, limit=True):
    r = np.random.default_rng(seed)
    gap, oc = r.normal(0, .01, (D, N)), r.normal(.0003, .02, (D, N))
    pos = np.arange(3, D - 1, 5)
    bg, bo = r.normal(0, .004, D), r.normal(.0004, .009, D)
    ok = lambda: (r.random((D, N)) > block) if limit else np.ones((D, N), bool)      # noqa: E731
    return L.Market(R=(1 + gap) * (1 + oc) - 1, OC=oc, GAP=gap, buy=ok(), sell=ok(), px=np.exp(r.uniform(np.log(12), np.log(1500), (len(pos), N))), adv=np.exp(r.uniform(np.log(1e6), np.log(3e8), (len(pos), N))),
                    vol=r.uniform(.01, .05, (len(pos), N)), br=(1 + bg) * (1 + bo) - 1, boc=bo, bgap=bg, pos=pos, days=pd.bdate_range("2024-01-02", periods=D), tickers=[str(1000 + j) for j in range(N)])


def random_plans(M, seed=1, K=8, etf=.1):
    r = np.random.default_rng(seed)
    w = np.linspace(1.5, .5, K) / K * (1 - etf)
    return [None if r.random() < .04 else (r.choice(M.R.shape[1], K, replace=False), w, etf if r.random() < .8 else 0.0) for _ in M.pos]


def slow(M, plans, H, cap, c):
    """獨立重寫：每一批、每一天、每一檔都用「單位數 × 價格」記，先賣後買，賣不掉的天天再試。"""
    D, S, nt = len(M.br), len(M.pos), H // 5
    openp, closep = np.ones((D, M.R.shape[1])), np.ones((D, M.R.shape[1]))
    eo, ec = np.ones(D), np.ones(D)
    for d in range(1, D):
        openp[d], eo[d] = closep[d - 1] * (1 + M.GAP[d]), ec[d - 1] * (1 + M.bgap[d])
        closep[d], ec[d] = openp[d] * (1 + M.OC[d]), eo[d] * (1 + M.boc[d])
    tick = lambda p: .01 if p < 10 else .05 if p < 50 else .1 if p < 100 else .5 if p < 500 else 1.0 if p < 1000 else 5.0                # noqa: E731

    def cost(i, j, a, sell):
        f = max(np.floor(a * c.fee), c.min_fee)
        if j is None:
            t = f + (a * c.etf_tax if sell else 0) + a * c.etf_slip
        else:
            p = M.px[i, j]
            t = f + (a * c.tax if sell else 0) + a * (c.odd if c.lot == 1 else 1) * max(c.floor, c.ticks * tick(p) / p) + a * c.impact * M.vol[i, j] * (a / M.adv[i, j]) ** .5
        return min(t, a) if sell else t                                       # 3.55.0：碎股不倒貼
    shares = lambda a, p: np.floor(a / p / c.lot + 1e-9) * c.lot * p                                                        # noqa: E731
    e0 = M.pos[0] + 1
    total = np.zeros(D)
    for k in range(nt):
        cash, unit, eu, late = cap / nt, {}, 0.0, {}
        turn = {M.pos[i] + 1: i for i in range(k, S, nt)}
        for d in range(e0, D):
            if d in turn:
                i = turn[d]
                late = {}
                pl = plans[i] or ([], [], 0.0)
                V = cash + sum(u * openp[d, j] for j, u in unit.items()) + eu * eo[d]
                want = {int(j): w * V for j, w in zip(pl[0], pl[1])}
                for j in list(unit):
                    v, g = unit[j] * openp[d, j], want.get(j, 0.0)
                    if v - g > 1e-9:
                        if M.sell[d, j]:
                            a = min(v - g, c.exit_participation * M.adv[i, j])                                               # 3.55.0：一天賣不完，剩下的天天再賣
                            cash += a - cost(i, j, a, True)
                            unit[j] = (v - a) / openp[d, j]
                            if g == 0 and a >= v * (1 - 1e-9):
                                del unit[j]
                            elif g == 0:
                                late[j] = i
                        elif g == 0:
                            late[j] = i
                ev, ew = eu * eo[d], pl[2] * V
                if ev - ew > 1:
                    cash += ev - ew - cost(i, None, ev - ew, True)
                    eu = ew / eo[d]
                buys, miss = [], 0.0
                for j, g in want.items():
                    a = g - unit.get(j, 0.0) * openp[d, j]
                    if a <= 1e-9:
                        continue
                    p = M.px[i, j] * (1 + M.GAP[d, j])
                    q = shares(min(a, c.participation * M.adv[i, j]), p)
                    if M.buy[d, j] and q > 0:
                        buys.append((j, q, p))
                    else:
                        miss += a
                eb = ew - eu * eo[d]
                eb = eb if eb > 1 else 0.0
                need = sum(q for _, q, _ in buys) + miss + eb
                guess = need * (1 + c.fee + max(c.floor, .002)) + c.min_fee * (len(want) + 1)
                f = min(1.0, max(0.0, cash) / guess)
                while True:                                                                                                    # 3.55.0：真的付得起才成交
                    qs = [(j, shares(q * f if f < 1 else q, p)) for j, q, p in buys]
                    e_ = eb * f if eb * f > 1 else 0.0
                    due = sum(q + cost(i, j, q, False) for j, q in qs if q > 0) + (e_ + cost(i, None, e_, False) if e_ else 0)
                    if due <= max(cash, 0.0) + 1e-9:
                        break
                    f *= min(.9999, max(cash, 0.0) / due)
                for j, q in qs:
                    if q > 0:
                        cash -= q + cost(i, j, q, False)
                        unit[j] = unit.get(j, 0.0) + q / openp[d, j]
                if e_:
                    cash -= e_ + cost(i, None, e_, False)
                    eu += e_ / eo[d]
                assert cash > -1e-6
            else:
                for j, i in list(late.items()):
                    if M.sell[d, j]:
                        v = unit[j] * openp[d, j]
                        a = min(v, c.exit_participation * M.adv[i, j])
                        cash += a - cost(i, j, a, True)
                        unit[j] -= a / openp[d, j]
                        if a >= v * (1 - 1e-9):
                            del late[j], unit[j]
            total[d] += cash + sum(u * closep[d, j] for j, u in unit.items()) + eu * ec[d]
    return total[e0:] / cap


@pytest.mark.parametrize("H", [5, 20, 60])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_fast_ledger_matches_an_independent_slow_one(H, seed):
    M = market(seed, D=180)
    pl = random_plans(M, seed + 9)
    a = L.simulate(M, pl, H, log=True)
    b = slow(M, pl, H, 1_000_000.0, L.Cost())
    assert np.abs(a["nav"] - b).max() < 1e-9
    assert a["n"]["unfilled"] > 0 and a["n"]["late_sell"] > 0                         # 真的有遇到買不到、賣不掉
    t = a["orders"]
    done = t[t["狀態"] == "成交"]
    assert done[["手續費", "稅", "價差", "衝擊"]].sum().sum() / a["capital"] == pytest.approx(sum(a["cost"].values()), rel=1e-12)
    assert done["金額"].sum() / a["capital"] == pytest.approx(a["traded"]) and len(done) == a["n"]["orders"]


def test_stress_only_ever_takes_money_away_on_every_single_day():
    M = market(3)
    a = L.simulate(M, random_plans(M), 20, log=True)
    t = a["orders"].query("狀態 == '成交'")
    slip, amt = t["價差"].sum() + t["衝擊"].sum(), t["金額"].sum()
    lost = {m: -np.log(a["modes"][m][-1] / a["nav"][-1]) for m in L.MODES[1:]}
    for m, x in (("s15", .5 * slip), ("s20", slip), ("plus50", .0025 * amt)):                # 多付的錢對得回每一筆成交（淨值在 0.8～1.2 之間，所以比例差在兩成內）
        assert lost[m] == pytest.approx(x / 1e6, rel=.25)
    for m in L.MODES[1:]:
        assert (L.rets(a, m) <= L.rets(a) + 1e-15).all()
    assert (L.rets(a, "s20") <= L.rets(a, "s15") + 1e-15).all()


def test_old_cost_convention_is_still_available():
    """來回：買 9.55 ＋ 賣 9.55＋30 ＋ 滑價 10＋10 ＝ 67.1 基點；0050 是 37.1。"""
    c = L.LEGACY
    assert 1e4 * (2 * c.fee + c.tax + 2 * c.floor) == pytest.approx(67.1) and 1e4 * (2 * c.fee + c.etf_tax + 2 * c.etf_slip) == pytest.approx(37.1)


def test_an_unfilled_seat_stays_in_cash_and_nobody_else_gets_the_money():
    M = market(5, limit=False)
    M = replace(M, R=M.R * 0, OC=M.OC * 0, GAP=M.GAP * 0, br=M.br * 0, boc=M.boc * 0, bgap=M.bgap * 0, adv=M.adv * 0 + 1e12)
    js, w = np.arange(8), np.linspace(1.5, .5, 8) / 8
    pl = [(js, w, 0.0)] + [None] * (len(M.pos) - 1)
    buy = M.buy.copy()
    buy[M.pos[0] + 1, 0] = False
    full, part = L.simulate(M, pl, 5, log=True), L.simulate(replace(M, buy=buy), pl, 5, log=True)
    a, b = (x["orders"].query("方向 == '買' and 狀態 == '成交'").set_index("j")["金額"] for x in (full, part))
    assert 0 not in b.index and np.array_equal(a.drop(0), b)                          # 其他七席一股都沒有多買
    assert part["n"]["unfilled"] == 1


def test_a_blocked_sale_keeps_the_risk_until_it_can_be_sold():
    M = market(7, limit=False)
    M = replace(M, adv=M.adv * 0 + 1e12)                                              # 3.55.0：賣出也有量的上限；這裡只看跌停延賣，所以給足夠的量
    e = M.pos[0] + 1
    sell = M.sell.copy()
    sell[M.pos[1] + 1: M.pos[1] + 4, :8] = False
    pl = [(np.arange(8), np.full(8, .125), 0.0)] + [None] * (len(M.pos) - 1)
    x = L.simulate(replace(M, sell=sell), pl, 5, log=True)
    t = x["orders"]
    assert (t["狀態"] == "賣不掉").sum() == 8 and set(t.loc[t["原因"] == "延後賣出", "d"]) == {M.pos[1] + 4}
    assert e < M.pos[1] + 4


def test_buy_and_hold_and_staged_0050():
    M = market(8, limit=False)
    a = L.buy_hold(M, 0)
    g = np.r_[1 + M.boc[a["e0"]], 1 + M.br[a["e0"] + 1:]]
    assert a["nav"][-1] == pytest.approx((1 - .000855 - .0005) * np.prod(g)) and len(L.rets(a)) == len(a["nav"])
    s = L.staged(M, 60, 5, 0)
    assert s["idle"] > 0 and s["traded"] == pytest.approx(1.0, abs=.01)               # 十二批各買一次，之後不動
    assert np.prod(1 + L.rets(a)) == pytest.approx(a["nav"][-1])


def test_participation_limit_and_harsher_market():
    M = market(9, limit=False)
    thin = replace(M, adv=M.adv * 0 + 2e6)
    x = L.simulate(thin, random_plans(M), 5, log=True)
    b = x["orders"].query("方向 == '買' and 狀態 == '成交' and j >= 0")
    assert x["n"]["partial"] > 0 and (b["金額"] <= .01 * 2e6 + 1e-6).all()
    br = M.br.copy()
    br[50] = -.07
    h = replace(M, br=br).harsher()
    assert not h.sell[50:53].any() and h.sell[53].all() and M.sell[50].all()
