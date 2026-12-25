"""v3.49.6 交易帳與重播引擎：RC13 第 4、5、9、10 頁逐格重現＋隨機事件恆等式＋無前視變異測試。公開價只用審查報告列出的 2330／0050 收盤與開盤。"""
import random
from dataclasses import replace
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

from kosto import books as BK
from kosto import ledger as LG
from kosto import replay as RP
from kosto import sessions as SS
from kosto.books import Books, BookError, DuplicateConflict, Fees


def rc13_book():
    b = Books(strict_cash=False)                       # 原稿委託 1,500 股需 317 萬、超過 300 萬本金：嚴格模式會拒收，這裡只重現成交後的帳
    b.flow("2026-12-09", 3_000_000)
    b.order("2026-12-09", "B1", "2330", "B", 1000, 2115, False, ref="LIST-A")
    b.order("2026-12-09", "B2", "2330", "B", 500, 2120, True, ref="LIST-A")
    b.fill("2026-12-09", "f1", "B1", 1000, 2115)
    b.fill("2026-12-09", "f2", "B2", 300, 2120)
    b.cancel("2026-12-09", "B2")
    b.mark("2026-12-09", {"2330": 2120})
    b.corp("2026-12-10", "2330", "cash", per_share="7.00000137", pay="2027-01-07")
    b.mark("2026-12-10", {"2330": 2110})
    b.flow("2026-12-11", 20_000)
    b.mark("2026-12-11", {"2330": 2010})
    b.mark("2026-12-16", {"2330": 2020})
    b.order("2026-12-18", "S1", "2330", "S", 1000, 2150, False)
    b.order("2026-12-18", "S2", "2330", "S", 300, 2150, True)
    b.fill("2026-12-18", "f3", "S1", 1000, 2150)
    b.fill("2026-12-18", "f4", "S2", 300, 2150)
    for d in ("2026-12-18", "2026-12-22", "2027-01-07"):
        b.mark(d, {})
    return b


def test_rc13_p4_daily_table_every_cell():
    want = {"2026-12-09": (3_000_000, -2_753_351, 0, 2_756_000, 3_002_649), "2026-12-10": (3_000_000, -2_753_351, 9_100, 2_743_000, 2_998_749),
            "2026-12-11": (266_649, 0, 9_100, 2_613_000, 2_888_749), "2026-12-16": (266_649, 0, 9_100, 2_626_000, 2_901_749),
            "2026-12-18": (266_649, 2_784_226, 9_100, 0, 3_059_975), "2026-12-22": (3_050_875, 0, 9_100, 0, 3_059_975), "2027-01-07": (3_059_975, 0, 0, 0, 3_059_975)}
    b = rc13_book()
    got = {r["day"]: tuple(r[k] // 100 for k in ("settled", "transit", "div_recv", "mv", "nav")) for r in b.rows}
    assert got == want
    assert b.rows[-1]["pnl"] == 39_975_00 and b.rows[-1]["nav"] - 3_000_000_00 == 59_975_00       # 淨值增加 59,975；淨利 39,975
    tw = {r["day"]: round(r["twr"] * 100, 6) for r in b.rows}
    assert tw["2026-12-16"] == -3.915861 and tw["2026-12-18"] == 1.323396
    d = Books(strict_cash=False)
    for e in rc13_book().events[:10]:
        if e["key"] != "M:2026-12-16":
            d.post(e["kind"], e["day"], e["key"], **{k: v for k, v in e.items() if k not in ("kind", "day", "key", "seq", "h")})
    d.mark("2026-12-16", {"2330": 1980})
    assert d.rows[-1]["nav"] == 2_849_749_00 and round(d.rows[-1]["twr"] * 100, 6) == -5.637711
    assert b.verify_chain() and b.restated().rows == b.rows


def test_old_example_order_was_not_affordable():
    b = Books()
    b.flow("2026-12-09", 3_000_000)
    b.order("2026-12-09", "B1", "2330", "B", 1000, 2115, False)
    with pytest.raises(BookError, match="可動用現金不足"):
        b.order("2026-12-09", "B2", "2330", "B", 500, 2120, True)
    assert len(b.events) == 2 and b.st.orders.keys() == {"B1"}                  # 失敗的委託不留痕跡


def test_twr_counterexample_is_zero_not_eleven():
    b2 = Books(Fees.of(0.6, 0, 0), strict_tick=False)
    b2.flow("2026-12-09", 100)
    b2.order("2026-12-09", "x", "T", "B", 1, 100, True)
    b2.fill("2026-12-09", "x", "x", 1, 100)
    b2.mark("2026-12-09", {"T": 100})
    b2.mark("2026-12-10", {"T": 80})
    b2.flow("2026-12-11", 80)
    b2.order("2026-12-11", "y", "T", "B", 1, 80, True)
    b2.fill("2026-12-11", "y", "y", 1, 80)
    b2.mark("2026-12-11", {"T": 100})
    r = b2.rows[-1]
    assert r["nav"] == 200_00 and r["pnl"] == 20_00 and abs(r["twr"]) < 1e-12
    assert abs((200 / (100 + 80) - 1) - 1 / 9) < 1e-12                           # 3.49.5 的移到期初法會得 +11.11%


def test_flow_without_valuation_is_refused_and_close_flow_ok():
    b = Books()
    b.flow("2026-12-09", 100_000)
    b.order("2026-12-09", "x", "1101", "B", 1000, 40, False)
    b.fill("2026-12-09", "x", "x", 1000, 40)
    with pytest.raises(BookError, match="估值"):
        b.flow("2026-12-10", 1000)
    b.flow("2026-12-10", 1000, marks={"1101": 41})
    b.mark("2026-12-10", {"1101": 42})
    b.flow("2026-12-10", 5000, when="close")
    b.mark("2026-12-11", {"1101": 42})
    n9 = 100_000 - 40_000 - 34
    want = (n9 + 41_000) / 100_000 * (n9 + 1000 + 42_000) / (n9 + 1000 + 41_000)
    assert b.rows[-1]["twr"] == pytest.approx(want - 1, abs=1e-12)


def test_fill_id_idempotent_conflict_bust_fix_and_partial_cancel():
    b = Books()
    b.flow("2026-12-09", 1_000_000)
    b.order("2026-12-09", "o", "2330", "B", 300, 2120, True)
    assert b.st.buying_power() < 1_000_000_00 - 300 * 2120_00
    assert b.fill("2026-12-09", "f", "o", 100, 2110) is True
    snap = (dict(b.st.pos), b.st.buying_power(), len(b.events))
    assert b.fill("2026-12-09", "f", "o", 100, 2110) is False and (dict(b.st.pos), b.st.buying_power(), len(b.events)) == snap        # 同編號重匯兩次：股數與現金不變
    with pytest.raises(DuplicateConflict):
        b.fill("2026-12-09", "f", "o", 100, 2115)
    b.fill("2026-12-09", "g", "o", 100, 2110)
    o = b.st.orders["o"]
    assert o["fee"] == Fees().commission(200 * 2110_00, True)                                  # 兩次部分成交合計一張委託的手續費
    b.cancel("2026-12-09", "o")
    assert b.st.pos["2330"] == 200 and b.st.buying_power() == 1_000_000_00 - 200 * 2110_00 - o["fee"]         # 只釋放未成交餘額
    with pytest.raises(BookError, match="超過|找不到有效委託"):
        b.fill("2026-12-09", "h", "o", 100, 2110)
    b.mark("2026-12-09", {"2330": 2110})
    n = len(b.events)
    b.bust("2026-12-10", "g")
    assert b.st.pos["2330"] == 100 and len(b.events) == n + 1                                    # 沖銷是新事件，原事件還在
    b.fix("2026-12-10", "f", 100, 2105, "corr-1")
    right = Books()
    right.flow("2026-12-09", 1_000_000)
    right.order("2026-12-09", "o", "2330", "B", 300, 2120, True)
    right.fill("2026-12-09", "f", "o", 100, 2105)
    right.cancel("2026-12-09", "o")
    right.mark("2026-12-09", {"2330": 2110})
    assert b.rows[-1]["nav"] == right.rows[-1]["nav"] and b.st.cost == right.st.cost              # 更正後＝一開始就記對
    with pytest.raises(BookError):
        b.bust("2026-12-10", "g", key="again")


def test_settlement_calendar_differs_from_trading_calendar():
    assert SS.settle_date("2026-12-09") == "2026-12-11" and SS.settle_date("2026-12-31") == "2027-01-05" and SS.settle_date("2027-01-22") == "2027-01-26"
    assert SS.settle_date("2027-01-29") == "2027-02-02" and not SS.trading("TW", pd.Timestamp("2027-02-02").date())        # 只交割不交易
    assert SS.settle_date("2026-07-08") == "2026-07-13" and SS.settle_date("2026-10-22") == "2026-10-28"                    # 兩次颱風停市：交割順延
    with pytest.raises(ValueError):
        SS.settle_date("2027-12-30")


def test_same_day_netting_and_short_cash_is_refused():
    b = Books()
    b.flow("2026-12-07", 100_000)
    b.order("2026-12-07", "a", "1101", "B", 2000, 40, False)
    b.fill("2026-12-07", "a", "a", 2000, 40)
    b.mark("2026-12-07", {"1101": 40})
    b.order("2026-12-08", "s", "1101", "S", 2000, 40, False)
    b.fill("2026-12-08", "s", "s", 2000, 40)
    b.order("2026-12-08", "c", "1102", "B", 2000, 45, False)                                  # 同日賣款可抵同日買款
    b.fill("2026-12-08", "c", "c", 2000, 45)
    assert len(b.st.pending) == 2 and b.st.pending["2026-12-10"] == 80_000_00 - 68_00 - 240_00 - 90_000_00 - 76_00
    with pytest.raises(BookError):
        b.order("2026-12-08", "d", "1102", "B", 1000, 45, False)


# ------------------------------------------------------------------ 公司行動
def _hold(n=1300, px=100.0, day="2026-12-01"):
    b = Books(Fees.of(0.6, 20, 20))
    b.flow(day, 10_000_000)
    if n // 1000:
        b.order(day, "b", "T", "B", n // 1000 * 1000, px, False)
        b.fill(day, "b", "b", n // 1000 * 1000, px)
    if n % 1000:
        b.order(day, "o", "T", "B", n % 1000, px, True)
        b.fill(day, "o", "o", n % 1000, px)
    b.mark(day, {"T": px})
    return b


def test_split_never_creates_dividend():
    b = _hold(1000, 100)
    n0 = b.rows[-1]["nav"]
    b.corp("2026-12-02", "T", "exchange", ratio=2)
    b.mark("2026-12-02", {"T": 50})                                                       # 100 元一拆二變 50 元、總報酬零
    r = b.rows[-1]
    assert b.st.pos["T"] == 2000 and r["nav"] == n0 and r["div_recv"] == 0 and r["other_recv"] == 0 and r["div"] == 0


def test_stock_dividend_listing_day_and_cash_in_lieu():
    b = _hold(1305, 110)
    b.corp("2026-12-02", "T", "stock", ratio="0.1", list_day="2027-01-05")
    b.mark("2026-12-02", {"T": 100})
    assert b.st.pos["T"] == 1435 and b.st.sellable("T") == 1305                          # 新股上市前不能賣
    assert b.rows[-1]["div_recv"] == 0 and b.rows[-1]["other_recv"] == 5_00              # 0.5 股 × 面額 10 元
    b.mark("2027-01-05", {"T": 100})
    assert b.st.sellable("T") == 1435 and b.rows[-1]["other_recv"] == 0


def test_capital_reduction_refund_and_delisting_and_merger():
    b = _hold(1000, 50)
    b.corp("2026-12-02", "T", "exchange", ratio="0.8", cash="2", pay="2026-12-15")       # 現金減資 20%，每股退 2 元
    b.mark("2026-12-02", {"T": 60})
    r = b.rows[-1]
    assert b.st.pos["T"] == 800 and r["other_recv"] == 2000_00 and r["div"] == 0 and b.st.cost["T"] == 48_000_00
    b.corp("2026-12-16", "T", "exchange", ratio="0.5", to="U", cash="1", pay="2026-12-20")
    b.mark("2026-12-16", {"U": 118})
    assert b.st.pos["T"] == 0 and b.st.pos["U"] == 400
    b.corp("2026-12-21", "U", "delist", payout=0)
    b.mark("2026-12-21", {})
    z = b.rows[-1]
    assert z["mv"] == 0 and z["realized"] == -(50_000 - 2000 - 800) * 100                  # 下市無對價：全額認列損失


def test_nhi_supplementary_premium_threshold():
    a = _hold(2000, 100)
    a.corp("2026-12-02", "T", "cash", per_share="9.99", pay="2026-12-20")
    b = _hold(2000, 100)
    b.corp("2026-12-02", "T", "cash", per_share="10", pay="2026-12-20")
    a.mark("2026-12-02", {"T": 90.1})
    b.mark("2026-12-02", {"T": 90})
    assert a.rows[-1]["withheld"] == 0 and a.rows[-1]["div_recv"] == 19_980_00
    assert b.rows[-1]["withheld"] == 422_00 and b.rows[-1]["div_recv"] == 19_578_00        # 滿 2 萬元：全額 × 2.11%


# ------------------------------------------------------------------ 隨機事件：兩條路徑一分不差
def _random_book(seed):
    r = random.Random(seed)
    slots = ["0", "1", "2"]
    b = Books(Fees.of(r.choice([0.28, 0.6, 1.0]), r.choice([1, 20]), r.choice([1, 20])))
    days = ["2026-11-02"] + BK.next_days("2026-11-02", 14)
    cap = r.randrange(200_000, 3_000_000)
    s0 = [cap // 3, cap // 3, cap - 2 * (cap // 3)]
    b.flow(days[0], cap, slots=dict(zip(slots, s0)))
    px = {t: float(r.randrange(11, 900)) for t in "ABCD"}
    seen, k = 0, 0
    for d in days:
        for t in list(px):
            px[t] = max(10.0, float(round(px[t] * (1 + r.uniform(-.08, .08)))))
        if r.random() < .35:
            t = r.choice("ABCD")
            if b.st.pos.get(t):
                a = r.choice(["cash", "stock", "split", "reduce", "merge", "delist"])
                recv0 = sum(x["amount"] for x in b.st.recv if x["kind"] == "股息")
                pay = r.choice(days) if r.random() < .5 else "2026-12-30"
                pay = max(pay, d)
                if a == "cash":
                    b.corp(d, t, "cash", per_share=str(round(r.uniform(.1, 9), 6)), pay=pay)
                elif a == "stock":
                    b.corp(d, t, "stock", ratio=str(Fraction(r.randrange(1, 300), 1000)), list_day=pay)
                elif a == "split":
                    b.corp(d, t, "exchange", ratio=r.choice([2, 4, 10]))
                elif a == "reduce":
                    b.corp(d, t, "exchange", ratio=str(Fraction(r.randrange(300, 999), 1000)), cash=str(r.choice([0, 1.5, 3])), pay=pay)
                elif a == "merge":
                    b.corp(d, t, "exchange", ratio=str(Fraction(r.randrange(100, 2000), 1000)), to=r.choice([x for x in "ABCD" if x != t]), cash="0.5", pay=pay)
                else:
                    b.corp(d, t, "delist", payout=r.choice([0, 5]), pay=pay)
                if a != "cash":                                                       # 非現金股利的公司行動，不得產生應收股息
                    assert sum(x["amount"] for x in b.st.recv if x["kind"] == "股息") <= recv0
        if d != days[0] and r.random() < .25:
            amt = r.randrange(-50_000, 100_000)
            if b.st.buying_power() + amt * 100 >= 0 and amt:
                b.flow(d, amt, marks={t: px[t] for t in b.st.pos}, slots={"0": amt})
        for _ in range(r.randrange(0, 5)):
            t, side = r.choice("ABCD"), r.choice("BBS")
            odd = r.random() < .6
            q = r.randrange(1, 1000) if odd else 1000 * r.randrange(1, 4)
            k += 1
            al = {}
            if side == "S":
                for s in slots:
                    al[s] = min(b.st.slot_pos[s].get(t, 0), q - sum(al.values()))
            else:
                x = r.randrange(0, q + 1)
                al = {"0": x, "1": q - x}
            al = {s: v for s, v in al.items() if v}
            try:
                b.order(d, f"o{k}", t, side, q, px[t], odd, alloc=al)
            except BookError:
                continue
            left = q
            while left and r.random() < .8:
                f = left if r.random() < .4 else r.randrange(1, left + 1)
                b.fill(d, f"f{k}-{left}", f"o{k}", f, px[t])
                left -= f
            if left and r.random() < .5:
                b.cancel(d, f"o{k}")
        for a_, c_ in (("0", "1"), ("1", "2")):
            t = r.choice("ABCD")
            n = b.st.slot_pos[a_].get(t, 0)
            if n and r.random() < .3 and b.st.sellable(t) >= n:
                b.note(d, "先推進到當日，讓到期股息先入帳")
                nav_cash = sum(b.st.slot_cash.values())
                b.transfer(d, t, a_, c_, r.randrange(1, n + 1), px[t])
                assert sum(b.st.slot_cash.values()) == nav_cash                       # 內部轉讓不產生費稅
        b.mark(d, dict(px))                                                          # 估值時資產面＝權益面＝Σ分批，不符即拋例外
        seen += 1
    return b, seen


def test_accounting_identity_over_1500_random_histories():
    marks = fills = 0
    for seed in range(1500):
        b, n = _random_book(seed)
        marks += n
        fills += sum(len(o.get("fills", [])) for o in b.st.orders.values())
        if seed % 25 == 0:
            assert b.verify_chain() and b.restated().rows == b.rows                    # 逐筆更新＝整本重算
    assert marks == 1500 * 15 and fills > 15_000


def test_identity_check_has_teeth():
    """變異測試：故意讓手續費少記 1 分、內部轉讓多付 1 分、分割時多給應收，恆等式都必須抓到。"""
    def mutate(fn):
        b, _ = _random_book(7)
        fn(b.st)
        with pytest.raises(AssertionError):
            b.mark("2026-12-23", {t: 50 for t in "ABCD"})
    mutate(lambda st: setattr(st, "fees", st.fees - 1))
    mutate(lambda st: st.slot_cash.__setitem__("1", st.slot_cash["1"] + 1))
    mutate(lambda st: st.recv.append({"kind": "股息", "ticker": "A", "amount": 100, "pay": "2027-01-04", "slots": {"0": 100}}))
    mutate(lambda st: setattr(st, "settled", st.settled + 1))


# ------------------------------------------------------------------ 重播引擎
def _market(seed=0, D=90, N=24, **kw):
    r = np.random.default_rng(seed)
    days = ["2026-06-01"] + BK.next_days("2026-06-01", D - 1)
    ret = r.normal(0.0005, 0.02, (D, N + 1))
    C = np.round(60 * np.exp(np.cumsum(ret, 0)) * r.uniform(.5, 4, N + 1), 1)
    prev = np.vstack([C[:1], C[:-1]])
    O = np.round(prev * (1 + r.normal(0, .008, C.shape)), 1)
    H, L = np.round(np.maximum(O, C) * 1.005, 1), np.round(np.minimum(O, C) * .995, 1)
    t = [f"{1100 + i}" for i in range(N)] + ["0050"]
    return RP.make_market(days, t, O, H, L, C, np.full_like(C, 5e6), **kw)


def _entries(m, step=5, k=8, seed=1, n=None):
    r = np.random.default_rng(seed)
    nm = [t for t in m.tickers if t != "0050"]
    out = []
    for i in range(20, len(m.days) - 1, step)[:n] if n else range(20, len(m.days) - 1, step):
        out.append({"date": m.days[i], "tickers": list(r.choice(nm, k, replace=False))})
    return out


def test_replay_plan_never_uses_future_prices():
    """把某日開盤起的全部價格改掉，當日之前（含當日盤前）定下的股數與限價必須完全相同。"""
    m = _market(3)
    E = _entries(m)
    base = RP.replay(m, E, 20, 5)["log"]["decisions"]
    for cut in (26, 41, 56):
        O, H, L, C = (x.copy() for x in (m.O, m.H, m.L, m.C))
        r = np.random.default_rng(cut)
        z = r.uniform(.93, 1.07, C[cut:].shape)
        O[cut:], H[cut:], L[cut:], C[cut:] = O[cut:] * z, H[cut:] * z, L[cut:] * z, C[cut:] * z
        m2 = RP.make_market(m.days, m.tickers, O, H, L, C, np.full_like(C, 5e6))
        alt = RP.replay(m2, E, 20, 5)["log"]["decisions"]
        d = m.days[cut]
        a, b = [x for x in base if x["day"] <= d], [x for x in alt if x["day"] <= d]
        assert a and a == b


def test_replay_schedule_holds_full_horizon_even_with_daily_lists():
    """3.49.5 的指令檔每天換一批，中線只抱 4 天。這裡餵每日名單，仍須每 5 日換一批、每批抱滿 20 日。"""
    m = _market(5)
    r = np.random.default_rng(9)
    nm = [t for t in m.tickers if t != "0050"]
    E = [{"date": d, "tickers": list(r.choice(nm, 8, replace=False))} for d in m.days[20:-1]]
    res = RP.replay(m, E, 20, 5, pol=RP.Policy(idle="cash"))
    dec = pd.DataFrame(res["log"]["decisions"])
    by = dec.groupby("slot")["day"].unique()
    ix = m.di
    for s, ds in by.items():
        assert all(ix[b] - ix[a] == 20 for a, b in zip(ds, ds[1:]))
    assert sorted(ix[d] for d in dec["day"].unique())[:5] == [21, 26, 31, 36, 41]


def test_replay_slot_cash_is_isolated_and_ticks_are_legal():
    m = _market(11)
    res = RP.replay(m, _entries(m), 20, 5)
    b = res["books"]
    assert all(v >= 0 for v in b.st.slot_cash.values()) and all(r["settled"] >= 0 for r in b.rows)
    for o in b.st.orders.values():
        for f in o.get("fills", []):
            assert BK.on_tick(f["price"], o["etf"], f["day"])
    assert res["summary"]["chain_ok"] and b.restated().rows == b.rows
    tr = b.trace()
    assert set(tr["名單"]) - {"閒置資金"} <= {e["date"] for e in _entries(m)} and (tr["交割日"].str.len() > 0).any()


def _one(O, H, L, C, ref=None, corp=None):
    days = ["2026-11-02"] + BK.next_days("2026-11-02", len(C) - 1)
    f = lambda x: np.array(x, float).reshape(-1, 1)
    return RP.make_market(days, ["T"], f(O), f(H), f(L), f(C), None, None if ref is None else f(ref), corp, etf=())


def test_locked_limit_strict_vs_relaxed_and_locked_position_uses_capital():
    # 第 1 日開盤漲停 110 → 保守：買不到；寬鬆：盤中打開（低 108）可買在漲停（但限價上限 3% 擋住，用 cap=0.1）
    m = _one([100, 110, 100, 100, 100], [100, 110, 100, 100, 100], [100, 108, 100, 100, 100], [100, 110, 100, 100, 100])
    e = [{"date": m.days[0], "tickers": ["T"]}]
    a = RP.replay(m, e, 2, 2, pol=RP.Policy(idle="cash", cap=.1))
    b = RP.replay(m, e, 2, 2, pol=RP.Policy(idle="cash", cap=.1, lock="allday"))
    assert a["log"]["unfilled"][0]["why"].startswith("開盤漲停") and a["books"].st.capital == a["books"].rows[-1]["nav"]
    assert b["summary"]["fills"] > 0
    # 到期日連兩天一字跌停 → 延賣兩天；期間新名單不得動用被鎖住的資金
    m = _one([100, 100, 100, 90, 81, 85, 85], [100, 100, 100, 90, 81, 86, 85], [100, 100, 100, 90, 81, 84, 85], [100, 100, 100, 90, 81, 85, 85])
    r = RP.replay(m, [{"date": m.days[0], "tickers": ["T"]}, {"date": m.days[2], "tickers": []}], 2, 2, pol=RP.Policy(idle="cash"))
    assert r["log"]["lock_days"] == 2 and len(r["log"]["delayed"]) == 1 and not r["pending"]
    s = [f for o in r["books"].st.orders.values() if o["side"] == "S" for f in o.get("fills", [])]
    assert {f["day"] for f in s} == {m.days[5]}


def test_internal_transfer_saves_cost_and_is_logged():
    m = _market(21, D=60, N=6)
    nm = [t for t in m.tickers if t != "0050"]
    E = [{"date": d, "tickers": nm[:3]} for d in m.days[20:-1:5]]
    res = RP.replay(m, E, 10, 5, pol=RP.Policy(idle="0050"), flows={m.days[26]: 200_000})   # 入金當天：一批賣 0050 換股、另一批把新錢掃進 0050
    k = {e["kind"] for e in res["books"].events}
    assert "transfer" in k and res["log"]["transfers"] > 0
    for e in res["books"].events:
        if e["kind"] == "transfer":
            assert "fee" not in e and "tax" not in e


def test_unresolved_corporate_action_is_flagged_not_guessed():
    C = [100, 100, 100, 50, 50, 50]
    m = _one(C, C, C, C, ref=[np.nan, np.nan, np.nan, 50, np.nan, np.nan])
    m.unresolved = [{"day": m.days[3], "ticker": "T", "before": 100.0, "ref": 50.0}]
    r = RP.replay(m, [{"date": m.days[0], "tickers": ["T"]}], 4, 4, pol=RP.Policy(idle="cash"))
    assert r["summary"]["unresolved_corp"] == 1 and r["summary"]["dividends"] == 0
    m2 = _one(C, C, C, C, ref=[np.nan, np.nan, np.nan, 50, np.nan, np.nan], corp=[{"day": m.days[3], "ticker": "T", "action": "exchange", "ratio": 2}])
    r2 = RP.replay(m2, [{"date": m.days[0], "tickers": ["T"]}], 4, 4, pol=RP.Policy(idle="cash"))
    assert abs(r2["summary"]["twr"]) < 0.02 and r2["summary"]["dividends"] == 0


def test_synthetic_close_only_is_refused():
    m = replace(_market(1), integrity="SYNTHETIC_CLOSE_ONLY")
    with pytest.raises(ValueError):
        RP.replay(m, _entries(m), 20, 5)


def test_benchmark_uses_same_engine_and_reinvests_dividends():
    m = _market(2)
    m.corp.append({"day": m.days[40], "ticker": "0050", "action": "cash", "per_share": 3.0, "pay": m.days[50]})
    b = RP.bench_replay(m, m.days[21])
    s = b["summary"]
    assert s["dividends"] > 0 and s["fees"] > 0 and b["books"].rows[-1]["settled"] < 0.05 * s["nav"] * 100
    a = RP.replay(m, _entries(m), 20, 5)
    c = RP.compare(a, RP.bench_replay(m, a["summary"]["from"]))
    assert c["days"] == a["summary"]["days"] and c["log_excess"] == pytest.approx(np.log(1 + c["a_twr"]) - np.log(1 + c["b_twr"]))


# ------------------------------------------------------------------ RC13 第 5 頁：十個真實區間（公開開盤價只取報告列出的 C 段，其餘以報酬反算核對公式）
def test_rc13_case_c_formula():
    g = LG.gross_return(2045, 2160)
    n, e = LG.ratio_return(2045, 2160), LG.ratio_return(87.70, 91.50, etf=True)
    assert [round(x * 100, 3) for x in (g, n, e)] == [5.623, 4.916, 3.946] and round((n - e) * 100, 3) == 0.970
    d = LG.ratio_return(2045, 2160, slip_mult=2) - LG.ratio_return(87.70, 91.50, etf=True, slip_mult=2)
    assert round(d * 100, 3) == 0.864


def test_four_books_daily_from_sealed_lists_only():
    from pathlib import Path

    from kosto.bundle import Bundle
    p = Path(__file__).resolve().parents[1] / "artifacts" / "bundle.npz"
    if not p.exists():
        pytest.skip("沒有示範資料包")
    B = Bundle.load(p)
    q = [BK.day_str(d) for d in B.meta["q_days"]]
    sig = [BK.day_str(d) for d in B.sig_dates]
    r = np.random.default_rng(3)
    nm = [str(t) for t in B.tickers]
    k0 = q.index(sig[-12]) - 2
    log = [{"date": d, "h": "mid", "days": 20, "picks": list(r.choice(nm, 8, replace=False)), "sealed": i >= 1, "hash": f"h{i}"} for i, d in enumerate(q[k0:])]
    x = RP.four_books(B, {"horizons": {"mid": {"days": 20}, "long": {"days": 60}}, "auto": {"picks_log": log}})
    m = x["h"]["mid"]
    assert m["B0R"]["from"] == q[q.index(sig[-12]) + 1] and m["B0R"]["chain_ok"] and m["compare"]["days"] == m["B0R"]["days"] == m["0050"]["days"]   # 起點＝第一個封存的正式換股日
    assert x["h"]["long"]["state"] == "沒有封存名單" and x["REAL"]["state"] == "缺件" and x["B1b"]["state"] == "尚未建立"
    y = RP.four_books(B, {"horizons": {"mid": {"days": 20}}, "auto": {"picks_log": [dict(e, sealed=False) for e in log]}})
    assert y["h"]["mid"]["state"] == "沒有封存名單"                                                   # 未封存的不進帳


def test_reconcile_reports_missing_statement_instead_of_filling():
    b = rc13_book()
    assert BK.reconcile(b, None)["state"] == "缺件"
    ok = [{"day": "2026-12-22", "settled": 3_050_875, "nav": 3_059_975, "shares": {}}]
    assert BK.reconcile(b, ok)["state"] == "相符"
    bad = BK.reconcile(b, [{"day": "2026-12-22", "settled": 3_050_865}])
    assert bad["state"] == "有差異" and bad["diffs"][0]["diff"] == -10
