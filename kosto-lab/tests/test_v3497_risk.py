"""v3.49.7 風控：RC14 第 13、14 頁的帳戶與狀態機反例。"""
import json
import random

import numpy as np
import pandas as pd
import pytest

from kosto import account as AC
from kosto import sessions as SS

MIX, ST = {"mid": .5, "0050": .5}, {"mid": .52125, "0050": .425}


def test_merge_into_0050_moves_the_weight_not_just_the_text():
    p = AC.plan(1e6, MIX, ST)
    assert p["seats"] == 0 and p["weights"]["mid"] == 0 and p["stock_amount"] == 0 and p["round_trip"] is None      # 3.49.6：文字說併入，權重仍 20.61%
    assert p["weights"]["0050"] == pytest.approx(2 * .206076618, abs=1e-8) and sum(p["weights"].values()) + p["cash"] == pytest.approx(1)
    assert p["stress"] <= .195 + 1e-12 and p["budget_left"] == pytest.approx(.195 - p["stress"])
    hot = AC.plan(1e6, MIX, {"mid": .3, "0050": .6})                                                                 # 0050 壓力較大時不能一比一搬
    assert hot["stress"] <= .195 + 1e-12 and hot["weights"]["mid"] == 0


def test_seat_floor_follows_the_fee_schedule():
    cm = AC.CostModel(min_fee_board=1, min_fee_odd=1)
    p = AC.plan(1e6, MIX, ST, cm=cm)
    assert p["seats"] == 8 and p["seat_floor"] == pytest.approx(1 / .000855)                                         # 只改費率，席位下限自動跟著變
    assert AC.seat_floor(AC.Rules(), AC.CostModel()) == pytest.approx(23391.8, abs=.1)
    assert AC.min_capital(MIX, ST) / 1e4 == pytest.approx(363, abs=1) and AC.min_capital(MIX, ST, seats=8) / 1e4 == pytest.approx(726, abs=3)


def test_pending_locked_and_settlement_are_deducted_first():
    big = AC.plan(2e7, MIX, ST)
    q = AC.plan(2e7, MIX, ST, pending=5e5, locked=1e6)
    assert q["free_stock"] == pytest.approx(big["stock_amount"] - 1.5e6)
    q = AC.plan(2e7, MIX, ST, cash=2e6, settle_due=1.5e6, pending=1e5)
    assert q["free_stock"] == pytest.approx(4e5)                                                                      # 現金扣掉未交割與掛單後只剩 40 萬
    q = AC.plan(1e6, MIX, ST, locked=3e5)                                                                             # 動不了的 30% 已超過 20.6% 目標
    assert q["overcommitted"] and q["weights"]["mid"] == pytest.approx(.3) and q["stress"] <= .195 + 1e-12
    q = AC.plan(1e6, MIX, ST, locked=1e5)                                                                             # 併入時動不了的留在原處
    assert q["seats"] == 0 and q["weights"]["mid"] == pytest.approx(.1) and q["stress"] <= .195 + 1e-12


def lock(g, day="2026-06-01"):
    g.step("2026-05-29", 1.0, True)
    assert g.step(day, .82, True)["state"] == "LOCK"


def test_sixty_calls_on_one_day_do_not_unlock():
    g = AC.Governor()
    lock(g)
    for _ in range(60):
        r = g.step("2026-06-02", .82, True)
    assert r["state"] == "LOCK" and g.wait == 1 and r["exposure"] == 0
    with pytest.raises(ValueError, match="倒退"):
        g.step("2026-06-01", .82, True)
    assert g.step("2026-06-06", .82, True)["note"] == "休市日，不前進" and g.wait == 1                               # 星期六
    for bad in (float("nan"), 0, -1):
        with pytest.raises(ValueError):
            g.step("2026-06-03", bad, True)


def test_same_day_correction_replays_the_day_once():
    a, b = AC.Governor(), AC.Governor()
    for g in (a, b):
        g.step("2026-05-29", 1.0, True)
    a.step("2026-06-01", .82, True)                                                                                   # 先報錯的淨值 → 鎖定
    assert a.state == "LOCK"
    a.step("2026-06-01", .95, True)                                                                                   # 當天更正
    b.step("2026-06-01", .95, True)
    x, y = a.state_dict(), b.state_dict()
    assert x == y and a.state == "RUN" and not a.log


def test_budget_after_two_resets_is_capped_by_lifetime_room():
    assert AC.life_room(.6724, 1.0, .35) == pytest.approx(.0283, abs=5e-5)
    g = AC.Governor(AC.Rules(floor=.1))
    d = 0
    for nav in (1.0, .82, .6724):
        r = g.step(d, nav, True)
        for _ in range(60):
            d += 1
            r = g.step(d, nav, True)
        d += 1
    assert r["state"] == "RUN" and r["round_room"] == pytest.approx(.195) and r["life_room"] == pytest.approx(.0283, abs=5e-5)
    assert r["budget"] == pytest.approx(r["life_room"])                                                               # 3.49.6 給 19.5%
    assert g.step(d, .6724, True, stress=.02)["budget"] == pytest.approx(r["life_room"] - .02)                        # 再扣既有壓力
    assert g.step(d, .6724, True, stress=.05)["budget"] == 0
    p = AC.plan(1e7, MIX, ST, budget=r["budget"])
    assert p["stress"] <= r["budget"] + 1e-12
    h = AC.Governor()                                                                                                 # 預設 floor 25%：終身餘裕太小就停用等人決定
    assert h.step(0, 1.0, True)["state"] == "RUN" and h.step(1, .6724, True)["state"] == "STOP"


def test_restart_any_day_gives_the_same_path():
    R = random.Random(7)
    days = [str(d.date()) for d in pd.bdate_range("2025-01-02", "2026-11-30") if SS.trading("TW", d.date())]
    nav, x = [], 1.0
    for _ in days:
        x *= 1 + R.gauss(-.0006, .017)
        nav.append(x)
    up = [R.random() < .6 for _ in days]
    a, b = AC.Governor(), AC.Governor()
    for d, v, u in zip(days, nav, up):
        ra = a.step(d, v, u)
        b = AC.Governor.from_dict(json.loads(json.dumps(b.state_dict())))
        assert b.step(d, v, u) == ra
    assert a.state_dict() == b.state_dict() and a.log


def test_input_guard_dedups_and_refuses_conflicts():
    g = AC.Governor()
    rows = [{"day": "2026-06-02", "nav": .99}, {"day": "2026-06-01", "nav": 1.0}, {"day": "2026-06-02", "nav": .99}]
    assert [r["day"] for r in AC.feed(g, rows, lambda d: True)] == ["2026-06-01", "2026-06-02"] and g.n == 2
    assert AC.feed(g, rows, lambda d: True) == []
    with pytest.raises(ValueError, match="兩個不同"):
        AC.feed(g, rows + [{"day": "2026-06-02", "nav": .98}], lambda d: True)


def test_lifetime_floor_is_never_crossed_when_budget_is_respected():
    r = np.random.default_rng(3)
    for k in range(300):
        g, nav = AC.Governor(), 1.0
        for i in range(400):
            o = g.step(i, nav, bool(r.random() < .7))
            nav *= 1 - o["budget"] * r.uniform(0, 1)                                                                  # 每天的損失不超過給的額度
        assert nav > .65
