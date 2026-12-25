"""v3.49.8 影子線當日封存、逐期硬上限、研究證據第二組。"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import evidence2 as E2
from kosto import shadow as SH

RES = {"protocol": {"last_date": "2026-12-28"}, "data_status": {"final": True}}


def lists(d="2026-12-28", picks=("1101", "1102")):
    return {"date": d, "rows": {"TILT0": {"since": "2026-12-28", "mid": {**SH.entry("TILT0", list(picks)), "days": 20}}}}


def test_seal_only_after_2300_final_and_never_overwritten():
    a = SH.seal({}, lists(), RES, "2026-12-28 22:59")
    assert not a["TILT0"]["mid"][0].get("sealed")                                                    # 太早：只記名單，不算正式
    b = SH.seal(a, lists(), RES, "2026-12-28 23:05")
    assert b["TILT0"]["mid"][0]["sealed"] and len(b["TILT0"]["mid"]) == 1
    c = SH.seal(b, lists(picks=("2330",)), RES, "2026-12-28 23:40")
    assert c["TILT0"]["mid"][0]["picks"] == ["1101", "1102"]                                          # 已封存就不能改
    assert not SH.seal({}, lists(), {**RES, "data_status": {"final": False}}, "2026-12-28 23:05")["TILT0"]["mid"][0].get("sealed")
    assert SH.seal({}, lists("2026-12-24"), RES, "2026-12-28 23:05") == {}                            # 名單日和今天的研究不同
    assert "TILT0" not in SH.seal({}, {**lists(), "rows": {"TILT0": {**lists()["rows"]["TILT0"], "since": "2026-12-29"}}}, RES, "2026-12-28 23:05")     # 前瞻起點之前不收


def test_tilt_lines_use_equal_and_half_weights():
    a, b = SH.entry("TILT0", list("abcdefgh")), SH.entry("TILT5", list("abcdefgh"))
    assert a["w"] == [.125] * 8 and b["w"][0] == pytest.approx(.15625) and b["w"][-1] == pytest.approx(.09375)
    assert SH.entry("W1", list("abcdefgh"))["w"][0] == pytest.approx(.1875)


def test_compare_counts_sealed_only_and_withholds_judgement():
    days = pd.bdate_range("2026-12-28", periods=30)
    B = SimpleNamespace(days=days, tickers=["1101", "1102"], meta={"etf_tickers": ["0050"], "etf_days": [str(d.date()) for d in days]},
                        a={"R": np.zeros((30, 2)), "OC": np.zeros((30, 2)), "BENCH": np.zeros(30), "ETF_OPEN": np.full((30, 1), 100.0), "ETF_CLOSE": np.full((30, 1), 100.0)})
    e = {"date": "2026-12-28", "h": "mid", "days": 20, "picks": ["1101", "1102"], "w": [.5, .5]}
    base = [{**e, "sealed": True}]
    r = SH.compare(B, {"TILT0": {"mid": [{**e, "sealed": True}, {**e, "date": "2026-12-29"}]}}, base)[0]
    assert r["listed"] == 2 and r["sealed"] == 1 and r["comparable"] == 1 and r["independent"] == 1 and "不下判斷" in r["text"]


def test_hard_cap_holds_every_period_while_the_estimated_target_does_not():
    r = np.random.default_rng(0)
    F = ["t_rs120", "f_rev_accel", "f_ep", "t_lowidio"]
    S, n = 30, 60
    Z = [r.normal(0, r.uniform(.3, 2), (n, 4)) - .0 for _ in range(S)]
    view = SimpleNamespace(members=[np.arange(n)] * S, Z=Z)
    B = SimpleNamespace(factors=F, a={"CAP": np.full((S, n), 1e12), "DTOP": np.zeros((S, n), bool)}, sig_dates=pd.bdate_range("2026-01-02", periods=S))
    R = SimpleNamespace(B=B, first_oos=0, S=S)
    spec = SimpleNamespace(max_participation=.01, capital=1e6, top_k=8, block_dtop=True)
    W = [np.array([.5, .3, .1, .1])] * S
    H = E2.cap_hard(R, view, W, spec)
    lg = E2.cap_log(R, view, W, H, spec)
    assert max(x["after"] for x in lg) <= E2.LIMIT + 1e-6 and max(x["before"] for x in lg) > .8
    assert all(np.allclose(h[2:], w[2:]) for h, w in zip(H, W)) and all(0 <= x["k"] <= 1 for x in lg)


def test_registry_lists_every_new_line_before_its_forward_start():
    from pathlib import Path
    rows = [json.loads(x) for x in (Path(__file__).resolve().parents[1] / "config/research_registry.jsonl").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    new = {r["variant_id"]: r for r in rows if r.get("forward_start_date") == "2026-12-28"}
    assert set(new) == {"B1c", "TILT0", "TILT5", "S5", "CAP55H", "EQ4-VI", "HLD", "EV8"}
    assert all(r["preregistered_at"] < r["forward_start_date"] for r in new.values())
    from kosto.watch import ITEMS
    assert {i["key"] for i in ITEMS if i.get("since") == "2026-12-28"} == set(new) - {"B1c"}
