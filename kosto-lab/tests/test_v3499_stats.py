"""v3.49.9 第三次檢視：統計。90% 區間真的要蓋到約 90%；停用線停過不自動恢復；試行上限只在檢查點重算；多重試驗的離散度有下限；因子前一成對照逐檔重算。"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from kosto import evidence as EV
from kosto import verdicts as V

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("H,n", [(20, 24), (20, 96), (20, 300), (60, 48), (60, 150), (5, 48), (5, 300)])
def test_ninety_percent_interval_covers_about_ninety_percent(H, n):
    """每 5 天一份、持有 H 天的重疊名單，真正的平均是 0：區間要有 85% 以上的次數蓋到 0（3.49.8 中線 73～82%、長線 48～80%）。"""
    r, q, hit, S = np.random.default_rng(H * 1000 + n), max(1, H // 5), 0, 400
    for k in range(S):
        c = np.r_[0, np.cumsum(r.standard_t(5, n * 5 + H))]
        s = np.arange(n) * 5
        lo, hi = EV.block_ci(c[s + H] - c[s], q, boot=400, seed=k, overlap=True)
        hit += lo <= 0 <= hi
    assert .85 <= hit / S <= .985


def test_widening_factor_is_the_exact_missing_variance():
    q, b = 4, 8                                                                                           # 重疊 4 份、區塊 8 份
    rho = lambda k: max(0.0, 1 - k / q)                                                                   # noqa: E731
    full = 1 + 2 * sum(rho(k) for k in range(1, q))
    seen = 1 + 2 * sum(rho(k) * (1 - k / b) for k in range(1, q))
    m = 80 / b
    assert EV._widen(80, b, q) == pytest.approx(V.t_ratio(m - 1) * math.sqrt(m / (m - 1)) * math.sqrt(full / seen))
    assert EV._widen(10**9, 20, 1) == pytest.approx(1, abs=1e-6)


def test_a_stop_stays_stopped_until_a_new_version():
    r = np.random.default_rng(3)
    x = np.r_[r.normal(-.05, .02, 12), r.normal(.12, .02, 12)]
    assert V.kill("mid", x[:12], 20)["state"] == "退回基準"
    k = V.kill("mid", x, 20)
    assert k["state"] == "退回基準" and "不自動恢復" in k["lines"][0]["text"]


def test_pilot_cap_only_moves_at_checkpoints():
    r = np.random.default_rng(1)
    good = r.normal(.06, .05, 40)
    a, b = V.pilot_cap(good[:12], 20), V.pilot_cap(np.r_[good[:12], -.5 * np.ones(11)], 20)
    assert a["cap"] == .10 and b["cap"] == .10 and b["posterior"]["n"] == 12 and b["posterior"]["seen"] == 23
    assert V.pilot_cap(np.r_[good[:12], -.5 * np.ones(12)], 20)["cap"] == 0.0
    assert V.pilot_cap(np.r_[-.01 * np.ones(6), good[:5]], 20)["cap"] == 0.0                              # 還沒滿 12 份


def test_vectorised_rules_match_the_real_functions_and_the_saved_table():
    import importlib.util
    s = importlib.util.spec_from_file_location("rp", ROOT / "verification" / "rule_power.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    assert m.selfcheck(60) == 0
    t = json.loads((ROOT / "kosto" / "data" / "rule_power.json").read_text(encoding="utf-8"))
    assert t["rules"] == {"check_every": V.CHECK_EVERY, "floor_yr": V.FLOOR_YR, "prior_ir": V.PRIOR_IR}   # 規則改了就要重跑
    r = {(q["h"], q["te"], q["mu"]): q for q in t["rows"]}
    assert len(r) == 63 and r[("mid", .18, 0.0)]["stop_1y"] < .07 and r[("mid", .18, -.2)]["stop_3y"] > .6
    x, _, g = m.rules(m.draw("mid", 0.0, .18, 4000, 3, 11), "mid")
    assert abs((g >= 2).any(1).mean() - r[("mid", .18, 0.0)]["pilot10_3y"]) < .025


def test_multiple_testing_uses_at_least_the_luck_dispersion():
    import pandas as pd
    r, d = np.random.default_rng(0), pd.bdate_range("2023-01-02", periods=701)
    nav = lambda x: pd.Series(np.exp(np.r_[0, np.cumsum(x)]), d)                                          # noqa: E731
    b = r.normal(0, .01, 700)
    base = b + r.normal(.0008, .008, 700)
    lines = {f"L{k}": nav(base + r.normal(0, .0003, 700)) for k in range(8)}                              # 全是 B0 的小改版
    m = V.multiplicity(lines, nav(base), nav(b), {"n": 200, "n_strict": 1800})
    assert m["sr_sd_yr"] < .2 and m["sr_sd_used_yr"] == pytest.approx(math.sqrt(V.TRADING_DAYS / m["days"]))
    assert m["b0"]["hurdle_ir"] > 1.3


def test_top_decile_table_matches_a_loop():
    from types import SimpleNamespace as NS
    from kosto import evidence2 as E2
    r = np.random.default_rng(2)
    S, N, F = 60, 80, 3
    U = r.integers(0, 60000, (S, N, F)).astype(np.uint16)
    Z = [(U[i] / 60000 - .5).astype(np.float32) for i in range(S)]
    y = r.normal(0, .05, (S, N)) + .04 * (U[..., 0] > 54000)                                               # 只有第一個因子的前一成真的有用
    y[r.random((S, N)) < .05] = np.nan
    B = NS(factors=["a", "b", "c"], meta={"factor_zh": ["甲", "乙", "丙"]}, a={"U": U, "FWD": np.stack([y] * 3), "CAP": np.full((S, N), 1e12), "DTOP": np.zeros((S, N), bool)})
    R = NS(B=B, S=S, first_oos=5, holdout=35, cfg={"research": {"signal_step": 5}}, H=lambda h: 20)
    w = np.array([.5, -.3, 0.0])
    spec = NS(max_participation=.05, capital=1e6, top_k=8, block_dtop=True)
    old, E2.base = E2.base, lambda R, res, h: (None, None, spec, NS(members=[np.arange(N)] * S, Z=Z), [w] * S)
    try:
        t = E2.tops(R, {}, "mid")
    finally:
        E2.base = old
    assert [q["factor"] for q in t["rows"]] == ["a", "b"] and t["rows"][0]["read"] == "前一成兩段都為正"
    got = []
    for i in range(35, 60):
        ok = U[i, :, 1] > 0                                                                                # v3.50.0 定義更正（RC16 P0-03）：先固定前一成，再看報酬；沒有報酬的拿掉、不遞補
        x, f = -Z[i][ok, 1].astype(float), y[i][ok]
        k = max(4, int(round(ok.sum() * .1)))
        got.append(np.nanmean(f[x >= np.sort(x)[-k]]) - np.nanmean(f))
    assert t["rows"][1]["holdout_top"] == pytest.approx(np.mean(got)) and t["rows"][1]["holdout_dates"] == 25


def test_gate_bias_reports_the_size_of_blocked_stocks():
    from types import SimpleNamespace as NS
    from kosto import b1c
    M = np.tile(np.arange(1.0, 21.0), (3, 1))
    g = np.zeros((3, 20), bool)
    g[1:, :2] = True                                                                                      # 擋最小的兩檔
    r = b1c.gate_bias(NS(a={"MCAP": M}), [np.arange(20)] * 3, g, 0)
    assert r["size_pct"] == pytest.approx((.05 + .10) / 2) and r["dates"] == 2 and r["rate"] == pytest.approx(.2 / 3)


def test_entry_comparison_interval_accounts_for_overlapping_holding_periods():
    import pandas as pd
    from kosto import entry as EN
    r, hit, old = np.random.default_rng(4), 0, 0
    for k in range(150):
        c = np.r_[0, np.cumsum(r.normal(0, .01, 60 * 5 + 20))]
        d = [c[i * 5 + 20] - c[i * 5] for i in range(60)]
        s = pd.DataFrame([{"i": i, "ticker": "X", "rule": q, "ret_0050": v} for i, x in enumerate(d) for q, v in (("B", 0.0), ("A", x))])
        for o in (1, 4):
            t = EN.paired_ci(s, n_boot=400, seed=k, overlap=o).set_index("rule").loc["A"]
            ok = t["lo"] <= 0 <= t["hi"]
            hit, old = hit + (ok if o == 4 else 0), old + (ok if o == 1 else 0)
    assert hit / 150 >= .84 and old / 150 < .75
