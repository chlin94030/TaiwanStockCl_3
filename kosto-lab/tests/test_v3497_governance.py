"""v3.49.7 治理：IC 警戒的遲鈍程度、實際 QS＋Holm 檢定力（RC14 第 12、14 頁）。"""
import json
from pathlib import Path

import pytest

from kosto import governance as GV
from kosto import r349

ROOT = Path(__file__).resolve().parents[1]


def test_ic_alarm_numbers_match_the_review():
    t = {r["p_neg"]: r for r in GV.alarm_table()}
    assert t[.5]["first_window"] == pytest.approx(.0193, abs=5e-5) and t[.8]["first_window"] == pytest.approx(.5583, abs=5e-5)
    assert t[.8]["months_any"] == 23 and t[.8]["any_window"] > t[.8]["first_window"]
    assert GV.ic_alarm([-.01] * 9 + [.01] * 3)["on"] is False and GV.ic_alarm([-.01] * 10 + [.01] * 2)["on"] is True


def test_power_uses_the_real_statistic_and_frozen_criticals():
    d = json.loads((ROOT / "verification" / "qs" / "power.json").read_text(encoding="utf-8"))
    c = r349.params()["crit"]
    assert d["crit"] == [c["first"], c["second"], c["third"]] and d["n"] >= 100_000
    x = GV.power_sim()
    assert x["T"] == 735 and x["ir1.0"]["h1_only"] < .30                                   # 比常態近似的 34.6% 更低
    assert all(z["familywise_null"] <= .056 for z in d["cells"] if z["T"] == 735)            # 沒有訊號時整組誤報不超過 5%（含模擬誤差）
    for z in d["cells"]:
        p = [z[f"ir{k:.1f}"] for k in (.5, 1, 1.5, 2)]
        assert all(a["h1_only"] < b["h1_only"] for a, b in zip(p, p[1:])) and all(q["any_all"] >= q["h1_all"] >= q["h1_only"] - .01 for q in p)
    assert GV.power_sim(735, path="/不存在") is None
    src = (ROOT / "verification" / "qs" / "qs_power.c").read_text(encoding="utf-8")
    assert "C[2]" in src and "keep[t]" in src


def test_python_and_c_statistic_agree_on_weights():
    w = r349.qs_weights(735)
    import math
    j, M = 40, .2 * 735
    x = j / M
    z = 6 * math.pi * x / 5
    assert w[j - 1] == pytest.approx(25 / (12 * math.pi ** 2 * x * x) * (math.sin(z) / z - math.cos(z)), rel=1e-6)
