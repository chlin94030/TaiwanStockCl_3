"""v3.49.7 決策檔：名單順序、資金比重、合格池分差、邊界名單（RC14 第 5、13 頁）。"""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from kosto import decisionfile as D
from kosto.replay import linear_weights

ROOT = Path(__file__).resolve().parents[1]


def _vd():
    sp = importlib.util.spec_from_file_location("vd97", ROOT / "verification" / "verify_decision.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def doc(n=30, blocked=(0, 3, 4)):
    rows = [{"t": f"{1000 + k}", "z": [round(1 - k / n - (0.004 * k) ** 2, 7)], "why": "M頭（多次攻不過）" if k in blocked else "", "rank": None} for k in range(n)]
    free = [r for r in rows if not r["why"]]
    for i, r in enumerate(free):
        r["rank"] = i + 1
    picks = [r["t"] for r in free[:8]]
    sc = [r["z"][0] for r in rows]
    el = [r["z"][0] for r in free]
    h = {"h": "mid", "weights": [1.0], "rows": rows, "top_k": 8, "hold_rank": 20, "prev": [], "picks": picks, "w": [round(x, 9) for x in linear_weights(8)], "weighting": "rank",
         "score_gap_at": {str(k): el[k - 1] - el[k] for k in (8, 16, 20)}, "score_gap_full_pool": {str(k): sc[k - 1] - sc[k] for k in (8, 16, 20)}}
    return {"schema": "kosto-decision-2", "asof": "2026-12-23", "horizons": {"mid": h}}


def seal(d):
    d = {k: v for k, v in d.items() if k != "sha256"}
    d["sha256"] = hashlib.sha256(json.dumps(d, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return d


def test_order_swap_with_same_members_is_rejected():
    V = _vd()
    d = doc()
    assert V.check(seal(d))["ok"]
    x = copy.deepcopy(d)
    p = x["horizons"]["mid"]["picks"]
    p[0], p[7] = p[7], p[0]                                                    # 成員集合相同；18.75% 與 6.25% 對調
    r = V.check(seal(x))
    assert not r["ok"] and not r["horizons"]["mid"]["order_ok"]


@pytest.mark.parametrize("w", [None, [0.125] * 8, linear_weights(7)])
def test_missing_or_wrong_weights_are_rejected(w):
    x = doc()
    x["horizons"]["mid"]["w"] = w
    r = _vd().check(seal(x))
    assert not r["ok"] and not r["horizons"]["mid"]["weights_ok"]


def test_full_pool_gap_in_place_of_eligible_gap_is_rejected():
    x = doc()
    h = x["horizons"]["mid"]
    assert h["score_gap_at"]["8"] != pytest.approx(h["score_gap_full_pool"]["8"])
    h["score_gap_at"] = h["score_gap_full_pool"]
    r = _vd().check(seal(x))
    assert not r["ok"] and not r["horizons"]["mid"]["eligible_gap_ok"]


def test_edge_lists_last_in_squeezed_and_blocked():
    x = doc()["horizons"]["mid"]
    sc = [r["z"][0] for r in x["rows"]]
    picks = x["picks"][:6] + [x["rows"][12]["t"], x["rows"][15]["t"]]           # 兩檔靠續抱留下，擠掉合格第 7、8 名
    e = D.edge_of(x["rows"], sc, picks, 8)
    assert e["last_in"] == {"t": x["rows"][15]["t"], "score": round(sc[15], 7), "rank": 13}
    assert e["squeezed_by_hold"] == x["picks"][6:8] and e["first_out"]["t"] == x["picks"][6] and e["first_out"]["rank"] == 7
    assert {b["t"] for b in e["blocked_top"]} == {"1000", "1003", "1004"}
