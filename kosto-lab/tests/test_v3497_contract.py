"""v3.49.7 資料契約：凍結底線、來源中斷隔離、人工解除（RC14 第 14 頁第 3 點）。"""
import json

import numpy as np
import pytest

from kosto import contract as CT


def slow(n=500, N=1000):
    return [(20 + k // 5) / N for k in range(n)]                       # 1,000 檔，每 5 期多缺一檔：2% → 12%


def dates(n):
    return [str(d) for d in np.datetime64("2023-01-06") + np.arange(n) * 7]


def test_rc14_slow_decay_is_caught_by_the_frozen_floor():
    h, d = slow(700), dates(700)
    N = 1000
    old = CT.judge({str(i) for i in range(118)}, {str(i) for i in range(119)}, N, h[:500])
    assert not old["halt"] and not old["watch"]                          # 3.49.6：停發、監看都沒有
    b = CT.freeze("f", d, h)
    first = {}
    for k in range(120, 700):
        c = int(round(h[k] * N))
        r = CT.judge({str(i) for i in range(c)}, {str(i) for i in range(c)}, N, h[:k], frozen=b, name="f", date=d[k])
        first.setdefault(r["frozen"], k)
    assert h[first["watch"]] < .085                                      # RC14 的 500 期（12%）之前就已經亮監看
    assert not b["provisional"] and b["to"] <= "2024-12-31" and first["watch"] < first["hold"] and h[first["watch"]] - b["median"] >= .05 and h[first["hold"]] - b["median"] >= .10 - 1e-9
    assert CT.freeze("f", d[:400], h[:400]) == b                         # 之後的資料不改變底線


def test_outage_does_not_stretch_the_threshold():
    h = [.02] * 60
    h[30:33] = [.6, .7, .65]
    assert CT.outages(h).tolist() == [False] * 30 + [True] * 3 + [False] * 27
    a, b = {str(i) for i in range(20)}, {str(i) for i in range(20, 80)}
    r = CT.judge(a, b, 1000, h, sudden=1.0)                              # 6% 缺值：若把中斷算進 p99（約 67%）就會放行
    assert r["isolated"] == 3 and r["p99"] == pytest.approx(.02) and r["halt"]
    f = CT.freeze("f", dates(60), h)
    assert f["n"] == 57 and f["median"] == .02


def test_release_is_explicit_time_limited_and_never_moves_the_floor(tmp_path):
    d = dates(500)
    b = CT.freeze("f", d, slow())
    p = tmp_path / "r.jsonl"
    p.write_text(json.dumps({"factor": "f", "from": d[480], "until": d[490], "by": "維護者", "why": "來源改版，已人工核對"}, ensure_ascii=False) + "\n", encoding="utf-8")
    rel = CT.load_releases(p)
    assert CT.against_frozen("f", d[485], .13, b, rel)["state"] == "released" and "維護者" in CT.against_frozen("f", d[485], .13, b, rel)["text"]
    assert CT.against_frozen("f", d[495], .13, b, rel)["state"] == "hold" and CT.against_frozen("g", d[485], .13, b, rel)["state"] == "hold"
    for bad in ({"factor": "f", "from": d[0], "until": d[1], "by": "x", "why": " "}, {"factor": "f", "from": d[0], "until": d[100], "by": "x", "why": "太久"}, {"factor": "f"}):
        p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
        with pytest.raises(ValueError):
            CT.load_releases(p)
    assert CT.against_frozen("f", d[485], .02, {**b, "median": .5}, rel)["state"] == "hold"                  # 底線被改 → 雜湊不符，不放行
    assert CT.load_releases() == []
