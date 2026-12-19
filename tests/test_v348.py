"""v3.48 截長補短（docs/v3.48_protocol.md）：綜合分決策層、個股現行細節、跨端一致、呈現。舊測試全部保留，這裡只新增。"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).parent))
from _v348_fixture import dbundle  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def dec():
    from kosto import compdecide as CD
    B, X = dbundle()
    return B, CD.run(B)


# ------------------------------------------------------------------ A. 決策層
def test_protocol_written_before_code():
    p = (ROOT / "docs/v3.48_protocol.md").read_text(encoding="utf-8")
    for k in ("comp-decide-348", "**3 檔**", "2.6", "G1", "只收第一次", "details-v1", "mobile-346"):
        assert k in p
    assert (ROOT / "docs/v348/模型評析.md").is_file()


def test_screen_reasons_and_no_lookahead():
    from kosto import composite as CP, compdecide as CD
    B, _ = dbundle(S=60, N=20, seed=5)
    el = CP.eligible(B)
    L = CD.levels(B)
    safe, why = CD.screen(B, L, el)
    i = 40
    j_hi = int(np.nanargmax(L["I"][i] / L["ma20"][i]))
    L2 = {k: v.copy() for k, v in L.items()}
    L2["ceil"][i, j_hi] = L2["I"][i, j_hi] * 0.99                     # 收盤高於追價上限
    s2, w2 = CD.screen(B, L2, el)
    assert not s2[i, j_hi] and CD.REASONS[w2[i, j_hi] - 1] == "超出追價上限"
    B.a["CLOSE"] = B.a["CLOSE"].copy()
    B.a["CLOSE"][i, 0] = 9.5
    s3, w3 = CD.screen(B, L, el)
    assert CD.REASONS[w3[i, 0] - 1] == "股價低於 10 元"
    # 改動訊號日之後的報酬，訊號日的合格判斷不變（不偷看未來）
    t = int(B.sig_pos[i])
    B2, _ = dbundle(S=60, N=20, seed=5)
    B2.a["R"] = B2.a["R"].copy()
    B2.a["R"][t + 1:] *= -3
    L3 = CD.levels(B2)
    for k in ("I", "ma20", "ma60", "vol", "ceil"):
        assert np.allclose(L3[k][: i + 1], L[k][: i + 1], equal_nan=True)


def test_pick_max_three_ties_by_code_and_threshold_inclusive():
    from kosto import compdecide as CD
    s = np.array([70.0, 80.0, 80.0, 69.999999, 75.0, 90.0])
    safe = np.array([True, True, True, True, True, False])
    tk = ["3005", "3002", "3001", "3003", "3004", "3000"]
    p = CD.pick(s, safe, 70, tk)
    assert [tk[j] for j in p] == ["3001", "3002", "3004"]          # 同分依代碼、最多 3 檔、不合格不選
    assert [tk[j] for j in CD.pick(s, safe, 80, tk)] == ["3001", "3002"]
    assert CD.pick(s, safe, 95, tk) == []                             # 沒人過門檻＝空手


def test_batch_fill_rules_and_exit_limit():
    from kosto import composite as CP, compdecide as CD
    B, _ = dbundle(S=60, N=20, seed=9)
    el = CP.eligible(B)
    fwd = np.asarray(B.a["FWD"][1], float)
    i, H, cost = 30, 20, 0.0067
    t = int(B.sig_pos[i])
    R, OC = B.a["R"].copy(), B.a["OC"].copy()
    R[t + 1, 0] = 0.05; OC[t + 1, 0] = 0.0                            # 開盤跳空 +5%：買不到
    R[t + 1, 1] = 0.01; OC[t + 1, 1] = 0.0                            # 開盤 +1%：成交
    R[t + H + 1, 1] = -0.10; OC[t + H + 1, 1] = 0.0                   # 出場日開盤跌停
    B.a["R"], B.a["OC"] = R, OC
    cr = np.full(20, 1.05)
    r = CD.batch(B, i, H, [0, 1], el[i], fwd, cr, cost)
    assert r["fills"] == 1 and r["legs"] == 2
    exp1 = (1 + fwd[i, 1]) * 0.9 - 1 - cost
    assert abs(r["net"] - (0 + exp1) / 2) < 1e-12                      # 沒買到的部位＝現金 0，不遞補
    cr2 = cr.copy(); cr2[1] = 1.005                                    # 開盤 +1% 高於追價上限 +0.5% → 也不成交
    assert CD.batch(B, i, H, [1], el[i], fwd, cr2, cost)["fills"] == 0
    assert CD.batch(B, i, H, [], el[i], fwd, cr, cost) == {"empty": True}
    assert CD.batch(B, len(B.sig_pos) - 1, 80, [1], el[-1], fwd, cr, cost) is None   # 持有期超過資料尾端＝還沒到期


def test_non_overlapping_schedule():
    from kosto import composite as CP, compdecide as CD
    B, _ = dbundle()
    cal = CP.Calendar(B)
    for H in (5, 20, 60):
        dev, hold = CD.schedule_rows(cal, H)
        both = np.r_[dev, hold]
        assert np.all(np.diff(cal.sp[both]) >= H)                      # 持有期互不重疊
        assert np.all(cal.sp[dev] + H + 1 <= cal.sp[cal.holdout])      # 開發期的持有期結束在保留期之前
        assert np.all(hold >= cal.holdout)


def test_run_threshold_rules_and_today(dec):
    from kosto import composite as CP, compdecide as CD
    B, out = dec
    assert out["policy"] == "comp-decide-348"
    for h in CP.HZ:
        o = out[h]
        assert "error" not in o, o.get("error")
        assert o["T"] in CP.THRESHOLDS
        ok = [r for r in o["table"] if r["ok"]]
        if ok:
            assert o["calibrated"] and o["T"] == max(ok, key=lambda r: (r["lower"], r["n"]))["T"]
        else:
            assert not o["calibrated"] and o["T"] == CD.FALLBACK_T and not o["pass"]
        for r in o["table"]:
            assert r["ok"] == CD.passed(r, 8)
        t = o["today"]
        assert len(t["picks"]) <= 3
        rows = {r["ticker"]: r for r in t["rows"]}
        for tk in t["picks"]:
            assert rows[tk]["state"] == "入選" and rows[tk]["score"] >= o["T"] - 1e-9
            assert rows[tk]["price"] <= rows[tk]["ceiling"] + 1e-6 and rows[tk]["price"] >= rows[tk]["ma60"] - 1e-6
        better = [r for r in t["rows"] if not r["pick"] and r["state"] in ("合格但非前三",)]
        if len(t["picks"]) < 3:
            assert not better                                          # 有合格的人卻沒選滿 3 檔＝錯
        assert len(t["digest"]) == 64
    assert out["long"]["hold"]["n"] < 12 and out["long"]["long_note"] == "樣本不足，仍待實證"
    assert out["mid"]["pass"]                                          # 合成資料裡真的有訊號的期間會通過（只驗程式，不代表真實績效）


def test_composite_output_unchanged_by_stash():
    from kosto import composite as CP
    B, _ = dbundle(seed=21)
    a = CP.run(B, horizons=("mid",))["mid"]
    CP.LAST.clear()
    b = CP.run(B, horizons=("mid",))["mid"]
    assert a["T"] == b["T"] and a["mode"] == b["mode"]
    pd.testing.assert_frame_equal(a["latest"], b["latest"])


def test_gate_g1_blocks_on_no_wind():
    from kosto import composite as CP, compdecide as CD
    B, _ = dbundle(seed=4)
    cal = CP.Calendar(B)
    el = CP.eligible(B)
    L = CD.levels(B)
    safe, _ = CD.screen(B, L, el)
    S = np.full(safe.shape, 99.0)
    fwd = np.asarray(B.a["FWD"][1], float)
    cr = L["ceil"] / L["I"]
    dev, _ = CD.schedule_rows(cal, 20)
    off = CD.evaluate(B, S, safe, el, fwd, cr, dev, 70, 20, 0.0067, gate=["無風"] * cal.S)
    assert off["n"] == 0 and off["empty"] == len(dev)
    w = CD.market_wind(B)
    assert len(w) == cal.S and set(w) <= {"", "強風", "亂流", "陣風", "無風"} and w[-1]


def test_forward_log_first_only_and_settlement(dec):
    from kosto import compdecide as CD
    B, out = dec
    o2 = json.loads(json.dumps({h: out[h] for h in ("short", "mid", "long")}, default=float))
    for h in o2:
        o2[h]["today"]["date"] = "2026-12-16"
    lg = CD.log_decisions([], o2)
    assert len(lg) == 3 and all(x["policy"] == "comp-decide-348" for x in lg)
    o3 = json.loads(json.dumps(o2))
    o3["mid"]["today"]["picks"] = ["9999"]
    assert CD.log_decisions(lg, o3) == lg                              # 同一天、同一期間只收第一次
    o4 = json.loads(json.dumps(o2))
    for h in o4:
        o4[h]["today"]["date"] = "2026-12-01"
    assert CD.log_decisions([], o4) == []                              # 前瞻起始日之前不記
    # 用資料包裡已到期的訊號日當作過去的紀錄來結算
    old = []
    for i in range(60, 120, 4):
        d = str(pd.DatetimeIndex(B.sig_dates)[i].date())
        old.append({"date": d, "h": "mid", "H": 20, "policy": CD.POLICY, "picks": [B.tickers[0], B.tickers[1]],
                    "ref": {B.tickers[0]: [1.0, 2.0], B.tickers[1]: [1.0, 2.0]}})
    st = CD.settle_log(B, old)["mid"]
    assert st["records"] == len(old) and st["n"] >= 10 and np.isfinite(st["mean"])


def test_cli_wires_decision_layer():
    src = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert "compdecide.run(B" in src and "decide_log" in src and "compdecide.settle_log" in src


# ------------------------------------------------------------------ B. 個股現行細節（兩端一致）
def test_details_cross_end_parity():
    sys.path.insert(0, str(ROOT / "verification"))
    import compare_details
    assert compare_details.main(ROOT / "mobile/src") == 12


def test_details_definitions_by_hand():
    from kosto import details as DT
    c = [100.0 + 0.5 * k for k in range(121)]                         # 一路上漲：多頭排列、創 20 日新高、強或亂流
    p = list(c)
    o = [x - 0.2 for x in c]                                          # 每天收紅
    a = [1e8] * 120 + [3.5e8]
    d = DT.stock(c, p, o, a)
    assert d["align"] == "多頭排列" and "創20日新高" in d["tags"] and d["redk"] == 121 and "連121紅K" in d["tags"]
    assert abs(d["ma20"] - np.mean(c[-20:])) < 1e-9 and abs(d["volr"] - 3.5) < 1e-12 and d["pos60"] == 1.0
    assert d["rsi"] == 100.0 and abs(d["hi20"]) < 1e-12 and abs(d["stop7"] - c[-1] * 0.93) < 1e-9
    flat = DT.stock([50.0] * 121, [50.0] * 121, [50.0] * 121, [1e7] * 121)
    assert flat["pos60"] == 0.5 and flat["rsi"] == 50.0 and flat["wind"] == "亂流" and flat["redk"] == 0
    assert DT.stock(c[:100], p[:100], o[:100], a[:100]) is None       # 不足 121 日不給細節
    assert DT.confirm(d)["ok"] in (True, False) and DT.confirm(None) == {"ok": False, "miss": ["資料不足"]}
    bad = dict(d, align="空頭排列", wind="無風", tags=["跌破月線"])
    assert DT.confirm(bad)["miss"] == ["均線空頭排列", "個股無風", "跌破月線"]


def test_daily_scores_unchanged_by_details():
    """details-v1 只顯示：加上細節前後，分數、門檻、名單完全相同（策略識別碼也不變）。"""
    from kosto import daily_data as dt, daily_model as dm
    f = dt.demonstration("TW").subset("個股")
    out = dm.run(f, 20)
    assert out["policy"] == "daily-345.r1"
    assert all("detail" in r for r in out["rows"]) and out["wind"]["basis"] == "母池等權代理（非大盤）"
    leaders = set(out["leaders"])
    for r in out["rows"]:
        assert (r["confirm"] is not None) == (r["ticker"] in leaders)
    json.dumps(out, allow_nan=False, default=str)
