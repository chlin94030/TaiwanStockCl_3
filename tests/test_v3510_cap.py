"""3.51.0 部位上限只有一個答案（RC17 P0-C、7.1、7.2）：證據上限、同意的試行、此刻可新增三個數字分開；任何一道門沒開就是 0；放行門檻用模擬校準過，不靠運氣。"""
import ast
import importlib.util
import json
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import verdicts as V

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
GOOD = .06 + np.tile([.01, -.01], 6)                                                          # 12 份，平均 +6%，很穩


def ran(x, H=20):
    """用一段假行情跑出指定的費後超額：每份名單只有一檔，互不重疊；0050 不動。回傳（資料包, 名單）。"""
    n = len(x)
    days = pd.bdate_range("2026-01-05", periods=n * (H + 1) + 3)
    R = np.zeros((len(days), 1))
    c = np.full((len(days), 1), 100.0)
    b = SimpleNamespace(days=days, tickers=["A"], meta={"etf_tickers": ["0050"], "etf_days": days}, a={"R": R, "OC": np.zeros_like(R), "BENCH": np.zeros(len(days)), "ETF_OPEN": c, "ETF_CLOSE": c})
    log = []
    for k, v in enumerate(x):
        t = k * (H + 1)
        R[t + 3, 0] = v + .0030                                                              # 個股成本 0.671% − 0050 成本 0.371%
        log.append({"date": str(days[t].date()), "h": "mid", "days": H, "picks": ["A"], "w": [1.0], "sealed": True})
    return b, log


def fn(names, env):
    tree = ast.parse(APP)
    for n in names:
        node = next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == n)
        exec(ast.get_source_segment(APP, node), env)
    return env


ACC = {"authorised": .05, "stress_room": .2, "tradable": .3}
OK = {"stale": False, "final": True, "account": ACC, "today": "2027-02-01"}
RUN = {"state": "延長觀察"}


# ---------------------------------------------------------------- 3.50.0 重現得出來的錯
def test_twelve_noisy_wins_do_not_give_ten_percent():
    """12 份平均 +3.4%、標準差 6%：運氣就做得到。3.50.0 的規則（後驗機率 80%）會給 10%。"""
    x = np.random.default_rng(5).normal(0, 1, 12)
    x = (x - x.mean()) / x.std(ddof=1) * .06 + .034
    b, log = ran(x)
    r = V.assess(b, log, {})["rows"]["mid"]
    assert r["n"] == 12 and r["cap"]["cap"] == 0.0
    assert V.pilot_cap(x, 20)["cap"] == .10                                                  # 封存的舊規則，留著對照


def test_a_strong_record_gives_five_percent_not_ten():
    b, log = ran(GOOD)
    r = V.assess(b, log, {})["rows"]["mid"]
    assert r["cap"]["cap"] == .05 and r["cap"]["mean"] == pytest.approx(.06, abs=1e-6) and r["cap"]["low"] > 0


def test_a_warning_and_a_positive_cap_never_appear_together():
    """同一次執行曾經同時輸出「人工檢視、停止加碼」和 10%。"""
    from kosto import capgate as G
    ev = G.evidence(GOOD, "mid")
    assert ev["cap"] == .05
    k = V.kill("mid", GOOD, 20, monthly_ic=[-.01] * 10 + [.02] * 2)
    assert k["state"] == "人工檢視"
    g = G.gate("mid", ev, k, OK)
    assert g["addable"] == 0 and g["evidence"] == .05 and g["stop"] == "沒被停用" and "人工檢視" in g["gap"]


# ---------------------------------------------------------------- 一正多負
def test_the_only_way_to_five_percent_is_every_gate_open():
    from kosto import capgate as G
    g = G.gate("mid", G.evidence(GOOD, "mid"), RUN, OK)
    assert g["addable"] == .05 and not g["blockers"] and g["stop"] == "" and all(x["ok"] for x in g["steps"]) and len(g["steps"]) == 6


@pytest.mark.parametrize("ctx,stop", [({"stale": True}, "資料最新"), ({"stale": None}, "資料最新"), ({"final": False}, "資料定版"), ({"final": None}, "資料定版"), ({"account": None}, "帳戶授權"),
                                      ({"account": {**ACC, "stress_room": None}}, "帳戶授權"), ({"account": {**ACC, "tradable": None}}, "帳戶授權"), ({"dirty": ["B0 帳對不平"]}, "帳對得平"), ({"fills": {"n": 3, "reconciled": False}}, "帳對得平")])
def test_any_closed_gate_means_zero(ctx, stop):
    from kosto import capgate as G
    g = G.gate("mid", G.evidence(GOOD, "mid"), RUN, {**OK, **ctx})
    assert g["addable"] == 0 and g["stop"] == stop and g["gap"]


@pytest.mark.parametrize("state", ["停用", "退回基準", "人工檢視", ""])
def test_a_stopped_or_unjudged_model_adds_nothing_even_with_consent(state):
    from kosto import capgate as G
    s = [{"kind": "cost_pilot", "h": "mid", "cap": .05, "date": "2027-01-04", "until": "2027-06-30", "decision": "approve"}]
    g = G.gate("mid", G.evidence(GOOD, "mid"), {"state": state} if state else None, {**OK, "signoff": s})
    assert g["addable"] == 0 and g["consent"] == .05 and g["stop"] == "沒被停用"


def test_the_smallest_limit_wins_and_zero_room_is_zero():
    from kosto import capgate as G
    ev = G.evidence(GOOD, "mid")
    a = G.gate("mid", ev, RUN, {**OK, "account": {"authorised": .04, "stress_room": .02, "tradable": .03}})
    assert a["addable"] == .02 and a["binding"] == "壓力後餘裕"
    assert G.gate("mid", ev, RUN, {**OK, "account": {**ACC, "tradable": 0.0}})["addable"] == 0


# ---------------------------------------------------------------- 證據上限
def test_evidence_waits_for_the_checkpoint_and_never_peeks():
    from kosto import capgate as G
    assert G.evidence(GOOD[:11], "mid")["cap"] == 0 and "11／12" in G.evidence(GOOD[:11], "mid")["why"]
    a, b = G.evidence(GOOD, "mid"), G.evidence(np.r_[GOOD, np.full(11, -.5)], "mid")
    assert a["cap"] == b["cap"] == .05 and b["used"] == 12 and b["n"] == 23                     # 第 13～23 份要等下一個檢查點
    assert G.evidence(np.r_[GOOD, np.full(12, -.5)], "mid")["cap"] == 0


def test_each_horizon_needs_its_own_sample():
    from kosto import capgate as G
    assert G.NEED == {"short": 52, "mid": 12, "long": 12}
    assert G.evidence(GOOD, "short")["cap"] == 0 and G.evidence(GOOD[:4], "long")["cap"] == 0   # 長線每 4 份檢視一次，但要 12 份才可能放行
    ev = {h: G.evidence(GOOD if h == "mid" else [], h) for h in G.H}
    gs = {h: G.gate(h, ev[h], RUN, OK) for h in G.H}
    assert {h: g["addable"] for h, g in gs.items()} == {"short": 0.0, "mid": .05, "long": 0.0} and G.total(gs) == .05


def test_lists_that_look_like_each_other_are_observed_only():
    from kosto import capgate as G
    x = .05 + .02 * np.sign(np.sin(np.arange(12) / 12 * 2 * np.pi + .1))                       # 前六份一樣高、後六份一樣低
    e = G.evidence(x, "mid")
    assert e["phi"] > G.PHI_MAX and e["cap"] == 0 and "只觀察" in e["why"]


def test_evidence_alone_never_jumps_above_five_percent():
    from kosto import capgate as G
    many = np.tile(GOOD, 6)
    ev = G.evidence(many, "mid")
    assert ev["cap"] == .05 and ev["used"] == 72
    wide = [{"kind": "expand", "h": "mid", "cap": .10, "date": "2027-01-04", "until": "2027-06-30", "decision": "approve"}]
    ctx = {**OK, "account": {"authorised": .3, "stress_room": .3, "tradable": .3}, "robust": {k: True for k in V.SIX}, "fills": {"n": 60, "reconciled": True}, "signoff": wide}
    assert G.gate("mid", ev, RUN, {**ctx, "signoff": []})["addable"] == .05
    assert G.gate("mid", ev, RUN, ctx)["addable"] == .10
    for k in ({"fills": {"n": 59, "reconciled": True}}, {"robust": {**{q: True for q in V.SIX}, "滑價加倍": False}}, {"robust": {}}, {"today": "2027-07-01"}):
        assert G.gate("mid", ev, RUN, {**ctx, **k})["addable"] == .05
    assert G.gate("mid", G.evidence(GOOD, "mid"), RUN, ctx)["addable"] == .05                  # 只有一次檢查點
    assert G.gate("mid", G.evidence([], "mid"), RUN, ctx)["addable"] == 0                      # 沒有證據時，擴大的核准不能自己開門
    big = [{**wide[0], "cap": .9}]
    assert G.gate("mid", ev, RUN, {**ctx, "signoff": big, "account": {"authorised": .9, "stress_room": .9, "tradable": .9}})["addable"] == .40


# ---------------------------------------------------------------- 使用者自己同意的試行
def test_consent_must_name_the_horizon_be_in_date_and_be_an_approval():
    from kosto import capgate as G
    s = {"kind": "cost_pilot", "h": "mid", "cap": .05, "date": "2027-01-04", "until": "2027-06-30", "decision": "approve", "stress_room": .05, "tradable": .05}
    ev, t = G.evidence([], "mid"), "2027-02-01"
    run = lambda x, h="mid", day=t: G.gate(h, G.evidence([], h), {"state": "還沒到檢查點"}, {"stale": False, "final": True, "today": day, "signoff": [x], "account": G.account([x], h, day)})["addable"]      # noqa: E731
    assert run(s) == .05 and run({**s, "h": "all"}, "short") == .05
    assert run(s, "short") == run({**s, "decision": "reject"}) == run(s, day="2027-07-01") == run(s, day="2027-01-03") == run({k: v for k, v in s.items() if k != "until"}) == run({k: v for k, v in s.items() if k != "stress_room"}) == 0
    assert run({**s, "cap": .5}) == .05                                                       # 寫再大也只到 5%
    assert G.gate("mid", ev, {"state": "還沒到檢查點"}, {"stale": False, "final": True, "today": t})["addable"] == 0      # 預設：沒有簽核＝0


def test_the_snippet_users_paste_really_opens_the_gate():
    import yaml
    from kosto import capgate as G
    s = yaml.safe_load(G.snippet("mid", "2027-01-04", "2027-06-30"))["signoff"]
    g = G.gate("mid", G.evidence([], "mid"), {"state": "還沒到檢查點"}, {"stale": False, "final": True, "today": "2027-02-01", "signoff": s, "account": G.account(s, "mid", "2027-02-01")})
    assert g["addable"] == .05 and g["source"] == "同意的成本試行"
    assert yaml.safe_load((ROOT / "config" / "signoff.yaml").read_text(encoding="utf-8"))["signoff"] == []            # 出廠沒有任何核准


# ---------------------------------------------------------------- 門檻是校準出來的
def test_release_rule_keeps_false_releases_under_five_percent():
    from kosto import capgate as G
    d = G.size_table()
    assert d["alpha"] == .05 and d["phi_max"] == G.PHI_MAX and d["need"] == G.NEED and len(d["rows"]) == 36 and set(d["crit"]) == set(G.H)
    for r in d["rows"]:
        assert r["新規則：全部檢查點誤放"] <= .05 + 2 * (.05 * .95 / d["R"]) ** .5, r
    old = [r["舊：後驗（全部檢查點）"] for r in d["rows"] if r["期間"] == "mid" and r["自相關"] == .3]
    assert min(old) > .30                                                                     # 3.50.0 的規則在同樣情境會誤放三成以上


def test_the_size_study_matches_the_real_functions():
    s = importlib.util.spec_from_file_location("ds", ROOT / "verification" / "decision_size.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    from kosto import capgate as G
    X = m.paths(.3, 4, .15, 400, 60, 42)
    L = m.looks(X, 12, 5)
    new = (L["t"] > G.crit("mid")) & (L["phi"] <= G.PHI_MAX)
    got = [[G.evidence(x[: 12 * k], "mid")["cap"] > 0 for k in range(1, 6)] for x in X.astype(float)]
    assert (np.array(got) == new).all() and abs(X.mean()) < .05 and .9 < X.std() < 1.1


def test_without_a_calibration_file_nothing_is_released(monkeypatch):
    from kosto import capgate as G
    monkeypatch.setattr(G, "size_table", lambda: {})
    e = G.evidence(GOOD, "mid")
    assert e["cap"] == 0 and "門檻" in e["why"]


# ---------------------------------------------------------------- 全站同一個答案
def test_results_from_an_older_version_cannot_release_anything():
    from kosto import capgate as G
    old = {"rows": {"mid": {"n": 14, "cap": {"cap": .10, "need": 12}, "kill": {"state": "延長觀察"}}}}
    e = G.row_evidence(old, "mid")
    assert e["cap"] == 0 and e["n"] == 14 and "舊規則" in e["why"]
    new = {"rule": "capgate", "rows": {"mid": {"n": 12, "cap": G.evidence(GOOD, "mid")}}}
    assert G.row_evidence(new, "mid")["cap"] == .05


def test_the_app_has_one_reader():
    assert APP.count("CG.gate(") == 1 and "pilot_cap" not in APP and "pilot_cap(" not in (ROOT / "cli.py").read_text(encoding="utf-8")
    for f in ("kosto/morning.py", "kosto/flash.py", "kosto/paper.py", "kosto/gauges.py"):
        assert "pilot_cap" not in (ROOT / f).read_text(encoding="utf-8")
    body = APP[APP.index("def model_cap("):APP.index("def cap_text(")]
    assert "cap_state()" in body and '["cap"]["cap"]' not in APP


def test_cap_text_says_what_is_missing_and_never_says_put_everything_in_0050():
    env = {"cap_state": lambda: {"mid": {"addable": 0.0, "gap": "中線不重疊的到期名單 0／12 份", "source": "沒有", "binding": "沒有"}}, "ui": __import__("kosto.ui", fromlist=["ui"])}
    fn(["model_cap", "cap_text"], env)
    t = env["cap_text"]()
    assert "模型目前不新增部位" in t and "0／12" in t and "只拿來比較" in t and "100%" not in t and "95%" not in t
    env["cap_state"] = lambda: {"mid": {"addable": .05, "gap": "", "source": "證據", "binding": "授權額"}}
    assert "5%" in env["cap_text"]() and "95%" not in env["cap_text"]() and "授權額" in env["cap_text"]()
    assert not re.search(r"全部放 0050|0050 100%|1 - cap0:\.0%|1 - cap:\.0%", APP)


def test_nothing_is_allocated_until_the_user_picks_a_trial():
    m = APP[APP.index("def money_section("):APP.index("def cyber_html(")]
    head = m[:m.index("AL.plan(")]
    assert "if mode == LIMIT and cap0 <= 0:" in head and "return" in head[head.index("if mode == LIMIT and cap0 <= 0:"):] and "試算不是建議" in head


def test_the_confidence_gauge_shows_a_stop_as_a_stop():
    from kosto import gauges as GA
    row = lambda st: {"n": 3, "cap": {"cap": 0.0, "need": 12}, "kill": {"state": st, "why": "資料污染或帳差未解：影子線封存鏈不一致"}}      # noqa: E731
    assert GA.mc(row("停用"))["level"] == "stop" and "污染" in GA.mc(row("停用"))["why"]          # 3.50.0 只認「退回基準」，停用會顯示成待證
    assert GA.mc(row("人工檢視"))["level"] == "stop" and GA.mc(row("還沒到檢查點"))["level"] == "wait"


def test_matrix_and_plate_show_the_same_numbers():
    from kosto import capgate as G, plates as PL
    gs = {h: G.gate(h, G.evidence(GOOD if h == "mid" else [], h), RUN, OK) for h in G.H}
    t = G.matrix(gs)
    assert [r["此刻可新增"] for r in t] == [0.0, .05, 0.0, .05] and t[0]["先卡在"] == "前瞻證據"
    h = PL.gate_plate(gs)
    assert h.count("<li class='ok'") + h.count("<li class='no") + h.count("<li class='ok at'") == 18 and ">5%</div>" in h and "六道關卡都過了" in h and "class='dg'" not in h      # 3.52.0 插圖拿掉，關卡名稱改「六道關卡」
    json.dumps(G.matrix(gs), ensure_ascii=False)
