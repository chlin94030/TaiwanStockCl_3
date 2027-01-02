"""v3.58.0：RC23 兩份審查的負例與新功能。每一條負例放回 3.57.0 都會失敗（verification/contracts23.py 是審查者自己的 16 個檢查，另外跑）。"""
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 統計
def test_ties_share_a_rank_and_constant_reports_nothing():
    from kosto import rc21_stats as T
    r = T.ranks(np.array([1.0, 1.0, 2.0, 3.0]))
    assert r[0] == r[1] and r[3] == max(r)
    assert np.allclose(T.ranks(np.zeros(6)), .5)
    assert math.isnan(T.rank_ic(np.full(40, 87.0), np.zeros(40)))                                     # 全部 87 分、報酬全零：不可估，不是 1
    assert T.rank_ic(np.arange(40.0), np.arange(40.0)) == pytest.approx(1)


def test_block_length_never_shrinks_and_gaps_stay_in_place():
    from kosto import rc21_stats as T
    x = T.block_mean(np.random.default_rng(0).normal(0, 1, 21), 25)
    assert x["block"] is None and "lo" not in x and "有效區塊" in x["why"]
    y = T.block_mean(np.random.default_rng(0).normal(0, 1, 400), 25)
    assert y["block"] == 25 and y["lo"] < y["mean"] < y["hi"]


def test_spaced_uses_the_real_exit():
    from kosto import rc21_stats as T
    d, v = np.array([0, 6]), np.array([.1, .1])
    assert T.spaced(d, v, 5)["n"] == 2 and T.spaced(d, v, 5, exits=np.array([9, 12]))["n"] == 1


# ------------------------------------------------------------------ 升級、歷史與登錄
def test_hindsight_factors_can_never_pass_the_history_gate():
    from kosto import autopilot as A
    from kosto import rc20_daily as D
    assert A.hindsight_in("R22-SM", "short") == ["g_seg_mom20"] and A.hindsight_in("R22-B2", "mid") == ["f_rev_rel"]
    assert A.hindsight_in("R22-L", "long") == A.hindsight_in("R23-M", "mid") == []
    w = {"synthetic": False, "h": {"short": {"models": {"FIX.R22SM": {"spec": D.line_spec("R22-SM"), "verdict": {"ok": True, "passed": 8, "of": 8}}}}}}
    r = next(x for x in A.review({}, w, {}, {}, "2027-01-04")["rows"] if x["line"] == "R22-SM")
    t = r["tests"][0]
    assert not t["ok"] and "今天的產業分類" in t["text"]


def test_r23_is_frozen_registered_and_inside_the_cap():
    from kosto import gatekeeper as G
    from kosto import lines350 as L
    from kosto import rc20_daily as D
    from kosto import rc20_weights as W
    from kosto.loop import load_registry
    w = W.R23["R23M"]["mid"]
    assert sum(w.values()) == pytest.approx(1) and min(w.values()) > 0 and L.cross_share(w) <= L.CROSS_CAP + 1e-9
    rows = {r["variant_id"]: r for r in load_registry()}
    assert rows["R23-M"]["weights"]["mid"] == w and rows["R23-M"]["preregistered_at"] < rows["R23-M"]["forward_start_date"] == D.since("R23-M")
    assert next(x for x in G.review(load_registry()) if x["id"] == "R23-M")["state"] == "ok"
    assert D.line_spec("R23-M") == D.registered_spec("R23-M")
    k = {**W.SHAPE23, "K": 8}
    old = dict(W.SHAPE23)
    W.SHAPE23.update(k)
    try:
        assert D.line_spec("R23-M") != D.registered_spec("R23-M") or D._canon("FIX.R23M", ("mid",), {"mid": w}, None) != D._canon("FIX.R22M", ("mid",), {"mid": w}, None)
    finally:
        W.SHAPE23.update(old)


def test_over_cap_candidates_are_reported_but_not_registered():
    """X-M、X-L 比較好看，但跨市場沒有重現的因子超過 15%：只寫進協定，不能進登錄表。"""
    from kosto import lines350 as L
    from kosto.loop import load_registry
    from kosto.rc20_daily import LINES
    import importlib.util
    sp = importlib.util.spec_from_file_location("real_lab", ROOT / "verification" / "real_lab.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    for k in ("X-M", "X-L"):
        w = next(iter(m.FROZEN[k].values()))
        assert sum(w.values()) == pytest.approx(1) and L.check_cap(k, w)
        assert k not in LINES and k not in {r["variant_id"] for r in load_registry()}


def test_the_unseen_block_was_opened_once_after_freezing():
    p = (ROOT / "docs" / "v3.58.0_protocol.md").read_text(encoding="utf-8")
    assert p.index("## 7　凍結的名單") < p.index("## 8　沒看過的段結果") and "只跑一次" in p
    u = pd.read_csv(ROOT / "docs" / "v3580" / "unseen_2016_2018.csv", encoding="utf-8-sig")
    assert len(u) == 25 and u["通過"].sum() == 1 and set(u[u["通過"]]["線"]) == {"R20-DEV"}
    s = u[u["期間"] == "short"]
    assert (s[s["線"] != "B0R"]["上"] < 0).all()                                                       # 短線六條整段小於 0，文件照寫
    R = json.loads((ROOT / "kosto" / "data" / "real358.json").read_text(encoding="utf-8"))
    for h in ("short", "mid", "long"):
        a = {r["name"].split()[0]: r["v"] for r in R["unseen"]["h"][h]["rows"]}
        for _, x in u[u["期間"] == h].iterrows():
            if x["線"] in a:
                assert a[x["線"]] == pytest.approx(100 * x["每份超額"], abs=.0051)
    d = pd.read_csv(ROOT / "docs" / "v3580" / "design_lines.csv", encoding="utf-8-sig")
    b = d[(d["線"] == "B0R") & (d["期間"] == "short")].iloc[0]
    assert next(r for r in R["design"]["h"]["short"]["rows"] if r["name"] == "現行模型")["v"] == pytest.approx(100 * b["對0050每年"], abs=.06)


def test_no_line_beats_the_current_model_in_the_design_block():
    """整張表重讀一次：沒有任何一條對現行模型的 90% 下限大於 0，文件不能說有。"""
    for f in ("lines", "mix", "round", "r15"):
        d = pd.read_csv(ROOT / "docs" / "v3580" / f"design_{f}.csv", encoding="utf-8-sig")
        x = d[~d["線"].isin(["0050", "B0R", "底座"])]["對現行下"].dropna()
        assert len(x) and (x <= 1e-9).all(), f


# ------------------------------------------------------------------ 連動上限、12 檔
def test_take_keeps_at_most_two_names_that_move_together():
    from kosto.rc20_replay import Arena
    rg = np.random.default_rng(1)
    D, J = 200, 12
    br = rg.normal(0, .01, D)
    f = rg.normal(0, .02, D)
    R = np.column_stack([br + (f if j < 6 else rg.normal(0, .02, D)) + rg.normal(0, .004, D) for j in range(J)])
    A = Arena.__new__(Arena)
    A.M = type("M", (), {"R": R, "br": br})()
    A.pos, A.cap_ix = np.array([D - 1]), np.arange(J)
    pk = A.take(0, list(range(J)), 6, None, (.5, 2))
    assert sum(j < 6 for j in pk) == 2 and len(pk) == 6
    A.pos = np.array([50])                                                                             # 歷史不到 120 天：退回產業上限
    A.cap_ix = np.zeros(J, int)
    assert len(A.take(0, list(range(J)), 6, None, (.5, 2))) == 2


# ------------------------------------------------------------------ 應跑台帳
def _t(s):
    return pd.Timestamp(s, tz="Asia/Taipei")


def _c(**k):
    return [{"id": i, "ok": v, "text": "x"} for i, v in k.items()]


def test_duty_book_never_turns_a_late_job_into_an_on_time_one():
    from kosto import duty as Y
    st = Y.note({}, _c(data=True, seal=False, lines=True), "2026-12-30", _t("2026-12-31 00:25"))
    st = Y.note(st, _c(data=True, seal=True, lines=True, morning=False), "2026-12-30", _t("2026-12-31 09:25"))        # 開盤後才補的封存
    st = Y.note(st, _c(data=False, seal=True, lines=True, morning=True), "2026-12-30", _t("2026-12-31 11:25"))
    t = {r["item"]: r["cells"][0] for r in Y.table(st, _t("2026-12-31 13:00"))["rows"]}
    assert t == {"data": "ok", "lines": "ok", "seal": "miss", "morning": "late", "settle": "miss"}
    assert st["duty"]["2026-12-30"]["data"]["done"].startswith("2026-12-31T00:25")                    # 後來又說沒有，不會把已經完成的抹掉
    assert Y.state(None, "2026-12-30", "seal", _t("2026-12-31 08:00")) == "wait"
    assert "漏" in Y.html(Y.table(st, _t("2026-12-31 13:00")))


def test_runner_minutes_over_the_daily_limit_postpone_heavy_jobs_only():
    from kosto import autopilot as A
    from kosto import duty as Y
    now = _t("2027-01-05 23:40")
    st = {"runs": [{"job": "replay", "begin": "2027-01-05T10:00:00+08:00", "seconds": 60 * (Y.CAP_MIN + 1)}], "gates": {"settle": "2027-01-04"}}
    s = {"research": {"data_date": "2027-01-05"}, "seal": {"official": "2027-01-04"}}
    p = A.plan(st, s, now)
    assert "settle" in p and not {"replay", "long", "backfill", "review"} & set(p)
    assert "replay" in A.plan({**st, "runs": []}, s, now)


def test_two_writers_keep_the_earlier_finish():
    from kosto import autopilot as A
    a = {"duty": {"2026-12-30": {"data": {"done": "2026-12-31T02:00:00+08:00", "why": ""}}}}
    b = {"duty": {"2026-12-30": {"data": {"done": "2026-12-31T01:00:00+08:00", "why": ""}, "seal": {"done": None, "why": "y"}}}}
    m = A.merge(a, b)["duty"]["2026-12-30"]
    assert m["data"]["done"].startswith("2026-12-31T01") and "seal" in m


# ------------------------------------------------------------------ 首頁、整戶風險、族群
def test_home_card_says_the_state_first():
    from kosto import today as TD
    assert TD.title(0.0, False, False).startswith("今天只觀察") and "0%" in TD.title(0.0, False, False)
    assert "今日排名暫停" in TD.title(0.0, True, False, "12/31") and "%" not in TD.title(0.0, True, False, "12/31")
    assert "bad" in TD.proof(2, 24) and "／24 份" in TD.proof(2, 24) and "bad" not in TD.proof(24, 24)[:20]
    assert "還太短" in TD.result(.9, 1) and "bad" in TD.result(.9, 1)[:20] and "–" in TD.result(None, 0)
    assert "bad" in TD.crowd("航運業", .56)[:20] and "bad" not in TD.crowd("航運業", .2)[:20]
    for w in ("必買", "推薦", "勝率"):
        assert all(w not in x for x in (TD.title(0, False, False), TD.proof(1), TD.result(1, 1), TD.crowd("a", .5)))
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    i = app.index("def today_status()")
    assert "LX.headline(" not in app[i: app.index("\ndef ", i + 5)]                                      # 首頁第一行不再用最高分的股票當標題


def test_board_shows_three_then_folds_and_marks_repeats():
    from kosto import lens as LX
    import importlib.util
    sp = importlib.util.spec_from_file_location("t3560", ROOT / "tests" / "test_v3560.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    rs = [m.R(k, 21 - k) for k in range(1, 9)]
    rs[0]["also"] = [("短線", 80.0), ("中線", 81.0)]
    h = LX.board(rs, {"tech": .5, "fund": .4, "value": .1, "chip": 0.0, "calm": 0.0}, top=3, days=5)
    assert h.count("<details class='lx-r'>") == 8 and "其他 5 檔" in h and h.index("公司3") < h.index("其他 5 檔") < h.index("公司6")
    assert "短中" in h and "不是勝率" in h


def test_exposure_counts_the_same_stock_once():
    from kosto import whole as X
    L = {h: [("2603", .6), (h, .4)] for h in ("short", "mid", "long")}
    x = X.combine(L, sector={"2603": "航運業"})
    assert x["top1"] == ("2603", pytest.approx(.6)) and {b["id"] for b in x["breach"]} >= {"one", "sector", "names"}
    h = X.html(x, {"2603": "長榮"})
    assert "長榮" in h and "項超過上限" in h and h.count("<li") >= 3
    assert X.html(None, {}) == ""


def test_hot_groups_enter_and_leave_by_rule():
    from kosto import pulse as PU
    T, k = 140, 30
    h = np.tile(np.arange(k, 0, -1, dtype=float), (T, 1))
    h[100:, 0], h[100:, 20] = -5.0, 999.0                                                               # 第 100 天起：第 0 群掉到最後、第 20 群衝到最前
    P = {"T": T, "ids": [f"g{i}" for i in range(k)], "heat": h}
    f = PU.focus(P)
    on = {x["id"]: x for x in f["on"]}
    assert "g20" in on and "g0" not in on and "g0" in {x["id"] for x in f["off"]}
    assert on["g20"]["days"] == T - 100 - (PU.ENTER - 1)
    s = PU.slots([{"id": "a", "rank": 5, "x5": .03, "x20": .01, "n": 6, "breadth": .5, "m": [1, 2]}, {"id": "b", "rank": 2, "x5": -.02, "x20": .2, "n": 6, "breadth": .9, "m": [3, 4]}] + [{"id": f"z{i}", "rank": 10 + i, "x5": 0, "x20": 0, "n": 3, "breadth": .1, "m": [90 + i]} for i in range(20)], {"a": 12, "b": 0})
    assert {x["k"]: x["row"]["id"] for x in s} == {"up": "a", "wide": "b"}                                # 同一群不會同時佔兩格


def test_us_round8_reads_the_way_the_protocol_says():
    R = json.loads((ROOT / "kosto" / "data" / "us_round8.json").read_text(encoding="utf-8"))
    p = (ROOT / "docs" / "v3.58.0_protocol.md").read_text(encoding="utf-8")
    assert R["passed"] == 0 and R["of"] == 7 and "0／7 通過" in p
    from kosto.us import etfview as EV
    h = EV.block()
    assert "0<small>／7" in h and "未過" in h and h.count("<circle") == 30                       # 桌機、平板、手機三種寬度各畫十個點
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'order = ["etf", "lead"' in app and "0／36 通過" in app


def test_score_book_shows_range_and_hides_the_win_rate_when_short():
    from kosto import read as RD
    rows = [{"lo": a, "hi": b, "n": 500, "dates": 10, "ex": e, "ci": [e - .02, e + .02], "win": None} for a, b, e in ((0, 40, -.01), (40, 60, 0.0), (60, 80, .01), (80, 100, .012))]
    h = RD.history({"rows": rows, "dates": 10, "basis": "net_vs_0050"}, [85.0], 20, "中線")
    assert "扣成本，減 0050" in h and "看不出差別" in h and "贏的比例</span>" not in h and "不到 24 個日子" in h and h.count("<q ") == 4


def test_funnel_never_widens():
    from kosto import screenview as SV
    h = SV.funnel([("全部上市櫃", 1900), ("成交量夠", 800), ("符合", 110), ("母池", 60), ("名單", 0)])
    w = [float(x) for x in re.findall(r"width:([\d.]+)%", h)]
    assert w == sorted(w, reverse=True) and w[0] == 100 and "class='z'" in h and SV.funnel([]) == ""


def test_new_pages_use_allowed_styles_and_words():
    from kosto import duty, real_view, today, whole
    from kosto.us import etfview
    for m in (duty, whole, real_view, today, etfview):
        assert m.CSS.count("{") == m.CSS.count("}") and not re.search(r"font-weight:(650|750|800|900)|border-radius:14px", m.CSS), m.__name__
    R = real_view.data()
    txt = real_view.head(R) + real_view.asks(R) + "".join(real_view.block(R, p, h) + real_view.grid(R, h) for p in ("design", "unseen") for h in ("short", "mid", "long"))
    assert not re.search("必買|推薦|反證|靠：", txt) and "不是實績" in txt


# ------------------------------------------------------------------ 審查者沒有寫成檢查的反例
def _market(D=8, N=8):
    from types import SimpleNamespace as NS
    z = np.zeros((D, N))
    return NS(R=z.copy(), GAP=z.copy(), pos=np.array([0]), buy=z == 0, sell=z == 0, px=np.full((1, N), 50.), adv=np.full((1, N), 50e6), vol=np.full((1, N), .02), br=np.zeros(D), bgap=np.zeros(D))


def test_delayed_exit_moves_that_seats_benchmark_too():
    """RC23-02：第 2 日賣不掉、第 3 日才賣，0050 第 3 日開盤跳 10%——這一席的 0050 要算到第 3 日。"""
    from kosto import rc21_walk as W
    m = _market()
    m.sell[2, 0] = False
    m.bgap[3] = .10
    f = W.Fwd(m, 1e6, hs=(1,))
    assert f.exit[0, 0, 0] == 3 and f.state[0, 0, 0] == W.LATE and f.exit[0, 0, 1] == 2
    assert f.sbench[0, 0, 0] > .09 and abs(f.sbench[0, 0, 1]) < .01 and abs(f.bench[0, 0]) < .01         # 其他席與計畫日那一欄不受影響
    b = f.basket_bench(0, np.arange(8))[0]
    assert b == pytest.approx(f.sbench[0, 0].mean(), abs=1e-6)


def test_next_sixteen_never_contains_the_picks():
    """RC23-08：第 9～24 名要先排除正選，再用同樣的產業上限往下取。"""
    from kosto import rc21_walk as W
    A = type("A", (), {"cap_ix": np.repeat(np.arange(20), 8)})()
    od = np.arange(160)
    pk = W.pick(A, od, 8, 2)
    nx = W.pick(A, od[~np.isin(od, pk)], 16, 2)
    assert list(pk) == [0, 1, 8, 9, 16, 17, 24, 25] and not set(pk) & set(nx) and len(nx) == 16
    assert set(np.arange(8, 24)) & set(pk)                                                            # 舊作法直接切第 9～24 名，會切到正選
    src = (ROOT / "kosto" / "rc21_walk.py").read_text(encoding="utf-8")
    assert "pick(A, od[~np.isin(od, pk)], 16" in src


def test_sector_question_uses_one_net_column_for_mean_and_win():
    from kosto import ask as Q
    n = 40
    d = pd.DataFrame({"date": np.repeat([f"2026-11-{k:02d}" for k in range(1, 11)], 4), "h": "mid", "ticker": ["A", "B", "C", "D"] * 10, "excess_net_net": np.tile([-.001, -.001, .02, .02], 10), "excess": np.tile([.004, .004, .025, .025], 10), "matured": True})
    s = Q.seats(d, {"A": "航運業", "B": "航運業", "C": "半導體業", "D": "電子"})
    assert s["sector"] == "航運業" and s["in"] == pytest.approx(-.001) and s["in_win"] == 0.0 and len(d) == n      # 扣成本前全部是正的；用扣成本後那一欄，勝率是 0
    assert Q.seats(d.drop(columns="excess_net_net"), {"A": "航運業"}) is None                            # 沒有扣成本那一欄就不評，不退回費前


def test_us_pass_needs_money_statistics_and_coverage():
    src = (ROOT / "scripts" / "us_round7.py").read_text(encoding="utf-8")
    assert 'r_["economic_pass"] and r_["stat_pass"] and r_["coverage_pass"]' in src
    from scripts.us_round8 import boot
    rg = np.random.default_rng(3)
    x = rg.normal(0, .01, 3000)
    p = [boot(x - x.mean() + m, np.random.default_rng(1))["p"] for m in (0.0, .0002, .001)]
    assert p[0] == pytest.approx(.5, abs=.06) and p[0] > p[1] > p[2] and p[2] < .01                       # 檢定在零假設下置中


def test_three_layers_of_evidence_are_counted_apart():
    from kosto import forward as F
    assert set(F.LAYER) == set("ABCD")
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "TD.proof(int(ev.get('n')" in src                                                            # 首頁的份數來自上限判定同一份，不另外數


def test_hourly_triggers_still_catch_every_stage_without_sitting_idle():
    """只守公布前 60 分鐘、每小時問一次：四段都在公布後十分鐘內開始，一次最多佔機器 150 分鐘。"""
    import importlib.util
    sp = importlib.util.spec_from_file_location("t3560", ROOT / "tests" / "test_v3560.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    w = m.World("13:25")
    idle = 0.0
    for hour in range(13, 24):
        t = m.at("2026-12-30", f"{hour:02d}:25")
        w.t = max(w.t, t)
        for _ in range(4):
            a = w.t
            skip, _why = w.once("schedule")
            idle += (w.t - a).total_seconds() / 60
            assert (w.t - a).total_seconds() / 60 <= 150
            if skip:
                break
            w.work()
    assert w.st["seal"]["official"] == "2026-12-30" and w.runs[0][2] == "2026-12-30"
    assert [r[0] <= x for r, x in zip(w.runs, ("15:00", "16:20", "21:30", "23:10"))] == [True] * 4, w.runs
    assert idle < 240, idle


def test_a_stock_listed_later_never_changes_past_group_averages():
    """真實資料截到 2022-09-28 重建時抓到：細產業「不足 5 檔就退回族群」以前看整段資料的檔數，之後才上市的公司會改變過去的分組。"""
    from types import SimpleNamespace as NS
    from kosto import factors as F
    tk = [f"{k}" for k in range(1, 12)]
    seg = pd.Series(["a"] * 4 + ["b"] * 6 + ["a"], index=tk)                                         # 第 11 檔也是 a 組，第 60 天才上市
    grp = pd.Series(["g"] * 11, index=tk)
    d = pd.date_range("2022-01-03", periods=100)
    x = pd.DataFrame(np.random.default_rng(0).normal(0, 1, (100, 11)), index=d, columns=tk)
    x.iloc[:60, 10] = np.nan

    def loo(x):
        c = NS(get=lambda k, f: (seg.reindex(x.columns), grp.reindex(x.columns)), P=NS(dates=x.index, tickers=x.columns))
        return F._seg_loo(c, x)
    full, cut = loo(x), loo(x.iloc[:60, :10])
    pd.testing.assert_frame_equal(full.iloc[:60, :10], cut, check_freq=False)
    assert full.iloc[10, 0] == pytest.approx(x.iloc[10, 1:10].mean())                                  # 那時候 a 組只有 4 檔：用整個族群
    assert full.iloc[70, 0] == pytest.approx(x.iloc[70, [1, 2, 3, 10]].mean())                         # 第 11 檔上市以後才用 a 組


def test_slides_never_call_the_market_normal_without_a_reading():
    """沒有盤勢判定時，以前會預設「市況正常」；真實資料離一年高點 −22% 那天也這樣寫。"""
    from kosto import slides as SL
    c = SL._cover({"date": "2027-01-04", "taiex": {"dd250": -.22}}, pd.Timestamp("2027-01-04"), None)
    assert "正常" not in json.dumps(c, ensure_ascii=False) and "離一年高點" in json.dumps(c, ensure_ascii=False)


def test_gates_stop_at_the_first_closed_one():
    from kosto import today as TD
    s = [{"zh": f"關{i}", "ok": i not in (2, 4), "why": "w"} for i in range(6)]
    h = TD.gates(s)
    assert "第 3 關，關2" in h and h.count("class='ok'") == 2 and h.count("class='no'") == 1 and h.count("class='lt'") == 3
    assert "六關都過" in TD.gates([{**x, "ok": True} for x in s]) and TD.gates([]) == ""


def test_every_yearly_number_uses_the_same_245_day_year():
    """同一張表裡，線的年化、0050 的年化、每年差幾點要對得起來（以前混用 245 與 252 天）。"""
    import csv
    import math
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    f = lambda p: list(csv.DictReader((root / "docs/v3580" / p).read_text(encoding="utf-8-sig").splitlines()))       # noqa: E731
    for name in ("lines", "mix", "round", "r15", "slow10", "slow20"):
        t = f(f"design_{name}.csv")
        b = {x["期間"]: float(x["年化"]) for x in t if x["線"] == "0050"}
        for x in t:
            if x["線"] != "0050":
                gap = math.log1p(float(x["年化"])) - math.log1p(b[x["期間"]]) - float(x["對0050每年"])
                assert abs(gap) < .012, (name, x["期間"], x["線"], gap)
    y = {(x["期間"], x["線"]): float(x["年化"]) for x in f("by_year.csv")}
    d = {(x["期間"], x["線"]): float(x["年化"]) for x in f("design_lines.csv")}
    for h, zh in (("short", "短線"), ("mid", "中線"), ("long", "長線")):
        assert abs(y[zh, "現行模型"] - d[h, "B0R"]) < .005 and abs(y[zh, "0050"] - d[h, "0050"]) < .005
