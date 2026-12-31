"""3.50.0 全站只有一個狀態、一個上限：① 交易日曆（國定假日、臨時休市）用在每一個判斷新鮮度與下一個交易日的地方；② 因模型新增的部位上限 0% 時，任何一頁都不寫買賣動作或模型比例。"""
import ast
import copy
import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd
import pytest

from kosto import events as EV, flash as FL, freshness as F, frontpage as FP, morning as MG, paper as PP, plan as PL, sessions as S, sync as SY, ui

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
T = lambda x: pd.Timestamp(x, tz="Asia/Taipei")                                                                  # noqa: E731


def fn(names, env):
    tree = ast.parse(APP)
    for n in names if isinstance(names, (list, tuple)) else [names]:
        node = next(x for x in tree.body if (isinstance(x, ast.FunctionDef) and x.name == n) or (isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == n))
        exec(ast.get_source_segment(APP, node), env)
    return env


# ------------------------------------------------------------------ 交易日曆
def test_expected_data_day_is_always_the_last_real_trading_day():
    """以前只跳過週末：連假後第一個交易日開盤前，會說「資料過期、今日排名暫停」。兩年逐日檢查。"""
    for d in pd.date_range("2026-01-05", "2027-12-31"):
        e = F.expected_data_day(T(f"{d:%Y-%m-%d} 08:00"))
        assert S.is_open(e) and e < d and S.opens_between(e, d - pd.Timedelta(days=1)) == 0, d
        assert F.expected_data_day(T(f"{d:%Y-%m-%d} 18:30")) == (d if S.is_open(d) else e), d
    for t in ("2026-12-25 20:00", "2026-12-26 10:00", "2026-12-27 21:00", "2026-12-28 08:00", "2026-12-28 14:00"):
        assert str(F.expected_data_day(T(t)).date()) == "2026-12-24", t
    assert str(F.expected_data_day(T("2027-02-11 08:00")).date()) == "2027-02-01"                              # 農曆年
    assert str(F.expected_data_day(T("2028-01-04 08:00")).date()) == "2028-01-03"                              # 還沒有行事曆的年份退回平日，不會卡住


def test_the_morning_after_a_holiday_is_observe_not_paused():
    now, last = T("2026-12-28 08:00"), pd.Timestamp("2026-12-24")
    s = FP.status(last, F.expected_data_day(now), "盤前")
    assert s["mode"] == "observe" and F.status(now, last, None)[0] == "green"
    assert F.should_dispatch(T("2026-12-25 17:30"), last, None)[0] is False                                    # 國定假日不補跑
    assert F.should_dispatch(T("2026-12-28 17:30"), last, None)[0] is True
    assert FP.status(pd.Timestamp("2026-12-23"), F.expected_data_day(now), "盤前")["mode"] == "stop"            # 真的少一天還是要停


def test_every_open_day_helper_agrees_with_a_brute_force_walk():
    for d in ("2026-02-11", "2026-10-08", "2026-10-22", "2026-12-24", "2027-02-01"):
        d = pd.Timestamp(d)
        w = [x for x in pd.date_range(d + pd.Timedelta(days=1), periods=20) if S.trading("TW", x.date())]
        assert S.next_open(d) == w[0] and S.opens_between(d, w[2]) == 3 and S.last_open(w[0] - pd.Timedelta(days=1)) == d


def test_morning_report_targets_and_overnight_base_skip_holidays(monkeypatch):
    assert str(MG.report_date(T("2026-12-25 05:43")).date()) == "2026-12-28" and str(MG.report_date(T("2026-12-24 15:00")).date()) == "2026-12-28"
    idx = pd.to_datetime(["2026-12-24 13:15", "2026-12-24 13:30", "2026-12-25 13:30", "2026-12-28 05:30"]).tz_localize("Asia/Taipei")
    ch = {"timestamp": [int(t.timestamp()) for t in idx], "indicators": {"quote": [{"close": [99.0, 100.0, 105.0, 110.0]}]}}
    monkeypatch.setattr(MG, "_chart", lambda *a, **k: ch)
    r = MG.since_tw_close("NQ=F", T("2026-12-28 05:43"))
    assert r["base"] == 100.0 and r["chg"] == pytest.approx(.10)                                                # 以前用 12/25 13:30（休市日）當基準，假日那段漲跌不見了


def test_settlement_and_day_routes_follow_the_calendar():
    from kosto import broker
    assert broker._settle("2026-12-24") == "2026-12-29" and broker._settle("2026-12-22") == "2026-12-24"
    kinds = lambda d: {x["kind"] for x in EV.daily_route(d)}                                                    # noqa: E731
    assert not {"tw", "us", "kosto"} & kinds("2026-12-25")                                                      # 台美都休市
    assert "us" in kinds("2026-10-26") and "tw" not in kinds("2026-10-26")                                      # 台股休市、美股照開
    assert {"tw", "us", "kosto"} <= kinds("2026-12-24")
    b = SY.sessions(pd.Timestamp("2026-12-24 00:00"), pd.Timestamp("2026-12-26 12:00"))
    assert [str(o["a"])[:10] for o in b if o["kind"] == "tw"] == ["2026-12-24"]
    us = [o for o in b if o["kind"] == "us" and o["a"] >= pd.Timestamp("2026-12-24 12:00")]
    assert len(us) == 1 and us[0]["b"] == pd.Timestamp("2026-12-25 02:00")                                      # 平安夜提早收盤


def test_the_scheduler_knows_holidays_without_the_network():
    spec = importlib.util.spec_from_file_location("fc350", ROOT / "scripts" / "fresh_check.py")
    fc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fc)
    h = fc.local_holidays(2026)
    assert {"2026-12-25", "2026-10-26", "2026-02-16"} <= h and "2026-12-24" not in h and set(json.loads((ROOT / "config/daily/closures.json").read_text(encoding="utf-8"))["TW"]) <= h
    st = {"research": {"last_date": "2026-12-24"}, "latest": {"margin": "2026-12-24", "institutional": "2026-12-24"}}
    assert fc.decide(st, dt.datetime(2026, 12, 25, 22, 0, tzinfo=fc.TPE), h)[0] is True                         # 休市日不重跑
    assert fc.decide(st, dt.datetime(2026, 12, 28, 22, 0, tzinfo=fc.TPE), h)[0] is False


# ------------------------------------------------------------------ 上限只有一個來源
def test_no_page_derives_a_model_share_from_a_risk_profile_any_more():
    assert "mklib.allocation(" not in APP and "可以配個股" not in APP and "最近一年都贏 0050" not in APP and "可以不買 0050" not in APP
    m = APP[APP.index("def money_section("):APP.index("def cyber_html(")]
    assert "default=LIMIT" in m and "cap0 = model_cap()" in m and '"規則選出的組合（試算）"' in m
    assert "cap_text()" in APP[APP.index("def regime_line("):APP.index("def best_now_html(")]
    for f in ("def cap_text(", "def _picks_body(", "def position_section(", "def verdict_for("):
        assert "model_cap()" in APP[APP.index(f):APP.index("\ndef ", APP.index(f) + 5)], f


def _env(cap):
    return {"model_cap": lambda: cap, "planlib": PL, "ui": ui}


def test_reviewable_needs_fresh_quotes_and_a_model_that_passed():
    """盤中報價合格、模型沒過檢查點：以前刊頭寫「可以複核」，操作指南卻說要過了檢查點才算。"""
    hub = type("H", (), {"health": lambda self: {"best_age": 3, "fresh_share": 1.0, "last_trade_ts": None}})
    for cap, want in ((0.0, "observe"), (.05, "review")):
        env = {"pd": pd, "RES": {"data_status": {"final": True}}, "B": None, "market_phase": lambda: "盤中", "quote_hub": hub, "freshness": F, "data_day": lambda b: pd.Timestamp("2026-12-24"),
               "now_tpe": lambda: T("2026-12-28 10:00"), "model_cap": lambda cap=cap: cap, "data_wait": lambda: False}        # 3.56.0：今天的資料是不是還在整理
        g = fn("front_gate", env)["front_gate"]()
        assert g["mode"] == want and ("檢查點" in g["why"]) == (cap == 0)
        env["data_day"] = lambda b: pd.Timestamp("2026-12-23")
        assert g and fn("front_gate", env)["front_gate"]()["mode"] == "stop"                                     # 過期優先


def test_entry_text_describes_the_price_and_only_advises_after_the_checkpoint():
    p = PL.Plan(100.0, 97.0, 101.0, 103.0, 90.0, 95.0, 110.0, .02, 60.0, .03, False)
    e0, e1 = fn("entry_text", _env(0.0))["entry_text"], fn("entry_text", _env(.05))["entry_text"]
    for c in ("buy", "dip", "wait", "warn", "lock", "hold", "none"):
        assert not re.search("分批|承接|進場|不新買|不建議|可以買", e0(c, p)), c
        assert e1(c, p) == PL.entry_advice(c, p)
    assert "97" in e0("buy", p) and "103" in e0("wait", p) and "90" in e0("warn", p) and e0("buy", None).startswith("沒有報價")
    plan = e0("buy", p, "plan")
    assert plan.startswith("開盤後才判斷") and "97" in plan and "103" in plan and e1("none", p, "plan") == plan   # 以前名單裡的股票在非盤中會寫「模型沒有推薦」


def test_position_words_become_places_while_the_cap_is_zero():
    g0, g1 = fn(["PAPER_ZH", "pos_zh"], _env(0.0)), fn(["PAPER_ZH", "pos_zh"], _env(.1))
    for t in ("可進場", "可進場（小量）", "拉回買點", "等拉回", "漲停不追", "適合（買進區內）", "便宜（拉回買點）・短線過熱"):
        assert not re.search("進場|買點|買進|適合|便宜|不追", g0["pos_zh"](t)) and g1["pos_zh"](t) == t, t
    assert g0["pos_zh"]("便宜（拉回買點）・短線過熱") == "回到拉回區・短線過熱" and g0["pos_zh"]("跌破警戒") == "跌破警戒"


def test_the_list_cards_say_where_the_price_is_and_when_it_was_seen():
    p = PL.Plan(100.0, 97.0, 101.0, 103.0, 90.0, 95.0, 110.0, .02, 60.0, .03, False)
    row = lambda code, mode: {"code": code, "base": "buy" if code == "buy_s" else code, "mode": mode, "plan": p, "fit": {"buy": "適合（買進區內）", "none": "非盤中，僅供觀察"}.get(code, code), "advice": "舊", "n": 1}      # noqa: E731
    for cap in (0.0, .05):
        for ph, act in (("盤前", "還沒開盤"), ("盤後", "收盤價")):
            env = {**_env(cap), "market_phase": lambda ph=ph: ph, "ACT_ZH": {"buy": "價位符合", "none": "無報價"}, "best_now": lambda h: {"rows": [row("none", "plan")], "live": False, "date": "x", "h": h}}
            r = fn(["PAPER_ZH", "pos_zh", "entry_text", "best_view"], env)["best_view"]("mid")["rows"][0]
            assert r["act"] == act and r["advice"].startswith("開盤後才判斷") and "沒有推薦" not in r["advice"]
        env = {**_env(cap), "market_phase": lambda: "盤中", "ACT_ZH": {"buy": "價位符合", "none": "無報價"}, "best_now": lambda h: {"rows": [row("buy", "live"), row("none", "hold")], "live": True, "date": "x", "h": h}}
        b = fn(["PAPER_ZH", "pos_zh", "entry_text", "best_view"], env)["best_view"]("mid")
        assert b["paper"] == (cap == 0) and b["cap"] == cap and b["rows"][1]["act"] == "暫停判斷"
        assert ("可分批進場" in b["rows"][0]["advice"]) == (cap > 0) and (b["rows"][0]["fit"] == "適合（買進區內）") == (cap > 0)


REP = {"date": "2026-12-28", "headline": ["費半 +1.2%、那指 +0.6%", "照計畫執行，不追開盤"], "link": {"pred": {"gap": .004}}, "picks": [{"ticker": "2330", "name": "台積電", "kept": True}],
       "analysis": {"regime": ["correction", "修正"], "oneliner": "修正期：照名單執行但不追高，現金分批。", "paragraphs": [
           {"title": "市況定位", "text": "加權指數距一年高點 −9.8%，屬於「修正」。", "ev": "ref"},
           {"title": "模型名單怎麼看", "text": "名單中急跌風險「高」：甲；歷史崩跌中這一級平均跌 31% → 急跌期間不新買、已持有不加碼。", "ev": "ref"},
           {"title": "資金與部位", "text": "0050 從跌 15% 開始買，一年後全部為正。剩下的資金分 3～4 份，再補名單股；絕對不用融資（斷頭會在最低點被迫賣出）。", "ev": "ref"}]},
       "advice": {"conservative": [{"text": "配置：大盤型 ETF（0050）約七成＋模型名單約三成", "ev": "tested"}, {"text": "預估開低 −1.2%：不要在開盤恐慌賣出", "ev": "tested"}],
                  "aggressive": [{"text": "配置：照中線名單（名次加權，第 1 名資金最多）全部執行", "ev": "tested"}, {"text": "開低承接：名單股回到買進區可分 2～3 批承接", "ev": "tested"}]},
       "focus": [{"title": "開盤 +0.4% 附近", "text": "預估區間 −0.4%～+1.2%；平盤附近：照計畫、不必搶開盤。", "ev": "tested"}], "stance": {"code": "plan", "zh": "照計畫執行", "color": "#000", "why": "照名單執行"}}


def test_the_morning_report_observes_until_the_model_passes():
    """以前資料是新的時候，開盤報照樣寫「照中線名單全部執行」，和上限 0% 打架。"""
    keep = copy.deepcopy(REP)
    o = MG.observe(REP, "待證 1／12 份")
    assert REP == keep and o["picks"] == REP["picks"] and o["stance"]["code"] == "observe" and o["stance"]["zh"] == "只供觀察"
    t = json.dumps({k: o[k] for k in ("headline", "analysis", "advice", "focus", "stance")}, ensure_ascii=False)
    assert not re.search("照名單執行|照中線名單|照計畫|全部執行|買進區|分批|承接(?!不)|配置：", t)
    for s in ("費半 +1.2%", "−9.8%", "平均跌 31%", "絕對不用融資", "開盤恐慌賣出", "預估區間 −0.4%～+1.2%", "1／12 份", "上限是 0%"):
        assert s in t, s
    h = PP.paper_html(o, now=T("2026-12-28 08:00"))
    assert "只供觀察" in h and "今天先知道" in h and h.count("上限是 0%") == 1 and "照中線名單" not in h and "掛買進區" not in h
    assert "今天怎麼做" in PP.paper_html(REP, now=T("2026-12-28 08:00")) and MG.observe({}) == {}


def test_every_reader_of_the_morning_report_goes_through_one_exit():
    b = APP[APP.index("def morning_now("):APP.index("def morning_raw(")]
    assert "M.pause(" in b and "M.observe(" in b and APP.count("morning_raw()") == 2 and APP.count(".pause(rep") == 1


def test_flash_messages_do_not_tell_you_to_trade_the_list_while_the_cap_is_zero():
    a = lambda move, lv, rec=0.0: [{"key": "NQF", "kind": "index", "zh": "那指期", "move": move, "level": lv, "rec": rec, "window": 10, "base": 100.0, "lo": 95.0, "hi": 105.0, "z": 5.0, "now": 97.0, "unit": "pct"}]      # noqa: E731
    cases = [([], {}), (a(-.02, 3), {"regime": "crash"}), (a(-.02, 2, .7), {}), (a(-.02, 2), {}), (a(.02, 2), {}), (a(.01, 1), {})]
    seen = set()
    for al, c in cases:
        x, y = FL.stance(al, {"phase": "盤中", **c}), FL.stance(al, {"phase": "盤中", **c, "paper": True})
        seen.add(x["code"])
        assert x["code"] == y["code"] and x["color"] == y["color"]                                              # 判斷規則不變，只換說法
        assert not re.search("照名單|名單比重|買進區|只買名單|分批", y["zh"] + y["short"] + y["long"] + y["why"]), y
    assert seen == set(FL.PAPER)


def test_choosing_from_the_list_is_the_same_page_fresh_or_stale():
    b = APP[APP.index("def page_picks("):APP.index("def brief_rows(")]
    assert b.count("st.tabs(") == 1 and "價位回顧" in b and "價位參考" in b and 'key="kq_chap"' in b
    assert "名單的變動" in APP and "開盤要做的事" in APP and 'paper = model_cap() <= 0' in APP
