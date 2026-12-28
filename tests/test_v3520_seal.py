"""3.52.0 封存：換股日資料到齊以後，排程整晚略過，那天就沒有正式封存（查 12/24 驗效報告的缺口時找到的；報告缺的三天另有原因，最後一項重演）。
tests/fixtures/fresh_check_3510.py 是 3.51.0 的排程檢查原檔：同一個狀態先讓舊版做一次決定，證明問題重現，再看新版。"""
import datetime as dt
import importlib.util
from pathlib import Path

import pandas as pd
import pytest

from kosto import freshness, sealtime as ST

ROOT = Path(__file__).resolve().parents[1]
TPE = dt.timezone(dt.timedelta(hours=8))
HOL = {"2026-12-25"}


def load(p):
    s = importlib.util.spec_from_file_location("fc_" + p.stem, p)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


OLD, NEW = load(ROOT / "tests" / "fixtures" / "fresh_check_3510.py"), load(ROOT / "scripts" / "fresh_check.py")


def at(d, hm):
    return dt.datetime(*map(int, d.split("-")), *map(int, hm.split(":")), tzinfo=TPE)


def state(data, last, sealed=None):
    """status/status.json：data＝資料日、last＝換股日。資料全部到齊。sealed＝最近一次正式封存（None＝舊狀態檔沒有這一欄）。"""
    s = {"research": {"last_date": last, "data_date": data}, "latest": {"margin": data, "institutional": data}}
    return s if sealed is None else {**s, "seal": {"official": sealed}}


# ------------------------------------------------------------------ 換股日：以前封存時段整晚被略過
@pytest.mark.parametrize("now", [("2026-12-22", "23:17"), ("2026-12-23", "00:47"), ("2026-12-23", "06:23")])
def test_rebalance_day_is_sealed_after_eleven_even_when_the_data_are_complete(now):
    s = state("2026-12-22", "2026-12-22", "2026-12-18")
    assert OLD.decide(s, at(*now), HOL)[0] is True                                             # 3.51.0：資料齊了就略過，這一天永遠沒有正式封存
    skip, why = NEW.decide(s, at(*now), HOL)
    assert skip is False and "正式封存" in why
    assert NEW.decide(state("2026-12-22", "2026-12-22", "2026-12-22"), at(*now), HOL)[0] is True       # 已經封存就不再跑


def test_before_eleven_a_complete_day_is_still_skipped():
    s = state("2026-12-22", "2026-12-22", "2026-12-18")
    assert NEW.decide(s, at("2026-12-22", "22:27"), HOL)[0] is True and NEW.seal_day(at("2026-12-22", "22:59"), HOL) is None


def test_after_the_cut_it_does_not_run_just_to_write_a_late_seal():
    s = state("2026-12-22", "2026-12-22", "2026-12-18")
    assert NEW.seal_day(at("2026-12-23", "07:49"), HOL) == "2026-12-22" and NEW.seal_day(at("2026-12-23", "07:50"), HOL) is None
    assert NEW.decide(s, at("2026-12-23", "08:05"), HOL)[0] is True


def test_the_window_stays_open_over_a_holiday_and_a_weekend():
    """12/24 是週四，12/25 休市，再過週末：下一個交易日是 12/28。"""
    for d, hm in (("2026-12-25", "10:00"), ("2026-12-27", "22:00"), ("2026-12-28", "06:23")):
        assert NEW.seal_day(at(d, hm), HOL) == "2026-12-24", (d, hm)
    assert NEW.seal_day(at("2026-12-28", "08:00"), HOL) is None


# ------------------------------------------------------------------ 非換股日：以前每一個時段都重跑
def test_a_non_rebalance_day_is_judged_by_the_data_date():
    s = state("2026-12-23", "2026-12-22", "2026-12-23")
    assert OLD.decide(s, at("2026-12-23", "23:47"), HOL)[0] is False                           # 3.51.0：拿換股日當資料日，看起來永遠落後
    assert NEW.decide(s, at("2026-12-23", "23:47"), HOL)[0] is True


def test_old_status_files_and_broken_ones_keep_the_old_behaviour():
    s = {"research": {"last_date": "2026-12-22"}, "latest": {"margin": "2026-12-22", "institutional": "2026-12-22"}}
    assert NEW.decide(s, at("2026-12-22", "23:17"), HOL)[0] is OLD.decide(s, at("2026-12-22", "23:17"), HOL)[0] is True       # 第一次更新前的狀態檔沒有 seal
    assert NEW.decide({}, at("2026-12-22", "23:17"), HOL)[0] is False                          # 讀不到就寧可多跑


# ------------------------------------------------------------------ App 端也會補
def chain(*days):
    """真的雜湊鏈：days＝[(資料日, 封存時間, 資料有沒有定版)]。"""
    from kosto import loop as LP
    c = []
    for d, t, good in days:
        res = {"protocol": {"last_date": d}, "data_status": {"final": good, "text": "ok" if good else "融資券還沒到"}, "horizons": {"mid": {"latest": {"picks": [{"ticker": "2330", "score": 1.0}]}}}}
        now = pd.Timestamp(t, tz=LP.TZ)
        c, _ = LP.append(c, LP.make_seal(res, {"data_dates": {"price": d}, "built": "x"}, {}, "3.52.0", now, commit="abc"), now)
    return c


def test_seal_need_only_speaks_inside_the_window():
    n = lambda c, d, hm: ST.seal_need(c, pd.Timestamp(f"{d} {hm}", tz="Asia/Taipei"))              # noqa: E731
    assert n([], "2026-12-22", "23:30") == "2026-12-22" and n([], "2026-12-22", "22:30") == ""
    ok, part = chain(("2026-12-22", "2026-12-22 23:20:00", True)), chain(("2026-12-22", "2026-12-22 23:20:00", False))
    assert ok[-1]["role"] == "official" and n(ok, "2026-12-22", "23:30") == ""
    assert part[-1]["role"] == "failed" and n(part, "2026-12-23", "05:00") == "2026-12-22"
    assert n([], "2026-12-23", "08:10") == ""                                                  # 太晚：這次執行跑完已經開盤


def test_app_asks_github_to_run_when_the_seal_is_missing():
    f = lambda **k: freshness.should_dispatch(pd.Timestamp("2026-12-23 05:00"), "2026-12-22", k.pop("h", []), **k)      # noqa: E731
    assert f()[0] is False                                                                    # 平常這個時間不補跑
    go, why = f(unsealed="2026-12-22")
    assert go and "12/22" in why and "正式封存" in why
    assert f(unsealed="2026-12-22", h=[{"status": "in_progress"}])[0] is False                 # 有人在跑就不重複


def test_seal_status_reads_the_chain_and_the_list():
    c = chain(("2026-12-18", "2026-12-18 23:20:00", True), ("2026-12-22", "2026-12-23 08:45:00", True))
    assert [r["role"] for r in c] == ["official", "late"]                                       # 開盤前沒趕上的只留紀錄
    res = {"protocol": {"last_date": "2026-12-22"}, "auto": {"seals": c, "picks_log": [{"date": "2026-12-22", "h": h, "sealed": h != "long", "at": "2026-12-22T21:40:00+08:00"} for h in ("short", "mid", "long")]}}
    s = ST.seal_status(res)
    assert s["official"] == "2026-12-18" and s["list"] == "2026-12-22" and s["list_sealed"] is False and s["list_at"].startswith("2026-12-22")
    assert ST.seal_status({}) == {"official": "", "list": "", "list_sealed": False, "list_at": ""}


def test_the_heartbeat_names_the_days_that_were_never_sealed():
    """3.51.0 的封存鏈只寫「雜湊鏈完整」，看不出中間少了三天；報告裡 7 筆、5 天正式，燈號是綠的。"""
    from kosto import loop as LP
    days = [("2026-12-15", "2026-12-15 23:20:00", True), ("2026-12-18", "2026-12-18 23:20:00", True), ("2026-12-22", "2026-12-22 23:20:00", True)]
    it = {i["name"]: i for i in LP.heartbeat(chain(*days), {}, None, pd.Timestamp("2026-12-23 10:00", tz=LP.TZ))["items"]}["封存鏈"]
    assert it["level"] == "yellow" and "12/16、12/17、12/21" in it["text"] and "也不能補" in it["text"] and "雜湊鏈完整" in it["text"]
    full = [(d, f"{d} 23:20:00", True) for d in LP.trading_days("2026-12-15", "2026-12-22")]
    it = {i["name"]: i for i in LP.heartbeat(chain(*full), {}, None, pd.Timestamp("2026-12-23 10:00", tz=LP.TZ))["items"]}["封存鏈"]
    assert it["level"] == "green" and "缺" not in it["text"]


def test_the_workflow_has_the_extra_slots_and_both_copies_match():
    a, b = (ROOT / ".github" / "workflows" / "pipeline.yml").read_text(encoding="utf-8"), (ROOT / "pipeline_workflow_COPY.txt").read_text(encoding="utf-8")
    assert a == b and '- cron: "17 17,19,21 * * 1-5"' in a
    cli = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert '"data_date"' in cli and "seal_status(res)" in cli


def test_the_gap_in_the_report_is_replayed(monkeypatch):
    """報告只給總數（7 筆、正式 5 天、缺 12/16、12/17、12/21）和兩筆「換股日倒退」的時間。照各版當時的規則重演一次，數字要一模一樣：
    12/16、12/17 還沒有封存功能，12/21 整晚唯一的一次執行遇到換股日倒退。都不是排程略過換股日造成的。"""
    from kosto import loop as LP
    c, back = [], {"type": "regress"}

    def run(c, signal, data, t, regress=None):
        res = {"protocol": {"last_date": signal}, "data_status": {"final": True, "text": "ok", "signal_regress": regress}, "horizons": {"mid": {"latest": {"picks": [{"ticker": "2330", "score": 1.0}]}}}}
        now = pd.Timestamp(t, tz=LP.TZ)
        return LP.append(c, LP.make_seal(res, {"days": [data], "data_dates": {"price": data}, "built": "x"}, {}, "x", now, commit="abc"), now)
    with monkeypatch.context() as m:                                                          # 3.49.1：記在名單日，也還沒有截止時間（3.49.2、3.51.0 才改）
        m.setattr(LP, "kind_of", lambda asof, now: "sealed_2300")
        c, role = run(c, "2026-12-15", "2026-12-15", "2026-12-20 20:00:00")
    roles = [role]
    for signal, data, t, reg in (("2026-12-15", "2026-12-18", "2026-12-20 23:41:43", back), ("2026-12-15", "2026-12-21", "2026-12-22 05:54:59", back),
                                 ("2026-12-22", "2026-12-22", "2026-12-22 23:30:00", None), ("2026-12-22", "2026-12-23", "2026-12-23 23:30:00", None),
                                 ("2026-12-22", "2026-12-24", "2026-12-24 23:30:00", None), ("2026-12-22", "2026-12-24", "2026-12-27 22:23:27", None)):
        c, role = run(c, signal, data, t, reg)
        roles.append(role)
    assert roles == ["official", "official_partial", "failed", "official", "official", "official", "audit"]
    v, s = LP.verify(c), LP.stale_status(c, pd.Timestamp("2026-12-27 22:30", tz=LP.TZ))
    assert v["ok"] and (v["n"], v["official"]) == (7, 5) and s["missing"] == ["2026-12-16", "2026-12-17", "2026-12-21"] and s["last_official"] == "2026-12-24"
