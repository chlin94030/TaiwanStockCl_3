"""v3.49.8 消息與夜盤：檔案日期、心跳、更正鏈、市場反應時間與模型執行時間分開、5 分鐘 K 的結束時間（RC15 第 11 頁、3.49.8 規格 2.2）。"""
import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import firstseen as FS
from kosto import news
from kosto import overnight as OV


def reply(monkeypatch, day_twse, day_tpex, n=1):
    def get(url, **k):
        d = day_twse if "twse" in url else day_tpex
        rows = [{"出表日期": d, "發言日期": d, "發言時間": "153005", "公司代號": "2330", "主旨": "公告", "說明": "x"}] * n
        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: rows)
    monkeypatch.setattr(news.requests, "get", get)


@pytest.mark.parametrize("now,want", [("2026-12-23 23:00", "2026-12-23"), ("2026-12-23 19:59", "2026-12-22"), ("2026-12-25 23:00", "2026-12-24"), ("2026-12-28 09:00", "2026-12-24")])
def test_expected_file_date_follows_the_trading_calendar(now, want):
    assert news.expected_date(now) == want                                         # 12/25 休市


def test_yesterdays_cache_is_not_todays_silence(monkeypatch):
    reply(monkeypatch, "1151223", "1151222")
    r = news.material_status(now="2026-12-23 23:00")
    assert r["state"] == "partial" and [s["ok"] for s in r["sources"]] == [True, False] and "停在 2026-12-22" in r["sources"][1]["error"]
    assert r["df"]["stale"].tolist() == [False, True]                                # 舊檔內容保留，但標過期
    reply(monkeypatch, "1151222", "1151222")
    assert news.material_status(now="2026-12-23 23:00")["state"] == "unknown" and news.material_status(now="2026-12-23 09:00")["state"] == "ok"


def test_market_reaction_time_is_not_model_execution_time():
    t = FS.times("2026-12-22T17:30:00+08:00", "2026-12-22 23:11")                     # RC15：23:11 收件、次日 23:00 才封存
    assert t["earliest_trade"][:16] == "2026-12-23T09:00" and t["decision"][:16] == "2026-12-23T23:00" and t["model_trade"][:16] == "2026-12-24T09:00"
    assert FS.times(None, "2026-12-22 18:00")["path"] == "正式日榜" and FS.times(None, "2026-12-22 18:00")["model_trade"][:16] == "2026-12-23T09:00"
    assert FS.times(None, "2026-12-23 05:30")["path"] == "盤前" and FS.times(None, "2026-12-23 10:30")["path"] == "盤中"
    assert FS.times(None, "2026-12-23 05:30")["model_trade"][:16] == "2026-12-24T09:00"      # 清晨的法說會：當天 09:00 市場已反應，模型最快隔天


def test_every_run_leaves_a_heartbeat_and_stale_rows_are_not_new(tmp_path):
    p = tmp_path / "n.jsonl"
    r = {"ticker": "2330", "date": "2026-12-22", "clock": "15:30:05", "title": "董事會決議", "detail": "", "at": "2026-12-22T15:30:05+08:00"}
    assert FS.record_events(p, [], "ok", now="2026-12-22 23:00", sources=[{"name": "上市", "ok": True, "n": 0, "error": "", "file_date": "2026-12-22"}])["new"] == 0
    assert FS.record_events(p, [{**r, "stale": True}], "unknown", now="2026-12-23 23:00")["new"] == 0
    x = [json.loads(z) for z in p.read_text(encoding="utf-8").splitlines()]
    assert [z["kind"] for z in x] == ["source", "source"] and x[0]["listed"] == 0 and x[0]["sources"][0]["file_date"] == "2026-12-22"


def test_corrections_point_back_to_the_original(tmp_path):
    p = tmp_path / "n.jsonl"
    a = {"ticker": "2330", "date": "2026-12-22", "clock": "15:30:05", "title": "公告本公司董事會決議發行公司債", "detail": "甲", "at": ""}
    b = {"ticker": "2330", "date": "2026-12-23", "clock": "16:00:00", "title": "更正公告本公司董事會決議發行公司債內容", "detail": "乙", "at": ""}
    c = {"ticker": "2330", "date": "2026-12-23", "clock": "16:05:00", "title": "更正公告除息基準日", "detail": "丙", "at": ""}
    FS.record_events(p, [a], "ok", now="2026-12-22 16:00")
    FS.record_events(p, [b, c, {**b, "ticker": "2317"}], "ok", now="2026-12-23 17:00")
    ev = [z for z in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if z["kind"] == "event"]
    assert ev[1]["parent"] == ev[0]["id"] and "parent" not in ev[2] and "parent" not in ev[3] and ev[0]["detail"] == "甲"      # 不像、不同公司就不硬連；原公告不改寫


def bars(end="2026-12-08 13:40"):
    reg = pd.date_range("2026-12-07 22:30", "2026-12-08 04:55", freq="5min")
    ov = pd.date_range("2026-12-08 10:00", end, freq="5min")
    t = reg.append(ov)
    ts = np.array([int(pd.Timestamp(x, tz="Asia/Taipei").timestamp()) for x in t])
    c = np.r_[np.full(len(reg), 100.0), np.where(ov < pd.Timestamp("2026-12-08 13:30"), 102.0, 110.0)]
    return {"t": t, "ts": ts, "c": c, "v": np.ones(len(t)), "regular": [(int(ts[0]), int(ts[len(reg) - 1]))], "meta": {}}


def test_the_1330_bar_is_not_finished_at_1330():
    s = OV.stats(bars(), "2026-12-08")
    assert s["ret_1330"] == pytest.approx(.02) and s["ret"] == pytest.approx(.10)      # 13:30 那根（110）13:35 才走完


def test_us_holiday_has_no_overnight_session_and_empty_reruns_keep_the_record():
    tz = "Asia/Taipei"
    assert OV.active(pd.Timestamp("2026-12-23 11:00", tz=tz)) and not OV.active(pd.Timestamp("2026-12-25 11:00", tz=tz))      # 聖誕節
    B = SimpleNamespace(days=pd.DatetimeIndex(["2026-12-08"]))
    a = OV.update_log([], B, fetch=lambda s: bars())
    b = OV.update_log(a, B, fetch=lambda s: None)
    c = OV.update_log(a, B, fetch=lambda s: bars("2026-12-08 11:00"))
    assert b == a and c == a and len(b) == 1
    assert OV.update_log([], SimpleNamespace(days=pd.DatetimeIndex(["2026-12-25"])), fetch=lambda s: None)[0]["closed"]
