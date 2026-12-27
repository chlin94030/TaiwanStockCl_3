"""v3.49.7 首次版本與事件五時間（RC14 第 6、10、12 頁）。"""
import json

import numpy as np
import pandas as pd
import pytest

from kosto import firstseen as FS
from kosto.store import Store


def rev(v, ym=202611, t="2330"):
    return pd.DataFrame({"ticker": [t], "ym": [ym], "revenue": [v]})


def test_revision_is_a_new_version_and_past_view_is_unchanged(tmp_path):
    f, k = FS.FirstSeen(tmp_path), ["ticker", "ym"]
    f.ingest("revenue", rev(100.0), k, now="2026-12-10 21:00")
    assert f.ingest("revenue", rev(100.0 + 1e-9), k, now="2026-12-11 21:00") == {"new": 0, "revised": 0}      # 浮點尾差不是修訂
    assert f.ingest("revenue", rev(103.0), k, now="2026-12-15 21:00") == {"new": 0, "revised": 1}
    assert f.asof("revenue", k, "2026-12-09").empty
    assert f.asof("revenue", k, "2026-12-14")["revenue"].tolist() == [100.0] and f.asof("revenue", k, "2026-12-16")["revenue"].tolist() == [103.0]
    h = f.read("revenue")
    assert h["version"].tolist() == [1, 2] and len(h) == 2


def test_rows_already_in_the_store_are_marked_as_unknown_arrival(tmp_path):
    s = Store(tmp_path)
    p = s._path("revenue")
    rev(90.0, 202510).to_parquet(p, index=False)                                              # 3.49.6 以前留下的資料
    s.append("revenue", rev(100.0))
    f = FS.FirstSeen(s.raw)
    h = f.read("revenue")
    assert s.first_error is None and h["backfill"].tolist() == [True, False] and h["first_seen"].iloc[0] == ""
    assert f.asof("revenue", ["ticker", "ym"], "2099-01-01")["ym"].tolist() == [202611]        # 預設不把舊資料當成「當時看得到」
    assert len(f.asof("revenue", ["ticker", "ym"], "2099-01-01", allow_backfill=True)) == 2
    s.append("revenue", rev(80.0, 202510))
    assert f.summary()["revenue"] == {"rows": 3, "timed": 2, "revised": 0, "backfill": 1, "since": f.read("revenue")["first_seen"].iloc[1][:19]}
    assert s.read("revenue").sort_values("ym")["revenue"].tolist() == [80.0, 100.0]             # 最新值照舊覆寫，正式流程不受影響


def test_sector_change_is_versioned(tmp_path):
    s = Store(tmp_path)
    a = pd.DataFrame({"ticker": ["1101", "2330"], "name": ["台泥", "台積電"], "sector": ["水泥工業", "半導體業"]})
    s.append("info", a)
    s.append("info", a.assign(sector=["綠能環保", "半導體業"]))
    h = FS.FirstSeen(s.raw).read("info")
    assert h[h["ticker"] == "1101"]["sector"].tolist() == ["水泥工業", "綠能環保"] and (h["ticker"] == "2330").sum() == 1


@pytest.mark.parametrize("ann,rec,usable,decision,trade", [
    ("2026-12-22T15:30:00", "2026-12-22T15:40:10", "2026-12-22T15:40:10", "2026-12-22T23:00:00", "2026-12-23T09:00:00"),       # 盤後公告 → 隔天開盤
    ("2026-12-22T10:00:00", "2026-12-22T10:05:30", "2026-12-22T10:05:30", "2026-12-22T23:00:00", "2026-12-22T10:07:00"),       # 盤中 → 收到後至少一分鐘
    ("2026-12-24T16:00:00", "2026-12-24T23:30:00", "2026-12-24T23:30:00", "2026-12-25T23:00:00", "2026-12-28T09:00:00"),       # 12/25 休市、接週末
    (None, "2026-12-23T08:30:00", "2026-12-23T08:30:00", "2026-12-23T23:00:00", "2026-12-23T09:00:00"),
    ("2026-11-18T06:00:00", "2026-11-18T06:10:00", "2026-11-18T06:10:00", "2026-11-18T23:00:00", "2026-11-18T09:00:00")])     # NVIDIA 11/17 17:00 ET＝台北 11/18 06:00
def test_five_times(ann, rec, usable, decision, trade):
    t = FS.times(ann, rec)
    assert [t[k][:19] for k in ("usable", "decision", "earliest_trade")] == [usable, decision, trade] and t["announced_known"] == (ann is not None)
    assert t["received"] <= t["usable"] < t["decision"] and t["usable"] < t["earliest_trade"]


def test_timezone_of_the_nvidia_call():
    assert pd.Timestamp("2026-11-17 17:00", tz="America/New_York").tz_convert("Asia/Taipei").isoformat() == "2026-11-18T06:00:00+08:00"


def test_event_log_dedupes_versions_and_records_outages(tmp_path):
    p = tmp_path / "news.jsonl"
    r = {"ticker": "2330", "name": "台積電", "date": "2026-12-22", "clock": "15:30:05", "title": "公告董事會決議", "detail": "甲", "at": "2026-12-22T15:30:05+08:00"}
    assert FS.record_events(p, [r], "ok", now="2026-12-22 15:40") == {"new": 1, "revised": 0, "state": "ok"}
    assert FS.record_events(p, [r], "ok", now="2026-12-22 16:40")["new"] == 0
    assert FS.record_events(p, [{**r, "detail": "乙"}], "partial", now="2026-12-22 17:40") == {"new": 0, "revised": 1, "state": "partial"}
    FS.record_events(p, [], "unknown", now="2026-12-23 08:00")
    x = [json.loads(z) for z in p.read_text(encoding="utf-8").splitlines()]
    ev, sr = [z for z in x if z["kind"] == "event"], [z for z in x if z["kind"] == "source"]
    assert [z["version"] for z in ev] == [1, 2]
    assert ev[0]["received"][:16] == "2026-12-22T15:40" and ev[1]["received"][:16] == "2026-12-22T17:40"          # 第一版的收件時間保留
    assert np.array([z["state"] for z in sr]).tolist() == ["ok", "ok", "partial", "unknown"] and [z["new"] for z in sr] == [1, 0, 0, 0]          # v3.49.8 每次執行都留心跳
