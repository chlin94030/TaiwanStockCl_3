"""v3.49.7 報價驗收：提示正確與整日完整分開；模擬日不能算進五個實際交易日。"""
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "docs" / "v3496" / "e2e" / "quotes_simulated_2026-10-27.jsonl.gz"


def load(n):
    sp = importlib.util.spec_from_file_location(n, ROOT / "verification" / f"{n}.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_simulated_day_is_correct_but_not_a_complete_day():
    r = load("five_days").run([SIM])
    d = r["days"][0]
    assert not r["pass"] and r["good_days"] == 0 and d["false_lit"] == {} and d["prompts"] == 152
    assert "模擬紀錄" in d["why"] and any("09:00 前" in w for w in d["why"]) and any("心跳" in w for w in d["why"])


def full_day(day, wd=lambda: None):
    """每分鐘心跳、準時清單、一次可對照提示的最小合格紀錄。"""
    import datetime as dt
    import hashlib
    tz = dt.timezone(dt.timedelta(hours=8))
    t0 = dt.datetime.fromisoformat(f"{day}T09:00:00").replace(tzinfo=tz).timestamp()
    ev = [{"kind": "plan", "wall": t0 - 600, "mono": 0, "day": day, "ontime": True, "targets": ["2330"], "hash": "p"}]
    ev += [{"kind": "beat", "wall": t0 + 60 * m + 1, "mono": 600 + 60 * m} for m in range(270)]
    mk = lambda t, v: json.dumps({"msgArray": [{"c": "2330", "z": "2100.0000", "v": str(v), "tlong": str(int(t * 1000)), "b": "2095.0000_", "a": "2100.0000_", "d": day.replace("-", "")}]})      # noqa: E731
    for k, (s, v) in enumerate(((3600, 100), (3605, 120))):
        ev.append({"kind": "raw", "src": "twse", "status": 200, "wall": t0 + s, "mono": 600 + s, "sent": 600 + s - .1, "url": "mis", "body": mk(t0 + s, v)})
    ev.append({"kind": "screen", "feed": "twse", "ticker": "2330", "px": 2100.0, "ttl": 5.0, "wall": t0 + 3606, "mono": 600 + 3606})
    ev.sort(key=lambda e: e["wall"])
    out, prev = [], ""
    for i, e in enumerate(ev):
        e["i"] = i
        prev = hashlib.sha256((prev + json.dumps(e, ensure_ascii=False, sort_keys=True)).encode()).hexdigest()
        out.append(json.dumps({**e, "h": prev}, ensure_ascii=False))
    return out


def test_five_complete_days_pass_and_four_do_not(tmp_path):
    F = load("five_days")
    ps = []
    for d in ("2026-12-28", "2026-12-29", "2026-12-30", "2026-12-31", "2027-01-04"):
        p = tmp_path / f"quotes_{d}.jsonl"
        p.write_text("\n".join(full_day(d)) + "\n", encoding="utf-8")
        ps.append(p)
    r = F.run(ps)
    assert r["pass"], r
    assert not F.run(ps[:4])["pass"] and not F.run([*ps[:4], ps[0]])["pass"]                       # 同一天重複不算兩天
    x = ps[4].read_text(encoding="utf-8").splitlines()
    ps[4].write_text("\n".join(x[:60] + x[90:]) + "\n", encoding="utf-8")                          # 中間少一段 → 雜湊鏈與心跳都會抓到
    b = F.run(ps)
    assert not b["pass"] and b["good_days"] == 4


@pytest.mark.parametrize("now,is_open,why,nxt", [
    ("2026-12-23 23:28", True, "", None),                                  # 週三晚上：開著（3.49.6 會寫「市場休息中，週一恢復」）
    ("2026-12-24 06:30", False, "每日休息", "2026-12-24 07:00"),            # 冬令 17:00～18:00（美東）
    ("2026-12-26 05:59", True, "", None), ("2026-12-26 06:00", False, "週末", "2026-12-28 07:00"),
    ("2026-12-28 06:59", False, "週末", "2026-12-28 07:00"), ("2026-12-28 07:00", True, "", None),
    ("2026-07-25 05:00", False, "週末", "2026-07-27 06:00"), ("2026-07-27 06:00", True, "", None),      # 夏令提早一小時
])
def test_futures_clock_follows_new_york_time(now, is_open, why, nxt):
    from kosto import flash as FL
    c = FL.futures_clock(pd.Timestamp(now))
    assert (c["open"], c["why"]) == (is_open, why) and c["next"] == (pd.Timestamp(nxt) if nxt else None)
    assert FL.futures_clock(pd.Timestamp(now, tz="Asia/Taipei")) == c


def test_no_data_is_never_reported_as_market_closed():
    from kosto import flash as FL
    wed = pd.Timestamp("2026-12-23 23:28")
    old = {"NQF": {"s": pd.Series([1., 2.], index=pd.to_datetime(["2026-12-23 20:00", "2026-12-23 20:01"]))}}
    got = [FL.idle_state(wed, {}, False)["code"], FL.idle_state(wed, {}, True)["code"], FL.idle_state(wed, old, True)["code"], FL.idle_state("2026-12-27 12:00", old, True)["code"]]
    assert got == ["off", "fail", "stale", "closed"]
    for x in (FL.idle_state(wed, {}, False), FL.idle_state(wed, {}, True), FL.idle_state(wed, old, True)):
        assert "恢復交易" not in x["why"] and "休息" not in x["zh"]
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "市場休息中" not in src and "週一 07:00（台北）" not in src
