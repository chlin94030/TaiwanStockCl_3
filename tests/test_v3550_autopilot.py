"""3.55.0 第三組：自動驗效。時間、狀態都從外面傳進去，所以漏跑、重跑、跨夜、連假、壞檔都能測，不必真的等。"""
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml

from kosto import autopilot as AP

ROOT = Path(__file__).parents[1]
T = lambda s: pd.Timestamp(s, tz=AP.TZ)                                                             # noqa: E731


def status(data="2026-12-30", seal=None, fast=True):
    return {"research": {"data_date": data}, "seal": {"official": seal or data}, "fast": {"ok": fast, "date": data, "have": 29 if fast else 27, "expected": 29, "missing": [] if fast else ["R20-MS|mid"]}}


def full(day="2026-12-30", **g):
    return {"gates": {"settle": day, "settle_seal": day, "replay": day, "long": day, "review": str(pd.Period(day, "Q")), **g}, "long": {"complete": True}}


def test_each_gate_opens_on_its_own_schedule():
    st = full()
    assert AP.plan(st, status(), T("2026-12-30 23:50")) == {}
    assert AP.plan(st, status(), T("2026-12-31 10:00")) == {"track": "盤中"}
    assert "track" not in AP.plan(full(track=T("2026-12-31 09:55").isoformat()), status(), T("2026-12-31 10:00"))
    assert AP.plan(full(settle="2026-12-29"), status(), T("2026-12-30 18:00")) == {"settle": "新的資料日 2026-12-30"}
    assert "settle" in AP.plan(full(settle_seal="2026-12-29"), status(), T("2026-12-30 23:40"))       # 晚上才正式封存：再對一次
    assert "replay" in AP.plan(full(replay="2026-12-22"), status(), T("2026-12-30 23:50"))
    assert "replay" not in AP.plan(full(replay="2026-12-22"), status(), T("2026-12-30 18:00"))          # 不跟每日更新搶
    assert "replay" not in AP.plan(full(replay="2026-12-24"), status(), T("2026-12-30 23:50"))
    x = AP.plan({"gates": {"settle": "2026-12-30"}}, status(), T("2027-01-02 12:00"))
    assert {"replay", "backfill", "review"} <= set(x) and "long" not in x                              # 第一次裝好：假日白天就開始補
    assert AP.plan(st, status(), T("2026-12-30 10:00"), "long") == {"long": "手動指定"}
    assert AP.plan(st, status(), T("2026-12-30 10:00"), "rollback") == {}
    new = {"gates": {"settle": "2026-12-30", "settle_seal": "2026-12-30"}}
    assert "backfill" not in AP.plan(new, status(), T("2027-01-02 12:00"), private=True) and "replay" in AP.plan(new, status(), T("2027-01-02 12:00"), private=True)      # 私人 repo：不自己用掉免費分鐘數
    assert "backfill" in AP.plan({**new, "long": {"asked": True}}, status(), T("2027-01-02 12:00"), private=True)


def test_replays_and_long_runs_over_three_months_happen_on_time():
    days = AP.trading_days("2026-12-30", "2027-04-15")
    st, n = full("2026-12-30"), {"replay": [], "long": [], "review": []}
    for d in days[1:]:
        for t in (T(f"{d} 23:55"), T(f"{d} 23:58")):                                                    # 同一天觸發兩次，只做一次
            for j in AP.plan(st, status(d), t):
                if j in n:
                    n[j].append(d)
                    st["gates"][j] = str(pd.Period(d, "Q")) if j == "review" else d
        st["gates"] |= {"settle": d, "settle_seal": d}
    gaps = np.diff([days.index(d) for d in n["replay"]])
    assert (gaps == 5).all() and len(n["long"]) == (len(days) - 1) // 20 and len(n["review"]) == 2         # 2027Q1、Q2 各一次
    assert len(set(n["replay"])) == len(n["replay"])


def test_watchdog_reruns_three_times_then_tells_someone_once_and_closes_when_fixed():
    st, t, told, runs = full("2026-12-29"), T("2026-12-31 00:05"), 0, 0
    late = status("2026-12-29")
    for _ in range(12):                                                                                 # 每 30 分鐘一次，資料一直沒來
        c = AP.check(st, late, t, {})
        st, go, ev = AP.react(st, c, t)
        runs += go.count("pipeline.yml")
        told += "data" in ev["open"]
        t += pd.Timedelta(minutes=30)
    assert runs == 3 and told == 1
    title, body = AP.issue_text(st)
    assert "每日行情" in body and "沒有被覆寫" in body
    ok = AP.check(full("2026-12-30"), status("2026-12-30"), t, {})
    st, go, ev = AP.react(st, ok, t)
    assert "data" in ev["close"] and AP.issue_text(st) is None and not go


def test_watchdog_never_reruns_while_something_is_running_or_after_the_cutoff():
    st = full("2026-12-29")
    c = AP.check(st, status("2026-12-29"), T("2026-12-31 00:05"), {})
    assert AP.react(st, c, T("2026-12-31 00:05"), {"pipeline.yml"})[1] == []
    late = AP.check(st, status("2026-12-29"), T("2026-12-31 09:30"), {})
    seal = next(x for x in late if x["id"] == "seal")
    assert not seal["ok"] and seal["fix"] == "" and "回補" in seal["text"]                               # 過了開盤：補算不能冒充事前封存
    lines = next(x for x in AP.check(st, status("2026-12-30", fast=False), T("2026-12-31 01:00"), {}) if x["id"] == "lines")
    assert not lines["ok"] and "R20-MS|mid" in lines["text"]


def test_long_weekend_and_dst_do_not_raise_false_alarms():
    st = full("2026-12-31")
    for t in ("2027-01-02 12:00", "2027-01-03 23:55"):
        assert next(x for x in AP.check(st, status("2026-12-31"), T(t), {}) if x["id"] == "data")["ok"]
    m = {"morning.json": "2027-03-14T21:50:00Z"}                                                          # 美國換夏令時間那天
    c = AP.check(full("2027-03-12"), status("2027-03-12"), T("2027-03-15 07:30"), m)
    assert next(x for x in c if x["id"] == "morning")["ok"]


def test_every_run_is_logged_with_reason_attempt_and_input():
    st, a, b = {}, T("2026-12-30 23:50"), T("2026-12-30 23:58")
    k = AP.key_of("replay", "2026-12-30")
    st = AP.record(st, "replay", "第一次", "failed", a, b, k, "逾時")
    st = AP.record(st, "replay", "第一次", "ok", a, b, k)
    assert [r["attempt"] for r in st["runs"]] == [1, 2] and st["runs"][0]["seconds"] == 480 and st["runs"][0]["note"] == "逾時"
    assert k == AP.key_of("replay", "2026-12-30") != AP.key_of("replay", "2026-12-31")


def test_two_jobs_writing_at_once_do_not_erase_each_other():
    r = lambda j, t: {"job": j, "begin": t, "status": "ok"}                                                 # noqa: E731
    base = {"runs": [r("settle", "2026-12-30T23:00")], "gates": {"settle": "2026-12-30", "replay": "2026-12-22"}}
    heavy = {**base, "runs": [*base["runs"], r("replay", "2026-12-31T01:00")], "gates": {**base["gates"], "replay": "2026-12-30"}, "long": {"at": "2026-12-31T01:00", "percent": 1}}
    light = {**base, "runs": [*base["runs"], r("track", "2026-12-31T01:05")], "gates": {**base["gates"], "track": "2026-12-31T01:05"}, "heartbeat": "x"}
    m = AP.merge(light, heavy)
    assert [q["job"] for q in m["runs"]] == ["settle", "replay", "track"] and m["gates"] == {"settle": "2026-12-30", "replay": "2026-12-30", "track": "2026-12-31T01:05"}
    assert m["heartbeat"] == "x" and m["long"]["percent"] == 1 and AP.merge(light, {}) == light


def res(d="2026-12-30", n=8, seals=10):
    p = [{"ticker": f"{1100 + i}"} for i in range(n)]
    return {"horizons": {h: {"latest": {"picks": p}} for h in ("short", "mid", "long")}, "data_status": {"price": d}, "auto": {"seals": [{}] * seals}}


def test_a_broken_result_is_not_kept_as_the_last_good_one():
    good = {"data": "2026-12-29", "seals": 10}
    assert AP.sane(res(), good) == []
    assert AP.sane(res(n=0), good) and AP.sane(res(d="2026-12-28"), good) and AP.sane(res(seals=9), good)


def test_red_light_only_ever_steps_back_to_the_registered_model():
    assert AP.control({}, {"champions": {}}, {"level": 3, "text": "x"}) == {}
    c = AP.control({}, {"champions": {"mid": {}}}, {"level": 3, "text": "紅燈"})
    assert c["hold_champions"] is True and AP.control({}, {"champions": {"mid": {}}}, {"level": 2}) == {}


def fwd(n, lo, h="mid", line="R20-CK"):
    return {"synthetic": False, "rows": [{"line": line, "h": h, "H": 20, "spaced": n, "spaced_spec": n, "spec_ok": n, "spec_bad": 0, "ci": {"lo": lo, "hi": lo + .02}}], "accounts": {f"{line}|{h}": {"mdd": -.1}, f"R21-B0R|{h}": {"mdd": -.12}}}


def test_quarterly_review_needs_all_six_gates_and_never_promotes_by_itself():
    from kosto.rc20_daily import line_spec
    sp = line_spec("R20-CK")                                                                         # v3.58.0（RC23-03）：規格指紋與「不是合成資料」都要寫明，缺了就不算過
    walk = {"synthetic": False, "h": {"mid": {"models": {"RC20.C1K1X0N0": {"spec": sp, "verdict": {"ok": True, "passed": 8, "of": 8}}}}}}
    lg = {"nested": {"synthetic": False, "h": {"mid": {"nested": {"嚴格": {"enough": True, "spec": sp, "windows": [{"selected": "RC20.C1K1X0N0"}]}}}}}}
    f = lambda *a: next(r for r in AP.review(*a, {}, "2027-03-31")["rows"] if r["line"] == "R20-CK" and r["h"] == "mid")                                 # noqa: E731
    r = f(fwd(12, .001), walk, lg)
    assert r["passed"] == 6 and "要使用者同意" in r["action"]
    for a, k in (((fwd(11, .001), walk, lg), 5), ((fwd(12, -.001), walk, lg), 5), ((fwd(12, .001), None, lg), 4), ((fwd(12, .001), walk, None), 5)):       # 盲走沒跑時，規格那一關也對不起來
        assert f(*a)["passed"] == k and f(*a)["action"] == "繼續觀察"
    assert f(fwd(12, -.05), walk, lg)["action"] == "停止新封存"
    assert not any(k in json.dumps(AP.review(fwd(12, .001), walk, lg, {}, "2027-03-31"), ensure_ascii=False) for k in ("自動換", "已換"))


def test_intraday_numbers_are_provisional_and_use_the_right_starting_price():
    w = {"lists": {"B0|mid": {"date": "2026-12-29", "picks": ["1101", "1102"], "w": [.5, .5], "mark": [.10, None], "entered": True, "b": .02},
                   "R20-CK|mid": {"date": "2026-12-30", "picks": ["1101"], "w": [1.0], "mark": [None], "entered": False, "b": None}}}
    q = pd.DataFrame({"ticker": ["0050", "1101", "1102"], "price": [101.0, 55.0, 20.0], "prev": [100.0, 50.0, 20.0], "open": [100.5, 52.0, 20.0]})
    x = AP.track(w, q, T("2026-12-31 10:00"), None)
    assert x["rows"]["B0|mid"]["ret"] == pytest.approx(.5 * (1.1 * 1.1 - 1)) and x["rows"]["B0|mid"]["b"] == pytest.approx(1.02 * 1.01 - 1)
    assert x["rows"]["R20-CK|mid"]["ret"] == pytest.approx(55 / 52 - 1) and x["rows"]["R20-CK|mid"]["b"] == pytest.approx(101 / 100.5 - 1)
    y = AP.track(w, q, T("2026-12-31 10:15"), x)
    assert len(y["series"]) == 2 and y["provisional"] and "不進統計" in y["note"]
    assert len(AP.track(w, q, T("2027-01-04 09:15"), y)["series"]) == 1


def test_json_is_always_legal(tmp_path):
    p = AP.dump({"a": np.float32("nan"), "b": [np.int64(3), np.inf, pd.Timestamp("2026-12-30")], "c": np.bool_(True)}, tmp_path / "x.json")
    assert json.loads(p.read_text(encoding="utf-8")) == {"a": None, "b": [3, None, "2026-12-30T00:00:00"], "c": True}


def test_command_line_runs_without_github_and_refuses_a_corrupt_state(tmp_path):
    env = {"PATH": "/usr/bin:/bin", "PYTHONPATH": str(ROOT), "HOME": str(tmp_path)}
    run = lambda *a: subprocess.run([sys.executable, str(ROOT / "autopilot.py"), *a], cwd=tmp_path, env=env, capture_output=True, text=True, timeout=120)       # noqa: E731
    (tmp_path / "status").mkdir()
    (tmp_path / "status" / "status.json").write_text(json.dumps(status()), encoding="utf-8")
    assert run("plan").returncode == 0 and run("watch").returncode == 0
    st = json.loads((tmp_path / "artifacts" / "autopilot.json").read_text(encoding="utf-8"))
    assert st["heartbeat"] and {c["id"] for c in st["checks"]} >= {"data", "seal", "lines", "settle", "replay", "drift"}
    (tmp_path / "artifacts" / "autopilot.json").write_text("{壞", encoding="utf-8")
    r = run("watch")
    assert r.returncode != 0 and (tmp_path / "artifacts" / "autopilot.json").read_text(encoding="utf-8") == "{壞"        # 讀不懂就停，不用空白蓋掉


def test_workflow_calls_only_things_that_exist():
    y = yaml.safe_load((ROOT / ".github" / "workflows" / "autopilot.yml").read_text(encoding="utf-8"))
    t = (ROOT / ".github" / "workflows" / "autopilot.yml").read_text(encoding="utf-8")
    assert t == (ROOT / "autopilot_workflow_COPY.txt").read_text(encoding="utf-8")
    assert set(y["jobs"]) == {"light", "replay", "backfill", "backfilled", "long", "webkit"} and y["permissions"] == {"contents": "write", "actions": "write", "issues": "write"}
    cli, auto = (ROOT / "cli.py").read_text(encoding="utf-8"), (ROOT / "autopilot.py").read_text(encoding="utf-8")
    import re
    for c in re.findall(r"python cli\.py (?:--data-dir \S+ )?([a-z0-9-]+)", t):
        assert f'add_parser("{c}")' in cli
    for c in re.findall(r"python autopilot\.py ([a-z]+)", t):
        assert f"def cmd_{c}(" in auto
    assert all(j.get("timeout-minutes") for j in y["jobs"].values()) and "secrets.FINMIND_TOKEN" in t
    assert not re.search(r"order|broker|下單\s*:", t)


def test_a_data_source_that_loses_companies_is_not_allowed_to_overwrite(tmp_path):
    from kosto.build import Builder
    from kosto.config import load_config
    cfg = load_config()
    cfg["data"]["dir"] = str(tmp_path)
    b = Builder(cfg, "price", log=lambda *_: None, end="2026-12-30")
    d = pd.Timestamp("2026-12-29")
    assert not b.short("price:TWSE", d, 1000) and not b.short("price:TWSE", d + pd.Timedelta(days=1), 950)
    x = d + pd.Timedelta(days=2)
    assert [b.short("price:TWSE", x, 600) for _ in range(3)] == [True, True, False]                       # 連三次都一樣才當成真的
    assert not b.short("price:TWSE", pd.Timestamp("2014-01-15"), 700)                                      # 十年前本來就比較少家，不誤擋


def test_long_history_lives_somewhere_else(tmp_path):
    from kosto import longhist
    from kosto.config import load_config
    cfg = load_config()
    rc = yaml.safe_load((ROOT / "config" / "rc21.yaml").read_text(encoding="utf-8"))
    c = longhist.config(cfg, rc)
    assert c["data"]["dir"] != cfg["data"]["dir"] and c["data"]["start"] == "2013-01-01" and cfg["data"]["start"] == "2017-01-01" and c["research"]["start"] == "2015-01-01"
    (tmp_path / "a" / "raw" / "price").mkdir(parents=True)
    (tmp_path / "a" / "raw" / "price" / "2026.parquet").write_bytes(b"x")
    assert longhist.seed(tmp_path / "a", tmp_path / "b", lambda *_: None) and not longhist.seed(tmp_path / "a", tmp_path / "b", lambda *_: None)
    assert (tmp_path / "a" / "raw" / "price" / "2026.parquet").is_file()

    class Off:                                                                                             # 假來源：2014-12 以前沒有法人資料、財報被擋
        def __getattr__(self, n):
            def f(*a):
                if "inst" in n and a[0] < pd.Timestamp("2014-12-01"):
                    return pd.DataFrame()
                if n in ("income", "balance"):
                    raise RuntimeError("403")
                return pd.DataFrame({"date": [a[0]] * 3, "ticker": ["2330", "2317", "1101"], "open": 1.0, "close": 1.0, "volume": 1, "amount": 1, "foreign": 1, "trust": 1, "dealer": 1, "margin_balance": 1, "pe": 1.0, "pb": 1.0})
            return f
    p = longhist.probe(Off(), lambda *_: None)
    assert p["earliest"]["institutional:TWSE"] == "2014-12-16" and p["earliest"]["price:TPEX"] == "2013-01-15" and all(not x["ok"] and "403" in x["why"] for x in p["statements"])
    f = pd.DataFrame({"assets": [100.0, 100], "liab": [60.0, 60], "equity": [40.0, 30]})
    assert longhist.balance_check(f) == {"identity": .5, "identity_n": 2}


def test_a_failed_upload_never_loses_the_old_file(tmp_path, monkeypatch):
    from kosto import remote as RM
    p = tmp_path / "rc21.json"
    p.write_bytes(b"new!")
    box, log = {"rc21.json": b"old"}, []

    class R:
        def __init__(self, code=200, js=None):
            self.status_code, self._j, self.text = code, js or {}, ""

        def raise_for_status(self):
            if self.status_code >= 400:
                raise OSError(self.status_code)

        def json(self):
            return self._j
    fail = {"on": True}

    def post(u, params=None, data=None, **k):
        if fail["on"]:
            return R(502)
        box[params["name"]] = data.read()
        return R(201, {"url": f"x/{params['name']}", "size": len(box[params["name"]])})
    monkeypatch.setattr(RM.requests, "get", lambda *a, **k: R(200, {"assets": [{"name": n, "url": f"x/{n}"} for n in box], "upload_url": "up{?name}"}))
    monkeypatch.setattr(RM.requests, "post", post)
    monkeypatch.setattr(RM.requests, "delete", lambda u, **k: (log.append(u), box.pop(u[2:], None), R(204))[-1])
    monkeypatch.setattr(RM.requests, "patch", lambda u, json=None, **k: (box.__setitem__(json["name"], box.pop(u[2:])), R(200))[-1])
    with pytest.raises(OSError):
        RM.upload_asset("a/b", "t", str(p), "tok")
    assert box == {"rc21.json": b"old"} and not log
    fail["on"] = False
    RM.upload_asset("a/b", "t", str(p), "tok")
    assert box == {"rc21.json": b"new!"}


def test_drift_note_names_the_factor_when_only_one_is_off(monkeypatch):
    """等級是「留意」時，說明不能寫「都在歷史範圍內」；因子要寫名字，不是只寫代號。"""
    rng = np.random.default_rng(3)
    S, N = 260, 120
    U = rng.integers(1, 65535, (S, N, 2), dtype=np.uint16)
    y = rng.normal(size=(3, S, N))
    good = (U[:, :, 0].astype(float) / 65535 - .5) * 1.2
    y[:, :S - 13] += good[None, :S - 13]
    y[:, S - 13:] -= good[None, S - 13:]
    B = SimpleNamespace(a={"U": U, "TRADE": np.ones((S, N), bool), "FWD": y}, factors=["t_a", "t_b"], meta={"factor_zh": ["甲因子", "乙因子"]}, sig_dates=pd.bdate_range("2021-01-04", periods=S, freq="5B"))
    res = {"horizons": {h: {"latest": {"weights": {"t_a": .7, "t_b": .3}}} for h in ("short", "mid", "long")}}
    d = AP.drift(B, res)
    assert d["level"] >= 1 and "甲因子" in d["text"] and "歷史範圍內" not in d["text"]
    B.a["FWD"] = rng.normal(size=(3, S, N)) * .5 + good[None]
    d = AP.drift(B, res)
    assert (d["level"] == 0) == ("歷史範圍內" in d["text"])
