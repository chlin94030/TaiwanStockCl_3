"""v3.28：更即時的每日更新——15:13 起每 30 分鐘檢查（有新資料才跑、別的在跑就跳過）、選用研究等資料到齊、App 自動補跑、時間明細。"""
import datetime as dt
import importlib.util
from pathlib import Path

import pandas as pd
import yaml

from kosto import freshness as F

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TZ = "Asia/Taipei"


def _mod(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_fresh_check_times_and_busy():
    fc = _mod("fc328", ROOT / "scripts" / "fresh_check.py")
    wed = lambda h, m: dt.datetime(2026, 12, 2, h, m, tzinfo=fc.TPE)  # noqa: E731
    y = {"research": {"last_date": "2026-12-01"}, "latest": {"institutional": "2026-12-01", "margin": "2026-12-01"}}
    assert fc.decide(y, wed(14, 30))[0] is True                                   # 收盤資料還沒出來 → 不用跑
    assert fc.decide(y, wed(15, 13))[0] is False                                  # 15:13：收盤已出 → 跑（速報）
    assert fc.decide(y, wed(15, 13), busy=1)[0] is True and "另一次更新" in fc.decide(y, wed(15, 13), busy=1)[1]
    px_only = {"research": {"last_date": "2026-12-02"}, "latest": {"institutional": "2026-12-01", "margin": "2026-12-01"}}
    assert fc.decide(px_only, wed(15, 43))[0] is True                             # 16:00 前不要求今天的法人
    assert fc.decide(px_only, wed(16, 13))[0] is False                            # 16:00 後法人還沒到 → 再跑
    inst = {"research": {"last_date": "2026-12-02"}, "latest": {"institutional": "2026-12-02", "margin": "2026-12-01"}}
    assert fc.decide(inst, wed(18, 43))[0] is True and fc.decide(inst, wed(21, 7))[0] is False
    full = {"research": {"last_date": "2026-12-02"}, "latest": {"institutional": "2026-12-02", "margin": "2026-12-02"}}
    assert fc.decide(full, wed(21, 27))[0] is True
    assert fc.decide(full, dt.datetime(2026, 12, 3, 0, 47, tzinfo=fc.TPE))[0] is True
    assert fc.decide(y, wed(15, 13), {"2026-12-02"})[0] is True                   # 休市


def test_workflow_dense_schedule_and_checks():
    wf = (ROOT / ".github" / "workflows" / "pipeline.yml").read_text(encoding="utf-8")
    d = yaml.safe_load(wf)
    crons = [c["cron"] for c in d[True]["schedule"]]
    fires = sum(len(F._cron_vals(c.split()[0], 0, 59)) * len(F._cron_vals(c.split()[1], 0, 23)) for c in crons)
    assert fires >= 20 and "13,43 7-11 * * 1-5" in crons and "7,27,47 13-14 * * 1-5" in crons
    assert "concurrency" not in d and d["jobs"]["finish"]["concurrency"]["group"] == "kosto-finish"
    assert "kosto-data-${{ matrix.group }}" == d["jobs"]["data"]["concurrency"]["group"]
    assert d[True]["workflow_dispatch"]["inputs"]["check"]["type"] == "boolean"
    for s in ("gh run list --repo", 'select(.databaseId != ${{ github.run_id }})', 'scripts/fresh_check.py status/status.json "${BUSY:-0}"',
              "KOSTO_DEFER_EXTRAS", "KOSTO_JOBS_JSON: jobs.json", "RUN_SCHEDULE: ${{ github.event.schedule }}", "actions/runs/$GITHUB_RUN_ID/jobs"):
        assert s in wf, s
    assert wf == (ROOT / "pipeline_workflow_COPY.txt").read_text(encoding="utf-8")


def _r(status, concl, created, updated=None, event="schedule"):
    return {"status": status, "conclusion": concl, "created": created, "updated": updated or created, "event": event, "url": "u"}


def test_pick_run_ignores_quick_checks_and_prefers_running():
    chk = _r("completed", "success", "2026-12-03T09:43:00Z", "2026-12-03T09:44:00Z")
    real = _r("completed", "success", "2026-12-02T13:07:00Z", "2026-12-02T14:30:00Z")
    run = _r("in_progress", None, "2026-12-03T07:13:00Z")
    assert F.is_check(chk) and not F.is_check(real) and not F.is_check(run)
    assert F.pick_run([chk, real]) is real and F.pick_run([chk, run, real]) is run and F.pick_run([]) is None
    now = pd.Timestamp("2026-12-03 18:10", tz=TZ)
    lv, tx, _ = F.status(now, pd.Timestamp("2026-12-02"), chk, [chk, run, real])
    assert lv == "amber" and "執行中" in tx                                        # 檢查就結束的那次不算；別的在跑 → 執行中
    lv, tx, _ = F.status(pd.Timestamp("2026-12-03 23:10", tz=TZ), pd.Timestamp("2026-12-02"), chk, [chk, real])
    assert lv == "red" and "12/02 21:07" in tx and "立即更新" in tx and "30 分鐘" in tx
    lv, tx, _ = F.status(pd.Timestamp("2026-12-03 19:10", tz=TZ), pd.Timestamp("2026-12-02"), chk, [chk, real])
    assert lv == "amber" and "還沒完成" in tx
    assert F.status(pd.Timestamp("2026-12-03 15:30", tz=TZ), pd.Timestamp("2026-12-02"), None)[1].startswith("已是最新｜今日收盤後 15:13")


def test_should_dispatch():
    old = [_r("completed", "success", "2026-12-03T06:00:00Z", "2026-12-03T06:50:00Z")]
    T = lambda s: pd.Timestamp(s, tz=TZ)  # noqa: E731
    assert F.should_dispatch(T("2026-12-03 17:30"), pd.Timestamp("2026-12-02"), old)[0] is True
    assert F.should_dispatch(T("2026-12-03 15:20"), pd.Timestamp("2026-12-02"), old)[0] is False          # 太早
    assert F.should_dispatch(T("2026-12-05 17:30"), pd.Timestamp("2026-12-04"), old)[0] is False          # 週六
    assert F.should_dispatch(T("2026-12-03 17:30"), pd.Timestamp("2026-12-03"), old)[0] is False          # 已是最新
    busy = [_r("queued", None, "2026-12-03T09:13:00Z")] + old
    assert F.should_dispatch(T("2026-12-03 17:30"), pd.Timestamp("2026-12-02"), busy)[1] == "已有更新在執行"
    recent = [_r("completed", "success", "2026-12-03T09:13:00Z", "2026-12-03T09:14:00Z")]
    assert F.should_dispatch(T("2026-12-03 17:30"), pd.Timestamp("2026-12-02"), recent)[0] is False      # 40 分鐘內有人跑過
    assert F.should_dispatch(T("2026-12-03 22:00"), pd.Timestamp("2026-12-03"), old, margin_late=True)[0] is True
    assert F.should_dispatch(T("2026-12-04 00:30"), pd.Timestamp("2026-12-03"), old, margin_late=True)[0] is True
    assert F.should_dispatch(T("2026-12-03 21:20"), pd.Timestamp("2026-12-03"), old, margin_late=True)[0] is False


def test_run_timing_text_and_last_fire():
    assert F.last_fire("13,43 7-11 * * 1-5", pd.Timestamp("2026-12-03 09:55", tz="UTC")) == pd.Timestamp("2026-12-03 09:43", tz="UTC")
    assert F.last_fire("23 22 * * 1-5", pd.Timestamp("2026-12-03 05:00", tz="UTC")) == pd.Timestamp("2026-12-02 22:23", tz="UTC")
    assert F.last_fire("bad", pd.Timestamp("2026-12-03", tz="UTC")) is None
    jobs = {"jobs": [{"name": "init", "started_at": "2026-12-03T07:20:00Z", "completed_at": "2026-12-03T07:21:00Z"},
                     {"name": "data (price)", "started_at": "2026-12-03T07:21:30Z", "completed_at": "2026-12-03T07:30:00Z"},
                     {"name": "data (misc)", "started_at": "2026-12-03T07:21:40Z", "completed_at": "2026-12-03T07:50:00Z"},
                     {"name": "finish", "started_at": "2026-12-03T07:50:30Z", "completed_at": None}]}
    lr = F.run_timing(jobs, "2026-12-03T07:20:00Z", "13,43 7-11 * * 1-5", "schedule", {"core_min": 18.0, "published_core": "2026-12-03 16:12:00"},
                      now=pd.Timestamp("2026-12-03T08:15:00Z"))
    assert lr["due"] == "15:13" and lr["delay_min"] == 7.0 and lr["data_min"] == 28.5 and lr["data_slowest"] == "data (misc)"
    assert lr["published"] == "16:12" and lr["total_min"] == 55.0
    tx = F.timing_text(lr)
    assert "排程 15:13，GitHub 延遲 7 分" in tx and "資料 28 分" in tx and "名單 18 分、16:12 發布" in tx
    assert F.timing_text({}) == "" and "手動" in F.timing_text(F.run_timing({}, "2026-12-03T07:20:00Z", None, "workflow_dispatch", None,
                                                                              now=pd.Timestamp("2026-12-03T08:00:00Z")))


def test_cli_defer_extras_and_taipei_time(monkeypatch):
    cli = _mod("kcli328", ROOT / "cli.py")
    inc = {"data_status": {"complete": False}}
    monkeypatch.setenv("KOSTO_DEFER_EXTRAS", "1")
    assert cli.defer_extras(inc, 16) is True and cli.defer_extras(inc, 23) is False and cli.defer_extras(inc, 6) is False
    assert cli.defer_extras({"data_status": {"complete": True}}, 16) is False
    monkeypatch.setenv("KOSTO_DEFER_EXTRAS", "0")
    assert cli.defer_extras(inc, 16) is False
    ts = cli.tpe_now()
    now = dt.datetime.now(dt.timezone(dt.timedelta(hours=8)))
    assert ts[:13] == now.strftime("%Y-%m-%d %H") or ts[:10] == now.strftime("%Y-%m-%d")
    src = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert 'res["timing"] = {"core_min": round(core_min, 1), "core_done": tpe_now()}' in src and 'st["last_run"] = run_timing(' in src
    assert 'time.strftime("%Y-%m-%d %H:%M:%S")' not in src


def test_write_status_records_last_run(tmp_path, monkeypatch):
    cli = _mod("kcli328b", ROOT / "cli.py")
    from kosto.config import load_config
    cfg = load_config(overrides={"data": {"dir": str(tmp_path / "d")}})
    (tmp_path / "jobs.json").write_text('{"jobs": [{"name": "data (price)", "started_at": "2026-12-03T07:21:00Z", '
                                        '"completed_at": "2026-12-03T07:31:00Z"}]}', encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUN_STARTED", "2026-12-03T07:20:00Z")
    monkeypatch.setenv("RUN_SCHEDULE", "13,43 7-11 * * 1-5")
    monkeypatch.setenv("RUN_EVENT", "schedule")
    monkeypatch.setenv("KOSTO_JOBS_JSON", str(tmp_path / "jobs.json"))
    st = cli.write_status(cfg, tmp_path / "status" / "status.json", {"stage": "done"})
    assert st["last_run"]["due"] == "15:13" and st["last_run"]["data_min"] == 10.0


def test_app_wiring_v328():
    for s in ("freshness.pick_run(runs)", "def auto_dispatch", "auto_dispatch(lvl, txt)", "_dispatch_box", '{"mode": "auto", "check": "true"}',
              "TOKEN_HOWTO", "Fine-grained tokens", "Actions：Read and write", "freshness.timing_text(lr)", "latest_runs(repo, token, 30)",
              "另有 {n_chk} 次排程檢查"):
        assert s in APP, s
    rem = (ROOT / "kosto" / "remote.py").read_text(encoding="utf-8")
    assert "/actions/workflows/{workflow}/runs" in rem
    assert "17:23" not in APP.split("def header(", 1)[1].split("def header_html", 1)[0]


def test_docs_v328():
    doc = (ROOT / "docs" / "v3.28_notes.md").read_text(encoding="utf-8")
    for s in ("15:13", "每 30 分鐘", "GITHUB_TOKEN", "cron-job.org", "check", "選用研究", "延遲", "模型不變"):
        assert s in doc, s
    from kosto import review as rv
    row = [x for x in rv.IDEAS if x[0] == "v3.28"][0]
    assert row[2] == "使用者提問" and not row[5].startswith("✅")
    assert '__version__ = "3.28.0"' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
