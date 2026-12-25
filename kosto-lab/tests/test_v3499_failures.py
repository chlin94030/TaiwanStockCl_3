"""v3.49.9 第四次檢視：來源斷線、舊結果、缺欄位。"""
import time

import pytest


def test_us_panel_gives_up_quickly_when_the_source_is_down(monkeypatch):
    from kosto.us import data as D
    n = []

    def down(t, rng, s=None):
        n.append(t)
        raise RuntimeError("連不上")
    monkeypatch.setattr(D, "daily", down)
    t0 = time.monotonic()
    assert D.panel([f"T{k}" for k in range(600)], pause=0, log=None) == {}
    assert D.GIVE_UP <= len(n) <= D.GIVE_UP + 6 and time.monotonic() - t0 < 5                              # 以前 600 檔全試


def test_us_panel_keeps_going_when_only_some_symbols_fail(monkeypatch):
    import pandas as pd
    from kosto.us import data as D
    ok = pd.DataFrame({k: [1.0, 2.0] for k in ("open", "high", "low", "close", "adj", "volume")}, index=pd.bdate_range("2026-12-01", periods=2))

    def some(t, rng, s=None):
        if int(t[1:]) % 3:
            raise RuntimeError("單檔失敗")
        return ok
    monkeypatch.setattr(D, "daily", some)
    P = D.panel([f"T{k}" for k in range(90)], pause=0, log=None)
    assert P["C"].shape == (2, 30) and len(P["fail"]) == 60


def test_us_panel_has_a_total_time_budget(monkeypatch):
    from kosto.us import data as D
    monkeypatch.setattr(D, "BUDGET", -1)
    monkeypatch.setattr(D, "daily", lambda *a, **k: pytest.fail("超過時間預算還在抓"))
    assert D.panel(["A", "B"], pause=0, log=None) == {}


# ---------------------------------------------------------------- 前瞻證據保全
def _auto(n, start=1):
    d = [f"2026-11-{k:02d}" for k in range(start, start + n)]
    return {"picks_log": [{"date": x, "h": "mid", "picks": ["2330"], "sealed": True} for x in d], "seals": [{"link": x} for x in d],
            "lines": {"B1c": {"since": "2026-11-01", "mid": [{"date": x, "picks": ["1101"]} for x in d]}}, "b1c": {"picks_log": [{"date": x} for x in d], "log": [{"date": x} for x in d]}, "live_since": d[0]}


class _HTTP(Exception):
    def __init__(self, code):
        super().__init__(f"HTTP {code}")
        self.response = type("R", (), {"status_code": code})()


def _store(res=None, bak=None):
    import pickle
    from kosto import vault as V

    def fetch(name):
        x = {"results.pkl": res if not isinstance(res, dict) else pickle.dumps({"res": res}), V.NAME: bak if not isinstance(bak, dict) else V.pack(bak, "2026-11-20", "t")}.get(name, FileNotFoundError(name))
        if x is None:
            x = FileNotFoundError(name)
        if isinstance(x, Exception):
            raise x
        return x
    return fetch


def test_first_run_is_only_when_both_files_really_do_not_exist():
    from kosto import vault as V
    assert V.recover(_store(), sleep=lambda *_: None) == {}
    for bad in (_HTTP(500), _HTTP(403), ConnectionError("斷線"), TimeoutError()):
        with pytest.raises(V.Unreadable):                                                                    # 讀不到 ≠ 第一次執行
            V.recover(_store(res=bad), sleep=lambda *_: None)
    with pytest.raises(V.Unreadable):
        V.recover(_store(res=b"broken"), sleep=lambda *_: None)


def test_backup_brings_back_a_lost_or_truncated_log():
    from kosto import vault as V
    a = V.recover(_store(res=None, bak=_auto(9)), sleep=lambda *_: None)
    assert len(a["auto"]["picks_log"]) == 9 and a["vault"]["source"] == "備份"
    b = V.recover(_store(res={"auto": _auto(2, 8), "x": 1}, bak=_auto(9)), sleep=lambda *_: None)
    assert b["x"] == 1 and len(b["auto"]["picks_log"]) == len(b["auto"]["lines"]["B1c"]["mid"]) == len(b["auto"]["b1c"]["log"]) == 9 and b["vault"]["restored"]
    c = V.recover(_store(res={"auto": _auto(10)}, bak=_auto(9)), sleep=lambda *_: None)
    assert len(c["auto"]["picks_log"]) == 10 and "vault" not in c                                             # 結果檔比較新 → 用結果檔


def test_a_tampered_backup_is_refused():
    import gzip
    import json
    from kosto import vault as V
    d = json.loads(gzip.decompress(V.pack(_auto(3), "2026-11-20", "t")))
    d["body"] = d["body"].replace("2330", "2317")
    with pytest.raises(ValueError):
        V.unpack(gzip.compress(json.dumps(d).encode()))


def test_today_can_never_be_shorter_than_yesterday():
    from kosto import vault as V
    new, bad = V.keep({"picks_log": [{"date": "2026-12-28", "h": "mid", "picks": ["2330"]}]}, _auto(5))
    assert len(new["picks_log"]) == 6 and new["picks_log"][-1]["date"] == "2026-12-28" and len(new["b1c"]["log"]) == 5 and len(bad) == 4
    same, none = V.keep(_auto(6), _auto(5))
    assert not none and same == _auto(6)


def test_logs_are_kept_long_enough_for_their_own_rules():
    """影子線要 12 份不重疊才下判斷：長線 60 天持有＝至少 12×61 個交易日；3.49.8 只留 260 天，長線最多 4 份、中線剛好 12 份。"""
    import inspect
    from kosto import shadow, tournament
    from kosto.verdicts import CHECK_EVERY
    assert shadow.KEEP >= shadow.NEED * 61 + 61
    keep = inspect.signature(tournament.log_picks).parameters["keep"].default
    assert keep >= max(CHECK_EVERY[h] * (d + 1) * 5 for h, d in (("short", 5), ("mid", 20), ("long", 60)))    # 至少放得下五個檢查點


def test_research_stops_instead_of_overwriting_when_yesterday_is_unreadable(monkeypatch, tmp_path):
    import argparse
    import cli
    from kosto.bundle import Bundle
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "ART", tmp_path / "artifacts")
    monkeypatch.setenv("GITHUB_REPOSITORY", "someone/kosto-lab")
    monkeypatch.setattr(Bundle, "load", staticmethod(lambda p: None))
    monkeypatch.setattr("kosto.remote.fetch_asset", lambda *a, **k: (_ for _ in ()).throw(_HTTP(502)))
    monkeypatch.setattr("time.sleep", lambda *_: None)
    logs = []
    monkeypatch.setattr(cli, "log", lambda m: logs.append(str(m)))
    with pytest.raises(SystemExit) as e:
        cli.cmd_research(argparse.Namespace(bundle="x", quick=False, horizons="mid", compare=None, publish=None), {"research": {}})
    assert e.value.code == 3 and "讀不到昨天的前瞻紀錄" in logs[-1] and not (tmp_path / "artifacts").exists()


def test_carry_tells_missing_from_unreadable(monkeypatch, tmp_path):
    import json
    from kosto import vault as V
    p = tmp_path / "gapcast.json"
    assert V.carry(p, "gapcast.json") == []
    p.write_text(json.dumps([1]))
    assert V.carry(p, "gapcast.json") == [1]
    q = tmp_path / "none.json"
    assert V.carry(q, "x", fetch=lambda n: (_ for _ in ()).throw(FileNotFoundError(n))) == []
    assert V.carry(q, "x", fetch=lambda n: b"[2]") == [2]
    with pytest.raises(V.Unreadable):
        V.carry(q, "x", fetch=lambda n: (_ for _ in ()).throw(_HTTP(500)), sleep=lambda *_: None)


@pytest.mark.parametrize("have,ok,code,unpacked", [("data-price.tar.gz", 1, 0, True), ("other.tar.gz", 1, 0, False), ("FAIL", 1, 1, False), ("data-price.tar.gz", 0, 1, False)])
def test_workflow_download_step_never_mistakes_a_failure_for_a_first_run(tmp_path, have, ok, code, unpacked):
    """真的執行 pipeline.yml 裡那一段指令，gh 與 python 換成假的。"""
    import os
    import subprocess
    from pathlib import Path
    import yaml
    y = yaml.safe_load((Path(__file__).resolve().parents[1] / ".github" / "workflows" / "pipeline.yml").read_text(encoding="utf-8"))
    run = next(s["run"] for s in y["jobs"]["data"]["steps"] if s.get("name") == "下載既有資料").replace("${{ matrix.group }}", "price")
    b = tmp_path / "bin"
    b.mkdir()
    (b / "gh").write_text(f'#!/bin/bash\nif [ "$2" = view ]; then [ "{have}" = FAIL ] && exit 1; echo "{have}"; else [ {ok} = 1 ] || exit 1; touch "$5"; fi\n')
    (b / "python").write_text('#!/bin/bash\necho "$@" >> ran.txt\n')
    (b / "sleep").write_text("#!/bin/bash\n")
    for f in b.iterdir():
        f.chmod(0o755)
    r = subprocess.run(["bash", "-e", "-c", run], cwd=tmp_path, env={**os.environ, "PATH": f"{b}:/usr/bin:/bin", "DATA_TAG": "data"}, capture_output=True, text=True)
    assert (r.returncode != 0) == bool(code), r.stderr
    assert (tmp_path / "ran.txt").exists() == unpacked
