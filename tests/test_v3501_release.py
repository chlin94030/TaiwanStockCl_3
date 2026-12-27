"""3.51.0：更新只傳了一半時要說清楚缺什麼、什麼都不動；一個 zip 就能裝好（.github/workflows/install.yml 的指令真的拿出來跑）。
起因：2026-12-25 使用者的 GitHub 流程。3.50.0 的 part1 傳了、part2 還沒傳，data (misc) 說 no attribute 'ETF_KEYS'，finish 說 cannot import name 'states'。"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest
import yaml

import kosto
from kosto import release as R

ROOT = Path(__file__).resolve().parents[1]
FLOW = ROOT / ".github" / "workflows" / "install.yml"


# ------------------------------------------------------------------ 清單
def test_the_manifest_is_for_this_version_and_nothing_is_missing():
    m, st = R.manifest(), R.status()
    assert m["version"] == kosto.__version__ and st["n"] == len(m["files"]) >= 100
    assert not st["missing"] and not st["old"], st                                     # 自己改過的檔（edited）可以，這裡不擋
    for f in ("cli.py", "app.py", "kosto/build.py", "kosto/sources/world.py", "kosto/states.py", "kosto/release.py"):
        assert f in m["files"], f


def test_files_people_edit_themselves_are_not_in_the_manifest():
    fs = set(R.manifest()["files"])
    assert not fs & {"config/signoff.yaml", "config/offsite_backup.jsonl", "config/default.yaml", "status/status.json", "kosto/release.json"}
    assert not [f for f in fs if f.startswith(("docs/", "tests/", "verification/", ".github/", "compare/"))]


def test_the_two_names_that_broke_the_run_are_there():
    from kosto import build, bundle, states                                            # noqa: F401
    from kosto.sources import world
    assert world.ETF_KEYS == ["SOXX", "QQQ"] and "W.ETF_KEYS" in Path(build.__file__).read_text(encoding="utf-8")


# ------------------------------------------------------------------ 只傳了一半
def _mini(tmp: Path, **files) -> Path:
    """最小的 repo：真的 __init__ 與 release.py，加上一份小清單。files＝{檔名: 現在的內容}；新版內容是 'new'、舊版是 'old'。"""
    (tmp / "kosto").mkdir(parents=True)
    for f in ("__init__.py", "release.py"):
        shutil.copy(ROOT / "kosto" / f, tmp / "kosto" / f)
    d = R.digest
    man = {"version": "9.9.9", "files": {f: {"h": d(b"new\n"), "old": [d(b"old\n")]} for f in ("cli.py", "kosto/a.py", "kosto/b.py")}}
    (tmp / "kosto" / "release.json").write_text(json.dumps(man), encoding="utf-8")
    for f, b in files.items():
        (tmp / f.replace("__", "/").replace("_py", ".py")).write_bytes(b)
    return tmp


def _import(root: Path, **env) -> subprocess.CompletedProcess:
    e = {k: v for k, v in os.environ.items() if k not in ("GITHUB_ACTIONS", "KOSTO_ALLOW_MIXED")} | {"PYTHONUTF8": "1"} | env
    return subprocess.run([sys.executable, "-B", "-c", "import kosto; print('跑起來了')"], cwd=root, capture_output=True, text=True, encoding="utf-8", env=e)


def test_status_tells_missing_old_and_self_edited_apart(tmp_path):
    r = _mini(tmp_path, cli_py=b"old\n", kosto__a_py=b"my own change\n")
    st = R.status(r)
    assert (st["old"], st["edited"], st["missing"]) == (["cli.py"], ["kosto/a.py"], ["kosto/b.py"])
    assert not R.complete(st)
    t = R.message(st)
    assert "還有 2 個檔沒有傳到（1 個不見、1 個還是舊版）" in t and "kosto/b.py、cli.py" in t and "kosto/a.py" not in t


def test_windows_line_endings_are_the_same_file(tmp_path):
    r = _mini(tmp_path, cli_py=b"new\r\n", kosto__a_py=b"new\n", kosto__b_py=b"new\r\n")
    assert R.complete(R.status(r)) and not R.status(r)["edited"]


def test_a_half_upload_stops_before_anything_runs(tmp_path):
    r = _mini(tmp_path, cli_py=b"old\n", kosto__a_py=b"new\n", kosto__b_py=b"new\n")
    p = _import(r)
    assert p.returncode == 1 and "跑起來了" not in p.stdout and "只傳了一部分" in p.stderr and "cli.py" in p.stderr and "Traceback" not in p.stderr
    p = _import(r, GITHUB_ACTIONS="true")
    assert p.returncode == 1 and p.stdout.startswith("::error title=更新只傳了一部分::")                 # GitHub 的 Annotations 直接看得到缺哪些檔
    assert _import(r, KOSTO_ALLOW_MIXED="1").returncode == 0


def test_a_complete_or_self_edited_repo_is_never_blocked(tmp_path):
    r = _mini(tmp_path, cli_py=b"new\n", kosto__a_py=b"my own change\n", kosto__b_py=b"new\n")
    assert _import(r).stdout.strip() == "跑起來了"
    (r / "kosto" / "release.json").unlink()                                                          # 沒有清單（自己抽出來用）也不擋
    assert _import(r).returncode == 0
    (r / "kosto" / "release.json").write_text("{broken", encoding="utf-8")
    assert _import(r).returncode == 0


def test_the_app_shows_the_list_instead_of_an_error_page(tmp_path, monkeypatch):
    r, seen = _mini(tmp_path, cli_py=b"old\n"), []

    class Stop(BaseException):
        pass

    class St:
        error = staticmethod(lambda x: seen.append(x))
        code = staticmethod(lambda x, language=None: seen.append(x))

        @staticmethod
        def stop():
            raise Stop
    monkeypatch.setitem(sys.modules, "streamlit", St)
    monkeypatch.setattr(R, "in_streamlit", lambda: True)
    monkeypatch.delenv("KOSTO_ALLOW_MIXED", raising=False)
    with pytest.raises(Stop):
        R.guard(r)
    assert "還有 3 個檔沒有傳到" in seen[0] and "沒傳到的檔" not in seen[0] and seen[1].split("\n") == ["kosto/a.py", "kosto/b.py", "cli.py"]


# ------------------------------------------------------------------ 一個 zip 就裝好
def _git(cwd, *a):
    return subprocess.run(["git", "-c", "core.quotepath=off", *a], cwd=cwd, capture_output=True, text=True, encoding="utf-8", check=True).stdout


@pytest.fixture()
def repo(tmp_path):
    """使用者的 repo（只傳了一半）＋遠端。"""
    if any(not shutil.which(x) for x in ("git", "bash", "unzip")):
        pytest.skip("這台沒有 git、bash 或 unzip")
    far, me = tmp_path / "far.git", tmp_path / "me"
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", str(far)], check=True)
    _mini(me, cli_py=b"old\n", kosto__a_py=b"new\n")
    for f, t in {"status/status.json": "mine", "config/offsite_backup.jsonl": "mine", ".github/workflows/pipeline.yml": "old flow", "更新說明.txt": "舊"}.items():
        (me / f).parent.mkdir(parents=True, exist_ok=True)
        (me / f).write_text(t, encoding="utf-8")
    _git(tmp_path, "init", "-q", "-b", "main", str(me))
    _git(me, "config", "user.name", "u"), _git(me, "config", "user.email", "u@x")
    _git(me, "add", "-A"), _git(me, "commit", "-qm", "half"), _git(me, "remote", "add", "origin", str(far)), _git(me, "push", "-qu", "origin", "main")
    return me


def _zip(p: Path, over: dict | None = None, drop: tuple = ()) -> Path:
    fs = {"cli.py": b"new = 1\n", "kosto/a.py": b"a = 1\n", "kosto/b.py": b"b = 1\n", "kosto/__init__.py": (ROOT / "kosto" / "__init__.py").read_bytes(), "kosto/release.py": (ROOT / "kosto" / "release.py").read_bytes(), "scripts/install.py": (ROOT / "scripts" / "install.py").read_bytes(),
          "status/status.json": b"theirs", "config/offsite_backup.jsonl": b"theirs", ".github/workflows/pipeline.yml": b"new flow", "更新說明.txt": "新".encode()}
    fs["kosto/release.json"] = json.dumps({"version": "9.9.9", "files": {f: {"h": R.digest(fs[f]), "old": [R.digest(b"old\n")]} for f in ("cli.py", "kosto/a.py", "kosto/b.py")}}).encode()
    fs |= over or {}
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for f, b in fs.items():
            if f not in drop:
                z.writestr("kosto-lab/" + f, b)
    return p


def _install(me: Path, upload: bool = True) -> tuple[int, str, str]:
    """把 zip 推上去，再照流程檔的順序執行每一個 run（假的 gh）。回傳（離開碼、輸出、gh 被叫了什麼）。"""
    if upload:
        _git(me, "add", "-A"), _git(me, "commit", "-qm", "上傳 zip"), _git(me, "push", "-q")
    w = yaml.safe_load(FLOW.read_text(encoding="utf-8"))
    box = me.parent / "box"
    shutil.rmtree(box, ignore_errors=True)
    box.mkdir()
    (box / "gh").write_text(f"#!/bin/sh\necho \"$@\" >> '{box}/gh.log'\n", encoding="utf-8")
    (box / "gh").chmod(0o755)
    e = {k: v for k, v in os.environ.items() if k != "KOSTO_ALLOW_MIXED"} | {"PATH": f"{box}:{os.environ['PATH']}", "KOSTO_RETRY_S": "0", "GITHUB_STEP_SUMMARY": str(box / "sum"), "GITHUB_ACTIONS": "true", "PYTHONUTF8": "1"}
    out, rc = "", 0
    for s in w["jobs"]["install"]["steps"]:
        if "run" not in s:
            continue
        p = subprocess.run(["bash", "-e", "-c", s["run"].replace("${{ github.ref_name }}", "main").replace("/tmp/kosto_install.py", str(box / "install.py"))], cwd=me, capture_output=True, text=True, encoding="utf-8", env=e)
        out, rc = out + p.stdout + p.stderr, p.returncode
        if rc:
            break
    return rc, out, (box / "gh.log").read_text(encoding="utf-8") if (box / "gh.log").is_file() else ""


def test_one_zip_replaces_everything_in_one_commit(repo):
    n = int(_git(repo, "rev-list", "--count", "HEAD"))
    _zip(repo / "kosto_update_v9.9.9_all.zip")
    rc, out, gh = _install(repo)
    assert rc == 0, out
    far = repo.parent / "check"
    _git(repo.parent, "clone", "-q", str(repo.parent / "far.git"), str(far))
    assert R.complete(R.status(far)) and int(_git(far, "rev-list", "--count", "HEAD")) == n + 2                 # 使用者傳 zip 一次、安裝一次，中間沒有半套狀態
    assert _git(far, "log", "-1", "--format=%s").strip() == f"安裝 KOSTO {kosto.__version__}" and not list(far.rglob("kosto_update_*.zip")) and not list(far.rglob("__pycache__"))
    assert (far / "更新說明.txt").read_text(encoding="utf-8") == "新" and (far / "kosto" / "b.py").read_bytes() == b"b = 1\n"
    assert (far / "status/status.json").read_text() == "mine" == (far / "config/offsite_backup.jsonl").read_text()                   # 使用者自己的檔不蓋掉
    assert (far / ".github/workflows/pipeline.yml").read_text() == "old flow" and "- `.github/workflows/pipeline.yml` ← `pipeline_workflow_COPY.txt`" in (repo.parent / "box" / "sum").read_text(encoding="utf-8")   # 流程檔不能自動改，要提醒
    assert gh.split() == ["workflow", "run", "pipeline.yml", "--ref", "main", "-f", "mode=auto"]


@pytest.mark.parametrize("over,drop,say", [
    ({"../evil.py": b"x"}, (), "不該出現的路徑"),
    ({".git/hooks/pre-push": b"x"}, (), "不該出現的路徑"),
    ({}, ("kosto/release.json",), "不是一次更新包"),
    ({}, ("scripts/install.py",), "分成 part1、part2 的那種要解開後自己上傳"),
    ({"kosto/a.py": b"def x(:\n"}, (), "SyntaxError"),
    ({}, ("cli.py",), "只傳了一部分"),
])
def test_a_wrong_zip_changes_nothing(repo, over, drop, say):
    _zip(repo / "kosto_update_v9.9.9_all.zip", over, drop)
    rc, out, gh = _install(repo)
    assert rc != 0 and say in out and not gh
    assert _git(repo.parent / "far.git", "log", "-1", "--format=%s", "main").strip() == "上傳 zip" and not (repo.parent / "evil.py").exists()


def test_a_broken_or_absent_zip_explains_itself(repo):
    rc, out, _ = _install(repo, upload=False)
    assert rc != 0 and "找不到 kosto_update_" in out
    (repo / "kosto_update_v9.9.9_all.zip").write_bytes(b"PK not a zip")
    rc, out, _ = _install(repo)
    assert rc != 0 and "壞了" in out and "Traceback" not in out


def test_installing_the_same_version_again_only_removes_the_zip(repo):
    _zip(repo / "kosto_update_v9.9.9_all.zip")
    assert _install(repo)[0] == 0
    _git(repo, "pull", "-q", "--rebase")
    _zip(repo / "kosto_update_v9.9.9_all.zip")
    rc, out, gh = _install(repo)
    assert rc == 0 and "放好 0 個檔" in out and gh and not list(repo.glob("*.zip"))


def test_files_are_kept_even_when_the_daily_run_cannot_be_started(repo):
    _zip(repo / "kosto_update_v9.9.9_all.zip")
    _git(repo, "add", "-A"), _git(repo, "commit", "-qm", "上傳 zip"), _git(repo, "push", "-q")
    box = repo.parent / "nogh"
    box.mkdir()
    (box / "gh").write_text("#!/bin/sh\necho 'HTTP 403' >&2; exit 1\n"), (box / "gh").chmod(0o755)
    p = subprocess.run([sys.executable, "-B", str(ROOT / "scripts" / "install.py"), "kosto_update_v9.9.9_all.zip", "main"], cwd=repo, capture_output=True, text=True, encoding="utf-8",
                       env={k: v for k, v in os.environ.items() if k != "GITHUB_STEP_SUMMARY"} | {"PATH": f"{box}:{os.environ['PATH']}", "PYTHONUTF8": "1", "KOSTO_RETRY_S": "0"})
    assert p.returncode == 0 and "::warning" in p.stdout and "手動按 Run workflow" in p.stdout
    assert _git(repo.parent / "far.git", "log", "-1", "--format=%s", "main").startswith("安裝 KOSTO")


def test_the_newest_zip_wins_and_a_moved_remote_is_fine(repo):
    _zip(repo / "kosto_update_v9.9.10_all.zip", {"更新說明.txt": "十".encode()})
    _zip(repo / "kosto_update_v9.9.9_all.zip", {"更新說明.txt": "九".encode()})
    _git(repo, "add", "-A"), _git(repo, "commit", "-qm", "上傳 zip"), _git(repo, "push", "-q")
    other = repo.parent / "bot"
    _git(repo.parent, "clone", "-q", str(repo.parent / "far.git"), str(other))
    (other / "status/status.json").write_text("newer")
    _git(other, "config", "user.name", "b"), _git(other, "config", "user.email", "b@x"), _git(other, "commit", "-qam", "自動更新狀態"), _git(other, "push", "-q")
    rc, out, gh = _install(repo, upload=False)
    assert rc == 0 and gh, out
    far = repo.parent / "check"
    _git(repo.parent, "clone", "-q", str(repo.parent / "far.git"), str(far))
    assert (far / "更新說明.txt").read_text(encoding="utf-8") == "十" and (far / "status/status.json").read_text() == "newer" and not list(far.rglob("kosto_update_*.zip"))


def test_the_pasted_copy_is_the_same_workflow():
    assert (ROOT / "install_workflow_COPY.txt").read_bytes() == FLOW.read_bytes()
    w = yaml.safe_load(FLOW.read_text(encoding="utf-8"))
    on = w.get("on") or w.get(True)
    assert w["permissions"] == {"contents": "write", "actions": "write"} and "kosto_update_*.zip" in on["push"]["paths"] and "workflow_dispatch" in on
    assert "secrets." not in FLOW.read_text(encoding="utf-8") and len(FLOW.read_text(encoding="utf-8").splitlines()) <= 32                 # 要手動貼一次，越短越好


# ------------------------------------------------------------------ 系統狀態頁
def test_old_or_missing_workflow_files_are_named_with_the_file_to_paste(tmp_path):
    assert R.stale_flows() == []                                                                    # 這個 repo 的流程檔和四份 COPY 一致
    w = tmp_path / ".github" / "workflows"
    w.mkdir(parents=True)
    (w / "pipeline.yml").write_text("on: push\n\njobs: {}\n"), (tmp_path / "pipeline_workflow_COPY.txt").write_text("on: push\r\njobs: {}")
    (w / "morning.yml").write_text("old"), (tmp_path / "morning_workflow_COPY.txt").write_text("new")
    (tmp_path / "install_workflow_COPY.txt").write_text("x"), (tmp_path / "us_audit_workflow_COPY.txt").write_text("選用，沒有裝不算舊")
    assert R.stale_flows(tmp_path) == [("install.yml", "install_workflow_COPY.txt"), ("morning.yml", "morning_workflow_COPY.txt")]


def test_the_status_page_says_whether_the_program_is_complete():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'safe_block("程式版本", version_section)' in app.split("def page_health")[1].split("\ndef ")[0]
    s = app.split("def version_section")[1].split("\ndef ")[0]
    assert "RL.status()" in s and "RL.stale_flows()" in s and "你自己改過" in s
