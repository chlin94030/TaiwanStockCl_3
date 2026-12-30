"""把一個 kosto_update_….zip 裝進 repo（v3.51.0）。由 .github/workflows/install.yml 從 zip 裡拿出來執行：
    python3 install.py <zip> <分支>
順序：核對 zip → 在工作區放好全部檔案 → 用新的清單確認到齊 → 一個 commit 存回 → 啟動每日研究。任何一步不對就停，repo 不會被改動。
只用標準函式庫。不會蓋掉使用者自己會改的檔（KEEP）。GitHub 不准流程改 .github/workflows，所以那幾個檔只提醒、不動。"""
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PRE = "kosto-lab/"
KEEP = ("status/", "compare/", "config/signoff.yaml", "config/offsite_backup.jsonl")


def stop(msg: str):
    print(f"::error title=更新沒有安裝，repo 沒有被改動::{msg}", flush=True)
    sys.exit(1)


def git(*a, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *a], capture_output=True, text=True, encoding="utf-8", check=check)


def read(zp: Path, root: Path) -> dict[str, bytes]:
    with zipfile.ZipFile(zp) as z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        fs = {n[len(PRE):]: z.read(n) for n in names if n.startswith(PRE)}
    if len(fs) != len(names) or any(root not in (root / f).resolve().parents or f.startswith(".git/") for f in fs):
        stop(f"{zp.name} 裡有不該出現的路徑")
    if "kosto/release.json" not in fs:
        stop(f"{zp.name} 不是一次更新包")
    return fs


def place(fs: dict[str, bytes], root: Path) -> tuple[list, list]:
    """放好檔案。回傳（改了哪些、要使用者自己貼的流程檔）。"""
    same = lambda f, b: (root / f).is_file() and (root / f).read_bytes() == b                              # noqa: E731
    flow = sorted(f for f, b in fs.items() if f.startswith(".github/") and not ((root / f).is_file() and (root / f).read_bytes().split() == b.split()))
    put = {f: b for f, b in fs.items() if not f.startswith(".github/") and not (f.startswith(KEEP) and (root / f).is_file()) and not same(f, b)}
    for f, b in put.items():
        if f.endswith(".py"):
            compile(b, f, "exec")
    for f, b in put.items():
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_bytes(b)
    return sorted(put), flow


def main(zp: str, branch: str) -> None:
    root = Path.cwd().resolve()
    done, flow = place(read(Path(zp), root), root)
    r = subprocess.run([sys.executable, "-B", "-c", "import kosto; print(kosto.__version__)"], capture_output=True, text=True, encoding="utf-8", cwd=root)
    if r.returncode:
        stop((r.stderr or r.stdout).strip()[-600:])
    ver = r.stdout.split()[-1]
    for p in root.rglob("kosto_update_*.zip"):
        p.unlink()
    git("config", "user.name", "kosto-bot")
    git("config", "user.email", "41898282+github-actions[bot]@users.noreply.github.com")
    git("add", "-A")
    if git("diff", "--cached", "--quiet", check=False).returncode:
        git("commit", "-q", "-m", f"安裝 KOSTO {ver}")
        for i in range(5):
            if git("pull", "-q", "--rebase", check=False).returncode == 0 and git("push", "-q", check=False).returncode == 0:
                break
            time.sleep(float(os.environ.get("KOSTO_RETRY_S", 5)) * (i + 1))
        else:
            stop("推送五次都沒有成功。到這次執行的頁面按 Re-run jobs 再試一次")
    text = [f"## 已安裝 KOSTO {ver}", "", f"放好 {len(done)} 個檔，zip 已刪除。每日研究已經開始；它跑完以後，到 Streamlit 按一次 Reboot。", ""]
    if flow:
        text += ["GitHub 不准流程改自己的流程檔，下面這些要自己貼（autopilot.yml 沒貼就不會自動驗效；其他的沒貼也能跑，只是少一層保護）。還沒有的檔用 Add file → Create new file 建立：", "", *[f"- `{f}` ← `{Path(f).stem}_workflow_COPY.txt`" for f in flow], ""]
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as h:
            h.write("\n".join(text) + "\n")
    print("\n".join(text), flush=True)
    g = subprocess.run(["gh", "workflow", "run", "pipeline.yml", "--ref", branch, "-f", "mode=auto"], capture_output=True, text=True, encoding="utf-8")
    if g.returncode:
        print(f"::warning title=檔案已經裝好，但每日研究沒有自動開始::{(g.stderr or g.stdout).strip()[-300:]}。請到 Actions 手動按 Run workflow", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "main")
