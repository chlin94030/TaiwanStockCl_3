"""產生 kosto/release.json：這一版每個執行檔的雜湊，以及以前各版的雜湊（kosto/release.py 用來判斷更新有沒有傳完整）。
開發用，要有 git 與版本標籤：python scripts/make_release.py v3.49.3
只收「從基準版以來改過、而且執行時用得到」的檔；使用者自己會改的（簽核、異地備份紀錄、設定檔）不收，免得誤擋。"""
import importlib.util
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("kosto_release", ROOT / "kosto" / "release.py")   # 直接載入單檔，不經過 kosto/__init__（清單過時的時候會被自己擋住）
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

RUN = re.compile(r"^(app|cli|daily|autopilot)\.py$|^kosto/.+\.(py|json|csv|txt)$|^scripts/fresh_check\.py$|^config/(research_registry|history_variants|contract_release)\.jsonl$|^config/sources\.json$|^config/daily/closures\.json$")
SKIP = {"kosto/release.json"}


def git(*a, text=True):
    return subprocess.run(["git", "-c", "core.quotepath=off", *a], cwd=ROOT, capture_output=True, check=True, text=text).stdout


def main(base: str) -> None:
    ver = re.search(r'__version__ = "([^"]+)"', (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8"))[1]
    tags = [t for t in git("tag").split() if re.fullmatch(r"v3\.\d+\.\d+", t) and t != f"v{ver}"]
    old = {t: {ln.split("\t")[1]: ln.split()[2] for ln in git("ls-tree", "-r", t).splitlines()} for t in tags}
    files, blob = {}, {}
    for f in sorted(x for x in git("ls-files").splitlines() if RUN.search(x) and x not in SKIP):
        h, seen = R.digest((ROOT / f).read_bytes()), []
        for t in tags:
            b = old[t].get(f)
            if b and b not in blob:
                blob[b] = R.digest(git("cat-file", "blob", b, text=False))
            if b and blob[b] != h and blob[b] not in seen:
                seen.append(blob[b])
        if f not in old[base] or blob[old[base][f]] != h:
            files[f] = {"h": h, **({"old": seen} if seen else {})}
    out = {"version": ver, "base": base, "files": files}
    (ROOT / "kosto" / R.NAME).write_text(json.dumps(out, ensure_ascii=False, indent=0, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"{ver}：{len(files)} 個執行檔，{sum(len(x.get('old', ())) for x in files.values())} 個舊版雜湊")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v3.49.3")
