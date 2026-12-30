"""v3.49.9 升級與故障演練：新程式遇到舊版研究結果、缺一塊、檔案壞掉、沒有結果時，每一頁都要打得開，不能整頁紅字，也不能把缺的東西顯示成 0 或「沒有風險」。
    python verification/upgrade_drill.py --old <舊版 artifacts 資料夾> [--pages home,validate,…] [--only 情境]
全部在暫存資料夾進行（程式用連結、artifacts 用副本），不連外部行情、不改使用者資料。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["home", "daily", "picks", "stock", "score", "etf", "validate", "history", "autopilot", "arena", "alloc", "rebound", "live", "market", "chain", "world", "us", "insight", "screens", "flash", "lab", "health", "guide", "sync"]
NEW_KEYS = ("influence", "evidence", "evidence2", "verdicts", "lines", "b1b", "b1c", "books", "openday", "forward", "horizon_eval", "loop", "watch", "auto", "crowd", "live_eval")
BAD = ("這一頁有一部分暫時無法顯示", "」暫時無法顯示")


def prepare(kind: str, old: Path | None) -> Path:
    d = Path(tempfile.mkdtemp(prefix="kosto_drill_"))
    for p in ROOT.iterdir():
        if p.name not in ("artifacts", ".git", "__pycache__") and not p.name.startswith("_at_"):
            os.symlink(p, d / p.name)
    a = d / "artifacts"
    a.mkdir()
    src = old if kind == "舊版結果" else ROOT / "artifacts"
    shutil.copy(src / "bundle.npz", a / "bundle.npz")
    r = a / "results.pkl"
    if kind == "沒有結果":
        return d
    if kind == "結果檔壞掉":
        r.write_bytes((src / "results.pkl").read_bytes()[:50000])
        return d
    shutil.copy(src / "results.pkl", r)
    if kind == "資料包壞掉":
        (a / "bundle.npz").write_bytes((src / "bundle.npz").read_bytes()[:200000])
        return d
    if kind == "缺新欄位":
        x = pickle.loads(r.read_bytes())
        x["res"] = {k: v for k, v in x["res"].items() if k not in NEW_KEYS}
        r.write_bytes(pickle.dumps(x))
    if kind == "資料包沒有新陣列":
        import numpy as np
        z = np.load(a / "bundle.npz", allow_pickle=True)
        keep = {k: z[k] for k in z.files if not k.startswith(("B1B", "B1C", "X1_", "X_", "ETFD_"))}
        np.savez(a / "bundle.npz", **keep)
    return d


MUST = {"結果檔壞掉": "結果檔讀不出來", "資料包壞掉": "研究資料檔讀不出來"}                             # 壞掉的時候畫面一定要說明


def worker(root: str, pages: list[str], kind: str = "") -> list[dict]:
    import socket
    real = socket.getaddrinfo

    def local_only(host, *a, **k):                                          # 演練不連外：任何外部主機都當成斷線
        if str(host) not in ("127.0.0.1", "localhost", "::1"):
            raise socket.gaierror("演練中不連外")
        return real(host, *a, **k)
    socket.getaddrinfo = local_only
    for k in [k for k in os.environ if k.lower() in ("http_proxy", "https_proxy", "all_proxy")]:
        os.environ.pop(k)
    os.chdir(root)
    sys.path.insert(0, root)
    sys.path.insert(0, str(ROOT / "verification"))
    for k in ("KOSTO_MIS_HOST", "KOSTO_YAHOO_HOST", "KOSTO_TAIFEX_HOST", "KOSTO_TWSE_HOST"):
        os.environ[k] = "http://127.0.0.1:9/"
    from apptest_348 import text_of
    from streamlit.testing.v1 import AppTest
    src = Path("app.py").read_text(encoding="utf-8")
    out = []
    for u in pages:
        s = src if u == "home" else src.replace('url_path="home", default=True', 'url_path="home"').replace(f'url_path="{u}")', f'url_path="{u}", default=True)')
        if u != "home" and s == src:
            out.append({"page": u, "ok": False, "why": "找不到這一頁"})
            continue
        p = Path(root) / f"_at_{u}.py"
        p.write_text(s, encoding="utf-8")
        t0 = time.time()
        at = AppTest.from_file(str(p), default_timeout=900)
        at.run()
        t = text_of(at) + "\n" + "\n".join(str(x.value) for g in (at.info, at.warning, at.error, at.caption) for x in g)
        why = [x.message[:300] for x in at.exception] + [t[max(0, t.find(b) - 60): t.find(b) + 120] for b in BAD if b in t] + ([x.value[:600] for x in at.code if "Error" in str(x.value)] if any(b in t for b in BAD) else [])
        if kind in MUST and MUST[kind] not in t:
            why.append("沒有告訴使用者檔案壞了")
        out.append({"page": u, "ok": not why, "why": why, "chars": len(t), "sec": round(time.time() - t0, 1)})
        print(json.dumps(out[-1], ensure_ascii=False), flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old")
    ap.add_argument("--pages", default=",".join(PAGES))
    ap.add_argument("--only")
    ap.add_argument("--worker")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.worker:
        worker(a.worker, a.pages.split(","), a.only or "")
        return 0
    kinds = [k for k in ("舊版結果", "缺新欄位", "資料包沒有新陣列", "沒有結果", "結果檔壞掉", "資料包壞掉") if (not a.only or k == a.only) and (k != "舊版結果" or a.old)]
    res, bad = {}, 0
    for k in kinds:
        d = prepare(k, Path(a.old) if a.old else None)
        rows, err = [], d / "stderr.txt"
        with err.open("w") as eh:
            q = subprocess.Popen([sys.executable, __file__, "--worker", str(d), "--pages", a.pages, "--only", k], stdout=subprocess.PIPE, stderr=eh, text=True, env={**os.environ, "PYTHONPATH": str(d)})
            for x in q.stdout:
                if x.startswith("{"):
                    rows.append(json.loads(x))
                    print("  ", k, rows[-1]["page"], "正常" if rows[-1]["ok"] else "有問題", rows[-1].get("sec"), flush=True)
            q.wait()
        if len(rows) != len(a.pages.split(",")):
            rows.append({"page": "（中斷）", "ok": False, "why": err.read_text()[-1500:]})
        res[k] = rows
        n = sum(not r["ok"] for r in rows)
        bad += n
        print(k, f"{len(rows) - n}／{len(rows)} 頁正常", flush=True)
        for r in rows:
            if not r["ok"]:
                print("   ", r["page"], r["why"], flush=True)
        shutil.rmtree(d, ignore_errors=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
