"""v3.49.6 外部時間戳（RFC 3161）：把每日封存的根雜湊交給第三方時間戳機構，事後任何人都能驗證「這份內容在那個時間點之前就存在」。

為什麼需要：雜湊鏈只能證明「中間沒被改」，不能證明「整條鏈不是事後重做的」。同一個人握有全部檔案時，自己的時間戳不算數。
預設關閉、不會送出任何請求；要使用者自己設 KOSTO_TSA_URL（自選時間戳機構）才會送，送出的只有 32 位元組雜湊，不含任何內容。
查詢與驗證都用系統的 openssl。tests/test_v3496.py 用本機自建的時間戳機構跑過完整流程（申請、簽發、驗證、竄改後驗證失敗）。
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path


def root(asof: str, parts: dict) -> dict:
    """當日根雜湊。parts：{名稱: 雜湊}，例如封存鏈最後一筆、決策檔、研究登錄表、資料包、程式清單。"""
    body = {"schema": "kosto-root-1", "asof": str(asof), "parts": {k: str(v) for k, v in sorted(parts.items()) if v}}
    raw = json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    return {**body, "root": hashlib.sha256(raw).hexdigest()}


def _run(args, **kw):
    return subprocess.run(["openssl", *args], capture_output=True, timeout=60, **kw)


def query(digest_hex: str, out: Path) -> Path:
    r = _run(["ts", "-query", "-digest", digest_hex, "-sha256", "-cert", "-out", str(out)])
    if r.returncode:
        raise RuntimeError(r.stderr.decode()[:300])
    return out


def verify(digest_hex: str, tsr: Path, ca: Path, chain: Path | None = None) -> bool:
    a = ["ts", "-verify", "-digest", digest_hex, "-in", str(tsr), "-CAfile", str(ca)]
    if chain:
        a += ["-untrusted", str(chain)]
    return _run(a).returncode == 0


def when(tsr: Path) -> str:
    t = _run(["ts", "-reply", "-in", str(tsr), "-text"]).stdout.decode(errors="replace")
    return next((x.split(":", 1)[1].strip() for x in t.splitlines() if x.startswith("Time stamp:")), "")


def stamp(rt: dict, folder, url: str | None = None, session=None) -> dict:
    """沒有設定時間戳機構 → 只寫根雜湊檔，狀態「未錨定」，不連線。"""
    d = Path(folder)
    d.mkdir(parents=True, exist_ok=True)
    (d / f"root_{rt['asof']}.json").write_text(json.dumps(rt, ensure_ascii=False, indent=1), encoding="utf-8")
    url = url or os.environ.get("KOSTO_TSA_URL") or ""
    if not url:
        return {"state": "未錨定", "root": rt["root"], "why": "沒有設定 KOSTO_TSA_URL"}
    if not shutil.which("openssl"):
        return {"state": "未錨定", "root": rt["root"], "why": "這台機器沒有 openssl"}
    import requests
    q = query(rt["root"], d / f"root_{rt['asof']}.tsq")
    try:
        r = (session or requests).post(url, data=q.read_bytes(), headers={"Content-Type": "application/timestamp-query"}, timeout=20)
        r.raise_for_status()
    except requests.RequestException as e:
        return {"state": "失敗", "root": rt["root"], "why": f"{type(e).__name__}"}
    p = d / f"root_{rt['asof']}.tsr"
    p.write_bytes(r.content)
    return {"state": "已錨定", "root": rt["root"], "at": when(p), "file": p.name}
