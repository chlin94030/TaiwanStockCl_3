"""更新有沒有傳完整（v3.51.0）。只用標準函式庫；任何事情開始以前先檢查。

為什麼要有這一支：更新包常常要分幾次上傳。只傳了一半，新的模組會配到舊的模組，GitHub 流程和 App 都丟出看不懂的錯。
2026-12-25 實際發生：3.50.0 的 part1 傳了、part2 還沒傳就開始跑，data (misc) 說「has no attribute 'ETF_KEYS'」，finish 說「cannot import name 'states'」。
這裡先把每個執行檔和這一版的清單（release.json）比對，直接說缺哪幾個檔，而且在動到任何資料以前就停。

判斷規則：
  沒傳到　檔案不見，或內容正好是以前某一版 → 停下來
  改過的　內容不是任何一版 → 那是你自己改的，照常執行，只記下檔名
要暫時略過（例如自己在測半套狀態）：環境變數 KOSTO_ALLOW_MIXED=1。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "release.json"


def digest(b: bytes) -> str:
    """換行一律當成 LF，Windows 存過的檔不會被誤認成別的內容。"""
    return hashlib.sha256(b.replace(b"\r\n", b"\n")).hexdigest()[:12]


def manifest(root: Path | None = None) -> dict:
    p = (root or ROOT) / "kosto" / NAME
    try:
        m = json.loads(p.read_text(encoding="utf-8"))
        return m if isinstance(m.get("files"), dict) else {}
    except (OSError, ValueError, AttributeError):
        return {}


def status(root: Path | None = None) -> dict:
    """{version, n, missing, old, edited}：缺檔、還是舊版的檔、自己改過的檔。沒有清單就回空的（不擋）。"""
    r = root or ROOT
    m = manifest(r)
    out = {"version": m.get("version", ""), "n": len(m.get("files") or {}), "missing": [], "old": [], "edited": []}
    for f, x in (m.get("files") or {}).items():
        try:
            h = digest((r / f).read_bytes())
        except OSError:
            out["missing"].append(f)
            continue
        if h != x["h"]:
            out["old" if h in x.get("old", ()) else "edited"].append(f)
    return out


def complete(st: dict) -> bool:
    return not (st["missing"] or st["old"])


def message(st: dict, show: int = 8) -> str:
    """給人看的一段話：先說怎麼辦，再列檔名（show＝0 就不列）。"""
    bad = st["missing"] + st["old"]
    names = "沒傳到的檔：" + "、".join(bad[:show]) + (f"……等 {len(bad)} 個" if len(bad) > show else "") if show else ""
    return (f"KOSTO {st['version']} 只傳了一部分，還有 {len(bad)} 個檔沒有傳到（{len(st['missing'])} 個不見、{len(st['old'])} 個還是舊版）。"
            f"請把更新包再上傳一次，蓋過舊檔。資料和之前的名單都還在，沒有被改動。{names}")


def stale_flows(root: Path | None = None) -> list[tuple[str, str]]:
    """GitHub 的流程檔是不是舊的：.github 是隱藏資料夾，網頁上傳常常漏掉。和根目錄的 *_workflow_COPY.txt 比（不管空白），回傳 [(流程檔, 要貼的檔)]。"""
    r, out = root or ROOT, []
    for c in sorted(r.glob("*_workflow_COPY.txt")):
        f = r / ".github" / "workflows" / f"{c.name.removesuffix('_workflow_COPY.txt')}.yml"
        if not f.is_file():
            if c.name.startswith(("pipeline", "morning", "us_workflow", "install", "autopilot")):
                out.append((f.name, c.name))
        elif f.read_bytes().split() != c.read_bytes().split():
            out.append((f.name, c.name))
    return out


def in_streamlit() -> bool:
    if "streamlit" not in sys.modules:
        return False
    try:
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_script_run_ctx(suppress_warning=True) is not None
    except Exception:  # noqa: BLE001
        return False


def guard(root: Path | None = None) -> dict:
    """沒傳完就停：App 顯示一段說明，GitHub 流程印出錯誤註解並結束。傳完了回傳狀態。"""
    if os.environ.get("KOSTO_ALLOW_MIXED") == "1":
        return {}
    st = status(root)
    if complete(st):
        return st
    msg = message(st)
    if in_streamlit():
        import streamlit as s
        s.error(message(st, 0))
        s.code("\n".join(st["missing"] + st["old"]), language=None)
        s.stop()
    if os.environ.get("GITHUB_ACTIONS") == "true":
        print(f"::error title=更新只傳了一部分::{msg}", flush=True)
    raise SystemExit("⛔ " + msg)
