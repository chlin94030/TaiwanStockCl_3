"""v3.49.6 報價原始紀錄（本機、預設關閉、只增不改）：供獨立稽核程式重算誤亮，不是給 App 自己打分數。

每行一筆 JSON，帶前一行雜湊（刪改任一行，後面全部對不上）：
  plan    開盤前預定服務清單（封存時刻、是否在 09:00 前）
  raw     來源回應原文（twse／fugle；不含金鑰、Cookie、網址參數）
  screen  畫面實際亮起的提示：代號、狀態、價格、可亮秒數 ttl、判斷依據
  beat    程序心跳（每分鐘一次）
  fail    來源錯誤或退避
啟用：環境變數或 Secrets 設 KOSTO_MONITOR=1。檔案在 logs/quotes/，不上傳、不進版本控制。
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 400_000_000


def enabled() -> bool:
    return str(os.environ.get("KOSTO_MONITOR") or "").strip().lower() in ("1", "true", "on", "yes")


class RawLog:
    def __init__(self, root: str | Path | None = None, clock=time.time, mono=time.monotonic, max_bytes: int = MAX_BYTES):
        self.root = Path(root) if root else ROOT / "logs" / "quotes"
        self.clock, self.mono, self.max_bytes = clock, mono, max_bytes
        self.lock = threading.Lock()
        self._day, self._h, self._n, self._size, self.full = "", "", 0, 0, False

    def path(self, day: str) -> Path:
        return self.root / f"quotes_{day}.jsonl"

    def _open_day(self, day: str):
        self.root.mkdir(parents=True, exist_ok=True)
        p = self.path(day)
        self._day, self._h, self._n, self._size, self.full = day, "", 0, 0, False
        if p.exists():                                              # 重啟後接續雜湊鏈
            with open(p, encoding="utf-8") as f:
                for line in f:
                    self._n += 1
                    last = line
            self._size = p.stat().st_size
            if self._n:
                self._h = json.loads(last)["h"]

    def write(self, kind: str, **data) -> str:
        w = float(self.clock())
        day = str(pd.Timestamp(w, unit="s", tz="UTC").tz_convert("Asia/Taipei").date())
        with self.lock:
            if day != self._day:
                self._open_day(day)
            if self.full:
                return self._h
            e = {"i": self._n, "kind": kind, "wall": round(w, 3), "mono": round(float(self.mono()), 3), **data}
            if self._size > self.max_bytes:
                e, self.full = {"i": self._n, "kind": "full", "wall": round(w, 3), "why": "超過單日上限，之後不再記錄"}, True
            body = json.dumps(e, ensure_ascii=False, sort_keys=True, default=str)
            h = hashlib.sha256((self._h + body).encode()).hexdigest()
            line = json.dumps({**e, "h": h}, ensure_ascii=False, sort_keys=True, default=str) + "\n"
            with open(self.path(day), "a", encoding="utf-8") as f:
                f.write(line)
            self._h, self._n, self._size = h, self._n + 1, self._size + len(line.encode())
            return h

    def raw(self, src: str, path: str, status: int, body: str):
        self.write("raw", src=src, path=path, status=int(status or 0), body=str(body))
