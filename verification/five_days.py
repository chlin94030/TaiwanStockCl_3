#!/usr/bin/env python3
"""報價驗收：五個完整實際交易日（RC14 第 14 頁）。只用標準函式庫，不匯入 kosto。
    python verification/five_days.py logs/quotes/quotes_2026-12-28.jsonl logs/quotes/quotes_2026-12-29.jsonl …
每一天各跑一次獨立稽核。通過＝至少五個不同的平日、每天紀錄完整、誤亮 0 秒、畫面價格全部對得上，而且每天至少有 1 次可以對照的提示。
模擬紀錄（檔名含 simulated）不計入。少任何一項就列出原因，不用平均值掩蓋單日問題。"""
import gzip
import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from independent_audit import audit  # noqa: E402


def day_of(p):
    m = re.search(r"(20\d\d)-(\d\d)-(\d\d)", Path(p).name)
    return date(*map(int, m.groups())) if m else None


def run(paths, need=5):
    rows, good = [], set()
    for p in sorted(paths, key=str):
        op = gzip.open if str(p).endswith(".gz") else open
        with op(p, "rt", encoding="utf-8") as f:
            a = audit(f)
        d, why = day_of(p), []
        if d is None:
            why.append("檔名沒有日期")
        elif d.weekday() > 4:
            why.append("不是平日")
        if "simulated" in Path(p).name:
            why.append("模擬紀錄")
        if a["verdict"] != "通過":
            why.append(a["verdict"])
        why += a["day_incomplete_why"]
        if not why:
            good.add(d)
        rows.append({"file": Path(p).name, "day": str(d) if d else None, "ok": not why, "why": why, **{k: a[k] for k in ("prompts", "lit_seconds", "false_lit", "price_mismatch_n", "source_failures", "beat_gap_whole_day", "minutes_with_prompt")}})
    return {"pass": len(good) >= need, "good_days": len(good), "need": need, "days": rows}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("請給至少一個紀錄檔")
    r = run(sys.argv[1:])
    print(json.dumps(r, ensure_ascii=False, indent=1))
    sys.exit(0 if r["pass"] else 1)
