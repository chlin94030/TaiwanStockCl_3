"""3.47 P0-02 資料可用性實測（需在「有授權、可連外」的電腦執行；雲端沙盒不能代替）。

    python verification/live_probe.py               # 預設每類 3 檔
    python verification/live_probe.py --out private/probe.json

對 TW、US、TW_ETF、US_ETF 各抓至少三檔同類日線，核對：最新收盤日＝交易所應到日、近 121 個交易日有沒有缺日、
原始價與還原價的比值跳動（除權息、分割）、成交額、幣別與商品類型（由 fetch_watch 檢查）。
輸出只有公開代碼、日期、筆數與檢查結果，不含任何帳戶、持股或個人資料（去識別）。
任何一檔失敗都列出原因，不會替換既有資料，也不寫入日誌。
"""
from __future__ import annotations

import argparse
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from kosto.daily_data import csv_feed, fetch_watch          # noqa: E402
from kosto.sessions import clock, trading                    # noqa: E402

PROBE = {"TW": "2330 2317 2454", "US": "AAPL MSFT NVDA", "TW_ETF": "0050 006208 00692", "US_ETF": "SPY VOO IVV"}


def check(scope: str, codes: str, now=None, fetch=fetch_watch) -> dict:
    m = scope.split("_")[0]
    out = {"scope": scope, "codes": codes.split(), "expected": clock(m, now)["asof"], "ok": False, "items": {}, "issues": []}
    try:
        blob, bad = fetch(scope, codes)
    except Exception as e:  # noqa: BLE001
        out["issues"].append(f"取得失敗：{type(e).__name__}: {str(e)[:120]}")
        return out
    out["failed"] = list(bad)
    if bad:
        out["issues"].append("部分代碼失敗（整批不得替換原資料）：" + "、".join(bad))
    try:
        f = csv_feed(io.BytesIO(blob), scope, origin="實測")
    except Exception as e:  # noqa: BLE001
        out["issues"].append(f"格式檢查失敗：{e}")
        return out
    for t in f.c.columns:
        raw, adj, amt = f.raw[t].dropna(), f.c[t].dropna(), f.amount[t]
        idx = raw.index
        last = str(idx[-1].date()) if len(idx) else None
        tail = idx[-121:]
        cal = pd.bdate_range(tail[0], tail[-1]) if len(tail) else pd.DatetimeIndex([])
        missing = [str(d.date()) for d in cal if trading(m, d) and d not in idx] if len(tail) else []
        ratio = (adj / raw).dropna()
        jumps = ratio.pct_change().abs()
        actions = [str(d.date()) for d, v in jumps.items() if np.isfinite(v) and v > 0.002]
        out["items"][t] = {"rows": int(len(idx)), "first": str(idx[0].date()) if len(idx) else None, "last": last,
                           "fresh": last == out["expected"], "missing_121": missing[:10], "n_missing_121": len(missing),
                           "adj_changes": actions[-10:], "zero_amount_last": bool(not (amt.iloc[-1] > 0)) if len(amt) else True}
        if last != out["expected"]:
            out["issues"].append(f"{t} 最新收盤 {last} ≠ 應到 {out['expected']}")
        if missing:
            out["issues"].append(f"{t} 近 121 交易日缺 {len(missing)} 日")
    out["ok"] = not out["issues"] and len(out["items"]) >= 3
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    rep = {"tool": "kosto-live-probe-3.47", "run_at": pd.Timestamp.now(tz="Asia/Taipei").isoformat(timespec="seconds"),
           "results": [check(s, c) for s, c in PROBE.items()]}
    txt = json.dumps(rep, ensure_ascii=False, indent=1)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(txt, encoding="utf-8")
    print(txt)
    return 0 if all(r["ok"] for r in rep["results"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
