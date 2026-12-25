"""v3.49.6 原名單重播（B0-R）：把封存過的名單用同一套交易帳重算，並用同一個引擎跑含息 0050 對照。

    python scripts/replay_list.py --bundle artifacts/bundle.npz --results artifacts/results.pkl --h mid --capital 1000000 --out replay_out

* 這不是 B1b。B1b 要連資料時點、歷年股票池與產業一起重建；這裡只是舊名單換新帳本（RC13 第 9 頁的區分）。
* 只用封存名單（--all 才含未封存；未封存的只能標為重播）。排程固定：第一個封存日起，每 5 個交易日換一批。
* 只用研究資料包近 500 日的真實開高低收；公司行動沒有類別的列為「未解」。不接券商、不下單。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv=None) -> dict:
    import numpy as np
    import pandas as pd

    from kosto import replay as RP
    from kosto.books import Fees
    from kosto.bundle import Bundle
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default="artifacts/bundle.npz")
    ap.add_argument("--results", default="artifacts/results.pkl")
    ap.add_argument("--h", default="mid")
    ap.add_argument("--step", type=int, default=5)
    ap.add_argument("--capital", type=float, default=1_000_000.0)
    ap.add_argument("--min-fee", type=int, default=20)
    ap.add_argument("--min-fee-odd", type=int, default=None)
    ap.add_argument("--discount", type=float, default=0.6)
    ap.add_argument("--idle", choices=["0050", "cash"], default="0050")
    ap.add_argument("--all", action="store_true", help="含未封存的名單（只能當重播）")
    ap.add_argument("--out", default="replay_out")
    a = ap.parse_args(argv)
    B = Bundle.load(a.bundle)
    with open(a.results, "rb") as f:
        res = pickle.load(f).get("res") or {}
    log = (res.get("auto") or {}).get("picks_log") or []
    ents = []
    for e in log:
        if e.get("h") != a.h or not e.get("picks") or not (a.all or e.get("sealed")):
            continue
        n = len(e["picks"])
        w = np.linspace(1.5, 0.5, n) if n > 1 else np.ones(1)
        ents.append({"date": e["date"], "tickers": list(e["picks"]), "w": (w / w.sum()).tolist(), "ref": str(e.get("hash") or e["date"])[:16]})
    H = int(next((e.get("days") for e in log if e.get("h") == a.h), 20) or 20)
    fees = Fees.of(a.discount, a.min_fee, a.min_fee if a.min_fee_odd is None else a.min_fee_odd)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    m = RP.market_from_bundle(B)
    if not ents:
        summ = {"entries": 0, "why": "沒有封存名單；不以回填資料代替"}
    else:
        pol = RP.Policy(idle=a.idle)
        r = RP.replay(m, ents, H, a.step, a.capital, fees, pol)
        rows = r["books"].rows
        summ = {"entries": len(ents), "sealed_only": not a.all, "H": H, "step": a.step, "idle": a.idle, "kind": "原名單重播（不是 B1b）", **r["summary"]}
        if rows:
            b = RP.bench_replay(m, rows[0]["day"], rows[-1]["day"], a.capital, fees, pol)
            summ["compare_0050"] = RP.compare(r, b)
            r["books"].statement().to_csv(out / "daily.csv", index=False, encoding="utf-8-sig")
            r["books"].trace().to_csv(out / "trace.csv", index=False, encoding="utf-8-sig")
            b["books"].statement().to_csv(out / "daily_0050.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(r["log"]["decisions"]).to_csv(out / "decisions.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame(RP.stress(m, ents, H, a.step, a.capital, fees, pol)).to_csv(out / "stress.csv", index=False, encoding="utf-8-sig")
            with open(out / "events.jsonl", "w", encoding="utf-8") as f:
                for e in r["books"].events:
                    f.write(json.dumps(e, ensure_ascii=False, default=str) + "\n")
            summ["books_root"] = r["books"].root()
            summ["unresolved"] = r["unresolved"][:20]
            summ["missing"] = r["missing"]
    (out / "summary.json").write_text(json.dumps(summ, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summ, ensure_ascii=False))
    return summ


if __name__ == "__main__":
    main()
