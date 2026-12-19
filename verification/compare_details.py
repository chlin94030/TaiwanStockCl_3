"""3.48 details-v1 跨端一致：同一份 CSV 由桌面（kosto/details.py）與手機（engine.js detailsV1／poolWind）各算一次。

情境：四個市場的示範資料，加上 8 組隨機情境（含除權息使還原價≠原始價、爆量長紅／長黑、連續紅 K、穿越月線、價格不動）。
每個數值差 < 1e-6、文字與標籤完全相同；母池風度、循環、15 日格子相同；入選者的多重確認相同。
    python verification/compare_details.py
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
from kosto.daily_data import LABELS, csv_feed, demonstration  # noqa: E402
from kosto.daily_model import run  # noqa: E402
from kosto.sessions import trading  # noqa: E402

NUM = ("ma5", "ma10", "ma20", "ma60", "power", "hist", "rsi", "pos60", "volr", "hi20", "stop20", "stop7")
TXT = ("align", "wind", "redk", "tags")


def demo_frames():
    for s in LABELS:
        a = demonstration(s)
        a = a.subset(next(iter(a.info.values()))["group"])
        blocks = []
        for t in a.c.columns[:8]:
            v = pd.DataFrame({"scope": s, "ticker": t, "sector": a.info[t]["sector"], "group": a.info[t]["group"],
                              "open": a.o[t] * a.raw[t] / a.c[t], "adj": a.c[t], "close": a.raw[t], "amount": a.amount[t],
                              "synthetic": 1}).tail(800)
            v["date"] = v.index.strftime("%Y-%m-%d")
            blocks.append(v)
        yield f"demo-{s}", s, pd.concat(blocks).sort_index()


def random_frame(seed: int):
    rng = np.random.default_rng(100 + seed)
    s = "TW" if seed % 2 == 0 else "US"
    m = s
    days = [d for d in pd.bdate_range(end="2026-12-15", periods=420) if d.year < 2026 or trading(m, d)][-320:]
    blocks = []
    for j in range(8):
        r = rng.normal(0.0006 * (j - 3), 0.018, len(days))
        if j == 0:
            r[-1] = 0.07                                   # 長紅
        if j == 1:
            r[-1] = -0.065                                 # 長黑
        if j == 6:
            r[:] = 0.0                                     # 價格不動
        raw = 40 * np.cumprod(1 + r) + (seed % 3)
        div = np.ones(len(days))
        if j in (2, 3):
            ex = len(days) - 40 - 7 * j                    # 除權息：之前的還原價較低
            div[:ex] = 1 - 0.02 * (j - 1)
        adj = raw * div
        gap = rng.normal(0, 0.006, len(days))
        prev = np.r_[raw[0], raw[:-1]]
        opn = prev * (1 + gap)
        if j == 4:
            opn[-5:] = raw[-5:] * 0.98                     # 連 5 紅 K
        if j == 6:
            opn[:] = raw
        amt = np.exp(rng.normal(18, 0.3, len(days)))
        if j in (0, 1):
            amt[-1] = amt[-6:-1].mean() * 3                # 爆量
        if j == 5:
            raw[-1] = raw[-2] * 1.06
            adj[-1] = raw[-1] * div[-1]
        blocks.append(pd.DataFrame({"scope": s, "ticker": f"{'' if s == 'TW' else 'Z'}{7100 + j}", "sector": ["甲", "乙"][j % 2],
                                    "group": "個股", "open": opn, "adj": adj, "close": raw, "amount": amt, "synthetic": 1,
                                    "date": [x.strftime("%Y-%m-%d") for x in days]}, index=days))
    return f"random-{seed}", s, pd.concat(blocks).sort_index()


def main(mobile: Path) -> int:
    n = 0
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        runner = out / "details.mjs"
        runner.write_text((mobile / "constants.js").read_text() + "\n" + (mobile / "engine.js").read_text() + '''
import {readFileSync} from 'node:fs';
const s=process.argv[2];
const f=parseCSV(readFileSync(process.argv[3],"utf8"),s);
const x=calculate(f,f.items[0].group,terms(s)[1]);
console.log(JSON.stringify({wind:x.wind,leaders:x.plan.picks,rows:x.rows.map(r=>[r.t,r.detail,r.confirm])}))''')
        scen = list(demo_frames()) + [random_frame(k) for k in range(8)]
        for name, s, df in scen:
            path = out / "d.csv"
            df.to_csv(path, index=False)
            js = json.loads(subprocess.check_output(["node", str(runner), s, str(path)]))
            h = (20, 60, 120)[1] if s.endswith("ETF") else (5, 20, 60)[1]
            p = run(csv_feed(path, s), h)
            assert js["leaders"] == p["leaders"], (name, js["leaders"], p["leaders"])
            py = {r["ticker"]: r for r in p["rows"]}
            seen_tags = set()
            for t, d, c in js["rows"]:
                q = py[t]["detail"]
                assert (d is None) == (q is None), (name, t, d, q)
                if d is None:
                    continue
                for k in NUM:
                    a, b = d[k], q[k]
                    assert (a is None and b is None) or abs(a - b) <= 1e-6 * max(1.0, abs(b)), (name, t, k, a, b)
                for k in TXT:
                    assert d[k] == q[k], (name, t, k, d[k], q[k])
                assert c == py[t]["confirm"], (name, t, c, py[t]["confirm"])
                seen_tags.update(d["tags"])
                seen_tags.add(d["wind"])
                seen_tags.add(d["align"])
            w, v = js["wind"], p["wind"]
            assert (w is None) == (v is None), name
            if w:
                for k in ("wind", "cycle", "seq", "basis"):
                    assert w[k] == v[k], (name, k, w[k], v[k])
                for k in ("above", "index", "ma20", "hist"):
                    assert abs(w[k] - v[k]) <= 1e-9 * max(1.0, abs(v[k])), (name, k, w[k], v[k])
            n += 1
            print(name, s, "OK", "·", "、".join(sorted(seen_tags)), flush=True)
    print("Matched detail scenarios", n)
    return n


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else root / "mobile/src")
