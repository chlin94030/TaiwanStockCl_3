#!/usr/bin/env python3
"""v3.53.0（RC18 6.2、工單 08）：三個期間一起看，任何一個被誤放的機率也要在 5% 以內。

    python verification/family_size.py            # 約 1 分鐘 → docs/v3530/family_size.csv、kosto/data/family_size.json

原來的門檻是「每個期間各自 5%」，三個期間合起來最壞約 11%。這裡把每個期間的額度改成 5% ÷ 3（相加的上界，不假設期間互相獨立），
其他規則、情境與亂數批次和 decision_size.py 完全一樣，只會讓放行更難。訂在任何正式樣本出現之前（可證明、不重疊的到期名單是 0 份）。"""
from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "verification")]
from decision_size import DESIGN, LOOKS, NEED, YR, DAYS, looks, paths, se  # noqa: E402

FAMILY, R = .05, 60000


def main() -> int:
    from kosto import capgate as G
    old, a, rows, crit, power = G.size_table()["crit"], FAMILY / 3, [], {}, {}
    grid = [(p, t, m) for p in DESIGN for t in (0, 4) for m in (0.0, .15)]
    for h in ("short", "mid", "long"):
        nd, k = NEED[h], LOOKS[h]
        q = [np.quantile(np.where(L["phi"] <= G.PHI_MAX, L["t"], -9).max(1), 1 - a) for i, (p, t, m) in enumerate(grid) for L in [looks(paths(p, t, m, R, nd * k, 1000 + i), nd, k)]]
        crit[h] = max(old[h], math.ceil(max(q) * 20) / 20)
        for i, (p, t, m) in enumerate(grid):
            L = looks(paths(p, t, m, R, nd * k, 900001 + i), nd, k)
            f = lambda c: float(((L["t"] > c) & (L["phi"] <= G.PHI_MAX)).any(1).mean())                       # noqa: E731
            rows.append({"期間": h, "自相關": p, "尾巴": "厚尾 t4" if t else "常態", "缺日": m, "檢查點": k, "原門檻": old[h], "原誤放": f(old[h]), "新門檻": crit[h], "新誤放": f(crit[h]), "二項誤差": se(f(crit[h]), R), "額度": a, "合格": f(crit[h]) <= a + 2 * se(a, R)})
            print(h, p, t, m, f"{rows[-1]['原誤放']:.4f} → {rows[-1]['新誤放']:.4f}", flush=True)
        power[h] = [{"ir": ir, "原": float(((L["t"] > old[h]) & (L["phi"] <= G.PHI_MAX)).any(1).mean()), "新": float(((L["t"] > crit[h]) & (L["phi"] <= G.PHI_MAX)).any(1).mean())}
                    for ir in (0.5, 1.0, 1.5, 2.0) for L in [looks(paths(0.0, 0, 0.0, R, nd * k, 7000 + int(ir * 10)) + ir / math.sqrt(YR / DAYS[h]), nd, k)]]
    worst = {s: sum(max(r[c] for r in rows if r["期間"] == h) for h in crit) for s, c in (("old", "原誤放"), ("new", "新誤放"))}
    out = {"family_alpha": FAMILY, "per_horizon": a, "R": R, "crit": crit, "crit_single": old, "worst_sum": worst, "power": power, "rows": rows}
    (ROOT / "docs" / "v3530").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "docs" / "v3530" / "family_size.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, list(rows[0]))
        w.writeheader()
        w.writerows({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    (ROOT / "kosto" / "data" / "family_size.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("門檻", old, "→", crit, "｜最壞合計", {k: round(v, 4) for k, v in worst.items()}, "\n", json.dumps(power, ensure_ascii=False))
    return 0 if all(r["合格"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
