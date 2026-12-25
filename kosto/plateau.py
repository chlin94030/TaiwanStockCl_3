"""v3.26 參數高原檢查：「最佳參數」是一整片都好（穩健），還是只有一個點特別好（可能是運氣、過度配適）？

資料來源＝每日冠軍／挑戰者比較（tournament.evaluate）已經算好的結果：現行參數（冠軍）與五個維度各往上／往下一格的鄰居，
在五種換股日平均的開發期年化超額報酬、最大回撤、歷史留出期年化。不另外回測、不改模型；自動晉級規則照舊（tournament.py）。

判讀（預先寫好）：
* 高原（穩健）：鄰居超額報酬的中位數比冠軍差不到 3 個百分點，而且最差的鄰居差不到 6 個百分點。
* 尖峰（小心）：鄰居中位數比冠軍差 5 個百分點以上 → 冠軍可能只是剛好配到這段歷史。
* 其他：中等。
* 另外列出「有鄰居比冠軍好」的維度：這就是自動晉級正在觀察的方向（要連續領先、前瞻觀察通過才會換）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .tournament import GRID, LABEL, base_params, key

FLAT, FLAT_WORST, PEAK = 0.03, 0.06, 0.05


def _f(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return np.nan
    return x if np.isfinite(x) else np.nan


def summary(rows: list, res: dict, cfg_eff: dict) -> dict:
    t = pd.DataFrame(rows)
    out = {"asof": (res.get("protocol") or {}).get("last_date"), "h": {}}
    if t.empty:
        return out
    for h in res.get("horizons") or {}:
        tt = t[t["h"] == h]
        if tt.empty:
            continue
        champ = base_params(cfg_eff, h)
        ck = key(champ)
        g = tt.groupby("key").agg(dev_excess=("dev_excess", "mean"), dev_mdd=("dev_mdd", "mean"), hold_cagr=("hold_cagr", "mean"),
                                  n=("phase", "nunique"))
        if ck not in g.index:
            continue
        c = g.loc[ck]
        params = {r["key"]: r["params"] for r in rows if r["h"] == h}
        nb = []
        for k_, r in g.iterrows():
            if k_ == ck:
                continue
            p = params[k_]
            dim = next((d for d in GRID if abs(p[d] - champ[d]) > 1e-9), None)
            nb.append({"dim": dim, "label": LABEL.get(dim, dim), "from": champ.get(dim), "to": p.get(dim) if dim else None,
                       "d_excess": _f(r["dev_excess"] - c["dev_excess"]), "d_mdd": _f(r["dev_mdd"] - c["dev_mdd"]),
                       "d_hold": _f(r["hold_cagr"] - c["hold_cagr"]), "n": int(r["n"])})
        d = np.array([x["d_excess"] for x in nb], float)
        d = d[np.isfinite(d)]
        if not len(d):
            continue
        med, worst = float(np.median(d)), float(d.min())
        verdict = "高原（穩健）" if (med >= -FLAT and worst >= -FLAT_WORST) else ("尖峰（小心）" if med <= -PEAK else "中等")
        hold = np.array([x["d_hold"] for x in nb], float)
        hold = hold[np.isfinite(hold)]
        out["h"][h] = {"champion": champ, "dev_excess": _f(c["dev_excess"]), "dev_mdd": _f(c["dev_mdd"]), "hold_cagr": _f(c["hold_cagr"]),
                       "phases": int(c["n"]), "neighbors": nb, "median": med, "worst": worst, "best": float(d.max()),
                       "rank": int(1 + (d > 0).sum()), "of": int(1 + len(d)), "verdict": verdict,
                       "hold_rank": int(1 + (hold > 0).sum()) if len(hold) else None,
                       "better": [x for x in nb if np.isfinite(x["d_excess"]) and x["d_excess"] > 0]}
    return out
