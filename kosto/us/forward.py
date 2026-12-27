"""v3.49.9 美股參考名單的前瞻結算（和台股同一套規矩）：每天的名單原樣留著；隔天開盤買、持有滿期後的開盤賣；買不到的席位留現金、不重分配；兩邊都扣成本；SPY 用同一段開盤對開盤。
美元計價；股息未扣預扣稅（策略與 SPY 都偏高約每年 0.4～0.65 個百分點，見 docs/v3499/README.md）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import model as M

COST = 0.0020                                                        # 每邊：複委託手續費約 0.15%＋滑價 0.05%
NEED = 12
DAYS = {"short": 5, "mid": 20, "long": 60, "watch": 20}
ZH = {"short": "短線", "mid": "中線", "long": "長線", "watch": "動能觀察"}


def settle(B: dict, logs: list[dict] | None = None, cost: float = COST) -> pd.DataFrame:
    """一列一份名單。state：未進場／持有中／到期。還沒到期的用最新收盤估值（含一次買進成本）。"""
    C, O = B["C"].astype(float), B["O"].astype(float)
    ix = {str(pd.Timestamp(d).date()): k for k, d in enumerate(C.index)}
    last = C.ffill()
    rows = []
    for x in logs if logs is not None else B.get("picks_log") or []:
        i, H = ix.get(str(x["date"])), DAYS.get(x["h"], 20)
        if i is None:
            continue
        r = {"date": x["date"], "h": x["h"], "model": x.get("model"), "n": len(x["names"]), "days": len(C) - 1 - i}
        if i + 1 >= len(C):
            rows.append({**r, "state": "未進場"})
            continue
        done = i + 1 + H < len(C)

        def seat(t):
            if t not in C.columns or not np.isfinite(O[t].iloc[i + 1]):
                return 0.0, "沒有開盤價"
            e = O[t].iloc[i + 1]
            if done:
                p, ok = O[t].iloc[i + 1 + H], np.isfinite(O[t].iloc[i + 1 + H])
                p = p if ok else last[t].iloc[i + 1 + H]
            else:
                p, ok = last[t].iloc[-1], True
            return float(p / e * (1 - cost) * ((1 - cost) if done else 1.0) - 1), "" if ok else "出場日沒有開盤，用最後價"
        s = [seat(t) for t in x["names"]]
        w = M.rank_weights(len(s))
        b, _ = seat("SPY")
        rows.append({**r, "state": "到期" if done else "持有中", "net": float(np.dot(w, [q for q, _ in s])), "spy": b, "missing": sum(z == "沒有開盤價" for _, z in s), "last_price": sum(z.startswith("出場") for _, z in s), "exit_i": i + 1 + H, "enter_i": i + 1})
    t = pd.DataFrame(rows)
    if len(t) and "net" in t:
        t["diff"] = t["net"] - t["spy"]
    return t


def summary(t: pd.DataFrame) -> list[dict]:
    """各期間：到期幾份、不重疊幾份、扣成本後比 SPY 平均差。不到 12 份不重疊不下判斷。"""
    out = []
    for h in DAYS:
        g = t[(t["h"] == h) & (t["state"] == "到期")].sort_values("date") if len(t) and "state" in t else t
        if not len(g):
            out.append({"h": h, "listed": int((t["h"] == h).sum()) if len(t) else 0, "matured": 0, "independent": 0, "diff": None, "text": "還沒有到期的名單"})
            continue
        end, x = -1, []
        for r in g.itertuples():
            if r.enter_i >= end:
                x.append(r.diff)
                end = r.exit_i
        out.append({"h": h, "listed": int((t["h"] == h).sum()), "matured": len(g), "independent": len(x), "diff": float(g["diff"].mean()), "diff_ind": float(np.mean(x)),
                    "text": f"不重疊 {len(x)}／{NEED} 份，不下判斷" if len(x) < NEED else ("平均領先 SPY" if np.mean(x) > 0 else "平均落後 SPY")})
    return out
