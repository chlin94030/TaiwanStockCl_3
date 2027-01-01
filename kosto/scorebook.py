"""v3.57.0 分數的歷史對照：以前同一段分數的股票，H 個交易日後比同池平均多多少、有幾成贏過平均。

每一個換股日都用「當時」的 B0R 權重算分（逐日前推，不回頭用今天的權重），開盤買、開盤賣，沒有扣成本。
只用來說明分數的意思；沒有參與選股，也不是新的門檻。分數怎麼換成滿分 100：50＋100×Σ 權重×（贏過同池的比例 − 50%），和 kosto/facets.points 相同。"""
from __future__ import annotations

import numpy as np

EDGES = (0, 40, 50, 60, 70, 80, 100)


def table(scores: list[np.ndarray], fwd: list[np.ndarray]) -> dict:
    """scores[i]、fwd[i]＝第 i 個換股日每一檔的分數（0～100）與之後的報酬。回傳每一段分數的平均超額與贏的比例。"""
    S, E, D = [], [], []
    for i, (s, y) in enumerate(zip(scores, fwd)):
        ok = np.isfinite(s) & np.isfinite(y)
        if ok.sum() < 30:
            continue
        S.append(s[ok])
        E.append(y[ok] - y[ok].mean())
        D.append(np.full(int(ok.sum()), i))
    if not S:
        return {"dates": 0, "rows": []}
    s, e, d = np.concatenate(S), np.concatenate(E), np.concatenate(D)
    k = np.clip(np.searchsorted(EDGES, s, side="right") - 1, 0, len(EDGES) - 2)
    rows = []
    for b in range(len(EDGES) - 1):
        m = k == b
        if m.any():
            rows.append({"lo": EDGES[b], "hi": EDGES[b + 1], "n": int(m.sum()), "dates": int(len(np.unique(d[m]))), "ex": float(e[m].mean()), "win": float((e[m] > 0).mean()), "p10": float(np.quantile(e[m], .1)), "p90": float(np.quantile(e[m], .9))})
    return {"dates": len(S), "rows": rows, "rho": float(np.corrcoef(np.argsort(np.argsort(s)), np.argsort(np.argsort(e)))[0, 1])}


def build(A, h: str, ent: dict, mem: list) -> dict:
    """A＝rc20_replay.Arena；ent＝entrants()["B0R"]（逐期分數與當時的權重）。"""
    from .rc20_replay import HK
    y0, sc, fw = np.asarray(A.B.a["FWD"][HK[h]], float), [], []
    for i, m in enumerate(mem):
        s, w = ent["scores"][i], ent["w"][i]
        if s is None or w is None or not len(m):
            continue
        sc.append(50 + 100 * np.asarray(s, float) / max(1.0, float(np.abs(w).sum())))
        fw.append(y0[i, m])
    return {**table(sc, fw), "h": h, "pool": f"{A.pool[h][0]}{A.pool[h][1]}", "to": str(A.B.sig_dates[-1])[:10]}
