"""v3.57.0 分數的歷史對照：以前同一段分數的股票，H 個交易日後比同一段時間的 0050 多多少。

每一個換股日都用「當時」的 B0R 權重算分（逐日前推，不回頭用今天的權重），開盤買、開盤賣。
v3.58.0（RC23-06 與兩份審查第 6 題）改三件事：
  · 先扣掉這一檔當時的來回成本，0050 也扣，再相減；以前是沒扣成本、比同池平均。
  · 只用不重疊的換股日（前一份賣掉以後才接下一份），每個日子先平均成一個數，再算平均與 90% 區間。以前把同一天幾百檔、重疊的每一天都當成獨立樣本。
  · 不重疊不到 24 個日子就不給「贏的比例」。相關係數逐日算、同分用平均名次；分數或報酬完全一樣時寫「不可估」，不會變成 1。
只用來說明分數的意思；沒有參與選股，也不是新的門檻。分數怎麼換成滿分 100：50＋100×Σ 權重×（贏過同池的比例 − 50%），和 kosto/facets.points 相同。"""
from __future__ import annotations

import numpy as np

from .rc21_stats import rank_ic

EDGES = (0, 40, 50, 60, 70, 80, 100)
LEAST = 24                                                            # 不重疊的日子不到這麼多，不給贏的比例


def table(scores: list[np.ndarray], fwd: list[np.ndarray], gap: int = 1, bench: list | None = None) -> dict:
    """scores[i]、fwd[i]＝第 i 個換股日每一檔的分數（0～100）與之後的報酬；bench[i]＝同一段時間的 0050（沒給就減同一天的平均）。gap＝隔幾個換股日才不重疊。"""
    X, ic, n = {b: [] for b in range(len(EDGES) - 1)}, [], 0
    last = -10 ** 9
    for i, (s, y) in enumerate(zip(scores, fwd)):
        if s is None or y is None or i < last + gap:
            continue
        s, y = np.asarray(s, float), np.asarray(y, float)
        ok = np.isfinite(s) & np.isfinite(y)
        if ok.sum() < 30 or (bench is not None and not np.isfinite(bench[i])):
            continue
        last, n = i, n + 1
        e = y[ok] - (y[ok].mean() if bench is None else float(bench[i]))
        ic.append(rank_ic(s, y))
        k = np.clip(np.searchsorted(EDGES, s[ok], side="right") - 1, 0, len(EDGES) - 2)
        for b in np.unique(k):
            X[int(b)].append((float(e[k == b].mean()), int((k == b).sum()), float((e[k == b] > 0).mean())))
    if not n:
        return {"dates": 0, "rows": [], "rho": None, "basis": "net_vs_0050" if bench is not None else "gross_vs_pool"}
    rows = []
    for b, v in X.items():
        if not v:
            continue
        m = np.array([q[0] for q in v])
        se = float(m.std(ddof=1) / np.sqrt(len(m))) if len(m) > 1 else None
        rows.append({"lo": EDGES[b], "hi": EDGES[b + 1], "n": int(sum(q[1] for q in v)), "dates": len(m), "ex": float(m.mean()), "ci": None if se is None or len(m) < 8 else [float(m.mean() - 1.645 * se), float(m.mean() + 1.645 * se)], "win": float(np.average([q[2] for q in v], weights=[q[1] for q in v])) if len(m) >= LEAST else None, "up": float((m > 0).mean()) if len(m) >= LEAST else None})
    r = np.array(ic, float)
    r = r[np.isfinite(r)]
    return {"dates": n, "rows": rows, "rho": float(r.mean()) if len(r) else None, "rho_se": float(r.std(ddof=1) / np.sqrt(len(r))) if len(r) > 1 else None, "basis": "net_vs_0050" if bench is not None else "gross_vs_pool"}


def build(A, h: str, ent: dict, mem: list) -> dict:
    """A＝rc20_replay.Arena；ent＝entrants()["B0R"]（逐期分數與當時的權重）。"""
    y0, sc, fw, bk = A.net_label(h), [], [], []
    M, H, D = A.M, A.H[h], len(A.M.br)
    c = np.cumprod(1 + np.nan_to_num(M.br))
    o = np.r_[1.0, c[:-1]] * (1 + np.nan_to_num(M.bgap))
    f = A.cost.fee + A.cost.etf_slip
    for i, m in enumerate(mem):
        s, w = ent["scores"][i], ent["w"][i]
        e = int(A.pos[i]) + 1
        if s is None or w is None or not len(m) or e + H >= D:
            sc.append(None)
            fw.append(None)
            bk.append(np.nan)
            continue
        sc.append(50 + 100 * np.asarray(s, float) / max(1.0, float(np.abs(w).sum())))
        fw.append(y0[i, m])
        bk.append(float(o[e + H] / o[e] * (1 - f - A.cost.etf_tax) / (1 + f) - 1))
    return {**table(sc, fw, int(np.ceil((H + 1) / A.step)), bk), "h": h, "pool": f"{A.pool[h][0]}{A.pool[h][1]}", "to": str(A.B.sig_dates[-1])[:10]}
