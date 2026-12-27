"""v3.49.5 模型結構診斷（RC12 p.5–6：同一套分數可能重複押注同一種風險；20 日領先是否靠少數大漲日）。只做診斷與報告，不改 B0。

* concentration()：同名因子合併（精簡估計＋固定部分），價格動能類占比與「估計部分全投向同類」的名目上緣。
* effective_n()：有效檔數 1／Σw²；等波動、兩兩相關 ρ 時 1／[ρ＋(1−ρ)Σw²]。名目權重不等於風險貢獻（方向翻轉或缺值重分配時要用實際權重重算）。
* list_overlap()：短線與中線（或任兩期間）每天前八名的重疊率與權重重疊，判斷是否其實是同一份名單。
* day_dependence()：每日相對報酬的累積、扣掉最佳 k 日（抹平：最佳 k 日相對報酬設 0）後的累積，以及每月最佳／最差貢獻日。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_MOMENTUM = ("t_rs120", "t_mom120x20", "t_high252", "t_mom_secrel", "t_rs60", "t_mom60")


def seat_weights(n: int = 8) -> np.ndarray:
    """B0 名次加權：第 j 名 (1.5 − j/7)/8（j＝0…7）。"""
    return np.array([(1.5 - j / (n - 1)) / n for j in range(n)])


def effective_n(w, rho: float = 0.0) -> float:
    w = np.abs(np.asarray(w, float))
    w = w / w.sum()
    h = float((w ** 2).sum())
    return 1.0 / (rho + (1 - rho) * h)


def concentration(fixed: dict, estimated_share: float, momentum=PRICE_MOMENTUM) -> dict:
    """fixed：固定部分各因子權重（占總分，0～1）；estimated_share：精簡估計部分占比。回傳價格動能占比與名目上緣。"""
    mom = float(sum(v for k, v in fixed.items() if k in momentum))
    return {"momentum_fixed": mom, "upper_if_estimated_all_momentum": mom + float(estimated_share),
            "fixed_total": float(sum(fixed.values())), "estimated": float(estimated_share)}


def merge_same_factor(*parts: dict) -> dict:
    """同名因子跨部分合併（例：精簡估計的 t_rs120 ＋ 固定假說的 t_rs120）。"""
    out: dict = {}
    for p in parts:
        for k, v in (p or {}).items():
            out[k] = out.get(k, 0.0) + float(v)
    return out


def list_overlap(log: list[dict], a: str = "short", b: str = "mid", k: int = 8) -> dict:
    """picks_log：[{date, h, picks}]。同一天兩期間前 k 名的重疊率（交集／k）與位置加權重疊。"""
    by = {}
    for e in log or []:
        by.setdefault(str(e.get("date")), {})[e.get("h")] = list(e.get("picks") or [])[:k]
    w = seat_weights(k)
    rows = []
    for d, hs in sorted(by.items()):
        if a in hs and b in hs and hs[a] and hs[b]:
            A, Bl = hs[a], hs[b]
            inter = set(A) & set(Bl)
            wa = {t: w[i] for i, t in enumerate(A) if i < k}
            wb = {t: w[i] for i, t in enumerate(Bl) if i < k}
            wov = float(sum(min(wa[t], wb[t]) for t in inter))
            rows.append({"date": d, "overlap": len(inter) / k, "weight_overlap": wov})
    df = pd.DataFrame(rows)
    if not len(df):
        return {"days": 0, "overlap_mean": None, "weight_overlap_mean": None, "rows": df}
    return {"days": int(len(df)), "overlap_mean": float(df["overlap"].mean()), "weight_overlap_mean": float(df["weight_overlap"].mean()),
            "rows": df}


def day_dependence(rel: pd.Series, k: int = 5) -> dict:
    """rel：每日相對報酬（策略 − 基準，或對數差）。回傳整段累積、抹平最佳 k 日後累積、每月最佳／最差日。"""
    r = pd.to_numeric(pd.Series(rel), errors="coerce").dropna()
    if not len(r):
        return {"n": 0}
    top = r.nlargest(min(k, len(r)))
    flat = r.copy()
    flat.loc[top.index] = 0.0
    cum = float(np.expm1(np.log1p(r).sum()))
    cum_flat = float(np.expm1(np.log1p(flat).sum()))
    idx = pd.DatetimeIndex(r.index)
    m = r.groupby(idx.to_period("M")).agg(["sum", "idxmax", "max", "idxmin", "min", "count"])
    months = [{"month": str(p), "sum": float(x["sum"]), "best_day": str(pd.Timestamp(x["idxmax"]).date()), "best": float(x["max"]),
               "worst_day": str(pd.Timestamp(x["idxmin"]).date()), "worst": float(x["min"]), "days": int(x["count"])} for p, x in m.iterrows()]
    return {"n": int(len(r)), "cum": cum, "cum_without_best": cum_flat, "best_days": [str(pd.Timestamp(i).date()) for i in top.index],
            "best_share": float(top.sum() / r[r > 0].sum()) if (r > 0).any() else None, "months": months,
            "sign_flips": bool(cum > 0 and cum_flat <= 0)}
