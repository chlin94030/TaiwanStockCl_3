"""權重表：正式模型每一個不是 0 的係數都要有一列（v3.51.0，RC17 5.3 之二、工單 07）。

以前附的覆蓋表只列報表的前六項，短線只蓋到正式係數的 15%，看起來像資料缺了八成五，其實是表沒列完。
這裡每天用當天真正的係數重做一次：市場、期間、模型層、名單日、母池、因子、族、係數、母池裡適用幾檔、有值幾檔、缺值怎麼處理。
模型層有兩種，不能混用：研究估計（精簡模型的權重）與最終係數（再疊上固定的成長錨、價格假說、營收疊加；真正拿來排名的）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

HZ = {"short": "短線", "mid": "中線", "long": "長線"}
COLS = ["市場", "期間", "模型層", "名單日", "母池", "代號", "名稱", "族", "概念", "係數", "占絕對值", "適用檔數", "有值檔數", "有值比例", "全市場覆蓋", "缺值時"]


def book(B, res: dict) -> pd.DataFrame:
    from .families import CONCEPT, of
    from .loop import pool_members
    if not res.get("horizons"):
        return pd.DataFrame(columns=COLS)
    F, zh = list(B.factors), dict(zip(B.factors, B.meta.get("factor_zh") or B.factors))
    mem, tix = pool_members(B, res), {str(t): j for j, t in enumerate(B.tickers)}
    rows = []
    for h, hb in (res.get("horizons") or {}).items():
        lt, ft = hb.get("latest") or {}, hb.get("factor_table")
        cov = dict(zip(ft["factor"], ft["coverage"])) if isinstance(ft, pd.DataFrame) and {"factor", "coverage"} <= set(ft) else {}
        est = {k: float(v) for k, v in zip(ft["factor"], ft["weight"]) if v == v} if isinstance(ft, pd.DataFrame) and "weight" in ft else {}
        m = mem.get(h) or {}
        js = np.array([tix[t] for t in (m.get("members") or "").split("|") if t in tix], int)
        fin = lt.get("weights") or {}
        if all(abs(est.get(f, 0.0) - float(fin.get(f, 0.0))) < 1e-6 for f in {*est, *fin}):                       # 兩層一樣就不重複列
            est = {}
        for layer, w in (("研究估計", est), ("最終係數", fin)):
            s = sum(abs(float(v)) for v in w.values()) or 1.0
            for f, v in sorted(w.items(), key=lambda q: -abs(q[1])):
                if abs(float(v)) <= 1e-9:
                    continue
                u = np.asarray(B.a["U"][-1][js, F.index(f)], float) if f in F and len(js) else np.zeros(0)
                ok = int((np.isfinite(u) & (u != 0)).sum())
                rows.append(dict(zip(COLS, ["台股", HZ.get(h, h), layer, str(lt.get("date") or ""), f"{m.get('rule', '')}{m.get('size', '')}", f, zh.get(f, f), of(f), CONCEPT.get(f, ""), round(float(v), 6), round(abs(float(v)) / s, 6),
                                             len(js), ok, round(ok / len(js), 4) if len(js) else None, round(float(cov[f]), 4) if f in cov and cov[f] == cov[f] else None, "當成母池中位數（不加分也不扣分），權重留著"])))
    return pd.DataFrame(rows, columns=COLS)


def missing(B, res: dict, t: pd.DataFrame | None = None) -> dict:
    """{期間: 沒有列到的正式係數}；應該永遠是空的。"""
    t = book(B, res) if t is None else t
    out = {}
    for h, hb in (res.get("horizons") or {}).items():
        want = {f for f, v in ((hb.get("latest") or {}).get("weights") or {}).items() if abs(float(v)) > 1e-9}
        got = set(t[(t["期間"] == HZ.get(h, h)) & (t["模型層"] == "最終係數")]["代號"])
        if want - got:
            out[h] = sorted(want - got)
    return out
