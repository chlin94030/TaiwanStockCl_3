"""v3.51.0 研究證據第三組（RC17 5.4、6.1、6.2、工單 11）。約定和前兩組相同：參數寫死、每次只動一件事、結果一律是歷史歸因，不能當換模理由。

· rs120()    120 日相對強度：原值／減半／拿掉。只動這一欄，其餘依原比例補足；母池、續抱、成本完全相同。
· revrel()   營收相對同業的四種作法：原式／改用全市場年增排名／拿掉／等可得時點的產業分類（還在累積）。全市場版本只是敏感度，不是下界：去掉同業調整可能變好也可能變壞。
· k1()       KOSTO 母池逐項移除：流動性、法人兩年買超、融資占股本低、獲利品質各拿掉一項，母池大小與下游分數不變。母池公式裡沒有「階段」這一項（雞蛋階段只是因子 k_egg，正式模型沒有權重）。
· k4()       集保持股變化拆成四個級距各看一次；資料不到 8 週就不推論。
· windows()  費半大漲大跌後的台股三段報酬：昨收到開盤（已經反映，賺不到）、開盤到收盤、開盤起持有 5 日。開盤到可成交那幾分鐘需要分時資料，日線算不出來就留空，不補零。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .backtest import run
from .evidence import STATUS, base, block_ci, metrics, paired
from .optimize import avg_rank_cols, pool_view

SHOCK = 0.015                                                        # 費半單日漲跌多少算事件
HOLD = 5
PARTS = {"流動性": .35, "法人兩年買超": .25, "融資占股本低": .20, "獲利品質": .20}                                      # kosto/universe.py 的 KOSTO 公式
PART_COL = {"法人兩年買超": "c_inst2y", "融資占股本低": "k_paid", "獲利品質": "f_roe"}
HOLDERS = {"h_big1000_4w": "千張以上", "h_big400_4w": "四百張以上", "h_retail_4w": "五十張以下（下降）", "h_holders_4w": "股東人數（減少）"}
MIN_WEEKS = 8


def scale(W: list, j: int, k: float) -> list:
    """第 j 欄的權重乘上 k，省下來的依原比例分給其他欄；每一期的權重絕對值合計不變。"""
    out = []
    for w in W:
        if w is None:
            out.append(None)
            continue
        v = np.asarray(w, float).copy()
        s, a = float(np.abs(v).sum()), abs(float(v[j]))
        rest = s - a
        if rest <= 1e-12:
            out.append(np.asarray(w, np.float32))
            continue
        f = (s - k * a) / rest
        keep = v[j] * k
        v *= f
        v[j] = keep
        out.append(v.astype(np.float32))
    return out


def move(W: list, a: int, b: int) -> list:
    """第 a 欄的權重整份搬到第 b 欄。"""
    out = []
    for w in W:
        if w is None:
            out.append(None)
            continue
        v = np.asarray(w, np.float32).copy()
        v[b] += v[a]
        v[a] = 0
        out.append(v)
    return out


def swaps(a, b) -> float:
    """兩條線同一期名單平均差幾檔。"""
    j = a.tranches[["i", "picks"]].merge(b.tranches[["i", "picks"]], on="i")
    return float(np.mean([len(set(x) - set(y)) for x, y in zip(j["picks_x"], j["picks_y"])])) if len(j) else float("nan")


def _rows(R, runs: dict, ref: str) -> list[dict]:
    out = []
    for k, r in runs.items():
        seg = R.segments(r)
        out.append({"version": k, **metrics(r), "dev_excess": (seg.get("dev") or {}).get("excess_cagr"), "holdout_excess": (seg.get("holdout") or {}).get("excess_cagr"), "swap": 0.0 if k == ref else swaps(r, runs[ref]),
                    **({f"vs_{x}": y for x, y in paired(r, runs[ref]).items()} if k != ref else {})})
    return out


def rs120(R, res: dict, h: str = "mid") -> dict:
    (rule, size), _, spec, view, W = base(R, res, h)
    F = list(R.B.factors)
    if "t_rs120" not in F:
        return {"status": STATUS, "error": "資料包沒有 t_rs120"}
    j = F.index("t_rs120")
    runs = {k: run(R.B, view, w, spec, start_i=R.first_oos) for k, w in (("原值（B0）", W), ("減半", scale(W, j, .5)), ("拿掉", scale(W, j, 0.0)))}
    a = [abs(float(w[j])) / max(float(np.abs(w).sum()), 1e-12) for w in W[R.first_oos:] if w is not None]
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "weight": float(np.mean(a)) if a else 0.0, "rows": _rows(R, runs, "原值（B0）"), "note": "只動 120 日相對強度，其餘依原比例補足；母池、續抱、成本相同。拿掉以後比較好，也只能登錄成新線再從零驗證。"}


def revrel(R, res: dict, h: str = "mid") -> dict:
    (rule, size), _, spec, view, W = base(R, res, h)
    F = list(R.B.factors)
    if "f_rev_rel" not in F or "f_rev_yoy" not in F:
        return {"status": STATUS, "error": "資料包缺營收因子"}
    a, b = F.index("f_rev_rel"), F.index("f_rev_yoy")
    runs = {k: run(R.B, view, w, spec, start_i=R.first_oos) for k, w in (("原式：減同業中位數（B0）", W), ("改用全市場年增排名", move(W, a, b)), ("拿掉營收疊加", scale(W, a, 0.0)))}
    from . import sectorlog as SL
    n = SL.summary((res.get("auto") or {}).get("sector_log"))
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": _rows(R, runs, "原式：減同業中位數（B0）"),
            "pit": {"days": n["days"], "text": f"用「當時的」產業分類重算：官方分類逐日紀錄累積 {n['days']} 天，滿四季才做，現在待證"},
            "note": "原式用今天的產業分類回算過去，公司改類等於偷看未來。全市場排名沒有這個問題，但它只是另一種作法，不是下界。"}


def _pct(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = np.full(len(x), np.nan)
    k = m & np.isfinite(x)
    if k.sum() >= 2:
        out[k] = avg_rank_cols(x[k][:, None].astype(float))[:, 0] / (k.sum() - 1)
    return out


def rebuild(B, size: int, drop: str | None = None) -> np.ndarray:
    """重建 KOSTO 母池（每月第一個換股日換一次），可以拿掉一項；剩下的權重照比例放大。回傳 [期, 股] 的成員遮罩。"""
    rules, F = list(B.meta["rules"]), list(B.factors)
    ks, adv = np.asarray(B.a["RANKS"][rules.index("KOSTO")]), np.asarray(B.a["RANKS"][rules.index("ADV")])
    U = B.a["U"]
    d = pd.DatetimeIndex(B.sig_dates).to_period("M")
    new = np.r_[True, d[1:] != d[:-1]]
    w = {k: v for k, v in PARTS.items() if k != drop}
    s = sum(w.values())
    out, cur = np.zeros(ks.shape, bool), None
    for i in range(len(ks)):
        if new[i] or cur is None:
            el = ks[i] >= 1
            sc = np.zeros(ks.shape[1])
            for k, v in w.items():
                x = np.where(adv[i] >= 1, -adv[i].astype(float), np.nan) if k == "流動性" else np.where(np.asarray(U[i, :, F.index(PART_COL[k])]) != 0, np.asarray(U[i, :, F.index(PART_COL[k])], float), np.nan)
                p = _pct(x, el)
                sc += v / s * np.where(np.isfinite(p), p, .5 if k == "獲利品質" else 0.0)
            v = np.where(el, sc, -np.inf)
            cur = np.zeros(ks.shape[1], bool)
            cur[np.argsort(-v, kind="stable")[: min(size, int(el.sum()))]] = True
        out[i] = cur
    return out


def k1(R, res: dict, h: str = "mid") -> dict:
    B = R.B
    F, rules = list(B.factors), list(B.meta["rules"])
    if not {"KOSTO", "ADV"} <= set(rules) or any(f not in F for f in PART_COL.values()):
        return {"status": STATUS, "error": "資料包缺 KOSTO 母池或它的組成"}
    (rule, size), _, spec, _, W = base(R, res, h)
    n = min(size if rule == "KOSTO" else 300, max(30, int(np.median((np.asarray(B.a["RANKS"][rules.index("KOSTO")])[R.first_oos:] >= 1).sum(1)) // 2)))          # 可交易的股票太少時縮小，不然每一項都在池裡，拿掉誰都沒差
    real = (np.asarray(B.a["RANKS"][rules.index("KOSTO")]) >= 1) & (np.asarray(B.a["RANKS"][rules.index("KOSTO")]) <= n)
    runs, share, ref = {}, {}, "重建的 KOSTO（四項都在）"
    base_m = rebuild(B, n)
    for nm, m in ((ref, base_m), *((f"拿掉{k}", rebuild(B, n, k)) for k in PARTS)):
        view = pool_view(B.a["U"], m, B.a["TRADE"])
        runs[nm] = run(B, view, W, spec, start_i=R.first_oos)
        share[nm] = float(np.mean([len(set(np.flatnonzero(a)) - set(np.flatnonzero(b))) / max(a.sum(), 1) for a, b in zip(m[R.first_oos:], base_m[R.first_oos:])]))
        del view
    rows = _rows(R, runs, ref)
    for r in rows:
        r["pool_changed"] = share[r["version"]]
    same = float(np.mean([(a & b).sum() / max(b.sum(), 1) for a, b in zip(base_m[R.first_oos:], real[R.first_oos:])]))
    return {"status": STATUS, "h": h, "pool": f"KOSTO{n}", "chosen": f"{rule}{size}", "rebuild_match": same, "rows": rows,
            "note": f"母池大小與下游分數（B0 的權重）不變，只換誰能進池。重建版和正式 KOSTO 母池平均有 {same:.0%} 的成員相同；低於 95% 時只看方向。母池公式裡沒有階段條件。"}


def k4(R, res: dict, h: str = "mid") -> dict:
    """集保四個級距各自扣掉現有訊號以後還剩多少；再另外扣掉法人買賣超，看是不是同一件事。標明有幾個不重疊期、能不能推論。"""
    from .evidence2 import partial_ic
    from .r349 import FAMILIES
    B, F = R.B, list(R.B.factors)
    x1 = list(B.meta.get("x1_factors") or [])
    (rule, size), _, _, view, _ = base(R, res, h)
    ci = [F.index(f) for f in FAMILIES["chip"][1] if f in F]
    inst = lambda i: view.Z[i][:, ci].mean(1)                                                                                          # noqa: E731
    rows = []
    for f, zh in HOLDERS.items():
        if f not in x1:
            rows.append({"級距": zh, "因子": f, "independent": 0})
            continue
        j = x1.index(f)
        u = lambda i, j=j: np.where(B.a["X1_U"][i, view.members[i], j] > 0, B.a["X1_U"][i, view.members[i], j].astype(float), np.nan)      # noqa: E731
        a, b = partial_ic(R, view, u, h, None), partial_ic(R, view, u, h, inst)
        rows.append({"級距": zh, "因子": f, **{k: a.get(k) for k in ("cover", "independent", "ic", "partial", "lo", "hi")}, "partial_ex_inst": b.get("partial")})
    weeks = max((int(x.get("independent") or 0) for x in rows), default=0)
    ok = weeks >= MIN_WEEKS
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": rows, "weeks": weeks, "ok": ok, "text": "" if ok else f"集保週資料只有 {weeks} 個不重疊期，不到 {MIN_WEEKS} 期，不推論；大戶與法人會重疊，級距也分不出是誰"}


def windows(B, top: int = 200) -> dict:
    """費半事件後的三段報酬。每個事件日只算一個數（同一天的股票先平均），區間用日期區塊；另列扣成本、成本加倍、拿掉最大的一天。"""
    from .benchwin import arrays as bench_arrays
    from .seatbook import COST_ETF, COST_STOCK, tradable_arrays
    from .xmarket import driver_returns
    X = driver_returns(B, ["SOX"])
    if "SOX" not in X:
        return {"status": STATUS, "error": "資料包沒有費半"}
    sox = X["SOX"].to_numpy(float)
    A, b = tradable_arrays(B), bench_arrays(B)
    G, O, Rr = A["GAP"], A["OC"], A["R"]
    bg, bo, br = (np.asarray(b[k], float) for k in ("gap", "oc", "r"))
    D = len(sox)
    liq = np.asarray(B.a["CAP"][-1], float)
    U = np.argsort(-np.nan_to_num(liq))[:top]
    past = np.zeros(D, bool)
    past[: D // 2] = True                                                                    # 前一半日子估連動，後一半才看事件，不用同一段資料估又驗
    k = past & np.isfinite(sox)
    beta = np.array([np.polyfit(sox[k & np.isfinite(G[:, j])], G[k & np.isfinite(G[:, j]), j], 1)[0] if (k & np.isfinite(G[:, j])).sum() >= 120 else np.nan for j in U])
    q = np.nanquantile(beta, (1 / 3, 2 / 3)) if np.isfinite(beta).sum() >= 30 else (np.nan, np.nan)
    grp = {"連動高的三分之一": U[beta >= q[1]], "中間": U[(beta >= q[0]) & (beta < q[1])], "連動低的三分之一": U[beta < q[0]]}
    hold = lambda oc, r, i: (1 + oc[i]) * np.prod(1 + np.nan_to_num(r[i + 1: i + HOLD]), axis=0) - 1                    # noqa: E731
    rows = []
    for ev, on in (("費半漲 1.5% 以上", sox >= SHOCK), ("費半跌 1.5% 以上", sox <= -SHOCK)):
        ds = [i for i in np.flatnonzero(on & ~past) if i + HOLD < D]
        for g, js in grp.items():
            if len(js) < 5:
                continue
            seg = {"昨收到開盤（已反映，賺不到）": [], "開盤到收盤": [], f"開盤起持有 {HOLD} 日": []}
            for i in ds:
                m = np.isfinite(G[i, js]) & np.isfinite(O[i, js])
                if m.sum() < 5:
                    continue
                f = m & A["buy"][i, js]                                                                             # 漲停開盤買不到的留現金
                seg["昨收到開盤（已反映，賺不到）"].append((G[i, js][m].mean() - bg[i], 0.0))
                fill = f.sum() / m.sum()
                seg["開盤到收盤"].append((np.where(f, O[i, js], 0.0)[m].mean() - bo[i], COST_STOCK * fill - COST_ETF))
                seg[f"開盤起持有 {HOLD} 日"].append((np.where(f, hold(O[:, js], Rr[:, js], i), 0.0)[m].mean() - hold(bo, br, i), COST_STOCK * fill - COST_ETF))
            for s, v in seg.items():
                v = np.array(v, float)
                if len(v) < 12:
                    rows.append({"事件": ev, "群": g, "段": s, "事件日數": len(v), "狀態": "事件日不到 12 天，不推論"})
                    continue
                x, c = v[:, 0], v[:, 1]
                t = "昨收" not in s
                lo, hi = block_ci(x - c if t else x, HOLD if "持有" in s else 1, overlap="持有" in s)
                keep = np.argsort(-np.abs(x))[1:]
                rows.append({"事件": ev, "群": g, "段": s, "事件日數": len(v), "毛差": float(x.mean()), "費後差": float((x - c).mean()) if t else None, "90%下": lo, "90%上": hi, "成本加倍後": float((x - 2 * c).mean()) if t else None, "拿掉最大一天": float((x[keep] - (c[keep] if t else 0)).mean()), "狀態": "可以交易的一段" if t else "只能解釋，不能交易"})
    return {"status": STATUS, "rows": rows, "from": str(pd.DatetimeIndex(B.days)[D // 2].date()), "note": "和同一段時間的 0050 比，兩邊都扣成本。開盤到真正成交那幾分鐘需要分時資料，日線算不出來，所以沒有這一欄。公司消息還沒有可靠的時點庫，不給文字情緒任何分數。"}


ALL = {"rs120": lambda R, r, h: rs120(R, r, h), "revrel": lambda R, r, h: revrel(R, r, h), "k1": lambda R, r, h: k1(R, r, h), "k4": lambda R, r, h: k4(R, r, h), "windows": lambda R, r, h: windows(R.B)}


def run_all(R, res: dict, log=lambda *_: None, h: str = "mid") -> dict:
    out = {"status": STATUS, "primary": h, "synthetic": bool(R.B.meta.get("synthetic")), "errors": {}}
    for k, fn in ALL.items():
        try:
            out[k] = fn(R, res, h)
        except Exception as e:  # noqa: BLE001
            out["errors"][k] = f"{type(e).__name__}: {e}"
            log(f"研究證據 {k} 失敗：{e}")
    return out


def tables(ev: dict) -> dict[str, pd.DataFrame]:
    """報告用：ablation_real.csv（相對強度、營收疊加、KOSTO 母池、集保級距）、event_windows.csv。"""
    rows = []
    for k, nm in (("rs120", "120 日相對強度"), ("revrel", "營收相對同業"), ("k1", "KOSTO 母池逐項移除")):
        x = ev.get(k) or {}
        rows += [{"試驗": nm, "資料": "合成" if ev.get("synthetic") else "真實", "母池": x.get("pool"), **r} for r in x.get("rows") or []] or [{"試驗": nm, "version": x.get("error") or (ev.get("errors") or {}).get(k) or "沒有結果"}]
    x = ev.get("k4") or {}
    rows += [{"試驗": "集保級距", "資料": "合成" if ev.get("synthetic") else "真實", "version": r["級距"], **{k: r.get(k) for k in ("cover", "independent", "ic", "partial", "partial_ex_inst", "lo", "hi")}, "note": x.get("text", "")} for r in x.get("rows") or []]
    out = {"ablation_real": pd.DataFrame(rows)}
    if (ev.get("windows") or {}).get("rows"):
        out["event_windows"] = pd.DataFrame(ev["windows"]["rows"])
    return out
