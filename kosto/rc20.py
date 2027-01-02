"""v3.54.0 重新競爭（RC20）的總流程：一次跑完三個期間的全部參賽者、四種用途的貢獻、消融、交互作用、門檻、配置、壓力，再用內外層與家族檢定決定誰能留下。

結論只有兩種：TEST_OUTER_ONLY（通過內層，只代表可以進外層）與 KEEP_CONTROL（維持 B0R，不新增資金）。跑在合成資料上時，每一張表都標「合成」，不是績效。
所有歷史都是看過的，只能決定「下一條要封存誰」；能放行的只有 SINCE 以後每天事前封存、到期不重疊的名單。B0 與可用部位上限不受這裡影響。
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import rc20_ledger as L
from . import rc20_validate as V
from . import rc20_weights as W
from .rc20_replay import OVERLAY, Arena, hindsight_share
from .signals20 import BLOCKED, HINDSIGHT, MACRO, THEME_ZH, THEMES

SPEC_ID, SINCE = "RC23-358-1", "2026-12-30"
ZH_H = {"short": "短線", "mid": "中線", "long": "長線"}
ROLES = {"rank": "選股排名", "timing": "進出場", "risk": "市場風險", "alloc": "資金分配"}
STATUS = "歷史重播，全部看過；只能決定下一條要封存誰，不能放行資金"
NAME = {"B0R": ("現行模型（修正資料）", "對照"), "CORE": ("十因子核心", "對照"), "FIX.EQ6": ("六組等權", "固定比例"), "FIX.EW9": ("九個主題等權", "固定比例"), "FIX.DEV": ("開發期重選（寫死）", "2025 年底前的真實資料定的"), "OPEN.LEAGUE": ("全部因子重選（照登錄方向）", "重新競爭"),
        "OPEN.FREE": ("全部因子重選（不預設方向）", "重新競爭"), "OPEN.MV9": ("九個主題重新配重", "重新競爭"), "OPEN.SEARCH": ("主題比重搜尋", "重新競爭"), "OPEN.TREE": ("決策樹（會抓交互作用）", "重新競爭"), "OPEN.ENS": ("四種方法平均", "重新競爭"),
        "B0R.DN": ("現行模型＋大跌減半", "避險規則"), "B0R.C2": ("現行名單，同產業最多 2 檔", "分散"), "FIX.R22S": ("短線・便宜又有成長，不追高", "分工"), "FIX.R22SM": ("短線・追強勢", "分工"), "FIX.R22M": ("中線・營收變好＋接近新高", "分工"),
        "FIX.R22L": ("長線・營收變好＋趨勢", "分工"), "FIX.R22LP": ("長線・同上，等拉回", "分工"), "FIX.R23M": ("中線・營收＋品質，12 檔分散", "分散"), "POOL_EW": ("同母池全部等權", "診斷對照"), "0050X": ("0050 扣掉台積電", "診斷對照"), "SPEC.ORTHO": ("多週期規格（正交化＋收縮）", "另一份規格"), "SPEC.ORTHO.CB": ("多週期規格＋熔斷", "另一份規格")}


def name_of(k: str) -> str:
    if k.endswith("+R"):
        return name_of(k[:-2]) + "＋大盤降水位"
    if k.startswith(("RC20.", "RC21.")):
        t = {"C": "籌碼", "K": "KOSTO", "X": "美股衝擊", "N": "盈餘意外", "S": "替代意外"}
        on = [f"{t[k[5 + 2 * j]]}{'半額' if k[6 + 2 * j] == '1' else '全額'}" for j in range(4) if k[6 + 2 * j] != "0"]
        return "核心＋" + "、".join(on)
    return NAME.get(k, (k, ""))[0]


SEEN_TO = {"FIX.DEV": "2025-12-24", "B0R.C2": "2026-12-31", **{f"FIX.{k}": "2026-12-31" for k in (*W.R22, *W.R23)}}      # 設計時看過的最後一天（RC23-13）；沒列的是登錄前就寫死、沒用過選股報酬的規則


def unseen(k: str, t) -> bool:
    """這個參賽者能不能參加「從 t 那天開始」的外層驗證：只有設計時沒看過的那段才算。過了看過的日子，它就有合法的路可以走，不會永遠被擋。"""
    d = SEEN_TO.get(k[:-2] if k.endswith("+R") else k)
    return d is None or pd.Timestamp(t) > pd.Timestamp(d)


def group_of(k: str) -> str:
    return "加大盤降水位" if k.endswith("+R") else "審查者網格" if k.startswith("RC20.") else "無共識替代" if k.startswith("RC21.") else NAME.get(k, ("", "其他"))[1]


def _rp(s: np.ndarray) -> np.ndarray:
    from .optimize import avg_rank_cols
    return (avg_rank_cols(np.asarray(s, float)[:, None])[:, 0] + .5) / max(len(s), 1) - .5 if len(s) else np.zeros(0)


def spec_of(k: str) -> str | None:
    from .rc20_daily import entrant_spec
    return entrant_spec(k)


# ------------------------------------------------------------------ 參賽者
def entrants(A: Arena, h: str, log=lambda *_: None, light: bool = False) -> dict:
    """{代號: {scores, plan 的設定, weights, added}}。light＝只要固定權重與每日封存用的那幾條。"""
    mem, _ = A.Z(h)
    out: dict = {}
    s, w, g = A.b0r(h)
    out["B0R"] = {"scores": s, "kw": {"no_new": g, "expo": A.b0_expo(h)}, "w": w}
    out["B0R.DN"] = {"scores": s, "kw": {"no_new": g, "expo": A.b0_expo(h) * np.where(A.down60(), .5, 1.0), "residual": "cash"}, "w": w, "added": 0.0}      # v3.55.0 0050 近 60 日跌超過 5% → 個股減半留現金；真實淨值上代價最小的避險規則
    en = enabled(A, h)
    des = dict(W.designs(h, en))
    out["CORE"] = {"scores": A.linear(h, des[W.ZERO]["coeff"]), "w": des[W.ZERO]["coeff"], "added": 0.0}
    want = [k for k in des if k != W.ZERO and (not light or k in ("C1K1X0N0", "C1K0X0N0", "C0K1X0N0"))]
    for k in want:
        out[f"RC20.{k}"] = {"scores": A.linear(h, des[k]["coeff"]), "w": des[k]["coeff"], "added": 1 - des[k]["core"], "preopen": k[5] != "0"}
    if not light and set(W.SUB) <= set(A.ix):                                                                       # 沒有共識時的替代線：每一格都把盈餘意外換成季節意外＋營收跳升
        for k, v in W.designs(h, en.replace("N", "") + "N", sub=True):
            if k[7] != "0":
                out[f"RC21.{k}"] = {"scores": A.linear(h, v["coeff"]), "w": v["coeff"], "added": 1 - v["core"], "preopen": k[5] != "0"}
    elif set(W.SUB) <= set(A.ix):                                                                                   # 每日封存只要登錄的那一條
        v = dict(W.designs(h, "CKN", sub=True))["C1K1X0S1"]
        out["RC21.C1K1X0S1"] = {"scores": A.linear(h, v["coeff"]), "w": v["coeff"], "added": 1 - v["core"], "preopen": False}
    have = {f for f in A.cols if f != "X_postopen"}
    ew = W.flat(W.nine(h), have)
    out["FIX.EW9"] = {"scores": A.linear(h, ew), "w": ew, "added": 1.0}
    out["FIX.DEV"] = {"scores": A.linear(h, W.DEV[h]), "w": W.DEV[h], "added": 1.0, "seen": True}               # 權重看過開發期：不進外層挑選、不當冠軍，只看 DEV_FROM 以後和前瞻
    out["B0R.C2"] = {"scores": s, "kw": {"no_new": g, "expo": A.b0_expo(h), "max_sector": W.CAP22}, "w": w, "added": 0.0}                     # v3.57.0 只加「同產業最多 2 檔」，其他都和現行一樣
    for k, v in W.R22.items():                                                                                      # v3.57.0 短中長線分工：權重看過全部歷史，不進挑選，只看前瞻與盲走
        if h in v and set(v[h]) <= set(A.ix):
            out[f"FIX.{k}"] = {"scores": A.linear(h, v[h]), "w": v[h], "kw": {"max_sector": W.CAP22}, "added": 1.0, "seen": True}
    for k, v in W.R23.items():                                                                                      # v3.58.0 同上；檔數與連動上限不同
        if h in v and set(v[h]) <= set(A.ix):
            out[f"FIX.{k}"] = {"scores": A.linear(h, v[h]), "w": v[h], "kw": dict(W.SHAPE23), "added": 1.0, "seen": True}
    if not light:
        q = W.flat(W.SIX, have)
        out["FIX.EQ6"] = {"scores": A.linear(h, q), "w": q, "added": 1.0}
    for k in ("LEAGUE", "FREE"):
        w = A.learned(h, k)
        out[f"OPEN.{k}"] = {"scores": A.linear(h, w), "w": w, "added": 1.0, "fallback": sum(x["fallback"] for x in A.last_fit)}
        use = np.array([1.0 if x is None else 1 - W.cash_share(x) for x in w])
        if k == "LEAGUE" and (use < 1 - 1e-9).any():                                                                 # 只有一兩個主題有證據：其餘留現金，不集中（RC21）
            out[f"OPEN.{k}"]["kw"] = {"expo": use, "residual": "cash"}
    s, hist, edge, cats = A.ortho(h)
    cst = _round_trip(A, h)
    out["SPEC.ORTHO"] = {"scores": s, "kw": {"edge": (edge, cst, W.NTZ[h])}, "cats": dict(zip(cats, (float(x) for x in hist[-1]))) if hist[-1] is not None else {}, "added": 1.0}
    if light:
        return out
    T = A.themes(h)
    m9 = A.mv9(h, T, mem)
    out["OPEN.MV9"] = {"scores": [None if x is None else T[i] @ x for i, x in enumerate(m9)], "themes": dict(zip(THEMES, map(float, m9[-1]))), "added": 1.0}
    sw, tried = A.search(h, T, mem, np.full(len(THEMES), 1 / len(THEMES)))
    out["OPEN.SEARCH"] = {"scores": [None if x is None else T[i] @ x for i, x in enumerate(sw)], "themes": dict(zip(THEMES, map(float, sw[-1]))), "added": 1.0, "tried": tried}
    ts, info = A.tree(h)
    imp = {A.cols[j]: float(v) for j, v in enumerate(info["importance"]) if v > 0}
    out["OPEN.TREE"] = {"scores": ts, "importance": dict(sorted(imp.items(), key=lambda z: -z[1])[:20]), "pairs": [{"a": a, "b": b, "n": n} for (a, b), n in info["pairs"].items()], "added": 1.0}
    parts = [out[k]["scores"] for k in ("OPEN.LEAGUE", "OPEN.FREE", "FIX.EW9", "OPEN.TREE")]
    out["OPEN.ENS"] = {"scores": [None if any(p[i] is None for p in parts) else np.mean([_rp(p[i]) for p in parts], axis=0) for i in range(A.S)], "added": 1.0}
    s, hist, edge, cats = A.ortho(h, breaker=True)
    out["SPEC.ORTHO.CB"] = {"scores": s, "kw": {"edge": (edge, cst * 1.0, W.NTZ[h])}, "cats": dict(zip(cats, (float(x) for x in hist[-1]))) if hist[-1] is not None else {}, "added": 1.0}
    ex = A.risk_expo()
    for k in OVERLAY:
        if k in out:
            kw = dict(out[k].get("kw") or {})
            kw["expo"] = ex * np.asarray(kw.get("expo", 1.0))
            kw["residual"] = "cash"
            out[f"{k}+R"] = {**out[k], "kw": kw}
    log(f"  {ZH_H[h]}：{len(out)} 個參賽者")
    return out


def enabled(A: Arena, h: str) -> str:
    """這一份資料真的跑得了哪些模組：C、K 一定有；X 要有美股行情；N 要有公告前就存在的共識（kosto/rc20_events.py）。"""
    return "CK" + ("X" if A.xs.get(h) is not None else "") + ("N" if "N_earnings" in A.ix else "")


def pool_ew(A: Arena, h: str, mem: list, start: int | None = None) -> dict:
    """同一個母池全部等權、同樣的換股節奏：模型沒贏它＝選股沒有用。檔數太多，不計低消與參與率（對對照有利），其他成本照算。"""
    pl = [None if i < A.start or not len(m) else (np.asarray(m, int), np.full(len(m), 1.0 / len(m)), 0.0) for i, m in enumerate(mem)]
    return L.simulate(A.M, pl, A.H[h], A.step, A.start, A.capital, L.replace(A.cost, min_fee=0.0, participation=1.0, exit_participation=1e9, lot=1, odd=1.0), band=.25)


def ex_tsmc(A: Arena, ref: dict) -> dict | None:
    """0050 扣掉台積電以後的報酬（含息、不計成本）：台積電占比＝前一個換股日前 50 大市值的占比，不是官方成分權重。只拿來分辨「輸給一檔權值股」還是「選股沒有用」。"""
    if "2330" not in A.M.tickers or "MCAP" not in A.B.a:
        return None
    j, mc = A.M.tickers.index("2330"), np.nan_to_num(np.asarray(A.B.a["MCAP"], float))
    top = np.sort(mc, axis=1)[:, ::-1][:, :50].sum(1)
    w = np.where(top > 0, mc[:, j] / np.where(top > 0, top, 1), 0.0)
    e0, D = ref["e0"], len(A.M.br)
    i = np.clip(np.searchsorted(A.pos, np.arange(e0, D), side="left") - 1, 0, A.S - 1)
    wt = np.clip(w[i], 0, .9)
    r = (A.M.br[e0:] - wt * np.nan_to_num(A.M.R[e0:, j])) / (1 - wt)
    nav = np.cumprod(1 + r)
    return {"nav": nav, "e0": e0, "days": A.M.days[e0:], "modes": {m: nav for m in L.MODES[1:]}, "cost": {k: 0.0 for k in ("fee", "tax", "spread", "impact")}, "traded": 0.0, "traded_d": np.zeros(D - e0), "n": {k: 0 for k in ("orders", "seats", "unfilled", "partial", "late_sell")},
            "stock": 0.0, "etf": 1.0, "idle": 0.0, "capital": A.capital, "min_cash": 0.0, "tsmc_weight": float(wt.mean())}


def _round_trip(A: Arena, h: str) -> np.ndarray:
    """[期, 檔] 換一檔要付的來回成本（比例）。"""
    y = np.asarray(A.B.a["FWD"][{"short": 0, "mid": 1, "long": 2}[h]], float)
    return np.nan_to_num(y - A.net_label(h), nan=.01)


# ------------------------------------------------------------------ 主流程
def _vec(x: dict) -> np.ndarray:
    return np.stack([L.rets(x, m) for m in L.MODES], axis=1)


def horizon(A: Arena, h: str, log, t0, budget: float) -> dict:
    """一個期間的完整競賽。budget＝還能用幾秒；不夠就少做後面的診斷，主表一定做完。"""
    mem, _ = A.Z(h)
    E = entrants(A, h, log)
    run, ids = {}, list(E)
    for k in ids:
        pl, pk = A.plan(h, E[k]["scores"], mem, **(E[k].get("kw") or {}))
        E[k]["plans"], E[k]["picks"] = pl, pk
        run[k] = A.play(h, pl)
    run["0050"] = L.buy_hold(A.M, A.start, A.capital, A.cost)
    order = [*V.CONTROLS, *[k for k in ids if k not in V.CONTROLS]]
    a = np.stack([_vec(run[k]) for k in order], axis=1)
    days = run["B0R"]["days"]
    turn = np.array([run[k]["traded"] for k in order])
    added = {k: E[k].get("added", 0.0) for k in E}
    Lb = V.BLOCK[h]
    fam = V.family(h, order, a)
    fp = {r["id"]: r for r in fam.get("rows", [])}
    full = V.screen(h, order, a, added, turn, B=3000)
    fr = {r["id"]: r for r in full["rows"]}
    sig0 = pd.DatetimeIndex(A.B.sig_dates)[0]
    td = np.stack([run[k]["traded_d"] for k in order], axis=1)
    learned = [k for k in order if k in V.CONTROLS or not k.startswith(("RC20.", "RC21.", "FIX."))]
    nets = {nm: nested(A, h, order, a, run, E, td, added, days, sig0, mt, inner, step, only) for nm, mt, inner, step, only in
            (("嚴格：至少三年訓練", 3, 3, 12, None), ("寬鬆：至少兩年訓練", 2, 3, 12, None), ("學習型：兩年訓練、兩年內層、每半年往前", 2, 2, 6, learned))}
    try:
        nets["固定權重：不需要訓練"] = fixed_track(A, h, mem, E, added, sig0, run)
    except Exception as e:  # noqa: BLE001
        log(f"  {ZH_H[h]} 固定權重那一軌失敗：{type(e).__name__}: {e}")
    diag = {"POOL_EW": pool_ew(A, h, mem), "0050X": ex_tsmc(A, run["B0R"])}
    rows = []
    for j, k in enumerate(order):
        st = L.stats(run[k], run["0050"])
        rows.append({"id": k, "name": name_of(k) if k != "0050" else "0050 買進持有", "group": group_of(k) if k != "0050" else "對照", **st, **({} if k == "B0R" else {f"b0r_{q}": v for q, v in V.paired(a[:, j, 0], a[:, 0, 0], Lb).items()}),
                     "inner_ok": fr.get(k, {}).get("ok"), "why": fr.get(k, {}).get("why"), "lower": fr.get(k, {}).get("lower"), "family_ok": fp.get(k, {}).get("ok"), "p_family": max((v for q, v in fp[k].items() if q.startswith("p_")), default=None) if k in fp else None,
                     "yearly": _yearly(days, a[:, j, 0]), "preopen": bool(E.get(k, {}).get("preopen")), "min_cash": run[k].get("min_cash")})
    out_diag = []
    for k, x in diag.items():
        if x is None:
            continue
        r = L.rets(x)
        out_diag.append({"id": k, "name": name_of(k), **L.stats(x, run["0050"]), "beaten_by": [q for j, q in enumerate(order) if j > 2 and np.log1p(a[:, j, 0]).mean() > np.log1p(r).mean()].__len__(), "candidates": len(order) - 3,
                         "vs": {q: V.paired(a[:, order.index(q), 0], r, Lb, B=1000) for q in ("B0R", "CORE")}, **({"tsmc_weight": x["tsmc_weight"]} if "tsmc_weight" in x else {})})
    out = {"h": h, "status": STATUS, "synthetic": bool(A.B.meta.get("synthetic")), "pool": f"{A.pool[h][0]}{A.pool[h][1]}", "days": len(days), "start": str(days[0].date()), "end": str(days[-1].date()), "rows": rows, "screen": {k: v for k, v in full.items() if k != "rows"}, "nested": nets,
           "family": {k: v for k, v in fam.items() if k != "rows"}, "pbo": V.pbo(a[:, 3:, 0]), "cpcv": V.cpcv(a[:, [j for j, k in enumerate(order) if unseen(k, days[0])], 0], A.H[h]), "diag": out_diag, "enabled": enabled(A, h), "ledger": {"lot": A.cost.lot, "min_cash": float(min(run[k].get("min_cash", 0.0) for k in ids))}, "tried": len(order) - 1 + int(E.get("OPEN.SEARCH", {}).get("tried", 0)), "blocked_designs": _blocked(h, A)}
    out["weights"] = {k: _weights_now(A, E[k]) for k in E if not k.endswith("+R")}
    out["latest"] = {k: [A.M.tickers[j] for j in (E[k]["picks"][-1] or [])] for k in E}
    lead = [r["id"] for r in sorted(full["rows"], key=lambda r: -r["lower"]) if not r["id"].endswith("+R") and unseen(r["id"], days[0])][:2] or ["CORE"]
    out["lead"] = lead
    primary = f"RC20.{W.PRIMARY[1]}" if h == W.PRIMARY[0] else "RC20.C1K1X0N0"
    keep = list(dict.fromkeys(["B0R", "0050", "CORE", primary, "SPEC.ORTHO", "FIX.EW9", *lead]))
    out["curves"] = _curves(days, {k: run[k]["nav"] for k in keep if k in run})
    q = np.asarray(days > pd.Timestamp(W.DEV_FROM))
    if "FIX.DEV" in run and q.sum() >= 20:
        x, y = (np.log1p(a[q, order.index(k), 0]) for k in ("FIX.DEV", "B0R"))
        out["dev_line"] = {"from": W.DEV_FROM, "n": int(q.sum()), "sum": float(np.expm1(x.sum())), "sum_b0r": float(np.expm1(y.sum())), "sum_0050": float(np.expm1(np.log1p(a[q, order.index("0050"), 0]).sum())), **{f"d_{k}": v for k, v in V.paired(a[q, order.index("FIX.DEV"), 0], a[q, 0, 0], V.BLOCK[h]).items()}}
    left = lambda: budget - (time.time() - t0)                                                                      # noqa: E731
    steps = (("contrib", lambda: contrib(A, h, E["B0R"], run["B0R"], mem)), ("grid", lambda: grid_effects(run, h)), ("ablation", lambda: ablation(A, h, E, run, mem, primary)), ("cross", lambda: cross(A, h, mem, run["CORE"])),
             ("layers", lambda: layers(A, h, E, run, mem)), ("stress", lambda: stress(A, h, E, run, list(dict.fromkeys(["B0R", "CORE", primary, "SPEC.ORTHO", *lead])))), ("luck", lambda: luck(A, h, run, mem, lead)), ("capacity", lambda: capacity(A, h, E, ["B0R", primary, *lead[:1]])),
             ("swap", lambda: swap_detail(A, h, E, "B0R", lead[0])), ("defense", lambda: defense(h, run, E)), ("states", lambda: states(A, run, list(dict.fromkeys(["B0R", "0050", "CORE", primary, "SPEC.ORTHO", *lead])))),
             ("placebo", lambda: placebo(A, h, E, run, mem)))
    out["errors"], out["skipped"] = {}, []
    for nm, fn in steps:
        if left() < 5:
            out["skipped"].append(nm)
            continue
        try:
            out[nm] = fn()
        except Exception as e:  # noqa: BLE001
            out["errors"][nm] = f"{type(e).__name__}: {e}"
            log(f"  {ZH_H[h]} {nm} 失敗：{e}")
    out["_plans"] = {k: E[k]["plans"] for k in dict.fromkeys(("B0R", "CORE", "RC20.C1K1X0N0", "SPEC.ORTHO", lead[0])) if k in E}
    out["_nav"] = pd.DataFrame({"日期": [str(d.date()) for d in days], **{k: run[k]["nav"] for k in order}})
    return out


def nested(A, h, order, a, run, E, td, added, days, sig0, min_train, inner: int = 3, step: int = 12, only=None, controls=V.CONTROLS, start: int | None = None, plans=None) -> dict:
    """每一個外層年度：只用前幾年挑，凍結，拿下一年驗；把每次挑中的計畫接成一本連續的帳。
    v3.55.0（RC21 P0-6）：平手時看換手，只能用內層那幾年真的成交多少（td），不能用全期的。only＝只讓這些路徑參加。"""
    sig = pd.DatetimeIndex(A.B.sig_dates)
    kp = [j for j, k in enumerate(order) if only is None or k in only]
    order, a, td = [order[j] for j in kp], a[:, kp], td[:, kp]
    P = plans or {k: E[k]["plans"] for k in E if "plans" in E[k]}
    det: list = []
    win, picks, base = V.years(days, sig0, min_train, inner, step, det, exact=not A.B.meta.get("synthetic")), [], controls[0]
    plan = list(P[base]) if base in P else None
    for (t0, t1, t2, whole), dt in zip(win, det):
        m = np.asarray((days >= t0) & (days < t1))
        js = [j for j, k in enumerate(order) if j < 3 or k in controls or unseen(k, t1)]                       # 外層那一年要在每個參賽者「看過的日子」之後
        z = V.screen(h, [order[j] for j in js], a[m][:, js], added, td[m][:, js].sum(0), B=2000, controls=controls)
        o = np.asarray((days >= t1) & (days < t2))
        if not o.any() or z["action"] == "TOO_SHORT":
            continue
        ch = z["selected"]
        if plan is not None and ch in P:
            for i in np.flatnonzero((sig >= t1) & (sig < t2)):
                plan[i] = P[ch][i]
        best = z.get("best_point") or order[2]
        r = {k: float(np.expm1(np.log1p(a[o, order.index(k), 0]).sum())) for k in dict.fromkeys([*controls, ch, best])}
        if "B0R" not in r and "B0R" in run:                                                                  # 固定權重那一軌：2021 年以後才有現行模型可比
            q = np.isin(days, run["B0R"]["days"]) & o
            if q.sum() == o.sum():
                b = pd.Series(L.rets(run["B0R"]), index=run["B0R"]["days"]).reindex(days[o]).to_numpy()
                r["B0R"] = float(np.expm1(np.log1p(b).sum()))
        rk = np.log1p(a[o][:, [j for j in js if j >= 3], 0]).sum(0)
        rest = [order[j] for j in js if j >= 3]
        picks.append({"inner": f"{t0.date()}～{(t1 - pd.Timedelta(days=1)).date()}", "outer": f"{t1.date()}～{(t2 - pd.Timedelta(days=1)).date()}", "whole": whole, "n": int(o.sum()), "action": z["action"], "selected": ch, "best_point": best, "best_point_why": next((q["why"] for q in z["rows"] if q["id"] == best), ""), "ret": r,
                      "calendar_complete": dt["calendar_complete"], "data_complete": bool(np.isfinite(a[o]).all()), "labels_complete": bool(t2 <= days[-1] + pd.Timedelta(days=1)), "check": dt["why"], "basis": dt["basis"],
                      "best_rank": float((rk < rk[rest.index(best)]).mean()) if best in rest else None, "barred": [k for j, k in enumerate(order) if j not in js]})
    full = sum(p["whole"] for p in picks)
    apart = len({p["outer"][:4] for p in picks if p["whole"]}) if step < 12 else full                        # 每半年往前的窗會重疊：獨立的年度數另外算
    out = {"min_train": min_train, "inner": inner, "step": step, "controls": list(controls), "candidates": len(order) - 3, "windows": picks, "whole_windows": full, "separate_years": apart, "enough": apart >= 3, "spec": spec_of(picks[-1]["selected"]) if picks else None, "synthetic": bool(A.B.meta.get("synthetic"))}
    if picks and plan is not None and any(p["selected"] != base for p in picks):
        x = L.simulate(A.M, plan, A.H[h], A.step, A.start if start is None else start, A.capital, A.cost)
        o = np.asarray(days >= win[0][1])
        y = L.rets(x)
        out["joined"] = {k: V.paired(y[o], a[o, order.index(k), 0], V.BLOCK[h]) for k in controls}
    zh = "現行模型" if base == "B0R" else name_of(base)
    out["text"] = "資料還不夠做任何一個外層年度" if not picks else ((f"每一年都沒有候選通過，全部維持{zh}" if all(p["selected"] == base for p in picks) else "、".join(f"{p['outer'][:7]} 選到 {name_of(p['selected'])}" for p in picks))
                                                                       + ("" if out["enough"] else f"；完整外層年度只有 {apart} 個，不到三個，不能談跨年穩定"))
    return out


def fixed_track(A, h: str, mem: list, E: dict, added: dict, sig0, run: dict) -> dict:
    """固定權重的候選不需要訓練，從第一個換股日就能開始（RC21 兩份審查都要求）：先用前三年當內層，之後每年一個外層。
    現行模型要兩年訓練、2021 年才有，所以內層的對照改用同母池等權、0050、十因子核心；2021 年以後另外列出現行模型。"""
    ids = ["CORE", *[k for k in E if k.startswith(("RC20.", "RC21.", "FIX.")) and k != "CORE" and not k.endswith("+R") and isinstance(E[k].get("w"), dict)]]
    st0 = A.start
    first = next((i for i, m in enumerate(mem) if len(m) >= 30), st0)
    if first >= st0:
        return {"windows": [], "whole_windows": 0, "separate_years": 0, "enough": False, "text": "母池一開始就和現行模型同一天，沒有更早的歷史", "controls": ["POOL_EW", "0050", "CORE"]}
    try:
        A.start = first
        P, R = {}, {}
        for k in ids:
            P[k] = A.plan(h, A.linear(h, E[k]["w"]), mem)[0]
            R[k] = A.play(h, P[k])
        R["POOL_EW"], R["0050"] = pool_ew(A, h, mem), L.buy_hold(A.M, first, A.capital, A.cost)
        order = ["POOL_EW", "0050", "CORE", *[k for k in ids if k != "CORE"]]
        a, td, days = np.stack([_vec(R[k]) for k in order], axis=1), np.stack([R[k]["traded_d"] for k in order], axis=1), R["CORE"]["days"]
        out = nested(A, h, order, a, run, {k: {} for k in order}, td, added, days, sig0, 0, 3, 12, None, ("POOL_EW", "0050", "CORE"), first, P)
        out["from"] = str(days[0].date())
        yr = {k: _yearly(days, a[:, order.index(k), 0]) for k in ("POOL_EW", "0050", "CORE", "RC20.C1K1X0N0") if k in order}
        out["yearly"] = yr
        return out
    finally:
        A.start = st0


def _yearly(days, r) -> dict:
    s = pd.Series(np.log1p(r), index=pd.DatetimeIndex(days))
    return {str(y): float(np.expm1(v)) for y, v in s.groupby(s.index.year).sum().items()}


def _curves(days, nav: dict, every: int = 5) -> dict:
    ix = np.unique(np.r_[np.arange(0, len(days), every), len(days) - 1])
    return {"days": [str(days[i].date()) for i in ix], "nav": {k: [round(float(v[i]), 5) for i in ix] for k, v in nav.items()}}


def _weights_now(A, e) -> dict:
    """最新一期的權重（絕對值合計 100），以及九個主題各占多少。學習型沒有直線權重的，給主題比重或重要度。"""
    w = e.get("w")
    if isinstance(w, list):
        v = next((x for x in reversed(w) if x is not None), None)
        w = {A.cols[j]: float(v[j]) for j in np.flatnonzero(np.abs(v) > 1e-9)} if v is not None else {}
    out = {}
    if w:
        s = sum(abs(v) for v in w.values()) or 1.0
        w = dict(sorted(((f, 100 * v / s) for f, v in w.items()), key=lambda z: -abs(z[1])))
        out = {"factors": w, "themes": {t: float(sum(abs(v) for f, v in w.items() if A.theme[A.ix[f]] == t)) for t in THEMES}, "n": len(w), "top3": float(sum(sorted(map(abs, w.values()))[-3:])), "hindsight": 100 * hindsight_share(w)}
        zc = lambda ts: float(sum(out["themes"][t] for t in ts))                                                    # noqa: E731
        out["chip_total"] = zc(("chip", "kosto"))
    if e.get("themes"):
        out["themes"] = {k: 100 * v for k, v in e["themes"].items()}
    for k in ("cats", "importance", "pairs", "fallback", "tried"):
        if e.get(k) is not None:
            out[k] = e[k]
    return out


def _blocked(h, A) -> dict:
    n, en = len(dict(W.designs(h))), enabled(A, h)
    ok = len(dict(W.designs(h, en)))
    sub = sum(k[7] != "0" for k, _ in W.designs(h, en.replace("N", "") + "N", sub=True)) if set(W.SUB) <= set(A.ix) else 0
    return {"all": n, "run": ok, "blocked": n - ok, "substitute": sub, "enabled": en, "why": "" if ok == n else ("" if "N" in en else "盈餘意外（N）沒有公告前的共識快照，BLOCKED_DATA；另外跑替代線 " + str(sub) + " 組") + ("" if A.xs.get(h) is not None or h == "long" else "；美股衝擊（X）缺行情")}


# ------------------------------------------------------------------ 診斷：九個主題 × 四種用途
def contrib(A, h, e, ref, mem) -> dict:
    """每個主題單獨接到同一個 B0R 上，一次只動一件事：
    選股排名＝分數 85% 原來的、15% 這個主題；進出場＝這個主題在池內最差兩成不新買、最差一成不續抱；
    市場風險＝這個主題的大盤指標落在自己歷史最差兩成時，個股減半留現金；資金分配＝同樣八檔，照這個主題的高低分錢。"""
    T, s0, kw = A.themes(h), [None if s is None else _rp(s) for s in e["scores"]], dict(e.get("kw") or {})
    r0, S0 = L.rets(ref), L.stats(ref)
    N = A.M.R.shape[1]
    rows = []
    for k, t in enumerate(THEMES):
        mix = [None if s is None else .85 * s + .15 * T[i][:, k] for i, s in enumerate(s0)]
        nn, dr = np.zeros((A.S, N), bool), np.zeros((A.S, N), bool)
        for i, m in enumerate(mem):
            nn[i, m], dr[i, m] = T[i][:, k] <= -.3, T[i][:, k] <= -.4
        bad = A.macro_bad(k)
        ex = np.where(bad, .5, 1.0) * np.asarray(kw.get("expo", 1.0))
        base_nn = kw.get("no_new")
        jobs = {"rank": (mix, {}), "timing": (e["scores"], {"no_new": nn if base_nn is None else nn | base_nn, "drop": dr}), "risk": (e["scores"], {"expo": ex, "residual": "cash"}), "alloc": (e["scores"], {"alloc": "seat", "seat_score": [t_[:, k] for t_ in T]})}
        for role, (sc, add) in jobs.items():
            x = A.play(h, A.plan(h, sc, mem, **{**kw, **add})[0])
            st, d = L.stats(x), V.paired(L.rets(x), r0, V.BLOCK[h], B=1000)
            row = {"theme": t, "role": role, "diff": d["diff"], "lo": d.get("lo"), "hi": d.get("hi"), "p": d.get("p"), "mdd": st["mdd"] - S0["mdd"], "es5": st["es5"] - S0["es5"], "cost": st["cost_yr"] - S0["cost_yr"], "used": float(bad[A.start:].mean()) if role == "risk" else None}
            if role == "risk" and bad[A.start:].any():                                                              # 減碼本身就會降低波動：和「一直少投入同樣多」比，才知道時機準不準
                c = A.play(h, A.plan(h, sc, mem, **{**kw, "expo": np.full(A.S, float(np.mean(ex[A.start:]))), "residual": "cash"})[0])
                q = V.paired(L.rets(x), L.rets(c), V.BLOCK[h], B=1000)
                row |= {"vs_flat": q["diff"], "vs_flat_lo": q.get("lo"), "vs_flat_hi": q.get("hi")}
            rows.append(row)
    from .stats import holm
    ps = holm([r["p"] if r["p"] is not None else 1.0 for r in rows])
    for r, p in zip(rows, ps):
        r["p_holm"], r["ok"] = float(p), bool(p < .05 and (r["diff"] or 0) > 0)
    return {"rows": rows, "n": len(rows), "passed": [f"{THEME_ZH[r['theme']]}・{ROLES[r['role']]}" for r in rows if r["ok"]], "base": S0, "macro": {t: MACRO[t][1] for t in THEMES}}


def grid_effects(run, h) -> dict:
    """籌碼、KOSTO、美股衝擊兩兩交互：合起來有沒有比各自加總多，又有沒有贏過最強的單項。"""
    G = {k: L.stats(x)["log_yr"] for k, x in run.items()}
    g = lambda c=0, k=0, x=0: G.get(f"RC20.C{c}K{k}X{x}N0" if c or k or x else "CORE")                              # noqa: E731
    out = []
    for lv in (1, 2):
        for nm, a, b, ab in (("籌碼 × KOSTO", (lv, 0, 0), (0, lv, 0), (lv, lv, 0)), ("籌碼 × 美股衝擊", (lv, 0, 0), (0, 0, lv), (lv, 0, lv)), ("KOSTO × 美股衝擊", (0, lv, 0), (0, 0, lv), (0, lv, lv))):
            v = {"0": g(), "a": g(*a), "b": g(*b), "ab": g(*ab)}
            if None not in v.values():
                out.append({"pair": nm, "level": "半額" if lv == 1 else "全額", **{f"G_{k}": q for k, q in v.items()}, **V.interaction(v)})
    return {"rows": out, "note": "I＞0 而且贏過最強單項，才算交互作用有用"}


CROSS = {"x_inst_paid": ("c_smart20", "k_paid"), "x_accel_firm": ("f_rev_accel", "k_resilience"), "x_high_calm": ("t_high252", "k_calm"), "x_grow_cheap": ("f_rev_accel", "v_ep_ind"), "x_conc_quiet": ("h_conc", "t_rev5"), "sc_quiet": ("sc_rev", "t_rev5"), "n_surp_calm": ("f_rev_surprise", "t_max20")}


def cross(A, h, mem, ref) -> dict:
    """事先寫好的七個交互作用：核心 85% 加交互項 15%，對上核心 85% 加兩個單項各 7.5%。贏了才是真的「一起出現」有用。"""
    c, rows = dict(W.designs(h))[W.ZERO]["coeff"], []
    from .signals20 import SPEC
    for x, (a, b) in CROSS.items():
        if x not in A.ix or a not in A.ix or b not in A.ix:
            continue
        w1, w2 = {f: .85 * v for f, v in c.items()}, {f: .85 * v for f, v in c.items()}
        w1[x] = .15
        for f in (a, b):
            w2[f] = w2.get(f, 0.0) + .075
        p, q = (A.play(h, A.plan(h, A.linear(h, w), mem)[0]) for w in (w1, w2))
        rows.append({"id": x, "name": SPEC[x][1] if x in SPEC else "營收驚喜 × 沒有暴漲", "a": a, "b": b, **V.paired(L.rets(p), L.rets(q), V.BLOCK[h], B=1000), "vs_core": V.paired(L.rets(p), L.rets(ref), V.BLOCK[h], B=1000)["diff"]})
    from .stats import holm
    for r, p in zip(rows, holm([r.get("p") or 1.0 for r in rows])):
        r["p_holm"], r["ok"] = float(p), bool(p < .05 and r["diff"] > 0)
    return {"rows": rows}


def ablation(A, h, E, run, mem, primary) -> dict:
    """逐項拿掉（其他照比例補足），以及重選模型拿掉整個主題。拿掉以後變差＝這一項有貢獻。"""
    w0, ref, rows = E[primary]["w"], run[primary], []
    for f in w0:
        s = sum(abs(v) for g, v in w0.items() if g != f)
        x = A.play(h, A.plan(h, A.linear(h, {g: v / s for g, v in w0.items() if g != f}), mem)[0])
        d = V.paired(L.rets(ref), L.rets(x), V.BLOCK[h], B=1000)
        rows.append({"model": primary, "drop": f, "weight": 100 * w0[f], "adds": d["diff"], "lo": d.get("lo"), "hi": d.get("hi"), "mdd": L.stats(ref)["mdd"] - L.stats(x)["mdd"]})
    lg = run["OPEN.LEAGUE"]
    for t in THEMES:
        w = A.learned(h, "LEAGUE", ban=(t,))
        x = A.play(h, A.plan(h, A.linear(h, w), mem)[0])
        d = V.paired(L.rets(lg), L.rets(x), V.BLOCK[h], B=1000)
        rows.append({"model": "OPEN.LEAGUE", "drop": t, "weight": None, "adds": d["diff"], "lo": d.get("lo"), "hi": d.get("hi"), "mdd": L.stats(lg)["mdd"] - L.stats(x)["mdd"]})
    return {"rows": rows}


def layers(A, h, E, run, mem) -> dict:
    """母池、新買限制、進場門檻、水位、分錢、少換股：一次只換一層，其他和對照完全一樣。"""
    e, ref = E["B0R"], run["B0R"]
    kw, r0, S0, rows = dict(e.get("kw") or {}), L.rets(ref), L.stats(ref), []
    N = A.M.R.shape[1]

    def add(layer, what, x, against=None, note=""):
        q = r0 if against is None else L.rets(against)
        st, d = L.stats(x), V.paired(L.rets(x), q, V.BLOCK[h], B=1000)
        rows.append({"layer": layer, "what": what, "diff": d["diff"], "lo": d.get("lo"), "hi": d.get("hi"), "log_yr": st["log_yr"], "mdd": st["mdd"], "es5": st["es5"], "cost_yr": st["cost_yr"], "turnover_yr": st["turnover_yr"], "idle": st["idle"], "etf": st["etf"], "note": note})
    go = lambda sc=None, **k: A.play(h, A.plan(h, sc or e["scores"], mem, **{**kw, **k})[0])                          # noqa: E731
    # 新買限制
    Z = A.Z(h)[1]
    nn0 = kw.get("no_new") if kw.get("no_new") is not None else np.zeros((A.S, N), bool)

    def mask(f, lo=None, hi=None, when=None):
        m = nn0.copy()
        for i, idx in enumerate(mem):
            if when is not None and not when[i]:
                continue
            z = Z[i][:, A.ix[f]]
            m[i, idx] |= (z >= hi) if hi is not None else (z <= lo) & (z != 0)
        return m
    from .watch import PANIC
    panic = np.asarray(A.R.panic_signals(PANIC), bool)
    add("新買限制", "不新買投信買超最擠的一成（W11）", go(no_new=mask("c_trust60", hi=.4)))
    add("新買限制", "同上，只在急跌時（W12）", go(no_new=mask("c_trust60", hi=.4, when=panic)))
    add("新買限制", "不擋 M 頭", go(dtop=False))
    add("新買限制", "不新買逆市韌性最差兩成", go(no_new=mask("k_usbad", lo=-.3)))
    add("新買限制", "不新買融資突然增加最多兩成", go(no_new=mask("c_margcool", lo=-.3)))
    # 進場門檻：分數高也可以不買
    for p in (.90, .95, .98):
        ex, share = evidence_gate(A, h, e["scores"], mem, p)
        add("進場門檻", f"前 {round((1 - p) * 100)}% 過去兩年扣成本沒有把握贏 0050 就不新買", go(expo=ex * np.asarray(kw.get("expo", 1.0)), residual="cash"), note=f"有 {share:.0%} 的換股日可以買")
    # 水位
    vt = vol_target(A)
    for nm, ex, r in (("一直 100%", np.ones(A.S), None), ("大盤階段水位（soft）", _soft(A), None), ("九個大盤指標降水位", A.risk_expo(), "cash"), ("0050 波動超過 15% 就等比例減", vt, "cash")):
        add("水位", nm, go(expo=ex, **({"residual": r} if r else {})))
    # 分錢與換股
    for nm, k in (("八檔等權", {"alloc": "equal"}), ("名次與等權各半", {"alloc": "half"}), ("同產業最多三檔", {"max_sector": 3})):
        add("分錢", nm, go(**k))
    pl = E["B0R"]["plans"]
    for b in (.25, .5):
        add("少換股", f"目標差不到 {b:.0%} 就不動", A.play(h, pl, band=b))
    # 母池：固定同一組權重（審查者核心），只換股票池
    c = dict(W.designs(h))[W.ZERO]["coeff"]
    own = A.pool[h]
    base = None
    size = own[1]
    from .evidence4 import blend_members
    sets = {f"{r}{size}": (r, size) for r in ("BLEND", "MCAP", "KOSTO", "ADV") if r in A.B.meta["rules"]}
    js, v = [A.ix[f] for f in c], np.array(list(c.values()))
    from .optimize import avg_rank_cols
    cols = np.concatenate([np.asarray(b, np.uint16) for b in A.blocks], axis=2)[:, :, js]

    def score_on(ms):
        out = []
        for i, m in enumerate(ms):
            u = cols[i][m].astype(float)
            q = u == 0
            z = np.where(q, 0.0, (avg_rank_cols(np.where(q, np.inf, u)) + .5) / np.maximum((~q).sum(0), 1) - .5) if len(m) >= 3 else np.zeros(u.shape)
            out.append(z @ v)
        return out
    for nm, pool in sets.items():
        ms = A.members(*pool)
        x = A.play(h, A.plan(h, score_on(ms), ms)[0])
        base = x if base is None else base
        add("母池", nm, x, against=base, note="都用十因子核心；和第一個母池比")
    if {"MCAP", "ADV", "INST2Y"} <= set(A.B.meta["rules"]):
        ms = [np.flatnonzero(m & np.asarray(A.B.a["TRADE"][i], bool)) for i, m in enumerate(blend_members(A.B, size, False))]
        add("母池", f"BLEND{size}，選池拿掉法人", A.play(h, A.plan(h, score_on(ms), ms)[0]), against=base, note="都用十因子核心；和第一個母池比")
    return {"rows": rows, "base": S0}


def _soft(A) -> np.ndarray:
    from .backtest import market_stage
    ex = A.cfg["kostolany"]["exposure"]["soft"]
    return np.array([float(ex.get(market_stage(A.B, i), 1.0)) for i in range(A.S)])


def vol_target(A, target: float = .15, n: int = 20) -> np.ndarray:
    v = pd.Series(A.M.br).rolling(n, min_periods=n).std().to_numpy() * np.sqrt(245)
    x = v[A.pos]
    return np.where(np.isfinite(x) & (x > target), target / np.where(x > 0, x, 1.0), 1.0)


def evidence_gate(A, h, scores, mem, p: float, look: int = 104) -> tuple[np.ndarray, float]:
    """分數前 (1−p) 的股票，過去兩年（只看已經結清的）扣成本後贏同窗 0050 的平均，單側 90% 下界 > 0 才准新買。"""
    y0 = A.IC(h)[2]
    H, D = A.H[h], len(A.M.br)
    ob = np.r_[0.0, np.cumsum(np.log1p(A.M.br))[:-1]] + np.log1p(A.M.bgap)
    e = np.full(A.S, np.nan)
    for i, m in enumerate(mem):
        a, b = A.pos[i] + 1, A.pos[i] + 1 + H
        if scores[i] is None or b >= D or len(m) < 20:
            continue
        k = _rp(scores[i]) >= p - .5
        y = y0[i, m][k]
        if np.isfinite(y).any():
            e[i] = np.nanmean(y) - (np.exp(ob[b] - ob[a]) - 1) + (2 * A.cost.fee + 2 * A.cost.etf_slip + A.cost.etf_tax)
    ov, out = max(1.0, H / A.step), np.zeros(A.S)
    for i in range(A.start, A.S):
        x = e[A.known(i, h)][-look:]
        x = x[np.isfinite(x)]
        n = len(x) / ov
        out[i] = float(n >= 6 and x.mean() - 1.2816 * x.std(ddof=1) / np.sqrt(n) > 0)
    return out, float(out[A.start:].mean())


def stress(A, h, E, run, ids) -> dict:
    """極端情境：0050 歷次跌超過 12% 的段落各跌多少；大跌後三天賣不掉；量剩一半；晚一天成交；成本三種放大。"""
    cs, days = V.crises(A.M.days[run["B0R"]["e0"]:], A.M.br[run["B0R"]["e0"]:]), run["B0R"]["days"]
    rows = []
    for k in ids:
        n = run[k]["nav"]
        r = {"id": k, "name": name_of(k)}
        for q, c in enumerate(cs):
            r[f"crisis{q + 1}"] = float(n[min(c["b"], len(n)) - 1] / n[max(c["a"] - 1, 0)] - 1)
        b0 = L.stats(run[k])
        r |= {f"log_yr_{m}": b0[f"log_yr_{m}"] for m in L.MODES[1:]} | {"log_yr": b0["log_yr"], "mdd": b0["mdd"]}
        pl = E[k]["plans"]
        for nm, M, extra in (("stuck3", A.M.harsher(), {}), ("thin", A.M.thinner(), {}), ("late1", A.M, {"delay": 1})):
            x = L.simulate(M, pl, A.H[h], A.step, A.start, A.capital, A.cost, **extra)
            s = L.stats(x)
            r[f"{nm}_log_yr"], r[f"{nm}_mdd"] = s["log_yr"], s["mdd"]
        d = np.sort(np.log1p(L.rets(run[k])) - np.log1p(L.rets(run["B0R"])))
        r["ex_best5"] = float(d[: max(len(d) - 5, 0)].sum() * 245 / max(len(d), 1))                                  # 拿掉比 B0R 贏最多的五天以後還剩多少
        rows.append(r)
    return {"rows": rows, "crises": [{k: v for k, v in c.items() if k not in "ab"} for c in cs], "days": len(days)}


def luck(A, h, run, mem, lead, n: int = 40) -> dict:
    """同一個母池、同一套續抱規則、同樣成本，分數改成亂數（每季換一次）：現在的成績排在 40 個亂選裡的第幾。"""
    r = np.random.default_rng(353020)
    N, v = A.M.R.shape[1], []
    for _ in range(n):
        z = r.normal(size=(A.S // 13 + 2, N))
        v.append(L.stats(A.play(h, A.plan(h, [z[i // 13][m] for i, m in enumerate(mem)], mem)[0]))["log_yr"])
    v = np.sort(v)
    return {"n": n, "median": float(np.median(v)), "p10": float(np.quantile(v, .1)), "p90": float(np.quantile(v, .9)), "rank": {k: float((v < L.stats(run[k])["log_yr"]).mean()) for k in dict.fromkeys(["B0R", "CORE", "0050", *lead])}}


DEFENSE_GIVE = -.01                                                          # 防守型最多可以少賺多少（每年對數），RC20 第 7.4 節寫定


def defense(h: str, run: dict, E: dict) -> dict:
    """只會防守的模型不能冒充報酬最佳：和 B0R 調到同樣的波動再比（波動大的那邊縮小投入，不用槓桿）。成長最多少 1 個百分點，回撤與最差 5% 日都要更小才算防守有用。"""
    y, rows = L.rets(run["B0R"]), []
    for k in E:
        if k == "B0R":
            continue
        x = L.rets(run[k])
        vx, vy = float(x.std()), float(y.std())
        if not (vx > 0 and vy > 0):
            continue
        a, b = x * min(1.0, vy / vx), y * min(1.0, vx / vy)
        d = V.paired(a, b, V.BLOCK[h], B=1000)
        m = [float(V.drawdown(q[:, None])[0]) for q in (a, b)]
        t = [float(V.tail(q[:, None])[0]) for q in (a, b)]
        rows.append({"id": k, "name": name_of(k), "scale": min(1.0, vy / vx), "scale_b0r": min(1.0, vx / vy), "diff": d["diff"], "lo": d.get("lo"), "mdd": m[0], "mdd_b0r": m[1], "es5": t[0], "es5_b0r": t[1], "ok": bool(d.get("lo") is not None and d["lo"] > DEFENSE_GIVE and m[0] < m[1] and t[0] < t[1])})
    return {"rows": rows, "give": DEFENSE_GIVE, "note": "每天調到同樣波動的成本沒有算；只看有沒有防守價值，不能拿來說報酬最好"}


def states(A, run: dict, ids: list) -> dict:
    """上漲、震盪、危機、平常各比 B0R 多多少。狀態在每個換股日只看以前的 0050，換股日的隔天起適用。"""
    e0, n = run["B0R"]["e0"], len(run["B0R"]["days"])
    lab = regimes(A)[np.clip(np.searchsorted(A.pos, np.arange(e0, e0 + n), side="left") - 1, 0, A.S - 1)]
    y, rows = np.log1p(L.rets(run["B0R"])), []
    for k in ids:
        x = np.log1p(L.rets(run[k]))
        for s in REGIME:
            q = lab == s
            if q.any():
                rows.append({"id": k, "name": "0050 買進持有" if k == "0050" else name_of(k), "state": s, "days": int(q.sum()), "share": float(q.mean()), "log_yr": float(x[q].mean() * V.ANN), "vs_b0r": float((x - y)[q].mean() * V.ANN)})
    return {"rows": rows}


def placebo(A, h: str, E: dict, run: dict, mem: list, n: int = 20) -> dict:
    """籌碼＋KOSTO 加進核心有沒有用，拿三種對照來拆穿：同一層股票之間打亂（同產業；同產業不到四檔就用規模×波動九格）、晚一期才看到、早一期偷看。打亂了還一樣好＝不是訊號的功勞。"""
    k = "RC20.C1K1X0N0"
    w0, w1, a = E["CORE"]["w"], E[k]["w"], E[k]["added"]
    extra = {f: v for f in {*w0, *w1} if abs(v := w1.get(f, 0.0) - (1 - a) * w0.get(f, 0.0)) > 1e-12}
    base, add = A.linear(h, {f: (1 - a) * v for f, v in w0.items()}), A.linear(h, extra)
    ref = L.rets(run["CORE"])
    fit = lambda f: V.paired(L.rets(A.play(h, A.plan(h, [None if b is None else b + f(i) for i, b in enumerate(base)], mem)[0])), ref, V.BLOCK[h], B=200)["diff"]           # noqa: E731
    cap, vol = np.nan_to_num(np.asarray(A.B.a["CAP"], float)), np.nan_to_num(np.asarray(A.B.a["VOL60"], float))

    def layer(i):
        m = mem[i]
        g = A.sector[m].astype(np.int64)
        few = np.isin(g, [s for s, c in zip(*np.unique(g, return_counts=True)) if c < 4])
        r = lambda v: np.minimum(3 * np.argsort(np.argsort(v)) // max(len(v), 1), 2)                                   # noqa: E731
        return np.where(few, -1 - (3 * r(cap[i, m]) + r(vol[i, m])), g)

    def shuffled(rng):
        def f(i):
            v, g = add[i].copy(), lay[i]
            for s in np.unique(g):
                q = np.flatnonzero(g == s)
                v[q] = v[rng.permutation(q)]
            return v
        return f

    def shifted(d):
        def f(i):
            j = i + d
            out = np.zeros(len(mem[i]))
            if A.start <= j < A.S and add[j] is not None:
                z = dict(zip(mem[j].tolist(), add[j].tolist()))
                out = np.array([z.get(int(c), 0.0) for c in mem[i]])
            return out
        return f
    lay = {i: layer(i) for i in range(A.start, A.S)}
    real = fit(lambda i: add[i])
    sh = np.sort([fit(shuffled(np.random.default_rng(353020 + q))) for q in range(n)])
    return {"model": k, "real": real, "shuffled": [float(v) for v in sh], "p": float((1 + (sh >= real).sum()) / (n + 1)), "late1": fit(shifted(-1)), "peek1": fit(shifted(1)), "n": n}


def capacity(A, h, E, ids) -> dict:
    rows = []
    for cap in (5e5, 1e6, 5e6, 2e7, 1e8):
        for part in (.01, .05):
            c = L.replace(A.cost, participation=part)
            for k in ids:
                s = L.stats(L.simulate(A.M, E[k]["plans"], A.H[h], A.step, A.start, cap, c))
                rows.append({"capital": cap, "participation": part, "id": k, "log_yr": s["log_yr"], "cost_yr": s["cost_yr"], "fill": s["fill"], "idle": s["idle"], "cost_impact": s["cost_impact"], "cost_fee": s["cost_fee"]})
    return {"rows": rows}


def swap_detail(A, h, E, a: str, b: str) -> dict:
    """換了模型以後，換進來的和被換掉的，扣成本後各賺多少（同一天、同一個標籤）。"""
    y0, x, y, same, ov = A.IC(h)[2], [], [], 0, []
    for i in range(A.start, A.S):
        p, q = set(E[a]["picks"][i] or []), set(E[b]["picks"][i] or [])
        if not p or not q:
            continue
        ov.append(len(p & q) / max(len(p), 1))
        u, v = [y0[i, j] for j in q - p], [y0[i, j] for j in p - q]
        same += not (q - p)
        if u and v and np.isfinite(u).any() and np.isfinite(v).any():
            x.append(np.nanmean(u))
            y.append(np.nanmean(v))
    d = np.array(x) - np.array(y)
    n = len(d) / max(1.0, A.H[h] / A.step)
    return {"from": a, "to": b, "overlap": float(np.mean(ov)) if ov else None, "n": len(d), "entered": float(np.mean(x)) if x else None, "left": float(np.mean(y)) if y else None, "diff": float(d.mean()) if len(d) else None, "t": float(d.mean() / d.std(ddof=1) * np.sqrt(n)) if len(d) > 5 and d.std(ddof=1) > 0 else None}


# ------------------------------------------------------------------ 三個期間合起來（多週期規格書 3.4、內部互抵）
REGIME = {"平常": (.20, .45, .35), "上漲而且平穩": (.20, .55, .25), "震盪": (.35, .30, .35), "危機": (.10, .25, .65)}


def regimes(A) -> np.ndarray:
    """每個換股日的市場狀態，只看當天以前的 0050。危機＝20 日 ≤−8% 或離 120 日高點 ≥12%；震盪＝波動在自己歷史最高四分之一而且 60 日漲跌 5% 以內；上漲而且平穩＝60 日 >5%、站上季線、波動低於中位數。"""
    w = pd.Series(np.cumprod(1 + A.M.br))
    r20, r60, dd, ma = w / w.shift(20) - 1, w / w.shift(60) - 1, 1 - w / w.rolling(120, min_periods=20).max(), w.rolling(60, min_periods=40).mean()
    v = pd.Series(A.M.br).rolling(20, min_periods=20).std()
    hi, md = v.expanding(120).quantile(.75), v.expanding(120).median()
    out = np.where((r20 <= -.08) | (dd >= .12), "危機", np.where((v > hi) & (r60.abs() < .05), "震盪", np.where((r60 > .05) & (w > ma) & (v < md), "上漲而且平穩", "平常")))
    return out[A.pos]


def sleeves(A, plans: dict, tag: str) -> dict:
    """三個期間各自一本帳，合起來比較：各三分之一、規格書的平常比重、照市場狀態換比重；另外算同一天一買一賣可以內部互抵省多少。"""
    xs = {h: A.play(h, plans[h], log=True) for h in W.HZ}
    r = np.stack([L.rets(xs[h]) for h in W.HZ], axis=1)
    st = regimes(A)
    e0, D = xs["mid"]["e0"], len(A.M.br)
    w = np.zeros((D - e0, 3))
    cur = np.array(REGIME["平常"])
    at = {int(p) + 1 - e0: i for i, p in enumerate(A.pos)}
    cost = np.zeros(D - e0)
    for d in range(D - e0):
        if d in at and at[d] >= A.start:
            g = np.array(REGIME[str(st[at[d]])])
            n = cur + np.clip(g - cur, -.05, .05)                                                                  # 一次最多移 5 個百分點
            n = n / n.sum()
            cost[d] = np.abs(n - cur).sum() * .00335                                                              # 換比重也要付錢：單邊平均 33.5 基點
            cur = n
        w[d] = cur
    b = L.rets(L.buy_hold(A.M, A.start, A.capital, A.cost))
    path = {"各三分之一": r.mean(1), "規格書平常比重 20／45／35": r @ np.array(REGIME["平常"]), "照市場狀態換比重": (r * w).sum(1) - cost}
    o = pd.concat([xs[h]["orders"].query("狀態 == '成交' and j >= 0").assign(h=h) for h in W.HZ])
    g = o.pivot_table(index=["d", "j"], columns="方向", values="金額", aggfunc="sum").reindex(columns=["買", "賣"]).fillna(0)
    cr = g[["買", "賣"]].min(axis=1)
    tot = float(o["金額"].sum())
    save = float((cr * (2 * A.cost.fee + A.cost.tax + 2 * .001)).sum() / 3 / A.capital / (len(r) / 245))
    rows = []
    for k, v in path.items():
        nav = {"nav": np.cumprod(1 + v), "modes": {m: np.cumprod(1 + v) for m in L.MODES[1:]}, "days": A.M.days[e0:], "cost": {"x": 0.0}, "traded": 0.0, "n": {"seats": 0, "unfilled": 0, "late_sell": 0}, "stock": 0.0, "etf": 0.0, "idle": 0.0}
        s = L.stats(nav)
        rows.append({"model": tag, "mix": k, **{q: s[q] for q in ("total", "cagr", "log_yr", "vol", "mdd", "es5", "sharpe")}, **{f"vs0050_{q}": z for q, z in V.paired(v, b, 20, B=1000).items()}})
    return {"rows": rows, "regime_share": {k: float((st[A.start:] == k).mean()) for k in REGIME}, "crossing": float(cr.sum() * 2 / max(tot, 1.0)), "saving_yr": save, "corr": np.corrcoef(r.T).round(3).tolist()}


# ------------------------------------------------------------------ 全部
def run_all(B, cfg: dict, res: dict, log=lambda *_: None, budget_min: float = 40.0, art=None) -> dict:
    """art＝要不要把逐日淨值、逐單、獨立重算包寫到這個資料夾（App 的結果檔不放，太大）。"""
    t0 = time.time()
    A = Arena(B, cfg, res, log)
    out = {"spec": SPEC_ID, "since": SINCE, "status": STATUS, "synthetic": bool(B.meta.get("synthetic")), "asof": str(B.sig_dates[-1].date()), "built": B.meta.get("built"), "fixed_inputs": A.fixed, "capital": A.capital, "cost": {k: getattr(A.cost, k) for k in A.cost.__dataclass_fields__}, "factors": len(A.cols), "h": {}, "errors": {},
           "blocked": BLOCKED, "hindsight": [f for f in HINDSIGHT if f in A.ix]}
    plans, raw = {}, {"nav": {}, "orders": {}}
    for q, h in enumerate(h for h in ("mid", "short", "long") if h in A.pool):
        try:
            t1 = time.time()
            z = horizon(A, h, log, t1, max(30.0, (budget_min * 60 - (t1 - t0)) / (3 - q)))
            plans[h], raw["nav"][h] = z.pop("_plans"), z.pop("_nav")
            if art is not None:
                raw["orders"][h] = pd.concat([L.simulate(A.M, plans[h][k], A.H[h], A.step, A.start, A.capital, A.cost, log=True)["orders"].drop(columns=["d", "i", "j"]).assign(模型=k) for k in ("B0R", "CORE", "RC20.C1K1X0N0") if k in plans[h]])
            out["h"][h] = z
            log(f"  {ZH_H[h]} 完成（{time.time() - t1:.0f} 秒）：{z['nested']['嚴格：至少三年訓練']['text']}" + (f"；失敗 {list(z['errors'])}" if z["errors"] else "") + (f"；時間不夠略過 {z['skipped']}" if z["skipped"] else ""))
        except Exception as e:  # noqa: BLE001
            out["errors"][h] = f"{type(e).__name__}: {e}"
            log(f"  {ZH_H[h]} 失敗：{e}")
    if len(plans) == 3:
        try:
            pr = "RC20.C1K1X0N0"
            out["sleeves"] = {k: sleeves(A, {h: plans[h][k] for h in W.HZ}, k) for k in ("B0R", pr, "SPEC.ORTHO") if all(k in plans[h] for h in W.HZ)}
        except Exception as e:  # noqa: BLE001
            out["errors"]["sleeves"] = f"{type(e).__name__}: {e}"
    out["n_pit"] = B.meta.get("n_pit")
    out["seconds"] = round(time.time() - t0)
    out["verdict"] = verdict(out)
    if art is not None:
        from . import rc20_out as RO
        try:
            RO.save(out, B, art, raw)
            out["pack"] = RO.pack(A, art / "rc20_pack.npz", B)      # 場地裡的 A.B 是修正過的那一份，指紋不同；編號要和證據包一樣從原始資料包算
            RO.bundle(art)
            log(f"  證據檔寫入 evidence/rc20；獨立重算包 {out['pack']['mb']} MB")
        except Exception as e:  # noqa: BLE001
            out["errors"]["save"] = f"{type(e).__name__}: {e}"
            log(f"  證據檔寫入失敗：{e}")
    return out


PHASE_IDS = ("CORE", "RC20.C1K1X0N0", "FIX.EW9", "FIX.DEV", "SPEC.ORTHO")


def phase_rows(B, cfg: dict, res: dict, k: int) -> list[dict]:
    """換股日平移 k 天的研究資料包：固定規則的幾條線各比 B0R 多多少。"""
    A, rows = Arena(B, cfg, res), []
    for h in A.pool:
        E, mem = entrants(A, h, light=True), A.Z(h)[0]
        r = {}
        for q in ("B0R", *PHASE_IDS):
            if q in E:
                r[q] = L.stats(A.play(h, A.plan(h, E[q]["scores"], mem, **(E[q].get("kw") or {}))[0]))["log_yr"]
        rows += [{"phase": k, "h": h, "id": q, "log_yr": v, "vs_b0r": v - r["B0R"]} for q, v in r.items()]
    return rows


def phase_summary(rows: list, out: dict) -> list[dict]:
    """五種換股日（含原本的 0）合起來：比 B0R 好的有幾種、最差那一種。"""
    base = [{"phase": 0, "h": h, "id": x["id"], "log_yr": x["log_yr"], "vs_b0r": x.get("b0r_diff") or 0.0} for h, z in out["h"].items() for x in z["rows"] if x["id"] in PHASE_IDS]
    t = pd.DataFrame([*base, *(r for r in rows if r["id"] != "B0R")])
    return [{"h": h, "id": i, "name": name_of(i), "n": int(len(g)), "wins": int((g["vs_b0r"] > 0).sum()), "mean": float(g["vs_b0r"].mean()), "worst": float(g["vs_b0r"].min()), "best": float(g["vs_b0r"].max()), "by": {str(int(p)): float(v) for p, v in zip(g["phase"], g["vs_b0r"])}} for (h, i), g in t.groupby(["h", "id"], sort=False)]


def _s(x) -> str:
    return f"{100 * (x or 0):+.1f}".replace("-", "−")


def verdict(out: dict) -> dict:
    """一句話：對哪個對照、哪段期間、扣成本後多多少、風險如何、有沒有券商證據。回答不了的寫 NA 和原因。"""
    v = {}
    for h, z in out["h"].items():
        r = {x["id"]: x for x in z["rows"]}
        n = z["nested"]["嚴格：至少三年訓練"]
        j = n.get("joined")
        ch = [p["selected"] for p in n["windows"]]
        last = ch[-1] if ch else "B0R"
        ok = bool(j and n["enough"] and all((j[c].get("lo") or -1) > 0 for c in V.CONTROLS) and last in z["family"].get("passed", []))
        f = z["nested"].get("固定權重：不需要訓練") or {}                                                               # v3.55.0（RC21）固定權重從第一天就能驗：外層要滿三年、三個對照的下界都 > 0，而且和現行模型比的整體檢定也要過
        fl = [p["selected"] for p in f.get("windows") or []]
        if not ok and f.get("joined") and f.get("enough") and all((f["joined"][c].get("lo") or -1) > 0 for c in f["controls"]) and fl and fl[-1] in z["family"].get("passed", []):
            ok, last = True, fl[-1]
        ld = r.get(z["lead"][0], {})
        v[h] = {"action": "可以進入前瞻封存比較" if ok else "KEEP_CONTROL", "text": (f"{ZH_H[h]}：通過外層與家族檢定的是 {name_of(last)}，仍要等前瞻" if ok else f"{ZH_H[h]}：維持原模型，不新增資金。目前點估計最好的是「{name_of(z['lead'][0])}」，扣成本後比現行模型每年 {_s(ld.get('b0r_diff'))} 個百分點"
                                                                                                                  f"（90% 區間 {_s(ld.get('b0r_lo'))}～{_s(ld.get('b0r_hi'))}），最大回撤 {ld.get('mdd', float('nan')):.0%}；沒過的原因：{ld.get('why') or '外層年數不足'}"),
                "period": f"{z['start']}～{z['end']}", "broker": "NA：沒有券商成交紀錄", "forward": f"NA：{SINCE} 起才開始封存", "lead": z["lead"][0], "tried": z["tried"], "pbo": z["pbo"].get("pbo")}
    return v
