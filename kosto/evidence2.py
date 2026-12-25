"""v3.49.8 研究證據第二組（RC15 第 5～7、9、14 頁）。和 kosto.evidence 相同的約定：參數寫死、每次只動一件事、結果一律是歷史歸因。

· tilts()     同一批選出來的股票，只換名次斜率：等權／半斜率／現行；再加 不換股、同池等權、持有 0050 三個便宜的對照（同樣費率）。
· caps()      「動能＋營收分數分攤目標 55%」：估計目標（CAP55）和逐期硬上限（CAP55H）每一期真正的分攤、超出原因、換掉幾席、組合波動。
· increments() 每一組候選因子在控制動能、營收、規模、產業之後還多知道多少（偏等級相關），籌碼轉移另外再扣掉法人。
· chips()     固定母池與規則，比 無籌碼／法人／法人＋原始轉移／法人＋去重轉移；再比不用籌碼建池。
· matched()   母池入選者對「同產業、規模與成交額最接近、上市年齡同一組」的未入選者。
· horizons()  短線純 5 日標籤 對 現行（用中線 20 日標籤）。
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .backtest import run
from .evidence import STATUS, add_dedup, base, block_ci, cap_trend, fixed_family, metrics, paired, reading, source_of
from .optimize import PoolView, avg_rank_cols, rank_corr
from .r349 import FAMILIES

LIMIT = 0.55
CALIPER = 1.0                                                      # 配對：|Δlog 市值| + |Δlog 成交額| 不超過 1
CONTROLS = ("t_rs120", "t_mom120x20", "f_rev_rel", "f_size")
AGES = ((0, 249), (250, 499), (500, 10**9))


def labels(B, h: str) -> np.ndarray:
    """可成交的標籤（出場賣不掉就順延）；舊資料包才用原標籤。"""
    return np.asarray(B.a["B1C_FWD" if "B1C_FWD" in B.a else "FWD"][{"short": 0, "mid": 1, "long": 2}[h]], float)


# ---------------------------------------------------------------- 名次斜率
def tilts(R, res: dict, h: str = "mid") -> dict:
    (rule, size), v, spec, view, W = base(R, res, h)
    sp = {"等權": dataclasses.replace(spec, tilt=0.0), "半斜率": dataclasses.replace(spec, tilt=0.5), "現行": spec, "等權、仍合格就不換股": dataclasses.replace(spec, tilt=0.0, hysteresis=1e6)}
    runs = {k: run(R.B, view, W, s, start_i=R.first_oos) for k, s in sp.items()}
    rows = []
    for k, r in runs.items():
        t = r.tranches
        rows.append({"version": k, **metrics(r), "max_seat": {"等權": .125, "半斜率": 1.25 / 8, "現行": 1.5 / 8}.get(k, .125), "unfilled": float((t["n_picks"] - t["n_filled"]).sum() / max(t["n_picks"].sum(), 1)),
                     **({f"vs_{x}": y for x, y in paired(r, runs["等權"]).items()} if k != "等權" else {})})
    ew = run(R.B, view, [None] * R.S, dataclasses.replace(spec, equal_weight_all=True, use_gates=False), start_i=R.first_oos)
    m = metrics(ew)
    nt = max(1, spec.H // spec.step)
    drag = ew.turnover * (spec.buy_cost + spec.sell_cost) / nt * 245 / spec.step                      # 同池等權的回測不扣成本，這裡用它自己的換手補扣
    rows.append({"version": "同池等權（補扣成本）", **m, "excess_log_yr": m["excess_log_yr"] - drag, "abs_log_yr": m["abs_log_yr"] - drag, "max_seat": 1 / max(size, 1)})
    b = metrics(runs["現行"])
    rows.append({"version": "持有 0050", "excess_log_yr": 0.0, "abs_log_yr": b["bench_log_yr"], "bench_log_yr": b["bench_log_yr"], "mdd": float((runs["現行"].bench / runs["現行"].bench.cummax() - 1).min()), "turnover": 0.0, "days": b["days"]})
    same = all(list(a) == list(c) for a, c in zip(runs["等權"].tranches["picks"], runs["現行"].tranches["picks"]))
    p = paired(runs["現行"], runs["等權"])
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "same_picks": bool(same), "rows": rows, "tilt_minus_equal": p,
            "verdict": reading(p["lo"], p["hi"], runs["現行"].nav.shape[0], 20, "名次加碼有穩定增量（90% 區間下緣大於 0）", "名次加碼比等權差", "看不出名次加碼比等權好")}


# ---------------------------------------------------------------- 分數分攤
def _share(z: np.ndarray, w: np.ndarray, m: np.ndarray) -> float:
    s = z @ w
    c = ((z - z.mean(0)) * (s - s.mean())[:, None]).mean(0) * w
    return float(c[m].sum() / c.sum()) if c.sum() > 0 else float("nan")


def _eligible(B, i: int, idx: np.ndarray, spec) -> np.ndarray:
    ok = np.nan_to_num(B.a["CAP"][i, idx]) * spec.max_participation >= spec.capital / spec.top_k
    return ok & ~np.asarray(B.a["DTOP"][i, idx], bool) if spec.block_dtop else ok


def cap_hard(R, view, W: list, spec, limit: float = LIMIT) -> list:
    """逐期硬上限：每一期用「當天合格的股票」解同一個倍數 k ≤ 1，讓動能＋營收的分攤剛好不超過 limit。其餘因子沒有變異、或合格不到 20 檔 → 解不出來，保留原權重並由 cap_log 標明。"""
    m = np.array([source_of(f) in ("動能", "營收") for f in R.B.factors])
    out = list(W)
    for i, w in enumerate(W):
        if w is None or len(view.members[i]) < 20:
            continue
        z = view.Z[i][_eligible(R.B, i, view.members[i], spec)].astype(float)
        w0 = np.asarray(w, float)
        if len(z) < 20 or not _share(z, w0, m) > limit or not (np.std(z @ np.where(m, 0, w0)) > 0):
            continue
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if _share(z, np.where(m, w0 * mid, w0), m) <= limit else (lo, mid)
        out[i] = np.where(m, w0 * lo, w0).astype(np.float32)
    return out


def cap_log(R, view, W0: list, W1: list, spec) -> list[dict]:
    """每一期：原本與調整後的實際分攤、合格檔數、縮放倍率、超出原因。"""
    m = np.array([source_of(f) in ("動能", "營收") for f in R.B.factors])
    out = []
    for i in range(R.first_oos, R.S):
        if W0[i] is None or W1[i] is None:
            continue
        idx = view.members[i]
        z = view.Z[i][_eligible(R.B, i, idx, spec)].astype(float)
        if len(z) < 20:
            out.append({"date": str(R.B.sig_dates[i].date()), "eligible": int(len(z)), "why": "合格不到 20 檔，不計算"})
            continue
        a, b = np.asarray(W0[i], float), np.asarray(W1[i], float)
        k = float(np.abs(b[m]).sum() / np.abs(a[m]).sum()) if np.abs(a[m]).sum() > 0 else 1.0
        s0, s1 = _share(z, a, m), _share(z, b, m)
        why = "" if not s1 > LIMIT + 1e-6 else ("其餘因子在合格池裡沒有變異" if np.std(z @ np.where(m, 0, b)) == 0 else "倍數用過去全母池估，當期合格池的相關已改變")
        out.append({"date": str(R.B.sig_dates[i].date()), "eligible": int(len(z)), "before": s0, "after": s1, "k": k, "why": why})
    return out


def caps(R, res: dict, h: str = "mid") -> dict:
    (rule, size), v, spec, view, W = base(R, res, h)
    cases = {"B0": W, "CAP55 估計目標": cap_trend(R, view, W), "CAP55H 逐期硬上限": cap_hard(R, view, W, spec)}
    runs = {k: run(R.B, view, w, spec, start_i=R.first_oos) for k, w in cases.items()}
    rows, logs = [], {}
    for k, r in runs.items():
        lg = cap_log(R, view, W, cases[k], spec)
        s = np.array([x["after"] for x in lg if "after" in x], float)
        j = r.tranches[["i", "picks"]].merge(runs["B0"].tranches[["i", "picks"]], on="i")
        d = np.diff(np.log(r.nav.to_numpy(float)))
        rows.append({"version": k, "p10": float(np.nanquantile(s, .1)), "median": float(np.nanmedian(s)), "p90": float(np.nanquantile(s, .9)), "over": int((s > LIMIT + 1e-6).sum()), "dates": int(len(s)),
                     "swap": float(np.mean([len(set(a) - set(b)) for a, b in zip(j["picks_x"], j["picks_y"])])), "vol": float(d.std(ddof=1) * np.sqrt(245)), **metrics(r), **({f"vs_{x}": y for x, y in paired(r, runs["B0"]).items()} if k != "B0" else {})})
        logs[k] = lg[-26:]
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "limit": LIMIT, "rows": rows, "log": logs, "note": "CAP55 是「估計分攤目標」：用過去 52 期全母池估倍數，當期可能超過 55%。CAP55H 用當期合格池求解，解得出來就不會超過。"}


# ---------------------------------------------------------------- 增量資訊
def _residual(y: np.ndarray, A: np.ndarray) -> np.ndarray:
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    return y - A @ b


def partial_ic(R, view, var, h: str, extra=None) -> dict:
    """var(i) → 該期成員的因子值（NaN＝缺）。報酬與因子都先轉名次，再一起扣掉控制變數（動能兩項、營收相對同業、規模、產業）；extra(i)＝額外控制。先在有效樣本做迴歸，再算殘差的等級相關。"""
    B, F = R.B, list(R.B.factors)
    y_all = labels(B, h)
    ci = [F.index(c) for c in CONTROLS if c in F]
    sec = np.asarray(B.a["SECTOR"]) if "SECTOR" in B.a else pd.factorize(np.asarray(B.meta["sectors"]))[0]
    raw, par, cov = [], [], []
    rk = lambda x: avg_rank_cols(np.asarray(x, float)[:, None])[:, 0] / max(len(x) - 1, 1) - .5                     # noqa: E731
    for i in range(R.first_oos, R.S):
        idx = view.members[i]
        if len(idx) < 40:
            continue
        x, y = np.asarray(var(i), float), y_all[i, idx]
        ok = np.isfinite(x) & np.isfinite(y)
        E = [] if extra is None else extra(i)
        E = [np.asarray(e, float) for e in (E if isinstance(E, list) else [E])]
        for e in E:
            ok &= np.isfinite(e)
        cov.append(float(np.isfinite(x).mean()))
        if ok.sum() < 40 or np.std(x[ok]) == 0:
            continue
        a, b = rk(x[ok]), rk(y[ok])
        raw.append(float(np.corrcoef(a, b)[0, 1]) if b.std() > 0 else np.nan)
        s = sec[idx][ok]
        D = [(s == q).astype(float) for q in np.unique(s) if (s == q).sum() >= 5]
        A = np.column_stack([np.ones(ok.sum()), view.Z[i][ok][:, ci], *[rk(e[ok]) for e in E], *D])
        ra, rb = _residual(a, A), _residual(b, A)
        par.append(float(np.corrcoef(rk(ra), rk(rb))[0, 1]) if ra.std() > 1e-9 and rb.std() > 1e-9 else np.nan)
    H = {"short": 5, "mid": 20, "long": 60}[h]
    blk = max(1, H // int(R.cfg["research"]["signal_step"]))
    p = np.array(par, float)
    p = p[np.isfinite(p)]
    lo, hi = block_ci(p, blk, overlap=True) if len(p) else (np.nan, np.nan)
    return {"dates": int(len(p)), "independent": int(len(p) // blk), "cover": float(np.mean(cov)) if cov else 0.0, "ic": float(np.nanmean(raw)) if raw else None, "partial": float(p.mean()) if len(p) else None, "lo": lo, "hi": hi}


def _candidates(R, view) -> dict:
    B, F = R.B, list(R.B.factors)
    x1, c1 = list(B.meta.get("x1_factors") or []), list(B.meta.get("b1c_factors") or [])
    from .extra import NAMES
    u = lambda A, j: (lambda i: np.where(A[i, view.members[i], j] > 0, A[i, view.members[i], j].astype(float), np.nan))            # noqa: E731
    ci = [F.index(f) for f in FAMILIES["chip"][1]]
    inst = lambda i: view.Z[i][:, ci].mean(1)                                                                                          # noqa: E731
    out = {"法人合成（B0 輸入）": (inst, None), "籌碼轉移（B0 輸入）": (u(B.a["U"], F.index("k_hands")), None), "籌碼轉移，再扣掉法人": (u(B.a["U"], F.index("k_hands")), inst)}
    if c1:
        cu = B.a["B1C_U"]
        cj = [c1.index(f) for f in FAMILIES["chip"][1] if f in c1]

        def inst_c(i):
            v = np.where(cu[i][view.members[i]][:, cj] > 0, cu[i][view.members[i]][:, cj].astype(float), np.nan)
            n = np.isfinite(v).sum(1)
            return np.where(n >= 2, np.nansum(np.nan_to_num(v), axis=1) / np.maximum(n, 1), np.nan)
        out |= {"法人合成（B1c 輸入）": (inst_c, None), "籌碼轉移（B1c 輸入），再扣掉法人": (u(cu, c1.index("k_hands")), inst_c), "已付清（B1c 輸入）": (u(cu, c1.index("k_paid")), None), "不追熱門（B1c 輸入）": (u(cu, c1.index("k_calm")), None)}
    both = lambda i: [view.Z[i][:, F.index("f_rev_surprise")], view.Z[i][:, F.index("t_max20")]]                                                                    # noqa: E731
    for k in x1:
        out[NAMES.get(k, k)] = (u(B.a["X1_U"], x1.index(k)), both if k == "n_surp_calm" and {"f_rev_surprise", "t_max20"} <= set(F) else None)
    return out


def increments(R, res: dict, h: str = "mid") -> dict:
    (rule, size), _, _, view, _ = base(R, res, h)
    rows = [{"factor": k, **partial_ic(R, view, v, h, e)} for k, (v, e) in _candidates(R, view).items()]
    n = sum(r["partial"] is not None for r in rows)
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "controls": "動能兩項、營收相對同業、規模、產業", "tests": n, "expected_false": round(.10 * n, 1), "rows": rows}


def add_transfer(R, view) -> PoolView:
    """多一欄「法人一半＋原始籌碼轉移一半」（不去重），和 add_dedup 的去重版配對比較。"""
    F = list(R.B.factors)
    ci, k = [F.index(f) for f in FAMILIES["chip"][1]], F.index("k_hands")
    from .r349 import rowpct
    Z = []
    for z in view.Z:
        n = len(z)
        c = np.zeros(n) if n < 12 else 0.5 * (np.nan_to_num(rowpct(z[:, ci].mean(1).astype(float), np.ones(n, bool)), nan=.5) - .5) + 0.5 * z[:, k]
        Z.append(np.c_[z, np.asarray(c, np.float32)])
    return PoolView(view.members, Z)


def chips(R, res: dict, h: str = "mid") -> dict:
    (rule, size), v, spec, view, _ = base(R, res, h)
    F, S = list(R.B.factors), R.S
    none, inst, ded = ([fixed_family(F, 1 - c, c, k)] * S for c, k in ((0.0, "orig"), (.10, "orig"), (.10, "dedup")))
    a, b = add_transfer(R, view), add_dedup(R, view)
    cases = {"無籌碼（四族各 25%）": (b, none), "法人 10%": (b, inst), "法人 5%＋原始轉移 5%": (a, ded), "法人 5%＋去重轉移 5%": (b, ded)}
    if "MCAP" in R.B.meta["rules"] and rule != "MCAP":
        cases["無籌碼，母池改用市值（不用籌碼建池）"] = (add_dedup(R, R.view("MCAP", size)), none)
    runs = {k: run(R.B, x, w, spec, start_i=R.first_oos) for k, (x, w) in cases.items()}
    ref = runs["無籌碼（四族各 25%）"]
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": [{"version": k, **metrics(r), **({f"vs_{x}": y for x, y in paired(r, ref).items()} if r is not ref else {})} for k, r in runs.items()]}


# ---------------------------------------------------------------- 母池：配對未入選者
def matched(R, res: dict, h: str = "mid") -> dict:
    B = R.B
    (rule, size), _, spec, view, _ = base(R, res, h)
    y = labels(B, h)
    sec = pd.factorize(np.asarray(B.meta["sectors"]))[0]
    age = np.asarray(B.a["X_AGE"], int) if "X_AGE" in B.a else np.full(y.shape, 999)
    grp = np.zeros(age.shape, np.int8)
    for k, (lo, hi) in enumerate(AGES):
        grp[(age >= lo) & (age <= hi)] = k
    with np.errstate(divide="ignore", invalid="ignore"):
        lm, la = np.log(np.asarray(B.a["MCAP"], float)), np.log(np.asarray(B.a["CAP"], float))
    diff, used, by = [], [], {k: [] for k in range(len(AGES))}
    for i in range(R.first_oos, R.S):
        el = np.isfinite(y[i]) & np.asarray(B.a["TRADE"][i], bool) & np.isfinite(lm[i]) & np.isfinite(la[i]) & (np.nan_to_num(B.a["CAP"][i]) >= R.cfg["research"]["min_adv"])
        inn = np.zeros(len(el), bool)
        inn[view.members[i]] = True
        A, C = np.flatnonzero(el & inn), np.flatnonzero(el & ~inn)
        if len(A) < 20 or len(C) < 20:
            continue
        d = np.abs(lm[i, A][:, None] - lm[i, C][None]) + np.abs(la[i, A][:, None] - la[i, C][None])
        d = np.where((sec[A][:, None] == sec[C][None]) & (grp[i, A][:, None] == grp[i, C][None]), d, np.inf)
        k = d.argmin(1)
        ok = d[np.arange(len(A)), k] <= CALIPER
        used.append(float(ok.mean()))
        if ok.sum() < 10:
            continue
        g = y[i, A[ok]] - y[i, C[k[ok]]]
        diff.append(float(g.mean()))
        for q in by:
            s = grp[i, A[ok]] == q
            if s.sum() >= 3:
                by[q].append(float(g[s].mean()))
    blk = max(1, R.H(h) // int(R.cfg["research"]["signal_step"]))
    f = lambda x: {"dates": len(x), "diff": float(np.mean(x)) if x else None, **dict(zip(("lo", "hi"), block_ci(np.array(x), blk, overlap=True) if x else (np.nan, np.nan)))}                                 # noqa: E731
    names = [f"上市 {lo}–{hi} 日" if hi < 10**8 else f"上市 {lo} 日以上" for lo, hi in AGES]
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "matched_share": float(np.mean(used)) if used else 0.0, "caliper": CALIPER, "all": f(diff), "by_age": [{"age": n, **f(by[k])} for k, n in enumerate(names)],
            "note": "差＝入選者減配對未入選者的毛報酬；同產業、同一組上市年齡、規模與成交額最接近。配不到的不算。"}


# ---------------------------------------------------------------- 短線標籤
def tops(R, res: dict, h: str = "mid", share: float = 0.10, eps: float = 1e-3) -> dict:
    """我們只買前幾名，整個母池的名次相關（IC）不一定代表前面那一段有用。每個有權重的因子：照它的方向取前一成（只算當天買得到、有值的），平均報酬減掉同一批股票的平均；
    開發期與歷史留出期分開。IC 為正但前一成不為正＝這個因子的用處在後段（避開爛的），不在前段（找到好的）。不改權重，只列出來。
    v3.50.0（RC16 P0-03）：前一成在看到報酬之前就固定（只看當天有沒有值、合不合格）；之後沒有報酬的（買不到、一直賣不掉）從平均裡拿掉，但不找別檔遞補，並記下比例——以前是先丟掉沒有報酬的再排名，等於用事後資訊換人。
    方向用最新一次的權重＝「拿今天的因子回頭看」；then_* 是「當時的權重真的有用到這個因子」的那幾期，方向也用當時的。"""
    a, v, spec, view, W = base(R, res, h)
    B, F = R.B, list(R.B.factors)
    y = labels(B, h)
    w = np.asarray(next(x for x in reversed(W) if x is not None), float)
    use = [j for j in np.argsort(-np.abs(w), kind="stable") if abs(w[j]) > eps]
    blk = max(1, R.H(h) // int(R.cfg["research"]["signal_step"]))
    top, ic, miss, then = (np.full((R.S, len(use)), np.nan) for _ in range(4))
    for i in range(R.first_oos, R.S):
        idx = view.members[i]
        ok0, got = _eligible(B, i, idx, spec), np.isfinite(y[i, idx])
        if got.sum() < 40:                                                                                # 還沒到期
            continue
        for q, j in enumerate(use):
            ok = ok0 & (np.asarray(B.a["U"][i, idx, j]) > 0)
            n = int(ok.sum())
            if n < 40:
                continue
            x, r = np.sign(w[j]) * view.Z[i][ok, j].astype(float), y[i, idx][ok]
            if x.std() == 0:
                continue
            k = max(4, int(round(n * share)))
            cut = np.sort(x)[-k]                                                                          # 同分（例如連續天數封頂）全部算進來，不靠排序位置決定
            sel, g = x >= cut, np.isfinite(r)
            miss[i, q] = float((sel & ~g).sum() / sel.sum())
            if (sel & g).any():
                top[i, q] = r[sel & g].mean() - r[g].mean()
            ic[i, q] = rank_corr(x, r)
            wt = None if W[i] is None else float(np.asarray(W[i])[j])
            if wt is not None and abs(wt) > eps:
                back = x if np.sign(wt) == np.sign(w[j]) else -x
                s2 = back >= np.sort(back)[-k]
                then[i, q] = r[s2 & g].mean() - r[g].mean() if (s2 & g).any() else np.nan
    rows = []
    zh = dict(zip(B.factors, B.meta["factor_zh"]))
    for q, j in enumerate(use):
        d = {"factor": F[j], "name": zh.get(F[j], F[j]), "weight": float(w[j])}
        for nm, s in (("dev", slice(R.first_oos, R.holdout)), ("holdout", slice(R.holdout, R.S))):
            x, c = top[s, q], ic[s, q]
            x, c = x[np.isfinite(x)], c[np.isfinite(c)]
            lo, hi = block_ci(x, blk, overlap=True)
            d |= {f"{nm}_top": float(x.mean()) if len(x) else None, f"{nm}_lo": lo, f"{nm}_hi": hi, f"{nm}_ic": float(c.mean()) if len(c) else None, f"{nm}_dates": int(len(x)), f"{nm}_missing": float(np.nanmean(miss[s, q])) if np.isfinite(miss[s, q]).any() else None}
        th = then[np.isfinite(then[:, q]), q]
        d |= {"then_top": float(th.mean()) if len(th) else None, "then_dates": int(len(th))}
        t1, t2, c1 = d["dev_top"], d["holdout_top"], d["dev_ic"]
        d["read"] = ("期數不足" if t1 is None or t2 is None else "前一成兩段都為正" if t1 > 0 and t2 > 0 else "只在後段有用（IC 為正、前一成不為正）" if (c1 or 0) > 0 and t1 <= 0 else "前一成只有一段為正" if t1 > 0 or t2 > 0 else "前一成兩段都不為正")
        rows.append(d)
    n = sum(r["read"] == "前一成兩段都為正" for r in rows)
    wt = sum(abs(r["weight"]) for r in rows if r["read"] == "前一成兩段都為正") / max(sum(abs(r["weight"]) for r in rows), 1e-12)
    return {"status": STATUS, "h": h, "rows": rows, "good": n, "good_weight": float(wt), "text": f"{len(rows)} 個有權重的因子裡，{n} 個（占權重 {wt:.0%}）在開發期與歷史留出期的前一成都贏過母池平均"}


def horizons(R, res: dict) -> dict:
    (rule, size), v, spec, view, W = base(R, res, "short")
    V5 = dataclasses.replace(v, label_h="short")
    W5, _ = R.schedule(rule, size, "short", V5)
    runs = {"現行（20 日標籤）": run(R.B, view, W, spec, start_i=R.first_oos), "純 5 日標籤": run(R.B, view, W5, spec, start_i=R.first_oos)}
    a, b = (r.tranches for r in runs.values())
    j = a[["i", "picks"]].merge(b[["i", "picks"]], on="i")
    ics = {k: partial_ic(R, view, (lambda w: (lambda i: view.Z[i] @ np.asarray(w[i], float) if w[i] is not None else np.full(len(view.members[i]), np.nan)))(w), "short") for k, w in (("現行（20 日標籤）", W), ("純 5 日標籤", W5))}
    return {"status": STATUS, "pool": f"{rule}{size}", "rows": [{"version": k, **metrics(r), "ic5": ics[k]["ic"]} for k, r in runs.items()], "swap": float(np.mean([len(set(x) - set(z)) for x, z in zip(j["picks_x"], j["picks_y"])])),
            "vs": paired(runs["純 5 日標籤"], runs["現行（20 日標籤）"]), "note": "短線與中線現在用同一組 20 日分數，只有持有天數與續抱門檻不同＝同一訊號、持有期不同。"}


ALL = {"tilts": lambda R, r, h: tilts(R, r, h), "caps": lambda R, r, h: caps(R, r, h), "increments": lambda R, r, h: increments(R, r, h), "chips": lambda R, r, h: chips(R, r, h), "tops": lambda R, r, h: tops(R, r, h), "matched": lambda R, r, h: matched(R, r, h),
       "horizons": lambda R, r, h: horizons(R, r)}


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
    out = {}
    for k, nm in (("tilts", "名次斜率與便宜對照"), ("caps", "動能營收分攤"), ("increments", "因子增量資訊"), ("chips", "籌碼增量組合"), ("horizons", "短線標籤對照"), ("tops", "因子前一成")):
        r = (ev.get(k) or {}).get("rows")
        if r:
            out[nm] = pd.DataFrame(r)
    for k, r in ((ev.get("caps") or {}).get("log") or {}).items():
        out[f"分攤逐期_{k.split(' ')[0]}"] = pd.DataFrame(r)
    m = ev.get("matched") or {}
    if m.get("all"):
        out["母池配對"] = pd.DataFrame([{"age": "全部", **m["all"]}, *m["by_age"]])
    return out
