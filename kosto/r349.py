"""v3.49 RC11：R2′ 影子模型（研究副本）與 RC11 工具函式（docs/v3.49_protocol.md）。

規格凍結於 RC11（spec = r2p-rc11）。本模組只產生研究名單與診斷：
  * 不改正式模型 B0、不寫入正式名單、不送單；
  * 資料契約任一項沒過 → 當天不發新名單（失效即停），不改用其他權重；
  * 所有數字只代表規則照規格運作，不代表績效（前瞻紀錄自 config r349.forward_from 起算）。

R2′（中線 20 日）：
  動能 t_mom120x20、t_high252 ｜ 營收 f_rev_yoy3、f_rev_accel、f_rev_rel ｜ 估值 f_ep、f_bp（EB 產業內百分位）｜
  穩健 t_lowidio_rc11、t_lowbeta_rc11 ｜ 籌碼 c_foreign20s、c_trust20s、c_inst60（對動能做連續分段殘差）
  核心四族 90%：(1−g)×等權 ＋ g×正 IC-IR 比例，g＝0.5·S/(S+U)；單族 ≤35%、動能＋營收 ≤55%；籌碼 10%。
  前 8 名、名次權重 1.5→0.5、續抱至名次跌出 16；四批、每批 20 日輪動一次。

v3.49.1 勘誤 E1（同儕審查 R-05／R-06／R-07／R-10；前瞻起算日 2026-12-21 之前修正，spec = r2p-rc11-e1）：
  同分先比動能族分數再比代號；估值改用 f_bp_rc11（負淨值排最後）；籌碼有效家數 < 150 時分段迴歸降為線性殘差；
  資料契約加「覆蓋率比前 20 期中位數驟降 > 5pp」「上市／上櫃分開檢查」「前一期有值、本期突然缺值 > 1%」。
  正常 500 檔母池下，分段迴歸、權重公式與名單規則都和 RC11 相同。
"""
from __future__ import annotations

import math
import warnings
from datetime import date

import numpy as np
import pandas as pd

SPEC = "r2p-rc11-e1"          # v3.49.1 勘誤 E1（前瞻開始前修正；RC11 定義不變，見 docs/v3.49.1_protocol.md）
SPEC_BASE = "r2p-rc11"
FAMILIES = {
    "mom": ("動能", ("t_mom120x20", "t_high252")),
    "rev": ("營收", ("f_rev_yoy3", "f_rev_accel", "f_rev_rel")),
    "val": ("估值", ("f_ep", "f_bp_rc11")),         # E1：f_bp_rc11＝負淨值排最後（R-06）
    "risk": ("穩健", ("t_lowidio_rc11", "t_lowbeta_rc11")),
    "chip": ("籌碼", ("c_foreign20s", "c_trust20s", "c_inst60")),
}
CORE = ("mom", "rev", "val", "risk")
FAM_ZH = {k: v[0] for k, v in FAMILIES.items()}
REQUIRED = tuple(f for _, fs in FAMILIES.values() for f in fs)
VALUATION = ("f_ep", "f_bp_rc11")
DEFAULTS = {"eb_k0": 10, "core_weight": 0.90, "chip_weight": 0.10, "family_cap": 0.35, "trend_cap": 0.55,
            "min_months": 36, "min_sections": 104, "min_section_n": 30, "nw_lag": 3, "n_pick": 8, "n_hold": 16,
            "pool_rule": "BLEND", "pool_size": 500, "knots": [0.2, 0.4, 0.6, 0.8], "reserve": 0.005,
            "stress_mult": 1.25, "model_mdd": 0.417, "etf_mdd": 0.34, "alarm_c": 2.392,
            "crit": {"first": 3.621, "second": 3.196, "third": 2.527}, "forward_from": "2026-12-21",
            # v3.49.1 E1（同儕審查）：小母池降階、覆蓋率驟降、突發缺值；L 增加 50%（容納 K4 時需明確選擇）
            "spline_min_n": 150, "cov_drop": 0.05, "sudden_missing": 0.01, "board_min_n": 30,
            "l_choices": [0.10, 0.20, 0.30, 0.40, 0.50]}
H_MID = 20
COST_RT = 2 * (0.001425 * 0.6 + 0.001) + 0.003          # 來回成本 0.671%（含滑價）


def params(B=None, cfg: dict | None = None) -> dict:
    """預設值 ← 設定檔 r349 區段（bundle 內附的設定優先，其次是本機設定檔）。"""
    p = dict(DEFAULTS)
    src = cfg
    if src is None and B is not None:
        src = (getattr(B, "meta", None) or {}).get("config")
    if not (src or {}).get("r349"):
        try:
            from .config import load_config
            src = load_config()
        except Exception:  # noqa: BLE001
            src = {}
    p.update((src or {}).get("r349") or {})
    return p


# ================================================================== 基本工具
def rowpct(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """mask 內的平均名次百分位（0～1），其他 NaN。x 可為 1 維或 2 維（逐列）。"""
    x = np.asarray(x, float)
    one = x.ndim == 1
    X, M = (x[None], np.asarray(mask, bool)[None]) if one else (x, np.asarray(mask, bool))
    Y = np.where(M & np.isfinite(X), X, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.DataFrame(Y)
        r = (df.rank(axis=1, method="average") - .5).div(df.count(axis=1).replace(0, np.nan), axis=0).to_numpy()
    return r[0] if one else r


def upct(B, i: int, name: str) -> np.ndarray:
    """研究資料包 U（全市場百分位，uint16，0＝缺值）→ 0～1，缺值 NaN。"""
    j = list(B.factors).index(name)
    u = np.asarray(B.a["U"][i, :, j], float)
    return np.where(u > 0, (u - 1) / 65534.0, np.nan)


def eligible_row(B, i: int, p: dict | None = None) -> np.ndarray:
    """R2′ 母池：BLEND 規則名次 1～500 且訊號日有成交（都是當時可見的資料）。"""
    p = p or params(B)
    tr = np.asarray(B.a["TRADE"][i], bool)
    ranks = B.a.get("RANKS")
    if ranks is None:
        return tr
    rules = list((B.meta or {}).get("rules") or ["ADV", "MCAP", "INST2Y", "KOSTO", "BLEND"])
    k = rules.index(p["pool_rule"]) if p["pool_rule"] in rules else len(rules) - 1
    rk = np.asarray(ranks[k, i])
    return tr & (rk >= 1) & (rk <= int(p["pool_size"]))


def eb_industry(pct_univ: np.ndarray, sectors, mask: np.ndarray, k0: float = 10) -> np.ndarray:
    """估值 Empirical Bayes 產業平滑：w_g·產業內百分位 + (1−w_g)·全池百分位，w_g = n_g/(n_g+k0)。
    產業不明（NA）→ 只用全池百分位。"""
    x = np.asarray(pct_univ, float)
    sec = np.asarray(sectors, object)
    m = np.asarray(mask, bool) & np.isfinite(x)
    univ = rowpct(x, m)
    out = np.full(x.shape, np.nan)
    out[m] = univ[m]
    for g in pd.unique(sec[m]):
        if g in (None, "NA", "", "nan"):
            continue
        idx = m & (sec == g)
        n = int(idx.sum())
        if n < 2:
            continue
        w = n / (n + float(k0))
        ind = rowpct(x, idx)
        out[idx] = w * ind[idx] + (1 - w) * univ[idx]
    return out


def chip_spline(chip: np.ndarray, mom: np.ndarray, valid: np.ndarray, knots=(0.2, 0.4, 0.6, 0.8),
                min_n: int = 150) -> tuple[np.ndarray, dict]:
    """籌碼對動能做連續分段線性迴歸（轉折點＝有效集合內動能的分位數），殘差在有效集合內排百分位；無效者 0.5。
    E1（R-10）：有效家數 < min_n（預設 150，每段平均約 30 檔）時改用線性殘差，避免 6 個參數配適小樣本；< 12 全部 0.5。"""
    chip, mom, valid = np.asarray(chip, float), np.asarray(mom, float), np.asarray(valid, bool)
    v = valid & np.isfinite(chip) & np.isfinite(mom)
    out = np.full(chip.shape, 0.5)
    diag = {"n": int(v.sum())}
    if v.sum() < 12:
        return out, {**diag, "mode": "none", "note": "有效家數不足，全部 0.5"}
    m = mom[v]
    if v.sum() < int(min_n):
        X = np.column_stack([np.ones(len(m)), m])
        diag["mode"] = "linear"
        diag["note"] = f"有效家數 {int(v.sum())} < {int(min_n)}：分段迴歸降為線性殘差"
    else:
        q = np.quantile(m, knots)
        X = np.column_stack([np.ones(len(m)), m] + [np.maximum(m - k, 0) for k in q])
        diag["mode"] = "spline"
    beta, *_ = np.linalg.lstsq(X, chip[v], rcond=None)
    res = chip[v] - X @ beta
    out[v] = rowpct(res, np.ones(len(res), bool))
    with np.errstate(invalid="ignore"):
        diag["pearson"] = float(np.corrcoef(out[v], m)[0, 1]) if out[v].std() > 0 else 0.0
        diag["spearman"] = float(pd.Series(out[v]).rank().corr(pd.Series(m).rank()))
        lin = np.linalg.lstsq(np.column_stack([np.ones(len(m)), m]), chip[v], rcond=None)[0]
    diag["ols_slope"] = float(lin[1])
    diag["flag"] = bool(max(abs(diag["pearson"]), abs(diag["spearman"])) > 0.10)
    return out, diag


def family_row(B, i: int, el: np.ndarray, p: dict | None = None) -> tuple[dict, dict]:
    """單一訊號日的五族分數（0～1 百分位）與有效旗標。核心族需 ≥60% 代表有效，缺的代表補 0.5。"""
    p = p or params(B)
    sectors = (B.meta or {}).get("sectors") or ["NA"] * len(B.tickers)
    fam, ok, diag = {}, {}, {}
    for k, (_, names) in FAMILIES.items():
        cols = []
        for f in names:
            x = upct(B, i, f)
            if f in VALUATION:
                cols.append(eb_industry(x, sectors, el, p["eb_k0"]))
            else:
                cols.append(rowpct(x, el))
        M = np.column_stack(cols)
        cov = np.isfinite(M).mean(axis=1)
        good = el & (cov >= 0.6 - 1e-9)
        raw = np.where(good, np.nanmean(np.where(np.isfinite(M), M, 0.5), axis=1), np.nan)
        ok[k] = good
        fam[k] = raw if k == "chip" else rowpct(raw, good)
    cv = ok["chip"] & ok["mom"]
    fam["chip"], diag["chip"] = chip_spline(fam["chip"], fam["mom"], cv, p["knots"], int(p.get("spline_min_n", 150)))
    fam["chip"] = np.where(el, fam["chip"], np.nan)
    return fam, {"ok": ok, **diag}


def score_row(fam: dict, ok: dict, w: dict) -> np.ndarray:
    """總分 0～100（50 為中性）；任一核心族無效 → 不計分（NaN）。"""
    s = np.zeros(len(fam["mom"]))
    for k, wk in w.items():
        s = s + wk * np.where(np.isfinite(fam[k]), fam[k], 0.5)
    core_ok = np.logical_and.reduce([ok[k] for k in CORE])
    return np.where(core_ok, 100 * s / sum(w.values()), np.nan)


# ================================================================== 族權重（依估計誤差收縮）
def nw_se(x, lag: int = 3) -> float:
    """平均數的 Newey-West 標準誤（Bartlett 權重）。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return float("nan")
    u = x - x.mean()
    g0 = float(u @ u) / n
    lrv = g0 + 2 * sum((1 - l / (lag + 1)) * float(u[l:] @ u[:-l]) / n for l in range(1, min(lag, n - 1) + 1))
    return math.sqrt(max(lrv, 0) / n)


def cap_trend(u: np.ndarray, raw: np.ndarray, cap: float = 0.35, trend: float = 0.55) -> np.ndarray:
    """單族 ≤ cap、動能＋營收（前兩族）≤ trend，依原始比例反覆重分到不動點。"""
    u, raw = np.asarray(u, float).copy(), np.asarray(raw, float)
    for _ in range(100):
        changed = False
        over = u > cap + 1e-15
        if over.any():
            ex = (u[over] - cap).sum()
            u[over] = cap
            free = u < cap - 1e-15
            u[free] += ex * raw[free] / raw[free].sum()
            changed = True
        t = u[0] + u[1]
        if t > trend + 1e-15:
            ex = t - trend
            u[:2] *= trend / t
            free = np.array([False, False, True, True]) & (u < cap - 1e-15)
            u[free] += ex * raw[free] / raw[free].sum()
            changed = True
        if not changed:
            break
    return u


def shrink_weights(ir, u_err, core: float = 0.90, cap: float = 0.35, trend: float = 0.55) -> tuple[np.ndarray, float]:
    """核心四族權重：u = core·[(1−g)/4 + g·a/S]，a=max(IC-IR,0)，S=Σa，g=0.5·S/(S+U)。回傳 (權重, g)。"""
    a = np.maximum(np.asarray(ir, float), 0.0)
    S = float(a.sum())
    U = float(np.nansum(np.asarray(u_err, float)))
    g = 0.0 if S <= 0 else 0.5 * S / (S + U)
    u = core * ((1 - g) / 4 * np.ones(4) + (g * a / S if S > 0 else 0))
    return cap_trend(u, u, cap, trend), g


def spearman(x: np.ndarray, y: np.ndarray, mask: np.ndarray, min_n: int = 30) -> float:
    m = np.asarray(mask, bool) & np.isfinite(x) & np.isfinite(y)
    if m.sum() < min_n:
        return float("nan")
    a = pd.Series(x[m]).rank().to_numpy()
    b = pd.Series(y[m]).rank().to_numpy()
    return float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")


def reestimation_rows(B) -> list[int]:
    """每半年重估：每年 1 月與 7 月的第一個訊號日。"""
    d = pd.DatetimeIndex(B.sig_dates)
    out, seen = [], set()
    for i, x in enumerate(d):
        key = (x.year, 1 if x.month <= 6 else 7)
        if key not in seen and x.month in (1, 7):
            seen.add(key)
            out.append(i)
    return out


def section_ic(B, fams: dict, els: np.ndarray, p: dict | None = None) -> np.ndarray:
    """每個訊號日（截面）四個核心族的 Spearman IC（對次日開盤起算 20 日報酬）；有效家數 < min_section_n → NaN。
    IC 與估權日無關，先算一次；估權時再依日期挑出可用的截面。"""
    p = p or params(B)
    fwd = np.asarray(B.a["FWD"][1], float)
    out = np.full((len(B.sig_pos), len(CORE)), np.nan)
    for k_ in range(len(B.sig_pos)):
        for j, k in enumerate(CORE):
            out[k_, j] = spearman(fams[k][k_], fwd[k_], els[k_], p["min_section_n"])
    return out


def ic_monthly(B, fams: dict, els: np.ndarray, ic_all: np.ndarray, p: dict | None = None, n: int = 12) -> list:
    """v3.49.1 快軌監控（同儕審查第四節）：最近 n 個「不重疊」的已到期截面（每 4 個訊號日取 1，約每月一次）
    的四族 IC、總分 IC（四族等權＋籌碼，與權重無關）與 Q5−Q1。只用來提示，不參與估權。"""
    p = p or params(B)
    sp = np.asarray(B.sig_pos, int)
    fwd = np.asarray(B.a["FWD"][1], float)
    done = [k for k in range(len(sp)) if sp[k] + H_MID + 1 <= sp[-1]]
    pick = sorted(done[::-1][::4][:n])
    out = []
    d = pd.DatetimeIndex(B.sig_dates)
    for k in pick:
        tot = sum((p["core_weight"] / 4 if f in CORE else p["chip_weight"]) * np.where(np.isfinite(fams[f][k]), fams[f][k], 0.5)
                  for f in FAMILIES)
        m = els[k] & np.isfinite(fwd[k]) & np.isfinite(fams["mom"][k])
        ic = spearman(tot, fwd[k], m, p["min_section_n"])
        q = None
        if m.sum() >= 50:
            s_, y = tot[m], fwd[k][m]
            lo, hi = np.quantile(s_, [0.2, 0.8])
            q = float(y[s_ >= hi].mean() - y[s_ <= lo].mean())
        out.append({"date": str(d[k].date()), "ic": None if not np.isfinite(ic) else float(ic), "q51": q,
                    **{f: (None if not np.isfinite(ic_all[k, j]) else float(ic_all[k, j])) for j, f in enumerate(CORE)}})
    return out


def estimate_weights(B, r: int, ic_all: np.ndarray, p: dict | None = None) -> dict:
    """以訊號日 r「當時」可知的資料估權重：只用 20 日報酬窗在 r 之前已結束的截面（擴張視窗）。"""
    p = p or params(B)
    sp = np.asarray(B.sig_pos, int)
    d = pd.DatetimeIndex(B.sig_dates)
    usable = np.where(sp + H_MID + 1 <= sp[r])[0]
    rows = [k_ for k_ in usable if np.isfinite(ic_all[k_]).all()]
    ic = {k: [float(ic_all[k_, j]) for k_ in rows] for j, k in enumerate(CORE)}
    n = len(rows)
    months = 0.0 if n == 0 else (d[r] - d[rows[0]]).days / 30.4375
    out = {"date": str(d[r].date()), "row": int(r), "sections": n, "months": round(months, 1)}
    sd = {k: float(np.std(ic[k], ddof=1)) if n > 2 else float("nan") for k in CORE}
    if n < p["min_sections"] or months < p["min_months"] or any(not (sd[k] > 0) for k in CORE):
        why = []
        if n < p["min_sections"]:
            why.append(f"截面 {n} < {p['min_sections']}")
        if months < p["min_months"]:
            why.append(f"視窗 {months:.0f} 個月 < {p['min_months']}")
        if any(not (sd[k] > 0) for k in CORE):
            why.append("有族的 IC 標準差為 0 或無法計算")
        return {**out, "state": "not_ready", "why": "；".join(why)}
    mean = {k: float(np.mean(ic[k])) for k in CORE}
    ir = np.array([mean[k] / sd[k] for k in CORE])
    uerr = np.array([nw_se(ic[k], p["nw_lag"]) / sd[k] for k in CORE])
    w, g = shrink_weights(ir, uerr, p["core_weight"], p["family_cap"], p["trend_cap"])
    state = "ready" if (ir > 0).any() else "all_nonpos"
    weights = {k: float(w[j]) for j, k in enumerate(CORE)}
    weights["chip"] = float(p["chip_weight"])
    trig = bool(abs(w[0] + w[1] - p["trend_cap"]) < 1e-9 and (ir[:2] > 0).any())
    return {**out, "state": state, "ir": {k: float(ir[j]) for j, k in enumerate(CORE)},
            "ic_mean": mean, "u": {k: float(uerr[j]) for j, k in enumerate(CORE)}, "S": float(np.maximum(ir, 0).sum()),
            "U": float(uerr.sum()), "g": float(g), "weights": weights, "trend_cap_hit": trig,
            "cap_hit": [k for j, k in enumerate(CORE) if w[j] >= p["family_cap"] - 1e-9]}


# ================================================================== 資料契約（失效即停）
def _coverage(B, i: int, el: np.ndarray) -> dict:
    """訊號日 i 在母池 el 內的籌碼覆蓋率（三個籌碼因子平均）與低 β 覆蓋率。"""
    if not np.asarray(el, bool).any():
        return {"chip": 0.0, "beta": 0.0}
    chip = float(np.mean([float(np.isfinite(upct(B, i, f))[el].mean()) for f in FAMILIES["chip"][1]]))
    beta = float(np.isfinite(upct(B, i, "t_lowbeta_rc11"))[el].mean())
    return {"chip": chip, "beta": beta}


def contract(B, i: int, el: np.ndarray, p: dict | None = None) -> list[dict]:
    """回傳檢查清單：{name, ok, text}。任一 ok=False → 當天不發新名單。
    E1（同儕審查 R-07）：籌碼與 0050 覆蓋率除了絕對門檻 50%，還要不低於前 20 期中位數 5 個百分點以上；
    上市、上櫃分開檢查（避免單一市場斷線被整體平均稀釋）；前一期有值、本期突然缺值的比例 ≤ 1%。"""
    p = p or params(B)
    out = []
    missing = [f for f in REQUIRED if f not in B.factors]
    out.append({"name": "必要因子", "ok": not missing,
                "text": f"R2′ 需要的 {len(REQUIRED)} 個因子都在資料包內" if not missing else "缺少：" + "、".join(missing) + "（等下一次 GitHub 資料包重建）"})
    if missing:
        return out
    tr = np.asarray(B.a["TRADE"], bool).sum(axis=1).astype(float)
    base = np.median(tr[max(0, i - 20):i]) if i >= 5 else tr[i]
    okc = abs(tr[i] - base) <= 0.03 * max(base, 1)
    out.append({"name": "家數區間", "ok": bool(okc), "text": f"有成交家數 {int(tr[i])}（前 20 期中位數 {int(base)}，容許 ±3%）"})
    U = B.a["U"]
    els = {k: eligible_row(B, k, p) for k in range(max(0, i - 60), i + 1)}
    bad = []
    for f in REQUIRED:
        j = list(B.factors).index(f)
        miss = lambda k: float((np.asarray(U[k, :, j]) == 0)[els[k]].mean()) if els[k].any() else 1.0  # noqa: E731
        now = miss(i)
        hist = [miss(k) for k in range(max(0, i - 60), i)]
        lim = (float(np.quantile(hist, 0.99)) if hist else 0.0) + 0.01
        if now > lim:
            bad.append(f"{f} {now:.0%}（上限 {lim:.0%}）")
    out.append({"name": "缺值率", "ok": not bad, "text": "各因子缺值率都在前 60 期 99 百分位內（容許 1 個百分點）" if not bad
                else "缺值率異常：" + "、".join(bad)})
    # E1：突發缺值（前一期有值、本期缺值）
    if i >= 1:
        both = els[i] & els[i - 1]
        jumps = []
        for f in REQUIRED:
            j = list(B.factors).index(f)
            was, now_ = np.asarray(U[i - 1, :, j]) > 0, np.asarray(U[i, :, j]) > 0
            r = float((was & ~now_)[both].sum() / max(int((was & both).sum()), 1))
            if r > float(p.get("sudden_missing", 0.01)):
                jumps.append(f"{f} {r:.1%}")
        out.append({"name": "突發缺值", "ok": not jumps,
                    "text": f"前一期有值、本期缺值的比例都在 {float(p.get('sudden_missing', 0.01)):.0%} 以內" if not jumps
                    else "突然缺值：" + "、".join(jumps) + "（可能是資料源改版或中斷）"})
    cov_now = _coverage(B, i, el)
    hist_cov = [_coverage(B, k, els[k]) for k in range(max(0, i - 20), i)]
    drop = float(p.get("cov_drop", 0.05))
    for key, name, zh in (("chip", "籌碼資料源", "籌碼因子覆蓋率"), ("beta", "0050 報酬", "低 β 覆蓋率")):
        med = float(np.median([h[key] for h in hist_cov])) if hist_cov else cov_now[key]
        ok = cov_now[key] >= 0.5 and cov_now[key] >= med - drop - 1e-12
        out.append({"name": name, "ok": bool(ok),
                    "text": f"{zh} {cov_now[key]:.0%}（前 20 期中位數 {med:.0%}；低於 50% 或驟降超過 {drop:.0%} 視為資料源中斷）"})
    boards = list((B.meta or {}).get("boards") or [])
    if len(boards) == len(B.tickers):
        bd = np.asarray([str(x or "") for x in boards], object)
        groups = [g for g in pd.unique(bd[el]) if g and int((el & (bd == g)).sum()) >= int(p.get("board_min_n", 30))]
        if len(groups) >= 2:
            weak = []
            for g in groups:
                m = el & (bd == g)
                c = _coverage(B, i, m)
                if c["chip"] < 0.5 or c["beta"] < 0.5:
                    weak.append(f"{g}（籌碼 {c['chip']:.0%}、低 β {c['beta']:.0%}）")
            out.append({"name": "上市上櫃分開", "ok": not weak,
                        "text": "、".join(groups) + " 各自的覆蓋率都 ≥ 50%" if not weak else "單一市場資料偏少：" + "、".join(weak)})
    out.append({"name": "母池", "ok": int(el.sum()) >= 2 * int(p["n_hold"]), "text": f"母池 {int(el.sum())} 檔"})
    return out


# ================================================================== 組合建構
def rank_weights(n: int) -> np.ndarray:
    w = np.linspace(1.5, 0.5, n) if n > 1 else np.ones(1)
    return w / w.sum()


def select(score: np.ndarray, tickers, prev_hold: list | None = None, n_pick: int = 8, n_hold: int = 16,
           mom: np.ndarray | None = None) -> list[dict]:
    """前 n_pick 名；同批上一期持股名次 ≤ n_hold 者續抱。名次權重 1.5→0.5。
    同分：E1（R-05）依 RC11 4.5 先比動能族分數（高者在前），再比代號；沒給動能分數時只比代號（3.49.0 行為）。"""
    tk = np.asarray(tickers, object)
    s = np.asarray(score, float)
    mm = np.zeros(len(s)) if mom is None else np.where(np.isfinite(np.asarray(mom, float)), np.asarray(mom, float), -1.0)
    order = sorted([j for j in range(len(s)) if np.isfinite(s[j])], key=lambda j: (-s[j], -mm[j], str(tk[j])))
    rank = {j: r + 1 for r, j in enumerate(order)}
    keep = []
    for t in prev_hold or []:
        hit = np.where(tk == t)[0]
        if len(hit) and hit[0] in rank and rank[hit[0]] <= n_hold:
            keep.append(int(hit[0]))
    chosen = list(dict.fromkeys(keep))
    for j in order:
        if len(chosen) >= n_pick:
            break
        if j not in chosen:
            chosen.append(j)
    chosen = sorted(chosen, key=lambda j: rank[j])[:n_pick]
    w = rank_weights(len(chosen))
    return [{"j": int(j), "ticker": str(tk[j]), "rank": int(rank[j]), "score": float(s[j]), "w": float(w[k]),
             "kept": int(j) in keep} for k, j in enumerate(chosen)]


# ================================================================== 主流程
def run(B, res: dict | None = None, log=None, prev_log: list | None = None, cfg: dict | None = None) -> dict:
    """每日研究呼叫：最新訊號日的 R2′ 影子名單、族權重、診斷與資料契約。不影響正式名單。"""
    p = params(B, cfg)
    say = log or (lambda *_: None)
    i = len(B.sig_pos) - 1
    d = pd.DatetimeIndex(B.sig_dates)
    el_now = eligible_row(B, i, p)
    out = {"spec": SPEC, "asof": str(d[i].date()), "row": int(i), "params": {k: p[k] for k in ("eb_k0", "core_weight", "chip_weight",
           "family_cap", "trend_cap", "n_pick", "n_hold", "forward_from")}, "forward": str(d[i].date()) >= str(p["forward_from"])}
    out["contract"] = contract(B, i, el_now, p)
    if not all(c["ok"] for c in out["contract"]):
        out["halt"] = "資料契約未通過：" + "；".join(c["text"] for c in out["contract"] if not c["ok"])
        say("R2′ 影子名單停發：" + out["halt"])
        return out
    S = len(B.sig_pos)
    fams = {k: np.full((S, len(B.tickers)), np.nan, np.float32) for k in FAMILIES}
    els = np.zeros((S, len(B.tickers)), bool)
    for k_ in range(S):
        els[k_] = eligible_row(B, k_, p)
        fr, _ = family_row(B, k_, els[k_], p)
        for k in FAMILIES:
            fams[k][k_] = fr[k]
    ic_all = section_ic(B, fams, els, p)
    out["ic_monthly"] = ic_monthly(B, fams, els, ic_all, p)
    hist = [estimate_weights(B, r, ic_all, p) for r in reestimation_rows(B) if r <= i]
    if not hist:
        hist = [estimate_weights(B, i, ic_all, p)]
    wt = hist[-1]
    out["weights"] = wt
    out["weights_history"] = [{k: h.get(k) for k in ("date", "state", "g", "weights", "sections", "months", "why")} for h in hist]
    fam, info = family_row(B, i, el_now, p)
    out["diag"] = {"chip": info["chip"], "valid": {k: int(v.sum()) for k, v in info["ok"].items()}, "pool": int(el_now.sum())}
    if wt["state"] == "not_ready":
        out["halt"] = "族權重未就緒（" + wt.get("why", "") + "）：該期不發新名單"
        say("R2′ 影子名單停發：" + out["halt"])
        return out
    w = wt["weights"] if wt["state"] == "ready" else {**{k: p["core_weight"] / 4 for k in CORE}, "chip": p["chip_weight"]}
    s = score_row(fam, info["ok"], w)
    batch = i % 4
    prev_hold = []
    for e in reversed(prev_log or []):
        if e.get("batch") == batch and e.get("spec") == SPEC and e.get("date") < out["asof"]:
            prev_hold = [x["ticker"] for x in e.get("picks", [])]
            break
    picks = select(s, B.tickers, prev_hold, int(p["n_pick"]), int(p["n_hold"]), mom=fam["mom"])
    names = (B.meta or {}).get("names") or [""] * len(B.tickers)
    order = np.argsort(-np.where(np.isfinite(s), s, -1))[:30]
    out["table"] = [{"ticker": str(B.tickers[j]), "name": str(names[j]), "score": float(s[j]), "rank": r + 1,
                     **{k: (float(fam[k][j]) if np.isfinite(fam[k][j]) else None) for k in FAMILIES},
                     "pick": any(x["j"] == j for x in picks)} for r, j in enumerate(order) if np.isfinite(s[j])]
    out["picks"] = [{k: v for k, v in x.items() if k != "j"} | {"name": str(names[x["j"]])} for x in picks]
    out["batch"] = int(batch)
    out["weights_used"] = w
    say(f"R2′ 影子名單（{out['asof']}，第 {batch + 1} 批）：" + "、".join(x["ticker"] for x in out["picks"]))
    return out


def log_lists(prev: list | None, out: dict, keep: int = 2000) -> list:
    """只新增、不覆寫：每個訊號日一筆（同日重跑取代同日那筆）。停發的日子也記錄原因。"""
    log = [e for e in (prev or []) if e.get("date") != out.get("asof")]
    e = {"date": out.get("asof"), "spec": SPEC, "row": out.get("row"), "forward": bool(out.get("forward"))}
    if out.get("halt"):
        e["halt"] = out["halt"]
    else:
        e["batch"] = out.get("batch")
        e["picks"] = [{"ticker": x["ticker"], "w": round(x["w"], 6), "rank": x["rank"]} for x in out.get("picks", [])]
        e["state"] = (out.get("weights") or {}).get("state")
    log.append(e)
    return log[-keep:]


def settle(B, log: list | None) -> dict:
    """前瞻紀錄描述統計（只用已到期的批次；費後、名次加權）。未滿 735 日不做任何判斷。"""
    d = [str(x) for x in pd.DatetimeIndex(B.sig_dates).date]
    fwd = np.asarray(B.a["FWD"][1], float)
    tk = list(B.tickers)
    rows = []
    for e in log or []:
        if not e.get("forward") or e.get("halt") or e.get("date") not in d or e.get("seal") == "late":          # v3.51.0 已經可以成交了才寫下的不算前瞻
            continue
        k = d.index(e["date"])
        r = [(x["w"], fwd[k, tk.index(x["ticker"])]) for x in e.get("picks", []) if x["ticker"] in tk]
        if not r or not all(np.isfinite(v) for _, v in r):
            continue
        rows.append({"date": e["date"], "net": float(sum(w * v for w, v in r) / sum(w for w, _ in r) - COST_RT)})
    n = len(rows)
    return {"n": n, "mean_net": float(np.mean([x["net"] for x in rows])) if n else None, "rows": rows[-12:],
            "note": "描述用；前瞻未滿 735 個交易日，不作任何換模判斷"}


# ================================================================== 帳戶層壓力預算（RC11 第 7 節）
def stress_of(mdd: float, mult: float = 1.25) -> float:
    return float(mult) * float(mdd)


def remaining_buffer(L: float, d: float) -> float:
    """剩餘緩衝 b = 1 − (1−L)/(1−d)；d 為以單位淨值計的目前回撤。"""
    return 1 - (1 - float(L)) / (1 - float(d))


def account_cap(L: float, d: float = 0.0, model_mdd: float = 0.417, reserve: float = 0.005,
                others: list | None = None, mult: float = 1.25) -> dict:
    """模型部位上限 = clip[0,1]((b − 準備 − Σ其他資產×其壓力) ÷ 模型壓力)。others：[(部位比例, 歷史最大回撤)]。"""
    b = remaining_buffer(L, d)
    oth = sum(float(w) * stress_of(m, mult) for w, m in (others or []))
    s = stress_of(model_mdd, mult)
    raw = (b - float(reserve) - oth) / s
    return {"buffer": b, "other_stress": oth, "model_stress": s, "cap": float(min(1.0, max(0.0, raw))), "raw": float(raw)}


def cap_status(held: float, cap: float, band: float = 0.05) -> dict:
    """超限立即提示（不設容忍帶）；5 個百分點的帶寬只用於「低配要不要補」。"""
    held, cap = float(held), float(cap)
    if held > cap + 1e-12:
        return {"level": "over", "gap": held - cap, "text": f"超過上限 {100 * (held - cap):.2f} 個百分點：立即停止新增風險，檢視可否減碼"}
    if cap - held > band:
        return {"level": "under", "gap": cap - held, "text": f"低於上限 {100 * (cap - held):.2f} 個百分點：可分批補足（每批成本另算）"}
    return {"level": "ok", "gap": cap - held, "text": "在上限內，差距小於 5 個百分點，不需調整"}


def unit_nav_drawdown(units_nav: list | np.ndarray) -> float:
    """以單位淨值（時間加權）計的目前回撤；出入金只增減單位數，不影響回撤。"""
    x = np.asarray(units_nav, float)
    x = x[np.isfinite(x)]
    return 0.0 if len(x) == 0 else float(1 - x[-1] / x.max())


def batch_cost(capital: float, exposure: float, n: int = 8, batches: int = 4, min_fee: float = 20,
               fee: float = 0.001425 * 0.6, tax: float = 0.003, slip: float = 0.001) -> dict:
    """每批金額與來回成本率（名次權重、每檔各買賣一次、最低手續費）。"""
    bt = float(capital) * float(exposure) / batches
    if bt <= 0:
        return {"batch": 0.0, "fee": 0.0, "rate": float("nan")}
    amt = bt * rank_weights(n)
    fees = 2 * np.maximum(min_fee, amt * fee)
    return {"batch": bt, "fee": float(fees.sum()), "rate": float((fees.sum() + (tax + 2 * slip) * bt) / bt)}


# ================================================================== v3.49.1 同儕審查 R-02／R-04／R-11：同一個帳戶引擎
MODEL_KEYS = ("short", "mid", "long")
MIX_ZH = {"short": "短線模型", "mid": "中線模型", "long": "長線模型", "0050": "含息 0050", "TSMC": "台積電", "cash": "現金"}


def mix_stress(mix: dict, mdd: dict, mult: float = 1.25) -> float:
    """配置的同步壓力跌幅＝Σ 比重 × 1.25 × 各自歷史最大回撤（現金 0）。mdd 缺的資產視為無法估計 → NaN。"""
    tot = 0.0
    for k, w in (mix or {}).items():
        if k == "cash" or not w:
            continue
        if k not in mdd or mdd[k] is None or not np.isfinite(float(mdd[k])):
            return float("nan")
        tot += float(w) * stress_of(float(mdd[k]), mult)
    return float(tot)


def required_L(mix: dict, mdd: dict, reserve: float = 0.005, mult: float = 1.25) -> float:
    """要容納這個配置（未回撤時），可承受回撤 L 至少要多少。"""
    return mix_stress(mix, mdd, mult) + float(reserve)


def fit_mix_to_L(mix: dict, L: float, mdd: dict, d: float = 0.0, reserve: float = 0.005, mult: float = 1.25) -> dict:
    """R-02：規則選出的組合（例如 K4）與帳戶壓力預算合成一套規則。
    先保留非模型資產（0050、台積電），模型部位依剩餘預算等比例下修；非模型資產本身就超過預算時，全部等比例下修。差額放現金。"""
    mix = {k: float(v) for k, v in (mix or {}).items() if v}
    budget = remaining_buffer(L, d) - float(reserve)
    s_m = sum(w * stress_of(mdd[k], mult) for k, w in mix.items() if k in MODEL_KEYS)
    s_o = sum(w * stress_of(mdd[k], mult) for k, w in mix.items() if k not in MODEL_KEYS and k != "cash")
    before = s_m + s_o
    if budget <= 0:
        fm = fo = 0.0
    elif before <= budget + 1e-12:
        fm = fo = 1.0
    elif s_o <= budget:
        fm, fo = (budget - s_o) / s_m if s_m > 0 else 1.0, 1.0
    else:
        fm = fo = budget / before
    new = {k: (w * (fm if k in MODEL_KEYS else fo) if k != "cash" else w) for k, w in mix.items()}
    new["cash"] = max(0.0, 1.0 - sum(v for k, v in new.items() if k != "cash"))
    after = sum(w * stress_of(mdd[k], mult) for k, w in new.items() if k != "cash")
    return {"mix": new, "conflict": bool(before > budget + 1e-12), "budget": float(budget), "stress_before": float(before),
            "stress_after": float(after), "needed_L": float(before + reserve), "scale_model": float(fm), "scale_other": float(fo)}


def forced_sell_path(L: float, held: float, model_mdd: float = 0.417, reserve: float = 0.005, mult: float = 1.25,
                     drops=(0.10, 0.20, 0.30, 0.40), others: list | None = None) -> list[dict]:
    """R-11：回撤預算的「順週期」性質（CPPI）。模型下跌時帳戶回撤加深、上限下降；若要守住上限，必須在低點賣出。
    假設其他資產與現金不變；只用來事先看清楚「跌多少要賣多少」，不是下單指令。"""
    rows = []
    for x in drops:
        acct = 1.0 - float(held) * float(x)
        d = 1.0 - acct
        nat = float(held) * (1 - float(x)) / acct
        a = account_cap(L, d, model_mdd, reserve, others, mult)
        rows.append({"drop": float(x), "acct_dd": float(d), "natural": float(nat), "cap": a["cap"], "sell": float(max(0.0, nat - a["cap"]))})
    return rows


def capital_no_min_fee(batches: int, n: int = 8, min_fee: float = 20, fee: float = 0.001425 * 0.6, exposure: float = 1.0) -> float:
    """R-04：要讓名次權重最小的一檔也不碰到最低手續費，模型部位（滿倉）需要的總資金。"""
    return float(min_fee) / float(fee) / float(rank_weights(n).min()) * int(batches) / max(float(exposure), 1e-9)


def effective_cost(capital: float, exposure: float = 1.0, batches_list=(1, 4, 12), n: int = 8, min_fee: float = 20,
                   fee: float = 0.001425 * 0.6, tax: float = 0.003, slip: float = 0.001) -> list[dict]:
    """R-04：依實際資金與批數計的來回成本（每檔各買賣一次、最低手續費）。回測假設的名目成本約 0.671%。"""
    nominal = 2 * (fee + slip) + tax
    rows = []
    for b in batches_list:
        bc = batch_cost(capital, exposure, n, b, min_fee, fee, tax, slip)
        amt = bc["batch"] * rank_weights(n)
        rows.append({"batches": int(b), "batch": bc["batch"], "smallest": float(amt.min()) if len(amt) else 0.0,
                     "hits": int((amt * fee < min_fee).sum()), "rate": bc["rate"], "extra": float(bc["rate"] - nominal),
                     "need": capital_no_min_fee(b, n, min_fee, fee, exposure)})
    return rows


# ================================================================== 落後警戒線（自我標準化，試行）
def alarm(diff_log: list | np.ndarray, kappa: float = 1.0, c: float = 2.392, every: int = 20, horizon: int = 245) -> list[dict]:
    """每 every 個交易日檢查一次（到 horizon 共 13 次）：Z = 累計對數落後 ÷ (當期日差標準差 × √t × √κ)。
    Z < −c 只觸發人工健檢，不自動停用或改權重。"""
    x = np.asarray(diff_log, float)
    looks = list(range(every, horizon + 1, every))
    if horizon not in looks:
        looks.append(horizon)
    out = []
    for t in looks:
        if t > len(x) or t < 2:
            continue
        y = x[:t]
        sd = float(np.std(y, ddof=1))
        z = float(y.sum() / (sd * math.sqrt(t) * math.sqrt(max(kappa, 1.0)))) if sd > 0 else float("nan")
        out.append({"t": t, "cum_log": float(y.sum()), "rel_wealth": float(math.exp(y.sum()) - 1), "z": z,
                    "line": float(-c * sd * math.sqrt(t) * math.sqrt(max(kappa, 1.0))), "alarm": bool(np.isfinite(z) and z < -c)})
    return out


# ================================================================== 實帳與紙上落差歸因（RC10 順序）
ATTR_STEPS = ("紙上建議", "使用者選擇", "委託股數", "成交股數", "成交時間", "成交價差", "費稅與其他")


def attribution(pnls: list[float], labels=ATTR_STEPS) -> dict:
    """依固定順序逐步替換、每步只改一項：pnls[k] 為第 k 步之後的損益。各步差額加總必須等於總差（不設殘差過關）。"""
    p = [float(x) for x in pnls]
    rows = [{"step": labels[0], "pnl": p[0], "diff": None}]
    for k in range(1, len(p)):
        rows.append({"step": labels[k], "pnl": p[k], "diff": p[k] - p[k - 1]})
    tot = p[-1] - p[0]
    s = sum(r["diff"] for r in rows[1:])
    return {"rows": rows, "total": tot, "check": abs(s - tot) < 1e-9}


def attribution_example() -> dict:
    """RC10 第 13 頁的逐元案例：合計 −358 元，其中 −250 元來自送單與成交數量。"""
    return attribution([100 * (105 - 100), 100 * (105 - 100), 80 * (105 - 100), 50 * (105 - 100), 50 * (105 - 101),
                        50 * (105 - 102), 50 * (105 - 102) - 8])


# ================================================================== 確認性檢定（QS 核 fixed-b）與 Holm
def qs_weights(T: int, b: float = 0.2) -> np.ndarray:
    M = b * T
    x = np.arange(1, T) / M
    z = 6 * np.pi * x / 5
    return 25 / (12 * np.pi ** 2 * x ** 2) * (np.sin(z) / z - np.cos(z))


def qs_t(x, b: float = 0.2) -> float:
    """平均數的 QS 核 fixed-b HAC t 值（使用全部落後期）。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    T = len(x)
    if T < 10:
        return float("nan")
    u = x - x.mean()
    L = 1 << int(np.ceil(np.log2(2 * T)))
    F = np.fft.rfft(u, L)
    ac = np.fft.irfft(F * np.conj(F), L)[:T] / T
    lrv = ac[0] + 2 * float((ac[1:] * qs_weights(T, b)).sum())
    return float(x.mean() / math.sqrt(lrv / T)) if lrv > 0 else float("nan")


def holm(tstats: dict, crit: dict | None = None) -> dict:
    """三個假說的 t 值由大到小，依序比第一、二、三關臨界值；第一個未過即停。"""
    c = crit or DEFAULTS["crit"]
    gates = [c["first"], c["second"], c["third"]]
    order = sorted(tstats, key=lambda k: -(tstats[k] if np.isfinite(tstats[k]) else -1e9))
    out, stop = {}, False
    for g, k in zip(gates, order):
        passed = (not stop) and np.isfinite(tstats[k]) and tstats[k] > g
        out[k] = {"t": tstats[k], "gate": g, "reject": bool(passed)}
        stop = stop or not passed
    return out


def calibrate(n: int = 20000, seed: int = 20261219, T: int = 735, b: float = 0.2, safety: float = 0.9,
              alphas=(1 / 60, 1 / 40, 1 / 20), chunk: int = 5000) -> dict:
    """P1 用：12 種情境（相依 1/5/20/40/60 日 × 常態／t(4)，加兩種波動叢聚）在 safety×α 的上分位數取最大。
    正式校準每格 ≥ 1,000,000 次（GitHub 手動執行）；App 不會呼叫。"""
    rng = np.random.default_rng(seed)
    w = qs_weights(T, b)
    L = 1 << int(np.ceil(np.log2(2 * T)))

    def gen(m, k, tails=False, vol=False):
        e = rng.standard_t(4, (m, T + k - 1)) / np.sqrt(2) if tails else rng.standard_normal((m, T + k - 1))
        cs = np.hstack([np.zeros((m, 1)), np.cumsum(e, 1)])
        x = (cs[:, k:] - cs[:, :-k]) / np.sqrt(k)
        if vol:
            h = np.zeros((m, T))
            z = rng.standard_normal((m, T)) * 0.2 * np.sqrt(1 - 0.98 ** 2)
            for t in range(1, T):
                h[:, t] = 0.98 * h[:, t - 1] + z[:, t]
            x = x * np.exp(h * 2.5)
        return x

    def stat(x):
        m = x.mean(1, keepdims=True)
        u = x - m
        F = np.fft.rfft(u, L, axis=1)
        ac = np.fft.irfft(F * np.conj(F), L, axis=1)[:, :T] / T
        return m[:, 0] / np.sqrt(np.maximum(ac[:, 0] + 2 * (ac[:, 1:] * w).sum(1), 1e-18) / T)
    cells = [dict(k=k, tails=t) for k in (1, 5, 20, 40, 60) for t in (False, True)] + [dict(k=20, vol=True), dict(k=1, vol=True)]
    q = {a: [] for a in alphas}
    for c in cells:
        s = np.concatenate([stat(gen(min(chunk, n), **c)) for _ in range(max(1, n // chunk))])
        for a in alphas:
            q[a].append(float(np.quantile(s, 1 - safety * a)))
    names = ("first", "second", "third")
    return {names[j]: max(q[a]) for j, a in enumerate(alphas)} | {"n_per_cell": n, "cells": len(cells)}


# ================================================================== 急跌段閘門與下行 β
def crash_segments(bench_daily, dates=None, thr: float = -0.15) -> list[dict]:
    """含息 0050 自前高回撤到 thr 以下的段落：自前高日到最低收盤日；收盤突破原前高才重置。"""
    r = np.nan_to_num(np.asarray(bench_daily, float))
    idx = np.cumprod(1 + r)
    dts = list(dates) if dates is not None else list(range(len(r)))
    segs, peak, pk, trough, tk, deep = [], idx[0], 0, idx[0], 0, False
    for t in range(1, len(idx)):
        if idx[t] >= peak:
            if deep:
                segs.append({"start": dts[pk], "end": dts[tk], "i0": pk, "i1": tk, "depth": float(trough / peak - 1)})
            peak, pk, trough, tk, deep = idx[t], t, idx[t], t, False
        else:
            if idx[t] < trough:
                trough, tk = idx[t], t
            if idx[t] / peak - 1 <= thr:
                deep = True
    if deep:
        segs.append({"start": dts[pk], "end": dts[tk], "i0": pk, "i1": tk, "depth": float(trough / peak - 1), "open": True})
    return segs


def crash_gate(cand_daily, base_daily, segments: list[dict], avg_floor: float = -0.02, worst_floor: float = -0.05) -> dict:
    """各段（候選 − B1b）累積報酬差的等權平均 ≥ −2pp，且最差一段 ≥ −5pp。"""
    c, b = np.nan_to_num(np.asarray(cand_daily, float)), np.nan_to_num(np.asarray(base_daily, float))
    diffs = []
    for s in segments:
        sl = slice(s["i0"] + 1, s["i1"] + 1)
        diffs.append(float(np.prod(1 + c[sl]) - np.prod(1 + b[sl])))
    if not diffs:
        return {"n": 0, "pass": None, "diffs": [], "text": "開發期沒有符合條件的急跌段"}
    avg, worst = float(np.mean(diffs)), float(np.min(diffs))
    ok = avg >= avg_floor and worst >= worst_floor
    return {"n": len(diffs), "avg": avg, "worst": worst, "diffs": diffs, "pass": bool(ok),
            "text": f"{len(diffs)} 段：平均差 {avg:+.2%}、最差 {worst:+.2%} → {'通過' if ok else '未通過（不得換模）'}"}


def downside_beta(r, m) -> float:
    """0050 下跌日的 β。"""
    r, m = np.asarray(r, float), np.asarray(m, float)
    k = np.isfinite(r) & np.isfinite(m) & (m < 0)
    if k.sum() < 20:
        return float("nan")
    mm = m[k] - m[k].mean()
    return float(((r[k] - r[k].mean()) * mm).sum() / (mm * mm).sum())


# ================================================================== 制度日曆與升降單位
REGIME_CALENDAR = (
    {"date": "2026-08-10", "item": "處置期間 10→5 個營業日、處置股約每 2 分鐘撮合、千金股注意標準放寬",
     "effect": "處置旗標與可交易性重播依生效日切換"},
    {"date": "2026-12-07", "item": "盤中零股 08:30 委託、09:00 與整股同步開盤（兩市場暫緩開盤獨立）",
     "effect": "零股獨立帳與價格，不得用整股開盤價替代"},
    {"date": "2026-12-18", "item": "注意股第 1 款：6 日累積漲跌幅 32%→35%、差幅 20→30 個百分點、刪除 50 元價差；增訂彈性處置權限",
     "effect": "回測標記制度斷點；注意與處置旗標依新標準"},
    {"date": "2027-07-05", "item": "千元以上股票升降單位 5→1 元；盤中零股撮合間隔 1 秒（2026-11-18 公告）",
     "effect": "tick_size 依生效日"},
)


def regime_at(day) -> list[dict]:
    """某一天已生效的制度變更。"""
    s = str(pd.Timestamp(day).date())
    return [r for r in REGIME_CALENDAR if r["date"] <= s]


def tick_size(price: float, day=None) -> float:
    """上市股票升降單位（2027-07-05 起千元以上改 1 元）。"""
    p = float(price)
    s = str(pd.Timestamp(day or date.today()).date())
    if p < 10:
        return 0.01
    if p < 50:
        return 0.05
    if p < 100:
        return 0.1
    if p < 500:
        return 0.5
    if p < 1000:
        return 1.0
    return 1.0 if s >= "2027-07-05" else 5.0



def weight_diag(history: list | None) -> dict:
    """v3.49.5（RC12 p.7「正式驗證還差三件事」之一）：每次重估的 g、上限後權重、最大族、與上一次相比最大族是否改變（翻轉）。
    真實的四族 IC 相關矩陣、落後相關與標準誤要用實際資料包跑（GitHub 每日研究）；這裡只整理已算出的歷史。"""
    rows, prev_top = [], None
    for h in history or []:
        w = h.get("weights") or {}
        if not w:
            continue
        top = max(w, key=lambda k: w[k])
        rows.append({"date": h.get("date"), "state": h.get("state"), "g": h.get("g"), "top": top, "top_w": float(w[top]),
                     "flip": prev_top is not None and top != prev_top, "weights": dict(w)})
        prev_top = top
    n = len(rows)
    return {"n": n, "flip_rate": (sum(r["flip"] for r in rows[1:]) / (n - 1)) if n > 1 else None, "rows": rows}
