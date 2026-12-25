"""v3.44 全因子綜合評分（KOSTO 綜合分，docs/v3.44_composite_protocol.md）。

每個因子在全市場的百分位 → 分 8 族平均 → 族百分位 → 族權重加總成 0～100 分。
族權重兩個候選：C1＝族 IC-IR（只用已到期的歷史、每 6 個月重估、與等權各半、單族 ≤35%）；C2＝等權。
驗證：十分組單調性、門檻 {60,65,70,75,80} 在開發期選、歷史留出期只報告；同一批訊號日與正式模型的名單比較。
只做排名與研究，不直接改正式模型；要改模型只能走影子模型 W15／W16（kosto/watch.py）前瞻 120 個交易日。
"""
from __future__ import annotations

import warnings

import numpy as np
from .observations import moments, finite_mean
import pandas as pd

from .stats import rank_corr

HZ = ("short", "mid", "long")
HKEY = {"short": 0, "mid": 1, "long": 2}
HZ_ZH = {"short": "短線", "mid": "中線", "long": "長線"}
THRESHOLDS = (60, 65, 70, 75, 80)
COST_RT = 2 * (0.001425 * 0.6 + 0.001) + 0.003          # 來回成本（手續費 6 折＋證交稅）含滑價約 0.67%
MIN_ADV = 1e7                                   # 20 日均成交金額 ≥ 1,000 萬元
MIN_COVER = 0.8                                 # 有資料的族權重合計至少 80%
SHRINK, CAP = 0.5, 0.35
FORWARD_FROM = "2026-12-16"

FAMILIES = {
    "mom": ("動能趨勢", ("t_mom20", "t_mom60", "t_mom120x20", "t_rs120", "t_ma_align", "t_above_ma60", "t_high20", "t_high60",
                     "t_high252", "t_rmom240", "t_mom_secrel")),
    "tech": ("短線技術", ("t_rev5", "t_kd", "t_macd", "t_rsi_health")),
    "risk": ("穩健低波動", ("t_lowvol", "t_lowidio", "t_skew60", "t_max20")),
    "chip": ("籌碼", ()),          # c_*
    "rev": ("營收", ()),           # f_rev_*
    "fund": ("獲利估值", ()),      # 其餘 f_*
    "link": ("國際產業連動", ("t_ind_mom",)),   # + g_*
    "kosto": ("科斯托蘭尼", ()),   # k_*
}
FAM_ZH = {k: v[0] for k, v in FAMILIES.items()}
FAM_COLOR = {"mom": "#2743d3", "tech": "#e0a100", "risk": "#7f8fe8", "chip": "#a3246f", "rev": "#159a90", "fund": "#d9632b", "link": "#5f636c", "kosto": "#b9bdc6"}      # v3.49.9 與全站圖表同一組色


def family_of(name: str) -> str | None:
    for k, (_, names) in FAMILIES.items():
        if name in names:
            return k
    if name.startswith("c_"):
        return "chip"
    if name.startswith("f_rev"):
        return "rev"
    if name.startswith("f_"):
        return "fund"
    if name.startswith("g_"):
        return "link"
    if name.startswith("k_"):
        return "kosto"
    return None


def family_index(B, h: str) -> dict:
    """{族: [因子欄位]}：direction=+1 而且適用這個期間的因子。"""
    out = {}
    dirs, hzs = B.meta["directions"], B.meta["horizons"]
    for j, f in enumerate(B.factors):
        if int(dirs[j]) != 1 or h not in hzs[j]:
            continue
        k = family_of(f)
        if k:
            out.setdefault(k, []).append(j)
    return {k: out[k] for k in FAMILIES if k in out}


def eligible(B) -> np.ndarray:
    tr = np.asarray(B.a["TRADE"], bool)
    cap = np.nan_to_num(np.asarray(B.a["CAP"], float))
    # Use membership at each signal, never the union over future dates.
    ranks = B.a.get("RANKS")
    if ranks is not None:
        maximum = max(((B.meta.get("config") or {}).get("pools") or {}).get("sizes") or [200])
        tr = tr & ((ranks>=1) & (ranks<=maximum)).any(axis=0)
    return tr & (cap >= MIN_ADV)


def _rowpct(X: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """每一列（訊號日）在 mask 內的百分位（0～1，平均名次），其他 NaN。"""
    Y = np.where(mask & np.isfinite(X), X, np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = pd.DataFrame(Y)
        r = (df.rank(axis=1,method="average")-.5).div(df.count(axis=1).replace(0,np.nan),axis=0).to_numpy()
    return r.astype(np.float32)


def family_pct(B, h: str, rows=None, elig: np.ndarray | None = None) -> tuple[np.ndarray, list]:
    """[列, 股, 族] 族百分位（0～1）。rows＝只算哪些訊號日（None＝全部）。"""
    fi = family_index(B, h)
    U = B.a["U"]
    rows = np.arange(U.shape[0]) if rows is None else np.asarray(rows, int)
    el = (eligible(B) if elig is None else elig)[rows]
    out = np.full((len(rows), U.shape[1], len(fi)), np.nan, np.float32)
    for k, (fam, idx) in enumerate(fi.items()):
        u = U[rows][:, :, idx].astype(np.float32)
        p = np.where(u > 0, (u - 1) / 65534.0, np.nan)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            coverage = np.isfinite(p).mean(axis=2)
            m = np.where(coverage>=.6, np.nan_to_num(p, nan=.5).mean(axis=2), np.nan)
        out[:, :, k] = _rowpct(m, el)
    return out, list(fi)


def combine(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    """族百分位 × 權重 → 0～100；有資料的權重 < MIN_COVER 時 NaN。P 可為 [股, 族] 或 [列, 股, 族]。"""
    w = np.asarray(w, float)
    ok = np.isfinite(P)
    if not np.all(np.isfinite(w)) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("invalid factor weights")
    num = np.sum(np.where(ok, P, 0.5) * w, axis=-1)
    den = np.sum(ok * w, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = 100 * num / w.sum()
    return np.where(den >= MIN_COVER * w.sum() - 1e-9, s, np.nan).astype(np.float32)


def _spearman_rows(X: np.ndarray, Y: np.ndarray, mask: np.ndarray, min_n: int = 30) -> np.ndarray:
    out = np.full(X.shape[0], np.nan)
    for i in range(X.shape[0]):
        m = mask[i] & np.isfinite(X[i]) & np.isfinite(Y[i])
        if m.sum() < min_n:
            continue
        a = pd.Series(X[i, m]).rank().to_numpy()
        b = pd.Series(Y[i, m]).rank().to_numpy()
        if a.std() > 0 and b.std() > 0:
            out[i] = np.corrcoef(a, b)[0, 1]
    return out


_IC: dict = {}
LAST: dict = {}          # v3.48：同一程序內最後一次計分（給決策層 kosto/compdecide.py 重用；不進輸出、不改結果）


def bundle_key(B) -> tuple:
    return (id(B), len(B.sig_pos), len(B.tickers), str(pd.DatetimeIndex(B.sig_dates)[-1]), str((B.meta or {}).get("built", "")))


def family_ic(B, h: str, P: np.ndarray, el: np.ndarray) -> np.ndarray:
    """[訊號日, 族] 族百分位與之後報酬的等級相關（每日研究與影子模型共用，算一次就記住）。"""
    import hashlib
    key = (h, P.shape, hashlib.sha256(np.ascontiguousarray(P)).digest(),
           hashlib.sha256(np.ascontiguousarray(el)).digest(),
           hashlib.sha256(np.ascontiguousarray(B.a["FWD"][HKEY[h]])).digest())
    if key not in _IC:
        while len(_IC) >= 6:
            _IC.pop(next(iter(_IC)))
        fwd = np.asarray(B.a["FWD"][HKEY[h]], float)
        _IC[key] = np.stack([_spearman_rows(P[:, :, k], fwd, el) for k in range(P.shape[2])], axis=1)
    return _IC[key]


class Calendar:
    """與正式研究相同的時間切分：第一個樣本外日、每 6 個月重估點、最後 12 個月歷史留出。"""

    def __init__(self, B):
        r = (B.meta.get("config") or {}).get("research") or {}
        sd = pd.DatetimeIndex(B.sig_dates)
        self.S = len(sd)
        self.sp = np.asarray(B.sig_pos, int)
        self.step = int(r.get("signal_step", 5))
        self.first_oos = int(sd.searchsorted(sd[0] + pd.DateOffset(months=int(r.get("train_min_months", 24)))))
        self.holdout = int(sd.searchsorted(sd[-1] - pd.DateOffset(months=int(r.get("holdout_months", 12)))))
        self.retrain = []
        d = sd[min(self.first_oos, self.S - 1)]
        while True:
            i = int(sd.searchsorted(d))
            if i >= self.S:
                break
            self.retrain.append(i)
            d = d + pd.DateOffset(months=int(r.get("retrain_months", 6)))
        self.dates = sd

    def train_rows(self, upto_i: int, H: int) -> np.ndarray:
        cut = self.sp[upto_i] if upto_i < self.S else self.sp[-1] + 1
        return np.where(self.sp + H + 1 <= cut)[0]


def fam_weights(ic: np.ndarray, rows: np.ndarray, mode: str) -> np.ndarray:
    nf = ic.shape[1]
    if nf==0: raise ValueError("無可用因子族")
    ew = np.full(nf, 1.0 / nf)
    if mode == "C2" or len(rows) < 12 or nf*CAP<1:
        return ew
    x = ic[rows]
    mu, sd, n = moments(x)
    raw = np.divide(mu, sd, out=np.zeros_like(mu), where=(n>=12)&(mu>0)&(sd>0))
    if raw.sum() <= 0:
        return ew
    w = SHRINK * raw / raw.sum() + (1 - SHRINK) * ew
    for _ in range(20):                                   # 單族上限 35%
        over = w > CAP + 1e-12
        if not over.any():
            break
        ex = (w[over] - CAP).sum()
        w[over] = CAP
        w[~over] += ex * w[~over] / w[~over].sum()
    return w / w.sum()


def schedule(cal: Calendar, ic: np.ndarray, H: int, mode: str) -> tuple[np.ndarray, list]:
    nf = ic.shape[1]
    W = np.tile(np.full(nf, 1.0 / nf), (cal.S, 1))
    hist = []
    pts = [i for i in cal.retrain if i < cal.holdout] + [cal.S]
    for a, b in zip(pts[:-1], pts[1:]):
        w = fam_weights(ic, cal.train_rows(a, H), mode)
        W[a:b] = w
        hist.append({"from": str(cal.dates[a].date()), "w": w.round(4).tolist()})
    return W, hist


def _tstat(x: np.ndarray, H: int, step: int) -> float:
    x = x[np.isfinite(x)]
    if len(x) < 3 or x.std(ddof=1) <= 0:
        return np.nan
    return float(x.mean() / (x.std(ddof=1) / np.sqrt(len(x))) * np.sqrt(min(1.0, step / max(H, 1))))


MIN_KNOWN = 0.80                                # 母池裡至少八成股票有到期報酬，這一天才算到期


def _excess(f: np.ndarray, sel, uni) -> float:
    """一份名單的超額：名單在 t 日凍結；買不到或沒有報酬的席位留現金（0），不換人、也不因為一檔停牌就丟掉整天。母池平均只算買得到的。
    v3.49.8：門檻驗證與正式模型共用這一個函式（以前一個整日作廢、一個逐檔跳過，兩邊不能比）。"""
    u = f[uni]
    k = np.isfinite(u)
    if not len(sel) or k.sum() < 30 or k.mean() < MIN_KNOWN:
        return float("nan")
    return float(np.nan_to_num(f[sel]).mean() - u[k].mean())


def threshold_series(S: np.ndarray, fwd: np.ndarray, el: np.ndarray, T: float) -> tuple[np.ndarray, np.ndarray]:
    """Select using information at t. No substitution when a selected outcome is missing."""
    ex = np.full(S.shape[0], np.nan)
    n = np.zeros(S.shape[0])
    for i in range(S.shape[0]):
        idx = np.flatnonzero(el[i] & np.isfinite(S[i]))
        sel = idx[S[i,idx]>=T]
        sel = sel[np.argsort(-S[i,sel], kind="stable")[:15]]
        n[i] = len(sel)
        ex[i] = _excess(fwd[i], sel, idx)
    return ex, n


def deciles(S: np.ndarray, fwd: np.ndarray, el: np.ndarray, rows) -> list:
    acc = [[] for _ in range(10)]
    for i in rows:
        m = el[i] & np.isfinite(S[i]) & np.isfinite(fwd[i])
        if m.sum() < 50:
            continue
        s, y = S[i, m], fwd[i, m]
        y = y - y.mean()
        q = np.minimum(9, (pd.Series(s).rank(pct=True).to_numpy() * 10).astype(int))
        for d in range(10):
            if (q == d).any():
                acc[d].append(float(y[q == d].mean()))
    return [float(np.mean(a)) if a else np.nan for a in acc]


def main_model_series(B, tranches, fwd: np.ndarray, el: np.ndarray) -> np.ndarray:
    out = np.full(fwd.shape[0], np.nan)
    if tranches is None or not hasattr(tranches, "iterrows"):
        return out
    tix = {t: j for j, t in enumerate(B.tickers)}
    for _, r in tranches.iterrows():
        i = int(r["i"])
        if i >= fwd.shape[0]:
            continue
        out[i] = _excess(fwd[i], [tix[t] for t in r["picks"] if t in tix], np.flatnonzero(el[i]))
    return out


def _seg(x: np.ndarray, rows, H: int, step: int, cost: float = 0.0) -> dict:
    v = x[rows]
    v = v[np.isfinite(v)] - cost
    from .evidence import block_ci
    lo, hi = block_ci(v, max(1, int(np.ceil(H / step))), overlap=True)                     # v3.49.8 日期區塊自助法 90% 區間（重疊持有期不是獨立樣本）
    return {"n": int(len(v)), "mean": float(v.mean()) if len(v) else np.nan, "lo": lo, "hi": hi, "t": _tstat(v, H, step),
            "hit": float((v > 0).mean()) if len(v) else np.nan}


def run(B, res: dict | None = None, horizons=HZ, log=None) -> dict:
    """每日研究：三個期間的綜合分（含權重時序、門檻驗證、與正式模型比較、最新排名）。"""
    out = {"protocol": "docs/v3.44_composite_protocol.md", "forward_from": FORWARD_FROM, "thresholds": list(THRESHOLDS),
           "cost_rt": COST_RT, "min_adv": MIN_ADV, "fam_zh": FAM_ZH}
    if "U" not in B.a or "FWD" not in B.a:
        return out
    cal = Calendar(B)
    el = eligible(B)
    hd = B.meta.get("horizon_days") or {"short": 5, "mid": 20, "long": 60}
    for h in horizons:
        try:
            out[h] = _one(B, h, int(hd[h]), cal, el, ((res or {}).get("horizons") or {}).get(h, {}).get("tranches"))
            if log:
                v = out[h]["valid"]
                log(f"綜合分 {HZ_ZH[h]}：採用 {out[h]['mode']}、門檻 {out[h]['T']}、歷史留出扣成本 {v['hold']['mean']:+.2%}（t={v['hold']['t']:.1f}）"
                    f"、十分組相關 {v['mono']:.2f} → {'通過' if v['pass'] else '未通過'}")
        except Exception as e:  # noqa: BLE001
            out[h] = {"error": f"{type(e).__name__}: {e}"}
            if log:
                log(f"綜合分 {h} 略過：{e}")
    return out


def _one(B, h: str, H: int, cal: Calendar, el: np.ndarray, tranches) -> dict:
    P, fams = family_pct(B, h, elig=el)
    fwd = np.asarray(B.a["FWD"][HKEY[h]], float)
    ic = family_ic(B, h, P, el)
    dev = np.arange(cal.first_oos, cal.holdout)
    if cal.holdout < cal.S:
        dev = dev[cal.sp[dev]+H+1<=cal.sp[cal.holdout]]
    hold = np.arange(cal.holdout, cal.S)
    hold = hold[cal.sp[hold]+H+1<=cal.sp[-1]]
    cs = (B.meta.get("config") or {}).get("costs") or {}
    cost_rt = 2*(cs.get("fee",.001425)*cs.get("fee_discount",.6)+cs.get("slippage",.001))+cs.get("tax",.003)
    oos = np.arange(cal.first_oos, cal.S)
    cand = {}
    for mode in ("C1", "C2"):
        W, hist = schedule(cal, ic, H, mode)
        S_ = np.stack([combine(P[i], W[i]) for i in range(cal.S)])
        sic = _spearman_rows(S_, fwd, el)
        cand[mode] = {"W": W, "hist": hist, "S": S_, "ic_dev": float(finite_mean(sic[dev])) if len(dev) else np.nan,
                      "ic_hold": float(finite_mean(sic[hold])) if len(hold) else np.nan}
    mode = "C1" if (np.nan_to_num(cand["C1"]["ic_dev"], nan=-9) >= np.nan_to_num(cand["C2"]["ic_dev"], nan=-9)) else "C2"
    S_ = cand[mode]["S"]
    LAST[h] = {"key": bundle_key(B), "mode": mode, "fams": fams, "P_last": P[-1],
               **{m: {"S": cand[m]["S"], "W": cand[m]["W"], "ic_dev": cand[m]["ic_dev"]} for m in cand}}
    tab, best = [], None
    for T in THRESHOLDS:
        ex, n = threshold_series(S_, fwd, el, T)
        d, ho = _seg(ex, dev, H, cal.step, cost_rt), _seg(ex, hold, H, cal.step, cost_rt)
        dg = _seg(ex, dev, H, cal.step)
        row = {"T": T, "n_avg": float(finite_mean(n[dev])) if len(dev) else np.nan,
               "few": float(np.mean(n[dev] <= 3)) if len(dev) else np.nan,
               "dev_gross": dg["mean"], "dev": d["mean"], "dev_t": d["t"], "dev_hit": d["hit"],
               "hold": ho["mean"], "hold_lo": ho["lo"], "hold_hi": ho["hi"], "hold_t": ho["t"], "hold_hit": ho["hit"], "n_dev": d["n"], "n_hold": ho["n"]}
        tab.append(row)
        if row["n_avg"] >= 5 and np.isfinite(row["dev_t"]):
            if best is None or row["dev_t"] > best["dev_t"] + 0.1:
                best = row
    calibrated = best is not None and np.isfinite(cand[mode]["ic_dev"])
    if best is None:
        best = tab[0]
    dec = deciles(S_, fwd, el, hold)
    dd = np.array(dec, float)
    mono = rank_corr(dd, np.arange(10)) if np.isfinite(dd).sum() >= 8 else np.nan
    hold_ok = bool(np.isfinite(best["hold"]) and best["hold"] > 0 and np.isfinite(best["hold_t"]) and best["hold_t"] >= 1.0 and np.isfinite(best["hold_lo"]) and best["hold_lo"] > 0)      # v3.49.8：另要 90% 區塊區間下緣 > 0；以前只看 t ≥ 1 太鬆
    passed = bool(calibrated and hold_ok and np.isfinite(mono) and mono >= 0.8)
    mm = main_model_series(B, tranches, fwd, el)
    ex_best, _ = threshold_series(S_, fwd, el, best["T"])
    cmp_ = {"dev_main": _seg(mm, dev, H, cal.step), "hold_main": _seg(mm, hold, H, cal.step),
            "dev_comp": _seg(ex_best, dev, H, cal.step), "hold_comp": _seg(ex_best, hold, H, cal.step)}
    both = np.isfinite(mm) & np.isfinite(ex_best)
    cmp_["corr"] = float(np.corrcoef(mm[both], ex_best[both])[0, 1]) if both.sum() > 5 and np.ptp(mm[both])>0 and np.ptp(ex_best[both])>0 else np.nan
    # 最新排名：沿用最後凍結權重，保留區不重估
    w_now = cand[mode]["W"][-1]
    latest = latest_table(B, P[-1], P[-2] if cal.S > 1 else None, fams, w_now, best["T"], el[-1])
    fam_ic = {f: {"dev": float(finite_mean(ic[dev, k])) if len(dev) else np.nan,
                  "hold": float(finite_mean(ic[hold, k])) if len(hold) else np.nan,
                  "all": float(finite_mean(ic[cal.first_oos:, k]))} for k, f in enumerate(fams)}
    series = pd.DataFrame({"date": [str(d.date()) for d in cal.dates], "comp": ex_best, "main": mm,
                           "n": threshold_series(S_, fwd, el, best["T"])[1]}).iloc[cal.first_oos:]
    return {"mode": mode, "H": H, "fams": fams, "fam_n": {f: len(ix) for f, ix in family_index(B, h).items()},
            "ic_dev": {m: cand[m]["ic_dev"] for m in cand}, "ic_hold": {m: cand[m]["ic_hold"] for m in cand},
            "weights": dict(zip(fams, np.round(w_now, 4).tolist())), "hist": cand[mode]["hist"], "fam_ic": fam_ic,
            "table": tab, "T": int(best["T"]), "deciles": dec, "cmp": cmp_, "series": series,
            "valid": {"hold": {"mean": best["hold"], "t": best["hold_t"], "n": best["n_hold"], "lo": best["hold_lo"], "hi": best["hold_hi"]}, "mono": mono, "pass": passed,
                      "dev_from": str(cal.dates[cal.first_oos].date()) if cal.first_oos < cal.S else "",
                      "hold_from": str(cal.dates[cal.holdout].date()) if cal.holdout < cal.S else ""},
            "latest": latest, "asof": str(cal.dates[-1].date())}


def latest_table(B, P_now: np.ndarray, P_prev: np.ndarray | None, fams: list, w: np.ndarray, T: float, el_now=None) -> pd.DataFrame:
    s = combine(P_now, w)
    df = pd.DataFrame({"ticker": B.tickers, "name": (B.meta.get("names") or [""] * len(B.tickers)), "score": s})
    for k, f in enumerate(fams):
        df[f] = np.round(P_now[:, k] * 100, 0)
    if P_prev is not None:
        df["delta"] = s - combine(P_prev, w)
    else:
        df["delta"] = np.nan
    if el_now is not None:
        df["liquid"] = np.asarray(el_now, bool)
    df = df[np.isfinite(df["score"])].sort_values("score", ascending=False, kind="stable").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    df["pass"] = df["score"] >= T
    df["score"] = df["score"].round(1)
    df["delta"] = df["delta"].round(1)
    return df


def quick_latest(B, h: str, weights: dict | None = None, T: float = 70) -> pd.DataFrame:
    """App 備援（每日研究還沒算綜合分時）：只算最後兩個訊號日；權重用研究給的（沒有就等權）。"""
    S = B.a["U"].shape[0]
    el = eligible(B)
    rows = [max(0, S - 2), S - 1]
    P, fams = family_pct(B, h, rows=rows, elig=el)
    w = np.array([float((weights or {}).get(f, 1.0)) for f in fams])
    return latest_table(B, P[-1], P[0] if S > 1 else None, fams, w / w.sum(), T, el[-1])


def pool_weights(R, h: str, mode: str = "C1") -> list:
    """影子模型 W15／W16：把綜合分的族權重換成因子權重（族內平均），每個訊號日一組（只用當時已到期的資料）。"""
    B = R.B
    cal = Calendar(B)
    hd = B.meta.get("horizon_days") or {"short": 5, "mid": 20, "long": 60}
    H = int(hd[h])
    el = eligible(B)
    fi = family_index(B, h)
    if mode == "C1":
        P, fams = family_pct(B, h, elig=el)
        ic = family_ic(B, h, P, el)
        W, _ = schedule(cal, ic, H, "C1")
        del P
    else:
        W = np.tile(np.full(len(fi), 1.0 / len(fi)), (cal.S, 1))
    n = len(B.factors)
    out = []
    for i in range(cal.S):
        v = np.zeros(n, np.float32)
        for k, (f, idx) in enumerate(fi.items()):
            v[idx] += W[i, k] / len(idx)
        out.append((v / max(v.sum(), 1e-12)).astype(np.float32))
    return out


def reasons(row: pd.Series, fams: list, n: int = 2) -> tuple[list, list]:
    """強項（族百分位 ≥ 80，最多 n 個）與弱項（≤ 20）。"""
    vals = [(f, row.get(f)) for f in fams if np.isfinite(row.get(f, np.nan))]
    good = [f for f, v in sorted(vals, key=lambda x: -x[1]) if v >= 80][:n]
    bad = [f for f, v in sorted(vals, key=lambda x: x[1]) if v <= 20][:1]
    return good, bad


def log_lists(prev_log: list | None, comp: dict, keep: int = 400, n: int = 15) -> list:
    """Append distinct publications including explicit abstentions; exact retries are idempotent."""
    import hashlib
    log = list(prev_log or [])
    for h in HZ:
        o = comp.get(h) or {}
        df = o.get("latest")
        if df is None:
            continue
        passed = bool((o.get("valid") or {}).get("pass"))
        picks = df.loc[df["pass"].eq(True),"ticker"].head(n).tolist() if passed and len(df) else []
        data_hash = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
        row = dict(date=o.get("asof"), h=h, days=int(o.get("H",20)), T=int(o.get("T",70)),
                   picks=picks, validated=passed, universe_digest=data_hash, mode=o.get("mode"), weights=o.get("weights"))
        older = [x for x in log if x["date"]==row["date"] and x["h"]==h]
        if not older or any(older[-1].get(k)!=v for k,v in row.items()):
            log.append({**row, "revision":len(older)+1})
    return log
