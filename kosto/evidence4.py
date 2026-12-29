"""v3.53.0 研究證據第四組（RC18 第 3.4、3.3、4.1、5.1 節）。約定和前三組相同：參數先寫死（docs/v3.53.0_protocol.md 第 4 節）、一次只動一件事、
結果都是歷史歸因或離線診斷，不能當換模理由，也不登錄成影子線。

· clocks()     重估頻率 × 要不要帶入原持股。回測是「每半年重估」，最新名單是「每個換股日都用已結清的標籤重估」，兩條路會不會差很多。
· leave_out()  正式模型的每一個因子各拿掉一次，再加上「動能一族」「營收一族」整族拿掉。
· poolxchip()  選池有沒有法人 × 打分有沒有籌碼，四格。分得出「法人買超在選股票進池時的作用」和「在打分時的作用」。
· build()      名次加權（現行）、八檔等權、同產業最多三檔；各算基準、1.5 倍、2 倍的可變成本。
· sector()     歷史產業分類用的是今天的版本。把一部分公司隨機換到別的產業，看名單和歷史差多少：分類錯多少，結論才會翻。"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .backtest import run
from .evidence import STATUS, base, metrics, paired
from .evidence3 import scale, swaps
from .optimize import fit_weights, pool_view

FAMILY = {"動能一族（三項）": ("t_rs120", "t_mom120x20", "t_high252"), "營收一族（四項）": ("f_rev_rel", "f_rev_accel", "f_rev_high", "f_rev_yoy3")}
NOISE = (.05, .10, .20)                                                  # 產業分錯的比例
SEEDS = 5


def _row(R, r, ref=None, **kw) -> dict:
    seg = R.segments(r)
    out = {**kw, **metrics(r), "dev_excess": (seg.get("dev") or {}).get("excess_cagr"), "holdout_excess": (seg.get("holdout") or {}).get("excess_cagr"), "swap": 0.0 if ref is None or ref is r else swaps(r, ref)}
    return out if ref is None or ref is r else {**out, **{f"vs_{k}": v for k, v in paired(r, ref).items()}}


# ------------------------------------------------------------------ 重估頻率
def refit_each(R, rule: str, size: int, h: str, v, extra: int = 0) -> list:
    """每個換股日都重估一次。extra＝0：只用當天收盤前已經結清的標籤；extra＝1：隔天開盤才結清的那一期也算進去（最新名單隔天重跑時會多看到的那一期）。"""
    r, hz = R.cfg["research"], v.label_h or h
    view, W, H = R.view(rule, size), [None] * R.S, R.H(hz)
    for i in range(R.first_oos, R.S):
        cut = int(R.B.sig_pos[i]) + extra
        rows = np.where(R.B.sig_pos + H + 1 <= cut)[0]
        fit = R._overlay(fit_weights(R.ic_at(rule, size, hz, cut), rows, R.B.meta, hz, R.cfg["horizons"][hz]["family_prior"], v.lam, v.mode, r["n0_shrink"], r["max_factor_weight"], r["signal_step"], H, view,
                                     R.fwd_at(hz, cut), exclude=R._excl(v), **R._sp(v)), v)
        W[i] = R._guard(fit.weights, i)
    return W


def _names(r) -> pd.Series:
    return r.tranches.set_index("i")["picks"]


def clocks(R, res: dict, h: str = "mid") -> dict:
    (rule, size), v, spec, view, W0 = base(R, res, h)
    W1 = refit_each(R, rule, size, h, v)
    W2 = refit_each(R, rule, size, h, v, 1)
    fresh = dataclasses.replace(spec, hysteresis=1.0)
    runs = {"A 半年重估、不帶原持股": run(R.B, view, W0, fresh, start_i=R.first_oos), "B 半年重估、帶原持股（歷史回測）": run(R.B, view, W0, spec, start_i=R.first_oos),
            "C 每個換股日重估、不帶原持股": run(R.B, view, W1, fresh, start_i=R.first_oos), "D 每個換股日重估、帶原持股（實際名單）": run(R.B, view, W1, spec, start_i=R.first_oos)}
    ks = list(runs)
    ref = runs[ks[1]]
    rows = [_row(R, r, ref, path=k) for k, r in runs.items()]
    a, b = _names(runs[ks[1]]), _names(runs[ks[3]])
    j = a.index.intersection(b.index)
    same = np.array([len(set(a[i]) & set(b[i])) / max(len(a[i]), 1) for i in j])
    first = next((int(i) for i, s in zip(j, same) if s < 1), None)
    fw = lambda w: np.asarray(w, float)                                                                    # noqa: E731
    dw = np.array([np.abs(fw(x) - fw(y)).sum() / 2 for x, y in zip(W0[R.first_oos:], W1[R.first_oos:]) if x is not None and y is not None])
    rc = []
    for i in range(R.first_oos, R.S):
        if W0[i] is None or W1[i] is None or len(view.members[i]) < 30:
            continue
        x, y = view.Z[i] @ W0[i], view.Z[i] @ W1[i]
        rc.append(float(np.corrcoef(np.argsort(np.argsort(x)), np.argsort(np.argsort(y)))[0, 1]))
    late = [i for i in range(R.first_oos, R.S) if W1[i] is not None and W2[i] is not None and np.abs(fw(W1[i]) - fw(W2[i])).sum() > 1e-6]
    top = lambda w, i: set(view.members[i][np.argsort(-(view.Z[i] @ w), kind="stable")[: spec.top_k]].tolist())                 # noqa: E731
    moved = [i for i in late if top(W1[i], i) != top(W2[i], i)]
    n = max(R.S - R.first_oos, 1)
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": rows, "overlap": float(same.mean()) if len(same) else None, "rank_corr": float(np.mean(rc)) if rc else None, "weight_gap": float(dw.mean()) if len(dw) else None,
            "first_split": str(R.B.sig_dates[first].date()) if first is not None else None, "live": ks[3], "backtest": ks[1], "late_label": {"dates": n, "weights_moved": len(late), "list_moved": len(moved)},
            "note": "資料包只有換股日的因子值，所以「每天」在這裡是「每個換股日」；名單本來就只在換股日更換。實際決策走 D，歷史報酬是 B。"}


# ------------------------------------------------------------------ 逐項與整族移除
def drop(W: list, js: list[int]) -> list:
    """js 這幾欄歸零，其餘照原絕對占比補足、符號不變。"""
    out = []
    for w in W:
        if w is None:
            out.append(None)
            continue
        v = np.asarray(w, float).copy()
        s = float(np.abs(v).sum())
        v[js] = 0
        r = float(np.abs(v).sum())
        out.append((v * (s / r) if r > 1e-12 else np.asarray(w, float)).astype(np.float32))
    return out


def leave_out(R, res: dict, h: str = "mid") -> dict:
    (rule, size), _, spec, view, W = base(R, res, h)
    F, zh = list(R.B.factors), dict(zip(R.B.factors, R.B.meta.get("factor_zh") or R.B.factors))
    a = np.mean([np.abs(np.asarray(w, float)) for w in W[R.first_oos:] if w is not None], axis=0)
    on = [j for j in np.argsort(-a) if a[j] > .005][:14]
    ref = run(R.B, view, W, spec, start_i=R.first_oos)
    rows = [_row(R, ref, None, item="正式模型 B0", kind="基準", weight=1.0)]
    for j in on:
        rows.append(_row(R, run(R.B, view, scale(W, j, 0.0), spec, start_i=R.first_oos), ref, item=f"拿掉 {zh[F[j]]}", factor=F[j], kind="單項", weight=float(a[j])))
    for nm, fs in FAMILY.items():
        js = [F.index(f) for f in fs if f in F]
        rows.append(_row(R, run(R.B, view, drop(W, js), spec, start_i=R.first_oos), ref, item=f"拿掉{nm}", kind="整族", weight=float(a[js].sum())))
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": rows, "note": f"{len(rows) - 1} 種移除，全部列出。差別的 90% 區間沒有做多重校正，只能看方向，不能拿來調權重。"}


# ------------------------------------------------------------------ 選池 × 打分
def blend_members(B, size: int, inst: bool) -> np.ndarray:
    """BLEND 選池：市值 .4、成交金額 .3、法人兩年買超 .3 的名次；inst=False 時拿掉法人，其餘照原比例放大成 4/7、3/7。每月第一個換股日重排。"""
    rules, F = list(B.meta["rules"]), list(B.factors)
    mc, ad = (np.asarray(B.a["RANKS"][rules.index(k)]) for k in ("MCAP", "ADV"))
    iv = np.asarray(B.a["RANKS"][rules.index("INST2Y")]) if "INST2Y" in rules else None
    d = pd.DatetimeIndex(B.sig_dates).to_period("M")
    new, cur, out = np.r_[True, d[1:] != d[:-1]], None, np.zeros(mc.shape, bool)

    def pct(r):
        k = r >= 1
        return np.where(k, 1 - (r - 1) / max(int(k.sum()) - 1, 1), 0.0)
    for i in range(len(mc)):
        if new[i] or cur is None:
            el = (mc[i] >= 1) & (ad[i] >= 1)
            sc = (.4 * pct(mc[i]) + .3 * pct(ad[i]) + .3 * pct(iv[i])) if inst and iv is not None else (4 * pct(mc[i]) + 3 * pct(ad[i])) / 7
            v = np.where(el, sc, -np.inf)
            cur = np.zeros(mc.shape[1], bool)
            cur[np.argsort(-v, kind="stable")[: min(size, int(el.sum()))]] = True
        out[i] = cur
    return out


def poolxchip(R, res: dict, h: str = "mid") -> dict:
    B, rules = R.B, list(R.B.meta["rules"])
    if not {"MCAP", "ADV", "INST2Y"} <= set(rules):
        return {"status": STATUS, "error": "資料包缺選池用的三個名次"}
    from .watch import variant
    (rule, size), v, spec, _, W = base(R, res, h)
    el = (np.asarray(B.a["RANKS"][rules.index("MCAP")])[R.first_oos:] >= 1).sum(1)
    n = min(size if rule == "BLEND" else 500, max(40, int(np.median(el) * .6)))                             # 可交易的股票太少時縮小，不然兩種選池會一模一樣
    w2 = variant(R, "W2", h, rule, size, v, W, spec)                                                      # 直接用影子線 W2 的公式，不另外寫一份
    if w2 is None:
        return {"status": STATUS, "error": "資料包沒有 W2 要用的籌碼因子"}
    Wc, runs, mem = w2[0], {}, {}
    for inst in (False, True):
        m = blend_members(B, n, inst)
        mem[inst] = m
        view = pool_view(B.a["U"], m, B.a["TRADE"])
        for c, w in ((0, W), (1, Wc)):
            runs[f"C{int(inst)}{c}"] = run(B, view, w, spec, start_i=R.first_oos)
        del view
    zh = {"C00": "選池不看法人、打分不看籌碼", "C01": "選池不看法人、打分加籌碼 15%", "C10": "選池看法人、打分不看籌碼（現行做法）", "C11": "選池看法人、打分加籌碼 15%（同影子線 W2）"}
    rows = [_row(R, runs[k], runs["C10"], cell=k, what=zh[k]) for k in ("C00", "C01", "C10", "C11")]
    e = {k: paired(runs[a], runs[b]) for k, a, b in (("選池的作用（C10−C00）", "C10", "C00"), ("打分的作用，池裡有法人（C11−C10）", "C11", "C10"), ("打分的作用，池裡沒有法人（C01−C00）", "C01", "C00"))}
    diff = float(np.mean([(~b & a).sum() / max(a.sum(), 1) for a, b in zip(mem[True][R.first_oos:], mem[False][R.first_oos:])]))
    x, y = e["打分的作用，池裡有法人（C11−C10）"]["diff_yr"], e["打分的作用，池裡沒有法人（C01−C00）"]["diff_yr"]
    return {"status": STATUS, "h": h, "pool": f"BLEND{n}", "chosen": f"{rule}{size}", "rows": rows, "effects": [{"效果": k, **v} for k, v in e.items()], "pool_changed": diff, "cross": x - y,
            "note": "四格是離線分解，不是四個可以競賽的策略。母池檔數、門檻、成本完全相同。"}


# ------------------------------------------------------------------ 組合方法
def build(R, res: dict, h: str = "mid") -> dict:
    (rule, size), _, spec, view, W = base(R, res, h)
    kinds = {"名次加權（現行）": spec, "八檔等權": dataclasses.replace(spec, weighting="equal"), "同產業最多三檔": dataclasses.replace(spec, max_per_sector=3)}
    rows, ref = [], None
    for k, s in kinds.items():
        r = run(R.B, view, W, s, start_i=R.first_oos)
        ref = ref or r
        w = _row(R, r, ref, what=k)
        for m in (1.5, 2.0):                                                                               # 只放大滑價（可變），手續費與稅是法定或約定，不重複放大
            slip = .001 * (m - 1)
            w[f"slip_{m:g}x"] = metrics(run(R.B, view, W, dataclasses.replace(s, buy_cost=s.buy_cost + slip, sell_cost=s.sell_cost + slip), start_i=R.first_oos))["excess_log_yr"]
        rows.append(w)
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": rows, "note": "沒有設定單一公司、產業、回撤預算時，不從歷史最大獲利反推可以承受多少；區間不能排除沒有增益，就保留現行做法。"}


# ------------------------------------------------------------------ 產業分類的影響
def _rel(p: np.ndarray, sec: np.ndarray) -> np.ndarray:
    """名次版的「減同業中位數」：同業不到五家就減全體中位數（和正式因子的規則一致）。"""
    out, all_ = np.full(len(p), np.nan), np.nanmedian(p) if np.isfinite(p).any() else np.nan
    for s in np.unique(sec):
        k = sec == s
        v = p[k]
        out[k] = v - (np.nanmedian(v) if np.isfinite(v).sum() >= 5 else all_)
    return out


def sector(R, res: dict, h: str = "mid") -> dict:
    """營收相對同業（權重 15%）用今天的分類回算過去。資料包沒有歷史分類，沒辦法直接量「錯多少」，只能量「如果錯 5%、10%、20% 會怎樣」。"""
    B, F = R.B, list(R.B.factors)
    if "f_rev_rel" not in F or "f_rev_yoy3" not in F:
        return {"status": STATUS, "error": "資料包缺營收因子"}
    (rule, size), _, spec, view, W = base(R, res, h)
    a, b = F.index("f_rev_rel"), F.index("f_rev_yoy3")
    sec = np.unique(np.array([str(s) for s in B.meta.get("sectors") or [""] * len(B.tickers)]), return_inverse=True)[1]

    def swap_col(code: np.ndarray):
        """把母池矩陣的 f_rev_rel 換成「名次版相對同業」；其他欄不動。"""
        Z = []
        for i, idx in enumerate(view.members):
            z = np.array(view.Z[i], np.float32, copy=True)
            if len(idx) >= 30:
                p = np.where(np.asarray(B.a["U"][i, idx, b]) > 0, z[:, b].astype(float), np.nan)
                r = _rel(p, code[idx])
                k = np.isfinite(r)
                if k.sum() > 2:
                    q = np.zeros(len(r))
                    q[k] = np.argsort(np.argsort(r[k], kind="stable"), kind="stable") / (k.sum() - 1) - .5
                    z[:, a] = q
            Z.append(z)
        return dataclasses.replace(view, Z=Z)
    ref = run(B, swap_col(sec), W, spec, start_i=R.first_oos)
    rows, uni = [_row(R, ref, None, 分錯比例=0.0, 種子=0)], np.unique(sec)
    for q in NOISE:
        for s in range(SEEDS):
            rng = np.random.default_rng(100 * s + int(1000 * q))
            code = sec.copy()
            k = rng.random(len(code)) < q
            code[k] = rng.choice(uni, int(k.sum()))
            rows.append(_row(R, run(B, swap_col(code), W, spec, start_i=R.first_oos), ref, 分錯比例=q, 種子=s + 1))
    t = pd.DataFrame(rows[1:])
    g = t.groupby("分錯比例")
    agg = [{"分錯比例": float(q), "平均換幾檔": float(x["swap"].mean()), "費後超額變動": float((x["excess_log_yr"] - rows[0]["excess_log_yr"]).mean()), "變動最大": float((x["excess_log_yr"] - rows[0]["excess_log_yr"]).abs().max())} for q, x in g]
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "base": rows[0]["excess_log_yr"], "rows": agg, "seeds": SEEDS,
            "note": "名次版的相對同業（資料包只存百分位），隨機把一部分公司換到別的產業。隨機錯分只會加雜訊；真正的偏誤是「公司轉型後才改類」，方向通常有利於回測，所以這裡量到的是下限，不能當成已經修好。"}


ALL = {"clocks": clocks, "leave_out": leave_out, "poolxchip": poolxchip, "build": build, "sector": sector}


def run_all(R, res: dict, log=lambda *_: None, h: str = "mid") -> dict:
    out = {"status": STATUS, "primary": h, "synthetic": bool(R.B.meta.get("synthetic")), "errors": {}}
    for k, fn in ALL.items():
        try:
            out[k] = fn(R, res, h)
        except Exception as e:  # noqa: BLE001
            out["errors"][k] = f"{type(e).__name__}: {e}"
            log(f"研究證據 {k} 失敗：{e}")
    for z in ("short", "long"):                                           # 重估頻率三個期間都要，其他試驗只做中線
        try:
            out[f"clocks_{z}"] = clocks(R, res, z)
        except Exception as e:  # noqa: BLE001
            out["errors"][f"clocks_{z}"] = f"{type(e).__name__}: {e}"
    return out


def tables(ev: dict) -> dict[str, pd.DataFrame]:
    """報告用的檔：schedule_replay、leave_out、pool_chip、construction、sector_noise。"""
    src = "合成" if ev.get("synthetic") else "真實"
    f = lambda k, nm="rows": pd.DataFrame([{"資料": src, "期間": (ev.get(k) or {}).get("h"), "母池": (ev.get(k) or {}).get("pool"), **x} for x in (ev.get(k) or {}).get(nm) or []])        # noqa: E731
    out = {"schedule_replay": pd.concat([f(k) for k in ("clocks", "clocks_short", "clocks_long")], ignore_index=True), "leave_out": f("leave_out"), "pool_chip": f("poolxchip"), "pool_chip_effects": f("poolxchip", "effects"),
           "construction": f("build"), "sector_noise": f("sector")}
    return {k: v for k, v in out.items() if len(v)}
