"""v3.48 綜合分決策層（docs/v3.48_protocol.md，策略識別碼 comp-decide-348）。

排名引擎沿用 v3.44 綜合分（kosto/composite.py，不改）；這裡只加 ChatGPT 3.46 每日決策的紀律：
合格與名次分開、最多 3 檔或空手、次日開盤成交檢查（跳空或超過追價上限不成交、不遞補）、
不重疊批次、門檻用保守估計（平均超額 − 2.6 標準誤）選、雙倍成本、成交率、批次回撤、前瞻只收第一次。
另有預先登錄的候選 G1「風度閘門」（大盤無風就空手），驗證通過才套用。

v3.49.1（同儕審查 R-08，docs/v3.49.1_protocol.md）新增規則組 R3491（策略識別碼 comp-decide-3491，前瞻自 2026-12-21）：
  * 保守估計改用 t 分布：平均超額 − t(1 − 0.5%／5, n−1) × 標準誤（小樣本尾端＋5 個門檻的 Bonferroni 校正）；
  * 出場日開盤跌停（≤ −9.5%）不再「再扣 10%」，改為順延到之後第一個沒有跌停的開盤賣出（與正式模型 sell_block 相同）；
  * G1 風度閘門採用後若前瞻 ≥ 12 批、閘門效果為負 → 自動停用（只會變得更保守）；
  * 另報「雙向跳空」對照（開盤跌 3.5% 以上也不買），只報告、不參與選擇。
3.48 規則組（R348，預設）完全不變，前瞻紀錄續存作對照。
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import composite as CP

POLICY = "comp-decide-348"
K = 3
GAP_UP, GAP_DN = 0.035, -0.09
EXIT_LIMIT, EXIT_PENALTY = -0.095, 0.10
VOL_MAX, MOVE_MAX, MIN_PRICE = 0.055, 0.095, 10.0
FALLBACK_T = 65
LCB_Z = 2.6
FORWARD_FROM = "2026-12-16"
REASONS = ("流動性不足或暫停交易", "股價低於 10 元", "跌破 60 日線", "20 日波動過高", "當日漲跌過大", "超出追價上限", "資料不足")


@dataclass(frozen=True)
class Rules:
    """決策層規則組。R348＝3.48 原規則（預設，不變）；R3491＝3.49.1 同儕審查修正版。"""
    policy: str
    forward_from: str
    protocol: str
    lcb: str = "z"                  # "z"：平均 − 2.6 × 標準誤；"t_bonf"：平均 − t(1 − alpha/m, n−1) × 標準誤
    alpha: float = 0.005
    m: int = 5
    exit: str = "penalty"           # "penalty"：出場跌停再扣 10%（乘法）；"defer"：順延到之後第一個沒有跌停的開盤
    gap_dn: float = GAP_DN
    g1_stop: bool = False           # G1 採用後前瞻效果為負就停用


R348 = Rules("comp-decide-348", FORWARD_FROM, "docs/v3.48_protocol.md")
R3491 = Rules("comp-decide-3491", "2026-12-21", "docs/v3.49.1_protocol.md", lcb="t_bonf", exit="defer", g1_stop=True)
DEFER_MAX = 10                       # 順延出場最多看 10 個交易日


# ------------------------------------------------------------------ Student t 分位數（不用 scipy：3.47 起的依賴原則）
def _betacf(a: float, b: float, x: float) -> float:
    qab, qap, qam = a + b, a + 1, a - 1
    c, d = 1.0, 1 - qab * x / qap
    d = 1 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1 + aa * d
        d = 1 / (d if abs(d) > 1e-300 else 1e-300)
        c = 1 + aa / c
        c = c if abs(c) > 1e-300 else 1e-300
        de = d * c
        h *= de
        if abs(de - 1) < 1e-14:
            break
    return h


def _ibeta(a: float, b: float, x: float) -> float:
    if x <= 0:
        return 0.0
    if x >= 1:
        return 1.0
    lb = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x < (a + 1) / (a + b + 2):
        return math.exp(lb) * _betacf(a, b, x) / a
    return 1 - math.exp(lb) * _betacf(b, a, 1 - x) / b


def t_cdf(t: float, df: float) -> float:
    x = df / (df + t * t)
    tail = 0.5 * _ibeta(df / 2, 0.5, x)
    return 1 - tail if t >= 0 else tail


def t_ppf(q: float, df: float) -> float:
    """Student t 分布的 q 分位數（二分法，誤差 < 1e-10）。"""
    lo, hi = -1e3, 1e3
    for _ in range(200):
        mid = (lo + hi) / 2
        if t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-11:
            break
    return (lo + hi) / 2


def lcb_mult(n: int, rules: "Rules | None" = None) -> float:
    """保守估計用的倍數：R348 固定 2.6；R3491 為 t(1 − alpha/m, n − 1)。"""
    r = rules or R348
    if r.lcb == "z":
        return LCB_Z
    return float(t_ppf(1 - r.alpha / r.m, max(int(n) - 1, 1)))


# ------------------------------------------------------------------ 價位與合格（全部只用訊號日收盤以前的資料）
def levels(B) -> dict:
    """[訊號日, 股]：還原價指數、20／60 日線、20 日波動、當日報酬、追價上限（指數尺度）。"""
    R = np.asarray(B.a["R"], float)
    ok = np.isfinite(R)
    I = np.cumprod(1 + np.where(ok, R, 0.0), axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        Iv = pd.DataFrame(np.where(ok, I, np.nan))
        ma20 = Iv.rolling(20, min_periods=18).mean().to_numpy()
        ma60 = Iv.rolling(60, min_periods=55).mean().to_numpy()
        vol = pd.DataFrame(np.where(ok, R, np.nan)).rolling(20, min_periods=18).std().to_numpy()
    sp = np.asarray(B.sig_pos, int)
    cap = np.clip(2.5 * vol, 0.035, 0.095)
    ceil_ = np.minimum(ma20 * (1 + cap), I * 1.035)
    return {"I": I[sp], "ma20": ma20[sp], "ma60": ma60[sp], "vol": vol[sp], "ret": np.where(ok, R, np.nan)[sp],
            "ceil": ceil_[sp]}


def screen(B, L: dict, el: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """合格矩陣與第一個排除原因（0＝合格；1..7＝REASONS 的順序）。"""
    close = np.asarray(B.a["CLOSE"], float) if "CLOSE" in B.a else np.full(L["I"].shape, np.inf)
    why = np.zeros(L["I"].shape, np.int8)
    tests = [~el,
             ~(np.nan_to_num(close, nan=0) >= MIN_PRICE),
             ~(L["I"] >= L["ma60"]),
             ~(L["vol"] <= VOL_MAX),
             ~(np.abs(L["ret"]) < MOVE_MAX),
             ~(L["I"] <= L["ceil"] + 1e-12)]
    for k, bad in enumerate(tests, start=1):
        why = np.where((why == 0) & bad, k, why)
    missing = ~np.isfinite(L["ma60"]) | ~np.isfinite(L["vol"]) | ~np.isfinite(L["ceil"])
    why = np.where((why == 0) & missing, 7, why)
    return why == 0, why


def pick(score_row: np.ndarray, safe_row: np.ndarray, T: float, tickers, k: int = K) -> list:
    idx = np.flatnonzero(safe_row & np.isfinite(score_row) & (score_row >= T - 1e-12))
    order = sorted(idx, key=lambda j: (-float(score_row[j]), str(tickers[j])))
    return [int(j) for j in order[:k]]


# ------------------------------------------------------------------ 執行：次日開盤進場、H＋1 日開盤出場
def _open_gap(R: np.ndarray, OC: np.ndarray, d: int) -> np.ndarray:
    if d >= R.shape[0]:
        return np.full(R.shape[1], np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (1 + R[d]) / (1 + OC[d]) - 1


def deferred_exit(R: np.ndarray, OC: np.ndarray, j: int, d0: int, limit: float = EXIT_LIMIT, max_days: int = DEFER_MAX):
    """R3491：出場日 d0 開盤跌停時，順延到之後第一個開盤沒有跌停的交易日。
    回傳（從 d0 開盤到實際賣出開盤的倍數, 順延天數, 是否在 max_days 內賣出）；資料尾端不夠時回 None（未到期）。"""
    v, k = 1.0, d0
    while True:
        if k + 1 >= R.shape[0]:
            return None
        v *= (1 + np.nan_to_num(OC[k, j])) * (1 + np.nan_to_num(_open_gap(R, OC, k + 1)[j]))
        k += 1
        g = _open_gap(R, OC, k)[j]
        if not (np.isfinite(g) and g <= limit):
            return v, k - d0, True
        if k - d0 >= max_days:
            return v, k - d0, False


def batch(B, i: int, H: int, picks: list, el_row: np.ndarray, fwd: np.ndarray, ceil_ratio: np.ndarray, cost: float,
          rules: "Rules | None" = None) -> dict | None:
    """一個訊號日的結果。ceil_ratio[j]＝追價上限 ÷ 訊號日收盤（同一尺度）。沒到期回 None；沒有名單＝空手。"""
    r = rules or R348
    R, OC = np.asarray(B.a["R"], float), np.asarray(B.a["OC"], float)
    t = int(B.sig_pos[i])
    base = el_row & np.isfinite(fwd[i])
    if t + H + 1 >= R.shape[0] or base.sum() < 3:
        return None
    if not picks:
        return {"empty": True}
    g_in, g_out = _open_gap(R, OC, t + 1), _open_gap(R, OC, t + H + 1)
    legs, fills, deferred = [], 0, 0
    for j in picks:
        gap = g_in[j]
        ok = bool(np.isfinite(gap) and r.gap_dn < gap < GAP_UP - 1e-12 and (1 + gap) <= ceil_ratio[j] + 1e-9 and np.isfinite(fwd[i, j]))
        if ok:
            gross = float(fwd[i, j])
            if np.isfinite(g_out[j]) and g_out[j] <= EXIT_LIMIT:
                if r.exit == "defer":                                      # R3491：順延到第一個沒有跌停的開盤
                    dx = deferred_exit(R, OC, j, t + H + 1)
                    if dx is None:
                        return None
                    gross = (1 + gross) * dx[0] - 1
                    deferred += 1
                else:                                                      # R348：保守假設再多虧 10%（乘法：0.905 × 0.90 − 1）
                    gross = (1 + gross) * (1 - EXIT_PENALTY) - 1
            legs.append(gross - cost)
            fills += 1
        else:
            legs.append(0.0)                                              # 沒買到：保留現金，不遞補
    net = float(np.mean(legs))
    bench = float(np.mean(fwd[i, base]))
    rate = fills / len(picks)
    out = {"empty": False, "net": net, "bench": bench, "diff": net - bench, "stress": net - rate * cost - bench,
           "fills": fills, "legs": len(picks)}
    if r.exit == "defer":
        out["deferred"] = deferred
    return out


def summarize(rows: list, rules: "Rules | None" = None) -> dict:
    v = [x for x in rows if x is not None and not x["empty"]]
    out = {"n": len(v), "empty": sum(1 for x in rows if x is not None and x["empty"]), "unknown": sum(1 for x in rows if x is None)}
    if not v:
        return {**out, "mean": None, "net": None, "stress": None, "lower": None, "maxdd": None, "fill": None, "win": None}
    d = np.array([x["diff"] for x in v])
    net = np.array([x["net"] for x in v])
    nav = np.cumprod(np.r_[1.0, 1 + net])
    se = d.std(ddof=1) / math.sqrt(len(d)) if len(d) > 1 else float("nan")
    return {**out, "mean": float(d.mean()), "net": float(net.mean()), "win": float((d > 0).mean()),
            "stress": float(np.mean([x["stress"] for x in v])),
            "lower": float(d.mean() - lcb_mult(len(d), rules) * se) if len(d) > 1 else None,
            "maxdd": float(np.min(nav / np.maximum.accumulate(nav) - 1)),
            "fill": float(sum(x["fills"] for x in v) / sum(x["legs"] for x in v))}


def passed(st: dict, min_n: int) -> bool:
    return bool(st["n"] >= min_n and st["net"] is not None and st["net"] > 0 and st["lower"] is not None and st["lower"] > 0
                and st["stress"] > 0 and st["maxdd"] >= -0.20 and st["fill"] >= 0.75)


# ------------------------------------------------------------------ 風度（大盤指數）
def market_wind(B) -> list:
    """每個訊號日的大盤風度（MKT_DAILY 的 index；沒有就空字串）。"""
    from .kite import wind_frame
    if "MKT_DAILY" not in B.a:
        return [""] * len(B.sig_pos)
    x = np.asarray(B.a["MKT_DAILY"], float)
    if x.ndim != 2 or x.shape[1] < 4:
        return [""] * len(B.sig_pos)
    idx = pd.Series(x[:, -4], index=pd.RangeIndex(x.shape[0])).where(lambda s: s > 0)   # 欄位：…、index、drawdown、turnover_ratio、breadth
    wf = wind_frame(idx)
    w = wf["wind"].reindex(pd.RangeIndex(x.shape[0])).fillna("").astype(str).to_numpy()
    return [str(w[p]) if p < len(w) else "" for p in np.asarray(B.sig_pos, int)]


# ------------------------------------------------------------------ 主流程
def _scores(B, h: str, H: int, cal, el):
    """重用 v3.44 的計分：同一程序內 composite.run 算過就直接拿，沒有就跑一次 composite 的同一段程式（結果完全相同）。"""
    hit = CP.LAST.get(h)
    if not (hit and hit.get("key") == CP.bundle_key(B)):
        CP._one(B, h, H, cal, el, None)
        hit = CP.LAST[h]
    return hit


def schedule_rows(cal, H: int) -> tuple[np.ndarray, np.ndarray]:
    stride = max(1, int(round(H / max(cal.step, 1))))
    rows = np.arange(cal.first_oos, cal.S, stride)
    cut = cal.sp[cal.holdout] if cal.holdout < cal.S else cal.sp[-1] + 1
    dev = rows[(rows < cal.holdout) & (cal.sp[rows] + H + 1 <= cut)]
    hold = rows[(rows >= cal.holdout) & (cal.sp[rows] + H + 1 <= cal.sp[-1])]
    return dev, hold


def evaluate(B, S: np.ndarray, safe: np.ndarray, el: np.ndarray, fwd: np.ndarray, ceil_ratio: np.ndarray, rows, T: float, H: int,
             cost: float, gate: list | None = None, legacy: bool = False, rules: "Rules | None" = None) -> dict:
    out = []
    for i in rows:
        if legacy:                                       # v3.44 規則：≥ 門檻前 15 檔、沒有合格濾網、不檢查成交
            idx = np.flatnonzero(el[i] & np.isfinite(S[i]) & (S[i] >= T - 1e-12))
            sel = idx[np.argsort(-S[i, idx], kind="stable")[:15]]
            base = el[i] & np.isfinite(fwd[i])
            if int(B.sig_pos[i]) + H + 1 >= np.asarray(B.a["R"]).shape[0] or base.sum() < 3:
                out.append(None)
            elif not len(sel):
                out.append({"empty": True})
            else:
                net = float(np.nanmean(fwd[i, sel])) - cost
                b = float(np.mean(fwd[i, base]))
                out.append({"empty": False, "net": net, "bench": b, "diff": net - b, "stress": net - cost - b, "fills": len(sel), "legs": len(sel)})
            continue
        p = [] if (gate is not None and gate[i] == "無風") else pick(S[i], safe[i], T, B.tickers)
        out.append(batch(B, int(i), H, p, el[i], fwd, ceil_ratio[i], cost, rules))
    return summarize(out, rules)


def run(B, comp: dict | None = None, horizons=CP.HZ, log=None, rules: "Rules | None" = None, g1_stop: dict | None = None) -> dict:
    """三個期間的決策層：門檻、歷史留出、對照、G1 候選、今日決策。rules 預設 R348（3.48 原規則）。
    g1_stop：{期間: True}＝G1 前瞻效果為負，今天起不套用（只有 R3491 會傳）。"""
    r = rules or R348
    out = {"policy": r.policy, "protocol": r.protocol, "forward_from": r.forward_from, "k": K}
    need = ("U", "FWD", "R", "OC")
    if any(k not in B.a for k in need):
        out["error"] = "資料包缺少計算決策層需要的欄位（" + "、".join(k for k in need if k not in B.a) + "）"
        return out
    cal = CP.Calendar(B)
    el = CP.eligible(B)
    L = levels(B)
    safe, why = screen(B, L, el)
    with np.errstate(invalid="ignore", divide="ignore"):
        ceil_ratio = L["ceil"] / L["I"]
    cs = (B.meta.get("config") or {}).get("costs") or {}
    cost = 2 * (cs.get("fee", .001425) * cs.get("fee_discount", .6) + cs.get("slippage", .001)) + cs.get("tax", .003)
    hd = B.meta.get("horizon_days") or {"short": 5, "mid": 20, "long": 60}
    wind = market_wind(B)
    out["wind"] = wind[-1] if wind else ""
    for h in horizons:
        try:
            out[h] = _one(B, h, int(hd[h]), cal, el, safe, why, L, ceil_ratio, cost, wind, r, bool((g1_stop or {}).get(h)))
            if log:
                o = out[h]
                log(f"綜合分決策層［{r.policy}］{CP.HZ_ZH[h]}：門檻 {o['T']}{'' if o['calibrated'] else '（未校準）'}、"
                    f"歷史留出 {o['hold']['n']} 批、{'通過' if o['pass'] else '未通過'}；今日 {len(o['today']['picks'])} 檔"
                    f"{'（空手）' if not o['today']['picks'] else ''}；G1 {'採用' if o['g1']['adopted'] else '不採用'}")
        except Exception as e:  # noqa: BLE001
            out[h] = {"error": f"{type(e).__name__}: {e}"}
            if log:
                log(f"綜合分決策層 {h} 略過：{e}")
    return out


def _one(B, h, H, cal, el, safe, why, L, ceil_ratio, cost, wind, rules: "Rules | None" = None, g1_stopped: bool = False) -> dict:
    r = rules or R348
    sc = _scores(B, h, H, cal, el)
    mode = sc["mode"]
    S = np.round(sc[mode]["S"], 9)
    E = np.round(sc["C2"]["S"], 9)
    fwd = np.asarray(B.a["FWD"][CP.HKEY[h]], float)
    dev, hold = schedule_rows(cal, H)
    table = []
    for T in CP.THRESHOLDS:
        st = evaluate(B, S, safe, el, fwd, ceil_ratio, dev, T, H, cost, rules=r)
        table.append({"T": T, **st, "ok": passed(st, 8)})
    ok = [r for r in table if r["ok"]]
    calibrated = bool(ok)
    T = max(ok, key=lambda r: (r["lower"], r["n"]))["T"] if ok else FALLBACK_T
    blind = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost, rules=r)
    hold_pass = bool(calibrated and passed(blind, 12))
    eq = evaluate(B, E, safe, el, fwd, ceil_ratio, hold, T, H, cost, rules=r)
    legacy = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost, legacy=True)
    # G1 風度閘門（預先登錄的採用條件；只有在有大盤資料時才判定）
    has_wind = any(w for w in wind)
    g_dev = evaluate(B, S, safe, el, fwd, ceil_ratio, dev, T, H, cost, gate=wind, rules=r)
    g_hold = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost, gate=wind, rules=r)
    base_dev = next(r for r in table if r["T"] == T)
    adopted = bool(has_wind and g_dev["lower"] is not None and base_dev["lower"] is not None and g_dev["lower"] > base_dev["lower"]
                   and g_hold["mean"] is not None and blind["mean"] is not None and g_hold["mean"] > blind["mean"] and g_hold["n"] >= 12)
    if adopted and r.g1_stop and g1_stopped:
        adopted = False                                               # R3491：前瞻效果為負 → 停用（只會變保守）
    g1 = {"has_wind": has_wind, "adopted": adopted, "dev": g_dev, "hold": g_hold, "wind_now": wind[-1] if wind else "",
          "stopped": bool(g1_stopped)}
    # 今日決策
    i = cal.S - 1
    picks = pick(S[i], safe[i], T, B.tickers)
    gate_now = bool(adopted and wind and wind[-1] == "無風")
    final = [] if gate_now else picks
    today = {"date": str(cal.dates[i].date()), "picks": [B.tickers[j] for j in final], "raw_picks": [B.tickers[j] for j in picks],
             "gated": gate_now, "rows": _rows(B, sc, S[i], safe[i], why[i], L, i, T, final, mode, h)}
    digest = hashlib.sha256(json.dumps({"date": today["date"], "h": h, "T": T, "scores": np.nan_to_num(S[i], nan=-1).round(9).tolist(),
                                        "safe": safe[i].astype(int).tolist()}, separators=(",", ":")).encode()).hexdigest()
    today["digest"] = digest
    extra = {}
    if r.policy != R348.policy:                                       # R3491：雙向跳空對照（只報告）與保守估計倍數
        from dataclasses import replace as _rp
        extra["sym_gap"] = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost, rules=_rp(r, gap_dn=-GAP_UP))
        extra["lcb_mult"] = {"dev_n8": round(lcb_mult(8, r), 3), "dev_n30": round(lcb_mult(30, r), 3)}
    return {**extra, "H": H, "mode": mode, "T": int(T), "calibrated": calibrated, "table": table, "hold": blind, "pass": hold_pass,
            "eq": eq, "legacy": legacy, "g1": g1, "today": today, "dev_n": int(len(dev)), "hold_n": int(len(hold)),
            "dev_from": str(cal.dates[cal.first_oos].date()) if cal.first_oos < cal.S else "",
            "hold_from": str(cal.dates[cal.holdout].date()) if cal.holdout < cal.S else "",
            "long_note": "樣本不足，仍待實證" if blind["n"] < 12 else ""}


def _rows(B, sc, s_now, safe_now, why_now, L, i, T, final, mode, h, top: int = 30) -> list:
    """今日分數前 30 名＋入選者：分數、合格與原因、價位（換成原始價）、主要理由／扣分最多。"""
    fams = sc["fams"]
    P = sc["P_last"]
    w = sc[mode]["W"][-1]
    close = np.asarray(B.a["CLOSE"], float)[i] if "CLOSE" in B.a else np.full(len(B.tickers), np.nan)
    names = B.meta.get("names") or [""] * len(B.tickers)
    order = [j for j in np.argsort(-np.nan_to_num(s_now, nan=-1), kind="stable") if np.isfinite(s_now[j])][:top]
    for j in final:
        if j not in order:
            order.append(j)
    rank = {j: k + 1 for k, j in enumerate([j for j in np.argsort(-np.nan_to_num(s_now, nan=-1), kind="stable") if np.isfinite(s_now[j])])}
    out = []
    for j in order:
        tk = B.tickers[j]
        with np.errstate(invalid="ignore", divide="ignore"):
            ratio = close[j] / L["I"][i, j] if np.isfinite(close[j]) and L["I"][i, j] > 0 else np.nan
        contrib = {f: (float(P[j, k]) - 0.5) * float(w[k]) * 100 for k, f in enumerate(fams) if np.isfinite(P[j, k])}
        pro = max(contrib.items(), key=lambda kv: kv[1]) if contrib else None
        con = min(contrib.items(), key=lambda kv: kv[1]) if contrib else None
        if j in final:
            state = "入選"
        elif not safe_now[j]:
            state = REASONS[int(why_now[j]) - 1]
        elif s_now[j] < T:
            state = "低於門檻"
        else:
            state = "合格但非前三"
        f = lambda x: float(x) if np.isfinite(x) else None  # noqa: E731
        out.append({"ticker": tk, "name": names[j] if j < len(names) else "", "score": f(s_now[j]), "rank": rank.get(j),
                    "state": state, "pick": j in final, "price": f(close[j]),
                    "ma20": f(L["ma20"][i, j] * ratio), "ma60": f(L["ma60"][i, j] * ratio), "ceiling": f(L["ceil"][i, j] * ratio),
                    "vol": f(L["vol"][i, j]), "ret": f(L["ret"][i, j]),
                    "bias20": f(L["I"][i, j] / L["ma20"][i, j] - 1) if np.isfinite(L["ma20"][i, j]) and L["ma20"][i, j] > 0 else None,
                    "stop_ma20": f(L["ma20"][i, j] * ratio), "stop_7": f(close[j] * 0.93),
                    "fam": {f_: round(float(P[j, k]) * 100, 1) for k, f_ in enumerate(fams) if np.isfinite(P[j, k])},
                    "pro": [CP.FAM_ZH.get(pro[0], pro[0]), round(pro[1], 1)] if pro and pro[1] > 0 else None,
                    "con": [CP.FAM_ZH.get(con[0], con[0]), round(con[1], 1)] if con and con[1] < 0 else None})
    return out


# ------------------------------------------------------------------ 前瞻紀錄：同一天、同一期間只收第一次
def log_decisions(prev: list | None, dec: dict, keep: int = 1200, rules: "Rules | None" = None) -> list:
    r = rules or R348
    log = list(prev or [])
    seen = {(x.get("date"), x.get("h"), x.get("policy", POLICY)) for x in log}
    for h in CP.HZ:
        o = dec.get(h) or {}
        t = o.get("today")
        if not t or (t["date"], h, r.policy) in seen or t["date"] < r.forward_from:
            continue
        ref = {x["ticker"]: [x["price"], x["ceiling"]] for x in t["rows"] if x["pick"]}
        row = {"date": t["date"], "h": h, "H": o["H"], "policy": r.policy, "T": o["T"], "calibrated": o["calibrated"],
               "validated": o["pass"], "picks": t["picks"], "ref": ref, "gated": t["gated"], "digest": t["digest"]}
        if r.policy != R348.policy:
            row["raw_picks"] = t.get("raw_picks") or []
            row["ref_raw"] = {x["ticker"]: [x["price"], x["ceiling"]] for x in t["rows"] if x["ticker"] in set(row["raw_picks"])}
        log.append(row)
        seen.add((t["date"], h, r.policy))
    return log[-keep:]


def settle_log(B, log: list, rules: "Rules | None" = None) -> dict:
    """到期的前瞻紀錄用同一套執行規則結算；每個期間只取不重疊的紀錄。
    R3491 另算 G1 前瞻效果（閘門後名單 − 閘門前名單），採用後 ≥ 12 批且效果 < 0 → g1_stop。"""
    rr = rules or R348
    if not log or any(k not in B.a for k in ("FWD", "R", "OC")):
        return {}
    cs = (B.meta.get("config") or {}).get("costs") or {}
    cost = 2 * (cs.get("fee", .001425) * cs.get("fee_discount", .6) + cs.get("slippage", .001)) + cs.get("tax", .003)
    pos = {str(d.date()): k for k, d in enumerate(pd.DatetimeIndex(B.sig_dates))}
    tix = {t: j for j, t in enumerate(B.tickers)}
    el = CP.eligible(B)
    out = {}
    for h in CP.HZ:
        recs = sorted([x for x in log if x.get("h") == h and x.get("policy") == rr.policy and x.get("seal") != "late"], key=lambda x: x["date"])          # v3.51.0 已經可以成交了才寫下的不算前瞻
        rows, raws, last = [], [], -10**9
        for x in recs:
            i = pos.get(x["date"])
            if i is None:
                continue
            t = int(B.sig_pos[i])
            if t < last + int(x["H"]):                     # 與 schedule_rows 相同：下一批的訊號日至少隔 H 個交易日
                continue
            fwd = np.asarray(B.a["FWD"][CP.HKEY[h]], float)
            cr = np.full(len(B.tickers), np.inf)
            js = []
            for tk in x["picks"]:
                if tk in tix:
                    j = tix[tk]
                    js.append(j)
                    p, c = (x.get("ref") or {}).get(tk, [None, None])
                    cr[j] = (c / p) if p and c else np.inf
            r = batch(B, i, int(x["H"]), js, el[i], fwd, cr, cost, rr)
            if r is None:
                continue
            rows.append(r)
            if rr.g1_stop and x.get("gated"):
                cr2 = np.full(len(B.tickers), np.inf)
                js2 = []
                for tk in x.get("raw_picks") or []:
                    if tk in tix:
                        j = tix[tk]
                        js2.append(j)
                        p, c = (x.get("ref_raw") or {}).get(tk, [None, None])
                        cr2[j] = (c / p) if p and c else np.inf
                r2 = batch(B, i, int(x["H"]), js2, el[i], fwd, cr2, cost, rr)
                if r2 is not None:
                    raws.append((r.get("diff", 0.0) if not r.get("empty") else 0.0) - (r2.get("diff", 0.0) if not r2.get("empty") else 0.0))
            last = t
        st = summarize(rows, rr)
        out[h] = {**st, "records": len(recs), "pass": passed(st, 12)}
        if rr.g1_stop:
            eff = float(np.mean(raws)) if raws else None
            out[h]["g1_effect"] = eff
            out[h]["g1_batches"] = len(raws)
            out[h]["g1_stop"] = bool(len(raws) >= 12 and eff is not None and eff < 0)
    return out
