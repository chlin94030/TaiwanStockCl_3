"""v3.48 綜合分決策層（docs/v3.48_protocol.md，策略識別碼 comp-decide-348）。

排名引擎沿用 v3.44 綜合分（kosto/composite.py，不改）；這裡只加 ChatGPT 3.46 每日決策的紀律：
合格與名次分開、最多 3 檔或空手、次日開盤成交檢查（跳空或超過追價上限不成交、不遞補）、
不重疊批次、門檻用保守估計（平均超額 − 2.6 標準誤）選、雙倍成本、成交率、批次回撤、前瞻只收第一次。
另有預先登錄的候選 G1「風度閘門」（大盤無風就空手），驗證通過才套用。
"""
from __future__ import annotations

import hashlib
import json
import math
import warnings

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


def batch(B, i: int, H: int, picks: list, el_row: np.ndarray, fwd: np.ndarray, ceil_ratio: np.ndarray, cost: float) -> dict | None:
    """一個訊號日的結果。ceil_ratio[j]＝追價上限 ÷ 訊號日收盤（同一尺度）。沒到期回 None；沒有名單＝空手。"""
    R, OC = np.asarray(B.a["R"], float), np.asarray(B.a["OC"], float)
    t = int(B.sig_pos[i])
    base = el_row & np.isfinite(fwd[i])
    if t + H + 1 >= R.shape[0] or base.sum() < 3:
        return None
    if not picks:
        return {"empty": True}
    g_in, g_out = _open_gap(R, OC, t + 1), _open_gap(R, OC, t + H + 1)
    legs, fills = [], 0
    for j in picks:
        gap = g_in[j]
        ok = bool(np.isfinite(gap) and GAP_DN < gap < GAP_UP - 1e-12 and (1 + gap) <= ceil_ratio[j] + 1e-9 and np.isfinite(fwd[i, j]))
        if ok:
            gross = float(fwd[i, j])
            if np.isfinite(g_out[j]) and g_out[j] <= EXIT_LIMIT:            # 出場日開盤跌停：保守假設再多虧 10%
                gross = (1 + gross) * (1 - EXIT_PENALTY) - 1
            legs.append(gross - cost)
            fills += 1
        else:
            legs.append(0.0)                                              # 沒買到：保留現金，不遞補
    net = float(np.mean(legs))
    bench = float(np.mean(fwd[i, base]))
    rate = fills / len(picks)
    return {"empty": False, "net": net, "bench": bench, "diff": net - bench, "stress": net - rate * cost - bench,
            "fills": fills, "legs": len(picks)}


def summarize(rows: list) -> dict:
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
            "lower": float(d.mean() - LCB_Z * se) if len(d) > 1 else None,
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
             cost: float, gate: list | None = None, legacy: bool = False) -> dict:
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
        out.append(batch(B, int(i), H, p, el[i], fwd, ceil_ratio[i], cost))
    return summarize(out)


def run(B, comp: dict | None = None, horizons=CP.HZ, log=None) -> dict:
    """三個期間的決策層：門檻、盲測、對照、G1 候選、今日決策。"""
    out = {"policy": POLICY, "protocol": "docs/v3.48_protocol.md", "forward_from": FORWARD_FROM, "k": K}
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
            out[h] = _one(B, h, int(hd[h]), cal, el, safe, why, L, ceil_ratio, cost, wind)
            if log:
                o = out[h]
                log(f"綜合分決策層 {CP.HZ_ZH[h]}：門檻 {o['T']}{'' if o['calibrated'] else '（未校準）'}、"
                    f"盲測 {o['hold']['n']} 批、{'通過' if o['pass'] else '未通過'}；今日 {len(o['today']['picks'])} 檔"
                    f"{'（空手）' if not o['today']['picks'] else ''}；G1 {'採用' if o['g1']['adopted'] else '不採用'}")
        except Exception as e:  # noqa: BLE001
            out[h] = {"error": f"{type(e).__name__}: {e}"}
            if log:
                log(f"綜合分決策層 {h} 略過：{e}")
    return out


def _one(B, h, H, cal, el, safe, why, L, ceil_ratio, cost, wind) -> dict:
    sc = _scores(B, h, H, cal, el)
    mode = sc["mode"]
    S = np.round(sc[mode]["S"], 9)
    E = np.round(sc["C2"]["S"], 9)
    fwd = np.asarray(B.a["FWD"][CP.HKEY[h]], float)
    dev, hold = schedule_rows(cal, H)
    table = []
    for T in CP.THRESHOLDS:
        st = evaluate(B, S, safe, el, fwd, ceil_ratio, dev, T, H, cost)
        table.append({"T": T, **st, "ok": passed(st, 8)})
    ok = [r for r in table if r["ok"]]
    calibrated = bool(ok)
    T = max(ok, key=lambda r: (r["lower"], r["n"]))["T"] if ok else FALLBACK_T
    blind = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost)
    hold_pass = bool(calibrated and passed(blind, 12))
    eq = evaluate(B, E, safe, el, fwd, ceil_ratio, hold, T, H, cost)
    legacy = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost, legacy=True)
    # G1 風度閘門（預先登錄的採用條件；只有在有大盤資料時才判定）
    has_wind = any(w for w in wind)
    g_dev = evaluate(B, S, safe, el, fwd, ceil_ratio, dev, T, H, cost, gate=wind)
    g_hold = evaluate(B, S, safe, el, fwd, ceil_ratio, hold, T, H, cost, gate=wind)
    base_dev = next(r for r in table if r["T"] == T)
    adopted = bool(has_wind and g_dev["lower"] is not None and base_dev["lower"] is not None and g_dev["lower"] > base_dev["lower"]
                   and g_hold["mean"] is not None and blind["mean"] is not None and g_hold["mean"] > blind["mean"] and g_hold["n"] >= 12)
    g1 = {"has_wind": has_wind, "adopted": adopted, "dev": g_dev, "hold": g_hold, "wind_now": wind[-1] if wind else ""}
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
    return {"H": H, "mode": mode, "T": int(T), "calibrated": calibrated, "table": table, "hold": blind, "pass": hold_pass,
            "eq": eq, "legacy": legacy, "g1": g1, "today": today, "dev_n": int(len(dev)), "hold_n": int(len(hold)),
            "dev_from": str(cal.dates[cal.first_oos].date()) if cal.first_oos < cal.S else "",
            "hold_from": str(cal.dates[cal.holdout].date()) if cal.holdout < cal.S else "",
            "long_note": "樣本不足，仍待實證" if blind["n"] < 12 else ""}


def _rows(B, sc, s_now, safe_now, why_now, L, i, T, final, mode, h, top: int = 30) -> list:
    """今日分數前 30 名＋入選者：分數、合格與原因、價位（換成原始價）、主要理由／最強反證。"""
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
def log_decisions(prev: list | None, dec: dict, keep: int = 1200) -> list:
    log = list(prev or [])
    seen = {(x.get("date"), x.get("h")) for x in log}
    for h in CP.HZ:
        o = dec.get(h) or {}
        t = o.get("today")
        if not t or (t["date"], h) in seen or t["date"] < FORWARD_FROM:
            continue
        ref = {r["ticker"]: [r["price"], r["ceiling"]] for r in t["rows"] if r["pick"]}
        log.append({"date": t["date"], "h": h, "H": o["H"], "policy": POLICY, "T": o["T"], "calibrated": o["calibrated"],
                    "validated": o["pass"], "picks": t["picks"], "ref": ref, "gated": t["gated"], "digest": t["digest"]})
        seen.add((t["date"], h))
    return log[-keep:]


def settle_log(B, log: list) -> dict:
    """到期的前瞻紀錄用同一套執行規則結算；每個期間只取不重疊的紀錄。"""
    if not log or any(k not in B.a for k in ("FWD", "R", "OC")):
        return {}
    cs = (B.meta.get("config") or {}).get("costs") or {}
    cost = 2 * (cs.get("fee", .001425) * cs.get("fee_discount", .6) + cs.get("slippage", .001)) + cs.get("tax", .003)
    pos = {str(d.date()): k for k, d in enumerate(pd.DatetimeIndex(B.sig_dates))}
    tix = {t: j for j, t in enumerate(B.tickers)}
    el = CP.eligible(B)
    out = {}
    for h in CP.HZ:
        recs = sorted([x for x in log if x.get("h") == h and x.get("policy") == POLICY], key=lambda x: x["date"])
        rows, last = [], -10**9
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
            r = batch(B, i, int(x["H"]), js, el[i], fwd, cr, cost)
            if r is None:
                continue
            rows.append(r)
            last = t
        st = summarize(rows)
        out[h] = {**st, "records": len(recs), "pass": passed(st, 12)}
    return out
