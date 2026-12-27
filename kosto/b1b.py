"""v3.49.7 修正基準 B1b（RC14 第 6、7、12 頁）：同一套排序與交易規則，只把「輸入」改正；B0 一個位元都不動，兩者每天平行封存、各記一本帳。

改了什麼（每一項都有反例測試）
· 融資：缺報與「從未有融資」分開。缺報不得分；從未有融資（不適用）給中位；不再補 0 變成最佳。
· 法人兩年累計：來源沒有檔案的日子＝缺值（B0 當成 0）；至少 250 個有資料的交易日，再換算成每 500 日，並列出每檔的天數。
· 估計 ROE：官方本益比空白但有淨值比＝虧損（排最後，不指定 −5%）；兩者都沒有＝未報（給中位）；淨值比 ≤ 0＝淨值為負（排最後）。
· 籌碼轉移 k_hands：融資任一端缺值、20 日內法人來源少於 18 日 → 缺值，不當成「沒有變化」；配股造成的股數單位差先換算；只有參考價、不知道比例的大型公司行動視窗 → 缺值。
還沒有解決、不假裝有的（missing_evidence）
· 歷年產業分類（只有目前版本；下市股多半沒有）、財報與營收的初版（本版起才逐日保存首次看到的版本，kosto.firstseen）、當天各來源實際到檔時間（2026-12 以前沒有紀錄）。
因此 B1b 是「輸入修正版」，歷史回測仍屬研究歸因；從 2026-12-24 起的每日封存才是新證據。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .universe import _pct

SINCE = "2026-12-24"
OK, NA, LOST = 0, 1, 2
STATE_ZH = {OK: "有資料", NA: "不適用（近一年從未有融資）", LOST: "缺報"}
MIN_INST = 250
RULES_FIXED = ("INST2Y", "KOSTO")
MISSING = ("歷年產業分類（目前版本回填）", "財報與月營收的初版（2026-12-24 起才逐日保存）", "2026-12 以前各來源的實際到檔時間", "下市公司的產業與財報")


# ---------------------------------------------------------------- 純函式（測試直接呼叫）
def margin_state(mbal: np.ndarray, window: int = 250) -> np.ndarray:
    """mbal：日 × 檔（張，缺值 NaN）。0 有資料、1 不適用（window 日內從未出現）、2 缺報（以前有、現在沒有）。"""
    f = np.isfinite(mbal)
    seen = pd.DataFrame(f.astype(float)).rolling(window, min_periods=1).sum().to_numpy() > 0
    return np.where(f, OK, np.where(seen, LOST, NA)).astype(np.int8)


def roe_state(pe, pb) -> tuple[np.ndarray, np.ndarray]:
    """(估計值, 狀態)；狀態：0 正常、1 虧損、2 未報、3 淨值為負或零。非正常者估計值為 NaN，由計分規則處理，不塞任意數字。"""
    pe, pb = np.asarray(pe, float), np.asarray(pb, float)
    st = np.where(~np.isfinite(pb), 2, np.where(pb <= 0, 3, np.where(np.isfinite(pe) & (pe > 0), 0, 1))).astype(np.int8)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(st == 0, pb / pe, np.nan), st


def kosto_score(adv, inst2y, mcap, mratio, mstate, roe, rstate, elig) -> np.ndarray:
    """修正後的 KOSTO 母池分數（權重不變：35／25／20／20）。形狀 [期, 檔]。缺法人歷史 → NaN（不進池）。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        iv = inst2y / np.where(mcap > 0, mcap, np.nan)
    marg = _pct(np.where(mstate == OK, -mratio, np.nan), elig)
    marg = np.where(mstate == NA, 0.5, np.where(mstate == LOST, 0.0, marg))
    r = _pct(np.where(np.isin(rstate, (1, 3)), -9.0, np.where(rstate == 0, roe, np.nan)), elig)          # 虧損、負淨值並列最後
    r = np.where(rstate == 2, 0.5, r)
    return 0.35 * _pct(adv, elig) + 0.25 * _pct(iv, elig) + 0.20 * marg + 0.20 * r


def hands(inst: np.ndarray, vol: np.ndarray, mbal: np.ndarray, factor: np.ndarray | None = None, unknown: np.ndarray | None = None, n: int = 20, need: int = 18) -> np.ndarray:
    """籌碼轉移＝（n 日法人淨買股數 − 融資增加張數×1000）÷ n 日成交股數。inst、vol：來源沒有檔案的日子為 NaN。
    factor：累積股數倍率（配股 10% 之後 1.1）；unknown：當天發生比例不明的公司行動。"""
    F = np.ones_like(vol, float) if factor is None else np.asarray(factor, float)
    d = lambda x: pd.DataFrame(np.asarray(x, float))                                       # noqa: E731
    i, v = d(inst / F).rolling(n, min_periods=need).sum() * F, d(vol / F).rolling(n, min_periods=need).sum() * F
    m = d(mbal)
    dm = (m - (m / F).shift(n) * F) * 1000
    out = ((i - dm) / v.where(v > 0)).to_numpy()
    if unknown is not None:
        out = np.where(d(np.asarray(unknown, float)).rolling(n, min_periods=1).sum().to_numpy() > 0, np.nan, out)
    return out


def share_factor(P) -> tuple[np.ndarray, np.ndarray]:
    """由公司行動表得到累積股數倍率；參考價與前收差超過 11%、又沒有比例的日子標為不明。"""
    D, N = len(P.dates), len(P.tickers)
    step, unk = np.ones((D, N)), np.zeros((D, N), bool)
    di, ti = {d: k for k, d in enumerate(P.dates)}, {str(t): k for k, t in enumerate(P.tickers)}
    known = set()
    if getattr(P, "corp", None) is not None:
        for r in P.corp.itertuples(index=False):
            k, j = di.get(pd.Timestamp(r.date)), ti.get(str(r.ticker))
            if k is None or j is None:
                continue
            s = float(r.stock) if np.isfinite(float(r.stock)) else np.nan
            if str(r.xkind or "") in ("息", "權", "權息") and np.isfinite(s):
                step[k, j] *= 1 + s
                known.add((k, j))
    c = P["close"].astype(float).ffill().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        big = np.abs(P["ref"].to_numpy(float) / c - 1) > 0.11
    for k, j in zip(*np.nonzero(big)):
        if (k, j) not in known:
            unk[k, j] = True
    return np.cumprod(step, axis=0), unk


# ---------------------------------------------------------------- 由面板產生（build_bundle 呼叫）
def panel_arrays(P, base: dict, sig_dates, sig_idx, cfg: dict) -> dict:
    """回傳 {ranks: {rule: [S, N]}, hands: [S, N], mstate, rstate, inst_days: [S, N], meta}。base＝B0 的 pool_inputs 結果（流動性、市值、資格共用）。"""
    from .universe import pool_ranks
    src = getattr(P, "src_days", None) or {}
    seen = np.asarray(P.dates.isin(src["institutional"])) if src.get("institutional") is not None and len(src["institutional"]) else np.ones(len(P.dates), bool)
    trad = P["tradable"].to_numpy(bool)
    tot = np.where(seen[:, None] & trad, P["total"].to_numpy(float), np.nan)
    px = P["close"].astype(float).ffill().to_numpy()
    val = pd.DataFrame(tot * px)
    nobs = val.notna().rolling(500, min_periods=1).sum().to_numpy()
    s500 = val.rolling(500, min_periods=1).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        i2y = np.where(nobs >= MIN_INST, s500 / nobs * 500, np.nan)[sig_idx]
    mb = P["mbal"].to_numpy(float)
    ms = margin_state(mb)[sig_idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        mr = (mb * 1000 / P["shares"].to_numpy(float))[sig_idx]
    roe, rs = roe_state(P["pe"].to_numpy(float)[sig_idx], P["pb"].to_numpy(float)[sig_idx])
    F, unk = share_factor(P)
    vol = np.where(trad, P["volume"].to_numpy(float), np.nan)
    h = hands(tot, vol, mb, F, unk)[sig_idx]
    inp = {**base, "inst2y": i2y}
    sc = kosto_score(base["adv"], i2y, base["mcap"], mr, ms, roe, rs, base["elig"])
    rk = pool_ranks({**inp, "mratio": np.nan_to_num(mr), "roe": roe}, sig_dates)
    ranks = {"INST2Y": rk["INST2Y"], "KOSTO": rank_monthly(sc, base["elig"], sig_dates)}
    el = base["elig"]
    last = -1
    count = lambda st, k: int(((st[last] == k) & el[last]).sum())                          # noqa: E731
    old = pd.DataFrame(P["mbal"].astype(float).to_numpy())
    b0_missing = (~np.isfinite((old - old.shift(20)).to_numpy()[sig_idx])) & el
    info = P.info["sector"].astype(str) if P.info is not None else pd.Series("NA", index=P.tickers)
    lastday = pd.DataFrame(trad).apply(lambda s: s[::-1].idxmax() if s.any() else -1).to_numpy()
    gone = lastday < len(P.dates) - 60
    meta = {"since": SINCE, "eligible": int(el[last].sum()), "margin": {STATE_ZH[k]: count(ms, k) for k in STATE_ZH},
            "roe": {z: count(rs, k) for k, z in ((0, "有值"), (1, "虧損"), (2, "未報"), (3, "淨值為負"))}, "inst_short": int(((nobs[sig_idx][last] < MIN_INST) & el[last]).sum()),
            "hands_missing": int((~np.isfinite(h[last]) & el[last]).sum()), "hands_filled_as_zero_by_b0": int(b0_missing[last].sum()),
            "hands_cover_median": float(np.median([np.isfinite(h[i][el[i]]).mean() for i in range(len(sig_idx)) if el[i].any()] or [np.nan])),
            "source_days_missing": int((~seen).sum()), "delisted": {"n": int(gone.sum()), "with_sector": int((gone & (info.reindex(P.tickers).fillna("NA") != "NA").to_numpy()).sum()), "tickers": int(len(P.tickers))},
            "missing_evidence": list(MISSING)}
    return {"ranks": ranks, "hands": h, "mstate": ms, "rstate": rs, "inst_days": nobs[sig_idx].astype(np.int16), "meta": meta}


def rank_monthly(sc: np.ndarray, elig: np.ndarray, sig_dates) -> np.ndarray:
    """每月第一個換股日排定名次、當月固定（與 universe.pool_ranks 相同規則）。"""
    m = pd.DatetimeIndex(sig_dates).to_period("M")
    recon = np.r_[True, m[1:] != m[:-1]]
    rk, cur = np.zeros(sc.shape, np.int16), None
    for i in range(len(sc)):
        if recon[i] or cur is None:
            v = np.where(elig[i] & np.isfinite(sc[i]), sc[i], -np.inf)
            order, cur = np.argsort(-v, kind="stable"), np.zeros(sc.shape[1], np.int16)
            n = int(np.isfinite(v).sum())
            cur[order[:n]] = np.arange(1, n + 1, dtype=np.int16)
        rk[i] = cur
    return rk


# ---------------------------------------------------------------- 由研究資料包組出 B1b
def available(B) -> bool:
    return "B1_RANKS" in B.a and "B1_HANDS" in B.a


def make(B):
    """B1b 的研究資料包：只換 INST2Y、KOSTO 兩個母池名次與 k_hands 一欄，其餘陣列與 B0 共用（唯讀）。"""
    from .bundle import Bundle
    if not available(B):
        raise ValueError("資料包沒有 B1b 輸入（要用 3.49.7 以後的研究流程重建）")
    a, rules = dict(B.a), list(B.meta["rules"])
    RK = np.array(a["RANKS"], copy=True)
    for k, r in enumerate(RULES_FIXED):
        if r in rules:
            RK[rules.index(r)] = a["B1_RANKS"][k]
    U = np.array(a["U"], copy=True)
    U[:, :, list(B.factors).index("k_hands")] = a["B1_HANDS"]
    a["RANKS"], a["U"] = RK, U
    return Bundle({**B.meta, "line": "B1b"}, a)


def run(R, res: dict, log=lambda *_: None) -> dict:
    """同母池規則、同檔數、同模型設定、同交易規則，在修正後的輸入上重跑；並列 B0 的差異。"""
    from . import tournament as T
    from .backtest import run as bt
    from .research import Research
    B1 = make(R.B)
    R1 = Research(B1, R.cfg, log=log)
    out = {"since": SINCE, "meta": R.B.meta.get("b1b") or {}, "h": {}, "horizons": {}}
    for h, hb in (res.get("horizons") or {}).items():
        cp = hb.get("chosen_pool") or {}
        if not cp.get("rule"):
            continue
        rule, size = cp["rule"], int(cp["size"])
        v = T.variant_of(R, h, T.base_params(R.cfg, h))
        r = {}
        for nm, X in (("B0", R), ("B1b", R1)):
            W, _ = X.schedule(rule, size, h, v)
            z = bt(X.B, X.view(rule, size), W, X.spec(h, v), start_i=X.first_oos)
            r[nm] = (z, X.segments(z))
        lt = R1.latest(h, rule, size, v, res=r["B1b"][0])
        m0, m1 = set(R.view(rule, size).members[-1].tolist()), set(R1.view(rule, size).members[-1].tolist())
        a, b = r["B0"][0].tranches, r["B1b"][0].tranches
        j = a[["i", "picks"]].merge(b[["i", "picks"]], on="i")
        ov = [len(set(x) & set(y)) / max(len(x), 1) for x, y in zip(j["picks_x"], j["picks_y"]) if len(x)]
        p0 = [p["ticker"] for p in (hb.get("latest") or {}).get("picks") or []]
        p1 = [p["ticker"] for p in lt["picks"]]
        seg = lambda s, k: {q: s[k].get(q) for q in ("cagr", "bench_cagr", "excess_cagr", "ir", "mdd")} if s.get(k) else {}            # noqa: E731
        out["h"][h] = {"pool": f"{rule}{size}", "picks_b0": p0, "picks_b1b": p1, "in": [t for t in p1 if t not in p0], "out": [t for t in p0 if t not in p1],
                       "pool_in": len(m1 - m0), "pool_out": len(m0 - m1), "pool_n": len(m1), "overlap_mean": float(np.mean(ov)) if ov else None,
                       **{k: {nm: seg(r[nm][1], k) for nm in r} for k in ("dev", "holdout", "oos")}}
        out["horizons"][h] = {"days": int(hb["days"]), "latest": lt, "chosen_pool": cp}
    return out


def seal(prev: dict | None, out: dict, res: dict, now=None) -> dict:
    """B1b 自己的前瞻紀錄，規則與 B0 相同（23:00 後、資料定版才算正式封存；日期倒退不覆寫）。SINCE 之前不記。"""
    from . import tournament as T
    st = dict(prev or {})
    if str((res.get("protocol") or {}).get("last_date", "")) < SINCE or not out.get("horizons"):
        return st
    st = T.log_picks(st, {"protocol": res["protocol"], "horizons": out["horizons"], "data_status": res.get("data_status"), "meta": res.get("meta")}, now=now)
    st["log"] = st.get("picks_log", [])
    return st
