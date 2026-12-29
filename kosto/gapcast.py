"""v3.49.8 開盤前的預測先封存、開盤後才評分；以及「開盤之後還有沒有錢可以賺」（RC15 第 9～10 頁：開盤後預測 4 分、台股到美股 4.5 分）。

一、封存與評分（seal／score）
  · 每個交易日 08:55 以前封存一次：輸入（費半、那指、標普、台積電 ADR 的漲跌與它們的交易日）、兩組預測（只看費半的基準、現行模型）、雜湊。
  · 同一天只認第一份合格的封存，之後重跑不覆寫；太晚、輸入缺、或美股交易日不是最近一個 → 照樣留紀錄，但不進正式評分。
  · 評分只用封存過的預測對實際開盤：每日平均絕對誤差（基點），模型要比「只看費半」小，配對差的 90% 區間下緣 > 0 而且滿 60 天，才能說比較準。

二、開盤後可執行的優勢（study）
  六個事先寫好的做法，訓練期只用來定方向與係數，檢驗期扣掉來回成本，再做多重比較校正。進場價用開盤價是「最樂觀」的假設
  （看到開盤才下單，實際至少晚 5 分鐘）：連最樂觀都賺不到成本，就不能在開盤後追。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from .seatbook import COST_ETF, COST_STOCK

TZ = "Asia/Taipei"
CUTOFF = "08:55"
KEEP, TOP, NEED = 130, 150, 60
INPUTS = {"SOX": "SOX", "IXIC": "IXIC", "GSPC": "GSPC", "TSM": "TSM"}
TRAIN_END, TEST_FROM = "2024-06-30", "2024-07-01"
COST_US = 0.003                                                     # 美股 ETF 來回：手續費與滑價合計 0.3%（複委託常見水準；不含匯差）


# ---------------------------------------------------------------- 封存
def us_session_before(day) -> str:
    """台股 day 開盤前最後一個應該已收盤的美股交易日（週末往前推；美國假日由輸入的交易日自己對不上來擋）。"""
    from .overnight import us_open
    d = pd.Timestamp(day).normalize() - pd.Timedelta(days=1)
    for _ in range(12):
        if us_open(d):
            return str(d.date())
        d -= pd.Timedelta(days=1)
    return str(d.date())


def seal(prev: list | None, model: dict, quotes: dict, target, now=None, extra: list | None = None) -> list:
    """盤前日報呼叫。回傳新的封存清單（只在後面加）。model＝research 的 morning_model；quotes＝盤前報價。"""
    from .morning import link_predict
    out = list(prev or [])
    target = str(pd.Timestamp(target).date())
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    now = now.tz_localize(TZ) if now.tzinfo is None else now.tz_convert(TZ)
    if any(x["target"] == target and x["formal"] for x in out):
        return out
    st = ((model or {}).get("link") or {}).get("stocks") or {}
    ticks = [t for t in list(dict.fromkeys(list(extra or []) + list(st)))[: TOP + len(extra or [])] if t in st]
    inp = {k: {"chg": (quotes.get(v) or {}).get("chg"), "bar_date": (quotes.get(v) or {}).get("bar_date")} for k, v in INPUTS.items()}
    sox = inp["SOX"]["chg"]
    lp = link_predict(model, quotes, ticks) if ticks else {}
    want = us_session_before(target)
    why = []
    if now >= pd.Timestamp(f"{target} {CUTOFF}", tz=TZ):
        why.append(f"晚於 {CUTOFF}")
    if sox is None or not np.isfinite(sox) or not lp:
        why.append("輸入缺件")
    if any(x["chg"] is not None and str(x["bar_date"])[:10] != want for x in inp.values()):
        why.append(f"美股交易日不是 {want}")
    ps = {} if "輸入缺件" in why else {t: [round(float(st[t]["beta"] * sox), 6), round(float(lp["stocks"][t]["pred"]), 6)] for t in ticks if t in lp["stocks"]}
    body = {"target": target, "inputs": inp, "market": None if not lp else round(float(lp["market"]), 6), "stocks": ps, "model_asof": (model or {}).get("asof"), "want_us": want}
    row = {**body, "at": now.isoformat(timespec="seconds"), "formal": not why, "why": "；".join(why), "prev": out[-1]["sha"] if out else ""}
    row["sha"] = hashlib.sha256(json.dumps({**body, "at": row["at"], "prev": row["prev"]}, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return (out + [row])[-KEEP:]


def intact(seals: list | None) -> bool:
    """每一份的雜湊都對，而且接得上前一份（保留區間內）。"""
    last = None
    for x in seals or []:
        body = {k: x[k] for k in ("target", "inputs", "market", "stocks", "model_asof", "want_us")}
        if hashlib.sha256(json.dumps({**body, "at": x["at"], "prev": x["prev"]}, sort_keys=True, ensure_ascii=False).encode()).hexdigest() != x["sha"] or (last is not None and x["prev"] != last):
            return False
        last = x["sha"]
    return True


def score(seals: list | None, B) -> dict:
    """正式封存 × 實際開盤。每天一個數字：該日各股絕對誤差的平均（基點）；相對誤差＝扣掉當天平均。"""
    from .evidence import block_ci
    from .xmarket import tw_arrays
    s = [x for x in seals or [] if x.get("formal")]
    if not intact(seals):
        return {"n": 0, "error": "封存鏈不一致，不評分"}
    ix, tx = {str(d.date()): i for i, d in enumerate(pd.DatetimeIndex(B.days))}, {t: j for j, t in enumerate(B.tickers)}
    G = tw_arrays(B)[1]
    rows = []
    for x in s:
        i = ix.get(x["target"])
        if i is None:
            continue
        ps = [(tx[t], *v) for t, v in x["stocks"].items() if t in tx]
        if len(ps) < 20:
            continue
        j, a, b = np.array([p[0] for p in ps]), np.array([p[1] for p in ps]), np.array([p[2] for p in ps])
        y = G[i, j]
        m = np.isfinite(y)
        if m.sum() < 20:
            continue
        y, a, b = y[m], a[m], b[m]
        rel = lambda v: v - v.mean()                                                                      # noqa: E731
        rows.append({"date": x["target"], "stocks": int(m.sum()), "zero": float(np.abs(y).mean() * 1e4), "sox": float(np.abs(y - a).mean() * 1e4), "model": float(np.abs(y - b).mean() * 1e4),
                     "rel_zero": float(np.abs(rel(y)).mean() * 1e4), "rel_model": float(np.abs(rel(y) - rel(b)).mean() * 1e4), "rank_ic": float(pd.Series(b).rank().corr(pd.Series(y).rank()))})
    n = len(rows)
    out = {"n": n, "sealed": len(s), "rejected": len(seals or []) - len(s), "need": NEED, "rows": rows[-20:]}
    if not n:
        return {**out, "text": f"正式封存 {len(s)} 份，還沒有開盤結果可以評分"}
    t = pd.DataFrame(rows)
    d, r = (t["sox"] - t["model"]).to_numpy(), (t["rel_zero"] - t["rel_model"]).to_numpy()
    lo, hi = block_ci(d, 5, robust=True) if n >= 10 else (np.nan, np.nan)
    rlo, rhi = block_ci(r, 5, robust=True) if n >= 10 else (np.nan, np.nan)
    txt = f"滿 {NEED} 天才下判斷（目前 {n} 天）" if n < NEED else ("比只看費半準" if lo > 0 else "比只看費半差" if hi < 0 else "和只看費半分不出高下")      # 每天一筆、不重疊，照原登錄的 60 天規則；v3.50.0 只把區間換成三種取最寬
    return {**out, **{k: float(t[k].mean()) for k in ("zero", "sox", "model", "rel_zero", "rel_model", "rank_ic")}, "gain": float(d.mean()), "lo": lo, "hi": hi, "rel_gain": float(r.mean()), "rel_lo": rlo, "rel_hi": rhi, "text": txt}


# ---------------------------------------------------------------- 開盤後還有沒有優勢
RULES = (("O1", "費半前晚漲跌 → 0050 開盤買、收盤賣", "順勢或逆勢由訓練期決定"), ("O2", "0050 開盤和模型預估的落差 → 開盤買、收盤賣", "開過頭是否會回來"),
         ("O3", "個股開盤落差最負的一成 → 開盤買、收盤賣", "市值前 200 大，和 0050 比"), ("O4", "個股開盤落差最負的一成 → 開盤買、隔日開盤賣", "多抱一晚"),
         ("O5", "費半大漲夜，高連動股開盤買、收盤賣", "β 前一成、費半 ≥ +1.5%"), ("O6", "台股前 50 大當天漲跌 → 當晚費半（前一晚收盤到今晚收盤）", "台股到美股；用收盤到收盤是最樂觀，實際要等美股開盤或夜盤才買得到"))


CAN_DO = ("O1", "O5")                                                # 開盤前就能決定、能掛單的只有這兩個
WHY_NOT = {**{k: "要先看到開盤價才能決定，卻假設買在同一個開盤價；沒有分鐘行情，不能證明買得到（NO_INTRADAY_TEST）" for k in ("O2", "O3", "O4")},
           "O6": "費半是從前一晚收盤算起，台股收盤時夜盤早就在動；而且費半指數不能直接買賣，沒有開盤價可以進場"}


def _test(x: np.ndarray, cost: float, block: int = 5) -> dict:
    from .evidence import block_ci
    x = x[np.isfinite(x)]
    if len(x) < 30:
        return {"n": int(len(x)), "gross": None}
    net = x - cost
    lo, hi = block_ci(net, block, robust=True)
    se = (hi - lo) / (2 * 1.645)
    from .governance import _cdf
    return {"n": int(len(x)), "gross": float(x.mean()), "net": float(net.mean()), "lo": lo, "hi": hi, "win": float((net > 0).mean()), "p": float(1 - _cdf(net.mean() / se)) if se > 0 else 1.0}


def study(B, top: int = 200) -> dict:
    """O1～O6：訓練期（～2024-06-30）定方向與係數；檢驗期（2024-07-01～）扣成本；p 值（單邊、淨利 > 0）一起做 Benjamini–Hochberg。"""
    from .benchwin import arrays as bench_arrays
    from .uslink import fdr, universe_at
    from .xmarket import driver_returns, tw_arrays
    days = pd.DatetimeIndex(B.days)
    X = driver_returns(B, ["SOX"])
    if "SOX" not in X:
        return {"error": "研究資料包沒有費半"}
    sox = X["SOX"].to_numpy(float)
    R, GAP, OC = tw_arrays(B)
    b = bench_arrays(B)
    bg, boc = np.asarray(b["gap"], float), np.asarray(b["oc"], float)
    tr, te = days <= pd.Timestamp(TRAIN_END), days >= pd.Timestamp(TEST_FROM)
    if tr.sum() < 200 or te.sum() < 60:
        return {"error": "訓練或檢驗天數不足"}
    try:
        U = universe_at(B, TRAIN_END, top)
    except LookupError as e:
        return {"error": str(e)}

    def slope(x, y, m):
        k = m & np.isfinite(x) & np.isfinite(y)
        return (float(np.polyfit(x[k], y[k], 1)[0]), float(np.polyfit(x[k], y[k], 1)[1])) if k.sum() >= 60 else (np.nan, np.nan)
    out = []

    def add(key, dirn, x, cost):
        r = next(q for q in RULES if q[0] == key)
        out.append({"key": key, "rule": r[1], "note": r[2], "direction": dirn, "cost": cost, "can_do": key in CAN_DO, "why_not": WHY_NOT.get(key, ""), **_test(np.asarray(x, float), cost)})
    # O1：只做多；訓練期兩個方向選一個
    b1, _ = slope(sox, boc, tr)
    s1 = np.sign(b1) if np.isfinite(b1) and b1 else 1.0
    add("O1", "順勢" if s1 > 0 else "逆勢", np.where(te & (s1 * sox >= .01), boc, np.nan), COST_ETF)
    # O2：落差＝實際開盤 − 訓練期係數預估
    k, c = slope(sox, bg, tr)
    res = bg - (k * sox + c)
    b2, _ = slope(res, boc, tr)
    s2 = np.sign(b2) if np.isfinite(b2) and b2 else -1.0
    q2 = float(np.nanquantile(np.abs(res[tr]), .8)) if np.isfinite(res[tr]).any() else np.nan
    add("O2", "開低買" if s2 < 0 else "開高買", np.where(te & (s2 * res >= q2), boc, np.nan), COST_ETF)
    # 個股：β 用訓練期
    G, O = GAP[:, U], OC[:, U]
    beta = np.array([slope(sox, G[:, j], tr)[0] for j in range(len(U))])
    relres = (G - bg[:, None]) - (beta - np.nanmean(beta))[None, :] * sox[:, None]
    from .seatbook import tradable_arrays
    TA = tradable_arrays(B)
    buy, sell = TA["buy"][:, U], np.asarray(TA.get("sell", np.isfinite(GAP)), bool)[:, U]
    RU, miss = R[:, U], {"O3": 0, "O4": 0, "O5": 0}

    def later(i: int, j: int, lag: int = 20) -> tuple[float, int]:
        """開盤買、之後第一個賣得掉的開盤賣：回傳（報酬, 哪一天賣）。一直賣不掉就算到最後一個看得到的價格。"""
        x = 1 + (O[i, j] if np.isfinite(O[i, j]) else 0.0)
        for d in range(i + 1, min(i + 1 + lag, len(days))):
            if sell[d, j] and np.isfinite(G[d, j]):
                return x * (1 + G[d, j]) - 1, d
            x *= 1 + (RU[d, j] if np.isfinite(RU[d, j]) else 0.0)
        return x - 1, min(i + lag, len(days) - 1)

    def bench_to(i: int, d: int) -> float:
        x = 1 + (boc[i] if np.isfinite(boc[i]) else 0.0)
        for k in range(i + 1, d):
            x *= (1 + np.nan_to_num(bg[k])) * (1 + np.nan_to_num(boc[k]))
        return x * (1 + np.nan_to_num(bg[d])) - 1
    o3, o4, o5 = (np.full(len(days), np.nan) for _ in range(3))
    hb = np.argsort(-np.nan_to_num(beta, nan=-9))[: max(5, len(U) // 10)]
    for i in np.where(te)[0]:                                          # v3.54.0（RC20 6.1）：先決定買誰，再看結果。收盤價有沒有、隔天有沒有，都不能影響選股
        v = np.where(buy[i], relres[i], np.nan)
        m = np.isfinite(v)
        if m.sum() >= 50 and np.isfinite(boc[i]):
            p = np.where(m)[0][np.argsort(v[m], kind="stable")[: max(5, int(m.sum()) // 10)]]
            miss["O3"] += int((~np.isfinite(O[i, p])).sum())
            o3[i] = np.nan_to_num(O[i, p]).mean() - boc[i]             # 沒有收盤價＝那一席當天沒有估值變動，錢仍然占著
            if i + 1 < len(days):
                seats = [later(i, j) for j in p]
                miss["O4"] += sum(d != i + 1 for _, d in seats)
                o4[i] = float(np.mean([x - bench_to(i, d) for x, d in seats]))
        if sox[i] >= .015 and np.isfinite(boc[i]):
            ok = buy[i, hb]
            miss["O5"] += int((~ok).sum())
            o5[i] = np.where(ok, np.nan_to_num(O[i, hb]), 0.0).mean() - boc[i]        # 每一席的錢事先分好；買不到的那幾席留現金，不把錢改分給買到的
    add("O3", "買落後", o3, COST_STOCK)
    add("O4", "買落後", o4, COST_STOCK)
    add("O5", "買高連動", o5, COST_STOCK)
    # O6：台股當天（T）→ 美股當晚（T 日晚上，等於下一個台股日看到的費半報酬）
    big = R[:, U[:50]]
    twd = np.where(np.isfinite(big).sum(1) >= 20, np.nanmean(np.where(np.isfinite(big), big, 0), axis=1), np.nan)
    us = np.full(len(days), np.nan)
    us[:-1] = sox[1:]
    b6, _ = slope(twd, us, tr)
    s6 = np.sign(b6) if np.isfinite(b6) and b6 else 1.0
    add("O6", "順勢" if s6 > 0 else "逆勢", np.where(te & (s6 * twd >= .01), us, np.nan), COST_US)
    good = [r for r in out if r.get("gross") is not None]
    if good:
        for r, ok in zip(good, fdr(np.array([r["p"] for r in good]), .10)):
            r["fdr_ok"] = bool(ok)
    use = [r["key"] for r in good if r.get("fdr_ok") and r["lo"] > 0 and r["can_do"]]
    only = [r["key"] for r in good if r.get("fdr_ok") and r["lo"] > 0 and not r["can_do"]]
    n0 = int((np.abs(np.nan_to_num(sox[te])) > 0).sum())
    return {"train_end": TRAIN_END, "test_from": TEST_FROM, "test_days": int(te.sum()), "sox_days": n0, "rows": out, "usable": use, "paper_only": only, "missing": miss,
            "text": ("扣掉成本後，沒有任何一條通過：開盤前的預估只能用來決定「要不要照開盤價買」，不能當作開盤後追價的理由" if not use else "通過多重比較與成本：" + "、".join(use) + "；仍是歷史結果，要另外前瞻確認")}
