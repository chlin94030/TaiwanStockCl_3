"""v3.42 上線以來的真實驗效（前瞻紀錄）＋因子可參考性＋截長補短。

* 前瞻紀錄＝每天真的公布過的名單（RES["auto"]["picks_log"]），照「隔天開盤買、持有 H 個交易日、開盤賣」計算，不經回測挑選。
* v3.42 修正：已到期與持有中（市價計）分開列；以前的「平均超額」把還沒到期的名單也算進去，看起來比較好。
* 每天一份名單、持有 20 天 → 名單彼此高度重疊；獨立樣本數約＝經過的交易日 ÷ 持有天數，畫面一律標出來。
* 「照名單實際操作」淨值：每天把資金的 1/H 買進當天名單（分批），所有在手的批次等權 → 一條真實的淨值線，可算報酬、回撤、
  與 0050 的貝他值、上漲／下跌捕獲率（截長補短看的就是這個）。
全部只做驗證與顯示，不改選股模型。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HZ_ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def _arrays(B):
    R, OC = B.a["R"].astype(float), B.a["OC"].astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        GAP = np.where(np.isfinite(OC), (1 + R) / (1 + OC) - 1, 0.0)
    return R, OC, GAP, B.a["BENCH"].astype(float)


def stock_entries(B, log: list[dict], h: str | None = None) -> pd.DataFrame:
    """每一份名單 × 每一檔：持有期間報酬（未到期算到最新收盤）、同期 0050、超額。"""
    if not log or "R" not in B.a:
        return pd.DataFrame()
    days = B.days
    R, OC, GAP, bench = _arrays(B)
    tix = {t: j for j, t in enumerate(B.tickers)}
    rows = []
    for x in log:
        if h and x.get("h") != h:
            continue
        d = pd.Timestamp(x["date"])
        t = int(days.searchsorted(d))
        if t >= len(days) or days[t] != d or t + 1 >= len(days):
            continue
        e, H = t + 1, int(x.get("days", 20))
        last = min(t + H, len(days) - 1)
        matured = t + H + 1 < len(days)
        b = float(np.prod(1 + bench[e: last + 1]) - 1)
        for s in x.get("picks", []):
            j = tix.get(s)
            if j is None:
                continue
            v = (1 + np.nan_to_num(OC[e, j])) * np.prod(1 + np.nan_to_num(R[e + 1: last + 1, j]))
            if matured:
                v *= 1 + np.nan_to_num(GAP[t + H + 1, j])
            rows.append({"date": d, "h": x.get("h"), "ticker": s, "ret": float(v - 1), "bench": b,
                         "excess": float(v - 1 - b), "matured": matured, "held": last - t})
    return pd.DataFrame(rows)


def tranche_nav(B, log: list[dict], h: str) -> pd.DataFrame:
    """照名單實際操作：每天 1/H 資金買進當天名單，在手批次等權。回傳每日 strat／bench 報酬與在手批次數。"""
    if not log or "R" not in B.a:
        return pd.DataFrame()
    days = B.days
    R, OC, GAP, bench = _arrays(B)
    tix = {t: j for j, t in enumerate(B.tickers)}
    D = len(days)
    acc = np.zeros(D)
    cnt = np.zeros(D)
    first = None
    for x in log:
        if x.get("h") != h:
            continue
        d = pd.Timestamp(x["date"])
        t = int(days.searchsorted(d))
        if t >= D or days[t] != d or t + 1 >= D:
            continue
        js = [tix[s] for s in x.get("picks", []) if s in tix]
        if not js:
            continue
        H = int(x.get("days", 20))
        e = t + 1
        first = e if first is None else min(first, e)
        for k in range(e, min(t + H + 1, D - 1) + 1):
            if k == e:
                r = np.nanmean(OC[e, js])                  # 進場日：開盤買到收盤
            elif k == t + H + 1:
                r = np.nanmean(GAP[k, js])                 # 出場日：前一天收盤到開盤賣
            else:
                r = np.nanmean(R[k, js])
            if np.isfinite(r):
                acc[k] += r
                cnt[k] += 1
    if first is None:
        return pd.DataFrame()
    idx = slice(first, D)
    with np.errstate(invalid="ignore"):
        strat = np.where(cnt[idx] > 0, acc[idx] / np.maximum(cnt[idx], 1), 0.0)
    return pd.DataFrame({"strat": strat, "bench": np.nan_to_num(bench[idx]), "n": cnt[idx]}, index=days[idx])


def _mdd(r: np.ndarray) -> float:
    nav = np.cumprod(1 + np.asarray(r, float))
    return float((nav / np.maximum.accumulate(nav) - 1).min()) if len(nav) else np.nan


def nav_stats(nv: pd.DataFrame) -> dict:
    if nv is None or nv.empty:
        return {}
    s, b = nv["strat"].to_numpy(float), nv["bench"].to_numpy(float)
    out = {"days": int(len(nv)), "start": str(nv.index[0].date()), "end": str(nv.index[-1].date()),
           "ret": float(np.prod(1 + s) - 1), "bench": float(np.prod(1 + b) - 1), "mdd": _mdd(s), "b_mdd": _mdd(b)}
    out["excess"] = out["ret"] - out["bench"]
    if len(s) >= 10 and np.std(b) > 0:
        out["beta"] = float(np.cov(s, b, ddof=1)[0, 1] / np.var(b, ddof=1))
        out["corr"] = float(np.corrcoef(s, b)[0, 1])
        up, dn = b > 0, b < 0
        out["up_cap"] = float(s[up].mean() / b[up].mean()) if up.sum() >= 3 and b[up].mean() != 0 else np.nan
        out["down_cap"] = float(s[dn].mean() / b[dn].mean()) if dn.sum() >= 3 and b[dn].mean() != 0 else np.nan
        out["up_days"], out["down_days"] = int(up.sum()), int(dn.sum())
    return out


def list_stats(B, log: list[dict]) -> dict:
    """依期間：已到期／持有中分開；大盤漲跌時的超額；有效獨立樣本。"""
    from .forward import entry_returns
    t = entry_returns(B, log)
    out = {}
    if t.empty:
        return out
    t = t.dropna(subset=["ret"]).copy()
    if t.empty:                                   # v3.49.1：只有今天一份（還沒有任何報酬）時不算，避免 NaT 讓整頁出錯
        return out
    t["excess"] = t["ret"] - t["bench"]
    span = len(pd.bdate_range(pd.Timestamp(t["date"].min()), pd.Timestamp(B.days[-1])))
    for h, g in t.groupby("h"):
        H = int(g["days"].iloc[0]) if "days" in g else 20
        m, o = g[g["matured"]], g[~g["matured"]]
        r = {"n": int(len(g)), "matured": int(len(m)), "open": int(len(o)), "H": H, "eff_n": round(span / max(H, 1), 1)}
        if len(m):
            r.update({"m_ret": float(m["ret"].mean()), "m_bench": float(m["bench"].mean()), "m_ex": float(m["excess"].mean()),
                      "m_win": float((m["excess"] > 0).mean())})
        if len(o):
            r.update({"o_ex": float(o["excess"].mean()), "o_win": float((o["excess"] > 0).mean())})
        dn, up = g[g["bench"] < 0], g[g["bench"] > 0]
        r["down_ex"] = float(dn["excess"].mean()) if len(dn) else np.nan
        r["up_ex"] = float(up["excess"].mean()) if len(up) else np.nan
        r["n_down"], r["n_up"] = int(len(dn)), int(len(up))
        if len(g) >= 5 and g["bench"].std() > 0:
            b = np.polyfit(g["bench"].to_numpy(float), g["ret"].to_numpy(float), 1)
            r["list_beta"] = float(b[0])
        out[h] = r
    return out


def concentration(log: list[dict], h: str) -> dict:
    """名單的集中度：出現最多的股票、不重複檔數、每份名單平均有幾檔和前一天相同。"""
    xs = [x for x in log or [] if x.get("h") == h]
    if not xs:
        return {}
    from collections import Counter
    c = Counter(s for x in xs for s in x.get("picks", []))
    same = [len(set(a.get("picks", [])) & set(b.get("picks", []))) for a, b in zip(xs[:-1], xs[1:])]
    return {"lists": len(xs), "unique": len(c), "top": c.most_common(6), "per_list": float(np.mean([len(x.get("picks", [])) for x in xs])),
            "same_as_prev": float(np.mean(same)) if same else np.nan}


def summary(B, log: list[dict], live_since: str | None = None) -> dict:
    out = {"since": live_since or (min(x["date"] for x in log) if log else ""), "lists": list_stats(B, log), "nav": {}, "conc": {}}
    for h in ("short", "mid", "long"):
        nv = tranche_nav(B, log, h)
        if not nv.empty:
            out["nav"][h] = nav_stats(nv)
        cc = concentration(log, h)
        if cc:
            out["conc"][h] = cc
    return out


def verdict(sm: dict) -> list[str]:
    """白話結論（只講資料撐得住的）。"""
    lines = []
    for h in ("short", "mid", "long"):
        ls, nv = (sm.get("lists") or {}).get(h), (sm.get("nav") or {}).get(h)
        if not ls or not nv:
            continue
        zh = HZ_ZH[h]
        s = f"{zh}：照名單操作 {nv['days']} 個交易日 {nv['ret']:+.1%}（0050 {nv['bench']:+.1%}），最大回撤 {nv['mdd']:.1%}（0050 {nv['b_mdd']:.1%}）"
        if np.isfinite(nv.get("beta", np.nan)):
            s += f"；貝他值 {nv['beta']:.2f}"
            if np.isfinite(nv.get("down_cap", np.nan)) and np.isfinite(nv.get("up_cap", np.nan)):
                s += f"、上漲捕獲 {nv['up_cap']:.0%}／下跌捕獲 {nv['down_cap']:.0%}"
        if ls.get("matured"):
            s += f"。已到期 {ls['matured']} 份平均超額 {ls['m_ex']:+.1%}、勝率 {ls['m_win']:.0%}"
        en = f"約 {ls['eff_n']:.0f} 個" if ls["eff_n"] >= 1 else "不到 1 個"
        s += f"（獨立樣本{en}，{'太少、只能看方向' if ls['eff_n'] < 12 else '開始有參考性'}）。"
        lines.append(s)
    hi = [h for h in ("short", "mid", "long") if np.isfinite(((sm.get("nav") or {}).get(h) or {}).get("down_cap", np.nan))
          and sm["nav"][h]["down_cap"] > 1.1 and sm["nav"][h].get("up_cap", 0) > 1.1]
    if hi:
        lines.append("共同特徵：大盤漲時漲更多、跌時跌更多（高貝他）→ 長處是反彈與多頭段，短處是急跌段；"
                     "截長補短的做法是配 0050 當核心、分批進場，而不是改選股（見下方「截長補短」）。")
    return lines


# ------------------------------------------------------------------ 因子可參考性（長期 × 近一年 × 近 3 個月）
CATS = {"core": ("核心・可參考", "#15803d"), "weak": ("長期有效、近期轉弱", "#a16207"), "rev": ("近一年反向・觀察", "#b45309"),
        "rev2": ("連續兩季反向・依規則做影子", "#b91c1c"), "new": ("沒有權重、近期強・需先研究", "#2563eb"), "noise": ("證據不足", "#64748b")}


def window_ic(ic: np.ndarray, sig_dates, start=None, n_rows: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """指定期間（start 之後，或最近 n_rows 個換股日）的 IC 平均與已到期的換股日數。"""
    X = np.asarray(ic, float)
    ok = np.isfinite(X).any(axis=1)
    rows = np.where(ok)[0]
    if start is not None:
        sd = pd.DatetimeIndex(sig_dates)
        rows = rows[sd[rows] >= pd.Timestamp(start)]
    if n_rows:
        rows = rows[-n_rows:]
    if not len(rows):
        return np.full(X.shape[1], np.nan), np.zeros(X.shape[1], int)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.nanmean(X[rows], 0), np.isfinite(X[rows]).sum(0)


def factor_matrix(fh: pd.DataFrame, ic3m=None, n3m=None, ic_live=None, n_live=None) -> pd.DataFrame:
    """fh＝vreport.factor_health 的結果（同順序的 factor 欄）。加上近 3 個月、上線以來 IC 與分類 cat。
    只列有權重的因子＋沒權重但近一年 |t|≥2 的因子。"""
    if fh is None or not len(fh):
        return pd.DataFrame()
    df = fh.copy()
    if ic3m is not None:
        df["ic_3m"], df["n_3m"] = ic3m, n3m
    if ic_live is not None:
        df["ic_live"], df["n_live"] = ic_live, n_live
    w = df["weight"].astype(float)
    sg = np.sign(w)
    t_all = df["t_all"].astype(float)
    t1 = df["t_1y"].astype(float)
    cat = []
    for i in range(len(df)):
        wi, s = w.iloc[i], sg.iloc[i]
        if wi == 0:
            cat.append("new" if bool(df["unused_strong"].iloc[i]) else "")
            continue
        if bool(df.get("reverse2", pd.Series(False, index=df.index)).iloc[i]):
            cat.append("rev2")
        elif bool(df["reverse"].iloc[i]):
            cat.append("rev")
        elif np.isfinite(t_all.iloc[i]) and np.sign(t_all.iloc[i]) == s and abs(t_all.iloc[i]) >= 2:
            recent_ok = np.isfinite(t1.iloc[i]) and np.sign(t1.iloc[i]) == s and abs(t1.iloc[i]) >= 0.5
            m3 = df["ic_3m"].iloc[i] if "ic_3m" in df else np.nan
            if recent_ok and not (np.isfinite(m3) and np.sign(m3) == -s and abs(m3) >= 0.01):
                cat.append("core")
            else:
                cat.append("weak")
        else:
            cat.append("noise")
    df["cat"] = cat
    return df[df["cat"] != ""].reset_index(drop=True)


def factor_counts(fm: pd.DataFrame) -> dict:
    if fm is None or not len(fm):
        return {}
    return {k: int((fm["cat"] == k).sum()) for k in CATS}
