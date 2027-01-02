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
    """每一份名單 × 每一席：狀態、持有期間報酬（未到期算到最新收盤）、同一段時間的 0050、超額。v3.49.8：和逐份統計、正式重播共用 kosto.seatbook 的規則。
    v3.51.0：0050 改用「這一席自己的進出場時間」（延後賣出的，0050 也算到同一天）；另列兩邊都扣成本的 excess_net_net、原訂與真正出場日。"""
    if not log or "R" not in B.a:
        return pd.DataFrame()
    from .seatbook import COST_ETF, COST_STOCK, score_list, tradable_arrays
    A, tix, rows = tradable_arrays(B), {t: j for j, t in enumerate(B.tickers)}, []
    day = lambda i: str(pd.DatetimeIndex(B.days)[i].date()) if i is not None and i < len(B.days) else ""            # noqa: E731
    for x in log:
        if h and x.get("h") != h:
            continue
        s = score_list(B, x, A, tix)
        if s is None or not np.isfinite(s["bench"]):
            continue
        for q, w in zip(s["seats"], s["weights"]):
            b = q["bench"] if np.isfinite(q["bench"]) else s["bench"]
            fee = COST_STOCK if q["entry"] is not None and s["matured"] else 0.0
            rows.append({"date": pd.Timestamp(x["date"]), "h": x.get("h"), "ticker": q["ticker"], "ret": q["ret"], "bench": b, "excess": q["ret"] - b, "excess_net_net": (q["ret"] - fee) - (b - (COST_ETF if s["matured"] else 0.0)),
                         "matured": s["matured"], "held": s["held_days"], "seat": q["seat"], "state": q["state"], "comparable": s["comparable"], "weight": w, "plan": day(q["plan"]), "exit": day(q["exit"]), "known": day(q["known"])})
    return pd.DataFrame(rows)


def tranche_nav(B, log: list[dict], h: str) -> pd.DataFrame:
    """照名單實際操作：每天一批資金買進當天名單，在手批次等權。欄位：
      strat  正式名次權重、扣成本前      net  同上、扣掉每一席真的發生的買賣成本      equal  同一份名單改等權、扣成本前      bench  同一段時間持有 0050      n  在手批次數
    v3.49.8：買不到、查不到的席位留現金，不再把其他席位放大；出場日賣不掉就續抱到能賣的開盤。
    v3.49.9：(1) 一批買進後就不再平衡，和逐份統計、回測引擎一致（以前每天把 8 檔拉回等權）；(2) 用正式的名次權重，等權另列；
    (3) 另列扣成本後的淨值——以前畫面上最大的那個數字是扣成本前的等權，沒有註明；(4) 出場日之後只剩賣不掉的那幾席時，批次只按剩下的比例計，0050 也按同一比例，不再拿 0 去平均。
    v3.51.0：權重用封存當時存下的（可以小於 1，其餘是現金）；沒有存的舊紀錄才照名次重建。"""
    if not log or "R" not in B.a:
        return pd.DataFrame()
    from .benchwin import arrays
    from .seatbook import COST_BUY, COST_SELL, positions, seat, tradable_arrays, weights_of
    days = B.days
    A = tradable_arrays(B)
    bench = B.a["BENCH"].astype(float)
    tix = {t: j for j, t in enumerate(B.tickers)}
    D = len(days)
    acc, cnt, bacc = {k: np.zeros(D) for k in ("strat", "net", "equal")}, np.zeros(D), np.zeros(D)
    A0, first = arrays(B), None
    for x in log:
        if x.get("h") != h or not x.get("picks"):
            continue
        t = positions(B, x)
        if t is None or t + 1 >= D:
            continue
        H = int(x.get("days", 20))
        e, n = t + 1, len(x["picks"])
        first = e if first is None else min(first, e)
        path = np.zeros((D, n))
        buy, sell = np.zeros(n, bool), np.full(n, -1)
        for k, s in enumerate(x["picks"]):
            j = tix.get(s)
            q = seat(A, j, t, H)
            if j is None or q["state"] == "未成交":
                continue
            buy[k] = True
            end = q["exit"] if q["exit"] is not None else D
            path[e, k] = A["OC"][e, j]
            path[e + 1: end, k] = A["R"][e + 1: end, j]
            if q["exit"] is not None:
                path[q["exit"], k] = A["GAP"][q["exit"], j]
                sell[k] = q["exit"]
        z = min(t + H + 1, D - 1)
        stop = max([z, *(int(q) for q in sell)]) if (sell >= 0).any() else z
        if (buy & (sell < 0)).any() and t + H + 1 < D:                                        # 到期了但到今天都還賣不掉：一直算在手上
            stop = D - 1
        val = np.cumprod(1 + path[e: stop + 1], axis=0)                                       # 每一席從進場起的淨值（1＝剛買）
        fee = np.where(buy, 1 - COST_BUY, 1.0) * np.where((np.arange(e, stop + 1)[:, None] >= sell) & (sell >= 0), 1 - COST_SELL, 1.0)
        hold = buy & (np.arange(e, stop + 1)[:, None] <= np.where(sell >= 0, sell, D))        # 當天還有沒有這一席（出場當天算有）
        wf = weights_of(x, n)[0]
        wt = {"strat": wf, "net": wf, "equal": np.full(n, 1 / n)}
        size = np.ones(stop - e + 1)
        late = np.arange(e, stop + 1) > t + H + 1
        if late.any():
            prev = np.vstack([np.ones((1, n)), val[:-1]])
            size[late] = ((prev * hold) @ wf / (prev @ wf + 1 - wf.sum()))[late]
        for k, w in wt.items():
            v = (val * fee if k == "net" else val) @ w + (1 - w.sum())                        # 沒分配出去的權重是現金
            r = v / np.r_[1.0, v[:-1]] - 1
            acc[k][e: stop + 1] += r
        cnt[e: stop + 1] += size
        for k in range(e, stop + 1):
            q = A0["oc"][k] if k == e else (A0["gap"][k] if k == t + H + 1 else A0["r"][k])      # v3.49.7：每一批的 0050 用同一段時間（進場日盤中、出場日隔夜）
            bacc[k] += (q if np.isfinite(q) else A0["r"][k]) * size[k - e]
    if first is None:
        return pd.DataFrame()
    idx = slice(first, D)
    on = cnt[idx] > 1e-12
    with np.errstate(invalid="ignore"):
        out = {k: np.where(on, v[idx] / np.where(on, cnt[idx], 1), 0.0) for k, v in acc.items()}
        ben = np.where(on, bacc[idx] / np.where(on, cnt[idx], 1), np.nan_to_num(bench[idx]))
    return pd.DataFrame({**out, "bench": ben, "n": cnt[idx]}, index=days[idx])


def _mdd(r: np.ndarray) -> float:
    nav = np.cumprod(1 + np.asarray(r, float))
    return float((nav / np.maximum.accumulate(nav) - 1).min()) if len(nav) else np.nan


BUY_0050 = 0.001425 * 0.6 + 0.0005                                             # 0050 買進：手續費六折＋滑價


def net_pair(nv: dict | None) -> tuple | None:
    """(模型扣成本, 0050 扣買進成本)。v3.53.0：首屏的句子、成績表、曲線都從這裡拿，兩邊同一種口徑；舊帳本沒有扣成本那一欄就兩邊都用沒扣的。"""
    if not nv or nv.get("ret") is None:
        return None
    return (nv["ret_net"], nv["bench_net"]) if nv.get("ret_net") is not None and nv.get("bench_net") is not None else (nv["ret"], nv.get("bench"))


def nav_stats(nv: pd.DataFrame) -> dict:
    if nv is None or nv.empty:
        return {}
    s, b = nv["strat"].to_numpy(float), nv["bench"].to_numpy(float)
    out = {"days": int(len(nv)), "start": str(nv.index[0].date()), "end": str(nv.index[-1].date()),
           "ret": float(np.prod(1 + s) - 1), "bench": float(np.prod(1 + b) - 1), "mdd": _mdd(s), "b_mdd": _mdd(b)}
    out["excess"] = out["ret"] - out["bench"]
    if "net" in nv:                                                       # v3.49.9：扣成本後才是照著做會拿到的
        x = nv["net"].to_numpy(float)
        out.update({"ret_net": float(np.prod(1 + x) - 1), "mdd_net": _mdd(x), "ret_equal": float(np.prod(1 + nv["equal"].to_numpy(float)) - 1)})
        out["bench_net"] = (1 + out["bench"]) * (1 - BUY_0050) - 1                 # v3.51.0 0050 也要買進成本（還抱著，沒有賣出成本），和名單同一種口徑
        out["excess_net"] = out["ret_net"] - out["bench_net"]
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
    span = int((pd.DatetimeIndex(B.days) >= pd.Timestamp(t["date"].min())).sum())                 # v3.50.0 真正的交易日數（以前把國定假日也算進去，獨立份數略為高估）
    for h, g in t.groupby("h"):
        H = int(g["days"].iloc[0]) if "days" in g else 20
        mm, o = g[g["matured"].astype(bool)], g[~g["matured"].astype(bool)]
        m = mm[mm["comparable"].astype(bool)]                                                  # v3.49.8：近似基準、缺件、賣不掉的不進平均與勝率
        r = {"n": int(len(g)), "matured": int(len(mm)), "open": int(len(o)), "H": H, "eff_n": round(span / max(H, 1), 1), "comparable": int(len(m)), "excluded": int(len(mm) - len(m))}
        if len(m):
            r.update({"m_ret": float(m["ret"].mean()), "m_bench": float(m["bench"].mean()), "m_ex": float(m["excess"].mean()),
                      "m_win": float((m["excess"] > 0).mean())})
            y = m["excess_net_net"]
            r.update({"m_net": float(y.mean()), "m_net_win": float((y > 0).mean())})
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
            s = nav_stats(nv)
            try:                                                          # v3.58.0（RC23-A 第 05 項）：每一批的 0050 對齊自己的進出場，所以三個期間不同；旁邊放「同一天起訖、一次買進抱著」的固定 0050
                from .bridges import buy_hold
                f = buy_hold(B, s["start"], s["end"])
                s |= {"bench_fixed_net": f["net"], "excess_fixed_net": s["ret_net"] - f["net"]}
            except Exception:  # noqa: BLE001
                pass
            out["nav"][h] = s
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
        net = nv.get("ret_net")
        s = (f"{zh}：照名單操作 {nv['days']} 個交易日，扣成本後 {net:+.1%}、扣成本前 {nv['ret']:+.1%}（同期持有 0050 扣買進成本 {nv.get('bench_net', nv['bench']):+.1%}），最大回撤 {nv['mdd_net']:.1%}（0050 {nv['b_mdd']:.1%}）" if net is not None else
             f"{zh}：照名單操作 {nv['days']} 個交易日 {nv['ret']:+.1%}（0050 {nv['bench']:+.1%}），最大回撤 {nv['mdd']:.1%}（0050 {nv['b_mdd']:.1%}）")
        if np.isfinite(nv.get("beta", np.nan)):
            s += f"；貝他值 {nv['beta']:.2f}"
            if np.isfinite(nv.get("down_cap", np.nan)) and np.isfinite(nv.get("up_cap", np.nan)):
                s += f"、上漲捕獲 {nv['up_cap']:.0%}／下跌捕獲 {nv['down_cap']:.0%}"
        if ls.get("comparable"):
            s += (f"。已到期且可比 {ls['comparable']} 份，名次權重、兩邊都扣成本的平均超額 {ls['m_net']:+.1%}、勝率 {ls['m_net_win']:.0%}（等權扣成本前 {ls['m_ex']:+.1%}）" if "m_net" in ls else
                  f"。已到期且可比 {ls['comparable']} 份平均超額 {ls['m_ex']:+.1%}、勝率 {ls['m_win']:.0%}")
        if ls.get("excluded"):
            s += f"（另有 {ls['excluded']} 份到期但缺行情、賣不掉或 0050 只有收盤近似，不計入）"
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
CATS = {"core": ("核心・可參考", "#2552aa"), "weak": ("長期有效、近期轉弱", "#8a5a00"), "rev": ("近一年反向・觀察", "#8a5a00"),
        "rev2": ("連續兩季反向・依規則做影子", "#9c1854"), "new": ("沒有權重、近期強・需先研究", "#1f3f8f"), "noise": ("證據不足", "#586480")}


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
