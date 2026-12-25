"""v3.39 進場方式檢驗：「等拉回」是不是讓人錯過好股票？（docs/v3.39_protocol.md；只檢驗執行方式，選股模型不變）

背景：模型回測一律「訊號隔日開盤買」；App 的買進區、追價上限是執行層面的風控建議，之前沒有回測過。
使用者發現推薦的股票常常「等拉回」、有時候一檔都不能買 → 想知道是不是設計太嚴、該不該放寬，但不要飢不擇食。

同一批歷史名單（每日研究走勢前進回測的每一份名單中「新買進」的股票），同一個出場點（模型的換股日開盤），只換進場方式：
  A 隔日開盤直接買（模型回測的做法）
  B 現行：開盤不超過追價上限就買；超過就等 5 個交易日內回到買進區上緣（掛買進區上緣）才買
  C 只等拉回買點：5 個交易日內回到買進區下緣才買
  D 一半開盤買、一半等拉回買點
  E 追價上限放寬一倍：開盤不超過「收盤＋兩倍追價幅度」就買，否則同 B
  F 名單裡等拉回的名額改買候補（模型第 9～16 名中、開盤不超過追價上限的），候補也不行才等（同 B）
沒買到的錢（v3.49.8 重訂，RC15 第 13 頁）：以前「放 0050」直接給整段持有期的 0050 報酬——等到第五天才知道買不到，卻從第一天開盤就算 0050，實際做不到。
  · 現金：沒買到就是 0。
  · 逾期改買 0050（主要算法）：等待期滿的下一個開盤才買 0050，到換股日賣，扣 0050 自己的來回成本。
  · 先買 0050、成交時換回：第一天開盤就買 0050，股票成交當天收盤賣掉 0050；兩腿都扣成本。
  · 整段 0050：舊算法，只當情境上限列出，不參與判定。
所有算法都扣個股來回成本 0.671%。價位：交易計畫用訊號日收盤計算（和 App 一樣）。
判定（看結果之前寫好）：某一方式的「每個名額平均費後報酬（沒買到就逾期改買 0050）」比現行 B 多 0.1 個百分點以上，
而且前後兩半期間都比 B 好 → App 改建議那個方式；否則維持現行，但把「等拉回」說清楚。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .benchwin import window
from .seatbook import COST_ETF, COST_STOCK
from . import plan as planlib
from . import ta

RULES = [("A", "隔日開盤直接買（模型回測的做法）"), ("B", "現行：不超過追價上限才買，否則等回到買進區"),
         ("C", "只等拉回買點"), ("D", "一半開盤買、一半等拉回"), ("E", "追價上限放寬一倍"), ("F", "等拉回的名額改買候補（9～16 名）")]
WAIT = 5
MIN_GAIN = 0.001
FORWARD_FROM = "2026-12-10"      # v3.41：規則寫好之後的名單＝前瞻（不參與判定，只看方向是否一致）
LIMIT = 0.095                    # 台股漲跌幅 10%：最低價離昨收 +9.5% 以上＝整天鎖漲停，買不到


def _arrays(B):
    """看盤資料包（最近約 500 天）的原始開高低收 → 與還原收盤的換算倍數（處理除權息）。"""
    qd = pd.DatetimeIndex(B.meta["q_days"])
    days = pd.DatetimeIndex(B.days)
    pos = days.get_indexer(qd)
    O, H, L, C = (np.asarray(B.a[k], float) for k in ("Q_O", "Q_H", "Q_L", "Q_C"))
    R = np.nan_to_num(np.asarray(B.a["R"], float), nan=0.0)
    P = np.cumprod(1 + R, axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        K = np.where((C > 0) & (pos[:, None] >= 0), P[np.clip(pos, 0, len(P) - 1)] / C, np.nan)
    bench = np.asarray(B.a["BENCH"], float) if "BENCH" in B.a else np.zeros(len(days))
    return {"qd": qd, "pos": pos, "O": O, "H": H, "L": L, "C": C, "K": K, "bench": np.nan_to_num(bench),
            "win": (lambda a, b: window(B, a, b)[0]) if "BENCH" in B.a else (lambda a, b: 0.0),
            "to_close": (lambda a, b: window(B, a, last=b)[0]) if "BENCH" in B.a else (lambda a, b: 0.0)}


def _outcome(A, f, r: float, e: int, x: int, wait_end: int, bx: float) -> dict:
    """一個名額的四種帳。f＝成交 (日, 價) 或 None；r＝成交後到換股日的毛報酬；wait_end＝最後一個等待日。"""
    p = A["pos"]
    if f is not None and np.isfinite(r):
        n = r - COST_STOCK
        swap = n + (float(A["to_close"](int(p[e]), int(p[f[0]]))) - COST_ETF if f[0] > e else 0.0)             # 等待期間先放 0050，股票成交當天收盤才賣掉
        return {"ret_cash": n, "ret_0050": n, "ret_swap": swap, "ret_bound": n}
    late = float(A["win"](int(p[wait_end + 1]), int(p[x]))) - COST_ETF if wait_end + 1 < x else 0.0              # 期滿才知道買不到 → 下一個開盤買 0050
    return {"ret_cash": 0.0, "ret_0050": late, "ret_swap": bx - COST_ETF, "ret_bound": bx}


def _locked(A, j, d) -> bool:
    """v3.41 實際可不可以買：開盤漲幅達 9.5% 時保守假設不能在開盤成交→ 排隊買不到。"""
    if d < 1:
        return False
    pc, lo = A["C"][d - 1, j], A["O"][d, j]
    return bool(not (np.isfinite(pc) and pc > 0 and np.isfinite(lo) and lo > 0) or lo >= pc * (1 + LIMIT))


def _open_buy(A, j, d0, d1):
    """d0～d1 第一個買得到的開盤（鎖漲停的日子跳過）。"""
    for d in range(d0, d1 + 1):
        o = A["O"][d, j]
        if np.isfinite(o) and o > 0 and not _locked(A, j, d):
            return d, o
    return None


def _fill(A, j, d0, d1, limit):
    """d0～d1（含）之間第一天：開盤 ≤ 限價 → 開盤成交；最低 ≤ 限價 → 限價成交（鎖漲停的日子買不到）。回傳 (日, 價) 或 None。"""
    for d in range(d0, d1 + 1):
        o, lo = A["O"][d, j], A["L"][d, j]
        if not (np.isfinite(o) and o > 0) or _locked(A, j, d):
            continue
        if o <= limit:
            return d, o
        if np.isfinite(lo) and lo <= limit:
            return d, limit
    return None


def _ret(A, j, d, px, x):
    """d 日以 px（原始價）買進、x 日開盤賣出的報酬（還原除權息）。"""
    ox = A["O"][x, j]
    if not (np.isfinite(ox) and ox > 0 and np.isfinite(px) and px > 0):
        return np.nan
    return float(ox * A["K"][x, j] / (px * A["K"][d, j]) - 1)


def _bench(A, e, x):
    p = A["pos"]
    a, b = int(p[e]), int(p[x])
    return float(A["win"](a, b)) if a >= 0 and b > a else np.nan


def plans_at(B, j: int, h: str, s_rows: list[int], ind_cache: dict) -> dict:
    """第 j 檔在看盤資料第 s 列（訊號日）收盤時的交易計畫（只用當天以前的資料）。"""
    if j not in ind_cache:
        ind_cache[j] = ta.indicators(ta.stock_frame(B, j))
    ind = ind_cache[j]
    out = {}
    qd = pd.DatetimeIndex(B.meta["q_days"])
    for s in s_rows:
        day = qd[s]
        sub = ind.loc[:day]
        if len(sub) >= 30 and sub.index[-1] == day:
            out[s] = planlib.trade_plan(sub, h)
    return out


def new_buys(tranches: pd.DataFrame) -> list[tuple[int, list[str]]]:
    """每一份名單中「新買進」的股票（同一份資金上一次的名單裡沒有的）。"""
    out, prev = [], {}
    for _, r in tranches.sort_values("i").iterrows():
        sl = r.get("slot", 0)
        picks = list(r["picks"] or [])
        old = prev.get(sl, [])
        out.append((int(r["i"]), [t for t in picks if t not in old]))
        prev[sl] = picks
    return out


def simulate(B, tranches: pd.DataFrame, h: str, H: int, alts: dict | None = None, wait: int = WAIT) -> pd.DataFrame:
    """每個（名單, 新買進股票）× 進場方式 → 一列：成交與否、成交日、報酬（現金／0050 兩種算法）。alts＝{i: [候補代號…]}。"""
    A = _arrays(B)
    tix = {t: k for k, t in enumerate(B.tickers)}
    qrow = {int(p): k for k, p in enumerate(A["pos"]) if p >= 0}
    sp = np.asarray(B.sig_pos, int)
    ind_cache, rows = {}, []
    nb = new_buys(tranches)
    need = {}
    for i, ts in nb:
        s = qrow.get(int(sp[i])) if i < len(sp) else None
        if s is None:
            continue
        for t in list(ts) + list((alts or {}).get(i, [])):
            if t in tix:
                need.setdefault(tix[t], set()).add(s)
    plans = {j: plans_at(B, j, h, sorted(ss), ind_cache) for j, ss in need.items()}
    nQ = len(A["qd"])
    for i, ts in nb:
        s = qrow.get(int(sp[i])) if i < len(sp) else None
        if s is None:
            continue
        e, x = s + 1, s + 1 + H
        if x >= nQ:
            continue
        bx = _bench(A, e, x)
        used_alt = set()
        for t in ts:
            j = tix.get(t)
            pl = plans.get(j, {}).get(s) if j is not None else None
            if pl is None or not np.isfinite(A["O"][e, j]):
                continue
            c = pl.close
            o0 = A["O"][e, j]
            base = {"i": i, "s": s, "ticker": t, "bench": bx, "gap": o0 / c - 1, "over_chase": bool(o0 > pl.chase)}
            lk = _locked(A, j, e)
            res = {"A": _open_buy(A, j, e, x - 1)}                          # 鎖漲停買不到 → 隔天開盤再買
            ra = _ret(A, j, res["A"][0], res["A"][1], x) if res["A"] else np.nan
            w1 = min(e + wait - 1, x - 1)
            res["B"] = (e, o0) if (o0 <= pl.chase and not lk) else _fill(A, j, e, w1, pl.buy_high)
            res["C"] = _fill(A, j, e, w1, pl.buy_low)
            ch2 = c + 2 * (pl.chase - c)
            res["E"] = (e, o0) if (o0 <= ch2 and not lk) else _fill(A, j, e, w1, pl.buy_high)
            base["locked"] = lk
            for k in ("A", "B", "C", "E"):
                f = res[k]                                                    # A 也可能一路鎖漲停到換股日都買不到
                r = _ret(A, j, f[0], f[1], x) if f else np.nan
                rows.append({**base, "rule": k, "filled": f is not None, "day": (f[0] - e) if f else np.nan, "ret": r,
                             **_outcome(A, f, r, e, x, x - 1 if k == "A" else w1, bx), "ret_A": ra})
            rc = _ret(A, j, res["C"][0], res["C"][1], x) if res["C"] else np.nan          # C 的結果
            oa, oc_ = _outcome(A, res["A"], ra, e, x, x - 1, bx), _outcome(A, res["C"], rc, e, x, w1, bx)
            legs = [res[k][0] for k in ("A","C") if res[k] is not None]
            gross = 0.5 * np.nan_to_num(ra) + 0.5 * np.nan_to_num(rc)
            rows.append({**base, "rule": "D", "filled": bool(legs), "fraction": len(legs)/2,
                         "day": min(legs)-e if legs else np.nan, "ret": gross if legs else np.nan, **{k: 0.5 * oa[k] + 0.5 * oc_[k] for k in oa}, "ret_A": ra})
            # F：等拉回的名額改買候補
            if o0 <= pl.chase and not lk:
                rows.append({**base, "rule": "F", "filled": True, "day": 0, "ret": ra, **_outcome(A, (e, o0), ra, e, x, w1, bx), "ret_A": ra, "alt": ""})
                continue
            got = None
            for a in (alts or {}).get(i, []):
                ja = tix.get(a)
                pa = plans.get(ja, {}).get(s) if ja is not None else None
                if a in used_alt or pa is None or not np.isfinite(A["O"][e, ja]) or _locked(A, ja, e):
                    continue
                if A["O"][e, ja] <= pa.chase:
                    got = (a, _ret(A, ja, e, A["O"][e, ja], x))
                    used_alt.add(a)
                    break
            if got and np.isfinite(got[1]):
                rows.append({**base, "rule": "F", "filled": True, "day": 0, "ret": got[1], **_outcome(A, (e, np.nan), got[1], e, x, w1, bx), "ret_A": ra,
                             "alt": got[0]})
            else:
                fb = res["B"]
                r = _ret(A, j, fb[0], fb[1], x) if fb else np.nan
                rows.append({**base, "rule": "F", "filled": fb is not None, "day": (fb[0] - e) if fb else np.nan, "ret": r,
                             **_outcome(A, fb, r, e, x, w1, bx), "ret_A": ra, "alt": ""})
    return pd.DataFrame(rows)


def summarize(sim: pd.DataFrame) -> pd.DataFrame:
    """每個進場方式：名額數、買到比例、每個名額平均報酬（現金／0050）、買到的平均、前後兩半期間（0050 算法）。"""
    if sim is None or not len(sim):
        return pd.DataFrame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mid = np.median(sim["i"].unique())
        out = []
        for k, zh in RULES:
            g = sim[sim["rule"] == k]
            if not len(g):
                continue
            out.append({"rule": k, "zh": zh, "n": int(len(g)), "fill": float(g["filled"].mean()),
                        "avg_cash": float(g["ret_cash"].mean()), "avg_0050": float(g["ret_0050"].mean()),
                        "avg_swap": float(g["ret_swap"].mean()), "avg_bound": float(g["ret_bound"].mean()),
                        "avg_filled": float(g.loc[g["filled"], "ret"].mean()) if g["filled"].any() else np.nan,
                        "h1": float(g.loc[g["i"] <= mid, "ret_0050"].mean()), "h2": float(g.loc[g["i"] > mid, "ret_0050"].mean())})
    return pd.DataFrame(out)


def missed(sim: pd.DataFrame) -> dict:
    """現行 B 沒買到的那些：如果開盤直接買，後來平均漲多少、多少比例是賺的；同期 0050。"""
    g = sim[(sim["rule"] == "B") & (~sim["filled"])]
    if not len(g):
        return {"n": 0}
    return {"n": int(len(g)), "share": float(len(g) / max(1, (sim["rule"] == "B").sum())), "avg_A": float(g["ret_A"].mean()),
            "win_A": float((g["ret_A"] > 0).mean()), "avg_0050": float(g["bench"].mean())}


def no_buy_days(sim: pd.DataFrame, thr: float = 0.75) -> dict:
    """「名單幾乎都等拉回」的那幾份名單（新買進中 ≥ thr 開盤就超過追價上限）：直接買 vs 觀望 vs 0050。"""
    a = sim[sim["rule"] == "A"]
    if not len(a):
        return {"n": 0}
    share = a.groupby("i")["over_chase"].mean()
    ids = share[share >= thr].index
    g = a[a["i"].isin(ids)]
    if not len(g):
        return {"n": 0, "n_lists": int(len(share))}
    b = sim[(sim["rule"] == "B") & sim["i"].isin(ids)]
    return {"n": int(len(ids)), "n_lists": int(len(share)), "avg_A": float(g["ret_A"].mean()), "win_A": float((g["ret_A"] > 0).mean()),
            "avg_B": float(b["ret_cash"].mean()) if len(b) else np.nan, "avg_0050": float(g["bench"].mean())}


def paired_ci(sim: pd.DataFrame, base: str = "B", n_boot: int = 2000, seed: int = 0, overlap: int = 1) -> pd.DataFrame:
    """v3.41 統計可信度：每一份名單裡「某方式 − 現行」的平均差（沒買到放 0050），以名單為單位重抽 2,000 次 → 90% 區間、
    以及有幾成的名單比現行好。同一份名單的股票一起抽（名單內互相相關）。
    v3.49.9：overlap＝相鄰幾份名單的持有期重疊；大於 1 時用重疊區塊自助法（以前每份名單當獨立樣本，中線、長線的區間太窄）。"""
    from .evidence import block_ci
    if sim is None or not len(sim):
        return pd.DataFrame()
    piv = sim.pivot_table(index=["i", "ticker"], columns="rule", values="ret_0050", aggfunc="first")
    if base not in piv:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    out = []
    for k, zh in RULES:
        if k == base or k not in piv:
            continue
        d = (piv[k] - piv[base]).groupby(level="i").mean().dropna()
        if len(d) < 5:
            continue
        v = d.to_numpy()
        if overlap > 1:
            lo, hi = block_ci(v, overlap, boot=n_boot, overlap=True)
        else:
            bs = rng.choice(v, (n_boot, len(v)), replace=True).mean(axis=1)
            lo, hi = float(np.percentile(bs, 5)), float(np.percentile(bs, 95))
        out.append({"rule": k, "zh": zh, "diff": float(v.mean()), "lo": lo, "hi": hi,
                    "win_lists": float((v > 0).mean()), "n_lists": int(len(v))})
    return pd.DataFrame(out)


def sensitivity(B, tranches: pd.DataFrame, h: str, H: int, waits=(3, 5, 10)) -> pd.DataFrame:
    """v3.41 只報告：等拉回的天數改成 3／5／10 天，B、C 的每個名額平均（沒買到放 0050）會差多少。"""
    rows = []
    for w in waits:
        sm = summarize(simulate(B, tranches, h, H, None, wait=w))
        if len(sm):
            s2 = sm.set_index("rule")
            rows.append({"wait": w, "A": float(s2.loc["A", "avg_0050"]), "B": float(s2.loc["B", "avg_0050"]), "C": float(s2.loc["C", "avg_0050"]),
                         "fill_B": float(s2.loc["B", "fill"]), "fill_C": float(s2.loc["C", "fill"])})
    return pd.DataFrame(rows)


def decide(sm: pd.DataFrame, gain: float = MIN_GAIN) -> dict:
    """判定：比現行 B 每個名額多 gain（0.1 個百分點）以上、而且前後兩半都比較好 → 建議改用；多個符合時取平均最高的。"""
    if sm is None or not len(sm) or "B" not in set(sm["rule"]):
        return {"rule": "B", "changed": False, "why": "資料不足"}
    s = sm.set_index("rule")
    b = s.loc["B"]
    ok = [k for k in s.index if k != "B" and s.loc[k, "avg_0050"] >= b["avg_0050"] + gain
          and s.loc[k, "h1"] > b["h1"] and s.loc[k, "h2"] > b["h2"]]
    if not ok:
        return {"rule": "B", "changed": False, "why": "沒有一種方式同時多 0.1 個百分點以上、而且前後兩半都比較好"}
    k = max(ok, key=lambda z: s.loc[z, "avg_0050"])
    return {"rule": k, "changed": True, "why": f"「{dict(RULES)[k]}」每個名額平均多 {(s.loc[k, 'avg_0050'] - b['avg_0050']) * 100:.2f} 個百分點，前後兩半都比較好"}


def alt_lists(R, rule: str, size: int, h: str, v, tranches: pd.DataFrame, n: int = 8) -> dict:
    """每一份名單的候補：同一個母池、同一組走勢前進權重下，名單以外分數最高的 n 檔（近似第 9～16 名；不含風控排除的細節）。"""
    out = {}
    try:
        view = R.view(rule, size)
        W, _ = R.schedule(rule, size, h, v)
    except Exception:  # noqa: BLE001
        return out
    tick = list(R.B.tickers)
    for _, r in tranches.iterrows():
        i = int(r["i"])
        if i >= len(W) or W[i] is None:
            continue
        idx = np.asarray(view.members[i])
        if not len(idx):
            continue
        sc = np.asarray(view.Z[i], float) @ np.asarray(W[i], float)
        order = idx[np.argsort(-np.nan_to_num(sc, nan=-1e9))]
        picks = set(r["picks"] or [])
        out[i] = [tick[j] for j in order if tick[j] not in picks][:n]
    return out


def variant_from(c: dict):
    """每日研究 res["horizons"][h]["chosen"] → Variant（和 App 的 default_choice 一樣）。"""
    from .research import Variant
    return Variant(c["variant"], c["mode"], c["lam"], c["exposure"], c["gates"], k=int(c.get("k", 5)), tmin=float(c.get("tmin", 1.0)),
                   kK=int(c.get("kK", 0)), lamK=float(c.get("lamK", 0.0)), weighting=c.get("weighting"),
                   anchor=float(c.get("anchor", 0.0)), growth_blend=float(c.get("growth_blend", 0.0)),
                   hyp_blend=float(c.get("hyp_blend", 0.0)), hypothesis=c.get("hypothesis"), label_h=c.get("label_h"))


def summary(R, setups: dict, with_alts: bool = True) -> dict:
    """setups＝{h: (tranches, rule, size, variant, 持有天數)} → {h: {table, missed, no_buy, decision, n_lists, since}}。"""
    out = {"version": 3, "rules": RULES, "wait": WAIT, "gain": MIN_GAIN}
    B = R.B
    if "Q_O" not in B.a or "q_days" not in B.meta:
        return {**out, "error": "資料包沒有看盤資料（開高低收）"}
    qd0 = pd.Timestamp(B.meta["q_days"][0])
    for h, (tr, rule, size, v, H) in setups.items():
        try:
            tr = tr[pd.to_datetime(tr["date"]) >= qd0 + pd.Timedelta(days=100)]          # 交易計畫要 60 日以上的看盤資料
            alts = alt_lists(R, rule, size, h, v, tr) if with_alts and v is not None else {}
            sim = simulate(B, tr, h, int(H), alts)
            sm = summarize(sim)
            sd = pd.DatetimeIndex(B.sig_dates)
            fwd_ids = [i for i in sim["i"].unique() if i < len(sd) and sd[i] >= pd.Timestamp(FORWARD_FROM)] if len(sim) else []
            fw = sim[sim["i"].isin(fwd_ids)]
            out[h] = {"table": sm, "missed": missed(sim), "no_buy": no_buy_days(sim), "decision": decide(sm),
                      "ci": paired_ci(sim, overlap=max(1, int(H) // max(1, int(np.median(np.diff(np.asarray(B.sig_pos))))))), "sens": sensitivity(B, tr, h, int(H)),
                      "forward": {"n_lists": int(len(fwd_ids)), "table": summarize(fw) if len(fw) else pd.DataFrame(), "from": FORWARD_FROM},
                      "locked": float(sim.loc[sim["rule"] == "A", "locked"].mean()) if len(sim) and "locked" in sim else np.nan,
                      "n_lists": int(sim["i"].nunique()) if len(sim) else 0,
                      "since": str(pd.Timestamp(B.sig_dates[int(sim["i"].min())]).date()) if len(sim) else "",
                      "over_chase": float(sim.loc[sim["rule"] == "A", "over_chase"].mean()) if len(sim) else np.nan}
        except Exception as e:  # noqa: BLE001
            out[h] = {"error": f"{type(e).__name__}: {e}"}
    return out


def advice(d: dict) -> str:
    """一句話：名單都等拉回時怎麼辦（依檢驗結果）。"""
    if not d or d.get("error") or not isinstance(d.get("table"), pd.DataFrame) or not len(d["table"]):
        return ""
    dec, nb, ms = d["decision"], d.get("no_buy") or {}, d.get("missed") or {}
    parts = []
    if ms.get("n"):
        parts.append(f"現行規則有 {ms['share']:.0%} 的新買進沒買到；這些如果開盤直接買，到換股日平均 {ms['avg_A']:+.1%}"
                     f"（{ms['win_A']:.0%} 賺錢；同期 0050 {ms['avg_0050']:+.1%}）")
    if nb.get("n"):
        better = nb["avg_A"] > nb["avg_0050"]
        parts.append(f"「名單幾乎都等拉回」的 {nb['n']} 份名單：直接買平均 {nb['avg_A']:+.1%}、0050 {nb['avg_0050']:+.1%} → "
                     + ("直接小量買比觀望好" if better else "觀望或先放 0050 比較好"))
    parts.append(("依預先寫好的判定：建議改用「" + dict(RULES)[dec["rule"]] + "」。") if dec.get("changed")
                 else "依預先寫好的判定：維持現行規則（其他方式沒有穩定比較好），不用放寬。")
    return "；".join(parts)
