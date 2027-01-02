"""v3.57.0 哪一群現在最熱：電子業三十幾格、題材、非電子產業放在同一把尺上，每個交易日重算。

熱度只看「已經發生的事」，不預測：
  漲幅    近 20 日、近 5 日比大盤多多少（大盤＝成交金額前 800 名平均）
  廣度    成員裡幾成站在月線上（只有一檔在漲，不算一群在熱）
  人氣    近 5 日成交金額是近 60 日平均的幾倍
  法人    近 5 日外資＋投信買超占成交量多少
五項各自在所有族群裡排名，照 30／25／20／15／10 加權，換成 0～100。成員少於三檔的不排名。
歷史對照（熱度前五名，之後 20 個交易日怎樣）用今天的成員名單回算，所以偏樂觀；結果照實列。不進選股模型。"""
from __future__ import annotations

import warnings

import numpy as np

from . import supply as S

WT = {"x20": .30, "x5": .25, "breadth": .20, "vol": .15, "flow": .10}
ZH = {"x20": "近 20 日", "x5": "近 5 日", "breadth": "站上月線", "vol": "成交量", "flow": "法人"}
STEP, LOOK, MIN_N = 5, 5, 3
SKIP = ("電子工業", "半導體業", "電腦及週邊設備業", "光電業", "通信網路業", "電子零組件業", "電子通路業", "資訊服務業", "其他電子業", "其他電子類", "綜合", "其他", "其他業", "存託憑證", "ETF")


def groups(tickers, sectors) -> dict[str, dict]:
    """{代號: {name, kind, layer, members（欄位）}}。kind：cell＝電子業的一格、theme＝題材、ind＝非電子的官方產業。"""
    ix = {str(t): j for j, t in enumerate(tickers)}
    out = {}
    for g, d in S.SUBGROUPS.items():
        out[g] = {"name": d["name"], "kind": "cell", "layer": d["layer"], "m": [ix[t] for t, _ in d["members"] if t in ix]}
    for th in S.THEMES:
        if not str(th["id"]).startswith("camp_") and not (th.get("groups") and not th.get("members")):
            out["t_" + th["id"]] = {"name": th["name"], "kind": "theme", "layer": None, "m": [ix[t] for t, _ in S.theme_members(th) if t in ix]}
    by: dict[str, list] = {}
    for j, s in enumerate(sectors):
        if str(s) not in SKIP and not str(s).startswith("電子"):
            by.setdefault(str(s), []).append(j)
    for s, m in by.items():
        if len(m) >= 5:
            out["i_" + s] = {"name": s, "kind": "ind", "layer": None, "m": m}
    return out


def _roll(x: np.ndarray, n: int, fn: str = "mean") -> np.ndarray:
    """往回 n 天的平均或合計（缺值不算）。"""
    ok = np.isfinite(x)
    c, k = np.cumsum(np.where(ok, x, 0.0), axis=0), np.cumsum(ok, axis=0)
    c[n:], k[n:] = c[n:] - c[:-n], k[n:] - k[:-n]
    return c if fn == "sum" else np.where(k > 0, c / np.maximum(k, 1), np.nan)


def pct_rank(x: np.ndarray) -> np.ndarray:
    """每一列（一天）在所有族群裡的名次百分位 0～1，缺值給 0.5。同值用平均名次（RC23-17：以前五群都是 0 會依欄位順序給 10、30、50、70、90）。"""
    from .rc21_stats import ranks as _r
    return np.stack([np.nan_to_num(_r(v), nan=.5) for v in np.asarray(x, float)]) if len(x) else np.full(x.shape, .5)


def panel(B) -> dict | None:
    """全部交易日 × 全部族群的五項與熱度。"""
    if "Q_C" not in B.a or "Q_V" not in B.a:
        return None
    from .ta import adj_close
    A = np.asarray(adj_close(B), float)
    V, C = np.asarray(B.a["Q_V"], float), np.asarray(B.a["Q_C"], float)
    T = len(A)
    if T < 90:
        return None
    for i in range(1, T):                                                    # 停牌沿用前一天的價格
        A[i] = np.where(np.isfinite(A[i]), A[i], A[i - 1])
    amt = np.nan_to_num(V * C) / 1e5                                         # 張 × 元 → 億元
    lag = lambda n: np.vstack([np.full((n, A.shape[1]), np.nan), A[n:] / A[:-n] - 1])                   # noqa: E731
    r5, r20 = lag(5), lag(20)
    up = np.where(np.isfinite(A), (A > _roll(A, 20)).astype(float), np.nan)
    a5, a60 = _roll(amt, 5, "sum"), _roll(amt, 60, "sum")
    fl = np.nan_to_num(np.asarray(B.a["Q_FI"], float)) + np.nan_to_num(np.asarray(B.a["Q_TR"], float)) if "Q_FI" in B.a and "Q_TR" in B.a else np.zeros_like(V)
    src = (np.abs(fl) > 0).any(1)                                            # 全市場一檔法人買賣都沒有＝那天的法人檔沒到，不是「大家都沒買賣」
    f5, v5 = _roll(fl, 5, "sum"), _roll(np.where(src[:, None], np.nan_to_num(V), 0.0), 5, "sum")
    seen5 = _roll(src.astype(float)[:, None], 5, "sum")[:, 0]
    live = np.isfinite(C) & (np.nan_to_num(V) > 0)
    G = groups(B.tickers, B.meta["sectors"])
    ids = [g for g, d in G.items() if len(d["m"]) >= 1]
    big = np.argsort(np.argsort(-_roll(amt, 20, "sum"), axis=1), axis=1) < 800
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mk5, mk20 = np.nanmean(np.where(big, r5, np.nan), axis=1), np.nanmean(np.where(big, r20, np.nan), axis=1)
        X = {k: np.full((T, len(ids)), np.nan) for k in WT}
        raw20, act = np.full((T, len(ids)), np.nan), np.zeros((T, len(ids)))
        for k, g in enumerate(ids):
            m = G[g]["m"]
            raw20[:, k] = np.nanmean(r20[:, m], axis=1)
            X["x5"][:, k], X["x20"][:, k] = np.nanmean(r5[:, m], axis=1) - mk5, raw20[:, k] - mk20
            X["breadth"][:, k] = np.nanmean(up[:, m], axis=1)
            X["vol"][:, k] = (a5[:, m].sum(1) / 5) / np.where(a60[:, m].sum(1) > 0, a60[:, m].sum(1) / 60, np.nan)
            X["flow"][:, k] = np.where(seen5 >= 3, f5[:, m].sum(1) / np.where(v5[:, m].sum(1) > 0, v5[:, m].sum(1), np.nan), np.nan)
            act[:, k] = live[:, m].sum(1)
    n = np.array([len(G[g]["m"]) for g in ids])
    rk = n >= MIN_N
    heat = np.full((T, len(ids)), np.nan)
    day_ok = act >= MIN_N                                                    # 當天真的有成交的成員不到三檔，那天不排名
    Y = {k: np.where(day_ok, X[k], np.nan) for k in WT}
    heat[:, rk] = np.where(day_ok[:, rk], 100 * sum(w * pct_rank(Y[k][:, rk]) for k, w in WT.items()), np.nan)
    heat[:60] = np.nan
    return {"ids": ids, "G": G, "A": A, "X": X, "raw20": raw20, "heat": heat, "mk20": mk20, "n": n, "T": T, "big": big, "flow_ok": bool(seen5[-1] >= 3)}


def ranks(h: np.ndarray) -> np.ndarray:
    """熱度 → 名次（1＝最熱），缺值＝nan。"""
    out = np.full(len(h), np.nan)
    ok = np.isfinite(h)
    out[ok] = np.argsort(np.argsort(-h[ok], kind="stable"), kind="stable") + 1
    return out


def state(rk: list[float], n: int = 70) -> tuple[str, str]:
    """名次怎麼走：（說法, 等級）。rk＝由舊到新；n＝今天有幾群在排名（「前面」＝前 15%，「竄上來」＝四週內往前跳 15% 以上）。"""
    v = [x for x in rk if x == x]
    if len(v) < 3:
        return "剛開始看", ""
    near, jump = max(3, round(.15 * n)), max(3, round(.15 * n))
    if all(x <= near for x in v):
        return "一直在前面", "up"
    if v[-1] <= near and v[0] - v[-1] >= jump:
        return "剛竄上來", "up"
    if v[-1] - min(v) >= jump:
        return "正在退燒", "dn"
    return ("還在往前" if v[-1] < v[-2] else "名次往後" if v[-1] > v[-2] else "名次持平"), ""


def table(P: dict, tickers, names) -> list[dict]:
    """今天的排名，由熱到冷。"""
    t = P["T"] - 1
    pts = [max(0, t - STEP * k) for k in range(LOOK - 1, -1, -1)]
    R = np.array([ranks(P["heat"][q]) for q in pts])
    N = int(np.isfinite(R[-1]).sum())
    r20 = P["A"][t] / P["A"][t - 20] - 1
    out = []
    for k, g in enumerate(P["ids"]):
        if not np.isfinite(P["heat"][t, k]):
            continue
        d, x = P["G"][g], {q: float(P["X"][q][t, k]) for q in WT}
        m = sorted(d["m"], key=lambda j: -(r20[j] if np.isfinite(r20[j]) else -9))
        w, lab = state(R[:, k].tolist(), N)
        base = np.nanmean(P["A"][t - 60: t + 1][:, d["m"]] / P["A"][t - 60][d["m"]], axis=1)
        out.append({"id": g, "name": d["name"], "kind": d["kind"], "layer": d["layer"], "heat": float(P["heat"][t, k]), "rank": int(R[-1, k]), "path": [None if v != v else int(v) for v in R[:, k]], "word": w, "tone": lab, **x, "r20": float(P["raw20"][t, k]), "n": len(d["m"]),
                    "above": int(round(x["breadth"] * len(d["m"]))) if np.isfinite(x["breadth"]) else 0, "line": [float(v) for v in base], "m": d["m"], "lead": [{"t": str(tickers[j]), "name": names[j], "r20": float(r20[j])} for j in m[:4] if np.isfinite(r20[j])]})
    return sorted(out, key=lambda q: q["rank"])


ENTER, LEAVE, NEAR, FAR = 3, 20, .15, .30                                # 焦點族群：連 3 天在前 15% 才上榜；連 20 天（四週）在前 30% 以外就退場


def focus(P: dict, look: int = 120) -> dict:
    """v3.58.0 滾動焦點族群：上榜與退場都照固定規則，不用人挑（兩份 RC23 都要求）。從 look 天前開始逐日走一遍，只用當天以前的名次。
    {on: [{id, days, rank, d5}], off: [{id, ago}]}；days＝在榜幾天、d5＝和 5 個交易日前比前進幾名（正的＝往前）、ago＝幾天前退場。"""
    T, k = P["T"], len(P["ids"])
    t0 = max(60, T - look)
    R = np.array([ranks(P["heat"][t]) for t in range(t0, T)])
    N = np.maximum(np.isfinite(R).sum(1), 1)
    on, off = {}, {}
    hot, cold = np.zeros(k, int), np.zeros(k, int)
    for i in range(len(R)):
        for j in range(k):
            r = R[i, j]
            hot[j] = hot[j] + 1 if r == r and r <= max(3, NEAR * N[i]) else 0
            cold[j] = cold[j] + 1 if not (r == r and r <= FAR * N[i]) else 0
            if j not in on and hot[j] >= ENTER:
                on[j] = i
                off.pop(j, None)
            elif j in on and cold[j] >= LEAVE:
                on.pop(j)
                off[j] = i
    last = len(R) - 1
    d5 = lambda j: int(R[last - 5, j] - R[last, j]) if last >= 5 and R[last - 5, j] == R[last - 5, j] and R[last, j] == R[last, j] else 0      # noqa: E731
    return {"on": sorted(({"id": P["ids"][j], "days": last - i + 1, "rank": int(R[last, j]) if R[last, j] == R[last, j] else None, "d5": d5(j), "cold": int(cold[j])} for j, i in on.items()), key=lambda q: q["rank"] or 999),
            "off": sorted(({"id": P["ids"][j], "ago": last - i} for j, i in off.items() if last - i <= LEAVE), key=lambda q: q["ago"]), "d5": {P["ids"][j]: d5(j) for j in range(k)}}


def slots(rows: list[dict], d5: dict) -> list[dict]:
    """三個固定的位置：升溫最快、廣度最強、熱門但轉弱。成員重複過半的不重複出現；沒有符合的就留空，不硬湊。"""
    n, out = len(rows), []
    pick = lambda cand: next((r for r in cand if all(len(set(r["m"]) & set(q["row"]["m"])) <= .5 * min(len(r["m"]), len(q["row"]["m"])) for q in out)), None)      # noqa: E731
    for k, zh, cand in (("up", "升溫最快", sorted((r for r in rows if d5.get(r["id"], 0) >= 3 and r["rank"] <= .4 * n and r["x5"] > 0), key=lambda r: (-d5[r["id"]], r["rank"]))),
                        ("wide", "廣度最強", sorted((r for r in rows if r["n"] >= 5 and np.isfinite(r["breadth"]) and r["breadth"] >= .6), key=lambda r: (-r["breadth"], r["rank"]))),
                        ("fade", "熱門但轉弱", sorted((r for r in rows if r["rank"] <= max(5, .25 * n) and r["x20"] > 0 and (r["x5"] < 0 or d5.get(r["id"], 0) <= -3)), key=lambda r: r["x5"]))):
        r = pick(cand)
        if r:
            out.append({"k": k, "zh": zh, "row": r, "d5": d5.get(r["id"], 0)})
    return out


def distinct(rows: list[dict], n: int, share: float = .5) -> list[dict]:
    """取前 n 名，但和前面重複超過一半成員的不再列（CoWoS 和先進封裝不必佔兩格）。"""
    out: list[dict] = []
    for r in rows:
        s = set(r["m"])
        if all(len(s & set(q["m"])) <= share * min(len(s), len(q["m"])) for q in out):
            out.append(r)
        if len(out) >= n:
            break
    return out


def why(r: dict) -> list[tuple[str, str]]:
    """熱在哪裡：（項目, 數字），由重要到次要，全部照當天資料。"""
    f = lambda v: f"{100 * v:+.1f}".replace("-", "−")                                       # noqa: E731
    out = [("20 日比大盤", f"{f(r['x20'])} 點"), ("5 日", f"{f(r['x5'])} 點"), ("站上月線", f"{r['above']}／{r['n']} 檔")]
    if np.isfinite(r["vol"]):
        out.append(("成交量", f"平常的 {r['vol']:.1f} 倍"))
    if np.isfinite(r["flow"]) and abs(r["flow"]) >= .005:
        out.append(("法人", f"{'買' if r['flow'] > 0 else '賣'}超占 {abs(100 * r['flow']):.0f}%"))
    return out


def after(P: dict, top: int = 5, H: int = 20, step: int = 5) -> dict:
    """以前熱度前五名的族群，之後 20 個交易日比大盤多多少。只用電子業的格子與官方產業（題材是事後才整理的，不算）。"""
    use = np.array([P["G"][g]["kind"] != "theme" for g in P["ids"]]) & (P["n"] >= MIN_N)
    A, out = P["A"], []
    for t in range(80, P["T"] - H, step):
        h = np.where(use, P["heat"][t], np.nan)
        if np.isfinite(h).sum() < 2 * top + 2:                               # 群數太少，前五名和後五名會重疊
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            f = A[t + H] / A[t] - 1
            mk = float(np.nanmean(f[P["big"][t]]))
            o = np.argsort(-np.where(np.isfinite(h), h, -1))
            g = lambda ks: float(np.nanmean([np.nanmean(f[P["G"][P["ids"][k]]["m"]]) for k in ks])) - mk        # noqa: E731,B023
            out.append((g(o[:top]), g(o[: int(np.isfinite(h).sum())][-top:])))
    if len(out) < 8:
        return {"n": len(out)}
    a = np.array(out)
    return {"n": len(a), "hot": float(a[:, 0].mean()), "hot_win": float((a[:, 0] > 0).mean()), "cold": float(a[:, 1].mean()), "cold_win": float((a[:, 1] > 0).mean()), "indep": len(a) * step // H}
