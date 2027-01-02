"""用真實歷史回答使用者的問題（3.58.0，docs/v3.58.0_protocol.md 第 3 節第 3 項；RC23 第 4 節的四個研究設計）。

    python verification/real_questions.py <資料夾> strong|timing|ship|link|year

strong  強勢股在跌日：基準是 0050，母池與強弱都用前一天已知的資料；另外和同 β、同規模的股票比，不能把「跌得多」全算成動能的錯
timing  長線四種進場：立即、等收盤突破、等突破後回測守穩、等量延後；同一批名單、同一個到期日；沒等到的是現金
ship    航運席次和其他產業：同一天相減
link    前一晚費半和隔天台股電子：跳空吃掉多少、開盤以後還剩多少
全部是設計段（2019～2026，看過的歷史），只描述，不支持升級。"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import real_lab as RL  # noqa: E402

warnings.filterwarnings("ignore")
L, T = RL.L, RL.T
COST = .00671                                                         # 個股來回；0050 .00371
C50 = .00371
rows: list = []


def add(q, item, v, n=None, lo=None, hi=None, note=""):
    rows.append({"題目": q, "項目": item, "數字": v, "下": lo, "上": hi, "樣本": n, "說明": note})


def ci(x, L_=20):
    r = T.block_mean(np.asarray(x, float), L_)
    return r["mean"], r.get("lo"), r.get("hi"), r["n"]


def strong(A) -> None:
    M, R = A.M, np.nan_to_num(A.M.R)
    from kosto.chain import industry
    from kosto import supply as S
    D, N = R.shape
    amt = pd.DataFrame(np.load(ROOT_ / "ohlc.npz")["amt"][-D:]).rolling(20, min_periods=10).mean().shift(1).to_numpy()
    lr = np.log1p(R)
    c = np.vstack([np.zeros(N), np.cumsum(lr, 0)])
    br = np.nan_to_num(M.br)
    O = np.vstack([np.ones(N), np.cumprod(1 + R, 0)[:-1]]) * (1 + np.nan_to_num(M.GAP))
    bo = np.r_[1.0, np.cumprod(1 + br)[:-1]] * (1 + np.nan_to_num(M.bgap))
    sec = {t for k in S.THEMES if k.get("name", "").startswith("資安") or k.get("id") == "cyber" for t, *_ in k.get("members", [])}
    sj = np.array([t in sec for t in M.tickers])
    out = []
    for t in range(140, D - 21):
        q = np.flatnonzero(np.isfinite(amt[t]) & (amt[t] > 0) & (c[t] - c[t - 60] != 0))
        q = q[np.argsort(-amt[t, q])[:800]]
        m = c[t, q] - c[t - 60, q]
        s20 = c[t, q] - c[t - 20, q]
        w = slice(t - 120, t)
        b = br[w] - br[w].mean()
        beta = (b @ (R[w][:, q] - R[w][:, q].mean(0))) / (b @ b)
        k = len(q) // 5
        o = np.argsort(-m)
        top, bot = o[:k], o[-k:]
        cool = top[s20[top] < np.median(s20[top])]                                                            # 強勢但近 20 日沒有衝最快的那一半
        rk = np.argsort(np.argsort(beta))
        mate = np.array([np.setdiff1d(np.flatnonzero(np.abs(rk - rk[j]) <= 15), top) for j in top], dtype=object)      # 同 β、不在強勢組的股票
        day = R[t, q]
        mt = float(np.mean([day[z].mean() for z in mate if len(z)]))
        fwd = lambda idx, H: float(np.mean(O[t + 1 + H, q[idx]] / O[t + 1, q[idx]] - 1) - COST - (bo[t + 1 + H] / bo[t + 1] - 1 - C50))      # noqa: E731,B023
        out.append((br[t], day[top].mean(), day.mean(), day[bot].mean(), mt, day[cool].mean(), R[t, sj].mean() if sj.sum() >= 3 else np.nan, beta[top].mean(), beta.mean(), fwd(top, 5), fwd(top, 20), fwd(cool, 5), fwd(cool, 20), beta[np.isin(q, np.flatnonzero(sj))].mean() if np.isin(q, np.flatnonzero(sj)).any() else np.nan))
    z = pd.DataFrame(out, columns="b top all bot mate cool sec bt ba f5 f20 c5 c20 bs".split())
    dn, up = z[z["b"] <= -.01], z[z["b"] >= .01]
    Q = "強勢股在跌日"
    for nm, k in (("0050", "b"), ("前 60 日漲最多的兩成", "top"), ("成交前 800 名平均", "all"), ("漲最少的兩成", "bot"), ("和強勢組同 β 的其他股票", "mate"), ("強勢但近 20 日沒衝最快", "cool"), ("資安股（今天的成員）", "sec")):
        add(Q, f"0050 跌超過 1% 的日子：{nm}", dn[k].mean(), len(dn))
        add(Q, f"0050 漲超過 1% 的日子：{nm}", up[k].mean(), len(up))
    add(Q, "強勢組的 β（全體平均）", z["bt"].mean(), len(z), note=f"全體 {z['ba'].mean():.2f}、資安 {z['bs'].mean():.2f}")
    x = (dn["top"] - dn["mate"]).to_numpy()
    m, lo, hi, n = ci(x, 5)
    add(Q, "跌日：強勢組減同 β 的股票", m, n, lo, hi, "扣掉 β 之後還剩的差")
    x = (dn["sec"] - dn["bs"] * dn["b"]).to_numpy()
    m, lo, hi, n = ci(x, 5)
    add(Q, "跌日：資安股減 β×0050", m, n, lo, hi, "資安成員是今天的分類，往回看會偏樂觀")
    for nm, k in (("強勢組，之後 5 日費後超額", "f5"), ("強勢組，之後 20 日費後超額", "f20"), ("強勢但沒過熱，之後 5 日", "c5"), ("強勢但沒過熱，之後 20 日", "c20")):
        m, lo, hi, n = ci(z[k], 25)
        add(Q, nm, m, n, lo, hi)
    for y, g in z.assign(y=pd.DatetimeIndex(M.days)[140: D - 21].year).groupby("y"):
        add(Q, f"{y} 年，強勢組之後 20 日費後超額", g["f20"].mean(), len(g))


def timing(A) -> None:
    """現行長線名單每一席都當一個訊號（同一檔在同一份名單）。壓力線＝訊號前 60 日最高收盤；容許帶＝20 日平均真實波幅的一半；最多等 10 日；全部在第 60 個交易日到期。"""
    Z = np.load(ROOT_ / "ohlc.npz")
    D0 = len(Z["days"]) - len(A.M.days)
    o, h, lw, c = (Z[k].astype(float) for k in ("open", "high", "low", "close"))
    pc = np.vstack([c[:1], c[:-1]])
    tr = np.nanmax(np.stack([h - lw, np.abs(h - pc), np.abs(lw - pc)]), axis=0)
    atr = pd.DataFrame(tr).rolling(20, min_periods=15).mean().to_numpy()
    top60 = pd.DataFrame(c).rolling(60, min_periods=40).max().shift(1).to_numpy()
    from kosto.rc20 import entrants
    E = entrants(A, "long", light=True)["B0R"]
    mem, _ = A.Z("long")
    bo = np.r_[1.0, np.cumprod(1 + np.nan_to_num(A.M.br))[:-1]] * (1 + np.nan_to_num(A.M.bgap))
    from kosto.rc21_walk import fresh
    S, H = [], 60
    for i in range(A.start, A.S):
        t = int(A.pos[i]) + D0
        if t + 1 + H >= len(o):
            break
        for j in fresh(A, "long", E["scores"], mem, i, E["kw"]["no_new"]):
            S.append((i, t, int(j)))
    res = {k: [] for k in ("立即", "等突破", "突破後回測", "等量延後")}
    wait, sig = [], []
    for i, t, j in S:
        end = t + 1 + H
        line = top60[t, j]
        e1 = next((k for k in range(t, t + 11) if np.isfinite(c[k, j]) and c[k, j] > top60[k, j] and k >= t), None)
        brk = None if e1 is None else e1 + 1
        ret = None
        if e1 is not None:
            lv, band = top60[e1, j], .5 * atr[e1, j]
            for k in range(e1 + 1, min(e1 + 11, len(c))):
                if np.isfinite(lw[k, j]) and lw[k, j] <= lv + band and c[k, j] >= lv:
                    ret = k + 1
                    break
        for nm, e in (("立即", t + 1), ("等突破", brk), ("突破後回測", ret)):
            ok = e is not None and e < end and np.isfinite(o[e, j]) and np.isfinite(o[end, j])
            res[nm].append((o[end, j] / o[e, j] - 1 - COST) if ok else 0.0)
        wait.append(None if ret is None else ret - t - 1)
        sig.append(i)
        del line
    w = [x for x in wait if x is not None]
    rg = np.random.default_rng(58)
    for (i, t, j), x in zip(S, wait):
        e, end = t + 1 + (int(rg.choice(w)) if x is not None else 10 ** 6), t + 1 + H                          # 同樣的成交比例、同樣的等待天數，只是不看價位
        ok = e < end and np.isfinite(o[e, j]) and np.isfinite(o[end, j])
        res["等量延後"].append((o[end, j] / o[e, j] - 1 - COST) if ok else 0.0)
    bench = np.array([bo[t - D0 + 1 + H] / bo[t - D0 + 1] - 1 - C50 for _, t, _ in S])
    g = pd.DataFrame(res).assign(sig=sig, b=bench)
    d = g.groupby("sig").mean()
    Q = "長線怎麼進場"
    add(Q, "訊號數", len(S), len(d), note=f"{len(d)} 份名單；有等到突破 {np.mean([x != 0 for x in res['等突破']]):.0%}，等到突破後回測 {len(w) / len(S):.0%}，中位等 {np.median(w):.0f} 天")
    for k in res:
        m, lo, hi, n = ci((d[k] - d["b"]).to_numpy(), 13)
        add(Q, f"{k}：60 日費後減 0050（沒等到＝現金）", m, n, lo, hi)
    for a, b in (("突破後回測", "立即"), ("等突破", "立即"), ("突破後回測", "等量延後")):
        m, lo, hi, n = ci((d[a] - d[b]).to_numpy(), 13)
        add(Q, f"{a} 減 {b}", m, n, lo, hi)
    f = g[np.array([x is not None for x in wait])]
    add(Q, "只看有等到回測的：回測進場 減 立即進場", float((f["突破後回測"] - f["立即"]).mean()), len(f), note="只挑等到的，會漏掉直接漲上去的那些")


def ship(A) -> None:
    from kosto.chain import industry
    sec = np.array([industry(t, s) for t, s in zip(A.M.tickers, A.B.meta["sectors"])])
    F = RL.K.Fwd(A.M, A.capital, 8, A.cost, (5, 20, 60))
    days = pd.DatetimeIndex(A.B.sig_dates)
    from kosto.rc20 import entrants
    for h, H in (("short", 5), ("mid", 20), ("long", 60)):
        mem, _ = A.Z(h)
        E = entrants(A, h, light=True)["B0R"]
        q = F.hs.index(H)
        rec = []
        for i in range(A.start, A.S):
            pk = RL.K.fresh(A, h, E["scores"], mem, i, E["kw"]["no_new"])
            v = F.seat[q, i, pk] - F.sbench[q, i, pk]
            s = sec[pk] == "航運業"
            rec.append((days[i], s.mean(), np.nanmean(v[s]) if s.any() else np.nan, np.nanmean(v[~s]) if (~s).any() else np.nan, pd.Series(sec[pk]).value_counts().iloc[0] / len(pk) if len(pk) else np.nan))
        z = pd.DataFrame(rec, columns="d share ship other top".split())
        Q = "航運與集中"
        add(Q, f"{RL_ZH[h]} 名單裡航運平均占幾成", z["share"].mean(), len(z))
        add(Q, f"{RL_ZH[h]} 最大產業平均占幾成", z["top"].mean(), len(z))
        m, lo, hi, n = ci((z["ship"] - z["other"]).to_numpy(), int(np.ceil((H + 5) / 5)))
        add(Q, f"{RL_ZH[h]} 同一天航運減其他（費後）", m, n, lo, hi)
        for y, g in z.groupby(z["d"].dt.year):
            if g["ship"].notna().sum() >= 5:
                add(Q, f"{RL_ZH[h]} {y} 航運減其他", (g["ship"] - g["other"]).mean(), int(g["ship"].notna().sum()), note=f"占 {g['share'].mean():.0%}")


def link(A) -> None:
    M = A.M
    k = [str(x) for x in A.B.meta["world_keys"]]
    w = pd.DataFrame(np.asarray(A.B.a["WORLD"], float), columns=k)
    sox = np.log(w["SOX"] / w["SOX"].shift(1)).to_numpy()
    # WORLD[t] 是 T 日收盤後已知（美國日期 ≤ T−1）；T+1 開盤前多知道的那一場＝WORLD[t+1]
    night = np.r_[sox[1:], np.nan]
    fam = np.array([str(s).startswith("半導體") for s in A.B.meta["sectors"]])
    amt = pd.DataFrame(np.load(ROOT_ / "ohlc.npz")["amt"][-len(M.days):]).rolling(20, min_periods=10).mean().to_numpy()
    G, OC = np.nan_to_num(M.GAP), np.nan_to_num(M.OC)
    g, c = [], []
    for t in range(60, len(M.days) - 1):
        q = np.flatnonzero(fam & np.isfinite(amt[t]))
        q = q[np.argsort(-amt[t, q])[:60]]
        g.append(G[t + 1, q].mean())
        c.append(OC[t + 1, q].mean())
    z = pd.DataFrame({"n": night[60: len(M.days) - 1], "g": g, "c": c}).replace([np.inf, -np.inf], np.nan).dropna()
    z = z[z["n"].abs() > 1e-9]
    Q = "台美連動"
    add(Q, "前一晚費半 和 隔天半導體跳空的相關", z["n"].corr(z["g"]), len(z))
    add(Q, "前一晚費半 和 隔天開盤到收盤的相關", z["n"].corr(z["c"]), len(z), note="接近 0 或負＝開盤就反映完")
    for nm, m in (("費半漲超過 2%", z["n"] > .02), ("費半跌超過 2%", z["n"] < -.02)):
        add(Q, f"{nm}：隔天跳空", z[m]["g"].mean(), int(m.sum()))
        a, lo, hi, n = ci(z[m]["c"].to_numpy(), 5)
        add(Q, f"{nm}：開盤到收盤", a, n, lo, hi)


def entry(A) -> None:
    """名單要買的那天，開盤買和收盤買差多少；依前一晚費半分開。現行名單裡的電子股與非電子股分開看。"""
    from kosto.rc20 import entrants
    M, k = A.M, [str(x) for x in A.B.meta["world_keys"]]
    s = pd.Series(np.asarray(A.B.a["WORLD"], float)[:, k.index("SOX")])
    n = np.log(s / s.shift(1)).to_numpy()
    el = np.array([str(x).startswith(("半導體", "電子", "電腦", "光電", "通信", "其他電子", "資訊")) for x in A.B.meta["sectors"]])
    OC = np.nan_to_num(M.OC)
    boc = np.nan_to_num(M.boc)
    Q = "什麼時候下單"
    for h in ("short", "mid", "long"):
        mem, _ = A.Z(h)
        E = entrants(A, h, light=True)["B0R"]
        z = []
        for i in range(A.start, A.S):
            e = int(A.pos[i]) + 1
            if e >= len(M.days) or (TAG == "e" and A.B.sig_dates[i] > RL.LAST["e"]):
                break
            pk = RL.K.fresh(A, h, E["scores"], mem, i, E["kw"]["no_new"])
            pk = pk[M.buy[e, pk]]
            z += [(i, n[e], bool(el[j]), OC[e, j], boc[e]) for j in pk]
        z = pd.DataFrame(z, columns="i n el oc b".split()).dropna()
        for nm, m in (("費半前一晚漲超過 2%", z["n"] > .02), ("費半在 −2%～+2%", z["n"].abs() <= .02), ("費半前一晚跌超過 2%", z["n"] < -.02)):
            for who, q in (("電子", z["el"]), ("非電子", ~z["el"])):
                g = z[m & q].groupby("i")["oc"].mean()
                if len(g) >= 15:
                    a, lo, hi, c = ci(g.to_numpy(), 2)
                    add(Q, f"{RL_ZH[h]} {who}・{nm}：當天開盤到收盤", a, c, lo, hi, "負的＝收盤買比開盤買便宜")


RL_ZH = {"short": "短線", "mid": "中線", "long": "長線"}
if __name__ == "__main__":
    ROOT_ = Path(sys.argv[1])
    TAG, fs = ("e", sys.argv[3:]) if sys.argv[2:3] == ["e"] else ("b", sys.argv[2:])                    # e＝沒看過的段（2016–2018），只驗凍結過的執行假說
    A_ = RL.arena(ROOT_, TAG, 0)
    for f in fs or ("strong", "timing", "ship", "link"):
        globals()[f](A_)
    t_ = pd.DataFrame(rows)
    t_.to_csv(ROOT_ / "questions.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 220, "display.max_rows", 400, "display.max_colwidth", 60)
    for r_ in rows:
        f_ = lambda v: "—" if v is None or not np.isfinite(v) else f"{v:.4f}"                       # noqa: E731
        print(f"{r_['題目']}｜{r_['項目']}｜{f_(r_['數字'])} [{f_(r_['下'])},{f_(r_['上'])}] n={r_['樣本']} {r_['說明']}")
