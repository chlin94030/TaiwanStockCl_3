"""v3.55.0 歷史逐日盲走（RC21 第 4 節）：站在過去每一個交易日，只用那天以前已經公布的資料選八檔，再看之後 1、3、5、10、20、40、60 個交易日真的漲跌多少。

兩種帳分開（混在一起就會把重疊的日子算成很多份獨立的證據）：
  A 帳  「今天新買一籃」：每個交易日一筆獨立的錢，前八名各一席、隔天開盤買、H 個交易日後的開盤賣，扣掉全部成本。回答「選得準不準」。
        彼此大量重疊，只能比平均，不可以連乘成年報酬。
  B 帳  一筆錢連續操作：續抱、分批、現金、買不到、賣不掉都照規則（kosto/rc20_ledger.py）。只有它能講年化報酬和最大回撤。
每 5 個交易日換一次股，所以五個起點（offset 0～4）各跑一套，合起來剛好每一個交易日都有一份名單。

資料：每一欄都是那一天收盤後已經公布的（kosto/panel.py 用公布日對齊；修正後的資料見 kosto/b1c.py）；母池是那一天當時的成員，後來下市的也在裡面。
沒有做到的：市場共識（等有合法快照）；更正前的原始財報版本（只有第一次公布的時間，沒有逐版內容）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rc20_ledger as L
from . import rc20_weights as W

HS = (1, 3, 5, 10, 20, 40, 60)
SEED = 20261230
STATES = ("上漲・平靜", "上漲・震盪", "盤整・平靜", "盤整・震盪", "下跌・平靜", "下跌・震盪")
SIMPLE = {"MOM": {"t_mom120x20": 1.0}, "LOWVOL": {"t_lowvol": 1.0}}
NAMES = {"MOM": "只看動能", "LOWVOL": "只看低波動"}
MAIN = ("B0R", "CORE", "RC20.C1K0X0N0", "RC20.C0K1X0N0", "RC20.C1K1X0N0", "FIX.EW9", "FIX.DEV", "OPEN.LEAGUE", "SPEC.ORTHO", "MOM", "LOWVOL",
        "B0R.C2", "FIX.R22S", "FIX.R22SM", "FIX.R22M", "FIX.R22L", "FIX.R22LP")                                                    # v3.57.0 分工與同產業上限；分工線只在自己的期間出現


def states(br: np.ndarray, at: np.ndarray) -> np.ndarray:
    """每個決策日的市場狀態（0～5，看 STATES；−1＝歷史不夠）。只用那天以前的 0050：
    近 60 日含息報酬 > +5%、< −5%、其他；近 20 日波動有沒有高過「前三年的第 75 百分位」。"""
    r = pd.Series(np.nan_to_num(np.asarray(br, float)))
    m60 = np.expm1(np.log1p(r).rolling(60).sum()).to_numpy()
    v = r.rolling(20).std(ddof=1)
    q = v.shift(1).rolling(750, min_periods=250).quantile(.75).to_numpy()
    v = v.to_numpy()
    at = np.asarray(at, int)
    ok = np.isfinite(m60[at]) & np.isfinite(q[at])
    up = np.where(m60[at] > .05, 0, np.where(m60[at] < -.05, 2, 1))
    return np.where(ok, 2 * up + (v[at] > q[at]), -1).astype(int)


def events(days: pd.DatetimeIndex, br: np.ndarray, at: np.ndarray, after: int = 5) -> dict[str, np.ndarray]:
    """決策日前 after 個交易日內發生過的事（都是當時就知道的）。同一件事在這幾天裡只代表一次，彙總時用 event_id 去重。"""
    days, br, at = pd.DatetimeIndex(days), np.nan_to_num(np.asarray(br, float)), np.asarray(at, int)
    gap = np.r_[0, np.diff(days.values).astype("timedelta64[D]").astype(int)]
    cum5 = np.expm1(pd.Series(np.log1p(br)).rolling(5).sum().to_numpy())
    third = np.array([(d.month % 3 == 0) and d.weekday() == 4 and 15 <= d.day <= 21 for d in days])
    tsmc = np.array([d.month in (1, 4, 7, 10) and 13 <= d.day <= 21 for d in days])
    exdiv = np.array([d.month in (6, 7, 8) for d in days])
    raw = {"單日急跌 3% 以上": br <= -.03, "五日跌 7% 以上": np.nan_to_num(cum5) <= -.07, "連假後開市": gap >= 6, "台積電法說前後": tsmc, "除息旺季": exdiv, "指數季度調整": third}
    out = {}
    for k, z in raw.items():
        if k in ("除息旺季", "台積電法說前後"):                                                    # 一整段算一件事：編號＝這一段的第一天
            head = np.where(z & ~np.r_[False, z[:-1]], np.arange(len(days)), np.nan)
            out[k] = np.where(z[at], pd.Series(head).ffill().to_numpy()[at], np.nan)
            continue
        last = pd.Series(np.where(z, np.arange(len(days)), np.nan)).ffill().to_numpy()
        out[k] = np.where(np.isfinite(last[at]) & (at - last[at] <= after), last[at], np.nan)
    return out


class Fwd:
    """每個決策日 i、每一檔股票，隔天開盤買、H 個交易日後第一個能賣的開盤賣：未扣成本與扣成本後的報酬。"""

    def __init__(self, M: L.Market, capital: float, K: int = 8, cost: L.Cost = L.Cost(), hs=HS):
        R, G = np.nan_to_num(M.R), np.nan_to_num(M.GAP)
        D, N = R.shape
        C = np.cumprod(1 + R, axis=0)
        O = np.vstack([np.ones((1, N)), C[:-1]]) * (1 + G)                                   # 開盤的含息指數
        nxt = np.full((D + 1, N), D)
        for t in range(D - 1, -1, -1):
            nxt[t] = np.where(M.sell[t], t, nxt[t + 1])
        bc = np.cumprod(1 + np.nan_to_num(M.br))
        bo = np.r_[1.0, bc[:-1]] * (1 + np.nan_to_num(M.bgap))
        S = len(M.pos)
        e = M.pos + 1
        good = e < D
        ee = np.minimum(e, D - 1)
        self.hs, self.K, self.cost, self.D = tuple(hs), K, cost, D
        self.entry = np.where(good, e, -1)
        self.fill = np.asarray(M.buy, bool)[ee] & good[:, None]
        amt = capital / K
        px, adv, vol = M.px, M.adv, M.vol
        if cost.lot > 1:                                                                       # 整張：這一席的錢買不起一張就是買不到
            with np.errstate(invalid="ignore", divide="ignore"):
                self.fill &= np.floor(np.where(px > 0, amt / px, 0) / cost.lot) >= 1
        self.fill &= adv * cost.participation >= amt
        wide = cost.odd if cost.lot == 1 else 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            sp = wide * np.maximum(cost.floor, np.where(px > 0, cost.ticks * L.tick(np.nan_to_num(px)) / px, cost.floor) if cost.ticks else 0.0)
            im = np.where(adv > 0, cost.impact * vol * np.sqrt(amt / np.where(adv > 0, adv, 1)), 0.0)
        fee = max(cost.fee, cost.min_fee / amt)
        self.cin = np.nan_to_num(fee + sp + im, nan=.01)
        self.cout = self.cin + cost.tax
        n = len(self.hs)
        self.gross = np.full((n, S, N), np.nan, np.float32)
        self.exit = np.full((n, S, N), -1, np.int32)
        self.bench = np.full((n, S), np.nan)
        self.bgross = np.full((n, S), np.nan)
        base = O[ee]
        for q, H in enumerate(self.hs):
            x = np.minimum(e + H, D)
            u = nxt[x]                                                                         # 真正賣掉那一天；D＝到資料結束都賣不掉
            m = good & (e + H < D)
            un = np.minimum(u, D - 1)
            g = np.where(u < D, O[un, np.arange(N)], C[D - 1]) / base
            self.gross[q] = np.where(m[:, None], g, np.nan)
            self.exit[q] = np.where(m[:, None] & (u < D), u, -1)
            bg = np.where(m, bo[np.minimum(e + H, D - 1)] / bo[ee], np.nan)
            self.bgross[q] = bg - 1
            f0 = max(cost.fee, cost.min_fee / capital)
            self.bench[q] = bg * (1 - f0 - cost.etf_tax - cost.etf_slip) / (1 + f0 + cost.etf_slip) - 1
        self.net = (self.gross * (1 - self.cout) / (1 + self.cin) - 1).astype(np.float32)
        self.seat = np.where(self.fill, self.net, np.where(np.isfinite(self.net), 0.0, np.nan)).astype(np.float32)      # 買不到那一席是現金

    def basket(self, i: int, idx: np.ndarray) -> np.ndarray:
        """一籃 K 席在每個期限的費後報酬；不足 K 檔的席次是現金。還沒到期是 NaN。"""
        v = self.seat[:, i, idx].sum(1) / self.K if len(idx) else np.zeros(len(self.hs))
        return np.where(np.isfinite(self.bench[:, i]), v, np.nan)


def _pct(x: np.ndarray) -> np.ndarray:
    o = np.argsort(np.argsort(x, kind="stable"), kind="stable")
    return (o + .5) / max(1, len(x))


def buckets(idx: np.ndarray, ok: np.ndarray, sector: np.ndarray, size: np.ndarray, liq: np.ndarray, near: int = 12, need: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """每一檔股票的「同類」：同產業、規模和流動性最接近的 near 檔（不含自己）。同產業不到 need 檔就放寬成全母池最接近的。回傳（[n, near] 的池內位置, 有沒有放寬）。"""
    n = len(idx)
    a, b = _pct(np.nan_to_num(size)), _pct(np.nan_to_num(liq))
    d = np.abs(a[:, None] - a) + np.abs(b[:, None] - b)
    np.fill_diagonal(d, 9.0)
    d[:, ~ok] = 9.0
    same = sector[idx][:, None] == sector[idx][None, :]
    loose = (same & (d < 9)).sum(1) < need
    z = np.where(same | loose[:, None], d, 8.0 + d / 10)
    k = min(near, n)
    o = np.argsort(z, axis=1, kind="stable")[:, :k]
    v = np.take_along_axis(z, o, 1)
    first = o[:, :1]
    o = np.where(v < 8, o, first)                                                              # 同產業只有 5～11 檔：用最近的補滿
    if k < near:
        o = np.concatenate([o, np.repeat(first, near - k, 1)], 1)
    return o, loose


def draws(rng, bucket: np.ndarray, n: int) -> np.ndarray:
    """n 組對照籃（同一籃盡量不重複）。bucket＝[席, near] 的欄位編號。"""
    k, m = bucket.shape
    z = bucket[np.arange(k), rng.integers(0, m, (n, k))]
    for _ in range(4):
        s = np.sort(z, 1)
        bad = (s[:, 1:] == s[:, :-1]).any(1)
        if not bad.any():
            break
        z[bad] = bucket[np.arange(k), rng.integers(0, m, (int(bad.sum()), k))]
    return z


def fresh(A, h: str, scores: list, mem: list, i: int, no_new=None, max_sector: int | None = None) -> np.ndarray:
    """A 帳：這一天從零開始買的前八名（不看手上有什麼）。流動性與漲停後不追的規則和正式名單相同。max_sector＝同一個產業最多幾檔（分組見 kosto/chain.cap_group；從高分往下挑，滿了就跳過）。"""
    s, idx = scores[i], mem[i]
    if s is None or not len(idx):
        return np.zeros(0, int)
    ok = (A.M.adv[i, idx] * float(A.cfg["research"]["max_participation"]) >= A.capital / A.K) & ~A._dtop[i, idx]
    if no_new is not None:
        ok &= ~no_new[i, idx]
    o = np.argsort(-np.where(ok, s, -np.inf), kind="stable")[: int(ok.sum())]
    if not max_sector:
        return idx[o[: A.K]]
    cnt, pk = {}, []
    for j in idx[o].tolist():
        g = int(A.cap_ix[j])
        if cnt.get(g, 0) < max_sector:
            cnt[g] = cnt.get(g, 0) + 1
            pk.append(j)
        if len(pk) >= A.K:
            break
    return np.array(pk, int)


def lineup(A, h: str, ids=MAIN, first: int | None = None) -> dict:
    """參加盲走的模型。固定權重的從母池一開始就能跑（first）；要學習的（B0R、LEAGUE、ORTHO）要等兩年訓練資料。
    acc＝B 帳用的分數：所有模型同一天開始，才能互相比。"""
    from .rc20 import entrants
    E = {k: v for k, v in entrants(A, h, light=True).items() if k in ids}
    for k, w in SIMPLE.items():
        if k in ids and set(w) <= set(A.ix):
            E[k] = {"scores": A.linear(h, w), "w": w}
    st = A.start
    for k, e in E.items():
        e["acc"] = e["scores"]
        if isinstance(e.get("w"), dict) and first is not None and first < st:
            try:
                A.start = first
                e["scores"] = A.linear(h, e["w"])
            finally:
                A.start = st
    return {k: E[k] for k in ids if k in E}


def run(A, phase: int = 0, n_ctrl: int = 1000, ids=MAIN, hs=HS, log=lambda *_: None, cost: L.Cost | None = None) -> dict:
    """一個換股起點的完整盲走。回傳 {cohort, seats, pool, deciles, nav, stats}。"""
    M, F = A.M, None
    rows, seats, pool, dec, navs, stat = [], [], [], [], {}, []
    F = Fwd(M, A.capital, A.K, cost or A.cost, hs)
    days, sig = M.days, pd.DatetimeIndex(A.B.sig_dates)
    st = states(M.br, A.pos)
    size = np.log(np.where(np.nan_to_num(np.asarray(A.B.a["MCAP"], float)) > 0, np.asarray(A.B.a["MCAP"], float), np.nan)) if "MCAP" in A.B.a else M.adv
    for h in A.pool:
        mem, _ = A.Z(h)
        first = next((i for i, m in enumerate(mem) if len(m) >= 30), A.S)
        E = lineup(A, h, ids, first)
        rng = np.random.default_rng([SEED, phase, W.HZ.index(h)])
        for i in range(first, A.S):
            idx = mem[i]
            if F.entry[i] < 0 or len(idx) < 30:
                continue
            ok = (M.adv[i, idx] * float(A.cfg["research"]["max_participation"]) >= A.capital / A.K) & ~A._dtop[i, idx]
            bk, loose = buckets(idx, ok, A.sector, size[i, idx], M.adv[i, idx])
            V = F.seat[:, i][:, idx]                                                              # [H, 池]
            done = np.isfinite(F.bench[:, i])
            ew = np.where(done, np.nanmean(np.where(np.isfinite(V), V, 0.0), axis=1), np.nan)
            g = F.gross[:, i][:, idx] - 1
            rk = np.stack([_pct(g[q]) if done[q] else np.full(len(idx), np.nan) for q in range(len(hs))])
            P = {"phase": phase, "date": sig[i], "h": h, "j": idx, "ok": ok, "relaxed": loose, "buyable": F.fill[i, idx], **{f"net{H}": F.net[q, i, idx] for q, H in enumerate(hs)}}
            for k, e in E.items():
                s = e["scores"][i]
                if s is None:
                    continue
                pk = fresh(A, h, e["scores"], mem, i, (e.get("kw") or {}).get("no_new"), (e.get("kw") or {}).get("max_sector"))
                at = np.searchsorted(idx, pk)
                b = F.basket(i, pk)
                r = {"phase": phase, "i": i, "date": sig[i], "entry": days[F.entry[i]], "state": int(st[i]), "h": h, "model": k, "n": len(pk), "filled": int(F.fill[i, pk].sum()), "relaxed": int(loose[at].sum()) if len(pk) else 0}
                if len(pk):
                    z = V[:, draws(rng, bk[at], n_ctrl)].sum(2) / A.K                              # [H, n_ctrl]
                    with np.errstate(invalid="ignore"):
                        cm, cp = z.mean(1), (z < b[:, None]).mean(1) + .5 * (z == b[:, None]).mean(1)
                else:
                    cm = cp = np.full(len(hs), np.nan)
                sr = _pct(s)
                P[f"s|{k}"] = sr.astype(np.float32)
                o = np.argsort(-np.where(ok, s, -np.inf), kind="stable")
                net9 = V[:, o[8:24]]
                for q, H in enumerate(hs):
                    if not done[q]:
                        r |= {f"ret{H}": np.nan}
                        continue
                    ic = float(np.corrcoef(sr, rk[q])[0, 1]) if np.std(rk[q]) > 0 else np.nan
                    top = rk[q] >= .9
                    r |= {f"ret{H}": float(b[q]), f"b{H}": float(F.bench[q, i]), f"ew{H}": float(ew[q]), f"cm{H}": float(cm[q]), f"cp{H}": float(cp[q]), f"ic{H}": ic, f"n9_{H}": float(np.nanmean(net9[q])) if net9.shape[1] else np.nan,
                          f"hit{H}": float(top[at].mean()) if len(pk) else np.nan, f"base{H}": float(top.mean())}
                    if H == A.H[h]:
                        d10 = np.minimum((sr * 10).astype(int), 9)
                        dec.append({"phase": phase, "date": sig[i], "h": h, "model": k, **{f"d{c}": float(np.nanmean(V[q][d10 == c]) - F.bench[q, i]) if (d10 == c).any() else np.nan for c in range(10)}})
                rows.append(r)
                for a, j in enumerate(pk):
                    seats.append((phase, i, h, k, a + 1, j, float(s[at[a]]), float(sr[at[a]]), bool(F.fill[i, j]), *(float(F.net[q, i, j]) if F.fill[i, j] else np.nan for q in range(len(hs))), *(int(F.exit[q, i, j]) for q in range(len(hs)))))
            pool.append(pd.DataFrame(P))
        for k, e in E.items():                                                                    # B 帳：連續資金
            x = A.play(h, A.plan(h, e["acc"], mem, **(e.get("kw") or {}))[0])
            nm = f"{h}|{k}|{phase}"
            navs[nm] = pd.Series(x["nav"], index=x["days"])
            stat.append({"phase": phase, "h": h, "model": k, "from": str(x["days"][0].date()), **L.stats(x), "min_cash": x["min_cash"]})
        b = L.buy_hold(M, A.start, A.capital, A.cost)
        navs[f"{h}|0050|{phase}"] = pd.Series(b["nav"], index=b["days"])
        stat.append({"phase": phase, "h": h, "model": "0050", "from": str(b["days"][0].date()), **L.stats(b), "min_cash": 0.0})
        log(f"  盲走 起點 {phase} {h}：{sum(1 for r in rows if r['h'] == h)} 筆（{len(E)} 個模型 × 交易日）")
    sc = ["phase", "i", "h", "model", "slot", "j", "score", "pct", "filled", *[f"net{H}" for H in hs], *[f"x{H}" for H in hs]]
    S = pd.DataFrame(seats, columns=sc)
    if len(S):
        S["ticker"] = np.array(M.tickers)[S["j"].to_numpy()]
        S["date"], S["entry"] = sig[S["i"].to_numpy()], days[F.entry[S["i"].to_numpy()]]
        for H in hs:
            x = S[f"x{H}"].to_numpy()
            S[f"exit{H}"] = pd.to_datetime(np.where(x >= 0, days.values[np.maximum(x, 0)], np.datetime64("NaT")))
            S[f"late{H}"] = np.where(x >= 0, x - (F.entry[S["i"].to_numpy()] + H), -1)
        S = S.drop(columns=[f"x{H}" for H in hs])
    P = pd.concat(pool, ignore_index=True) if pool else pd.DataFrame()
    if len(P):
        P["ticker"] = np.array(M.tickers)[P["j"].to_numpy()]
    return {"cohort": pd.DataFrame(rows), "seats": S, "pool": P, "deciles": pd.DataFrame(dec), "nav": navs, "stats": pd.DataFrame(stat), "days": days}
