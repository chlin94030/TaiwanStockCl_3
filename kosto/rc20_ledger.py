"""v3.54.0 逐單帳本引擎（RC20 第 7.1、7.2 節）。所有候選模型、對照與壓力都走這一個引擎，差別只在「想買什麼」。

時序：第 t 天收盤後決定 → t+1 開盤成交 → 持有 H 個交易日 → 開盤換股。資金分 H/5 批，還沒輪到的批次是現金。
先決定每一席的預算，再看買不買得到：
  買不到（漲停、停牌、超過可成交量）→ 那一席的錢留現金，不分給別席、不換第九名。
  賣不掉（跌停、停牌）→ 股票繼續留著承擔損益，錢沒回來之前不能用；之後第一個能賣的開盤賣掉。
成本逐筆算：手續費（有低消、元以下捨去）、賣出稅、半個價差（升降單位的一半，最低 5 基點）、市場衝擊（日波動 × √(這一筆 ÷ 20 日均量)）。
v3.55.0（RC21）四件事：
  · 現金不能是負的：買進前用同一套成本公式試算，縮股數後再算一次，直到付得起。以前用估計成本，人工案例會透支 1,568 元。
  · 零股還是整張要講清楚：lot＝1 是零股（以前就是，文件卻寫「整股」），lot＝1000 是整張。零股另外撮合（2026-12-07 起第一次撮合提前到 09:00，之前是 09:10；2020-10-26 以前沒有盤中零股），掛單比較薄，所以價差算兩倍（odd）。
  · 賣出也有量的上限（exit_participation）；超過的留到下一個能賣的開盤，一天賣一點。
  · 每一批的最低現金記在 min_cash，測試要求永遠 ≥ 0。
壓力測試固定同一批買賣、時間與比例，只放大成本：滑價與衝擊 1.5 倍、2 倍、每邊再加 25 基點。多付的錢當天從淨值裡扣掉（部位等比例變小），
所以每一天、每一段的壓力報酬都不會比基準好。
行情用含息總報酬（除權息以參考價還原）；現金股利視為當天再投入、不另扣所得稅與補充保費，這是和真實帳戶的已知差別。
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

MODES = ("base", "s15", "s20", "plus50")
MODE_ZH = {"base": "一般成本", "s15": "滑價與衝擊 1.5 倍", "s20": "滑價與衝擊 2 倍", "plus50": "每邊再加 25 基點"}


@dataclass(frozen=True)
class Cost:
    fee: float = 0.001425 * 0.6
    min_fee: float = 20.0                    # 每筆低消（元）；換成自己券商的條件
    tax: float = 0.003
    etf_tax: float = 0.001
    floor: float = 0.0005                    # 半個價差的下限
    ticks: float = 0.5                       # 半個價差＝幾個升降單位
    impact: float = 1.0                      # 平方根衝擊的係數
    etf_slip: float = 0.0005
    participation: float = 0.01              # 一筆最多吃掉 20 日均量的比例（買進）
    exit_participation: float = 0.05         # 賣出一天最多吃掉的比例；要出得掉，所以比買進寬
    lot: int = 1                             # 1＝零股，1000＝整張
    odd: float = 2.0                         # 零股的價差倍數（另外撮合、比較薄）；整張不用


LEGACY = Cost(min_fee=0.0, floor=0.001, ticks=0.0, impact=0.0, participation=1.0, exit_participation=1e9, odd=1.0)          # 3.53.0 以前的口徑：個股來回 67.1 基點、0050 來回 37.1 基點
_TICK_P, _TICK = np.array([10, 50, 100, 500, 1000.0]), np.array([.01, .05, .1, .5, 1.0, 5.0])


def tick(px: np.ndarray) -> np.ndarray:
    return _TICK[np.searchsorted(_TICK_P, np.asarray(px, float), side="right")]


@dataclass
class Market:
    """從研究資料包取出引擎要的陣列（只讀）。"""
    R: np.ndarray
    OC: np.ndarray
    GAP: np.ndarray
    buy: np.ndarray
    sell: np.ndarray
    px: np.ndarray                           # [S, N] 名單日收盤（原始價，算股數用）
    adv: np.ndarray                          # [S, N] 20 日均成交金額
    vol: np.ndarray                          # [S, N] 60 日日波動
    br: np.ndarray
    boc: np.ndarray
    bgap: np.ndarray
    pos: np.ndarray
    days: pd.DatetimeIndex
    tickers: list

    @classmethod
    def of(cls, B) -> "Market":
        from .benchwin import arrays
        from .seatbook import tradable_arrays
        T, b = tradable_arrays(B), arrays(B)
        with np.errstate(invalid="ignore"):
            boc = np.where(np.isfinite(b["oc"]), b["oc"], b["r"])                          # 沒有 0050 開盤價的日子退回收盤對收盤
        bgap = (1 + b["r"]) / (1 + boc) - 1
        v = np.asarray(B.a["VOL60"], float)
        return cls(np.asarray(T["R"], float), np.nan_to_num(T["OC"]), np.nan_to_num(T["GAP"]), np.asarray(T["buy"], bool), np.asarray(T["sell"], bool), np.asarray(B.a["CLOSE"], float), np.nan_to_num(np.asarray(B.a["CAP"], float)),
                   np.where(np.isfinite(v) & (v > 0), v, 0.03), np.asarray(b["r"], float), boc, bgap, np.asarray(B.sig_pos, int), pd.DatetimeIndex(B.days), list(B.tickers))

    def harsher(self, drop: float = -0.05, wait: int = 3) -> "Market":
        """極端情境：0050 單日跌 5% 以上的那天起連續 wait 個交易日，個股開盤都賣不掉。"""
        bad = np.convolve((self.br <= drop).astype(int), np.ones(wait, int))[: len(self.br)] > 0
        s = self.sell.copy()
        s[bad] = False
        return replace(self, sell=s)

    def thinner(self, k: float = 0.5) -> "Market":
        return replace(self, adv=self.adv * k)


def simulate(M: Market, plans: list, H: int, step: int = 5, start: int = 0, capital: float = 1_000_000.0, cost: Cost = Cost(), band: float = 0.0, log: bool = False, delay: int = 0) -> dict:
    """plans[i]＝None（整批現金）或 (股票欄位陣列, 目標權重陣列, 0050 權重)；權重是那一批資金的比例，合計 ≤ 1，沒寫到的是現金。
    band＝已持有的股票，目標和現值差不到這個比例就不動（不為了小調整付成本）。delay＝晚幾天成交。"""
    S, D, nt = len(M.pos), len(M.br), max(1, H // step)
    e0 = int(M.pos[start]) + 1 + delay
    nav, extra = np.zeros(D), {m: np.zeros(D) for m in MODES[1:]}
    stock, etf_v = np.zeros(D), np.zeros(D)
    c = {k: 0.0 for k in ("fee", "tax", "spread", "impact")}
    n = {k: 0 for k in ("orders", "seats", "unfilled", "partial", "late_sell")}
    traded, idle, rows, low, tday = 0.0, np.zeros(D), [], np.inf, np.zeros(D)
    add = rows.append
    wide = cost.odd if cost.lot == 1 else 1.0

    def fee(a):
        return max(np.floor(a * cost.fee), cost.min_fee) if a > 0 and cost.min_fee > 0 else a * cost.fee

    def quote(i, j, amt, sell):
        """一筆要付多少（手續費、稅、價差、衝擊）；只算、不入帳。j＝-1 是 0050。"""
        f = fee(amt)
        if j < 0:
            return f, (amt * cost.etf_tax if sell else 0.0), amt * cost.etf_slip, 0.0
        p = M.px[i, j]
        return (f, amt * cost.tax if sell else 0.0, amt * wide * max(cost.floor, cost.ticks * float(tick(p)) / p if cost.ticks and p > 0 else 0.0),
                amt * cost.impact * M.vol[i, j] * np.sqrt(amt / M.adv[i, j]) if cost.impact and M.adv[i, j] > 0 else 0.0)

    def pay(d, i, j, amt, sell, k, why=""):
        """一筆成交入帳，回傳成本（元）。賣出的錢不夠付低消時（只剩幾塊錢的碎股），收入剛好抵掉成本，不會倒貼。"""
        nonlocal traded
        f, t, sp, im = quote(i, j, amt, sell)
        if sell and f + t + sp + im > amt:
            f, t, sp, im = amt, 0.0, 0.0, 0.0
        c["fee"] += f; c["tax"] += t; c["spread"] += sp; c["impact"] += im
        n["orders"] += 1
        traded += amt
        tday[d] += amt
        extra["s15"][d] += .5 * (sp + im)
        extra["s20"][d] += sp + im
        extra["plus50"][d] += .0025 * amt
        if log:
            add((d, i, k, j, "賣" if sell else "買", amt, f, t, sp, im, "成交", why))
        return f + t + sp + im

    def whole(a, p):
        """金額 → 買得起的股數（照 lot 取整）的金額。沒有價格的退回金額本身。"""
        return np.floor(a / (p * cost.lot) + 1e-9) * p * cost.lot if p > 0 and np.isfinite(p) else a
    for k in range(nt):
        cash, js, val, ev = capital / nt, np.zeros(0, int), np.zeros(0), 0.0
        first = int(M.pos[start + k]) + 1 + delay if start + k < S else D
        nav[e0:min(first, D)] += cash
        idle[e0:min(first, D)] += cash
        for i in range(start + k, S, nt):
            e = int(M.pos[i]) + 1 + delay
            if e >= D:
                break
            x = min(int(M.pos[i + nt]) + 1 + delay, D) if i + nt < S else D
            vo, eo = val * (1 + M.GAP[e, js]) if len(js) else val, ev * (1 + M.bgap[e])
            V = cash + vo.sum() + eo
            pl = plans[i]
            tj, tw, te = pl if pl is not None else (np.zeros(0, int), np.zeros(0), 0.0)
            tgt = dict(zip((int(j) for j in tj), (float(w) * V for w in tw)))
            now = dict(zip((int(j) for j in js), (float(v) for v in vo)))
            late = {}
            # 先賣
            for j, v in list(now.items()):
                g = tgt.get(j, 0.0)
                if v - g <= max(1e-9, band * g if g > 0 else 0.0):
                    continue
                if not M.sell[e, j]:
                    n["late_sell"] += 1
                    if g == 0:
                        late[j] = v
                    if log:
                        add((e, i, k, j, "賣", v - g, 0.0, 0.0, 0.0, 0.0, "賣不掉", "跌停或沒有成交；下一個能賣的開盤再賣" if g == 0 else "跌停或沒有成交；這次不減碼"))
                    continue
                a = v - g
                cap = cost.exit_participation * M.adv[i, j] if M.adv[i, j] > 0 else a
                if a > cap * (1 + 1e-9):
                    a = cap
                    if g == 0:                                                      # 一天賣不完：剩下的之後每天賣一點
                        late[j] = v - a
                cash += a - pay(e, i, j, a, True, k, "超過可成交量，分天賣" if a < v - g else "")
                if g == 0 and j not in late:
                    del now[j]
                else:
                    now[j] = v - a
            want = te * V
            if eo - want > max(1.0, band * want):
                a = eo - want
                cash += a - pay(e, i, -1, a, True, k)
                eo = want
            # 再買：每一席的預算先定好；股數取整、量不能超過可成交比例、錢不夠就等比例縮小
            buys, miss = [], 0.0
            for j, g in tgt.items():
                n["seats"] += 1
                a = g - now.get(j, 0.0)
                if a <= max(1e-9, band * g if j in now else 0.0):
                    continue
                if not M.buy[e, j]:
                    n["unfilled"] += 1
                    miss += a
                    if log:
                        add((e, i, k, j, "買", a, 0.0, 0.0, 0.0, 0.0, "沒買到", "漲停或沒有成交；這一席留現金"))
                    continue
                cap = cost.participation * M.adv[i, j]
                p = M.px[i, j] * (1 + M.GAP[e, j])
                q = min(a, cap)
                q = whole(q, p)
                if q < min(a, cap) and q <= 0:
                    n["unfilled"] += 1
                    miss += a
                    if log:
                        add((e, i, k, j, "買", a, 0.0, 0.0, 0.0, 0.0, "沒買到", "預算買不到一股" if cost.lot == 1 else "預算買不到一張"))
                    continue
                if cap < a:
                    n["partial"] += 1
                buys.append((j, q, "超過可成交量，只買一部分" if cap < a else ""))
            eb = max(0.0, want - eo)
            eb = eb if eb > max(1.0, band * want if eo > 0 else 0.0) else 0.0
            need = sum(q for _, q, _ in buys) + miss + eb                         # 沒買到的那幾席也算在預算裡：別席不會因此多買
            guess = need * (1 + cost.fee + max(cost.floor, .002)) + cost.min_fee * (len(tgt) + 1)
            f = min(1.0, max(0.0, cash) / guess) if guess > 0 else 1.0
            px1 = [M.px[i, j] * (1 + M.GAP[e, j]) for j, _, _ in buys]
            for _ in range(60):                                                  # 用真正的成本再算一次；付不起就再縮，縮到付得起
                q1 = [whole(q * f if f < 1 else q, p) for (_, q, _), p in zip(buys, px1)]
                e1 = eb * f if eb * f > 1 else 0.0
                bill = sum(q + sum(quote(i, j, q, False)) for (j, _, _), q in zip(buys, q1) if q > 0) + (e1 + sum(quote(i, -1, e1, False)) if e1 else 0.0)
                if bill <= max(0.0, cash) + 1e-9:
                    break
                f *= min(.9999, max(0.0, cash) / bill)
            else:
                q1, e1 = [0.0] * len(buys), 0.0
            for (j, _, why), q in zip(buys, q1):
                if q <= 0:
                    n["unfilled"] += 1
                    if log:
                        add((e, i, k, j, "買", 0.0, 0.0, 0.0, 0.0, 0.0, "沒買到", "扣掉成本後，預算買不到最小單位"))
                    continue
                cash -= q + pay(e, i, j, q, False, k, why)
                now[j] = now.get(j, 0.0) + q
            if e1:
                cash -= e1 + pay(e, i, -1, e1, False, k)
                eo += e1
            low = min(low, cash)
            # 持有到下一次換股：開盤成交 → 當天收盤 → 逐日收盤
            js = np.fromiter(now, int, len(now))
            v0 = np.fromiter(now.values(), float, len(now))
            L = x - e
            if len(js):
                P = np.empty((L, len(js)))
                P[0] = 1 + M.OC[e, js]
                P[1:] = 1 + M.R[e + 1: x, js]
                P = np.cumprod(P, axis=0) * v0
            else:
                P = np.zeros((L, 0))
            cs = np.full(L, cash)
            gone = np.zeros(len(js), bool)
            for m, j in enumerate(js):
                if int(j) in late:
                    cap = cost.exit_participation * M.adv[i, j] if M.adv[i, j] > 0 else np.inf
                    for d in range(e + 1, x):
                        if not M.sell[d, j]:
                            continue
                        v = P[d - e - 1, m] * (1 + M.GAP[d, j])
                        a = v if v <= cap * (1 + 1e-9) else cap
                        cs[d - e:] += a - pay(d, i, int(j), a, True, k, "延後賣出")
                        P[d - e:, m] *= 1 - a / v if v > 0 else 0.0
                        if a >= v * (1 - 1e-12):
                            P[d - e:, m] = 0.0
                            gone[m] = True
                            break
            be = np.empty(L)
            be[0], be[1:] = 1 + M.boc[e], 1 + M.br[e + 1: x]
            be = eo * np.cumprod(be)
            sv = P.sum(1)
            nav[e:x] += cs + sv + be
            stock[e:x] += sv
            etf_v[e:x] += be
            idle[e:x] += cs
            cash, ev = float(cs[-1]), float(be[-1])
            low = min(low, cash)
            js, val = js[~gone], P[-1][~gone]
    ix = np.arange(e0, D)
    base = nav[ix] / capital
    out = {"nav": base, "e0": e0, "days": M.days[ix], "modes": {m: base * np.cumprod(1 - extra[m][ix] / np.maximum(nav[ix], 1e-9)) for m in MODES[1:]}, "cost": {k: v / capital for k, v in c.items()}, "traded": traded / capital, "n": n,
           "stock": float((stock[ix] / np.maximum(nav[ix], 1e-9)).mean()) if len(ix) else 0.0, "etf": float((etf_v[ix] / np.maximum(nav[ix], 1e-9)).mean()) if len(ix) else 0.0, "idle": float((idle[ix] / np.maximum(nav[ix], 1e-9)).mean()) if len(ix) else 0.0,
           "traded_d": tday[ix] / capital, "capital": capital, "min_cash": float(low) if np.isfinite(low) else capital / nt}
    if log:
        t = pd.DataFrame(rows, columns=["d", "i", "批次", "j", "方向", "金額", "手續費", "稅", "價差", "衝擊", "狀態", "原因"])
        t.insert(0, "成交日", [str(M.days[d].date()) for d in t["d"]])
        t.insert(1, "名單日", [str(M.days[M.pos[i]].date()) for i in t["i"]])
        t.insert(2, "代號", ["0050" if j < 0 else M.tickers[j] for j in t["j"]])
        out["orders"] = t
    return out


def buy_hold(M: Market, start: int, capital: float = 1_000_000.0, cost: Cost = Cost(), delay: int = 0) -> dict:
    """同一筆錢第一天全部買 0050、放著。"""
    e0 = int(M.pos[start]) + 1 + delay
    D = len(M.br)
    f = max(np.floor(capital * cost.fee), cost.min_fee) if cost.min_fee > 0 else capital * cost.fee
    sp = capital * cost.etf_slip
    g = np.empty(D - e0)
    g[0], g[1:] = 1 + M.boc[e0], 1 + M.br[e0 + 1:]
    nav = (1 - (f + sp) / capital) * np.cumprod(g)
    return {"nav": nav, "e0": e0, "days": M.days[e0:], "modes": {"s15": nav * (1 - .5 * sp / capital), "s20": nav * (1 - sp / capital), "plus50": nav * (1 - .0025)}, "cost": {"fee": f / capital, "tax": 0.0, "spread": sp / capital, "impact": 0.0}, "traded": 1.0,
            "n": {"orders": 1, "seats": 0, "unfilled": 0, "partial": 0, "late_sell": 0}, "traded_d": np.r_[1.0, np.zeros(D - e0 - 1)], "stock": 0.0, "etf": 1.0, "idle": 0.0, "capital": capital, "min_cash": 0.0}


def staged(M: Market, H: int, step: int, start: int, **kw) -> dict:
    """和模型同樣分批進場的 0050：比較時不會因為建倉快慢占便宜。"""
    pl = [(np.zeros(0, int), np.zeros(0), 1.0)] * len(M.pos)
    return simulate(M, pl, H, step, start, band=kw.pop("band", 9.0), **kw)


def rets(x: dict, mode: str = "base") -> np.ndarray:
    v = x["nav"] if mode == "base" else x["modes"][mode]
    return np.diff(np.r_[1.0, v]) / np.r_[1.0, v[:-1]]


def stats(x: dict, bench: dict | None = None) -> dict:
    """一條路徑的完整成績：期間累計、年化、波動、最大回撤與修復天數、最差 5% 日平均、成本、換手、成交率。"""
    r = rets(x)
    n = max(len(r), 1)
    w = np.r_[1.0, x["nav"]]
    pk = np.maximum.accumulate(w)
    under = w < pk - 1e-12
    run = best = 0
    for u in under:
        run = run + 1 if u else 0
        best = max(best, run)
    yr = n / 245
    lg = np.log1p(np.maximum(r, -.999999))
    out = {"days": int(len(r)), "start": str(x["days"][0].date()), "end": str(x["days"][-1].date()), "total": float(w[-1] - 1), "cagr": float(np.expm1(245 * lg.mean())), "log_yr": float(245 * lg.mean()), "vol": float(r.std(ddof=1) * np.sqrt(245)) if n > 2 else np.nan,
           "mdd": float(1 - (w / pk).min()), "underwater_days": int(best), "es5": float(-np.sort(r)[: max(1, int(np.ceil(.05 * n)))].mean()), "cost_yr": float(sum(x["cost"].values()) / yr / max(np.mean(x["nav"]), 1e-9)), "turnover_yr": float(x["traded"] / 2 / yr / max(np.mean(x["nav"]), 1e-9)),
           "fill": float(1 - x["n"]["unfilled"] / max(x["n"]["seats"], 1)) if x["n"]["seats"] else None, "late_sell": int(x["n"]["late_sell"]), "stock": x["stock"], "etf": x["etf"], "idle": x["idle"], **{f"cost_{k}": float(v / yr / max(np.mean(x["nav"]), 1e-9)) for k, v in x["cost"].items()}}
    out["sharpe"] = float(out["log_yr"] / out["vol"]) if out["vol"] and np.isfinite(out["vol"]) and out["vol"] > 0 else np.nan
    if bench is not None:
        b = np.log1p(rets(bench))
        d = lg - b[-len(lg):]
        out |= {"vs_log_yr": float(245 * d.mean()), "te": float(d.std(ddof=1) * np.sqrt(245)) if n > 2 else np.nan}
        out["ir"] = float(out["vs_log_yr"] / out["te"]) if out["te"] and out["te"] > 0 else np.nan
    for m in MODES[1:]:
        q = rets(x, m)
        out[f"log_yr_{m}"] = float(245 * np.log1p(np.maximum(q, -.999999)).mean())
    return out
