"""v3.49.6 重播引擎（取代 3.49.5 的 ledger.replay；RC13 第 3、9、10 頁與另一份審查第 4 點）。

與 3.49.5 的差別（每一條都是上一版的錯）
· 股數在開盤前就決定：只用前一日收盤（除權息日用交易所盤前公布的參考價）與自己掛出的限價。上一版用「還沒發生的開盤價」回推股數，是前視。
· 每個批次只能動用自己的現金。上一版續抱批次可以多用別批的現金。
· 先按帳戶合併買賣差額，批次之間記 INTERNAL_TRANSFER，不收費稅；只有淨額送出委託。
· 成交價一定是合法升降單位，而且至少比開盤價差一檔（100 元的股票一檔就是 0.5%，比原本假設的 0.1% 滑價貴；實際平均滑價列在 slip_bps）；漲跌停用當日參考價計算，鎖住的判準有兩種並列：
    lock="open"   開盤價＝漲停（跌停）就當成整天買（賣）不到，較保守，預設
    lock="allday" 開高低都等於漲停（跌停）才算鎖死；曾打開則以漲停（跌停）價成交
· 賣不掉的部位留在原批次，繼續占用資金與風險，直到能賣為止；新批只能用剩下的額度。
· 公司行動來自公司行動表。只有參考價、沒有類別的除權息一律列「未解」，不猜是現金還是股票。
· 批次排程固定（起點＋k×間隔），不再「每有一份名單就換一批」。3.49.5 的指令檔把每天封存的名單輪流塞進 4 批，中線實際只抱 4 天。
· 續抱且差額在 no-trade 帶內就不動，避免為幾股付 20 元低消。
· 近 500 個交易日以外沒有真實開高低價：integrity＝SYNTHETIC_CLOSE_ONLY，預設拒絕重播，也不與真實區段合併。
本引擎輸出的是「試算」，不是實際成交，也不是 B1b（B1b 要連股票池與資料時點一起重建）。

v3.49.7（RC14 第 13 頁的反例，每一條先寫成失敗的測試再修）
· 名單依證券代號配對權重。缺行情的標的保留原權重當現金並記「缺件」，不再把剩下的檔放大；on_unknown="reject" 則整批不買。權重長度不符、重複代號、負數、合計超過 1 一律拒收，不代為修補。
· 回撤的峰值序列包含起始淨值 1。成交量缺件＝容量未知（不是無限大），成績降為「僅供參考」。
· 封存的空名單（合法空手）、沒有產生、來源故障、權重不符分開記；排程起點固定保存，舊紀錄被截掉也不漂移。
· 零股是另一個委託簿：價格、成交與否分開算。2026-12-07 之前盤中零股 09:10 才第一次撮合，拿不到整股開盤價 → 多加一檔並標示「代理價」。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd

from .books import LOT, Books, Fees, cents, day_str, tick

BENCH = "0050"


@dataclass
class Market:
    days: list
    tickers: list
    O: np.ndarray
    H: np.ndarray
    L: np.ndarray
    C: np.ndarray
    AMT20: np.ndarray                              # 前 20 日平均成交金額（元；第 i 列只用到第 i−1 日）
    REF: np.ndarray                                # 當日參考價（盤前公布；沒有公司行動＝前收）
    corp: list = field(default_factory=list)       # [{day, ticker, action, …}]
    unresolved: list = field(default_factory=list)
    etf: frozenset = frozenset({BENCH})
    integrity: str = "OHLC"
    depth: dict = field(default_factory=dict)      # v3.49.7 選填：(日期, 代號) → {"ask_vol", "bid_vol"}（開盤時對手價掛量，張）。有就用它判定鎖死，比只看開高低更準

    def __post_init__(self):
        self.ix = {t: j for j, t in enumerate(self.tickers)}
        self.di = {d: i for i, d in enumerate(self.days)}

    def subset(self, tickers) -> "Market":
        keep = [t for t in self.tickers if t in set(tickers) | {BENCH}]
        j = [self.ix[t] for t in keep]
        s = set(keep)
        return replace(self, tickers=keep, O=self.O[:, j], H=self.H[:, j], L=self.L[:, j], C=self.C[:, j], AMT20=self.AMT20[:, j], REF=self.REF[:, j],
                       corp=[c for c in self.corp if c["ticker"] in s], unresolved=[u for u in self.unresolved if u["ticker"] in s])


def make_market(days, tickers, O, H, L, C, vol_shares=None, ref=None, corp=None, unresolved=None, etf=(BENCH,), integrity="OHLC") -> Market:
    O, H, L, C = (np.where(np.asarray(x, float) > 0, np.asarray(x, float), np.nan) for x in (O, H, L, C))
    last = pd.DataFrame(C).ffill().to_numpy()
    prev = np.full_like(C, np.nan)
    prev[1:] = last[:-1]
    REF = np.where(np.isfinite(ref), ref, prev) if ref is not None else prev
    if vol_shares is None:
        amt = np.full_like(C, np.nan)              # v3.49.7：沒有成交量＝容量未知，不可當成無限大
    else:
        a = pd.DataFrame(np.asarray(vol_shares, float) * C)
        amt = a.rolling(20, min_periods=5).mean().shift(1).to_numpy()
    return Market([day_str(d) for d in days], [str(t) for t in tickers], O, H, L, C, amt, REF, corp or [], unresolved or [], frozenset(etf), integrity)


def market_from_bundle(B, tickers=None) -> Market:
    """研究資料包 → 市場資料（只取有真實開高低收的近 500 日）。0050 用 ETF 開盤／收盤。公司行動取自 meta["corp"]；只有參考價的列「未解」。"""
    need = ("Q_O", "Q_H", "Q_L", "Q_C")
    if any(k not in B.a for k in need) or "q_days" not in B.meta:
        raise ValueError("資料包沒有原始開高低收（Q_*），無法重播；SYNTHETIC_CLOSE_ONLY 不可當成交價")
    days = [day_str(d) for d in B.meta["q_days"]]
    tix = [str(t) for t in B.tickers]
    O, H, L, C = (np.asarray(B.a[k], float) for k in need)
    V = np.asarray(B.a["Q_V"], float) * 1000 if "Q_V" in B.a else None
    RF = np.asarray(B.a["Q_RF"], float) if "Q_RF" in B.a else np.full_like(C, np.nan)
    et = [str(x) for x in B.meta.get("etf_tickers") or []]
    if BENCH in et and "ETF_OPEN" in B.a and "ETF_CLOSE" in B.a:
        k = et.index(BENCH)
        ed = {day_str(d): i for i, d in enumerate(B.meta["etf_days"])}
        col = np.array([[B.a["ETF_OPEN"][ed[d], k], B.a["ETF_CLOSE"][ed[d], k], B.a["ETF_AMOUNT"][ed[d], k]] if d in ed else [np.nan] * 3 for d in days], float)
        o, c = col[:, :1], col[:, 1:2]
        O, C = np.hstack([O, o]), np.hstack([C, c])
        H, L = np.hstack([H, np.fmax(o, c)]), np.hstack([L, np.fmin(o, c)])
        RF = np.hstack([RF, np.full_like(o, np.nan)])
        if V is not None:
            V = np.hstack([V, np.where(c > 0, col[:, 2:3] / c, np.nan)])
        tix = tix + [BENCH]
    corp, unresolved = corp_actions(B, days, tix, C, RF)
    m = make_market(days, tix, O, H, L, C, V, RF, corp, unresolved)
    return m.subset(tickers) if tickers else m


def corp_actions(B, days, tix, C, RF) -> tuple[list, list]:
    """meta["corp"]＝[[日期, 代號, 類別(息／權／權息／減資…), 現金, 配股率, 發放日]]。沒有類別而參考價≠前收 → 未解。"""
    di = {d: i for i, d in enumerate(days)}
    out, have = [], set()
    for r in B.meta.get("corp") or []:
        d, t, kind, cash, ratio, pay = (list(r) + [None] * 6)[:6]
        if d not in di or t not in tix:
            continue
        have.add((d, t))
        pd_ = pay or days[min(di[d] + 20, len(days) - 1)]
        if cash:
            out.append({"day": d, "ticker": t, "action": "cash", "per_share": round(float(cash), 6), "pay": max(pd_, d), "pay_assumed": pay is None})
        if ratio:
            out.append({"day": d, "ticker": t, "action": "stock", "ratio": round(float(ratio), 8), "list_day": max(pd_, d)})
    for d, t, c in B.meta.get("etf_divs") or []:
        d = day_str(d)
        if t == BENCH and d in di and (d, t) not in have:
            out.append({"day": d, "ticker": t, "action": "cash", "per_share": float(c), "pay": days[min(di[d] + 20, len(days) - 1)], "pay_assumed": True})
    un = []
    prev = pd.DataFrame(np.where(C > 0, C, np.nan)).ffill().shift(1).to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        hit = np.isfinite(RF) & np.isfinite(prev) & (np.abs(RF / prev - 1) > 0.002)
    for i, j in zip(*np.nonzero(hit)):
        if (days[i], tix[j]) not in have:
            un.append({"day": days[i], "ticker": tix[j], "before": float(prev[i, j]), "ref": float(RF[i, j])})
    return out, un


@dataclass(frozen=True)
class Policy:
    idle: str = "0050"                             # 閒置資金："0050" 或 "cash"；兩者績效不可混用
    lock: str = "open"                             # "open"（保守）或 "allday"
    cap: float = 0.03                              # 買進限價＝參考價 ×(1＋cap) 往下取合法檔位（不超過漲停）
    band: float = 0.20                             # 續抱且差額小於目標的 20% → 不動
    min_trade: float = 0.0                         # 續抱加減碼的最小金額（0＝自動用低消打平點 23,392 元）
    slip_stock: float = 0.001
    slip_etf: float = 0.0005
    participation: float = 0.005                   # 單檔委託金額不超過 20 日均量的 0.5%
    odd: bool = True
    delay: int = 0                                 # 延後幾個交易日才下單（穩健性）
    on_missing: str = "exit"                       # 排程日沒有名單：exit＝到期照出場、不新增；hold＝續抱
    sweep: float = 0.05                            # 閒置現金超過批次淨值 5%（且過低消打平點）才掃進 0050
    on_unknown: str = "cash"                       # 資料裡沒有這一檔：cash＝原權重留現金並記缺件；reject＝整批不買
    unknown_capacity: str = "flag"                 # 成交量未知：flag＝照算但成績列「僅供參考」；skip＝不買
    odd_ticks: int = 1                             # 零股相對整股開盤價的不利檔數（0、1、2 檔都列在壓力表）
    odd_fill: bool = True                          # False＝零股全部不成交的情境
    odd_regime: str = "2026-12-07"                 # 盤中零股與整股同步 09:00 開盤的起始日；之前 09:10 才撮合，再加一檔並標示代理價


class EntryError(ValueError):
    """名單格式不合法（長度不符、重複代號、負權重、合計超過 1）；拒收，不代為修補。"""


def check_entry(e: dict) -> list[tuple[str, float]]:
    """名單 → [(代號, 目標權重)]，依名單順序。沒有給權重＝等權。合計可以小於 1（其餘是名單要求的現金）。"""
    t = [str(x) for x in e.get("tickers") or []]
    if len(set(t)) != len(t):
        raise EntryError(f"{e.get('date')} 名單有重複代號")
    w = e.get("w")
    w = [1.0 / len(t)] * len(t) if w is None and t else [float(x) for x in (w or [])]
    if len(w) != len(t):
        raise EntryError(f"{e.get('date')} 權重 {len(w)} 個、代號 {len(t)} 個，無法配對")
    if any(not math.isfinite(x) or x < 0 for x in w):
        raise EntryError(f"{e.get('date')} 權重含負數或缺值")
    if sum(w) > 1 + 1e-6:
        raise EntryError(f"{e.get('date')} 權重合計 {sum(w):.6f} 超過 1")
    return list(zip(t, w))


def _tick_c(p: float, etf: bool, day: str) -> int:
    return cents(tick(p, etf, day))


def _down(p: float, etf: bool, day: str) -> int:
    t = _tick_c(p, etf, day)
    return int(math.floor(p * 100 / t + 1e-7)) * t


def _up(p: float, etf: bool, day: str) -> int:
    t = _tick_c(p, etf, day)
    return int(math.ceil(p * 100 / t - 1e-7)) * t


def _step(p_c: int, k: int, up: bool, etf: bool, day: str) -> int:
    """從合法價位往上（下）移 k 檔；跨越級距時每一步都用當時的升降單位。"""
    for _ in range(k):
        p_c = p_c + _tick_c(p_c / 100, etf, day) if up else p_c - _tick_c((p_c - 1) / 100, etf, day)
    return p_c


def limits(ref: float, etf: bool, day: str) -> tuple[int, int]:
    """當日漲跌停（分）：參考價 ±10%，往內對齊升降單位。"""
    return _down(ref * 1.1, etf, day), _up(ref * 0.9, etf, day)


def locked(o: float, h: float, low: float, lim_c: int, mode: str, against: float | None = None) -> bool:
    """開盤價是否鎖在漲停（買）或跌停（賣）。against＝對手方掛量（買進看委賣、賣出看委買）；有這個數字時：等於 0 才算鎖死，大於 0 表示當下還有人願意成交。"""
    if not np.isfinite(o):
        return True
    if abs(cents(o) - lim_c) > 0:
        return False
    if against is not None and np.isfinite(against):
        return float(against) <= 0
    return True if mode == "open" else (cents(h) == lim_c and cents(low) == lim_c)


class _Engine:
    def __init__(self, m: Market, capital: float, slots: int, fees: Fees, pol: Policy, name: str):
        self.m, self.pol, self.fees = m, pol, fees
        self.bk = Books(fees, name=name)
        self.slots = [str(s) for s in range(slots)]
        self.pending = {}                          # (slot, ticker) → 賣不掉的股數
        self.log = {"decisions": [], "unfilled": [], "delayed": [], "capacity": [], "cash_cut": [], "transfers": 0, "lock_days": 0,
                    "missing_ticker": [], "capacity_unknown": [], "odd_proxy": 0, "flat": [], "source_fail": [], "rejected": []}
        self.reserve = {}                          # slot → 名單要求或缺件而保留的現金比例（不得掃進 0050）
        self.n = 0
        self.be = fees.min_board * 100 / (float(fees.comm_ppm) / 1e6) / 100      # 低消打平點（元）
        self.capital = capital
        self.slip_paid = self.slip_base = 0.0

    # 可見價：第 i 日開盤前看得到的參考價
    def ref(self, i, t):
        return float(self.m.REF[i, self.m.ix[t]])

    def is_etf(self, t):
        return t in self.m.etf

    def slip(self, t):
        return self.pol.slip_etf if self.is_etf(t) else self.pol.slip_stock

    def held(self, s):
        return {t: n for t, n in self.bk.st.slot_pos[s].items() if n > 0}

    def equity(self, i, s):
        return self.bk.st.slot_cash[s] / 100 + sum(n * self.ref(i, t) for t, n in self.held(s).items())

    def buy_limit(self, i, t):
        day, r, e = self.m.days[i], self.ref(i, t), self.is_etf(t)
        up, _ = limits(r, e, day)
        return min(up, _down(r * (1 + self.pol.cap), e, day))

    def targets(self, i, s, names: list, w: list, ref_id: str) -> dict:
        """開盤前決定每檔目標股數。只用參考價與自己的限價。"""
        eq = self.equity(i, s)
        stuck = sum(n * self.ref(i, t) for (ss, t), n in self.pending.items() if ss == s)
        budget = max(0.0, eq - stuck)
        cur, out = self.held(s), {}
        for t, wi in zip(names, w):
            r = self.ref(i, t)
            if t not in self.m.ix or not np.isfinite(r) or r <= 0:
                self.log["unfilled"].append({"slot": s, "ticker": t, "day": self.m.days[i], "why": "沒有參考價（停牌或無資料）"})
                continue
            lim = self.buy_limit(i, t) / 100
            want = int(budget * wi / (lim * (1 + float(self.fees.comm_ppm) / 1e6)))
            raw = want
            adv = self.m.AMT20[i, self.m.ix[t]]
            if not np.isfinite(adv):
                self.log["capacity_unknown"].append({"slot": s, "ticker": t, "day": self.m.days[i], "want": want, "why": "沒有成交量，容量未知"})
                if self.pol.unknown_capacity == "skip":
                    want = 0
            elif self.pol.participation > 0 and want * r > adv * self.pol.participation:
                want = int(adv * self.pol.participation / r)
                self.log["capacity"].append({"slot": s, "ticker": t, "day": self.m.days[i], "want": raw, "cut_to": want})
            if not self.pol.odd:
                want = want // LOT * LOT
            c = cur.get(t, 0)
            keep = False
            if c and want:
                diff = abs(want - c) * r
                if diff < max(self.pol.band * want * r, self.pol.min_trade or self.be):
                    want, keep = c, True
            out[t] = want
            self.log["decisions"].append({"day": self.m.days[i], "slot": s, "list": ref_id, "ticker": t, "w": wi, "budget": round(budget, 2), "ref_price": r,
                                          "limit": lim, "raw_target": raw, "target": want, "held": c, "kept": keep})
        return out

    def oid(self):
        self.n += 1
        return f"{self.bk.name}-{self.n:06d}"

    def odd_price(self, i, t, buy: bool, lim_c: int, up_c: int, dn_c: int):
        """零股成交價（分）或 None。整股開盤價 ± odd_ticks 檔；制度日之前零股還沒開始撮合，再加一檔並記代理。"""
        if not self.pol.odd_fill:
            return None
        j, e, day = self.m.ix[t], self.is_etf(t), self.m.days[i]
        o, low = self.m.O[i, j], self.m.L[i, j]
        k = self.pol.odd_ticks
        if day < self.pol.odd_regime:
            k += 1
            self.log["odd_proxy"] += 1
        p = min(up_c, _step(_up(o, e, day), k, True, e, day)) if buy else max(dn_c, _step(_down(o, e, day), k, False, e, day))
        if not buy or p <= lim_c:
            return p
        return lim_c if np.isfinite(low) and cents(low) <= lim_c - _tick_c(lim_c / 100, e, day) else None

    def send(self, day, t, side, alloc: dict, limit_c: int, price_c, ref_id, odd_c="same"):
        """一筆淨額委託拆整股與零股各一張、各用自己的成交價；None 代表沒有成交。回傳成交的 {slot: 股數}。"""
        odd_c = price_c if odd_c == "same" else odd_c
        q = sum(alloc.values())
        board = q // LOT * LOT
        left, done = dict(alloc), {s: 0 for s in alloc}
        for qty, odd in ((board, False), (q - board, True)):
            if qty <= 0:
                continue
            part, need = {}, qty
            for s in left:
                x = min(left[s], need)
                if x:
                    part[s] = x
                    left[s] -= x
                    need -= x
            o = self.oid()
            self.bk.order(day, o, t, side, qty, limit_c / 100, odd, self.is_etf(t), part, ref_id)
            pc = odd_c if odd else price_c
            if pc is None:
                self.bk.cancel(day, o, "未成交，保留現金" if side == "B" else "賣不掉，留在原批次")
            else:
                self.bk.fill(day, "F" + o, o, qty, pc / 100)
                op = float(self.m.O[self.m.di[day], self.m.ix[t]])
                if np.isfinite(op) and op > 0:
                    d = (pc / 100 - op) * (1 if side == "B" else -1)
                    self.slip_paid += d * qty
                    self.slip_base += op * qty
                for s, x in part.items():
                    done[s] += x
        return done

    def trade(self, i, sells: dict, buys: dict, ref_id: str):
        """sells/buys：{ticker: {slot: 股數}}。先合併帳戶差額，再送淨額。"""
        m, day, pol = self.m, self.m.days[i], self.pol
        for t in sorted(set(sells) & set(buys)):   # 批次互轉：不收費稅
            j = m.ix[t]
            o = m.O[i, j]
            p = o if np.isfinite(o) else self.ref(i, t)
            for b in list(buys[t]):
                for a in list(sells[t]):
                    q = min(buys[t].get(b, 0), sells[t].get(a, 0), int(max(0, self.bk.st.slot_power(b)) // cents(p)))
                    if a == b or q <= 0:
                        continue
                    self.bk.transfer(day, t, a, b, q, p, key=f"T:{day}:{t}:{a}:{b}")
                    self.log["transfers"] += 1
                    for side, k in ((sells, a), (buys, b)):
                        side[t][k] -= q
                        if side[t][k] <= 0:
                            side[t].pop(k)
        for t in sorted(sells):                    # 先賣
            al = {s: q for s, q in sells[t].items() if q > 0}
            if not al:
                continue
            j, e = m.ix[t], self.is_etf(t)
            r = self.ref(i, t)
            o, h, low = m.O[i, j], m.H[i, j], m.L[i, j]
            if not np.isfinite(r):
                continue
            up, dn = limits(r, e, day)
            if locked(o, h, low, dn, pol.lock, (m.depth.get((day, t)) or {}).get("bid_vol")):
                self.log["lock_days"] += 1
                for s, q in al.items():
                    if (s, t) not in self.pending:
                        self.log["delayed"].append({"slot": s, "ticker": t, "day": day, "shares": q, "why": "停牌／無成交" if not np.isfinite(o) else "開盤跌停"})
                    self.pending[(s, t)] = q
                if np.isfinite(o):
                    self.send(day, t, "S", al, dn, None, ref_id)
                continue
            p = max(dn, _down(o * (1 - self.slip(t)), e, day))
            done = self.send(day, t, "S", al, dn, p, ref_id, self.odd_price(i, t, False, dn, up, dn) if sum(al.values()) % LOT else None)
            for s, q in al.items():
                self.pending.pop((s, t), None)
                if done[s] < q:                    # 零股沒成交：留在原批次，隔天再賣
                    self.pending[(s, t)] = q - done[s]
                    self.log["delayed"].append({"slot": s, "ticker": t, "day": day, "shares": q - done[s], "why": "零股未成交"})
        for t in buys:                             # 再買（依名單順位）
            j, e = m.ix[t], self.is_etf(t)
            r = self.ref(i, t)
            if not np.isfinite(r):
                continue
            lim = self.buy_limit(i, t)
            al = {}
            for s, q in buys[t].items():
                pw = self.bk.st.slot_power(s) - sum(self.bk._need(al.get(x, 0), lim, True) for x in al if x == s)
                q2 = min(q, int(max(0, pw) // lim))
                while q2 > 0 and self._cost(q2, lim) > pw:
                    q2 -= 1 if q2 <= LOT else max(1, min(q2 - LOT, 50))
                if not pol.odd:
                    q2 = q2 // LOT * LOT
                if q2 < q:
                    self.log["cash_cut"].append({"slot": s, "ticker": t, "day": day, "want": q, "cut_to": q2})
                if q2 > 0:
                    al[s] = q2
            if not al:
                continue
            up, dn = limits(r, e, day)
            o, h, low = m.O[i, j], m.H[i, j], m.L[i, j]
            price, odd, why = None, None, ""
            if not np.isfinite(o):
                why = "停牌／沒有成交"
            elif locked(o, h, low, up, pol.lock, (m.depth.get((day, t)) or {}).get("ask_vol")):
                why = "開盤漲停，買不到"
            else:
                p = min(up, _up(o * (1 + self.slip(t)), e, day))
                if p <= lim:
                    price = p
                elif np.isfinite(low) and cents(low) <= lim - _tick_c(lim / 100, e, day):
                    price = lim                    # 開高過限價，盤中有穿價回落 → 以限價成交
                else:
                    why = "開盤高於限價且未回落"
            if price is not None and sum(al.values()) % LOT:
                odd = self.odd_price(i, t, True, lim, up, dn)
            done = self.send(day, t, "B", al, lim, price, ref_id, odd)
            for s, q in al.items():
                if done[s] < q:
                    self.log["unfilled"].append({"slot": s, "ticker": t, "day": day, "shares": q - done[s], "why": why if price is None else "零股未成交"})

    def _cost(self, q, lim):
        b = q // LOT * LOT
        return self.bk._need(b, lim, False) + self.bk._need(q - b, lim, True)

    def sweep(self, i, busy: set):
        """閒置現金掃進 0050：依前一日收盤後看得到的餘額決定，隔日開盤買；當天沒買到的股票不會用同一個開盤價回填 ETF。"""
        if self.pol.idle != BENCH or BENCH not in self.m.ix or not np.isfinite(self.ref(i, BENCH)):
            return {}
        out, lim = {}, self.buy_limit(i, BENCH) / 100
        for s in self.slots:
            if s in busy:
                continue
            free = self.bk.st.slot_power(s) / 100 - self.reserve.get(s, 0.0) * self.equity(i, s)
            if free > max(self.pol.sweep * self.equity(i, s), self.be):
                q = int(free / (lim * (1 + float(self.fees.comm_ppm) / 1e6)))
                if q > 0:
                    out[s] = q
        return out


def replay(m: Market, entries: list, H: int, step: int, capital: float = 1_000_000.0, fees: Fees = Fees(), pol: Policy = Policy(), since: str | None = None,
           until: str | None = None, name: str = "B0R", flows: dict | None = None, start: str | None = None, signal_days: list | None = None) -> dict:
    """entries：[{date, tickers, w?, ref?, state?, why?}]，date＝訊號日（收盤後封存）。批次數＝H／step；第 k 個排程日＝起點＋k×step，輪流換第 k mod 批次數 批。
    start＝第一次正式封存的日子（固定保存）；早於行情資料起點時要給 signal_days（起點以來的全部換股日）才能知道輪到第幾批。
    state：ok／空手（合法，照出場、不新增）／來源故障／權重不符（拒收）；排程日完全沒有紀錄＝未產生。"""
    if m.integrity != "OHLC":
        raise ValueError(f"資料完整性 {m.integrity}：不可當成可成交價重播")
    if H % step:
        raise ValueError("持有天數必須是換股間隔的整數倍")
    slots = H // step
    by, pairs = {}, {}
    for e in entries:
        d = day_str(e["date"])
        if d in by:
            raise EntryError(f"{d} 有兩份名單")
        by[d], pairs[d] = e, check_entry(e)
    sig = sorted(d for d in by if d in m.di)
    E = _Engine(m, capital, slots, fees, pol, name)
    if since:
        lo = next((i for i, d in enumerate(m.days) if d >= day_str(since)), len(m.days))
    else:
        lo = m.di[sig[0]] + 1 if sig else 0
    hi = next((i + 1 for i in range(len(m.days) - 1, -1, -1) if until is None or m.days[i] <= day_str(until)), 0)
    sched = {}
    if start is not None and day_str(start) not in m.di:
        if not signal_days:
            raise ValueError(f"排程起點 {start} 早於行情資料，需要 signal_days 才能接續輪換")
        for k, d in enumerate(x for x in map(day_str, signal_days) if x >= day_str(start)):
            if d in m.di:
                sched[m.di[d] + 1 + pol.delay] = (str(k % slots), d, k)
    elif sig:
        i0 = m.di[day_str(start)] if start is not None else m.di[sig[0]]
        for k, i in enumerate(range(i0, len(m.days), step)):
            sched[i + 1 + pol.delay] = (str(k % slots), m.days[i], k)
    corp = {}
    for c in m.corp:
        corp.setdefault(c["day"], []).append(c)
    un = {(u["day"], u["ticker"]): u for u in m.unresolved}
    hit_un, missing = [], []
    c0 = cents(capital)
    share = {s: c0 // slots + (1 if k < c0 % slots else 0) for k, s in enumerate(E.slots)}
    for n, i in enumerate(range(lo, hi)):
        day = m.days[i]
        for c in corp.get(day, []):
            kw = {k: v for k, v in c.items() if k not in ("day", "ticker", "action", "pay_assumed")}
            E.bk.corp(day, c["ticker"], c["action"], **kw)
        for t in [t for t, q in E.bk.st.pos.items() if q]:
            if (day, t) in un:
                hit_un.append(un[(day, t)])
        if n == 0:
            E.bk.flow(day, capital, slots={s: v / 100 for s, v in share.items()}, key="F0")
        if flows and day in flows and n > 0:
            a = cents(flows[day])
            E.bk.flow(day, flows[day], key=f"FL:{day}", slots={s: (a // slots + (1 if k < a % slots else 0)) / 100 for k, s in enumerate(E.slots)})
        sells, buys, busy, rid = {}, {}, set(), ""
        for (s, t), q in list(E.pending.items()):  # 前幾天賣不掉的，今天再試
            q = min(q, E.held(s).get(t, 0))
            if q > 0:
                sells.setdefault(t, {})[s] = q
            else:
                E.pending.pop((s, t))
        if i in sched:
            s, sd, k = sched[i]
            busy.add(s)
            e = by.get(sd)
            pr = pairs.get(sd, [])
            state = "未產生" if e is None else str(e.get("state") or ("ok" if pr else "空手"))
            lack = [(t, x) for t, x in pr if t not in m.ix]
            for t, x in lack:
                E.log["missing_ticker"].append({"slot": s, "day": day, "list": sd, "ticker": t, "w": x, "why": "行情資料沒有這一檔，原權重留現金"})
            if lack and pol.on_unknown == "reject":
                state = "缺件拒絕"
            if state == "未產生":
                missing.append(sd)
            elif state == "空手":
                E.log["flat"].append(sd)
            elif state == "來源故障":
                E.log["source_fail"].append({"day": sd, "why": e.get("why", "")})
            elif state != "ok":
                E.log["rejected"].append({"day": sd, "why": state})
            live = [(t, x) for t, x in pr if t in m.ix] if state == "ok" else []
            names, w = [t for t, _ in live], [x for _, x in live]
            if names or pol.on_missing == "exit" or state == "空手":
                E.reserve[s] = max(0.0, 1.0 - sum(w)) if names else 0.0
                rid = str((e or {}).get("ref") or f"{sd}")
                tgt = E.targets(i, s, names, w, rid)
                for t, q in E.held(s).items():
                    if (s, t) in E.pending:
                        continue
                    d = q - tgt.get(t, 0)
                    if d > 0:
                        sells.setdefault(t, {})[s] = d
                for t in names:
                    d = tgt.get(t, 0) - E.held(s).get(t, 0)
                    if d > 0:
                        buys.setdefault(t, {})[s] = d
        for s, q in E.sweep(i, busy).items():
            buys.setdefault(BENCH, {})[s] = q
        if sells or buys:
            E.trade(i, sells, buys, rid or "閒置資金")
        px = {t: m.C[i, m.ix[t]] for t, q in E.bk.st.pos.items() if q and np.isfinite(m.C[i, m.ix[t]])}
        for t, q in E.bk.st.pos.items():           # 第一天就停牌的部位沒有前價 → 用參考價並標示
            if q and t not in px and t not in E.bk.st.last_px:
                px[t] = E.ref(i, t)
        E.bk.mark(day, px, allow_stale=True)
    st = E.bk.rows
    return {"books": E.bk, "log": E.log, "missing": missing, "unresolved": hit_un, "pending": dict(E.pending), "summary": summarize(E, st, capital, hit_un, missing), "policy": pol}


def es(r, q: float = 0.05) -> float:
    """最差 q 的日子平均報酬（至少 1 天）。"""
    x = np.sort(np.asarray(r, float))
    return float(x[: max(1, int(math.ceil(len(x) * q)))].mean()) if len(x) else 0.0


def recover(l) -> int:
    """最長的「沒有創新高」連續天數；起始淨值（對數 0）也算一個高點。"""
    pk, cur, worst = 0.0, 0, 0
    for v in l:
        if v >= pk - 1e-12:
            pk, cur = v, 0
        else:
            cur += 1
            worst = max(worst, cur)
    return worst


def summarize(E, rows, capital, un, missing) -> dict:
    if not rows:
        return {"days": 0}
    z = rows[-1]
    fills = [f for o in E.bk.st.orders.values() for f in o.get("fills", [])]
    mf = sum(1 for o in E.bk.st.orders.values() if o["filled"] and o["fee"] == (E.fees.min_odd if o["odd"] else E.fees.min_board) * 100)
    nav = np.array([r["nav"] for r in rows], float)
    tw = np.array([1 + r["twr"] for r in rows])
    peak = np.maximum.accumulate(np.r_[1.0, tw])[1:]                                      # v3.49.7：峰值含起始淨值 1
    dd = tw / peak - 1
    dr = np.diff(np.r_[1.0, tw]) / np.r_[1.0, tw[:-1]]
    unk = len(E.log["capacity_unknown"])
    return {"days": len(rows), "from": rows[0]["day"], "to": z["day"], "nav": z["nav"] / 100, "net_pnl": z["pnl"] / 100, "twr": z["twr"], "mdd": float(dd.min()),
            "fees": z["fees"] / 100, "taxes": z["taxes"] / 100, "dividends": z["div"] / 100, "orders": len(E.bk.st.orders), "fills": len(fills), "min_fee_orders": mf,
            "unfilled": len(E.log["unfilled"]), "delayed": len(E.log["delayed"]), "capacity_cut": len(E.log["capacity"]), "cash_cut": len(E.log["cash_cut"]),
            "capacity_unknown": unk, "odd_proxy_fills": E.log["odd_proxy"], "missing_tickers": len(E.log["missing_ticker"]), "flat_lists": len(E.log["flat"]),
            "source_fail_lists": len(E.log["source_fail"]), "rejected_lists": len(E.log["rejected"]), "es5": es(dr), "recover": recover(np.log(tw)),
            "grade": "僅供參考" if unk or un else "可成交試算",
            "transfers": E.log["transfers"], "unresolved_corp": len(un), "missing_lists": len(missing), "min_nav": float(nav.min() / 100),
            "slip_paid": round(E.slip_paid, 2),
            "slip_bps": E.slip_paid / E.slip_base * 1e4 if E.slip_base else 0.0,
            "unresolved_value": round(sum(E.bk.st.pos.get(u["ticker"], 0) * (u["before"] - u["ref"]) for u in un), 2),
            "integrity": E.m.integrity, "chain_ok": E.bk.verify_chain()}


def bench_replay(m: Market, since: str, until: str | None = None, capital: float = 1_000_000.0, fees: Fees = Fees(), pol: Policy = Policy(), flows=None) -> dict:
    """含息基準 0050：同一引擎、同本金、同資金流、同估值日；股息入帳後同樣用閒置資金規則再投入。"""
    return replay(m, [], H=1, step=1, capital=capital, fees=fees, pol=replace(pol, idle=BENCH, sweep=0.0), since=since, until=until, name="0050", flows=flows)


def compare(a: dict, b: dict) -> dict:
    """A 相對 B 的每日費後對數財富增量（RC13 p.10 主指標），並列絕對淨損益、最大回撤、修復天數、移除最佳 5 日。"""
    ra, rb = {r["day"]: 1 + r["twr"] for r in a["books"].rows}, {r["day"]: 1 + r["twr"] for r in b["books"].rows}
    d = [x for x in ra if x in rb]
    if len(d) < 2:
        return {"days": len(d)}
    la, lb = np.log([ra[x] for x in d]), np.log([rb[x] for x in d])
    x = np.diff(la, prepend=0.0) - np.diff(lb, prepend=0.0)
    s = np.sort(x)[::-1]

    return {"days": len(d), "log_excess": float(x.sum()), "per_day": float(x.mean()), "a_net": a["summary"]["net_pnl"], "b_net": b["summary"]["net_pnl"],
            "a_twr": a["summary"]["twr"], "b_twr": b["summary"]["twr"], "a_mdd": a["summary"]["mdd"], "b_mdd": b["summary"]["mdd"], "a_recover": recover(la), "b_recover": recover(lb), "a_es5": a["summary"]["es5"], "b_es5": b["summary"]["es5"],
            "ex_best5": float(s[5:].sum()) if len(s) > 5 else None}


def stress(m: Market, entries, H, step, capital=1_000_000.0, fees: Fees = Fees(), pol: Policy = Policy(), **kw) -> list[dict]:
    """同一份名單的穩健性表：每次只改一件事。"""
    cases = [("基準", pol), ("滑價加倍", replace(pol, slip_stock=pol.slip_stock * 2, slip_etf=pol.slip_etf * 2)), ("晚一天成交", replace(pol, delay=1)),
             ("可成交量減半", replace(pol, participation=pol.participation / 2)), ("鎖死改寬鬆判準", replace(pol, lock="allday")), ("限價上限 5%", replace(pol, cap=0.05)),
             ("不設 no-trade 帶", replace(pol, band=0.0, min_trade=0.01)), ("閒置放現金", replace(pol, idle="cash")),
             ("零股 0 檔", replace(pol, odd_ticks=0)), ("零股 1 檔", replace(pol, odd_ticks=1)), ("零股 2 檔", replace(pol, odd_ticks=2)), ("零股全不成交", replace(pol, odd_fill=False)),
             ("只下整股", replace(pol, odd=False))]
    out = []
    for nm, p in cases:
        r = replay(m, entries, H, step, capital, fees, p, **kw)
        b = bench_replay(m, r["books"].rows[0]["day"], r["books"].rows[-1]["day"], capital, fees, p)
        s, c = r["summary"], compare(r, b)
        out.append({"情境": nm, "淨損益": s["net_pnl"], "報酬": s["twr"], "最大回撤": s["mdd"], "最差 5% 日均": s["es5"], "未創高天數": s["recover"], "0050 報酬": c.get("b_twr"), "對數超額": c.get("log_excess"), "費用": s["fees"], "交易稅": s["taxes"],
                    "委託": s["orders"], "低消": s["min_fee_orders"], "買不到": s["unfilled"], "延賣": s["delayed"], "等級": s["grade"]})
        if nm == "基準" and c.get("ex_best5") is not None:
            out.append({**out[0], "情境": "移除最佳 5 日", "淨損益": None, "報酬": None, "對數超額": c["ex_best5"]})
    return out


# ------------------------------------------------------------------------------------------------ 每日四帳日結
BOOKS_ZH = {"B0R": "原名單重播（當時封存的名單，用同一套帳重算）", "B1b": "修正對照（連股票池與資料時點重建）", "B1c": "修正基準（從原始列重做）", "0050": "含息 0050（同本金、同日期、同規則）", "REAL": "個人實帳（券商對帳單）"}


def linear_weights(n: int) -> list[float]:
    """B0 名次權重：第一名 1.5、最後一名 0.5，合計 1。"""
    w = np.linspace(1.5, 0.5, n) if n > 1 else np.ones(max(n, 0))
    return (w / w.sum()).tolist() if n else []


def sealed_entries(B, log: list, h: str, start: str | None = None, tol: float = 1e-6) -> list[dict]:
    """正式換股日的封存名單（含空名單與失敗的日子），每筆標明狀態；起點＝第一筆正式封存，呼叫端保存後每次傳回來。
    B0 只允許線性名次權重：紀錄裡的權重與線性權重不符 → 狀態「權重不符」並拒收，不改寫。"""
    sig = {day_str(d) for d in B.sig_dates}
    rows = {}
    for e in log or []:
        if e.get("h") == h and day_str(e["date"]) in sig:
            rows[day_str(e["date"])] = e                                   # 同一天只有一筆（log_picks 保證）；重複時以後面為準
    first = day_str(start) if start else min((d for d, e in rows.items() if e.get("sealed")), default=None)
    out = []
    for d in sorted(rows):
        if first is None or d < first:
            continue
        e = rows[d]
        t = [str(x) for x in e.get("picks") or []]
        lin = linear_weights(len(t))
        x = {"date": d, "start": first, "tickers": t, "w": lin, "ref": str(e.get("hash") or d)[:16], "state": str(e.get("state") or ("ok" if t else "空手")), "why": str(e.get("why") or "")}
        if not e.get("sealed"):
            x.update(state="來源故障", why="當天資料未定版，沒有正式封存")
        elif t and e.get("w") is not None and (len(e["w"]) != len(t) or max(abs(a - b) for a, b in zip(e["w"], lin)) > tol):
            x.update(state="權重不符", why="紀錄的權重不是 B0 的線性名次權重")
        if x["state"] != "ok":
            x.update(tickers=[], w=[])
        out.append(x)
    return out


def matched_bench(rows: list, bench_rows: list) -> dict:
    """同曝險的 0050：每天用前一日收盤時的個股比重持有 0050、其餘現金（試算，不含換手成本）。全額與配對兩種都報，才分得出「選股」與「少買一點」。"""
    b = {r["day"]: 1 + r["twr"] for r in bench_rows}
    chain, prev_e, prev_b, exp = 1.0, None, None, []
    for r in rows:
        if r["day"] not in b:
            continue
        if prev_b:
            chain *= 1 + prev_e * (b[r["day"]] / prev_b - 1)
        prev_b, prev_e = b[r["day"]], r["mv"] / r["nav"] if r["nav"] else 0.0
        exp.append(prev_e)
    return {"twr": chain - 1, "avg_exposure": float(np.mean(exp)) if exp else None}


def four_books(B, res: dict, capital: float = 1_000_000.0, fees: Fees = Fees(), folder=None, step: int = 5, b1b: dict | None = None, b1c: dict | None = None) -> dict:
    """每日研究呼叫：三個期間各一本 B0R 與同期 0050；b1b＝修正基準當時封存的名單（kosto.b1b），沒有就寫缺件；個人實帳一律由匯入的對帳單產生。
    排程起點存在 res["auto"]["books_start"]，之後每天沿用，不會因為舊紀錄被截掉而漂移。"""
    auto = res.get("auto") or {}
    log = auto.get("picks_log") or []
    keep = auto.setdefault("books_start", {})
    sig = [day_str(d) for d in B.sig_dates]
    out = {"capital": capital, "h": {}, "REAL": {"state": "缺件", "why": "沒有匯入券商對帳單"},
           "B1b": {"state": "已建立設定，等第一筆正式封存" if b1b is not None else "尚未建立", "why": "修正後的母池與輸入每天平行封存；歷史下市股的產業分類與初版財報仍缺，缺口逐項列在 B1b 頁"},
           "B1c": {"state": "已建立設定，等第一筆正式封存" if b1c is not None else "尚未建立", "why": "從原始列重做的修正基準（資料狀態、標籤、漲跌停、缺件閘門）；2026-12-28 起封存"}}
    for h, hb in (res.get("horizons") or {}).items():
        H = int(hb.get("days") or {"short": 5, "mid": 20, "long": 60}[h])
        for line, lg in (("B0R", log), ("B1b", (b1b or {}).get("log") or []), ("B1c", (b1c or {}).get("log") or [])):
            if line != "B0R" and not lg:
                continue
            ents = sealed_entries(B, lg, h, keep.get(f"{line}:{h}"))
            box = out["h"].setdefault(h, {})
            if not ents:
                if line == "B0R":
                    out["h"][h] = {"state": "沒有封存名單", "entries": 0}
                continue
            keep.setdefault(f"{line}:{h}", ents[0]["start"])
            m = market_from_bundle(B, {t for e in ents for t in e["tickers"]} | {BENCH})
            a = replay(m, ents, H, step, capital, fees, name=line, start=ents[0]["start"], signal_days=sig)
            rows = a["books"].rows
            if not rows:
                if line == "B0R":
                    out["h"][h] = {"state": "還沒到第一個成交日", "entries": len(ents)}
                continue
            b = bench_replay(m, rows[0]["day"], rows[-1]["day"], capital, fees)
            r = {"state": "試算" if a["summary"]["grade"] == "可成交試算" else "僅供參考", "entries": len(ents), line: a["summary"], "0050": b["summary"], "compare": compare(a, b),
                 "matched": matched_bench(rows, b["books"].rows), "missing": a["missing"][:10], "states": {k: sum(e["state"] == k for e in ents) for k in {e["state"] for e in ents}},
                 "unresolved": a["unresolved"][:10], "root": a["books"].root(), "nav": [[x["day"], x["nav"], y["nav"]] for x, y in zip(rows, b["books"].rows)]}
            if line != "B0R":
                box[line] = r
                continue
            out["h"][h] = {**box, **r}
            if folder is not None:
                from pathlib import Path
                d = Path(folder)
                d.mkdir(parents=True, exist_ok=True)
                a["books"].statement().to_csv(d / f"daily_{h}.csv", index=False, encoding="utf-8-sig")
                a["books"].trace().to_csv(d / f"trace_{h}.csv", index=False, encoding="utf-8-sig")
                b["books"].statement().to_csv(d / f"daily_{h}_0050.csv", index=False, encoding="utf-8-sig")
                pd.DataFrame(a["log"]["decisions"]).to_csv(d / f"decisions_{h}.csv", index=False, encoding="utf-8-sig")
    return out
