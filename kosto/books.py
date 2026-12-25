"""v3.49.6 交易帳（取代 3.49.5 的 ledger.Ledger；RC13 第 3、4、9 頁與另一份審查第 4、6 點）。

設計原則
1. 金額一律用整數「分」，不用浮點數。兩條獨立路徑算淨值，每次估值都必須一分不差：
     資產面 ＝ 已交割現金 ＋ 在途淨額（應收售款 − 應付買款）＋ 應收股息 ＋ 其他應收 ＋ 持股市值
     權益面 ＝ 外部資金淨額 ＋ 已實現損益 ＋ 股息收入 − 手續費 − 交易稅 − 補充保費等扣款 ＋ 未實現損益
2. 只增不改：成交更正（fix）與沖銷（bust）是新事件，不改寫舊事件；狀態永遠由事件重算。同一成交編號重匯＝不動作；同編號不同內容＝拒收。
3. 委託→部分成交→撤單只釋放未成交餘額。手續費以「每張委託累計成交金額」計（整股、零股各一張委託），部分成交不會重複收低消。
4. 現金 T＋2：同一天買賣先相抵再交割；交割日用交割行事曆（與交易行事曆不同，例如 2027/02/02、02/03 只交割不交易；颱風停市不交割）。
5. 公司行動一律來自公司行動表（現金股利、股票股利、分割／換股、現金減資、下市），不從價格倒推股息。
6. 報酬＝分段時間加權：每筆外部資金都先估「入金前淨值」再切段。沒有入金前估值就拒絕計算，不用近似。
7. 分批（slot）是帳戶內的分帳：Σ 分批淨值 ＝ 帳戶淨值。批次之間換手記 INTERNAL_TRANSFER，不收費稅。
只做研究記帳，不接券商、不下單。
"""
from __future__ import annotations

import hashlib
import json
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from fractions import Fraction

import pandas as pd

from . import sessions as SS

LOT = 1000


class BookError(ValueError):
    """帳務規則被違反（現金不足、股數不足、超過委託量、同編號不同內容…）。"""


class DuplicateConflict(BookError):
    """同一事件編號、內容不同。"""


def cents(x) -> int:
    """元 → 分（整數）。float32 尾差四捨五入到分。"""
    return int(round(float(x) * 100))


def yuan(c: int) -> float:
    return c / 100


def day_str(d) -> str:
    return str(pd.Timestamp(d).date())


@dataclass(frozen=True)
class Fees:
    """費率（百萬分之一為單位，避免浮點）。預設＝0.1425% × 6 折、低消 20 元；請改成自己的券商條件。"""
    comm_ppm: Fraction = Fraction(855)            # 0.0855%
    min_board: int = 20
    min_odd: int = 20
    tax_stock_ppm: int = 3000
    tax_etf_ppm: int = 1000
    nhi_ppm: int = 21100                          # 二代健保補充保費 2.11%，單次給付滿 2 萬元才扣
    nhi_from: int = 20000
    nhi: bool = True
    remit: int = 0                                # 股息匯費（元／次；多數公司 10 元內扣，依發放單位）

    @classmethod
    def of(cls, discount: float = 0.6, min_board: int = 20, min_odd: int = 20, **kw) -> "Fees":
        return cls(comm_ppm=Fraction(str(discount)) * 1425, min_board=int(min_board), min_odd=int(min_odd), **kw)

    def commission(self, amount_c: int, odd: bool) -> int:
        """一張委託的手續費（分）：元以下無條件捨去、不足低消收低消。"""
        if amount_c <= 0:
            return 0
        ntd = (amount_c * self.comm_ppm) // (100 * 1_000_000)
        return int(max(ntd, self.min_odd if odd else self.min_board)) * 100

    def tax(self, amount_c: int, etf: bool) -> int:
        return int(amount_c * (self.tax_etf_ppm if etf else self.tax_stock_ppm) // (100 * 1_000_000)) * 100

    def nhi_withheld(self, payment_c: int) -> int:
        """單次給付（現金＋股票股利面額）滿 2 萬元：全額 × 2.11%，四捨五入到元。"""
        if not self.nhi or payment_c < self.nhi_from * 100:
            return 0
        base = min(payment_c, 10_000_000 * 100)
        return int((base * self.nhi_ppm + 50_000_000) // 100_000_000) * 100


def tick(price: float, etf: bool = False, day=None) -> float:
    """升降單位：股票六級（千元以上 2027-07-05 起改 1 元）；ETF 50 元以下 0.01、以上 0.05。"""
    if etf:
        return 0.01 if price < 50 else 0.05
    from .r349 import tick_size
    return tick_size(price, day or date.today())


def on_tick(price_c: int, etf: bool = False, day=None) -> bool:
    t = cents(tick(price_c / 100, etf, day))
    return price_c > 0 and price_c % t == 0


def split_cum(total: int, parts: list[int]) -> list[int]:
    """把整數 total 依 parts 比例分配：累計取整，合計一定等於 total，且 total ≤ Σparts 時每份不超過自己的額度。"""
    S = sum(parts)
    if S <= 0:
        return [0] * len(parts)
    out, cum, prev = [], 0, 0
    for p in parts:
        cum += p
        c = total * cum // S
        out.append(c - prev)
        prev = c
    return out


# 同一天內的先後：0 自動交割／發放／新股上市 → 1 公司行動 → 2 盤前入出金 → 3 委託與成交 → 4 估值 → 5 收盤後入出金
PHASE = {"corp": 1, "flow": 2, "order": 3, "fill": 3, "cancel": 3, "transfer": 3, "note": 3, "mark": 4, "flow_close": 5, "bust": 9, "fix": 9}


class State:
    def __init__(self):
        self.day = ""
        self.phase = 0
        self.settled = 0
        self.pending = defaultdict(int)           # 交割日 → 淨額（分；負＝應付）
        self.recv = []                            # 應收：{kind, ticker, amount, pay, slots}
        self.pos = defaultdict(int)
        self.locked_new = []                      # 已除權、尚未上市的新股：{ticker, shares, day}
        self.cost = defaultdict(int)
        self.orders = {}
        self.capital = self.realized = self.fees = self.taxes = self.div = self.withheld = 0
        self.slot_cash = defaultdict(int)
        self.slot_pos = defaultdict(lambda: defaultdict(int))
        self.etf = {}
        self.last_px = {}
        self.chain, self.seg_base, self.last_nav = 1.0, None, None
        self.dirty = False                        # 最近一次估值後是否又有成交（決定盤前入金能不能用前一收盤淨值）
        self.rows = []
        self.day_flow = 0
        self.settled_log = []

    # ---- 查詢
    def buying_power(self) -> int:
        """可動用額度＝已交割＋全部在途淨額−未成交買單保留。今天買的款項最晚 T＋2 付，今天以前的賣款都在那之前入帳。"""
        return self.settled + sum(self.pending.values()) - sum(o["reserve"] for o in self.orders.values() if o["open"])

    def slot_power(self, s) -> int:
        r = sum(o["slot_reserve"].get(s, 0) for o in self.orders.values() if o["open"])
        return self.slot_cash[s] - r

    def sellable(self, t) -> int:
        lock = sum(x["shares"] for x in self.locked_new if x["ticker"] == t)
        out = sum(o["qty"] - o["filled"] for o in self.orders.values() if o["open"] and o["side"] == "S" and o["ticker"] == t)
        return self.pos.get(t, 0) - lock - out

    def nav(self, px: dict) -> int:
        return self.settled + sum(self.pending.values()) + sum(r["amount"] for r in self.recv) + sum(n * px[t] for t, n in self.pos.items() if n)


class Books:
    """事件帳。post() 只增加事件；順著時間往後加時逐筆更新，補登較早的事件或更正時整本重算。"""

    def __init__(self, fees: Fees = Fees(), strict_cash: bool = True, strict_tick: bool = True, name: str = ""):
        self.fees, self.strict_cash, self.strict_tick, self.name = fees, strict_cash, strict_tick, name
        self.events: list[dict] = []
        self.keys: dict[str, str] = {}
        self.warnings: list[str] = []
        self.st = State()
        self._corrected = False

    # ------------------------------------------------------------ 寫入
    @staticmethod
    def _canon(e: dict) -> str:
        return json.dumps({k: v for k, v in e.items() if k not in ("seq", "h", "at")}, ensure_ascii=False, sort_keys=True, default=str)

    def post(self, kind: str, day, key: str | None = None, **data) -> bool:
        """加入一個事件；回傳是否真的加入（同編號同內容重匯＝False）。失敗時整本帳不變。"""
        e = {"kind": kind, "day": day_str(day), **data}
        e["key"] = str(key) if key is not None else f"{kind}#{len(self.events)}"
        c = self._canon(e)
        if e["key"] in self.keys:
            if self.keys[e["key"]] == c:
                return False
            raise DuplicateConflict(f"事件編號 {e['key']} 已存在但內容不同；請用 fix（更正）或 bust（沖銷）事件，不可覆寫")
        e["seq"] = len(self.events)
        prev = self.events[-1]["h"] if self.events else ""
        e["h"] = hashlib.sha256((prev + c).encode()).hexdigest()
        ph = PHASE.get(kind)
        if ph is None:
            raise BookError(f"不認得的事件種類：{kind}")
        incremental = kind not in ("bust", "fix") and (e["day"], ph) >= (self.st.day, self.st.phase) and not self._corrected
        if incremental:
            try:
                self._advance(self.st, e["day"], ph)
                self._apply(self.st, e, {})
            except Exception:
                self.st = self._fold(self.events)  # 還原到加入前（半途失敗不可留下痕跡）
                raise
            self.events.append(e)
        else:
            trial = self.events + [e]
            st = self._fold(trial)                 # 失敗就丟例外，原帳不動
            self.events, self.st = trial, st
            self._corrected = self._corrected or kind in ("bust", "fix")
        self.keys[e["key"]] = c
        return True

    # 便利寫法 -----------------------------------------------------
    def flow(self, day, amount: float, when: str = "open", key=None, marks: dict | None = None, slots: dict | None = None):
        d = {"amount": cents(amount), "slots": {str(k): cents(v) for k, v in (slots or {}).items()} or None}
        if marks:
            d["marks"] = {str(k): cents(v) for k, v in marks.items()}
        return self.post("flow" if when == "open" else "flow_close", day, key, **d)

    def order(self, day, oid: str, ticker: str, side: str, qty: int, limit: float, odd: bool, etf: bool = False, alloc: dict | None = None, ref: str = ""):
        return self.post("order", day, f"O:{oid}", oid=str(oid), ticker=str(ticker), side=side, qty=int(qty), limit=cents(limit), odd=bool(odd),
                         etf=bool(etf), alloc={str(k): int(v) for k, v in (alloc or {"main": qty}).items()}, ref=ref)

    def fill(self, day, fid: str, oid: str, qty: int, price: float, fee: float | None = None, tax: float | None = None):
        d = {"fid": str(fid), "oid": str(oid), "qty": int(qty), "price": cents(price)}
        if fee is not None:
            d["fee"] = cents(fee)
        if tax is not None:
            d["tax"] = cents(tax)
        return self.post("fill", day, f"F:{fid}", **d)

    def cancel(self, day, oid: str, why: str = "", key=None):
        return self.post("cancel", day, key or f"C:{oid}", oid=str(oid), why=why)

    def bust(self, day, fid: str, key=None):
        return self.post("bust", day, key or f"X:{fid}", fid=str(fid))

    def fix(self, day, fid: str, qty: int, price: float, key: str):
        return self.post("fix", day, f"A:{key}", fid=str(fid), qty=int(qty), price=cents(price))

    def corp(self, day, ticker: str, action: str, key=None, **kw):
        """action：cash（per_share, pay）｜stock（ratio 每股配幾股, list_day）｜exchange（ratio 每股換幾股, to, cash 每股退還, pay；分割、減資、併購換股）｜delist（payout 每股, pay；下市、現金收購）
        ｜rights（現金增資：ratio 每股可認幾股, price 認購價, take 認購股數（預設 0＝放棄）, pay 繳款日, list_day 新股上市日）"""
        d = {"ticker": str(ticker), "action": action}
        for k, v in kw.items():
            d[k] = str(Fraction(str(v))) if k in ("per_share", "ratio", "cash", "payout", "price") and v is not None else (day_str(v) if k in ("pay", "list_day") and v is not None else v)
        return self.post("corp", day, key or f"K:{ticker}:{action}:{day_str(day)}", **d)

    def transfer(self, day, ticker: str, src: str, dst: str, shares: int, price: float, key=None):
        return self.post("transfer", day, key, ticker=str(ticker), src=str(src), dst=str(dst), shares=int(shares), price=cents(price))

    def note(self, day, text: str, **kw):
        return self.post("note", day, None, text=text, **kw)

    def mark(self, day, prices: dict, allow_stale: bool = False) -> dict:
        self.post("mark", day, f"M:{day_str(day)}", px={str(k): cents(v) for k, v in prices.items() if v is not None and v == v}, stale_ok=allow_stale)
        return self.rows[-1]

    # ------------------------------------------------------------ 重算
    def _fold(self, events: list[dict]) -> State:
        eff: dict[str, dict | None] = {}
        for e in events:                           # 更正／沖銷先整理出「目前有效」的成交內容
            if e["kind"] in ("bust", "fix"):
                if f"F:{e['fid']}" not in {x["key"] for x in events[:e["seq"]]}:
                    raise BookError(f"找不到成交 {e['fid']}，不能更正或沖銷")
                if eff.get(e["fid"], 1) is None:
                    raise BookError(f"成交 {e['fid']} 已沖銷，不能再更正")
                eff[e["fid"]] = None if e["kind"] == "bust" else {"qty": e["qty"], "price": e["price"]}
        st = State()
        for e in sorted((x for x in events if x["kind"] not in ("bust", "fix")), key=lambda x: (x["day"], PHASE[x["kind"]], x["seq"])):
            self._advance(st, e["day"], PHASE[e["kind"]])
            self._apply(st, e, eff)
        return st

    def _advance(self, st: State, day: str, phase: int):
        """推進到 day／phase：換日時，當日有效委託自動失效，並處理到期的交割、股息發放與新股上市。"""
        if day != st.day:
            for o in st.orders.values():
                if o["open"]:
                    self._close_order(o, "當日有效，未成交部分自動失效")
            for d in sorted(k for k in st.pending if k <= day):
                amt = st.pending.pop(d)
                st.settled += amt
                st.settled_log.append((d, amt))
                if st.settled < 0:
                    msg = f"{d} 交割後現金為負（{yuan(st.settled):,.0f} 元）"
                    if self.strict_cash:
                        raise BookError(msg)
                    self.warnings.append(msg)
            keep = []
            for r in st.recv:
                if r["pay"] <= day:
                    st.settled += r["amount"]
                    for s, v in r["slots"].items():
                        st.slot_cash[s] += v
                else:
                    keep.append(r)
            st.recv = keep
            st.locked_new = [x for x in st.locked_new if x["day"] > day]
            st.day_flow = 0
        st.day, st.phase = day, phase

    @staticmethod
    def _close_order(o: dict, why: str):
        o["open"], o["why"], o["reserve"] = False, why, 0
        o["slot_reserve"] = {}
        o["unfilled"] = o["qty"] - o["filled"]

    def _need(self, qty: int, limit: int, odd: bool) -> int:
        amt = qty * limit
        return amt + self.fees.commission(amt, odd) if qty > 0 else 0

    def _apply(self, st: State, e: dict, eff: dict):
        getattr(self, "_do_" + e["kind"])(st, e, eff)

    # ---- 外部資金
    def _do_flow(self, st, e, eff):
        amt = e["amount"]
        if e.get("marks") is not None:
            held = [t for t, n in st.pos.items() if n]
            miss = [t for t in held if t not in e["marks"]]
            if miss:
                raise BookError(f"入出金前估值缺價格：{miss}")
            pre = st.nav(e["marks"])
        elif st.last_nav is None and not any(st.pos.values()):
            pre = st.settled + sum(st.pending.values()) + sum(r["amount"] for r in st.recv)
        elif st.dirty:
            raise BookError("上次估值之後已有成交，入出金必須附當下估值（marks），否則無法計算時間加權報酬")
        else:
            pre = st.last_nav if st.last_nav is not None else 0
        if amt < 0 and st.buying_power() + amt < 0:
            raise BookError("提領超過可動用現金")
        if st.seg_base:
            st.chain *= pre / st.seg_base
        st.seg_base = pre + amt
        st.settled += amt
        st.capital += amt
        st.day_flow += amt
        st.last_nav = pre + amt if st.last_nav is not None else None
        sl = e.get("slots") or {"main": amt}
        if sum(sl.values()) != amt:
            raise BookError("分批入金合計與總額不符")
        for s, v in sl.items():
            st.slot_cash[s] += v

    _do_flow_close = _do_flow

    # ---- 委託
    def _do_order(self, st, e, eff):
        q, lim, odd, etf = e["qty"], e["limit"], e["odd"], e["etf"]
        if q <= 0 or (odd and q >= LOT) or (not odd and q % LOT):
            raise BookError(f"委託股數不合規：{q}（零股 1–999、整股為 1000 的倍數，請分兩張委託）")
        if self.strict_tick and not on_tick(lim, etf, e["day"]):
            raise BookError(f"委託價 {yuan(lim)} 不是合法升降單位")
        if sum(e["alloc"].values()) != q:
            raise BookError("分批配額合計與委託股數不符")
        o = {"oid": e["oid"], "ticker": e["ticker"], "side": e["side"], "qty": q, "limit": lim, "odd": odd, "etf": etf, "filled": 0, "amount": 0, "fee": 0,
             "tax": 0, "open": True, "reserve": 0, "alloc": dict(e["alloc"]), "left": dict(e["alloc"]), "slot_reserve": {}, "ref": e.get("ref", ""), "day": e["day"],
             "why": "", "unfilled": 0}
        if e["side"] == "B":
            need = self._need(q, lim, odd)
            if need > st.buying_power():
                msg = f"可動用現金不足：委託 {e['oid']} 需保留 {yuan(need):,.0f} 元，只有 {yuan(st.buying_power()):,.0f} 元"
                if self.strict_cash:
                    raise BookError(msg)
                self.warnings.append(msg)
            o["reserve"] = need
            ss = list(o["alloc"])
            o["slot_reserve"] = dict(zip(ss, split_cum(need, [o["alloc"][s] for s in ss])))
        else:
            if q > st.sellable(e["ticker"]):
                raise BookError(f"可賣股數不足：{e['ticker']} 要賣 {q}，可賣 {st.sellable(e['ticker'])}（含未上市新股與其他賣單占用）")
            for s, v in o["alloc"].items():
                if v > st.slot_pos[s].get(e["ticker"], 0):
                    raise BookError(f"分批 {s} 的 {e['ticker']} 股數不足")
        st.etf[e["ticker"]] = etf
        st.orders[e["oid"]] = o

    # ---- 成交
    def _do_fill(self, st, e, eff):
        q, p = e["qty"], e["price"]
        fee_given, tax_given = e.get("fee"), e.get("tax")
        if e["fid"] in eff:
            x = eff[e["fid"]]
            if x is None:
                return
            q, p, fee_given, tax_given = x["qty"], x["price"], None, None
        o = st.orders.get(e["oid"])
        if o is None or not o["open"]:
            raise BookError(f"成交 {e['fid']} 找不到有效委託 {e['oid']}")
        if q <= 0 or q > o["qty"] - o["filled"]:
            raise BookError(f"成交 {e['fid']} 的股數 {q} 超過未成交餘額 {o['qty'] - o['filled']}")
        if (o["side"] == "B" and p > o["limit"]) or (o["side"] == "S" and p < o["limit"]):
            raise BookError(f"成交價 {yuan(p)} 違反限價 {yuan(o['limit'])}")
        if self.strict_tick and not on_tick(p, o["etf"], e["day"]):
            raise BookError(f"成交價 {yuan(p)} 不是合法升降單位")
        t, amt, buy = o["ticker"], q * p, o["side"] == "B"
        cum = o["amount"] + amt
        fee = fee_given if fee_given is not None else self.fees.commission(cum, o["odd"]) - o["fee"]
        tax = 0 if buy else (tax_given if tax_given is not None else self.fees.tax(cum, o["etf"]) - o["tax"])
        ss = list(o["left"])
        qs = split_cum(q, [o["left"][s] for s in ss])
        fs, ts = split_cum(fee, qs), split_cum(tax, qs)
        sd = SS.settle_date(e["day"])
        if buy:
            st.pos[t] += q
            st.cost[t] += amt
            st.pending[sd] -= amt + fee
        else:
            held = st.pos[t]
            basis = st.cost[t] if q == held else st.cost[t] * q // held
            st.pos[t] -= q
            st.cost[t] -= basis
            st.realized += amt - basis
            st.pending[sd] += amt - fee - tax
        st.fees += fee
        st.taxes += tax
        for s, qi, fi, ti in zip(ss, qs, fs, ts):
            st.slot_pos[s][t] += qi if buy else -qi
            st.slot_cash[s] += (-(qi * p) - fi) if buy else (qi * p - fi - ti)
            o["left"][s] -= qi
        o["filled"] += q
        o["amount"], o["fee"], o["tax"] = cum, o["fee"] + fee, o["tax"] + tax
        if buy:
            rest = o["qty"] - o["filled"]
            full = self._need_cum(o, rest)
            o["reserve"] = full
            o["slot_reserve"] = dict(zip(ss, split_cum(full, [o["left"][s] for s in ss]))) if rest else {}
        if o["filled"] == o["qty"]:
            o["open"], o["reserve"], o["slot_reserve"] = False, 0, {}
        o.setdefault("fills", []).append({"fid": e["fid"], "qty": q, "price": p, "fee": fee, "tax": tax, "settle": sd, "day": e["day"]})
        st.dirty = True

    def _need_cum(self, o: dict, rest: int) -> int:
        if rest <= 0:
            return 0
        tot = o["amount"] + rest * o["limit"]
        return rest * o["limit"] + max(0, self.fees.commission(tot, o["odd"]) - o["fee"])

    def _do_cancel(self, st, e, eff):
        o = st.orders.get(e["oid"])
        if o is None:
            raise BookError(f"找不到委託 {e['oid']}")
        if o["open"]:
            self._close_order(o, e.get("why") or "撤單")
        elif o["filled"] == o["qty"]:
            raise BookError(f"委託 {e['oid']} 已全部成交，不能撤單；要取消已成交部分請用 bust（沖銷）")

    def _do_transfer(self, st, e, eff):
        t, n, p = e["ticker"], e["shares"], e["price"]
        if n <= 0 or st.slot_pos[e["src"]].get(t, 0) < n:
            raise BookError("內部轉讓股數不足")
        st.slot_pos[e["src"]][t] -= n
        st.slot_pos[e["dst"]][t] += n
        st.slot_cash[e["src"]] += n * p
        st.slot_cash[e["dst"]] -= n * p

    def _do_note(self, st, e, eff):
        return

    # ---- 公司行動
    def _recv(self, st, kind, t, amount, pay, holders):
        if amount <= 0:
            return
        ss = list(holders)
        st.recv.append({"kind": kind, "ticker": t, "amount": amount, "pay": pay, "slots": dict(zip(ss, split_cum(amount, [holders[s] for s in ss])))})

    def _do_corp(self, st, e, eff):
        t, a = e["ticker"], e["action"]
        n = st.pos.get(t, 0)
        if n <= 0:
            return
        holders = {s: p[t] for s, p in st.slot_pos.items() if p.get(t, 0) > 0}
        if a == "cash":
            gross = int(n * Fraction(e["per_share"])) * 100           # 元以下捨去
            par = int(n * Fraction(e.get("stock_ratio") or 0) * 10) * 100
            wh = min(gross, self.fees.nhi_withheld(gross + par))
            rm = min(gross - wh, self.fees.remit * 100)
            st.div += gross
            st.withheld += wh + rm
            self._recv(st, "股息", t, gross - wh - rm, e["pay"], holders)
        elif a == "stock":
            new = n * Fraction(e["ratio"])
            whole, frac = int(new), new - int(new)
            self._add_shares(st, t, whole, holders)
            if whole and e.get("list_day") and e["list_day"] > e["day"]:
                st.locked_new.append({"ticker": t, "shares": whole, "day": e["list_day"]})
            self._cash_in_lieu(st, t, int(frac * 10) * 100, e, holders)          # 畸零股按面額折付
        elif a == "exchange":
            to = str(e.get("to") or t)
            new = n * Fraction(e["ratio"])
            whole, frac = int(new), new - int(new)
            refund = int(n * Fraction(e.get("cash") or 0)) * 100
            basis = st.cost[t]
            st.pos[t] = 0
            st.cost[t] = 0
            for s in holders:
                st.slot_pos[s][t] = 0
            st.pos[to] += whole
            st.cost[to] += basis
            st.etf[to] = st.etf.get(t, False)
            for s, q in zip(holders, split_cum(whole, list(holders.values()))):
                st.slot_pos[s][to] += q
            if to != t and t in st.last_px and whole:
                st.last_px.setdefault(to, int(Fraction(st.last_px[t]) / Fraction(e["ratio"])))
            elif to == t and t in st.last_px:
                st.last_px[t] = max(1, int((Fraction(st.last_px[t]) - cents(float(Fraction(e.get("cash") or 0)))) / Fraction(e["ratio"])))
            pay = e.get("pay") or e["day"]
            if refund:
                self._return_capital(st, to, refund)
                self._recv(st, "減資退還股款", to, refund, pay, holders)
            lieu = int(frac * Fraction(str(e.get("frac_price") or 0))) * 100
            self._cash_in_lieu(st, to, lieu, e, holders)
        elif a == "delist":
            pay = int(n * Fraction(e.get("payout") or 0)) * 100
            st.realized += pay - st.cost[t]
            st.pos[t] = 0
            st.cost[t] = 0
            for s in holders:
                st.slot_pos[s][t] = 0
            self._recv(st, "下市／收購對價", t, pay, e.get("pay") or e["day"], holders)
        elif a == "rights":
            # 現金增資：除權日取得認購權；認購＝除權日起擁有新股（上市前鎖住）、同時欠一筆繳款日到期的股款。放棄＝沒有分錄，除權跌價照實反映在市值。
            limit = int(n * Fraction(e["ratio"]))
            take = int(e.get("take") or 0)
            if take < 0 or take > limit:
                raise BookError(f"{t} 現增認購 {take} 股超過可認 {limit} 股")
            if take:
                due = int(take * Fraction(e["price"]) * 100)
                if self.strict_cash and st.buying_power() < due:
                    raise BookError(f"{t} 現增股款 {yuan(due):,.0f} 元超過可動用現金 {yuan(st.buying_power()):,.0f} 元")
                hs = list(holders)
                self._add_shares(st, t, take, holders)
                st.cost[t] += due
                st.pending[e["pay"]] -= due
                for s, v in zip(hs, split_cum(due, [holders[s] for s in hs])):
                    st.slot_cash[s] -= v
                if e.get("list_day") and e["list_day"] > e["day"]:
                    st.locked_new.append({"ticker": t, "shares": take, "day": e["list_day"]})
                st.dirty = True
        else:
            raise BookError(f"不認得的公司行動：{a}")

    def _add_shares(self, st, t, whole, holders):
        st.pos[t] += whole
        for s, q in zip(holders, split_cum(whole, list(holders.values()))):
            st.slot_pos[s][t] += q

    def _return_capital(self, st, t, amt):
        cut = min(amt, st.cost[t])
        st.cost[t] -= cut
        st.realized += amt - cut

    def _cash_in_lieu(self, st, t, amt, e, holders):
        if amt > 0:
            self._return_capital(st, t, amt)
            self._recv(st, "畸零股款", t, amt, e.get("list_day") or e.get("pay") or e["day"], holders)

    # ---- 估值
    def _do_mark(self, st, e, eff):
        px, stale = dict(e["px"]), []
        for t, n in st.pos.items():
            if n and t not in px:
                if not e.get("stale_ok") or t not in st.last_px:
                    raise BookError(f"估值缺價格：{t}（停牌請用 allow_stale，會標示為沿用前價）")
                px[t] = st.last_px[t]
                stale.append(t)
        mv = sum(n * px[t] for t, n in st.pos.items() if n)
        div = sum(r["amount"] for r in st.recv if r["kind"] == "股息")
        oth = sum(r["amount"] for r in st.recv if r["kind"] != "股息")
        transit = sum(st.pending.values())
        nav = st.settled + transit + div + oth + mv
        eq = st.capital + st.realized + st.div - st.fees - st.taxes - st.withheld + (mv - sum(st.cost.values()))
        if nav != eq:
            raise AssertionError(f"{e['day']} 資產面與權益面相差 {nav - eq} 分")
        sn = {s: st.slot_cash[s] + sum(n * px[t] for t, n in st.slot_pos[s].items() if n) + sum(r["slots"].get(s, 0) for r in st.recv)
              for s in sorted(set(st.slot_cash) | set(st.slot_pos))}
        if sum(sn.values()) != nav:
            raise AssertionError(f"{e['day']} 分批淨值合計與帳戶相差 {sum(sn.values()) - nav} 分")
        st.last_px.update(px)
        st.last_nav, st.dirty = nav, False
        twr = st.chain * nav / st.seg_base - 1 if st.seg_base else 0.0
        st.rows.append({"day": e["day"], "settled": st.settled, "transit": transit, "div_recv": div, "other_recv": oth, "mv": mv, "nav": nav, "flow": st.day_flow,
                        "capital": st.capital, "pnl": nav - st.capital, "twr": twr, "fees": st.fees, "taxes": st.taxes, "div": st.div, "withheld": st.withheld,
                        "realized": st.realized, "stale": stale, "slots": sn, "n_pos": sum(1 for n in st.pos.values() if n)})

    # ------------------------------------------------------------ 輸出
    @property
    def rows(self) -> list[dict]:
        return self.st.rows

    def statement(self) -> pd.DataFrame:
        """每日日結（元）。"""
        money = ("settled", "transit", "div_recv", "other_recv", "mv", "nav", "flow", "capital", "pnl", "fees", "taxes", "div", "withheld", "realized")
        return pd.DataFrame([{**{k: (yuan(v) if k in money else v) for k, v in r.items() if k not in ("slots", "stale")}, "stale": "、".join(r["stale"])} for r in self.rows])

    def trace(self) -> pd.DataFrame:
        """封存名單 → 委託 → 成交編號 → 交割日 的逐筆追溯。"""
        out = []
        for o in self.st.orders.values():
            base = {"名單": o["ref"], "委託": o["oid"], "日期": o["day"], "代號": o["ticker"], "買賣": "買" if o["side"] == "B" else "賣", "整零": "零股" if o["odd"] else "整股",
                    "委託股數": o["qty"], "限價": yuan(o["limit"]), "未成交": o["qty"] - o["filled"], "結束原因": o["why"] or ("全部成交" if o["filled"] == o["qty"] else "有效")}
            for f in o.get("fills") or [None]:
                out.append({**base, "成交編號": f["fid"] if f else "", "成交股數": f["qty"] if f else 0, "成交價": yuan(f["price"]) if f else None,
                            "手續費": yuan(f["fee"]) if f else 0, "交易稅": yuan(f["tax"]) if f else 0, "交割日": f["settle"] if f else ""})
        return pd.DataFrame(out)

    def root(self) -> str:
        return self.events[-1]["h"] if self.events else ""

    def verify_chain(self) -> bool:
        prev = ""
        for e in self.events:
            if hashlib.sha256((prev + self._canon(e)).encode()).hexdigest() != e["h"]:
                return False
            prev = e["h"]
        return True

    def restated(self) -> "Books":
        """用全部事件從頭重算一本新帳（驗證逐筆更新＝整本重算）。"""
        b = Books(self.fees, self.strict_cash, self.strict_tick, self.name)
        b.events, b.keys, b._corrected = list(self.events), dict(self.keys), self._corrected
        b.st = b._fold(b.events)
        return b


def twr_shift_to_start(rows: list[dict]) -> float:
    """3.49.5 的錯誤算法（把期間內入金移到期初），只留作反例對照，任何頁面都不使用。"""
    v0 = rows[0]["nav"] - rows[0]["flow"] if rows[0]["flow"] and len(rows) > 1 and rows[0]["nav"] != rows[0]["flow"] else rows[0]["capital"]
    fl = rows[-1]["capital"] - rows[0]["capital"]
    return rows[-1]["nav"] / (v0 + fl) - 1


def reconcile(book: Books, broker: list[dict] | None) -> dict:
    """個人實帳每日對帳：broker＝[{day, settled?, nav?, shares?:{ticker: 股數}}]（自行去識別化）。沒有對帳單＝缺件，不用開盤價試算代填。"""
    if not broker:
        return {"state": "缺件", "why": "沒有券商對帳單；此欄保留缺口，不以試算代填", "diffs": []}
    days = [r["day"] for r in book.rows]
    diffs = []
    for b in broker:
        i = bisect_right(days, day_str(b["day"])) - 1
        if i < 0:
            diffs.append({"day": day_str(b["day"]), "item": "日期", "ours": None, "broker": day_str(b["day"])})
            continue
        for k in ("settled", "nav"):
            if b.get(k) is not None and cents(b[k]) != book.rows[i][k]:
                diffs.append({"day": day_str(b["day"]), "item": k, "ours": yuan(book.rows[i][k]), "broker": float(b[k]), "diff": float(b[k]) - yuan(book.rows[i][k])})
    if broker[-1].get("shares") is not None:
        ours = {t: n for t, n in book.st.pos.items() if n}
        for t in sorted(set(ours) | set(broker[-1]["shares"])):
            if ours.get(t, 0) != int(broker[-1]["shares"].get(t, 0)):
                diffs.append({"day": day_str(broker[-1]["day"]), "item": f"{t} 股數", "ours": ours.get(t, 0), "broker": int(broker[-1]["shares"].get(t, 0))})
    return {"state": "相符" if not diffs else "有差異", "diffs": diffs}


def next_days(d, n: int):
    """供測試：d 之後 n 個交易日。"""
    x, out = pd.Timestamp(d).date(), []
    while len(out) < n:
        x += timedelta(days=1)
        if SS.trading("TW", x):
            out.append(str(x))
    return out
