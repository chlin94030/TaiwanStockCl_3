"""v3.49.6 帳戶風險：現金鎖死、低消斷路器、回到風險預算的再進場規則、風控與選股分開計分（RC13 第 10 頁、另一份審查第 1 點）。

L＝可接受的最大回撤（自高點）、d＝目前回撤、b＝準備（0.5 個百分點）、s_i＝各部位的歷史壓力跌幅。全程用全精度，只有股數往下取整；顯示的百分比不得回填計算
（0.195÷0.94625＝0.206076618…；先四捨五入成 20.61% 再算，壓力會變成 20.0022%，超過上限）。

舊規則的三個問題
1. 回撤接近 L 時部位縮到幾千元一席，低消成本率 6%～16%，等於付手續費看著錢變少。
2. d ≥ L−b 之後目標曝險＝0，淨值不動、高點不降，永遠回不來（現金鎖死）。
3. 風控的貢獻和選股的貢獻混在一起，看不出是哪一個有用。
v3.49.7（RC14 第 13、14 頁）
· seat_min 不再是寫死的 23,392 元，由費率模型推出（低消 ÷ 佣金率）；改低消只要改一個地方。4 席約 363 萬、8 席約 726 萬是「讓最小一席付得過低消」的策略設定，未達仍可以自己付低消交易。
· 併入 0050 會真的把股票權重搬到 0050（先扣賣不掉與未成交的部位），再重算壓力；不再只寫文字。
· Governor 只接受新的交易日：同一天重複呼叫不前進，當天淨值更正則從前一日狀態重算；日期倒退會丟例外。狀態可存檔、重啟後接續。
· 可用額度＝min(單輪餘裕, 終身餘裕) − 既有部位壓力。終身餘裕不到單輪滿額的 floor 就直接停用，不會等虧到終身底線才停。
本模組的規則（事前寫定，屬研究設定，尚未用真實資料驗證；不會自動套用到正式名單）
· 斷路器：任一席金額低於 seat_min（預設 23,392 元，低消打平點）→ 先減席數；席數 < 4 → 整個股票部位併入 0050；合計仍買不起一席 → 停止新增。
· 再進場：觸發鎖死後，風險高點改為「鎖死時淨值」的條件＝冷卻 cool 個交易日（預設 60）且市場在 200 日線上方。每次重設要在帳上留一筆紀錄，
  並用掉一次額度：總損失上限 total_L（預設 35%）內最多重設到用完為止；超過就停用這套配置，等人決定。這表示 L＝20% 是「每一輪」的上限，不是終身上限。
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import sessions as SS
from .ledger import CostModel
from .structure import seat_weights


def room(L: float, d: float, b: float = 0.005) -> float:
    """還能承受的新壓力（占目前淨值）：1 − (1−L)/(1−d) − b。d＝0 時就是 L − b。"""
    return max(0.0, 1.0 - (1.0 - L) / (1.0 - d) - b)


def life_room(nav: float, first: float, total_L: float, b: float = 0.005) -> float:
    """離終身底線還能承受的新壓力（占目前淨值）：1 − first×(1−total_L)/nav − b。例：100→67.24、底線 65 → 2.83%。"""
    return max(0.0, 1.0 - first * (1.0 - total_L) / nav - b) if nav > 0 else 0.0


def scale(mix: dict, stress: dict, L: float, d: float = 0.0, b: float = 0.005, budget: float | None = None) -> dict:
    """等比例縮放到壓力上限（全精度）。budget 有給就用它（例如已取單輪與終身餘裕的較小者）。回傳 {mix, cash, stress, k}。"""
    s = sum(mix[k] * stress[k] for k in mix)
    k = min(1.0, (room(L, d, b) if budget is None else max(0.0, budget)) / s) if s > 0 else 0.0
    m = {x: v * k for x, v in mix.items()}
    return {"mix": m, "cash": 1.0 - sum(m.values()), "stress": s * k, "k": k}


def lock_drawdown(L: float, b: float = 0.005) -> float:
    """目標曝險變成 0 的回撤：d* ＝ 1 − (1−L)/(1−b)。"""
    return 1.0 - (1.0 - L) / (1.0 - b)


@dataclass(frozen=True)
class Rules:
    L: float = 0.20
    b: float = 0.005
    batches: int = 4
    seats: int = 8
    seat_min: float | None = None                  # 每席最低金額；None＝由費率模型推出（低消 ÷ 佣金率，20 元 6 折＝23,392 元）
    min_seats: int = 4
    cool: int = 60
    total_L: float = 0.35
    floor: float = 0.25                            # 剩餘額度低於滿額 25% 就算鎖定（部位越縮越小時只會趨近 0，不會剛好等於 0，不能等它歸零）


def seat_floor(r: Rules, cm: CostModel) -> float:
    return float(r.seat_min) if r.seat_min is not None else (cm.min_fee_board / cm.comm if cm.comm > 0 else 0.0)


def plan(capital: float, mix: dict, stress: dict, r: Rules = Rules(), d: float = 0.0, stock: str = "mid", cm: CostModel = CostModel(), pending: float = 0.0,
         locked: float = 0.0, bench: str = "0050", budget: float | None = None, cash: float | None = None, settle_due: float = 0.0) -> dict:
    """目前淨值 capital 的配置。先扣：未成交買單 pending、賣不掉的部位 locked（元）占用股票額度與壓力；已買未交割 settle_due 占用現金 cash。
    budget＝可用壓力額度（Governor 給的 min(單輪, 終身)）；沒給就只看單輪。買不起 min_seats 席 → 股票權重搬到 0050，權重、現金、壓力一起重算。"""
    top = room(r.L, d, r.b) if budget is None else max(0.0, budget)
    q = scale(mix, stress, r.L, d, r.b, top)
    m = dict(q["mix"])
    b0 = m.get(stock, 0.0) * capital / r.batches                    # 不併入 0050、硬要買 seats 席時的成本（對照用）
    f0 = float(2 * np.maximum(cm.min_fee_board, b0 * seat_weights(r.seats) * cm.comm).sum() / b0) if b0 > 0 else None
    if_stock = {"weights": dict(q["mix"]), "cash": q["cash"], "batch": b0, "seat_avg": b0 / r.seats, "fee_only": f0, "round_trip": None if f0 is None else f0 + cm.tax_stock + 2 * cm.slip_stock}
    occ = (pending + locked) / capital if capital > 0 else 0.0
    want = m.get(stock, 0.0)
    over = occ > want + 1e-12
    if over:                                                       # 動不了的部位已超過目標：先吃掉壓力額度，其餘資產再縮
        rest = {k: v for k, v in m.items() if k != stock}
        rs = sum(v * stress[k] for k, v in rest.items())
        left = max(0.0, top - occ * stress[stock])
        f = min(1.0, left / rs) if rs > 0 else 0.0
        m = {**{k: v * f for k, v in rest.items()}, stock: occ}
    amt = m.get(stock, 0.0) * capital
    free = max(0.0, amt - pending - locked)
    if cash is not None:
        free = min(free, max(0.0, cash - settle_due - pending))
    floor = seat_floor(r, cm)
    usable = free / r.batches
    seats, why = r.seats, ""
    while seats >= r.min_seats and usable * float(np.min(seat_weights(seats))) < floor:
        seats -= 1
    if seats < r.min_seats:
        seats = 0
        if top <= 1e-12:
            why = "風險額度用完，停止新增"
        else:
            move = max(0.0, m.get(stock, 0.0) - occ)
            m[stock] = m.get(stock, 0.0) - move
            fixed = sum(v * stress[k] for k, v in m.items())
            sb = stress.get(bench, stress[stock])
            add = min(move, max(0.0, top - fixed) / sb) if sb > 0 else move
            m[bench] = m.get(bench, 0.0) + add
            why = "每席低於低消打平點，股票部位併入 0050" + ("（動不了的部位留在原處）" if occ > 0 else "")
    amt = m.get(stock, 0.0) * capital
    batch = amt / r.batches
    st = sum(v * stress[k] for k, v in m.items())
    if seats and batch > 0:
        w = seat_weights(r.seats)
        f = float(2 * np.maximum(cm.min_fee_board, batch * w * cm.comm).sum() / batch)
    else:
        f = None
    return {"d": d, "target": q["mix"], "if_stock": if_stock, "weights": m, "cash": 1.0 - sum(m.values()), "stock_amount": amt, "batch": batch, "seat_avg": batch / r.seats, "fee_only": f,
            "round_trip": None if f is None else f + cm.tax_stock + 2 * cm.slip_stock, "stress": st, "seats": seats, "seat_floor": floor, "budget": top,
            "budget_left": max(0.0, top - st), "free_stock": free, "action": why or ("照常" if seats == r.seats else f"減為 {seats} 席"), "overcommitted": over}


def min_capital(mix: dict, stress: dict, r: Rules = Rules(), d: float = 0.0, stock: str = "mid", cm: CostModel = CostModel(), seats: int | None = None) -> float:
    """讓最小一席也付得過低消的總資金（預設算到 min_seats 席）。這是策略設定，不是交易所或券商的門檻。"""
    w = scale(mix, stress, r.L, d, r.b)["mix"].get(stock, 0.0)
    return math.inf if w <= 0 else r.batches * seat_floor(r, cm) / float(np.min(seat_weights(seats or r.min_seats))) / w


class Governor:
    """逐日風險狀態：RUN → LOCK（目標曝險歸零或併 0050）→ 冷卻＋趨勢條件成立 → 重設風險高點 → …；自起點虧損碰到終身上限、或終身餘裕不到單輪滿額的 floor → STOP。

    · 只吃新的交易日。同一天再呼叫一次不會多算一天；同一天淨值更正 → 回到前一日狀態重算。日期倒退 → ValueError。日期字串遇到休市日 → 不前進並標明。
    · state_dict()／from_dict() 可存成 JSON，重啟後逐日結果與不中斷完全相同。"""
    FIELDS = ("peak", "first", "state", "wait", "last", "n")

    def __init__(self, r: Rules = Rules(), start: float = 1.0):
        self.r, self.peak, self.first, self.state, self.wait, self.log = r, start, start, "RUN", 0, []
        self.last, self.n, self._prev, self._nav = None, 0, None, None

    # ---- 存檔與還原
    def state_dict(self) -> dict:
        return {"v": 1, "rules": asdict(self.r), **{k: getattr(self, k) for k in self.FIELDS}, "log": [dict(e) for e in self.log], "prev": self._prev, "nav": self._nav}

    @classmethod
    def from_dict(cls, x: dict) -> "Governor":
        if x.get("v") != 1:
            raise ValueError("看不懂的風控狀態版本")
        g = cls(Rules(**x["rules"]), x["first"])
        for k in cls.FIELDS:
            setattr(g, k, x[k])
        g.log, g._prev, g._nav = [dict(e) for e in x["log"]], x.get("prev"), x.get("nav")
        return g

    def _core(self) -> dict:
        return {**{k: getattr(self, k) for k in self.FIELDS}, "nlog": len(self.log)}

    @staticmethod
    def _day(day):
        """整數（模擬用的第幾天）或日期。回傳 (可比較的鍵, 是否交易日)。"""
        if isinstance(day, (int, np.integer)):
            return int(day), True
        d = str(pd.Timestamp(day).date())
        try:
            return d, bool(SS.trading("TW", pd.Timestamp(d).date()))
        except ValueError:                                            # 行事曆沒涵蓋的年份：以有淨值為準
            return d, True

    def step(self, day, nav: float, uptrend: bool, stress: float = 0.0) -> dict:
        """stress＝既有部位的壓力（占淨值），從可用額度裡先扣。"""
        key, open_ = self._day(day)
        if not (isinstance(nav, (int, float, np.floating)) and math.isfinite(nav) and nav > 0):
            raise ValueError(f"淨值不合法：{nav}")
        if self.last is not None:
            if type(key) is not type(self.last):
                raise ValueError("日期格式前後不一致")
            if key < self.last:
                raise ValueError(f"日期倒退：已處理到 {self.last}，又收到 {key}")
            if key == self.last:
                if nav == self._nav:
                    return {**self._out(key, nav, stress), "note": "同一天重複，不前進"}
                p = self._prev                                        # 當天淨值更正：回到前一日狀態重算，天數只算一次
                for k in self.FIELDS:
                    setattr(self, k, p[k])
                self.log = self.log[: p["nlog"]]
        if not open_:
            return {**self._out(key, nav, stress), "note": "休市日，不前進"}
        self._prev = self._core()
        self._advance(key, nav, uptrend)
        self.last, self._nav, self.n = key, float(nav), self.n + 1
        return self._out(key, nav, stress)

    def _advance(self, day, nav, uptrend):
        r = self.r
        if self.state == "STOP":
            return
        self.peak = max(self.peak, nav)
        d, full = 1 - nav / self.peak, r.L - r.b
        life = life_room(nav, self.first, r.total_L, r.b)
        if life / full < r.floor:
            self.state = "STOP"
            why = f"自起點損失達 {r.total_L:.0%}" if nav <= self.first * (1 - r.total_L) else f"離終身底線只剩 {life:.2%}，不到單輪滿額的 {r.floor:.0%}；等人決定"
            self.log.append({"day": str(day), "event": "停用", "why": why, "nav": nav})
        elif self.state == "RUN" and room(r.L, d, r.b) / full < r.floor:
            self.state, self.wait = "LOCK", 0
            self.log.append({"day": str(day), "event": "鎖定", "why": f"回撤 {d:.2%}，剩餘額度不到滿額的 {r.floor:.0%}", "nav": nav})
        elif self.state == "LOCK":
            self.wait += 1
            if self.wait >= r.cool and uptrend:
                self.log.append({"day": str(day), "event": "重設風險高點", "why": f"冷卻 {self.wait} 個交易日且在長期均線上", "nav": nav, "old_peak": self.peak})
                self.peak, self.state = nav, "RUN"

    def _out(self, day, nav, stress=0.0):
        r = self.r
        d = 1 - nav / max(self.peak, nav)
        rr, lr = room(r.L, d, r.b), life_room(nav, self.first, r.total_L, r.b)
        budget = max(0.0, min(rr, lr) - stress) if self.state == "RUN" else 0.0
        return {"day": str(day), "state": self.state, "d": d, "round_room": rr, "life_room": lr, "budget": budget, "exposure": min(1.0, budget / (r.L - r.b)), "wait": self.wait}


def feed(g: Governor, rows: list[dict], uptrend) -> list[dict]:
    """輸入端防護：rows＝[{day, nav}]（可亂序、可重複）。同一天淨值不同 → 拒收，不挑一個；已處理過的日子略過。uptrend(day) → bool。"""
    by = {}
    for x in rows:
        k, _ = Governor._day(x["day"])
        if k in by and by[k] != float(x["nav"]):
            raise ValueError(f"{k} 有兩個不同的淨值，請先更正來源")
        by[k] = float(x["nav"])
    return [g.step(k, by[k], uptrend(k)) for k in sorted(by) if g.last is None or k > g.last]


def split_eval(stock_r, bench_r, w_stock, w_bench, cash_r: float = 0.0) -> dict:
    """兩個問題分開問（日報酬、每日實際權重）：
    ① 選股：股票部位滿倉 對 0050 滿倉（同日期、費後）；② 風控：實際配置 對「同平均曝險、不擇時」的固定組合。
    ②＞0 才代表擇時減碼有價值；只是曝險低造成的回撤小，不算風控的功勞。"""
    s, b, ws, wb = (np.asarray(x, float) for x in (stock_r, bench_r, w_stock, w_bench))
    lg = lambda x: float(np.log1p(x).sum())                          # noqa: E731

    def mdd(x):
        c = np.cumprod(1 + x)
        return float((c / np.maximum.accumulate(np.r_[1.0, c])[1:] - 1).min())
    act = ws * s + wb * b + (1 - ws - wb) * cash_r
    fix = ws.mean() * s + wb.mean() * b + (1 - ws.mean() - wb.mean()) * cash_r
    return {"select_log": lg(s) - lg(b), "stock_mdd": mdd(s), "bench_mdd": mdd(b), "overlay_log": lg(act) - lg(fix), "actual_mdd": mdd(act), "same_exposure_mdd": mdd(fix),
            "avg_stock": float(ws.mean()), "avg_bench": float(wb.mean()), "avg_cash": float((1 - ws - wb).mean()), "vs_bench_log": lg(act) - lg(b)}


def breakeven_stock_return(bench: float, w_stock: float, w_bench: float, cash: float = 0.015) -> float:
    """要贏過 100% 0050，股票部位的年報酬需要多少：(bench − w_b·bench − w_c·cash) ÷ w_s。"""
    return (bench - w_bench * bench - (1 - w_stock - w_bench) * cash) / w_stock if w_stock > 0 else math.nan
