"""交易成本試算（v3.49.5 起；v3.49.6 把帳本與重播搬到 books.py／replay.py）。

1. CostModel：手續費（折扣、整股／零股各自的最低手續費、整數無條件捨去）、證交稅（股票 0.3%、ETF 0.1%）、滑價（股票／ETF 分開）。
2. ratio_return()＝RC12 第 12 頁、RC13 第 5 頁的比例試算公式，只用來核對算例，不是帳。
3. batch_cost()／fit_order_size()：批次成本率與可下單股數。
3.49.5 的 Ledger（賣款當天就變現金、用移到期初法算報酬、從價格倒推股息）與 replay（用未發生的開盤價定股數）已移除，不保留相容介面。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


# ------------------------------------------------------------------------------------------------ 成本
@dataclass(frozen=True)
class CostModel:
    fee_rate: float = 0.001425
    discount: float = 0.6
    min_fee_board: float = 20.0          # 整股每筆最低手續費（依券商而定，未必是 20 元）
    min_fee_odd: float = 20.0            # 零股每筆最低手續費（有些券商 1 元；請依自己的券商設定）
    tax_stock: float = 0.003
    tax_etf: float = 0.001
    slip_stock: float = 0.001            # 單邊滑價
    slip_etf: float = 0.0005

    @property
    def comm(self) -> float:
        return self.fee_rate * self.discount

    def fee(self, amount: float, odd: bool = False) -> int:
        if amount <= 0:
            return 0
        return int(max(self.min_fee_odd if odd else self.min_fee_board, math.floor(amount * self.comm)))

    def tax(self, amount: float, etf: bool = False) -> int:
        return int(math.floor(max(0.0, amount) * (self.tax_etf if etf else self.tax_stock)))

    def slip(self, etf: bool = False) -> float:
        return self.slip_etf if etf else self.slip_stock


def ratio_return(buy: float, sell: float, div: float = 0.0, etf: bool = False, cm: CostModel = CostModel(), slip_mult: float = 1.0) -> float:
    """RC12 p.12 的比例試算：[賣價×(1−滑價)×(1−佣金−稅)＋應得股息] ／ [買價×(1＋滑價)×(1＋佣金)] − 1（不含低消、排隊、成交量）。"""
    s = cm.slip(etf) * slip_mult
    t = cm.tax_etf if etf else cm.tax_stock
    return (sell * (1 - s) * (1 - cm.comm - t) + div) / (buy * (1 + s) * (1 + cm.comm)) - 1


def gross_return(buy: float, sell: float, div: float = 0.0) -> float:
    return (sell + div) / buy - 1


def batch_cost(batch: float, seats: int = 8, cm: CostModel = CostModel(), weights=None) -> dict:
    """RC12 p.8：一批資金分給 seats 席（預設名次加權 (1.5−j/7)/8），每席買賣各一筆，單邊佣金取「低消」與「金額×佣金率」大者，
    另加賣出稅與雙邊滑價；不取整。回傳來回成本占批次資金比例與觸低消席數。"""
    from .structure import seat_weights
    w = np.asarray(weights if weights is not None else seat_weights(seats), float)
    tot, hits = 0.0, 0
    for wi in w:
        a = batch * wi
        f = max(cm.min_fee_board, a * cm.comm)
        hits += int(a * cm.comm < cm.min_fee_board)
        tot += 2 * f + a * cm.tax_stock + a * 2 * cm.slip_stock
    return {"rate": tot / batch if batch > 0 else float("nan"), "min_fee_seats": hits, "breakeven": cm.min_fee_board / cm.comm}


def fit_order_size(budget: float, price: float, cm: CostModel = CostModel(), etf: bool = False, odd_lot: bool = True, lot: int = 1000) -> dict:
    """RC12 p.8：風控給的金額上限要「迭代」納入計畫成本、可買股數與零股條件，再向下取可行股數（不保證最大損失）。
    回傳 {shares, board, odd, amount, fee, total, slack}；買不起一股（或一張）就是 0。"""
    px = price * (1 + cm.slip(etf))
    sh = int(budget // (px * (1 + cm.comm))) if px > 0 else 0
    if not odd_lot:
        sh = (sh // lot) * lot
    while sh > 0:
        board, odd = (sh // lot) * lot, sh % lot
        fee = (cm.fee(board * px) if board else 0) + (cm.fee(odd * px, odd=True) if odd else 0)
        tot = sh * px + fee
        if tot <= budget + 1e-9:
            return {"shares": sh, "board": board, "odd": odd, "amount": sh * px, "fee": fee, "total": tot, "slack": budget - tot}
        sh -= lot if not odd_lot else 1
    return {"shares": 0, "board": 0, "odd": 0, "amount": 0.0, "fee": 0, "total": 0.0, "slack": budget}
