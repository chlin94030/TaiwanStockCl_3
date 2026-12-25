"""v3.34「我有 X 元，怎麼買？」個股＋ETF 綜合推薦順序與股數（零股）。

順序＝角色：① 核心 ETF（0050，或同指數、費用較低的 006208）→ ② 台積電（推薦組合有台積電時）→ ③ 模型個股（依名次）。
比例＝模型全面體檢選出的「推薦組合」（kosto/checkup.py）。金額小時：每檔至少 min_pos 元（避免手續費吃掉報酬），
不夠的名單股從後面的名次開始拿掉、比例還給前面的名單股。股數一律算零股（整股＝每 1,000 股一張）。
"""
from __future__ import annotations

import math

FEE = 0.001425                         # 券商手續費（買進，未折扣）
SELL_TAX = 0.003                       # 證交稅（賣出時，ETF 為 0.1%）
ETF_TAX = 0.001


def fee_of(amount: float, discount: float = 0.6, min_fee: float = 1.0) -> float:
    return max(min_fee, math.floor(amount * FEE * discount)) if amount > 0 else 0.0


def shares_for(budget: float, price: float, discount: float = 0.6, min_fee: float = 1.0) -> int:
    """預算內可買的股數（含手續費）。"""
    if not price or not math.isfinite(price) or not math.isfinite(budget) or price <= 0 or budget <= 0:
        return 0
    n = int(budget // price)
    while n > 0 and n * price + fee_of(n * price, discount, min_fee) > budget + 1e-9:
        n -= 1
    return n


def trim_small(stocks: list[dict], stock_budget: float, min_pos: float) -> list[dict]:
    """名單股每檔至少 min_pos 元：從名次後面開始拿掉，比例按原比重還給留下的名單股。"""
    keep = [dict(s) for s in stocks if s.get("w", 0) > 0]
    while keep:
        tot = sum(s["w"] for s in keep)
        small = [s for s in keep if stock_budget * s["w"] / tot < min_pos]
        if not small:
            break
        if len(keep) == 1:                                             # 只剩一檔也不夠 → 一檔都不買
            return []
        keep = keep[:-1]
    tot = sum(s["w"] for s in keep) or 1.0
    for s in keep:
        s["w"] = s["w"] / tot
    return keep


def plan(amount: float, mix: dict, core: dict | None, anchor: dict | None, stocks: list[dict], discount: float = 0.6,
         min_fee: float = 1.0, min_pos: float = 3000.0) -> dict:
    """mix＝{"0050": 比例, "TSMC": 比例, "stocks": 比例}；core／anchor＝{code, name, price}；stocks＝[{code, name, price, w（名次權重）, why}]。
    回傳 {rows: [{order, code, name, role, w_target, budget, shares, cost, fee, why}], cash, fee_total, fee_drag}。"""
    rows = []
    w_core, w_anchor, w_stock = float(mix.get("0050", 0)), float(mix.get("TSMC", 0)), float(mix.get("stocks", 0))
    if not all(math.isfinite(v) and v >= 0 for v in (amount,w_core,w_anchor,w_stock,min_fee,discount,min_pos)) or w_core+w_anchor+w_stock > 1+1e-10:
        raise ValueError("資金與比例必須有限且非負，總配置不得超過 100%")
    if any(not math.isfinite(s.get("w",0)) or s.get("w",0)<0 for s in stocks):
        raise ValueError("權重錯誤")
    reserve = max(0, amount * (1-w_core-w_anchor-w_stock))
    kept = trim_small(stocks, amount * w_stock, min_pos) if w_stock > 0 else []
    if w_stock > 0 and not kept:                                       # 錢太少、一檔都買不起 → 全部放核心 ETF
        w_core, w_stock = w_core + w_stock, 0.0
    items = []
    if w_core > 0 and core:
        items.append({**core, "role": "核心 ETF", "w_target": w_core,
                      "why": core.get("why", "大盤型 ETF：不用選股、分散 50 檔；台積電約占六成")})
    if w_anchor > 0 and anchor:
        items.append({**anchor, "role": "權值股", "w_target": w_anchor, "why": anchor.get("why", "規則選出的組合裡的台積電部位")})
    for s in kept:
        items.append({**s, "role": "模型個股", "w_target": w_stock * s["w"]})
    cash = float(amount)
    done = {}
    core_k = next((k for k, it in enumerate(items) if it["role"] == "核心 ETF" and it.get("price")), None)
    order = [k for k in range(len(items)) if k != core_k] + ([core_k] if core_k is not None else [])
    if len({it["code"] for it in items}) != len(items):
        raise ValueError("同一代碼重複，請先合併部位")
    for k in order:                                                    # 先算個股與權值股；核心 ETF 最後算，吃掉零股湊不整的餘額
        it = items[k]
        budget = min(amount * it["w_target"], max(0, cash-reserve)) if k != core_k else max(cash-reserve, 0.0)
        n = shares_for(budget, it.get("price") or 0, discount, min_fee)
        cost = n * it["price"] if n else 0.0
        fee = fee_of(cost, discount, min_fee) if n else 0.0
        cash -= cost + fee
        done[k] = {"code": it["code"], "name": it.get("name", ""), "role": it["role"], "w_target": it["w_target"],
                   "budget": budget, "shares": n, "lots": n // 1000, "odd": n % 1000, "price": it.get("price"), "cost": cost, "fee": fee,
                   "why": it.get("why", "") if n else "未配置，價格無效或預算不足"}
    for k in range(len(items)):
        rows.append({"order": k + 1, **done[k]})
    fee_total = sum(r["fee"] for r in rows)
    return {"rows": rows, "cash": cash, "fee_total": fee_total, "fee_drag": fee_total / amount if amount else 0.0,
            "dropped": [s["code"] for s in stocks if s["code"] not in {k["code"] for k in kept}] if w_stock > 0 else []}
