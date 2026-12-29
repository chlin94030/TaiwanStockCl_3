"""v3.54.0 每一檔要付多少、可能怎麼晃：名單上直接看得到的「成本」與「風險」。成本和逐單帳本（kosto/rc20_ledger.py）同一個公式；風險是這一檔自己最近兩年的事實，不是預測。"""
from __future__ import annotations

import numpy as np

from .rc20_ledger import Cost, tick


def cost_of(px: float, adv: float, vol: float, amount: float, c: Cost = Cost()) -> dict:
    """買進再賣出一次：手續費（有低消）、交易稅、半個價差兩次、市場衝擊兩次。回傳元與比例。"""
    if not (px > 0 and amount > 0):
        return {}
    fee = 2 * max(np.floor(amount * c.fee), c.min_fee)
    spread = 2 * amount * max(c.floor, c.ticks * float(tick(px)) / px)
    imp = 2 * amount * c.impact * (vol if vol > 0 else .03) * (amount / adv) ** .5 if adv > 0 else 0.0
    tax = amount * c.tax
    t = fee + tax + spread + imp
    return {"amount": float(amount), "fee": float(fee), "tax": float(tax), "spread": float(spread), "impact": float(imp), "total": float(t), "pct": float(t / amount)}


def swing(r: np.ndarray, H: int, look: int = 500) -> dict:
    """最近兩年，任意抱 H 個交易日：中間一半落在哪裡、二十次裡最差的那一次大概多少、從高點跌最深多少。"""
    x = np.asarray(r, float)[-look:]
    x = np.log1p(np.where(np.isfinite(x), x, 0.0))
    if len(x) < max(120, 2 * H):
        return {}
    c = np.r_[0.0, np.cumsum(x)]
    w = np.expm1(c[H:] - c[:-H])
    return {"H": int(H), "q25": float(np.quantile(w, .25)), "q75": float(np.quantile(w, .75)), "bad": float(np.quantile(w, .05)), "mdd": float(1 - np.exp((c - np.maximum.accumulate(c)).min())), "n": int(len(w))}


def of(B, j: int, H: int, capital: float, K: int = 8, step: int = 5, c: Cost = Cost()) -> dict:
    """名單上的一席：資金 ÷ 批數 ÷ 檔數。"""
    px, adv, vol = (float(np.nan_to_num(np.asarray(B.a[k][-1, j], float))) for k in ("CLOSE", "CAP", "VOL60"))
    return {"cost": cost_of(px, adv, vol, capital / max(1, H // step) / K, c), "swing": swing(np.asarray(B.a["R"][:, j], float), H)}


def line(x: dict | None) -> str:
    """名單那一列的一句話。"""
    c, s = (x or {}).get("cost") or {}, (x or {}).get("swing") or {}
    p = [f"<span title='買進再賣出一次的估計總成本'>來回成本 <b>{100 * c['pct']:.2f}%</b></span>"] if c else []
    p += [f"<span title='最近兩年任意抱 {s['H']} 天，二十次裡最差的那一次；不是上限'>壞的 {s['H']} 天 <b>−{100 * abs(min(s['bad'], 0)):.0f}%</b></span>"] if s else []
    return "".join(p)


def rows(x: dict | None) -> list[tuple]:
    """點開以後的明細。"""
    c, s = (x or {}).get("cost") or {}, (x or {}).get("swing") or {}
    f = lambda v: f"{v:+.0%}".replace("-", "−")                                                                   # noqa: E731
    out = [("一席買賣一次", f"約 {c['total']:,.0f} 元，{100 * c['pct']:.2f}%（買 {c['amount']:,.0f} 元）"), ("其中", f"手續費 {c['fee']:,.0f}、稅 {c['tax']:,.0f}、價差 {c['spread']:,.0f}、衝擊 {c['impact']:,.0f}")] if c else []
    return out + ([(f"抱 {s['H']} 天通常落在", f"{f(s['q25'])}～{f(s['q75'])}"), ("二十次裡最差那次", f"{f(s['bad'])} 或更差"), ("兩年內從高點跌最深", f"−{s['mdd']:.0%}")] if s else [])
