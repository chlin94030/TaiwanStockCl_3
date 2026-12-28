"""v3.52.0 贏或輸 0050 的原因拆成五塊，加起來剛好等於扣成本後的差（驗效報告「前瞻紀錄（短線）落後 → 先分解落後來源」自動做完）。

  一般股與 0050   同一段時間，母池裡所有股票的平均比 0050 多或少多少。0050 有一大半是台積電，這一塊主要在量「沒有重壓台積電」
  產業           挑到的產業比母池平均多或少多少
  選股           在同一個產業裡，挑到的這一檔比同業平均多或少多少。這一塊才是模型的本事
  沒買到         開盤漲停買不到，資金留在現金，錯過（或躲過）的 0050 報酬
  成本           個股來回 0.671%，0050 來回 0.371%，差 0.300 個百分點

每一席用自己的進場、出場開盤（kosto.seatbook），同業與母池平均用同一段時間、同樣開盤到開盤。只描述已經到期的名單，不拿來改模型。"""
from __future__ import annotations

import numpy as np
import pandas as pd

PARTS = ("一般股與 0050", "產業", "選股", "沒買到", "成本")
MIN_PEERS = 3                                                            # 同產業至少三檔才算得出同業平均；不夠就把差別全部算進「選股」


def _pool(B, h: str, date, pools: dict) -> np.ndarray:
    """名單日當時的母池成員；名單日不在現在的換股日裡（換股日程改過）就用最近的前一個換股日。"""
    from .facets import members
    rule, size = pools[h]
    i = int(pd.DatetimeIndex(B.sig_dates).searchsorted(pd.Timestamp(date), "right")) - 1
    return members(B, rule, int(size), i) if i >= 0 else np.zeros(0, int)


def _span(A: dict, js: np.ndarray, e: int, d: int) -> np.ndarray:
    """第 e 天開盤買、第 d 天開盤賣的報酬（每一檔）；沒有開盤價＝NaN。"""
    with np.errstate(invalid="ignore"):
        return (1 + A["OC"][e, js]) * np.prod(1 + A["R"][e + 1: d, js], axis=0) * (1 + A["GAP"][d, js]) - 1


def seats(B, log: list[dict], pools: dict) -> pd.DataFrame:
    """每一席的五塊。pools＝{期間: (母池規則, 規模)}。只收已到期、可比、每一席都結清的名單。"""
    from .seatbook import COST_ETF, COST_STOCK, score_list, tradable_arrays
    A, tix, rows = tradable_arrays(B), {str(t): j for j, t in enumerate(B.tickers)}, []
    sec = np.array([str(s) for s in B.meta.get("sectors") or [""] * len(B.tickers)])
    memo: dict = {}
    for x in log or []:
        h = x.get("h")
        if h not in pools or not x.get("picks"):
            continue
        s = score_list(B, x, A, tix)
        if s is None or not s["matured"] or not s["comparable"]:
            continue
        m = _pool(B, h, x["date"], pools)
        for q, w in zip(s["seats"], s["weights"]):
            r = {"date": str(x["date"])[:10], "h": h, "ticker": q["ticker"], "seat": q["seat"], "weight": float(w), "sector": sec[tix[q["ticker"]]] if q["ticker"] in tix else ""}
            if q["state"] == "未成交":
                rows.append({**r, **dict(zip(PARTS, (0.0, 0.0, 0.0, -q["bench"], COST_ETF)))})
                continue
            key = (q["entry"], q["exit"], h, r["date"])
            if key not in memo:
                memo[key] = _span(A, m, q["entry"], q["exit"]) if len(m) else np.zeros(0)
            v = memo[key]
            ew = float(np.nanmean(v)) if np.isfinite(v).any() else q["bench"]
            peer = v[sec[m] == r["sector"]] if len(m) else v
            peer = peer[np.isfinite(peer)]
            sm = float(peer.mean()) if len(peer) >= MIN_PEERS and r["sector"] else ew
            rows.append({**r, **dict(zip(PARTS, (ew - q["bench"], sm - ew, q["ret"] - sm, 0.0, COST_ETF - COST_STOCK)))})
    return pd.DataFrame(rows, columns=["date", "h", "ticker", "seat", "weight", "sector", *PARTS])


def table(B, log: list[dict], pools: dict) -> pd.DataFrame:
    """每個期間一列：五塊的平均（先在名單裡照資金加權，再跨名單平均），合計＝扣成本後和 0050 的差。"""
    d = seats(B, log, pools)
    if not len(d):
        return pd.DataFrame(columns=["h", "份數", *PARTS, "合計"])
    g = d.assign(**{p: d[p] * d["weight"] for p in PARTS}).groupby(["h", "date"])[list(PARTS)].sum()
    t = g.groupby("h").mean()
    t.insert(0, "份數", g.groupby("h").size())
    t["合計"] = t[list(PARTS)].sum(axis=1)
    return t.reindex([h for h in ("short", "mid", "long") if h in t.index]).reset_index()


def sentence(r) -> str:
    """一句話：合計、最大的一塊、選股這一塊是正是負。"""
    pp = lambda v: f"{100 * v:+.2f}"                                                                      # noqa: E731
    top = max(PARTS, key=lambda p: abs(r[p]))
    return (f"{int(r['份數'])} 份平均{'贏' if r['合計'] >= 0 else '輸'} 0050 {abs(100 * r['合計']):.2f} 個百分點，影響最大的是「{top}」（{pp(r[top])}）；"
            f"同產業裡挑股票這一塊是 {pp(r['選股'])}" + ("，還沒有替名單加分" if r["選股"] <= 0 else "，有加分但樣本還少") + "。")
