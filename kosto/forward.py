"""v1.9 前瞻紀錄：每天實際公布的名單，照「隔日開盤買進、持有 H 個交易日、開盤賣出」計算（不經回測挑選；是重播，不是券商成交）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


from .seatbook import COST_STOCK

COST_RT = COST_STOCK                                               # 個股來回 0.671%（手續費 6 折、滑價單邊 0.1%、證交稅 0.3%）
COLS_FORMAL = ("原始已到期", "完整可比", "排除", "勝率分母")


def entry_returns(B, log: list[dict]) -> pd.DataFrame:
    """每一筆名單一列，不會因為缺行情而消失。逐席規則見 kosto.seatbook：買不到或查不到的席位留現金，名次權重不重分配。
    ret／ret_half／ret_w＝等權、半斜率、正式名次權重的毛報酬；net_* 再扣個股來回成本（只扣有買到的席位、只扣到期的）；
    bench＝同期 0050（開盤對開盤）、bench_net 再扣 0050 自己的來回成本；comparable＝能不能進正式統計，excluded_why＝原因。"""
    if not log or "R" not in B.a:
        return pd.DataFrame()
    from .seatbook import score_list, tradable_arrays
    A, tix = tradable_arrays(B), {t: j for j, t in enumerate(B.tickers)}
    rows = []
    for x in log:
        s = score_list(B, x, A, tix)
        if s is None:
            continue
        rows.append({**x, "ret": s["eq"][0], "bench": s["bench"], "matured": s["matured"], "held_days": s["held_days"], "ret_w": s["w"][0], "net_w": s["w"][1], "basis": s["basis"],
                     "ret_half": s["half"][0], "net_eq": s["eq"][1], "net_half": s["half"][1], "bench_net": s["bench_net"], "n_seats": s["n_seats"], "missing": s["missing"], "unfilled": s["unfilled"],
                     "stuck": s["stuck"], "delayed": s["delayed"], "comparable": s["comparable"], "excluded_why": s["excluded_why"], "stress_net": s["stress_net"]})
    return pd.DataFrame(rows)


def summary(B, log: list[dict]) -> pd.DataFrame:
    """各期間摘要。v3.49.8：只有「到期、席位完整、0050 同樣開盤對開盤」的名單進正式統計（完整可比）；其餘照樣計數並列出排除原因，不混進平均與勝率。"""
    t = entry_returns(B, log)
    if t.empty:
        return pd.DataFrame()
    t["excess"] = t["ret"] - t["bench"]
    t["x_w"], t["x_both"] = t["net_w"] - t["bench"], t["net_w"] - t["bench_net"]
    v = t.dropna(subset=["ret"])
    g = v.groupby("h")
    out = pd.DataFrame({"筆數": g.size(), "已到期": g["matured"].sum(), "平均報酬": g["ret"].mean(), "0050同期": g["bench"].mean(),
                        "平均超額": g["excess"].mean(), "勝過0050比例": g["excess"].apply(lambda s: float((s > 0).mean()))})
    win = lambda s: float((s > 0).mean()) if len(s) else np.nan                                                  # noqa: E731
    m, o = v[v["comparable"]].groupby("h"), v[~v["matured"].astype(bool)].groupby("h")
    out["原始已到期"] = t[t["matured"]].groupby("h").size()
    out["完整可比"] = m.size()
    out["排除"] = out["原始已到期"].fillna(0) - out["完整可比"].fillna(0)
    out["排除原因"] = t[t["matured"] & ~t["comparable"]].groupby("h")["excluded_why"].apply(lambda s: "；".join(f"{k} {n} 份" for k, n in s.value_counts().items()))
    out["勝率分母"] = m.size()
    q = t[t["matured"] & t["stress_net"].notna() & t["bench_net"].notna()]
    out["全部到期、保守值（兩邊都扣成本）"] = (q["stress_net"] - q["bench_net"]).groupby(q["h"]).mean()          # v3.49.9：含被排除的；賣不掉的最後價再打七折
    # v3.42 已到期／持有中分開（上面的「平均超額」含還沒到期、以市價計的名單）
    out["已到期平均超額"], out["已到期勝率"] = m["excess"].mean(), m["excess"].apply(win)
    # v3.49.7 正式名單的名次權重、扣成本、同樣開盤對開盤；v3.49.8 另列兩邊都扣成本、以及同一批名單的三種斜率
    out["到期費後超額（名次權重）"], out["到期費後勝率"] = m["x_w"].mean(), m["x_w"].apply(win)
    out["到期費後超額（兩邊都扣成本）"] = m["x_both"].mean()
    for k, zh in (("net_eq", "等權"), ("net_half", "半斜率")):
        out[f"到期費後超額（{zh}）"] = v[v["comparable"]].assign(x=lambda q, k=k: q[k] - q["bench"]).groupby("h")["x"].mean()
    out["持有中平均超額"] = o["excess"].mean()
    # v3.49.1 同儕審查 R-09：每天一份名單、持有 H 天 → 相鄰名單高度重疊。另列「不重疊」的份數；v3.49.8 起毛等權與費後名次權重並列，不再只取毛等權
    ind, inw = independent(B, v[v["comparable"]]), independent(B, v[v["comparable"]], "x_w")
    out["不重疊已到期份數"] = pd.Series({h: len(z) for h, z in ind.items()}, dtype=float)
    out["不重疊平均超額"] = pd.Series({h: float(np.mean(z)) if z else np.nan for h, z in ind.items()}, dtype=float)
    inb = independent(B, v[v["comparable"]], "x_both")
    out["不重疊費後超額（兩邊都扣成本）"] = pd.Series({h: float(np.mean(z)) if z else np.nan for h, z in inb.items()}, dtype=float)      # v3.49.9：全 App 判斷輸贏只用這個口徑
    out["不重疊費後超額（名次權重）"] = pd.Series({h: float(np.mean(z)) if z else np.nan for h, z in inw.items()}, dtype=float)
    return out.reindex([h for h in ("short", "mid", "long") if h in out.index])


def tilt_table(B, log: list[dict], boot: int = 4000) -> list[dict]:
    """v3.49.8（RC15 第 14 頁第二個問題）：同一批封存名單，只換斜率。等權 12.5%、半斜率 15.625%→9.375%、現行 18.75%→6.25%；配對差的 90% 日期區塊區間。只看正式可比的名單。"""
    from .evidence import block_ci
    t = entry_returns(B, log)
    if t.empty:
        return []
    out = []
    for h, g in t[t["comparable"]].groupby("h"):
        g = g.sort_values("date")
        H = int(g["days"].iloc[0]) if "days" in g else 20
        for nm, k in (("等權", "net_eq"), ("半斜率", "net_half"), ("現行", "net_w")):
            d = (g[k] - g["net_eq"]).to_numpy(float)
            lo, hi = block_ci(d, H, boot=boot, overlap=True)
            out.append({"h": h, "tilt": nm, "lists": len(g), "net": float(g[k].mean()), "vs_0050": float((g[k] - g["bench"]).mean()), "vs_equal": float(d.mean()), "lo": lo, "hi": hi})
    return out


def independent(B, matured: pd.DataFrame, col: str = "excess") -> dict:
    """已到期紀錄中，持有期互不重疊的子集合（由最早一筆開始，下一筆的進場日至少在上一筆出場日之後）的超額報酬（col 那一欄）。"""
    out = {}
    if matured is None or matured.empty:
        return out
    days = B.days
    for h, g in matured.groupby("h"):
        last, vals = -10**9, []
        for _, x in g.sort_values("date").iterrows():
            t = int(days.searchsorted(pd.Timestamp(x["date"])))
            if t >= last + int(x.get("days", 20)) + 1:
                vals.append(float(x[col]))
                last = t
        out[h] = vals
    return out


def formal_counts(B, log: list[dict], step: int = 5) -> pd.DataFrame:
    """v3.49.5（RC12 p.4「前瞻數量需要先對帳」）：每個期間分列——每日名單份數、其中封存（23:00 後定版）份數、
    輪動批次數（每 step 個交易日一批）、已到期份數、不重疊的已到期區間數。正式統計只用封存且到期的不重疊區間；未封存的只能標為重播／描述。"""
    if not log:
        return pd.DataFrame()
    days = pd.DatetimeIndex(B.days)
    rows = []
    for h in sorted({e.get("h") for e in log}):
        g = sorted((e for e in log if e.get("h") == h), key=lambda e: str(e["date"]))
        H = int(g[0].get("days", 20)) if g else 20
        idx = [int(days.searchsorted(pd.Timestamp(e["date"]))) for e in g]
        mat = [i for i in idx if i + H + 1 < len(days)]
        mat_sealed = [i for i, e in zip(idx, g) if i + H + 1 < len(days) and e.get("sealed")]
        batches = len({i // step for i in idx})

        def nonoverlap(xs):
            last, n = -10**9, 0
            for i in sorted(xs):
                if i >= last + H + 1:
                    n, last = n + 1, i
            return n
        rows.append({"期間": h, "每日名單": len(g), "封存": sum(1 for e in g if e.get("sealed")), "輪動批次": batches, "已到期": len(mat),
                     "不重疊已到期": nonoverlap(mat), "封存且不重疊已到期（正式樣本）": nonoverlap(mat_sealed)})
    return pd.DataFrame(rows)
