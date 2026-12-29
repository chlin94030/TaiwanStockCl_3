"""v3.53.0 名單、帳戶、三個 0050 之間的橋（RC18 第 2.1、2.2 節、工單 04）。

同一段時間為什麼有三個不同的「同期 0050」：帳戶每天開一批，每一批的 0050 從那一批進場的開盤算到出場的開盤；三個期間開批與出場的日子不同，0050 也就不同。
nav_bridge() 把固定起訖、一次買進持有的 0050 也算出來，三個配對 0050 和它的差就是「開批與出場時間」造成的。
calendar() 每個交易日一列：是不是換股日、有沒有名單、有沒有封存、帳戶與影子線有沒有算進這一天。
unfilled() 沒買到的名單日單獨列：保留真實沒買到、整份剔除、假設照收盤價買到（買不買得到不知道，只當情境）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

H = ("short", "mid", "long")


def buy_hold(B, start, end) -> dict:
    """0050 在 start 開盤一次買進、抱到 end 收盤；費後只扣買進成本（還沒賣）。"""
    from .benchwin import arrays
    A, days = arrays(B), pd.DatetimeIndex(B.days)
    i, j = int(days.searchsorted(pd.Timestamp(start))), int(days.searchsorted(pd.Timestamp(end)))
    r = np.r_[A["oc"][i] if np.isfinite(A["oc"][i]) else A["r"][i], A["r"][i + 1: j + 1]]
    g = float(np.prod(1 + np.nan_to_num(r)) - 1)
    return {"gross": g, "net": (1 + g) * (1 - 0.001425 * 0.6 - 0.0005) - 1, "days": int(j - i + 1)}


def nav_bridge(B, log: list[dict]) -> pd.DataFrame:
    """每個期間一列：名單平均 → 帳戶，以及配對 0050 → 固定 0050。全部用未四捨五入的數字相減。"""
    from .forward import entry_returns
    from .livecheck import nav_stats, tranche_nav
    t = entry_returns(B, log or [])
    rows = []
    for h in H:
        nv = tranche_nav(B, log or [], h)
        if nv is None or nv.empty:
            continue
        s, g = nav_stats(nv), t[t["h"] == h]
        fix = buy_hold(B, s["start"], s["end"])
        m = g[g["matured"].astype(bool) & g["comparable"].astype(bool)]
        rows.append({"期間": h, "起": s["start"], "迄": s["end"], "帳戶日數": s["days"], "帳戶費後": s["ret_net"], "配對0050費後": s["bench_net"], "帳戶差": s["excess_net"], "固定0050費後": fix["net"], "配對減固定": s["bench_net"] - fix["net"],
                     "帳戶減固定0050": s["ret_net"] - fix["net"], "到期名單": int(len(m)), "名單平均費後差": float(m["excess_net_net"].mean()) if len(m) else None, "名單同窗0050平均": float(m["bench"].mean()) if len(m) else None,
                     "還沒到期": int((~g["matured"].astype(bool)).sum()), "為什麼兩個差不同": "名單平均只看已到期、每份一票；帳戶每天把在手的批次平均、逐日複利，還沒到期的也算進去"})
    return pd.DataFrame(rows)


def calendar(B, auto: dict | None, res: dict | None = None) -> pd.DataFrame:
    """從第一份名單到資料最後一天，每個交易日一列。"""
    from .loop import official_map
    from .seatbook import score_list, tradable_arrays
    a = auto or {}
    log = a.get("picks_log") or []
    if not log:
        return pd.DataFrame()
    days = pd.DatetimeIndex(B.days)
    first = min(pd.Timestamp(e["date"]) for e in log)
    sig, off = set(pd.DatetimeIndex(getattr(B, "sig_dates", []))), official_map(a.get("seals"))
    have = {h: {str(e["date"])[:10] for e in log if e.get("h") == h} for h in H}
    A, tix = tradable_arrays(B), {str(t): j for j, t in enumerate(B.tickers)}
    out_, unf, dly = {}, {}, {}
    for e in log:
        s = score_list(B, e, A, tix)
        if s and s["matured"] and s["exit_i"] is not None:
            d = str(days[s["exit_i"]].date())
            out_[d] = out_.get(d, 0) + 1
        if s:
            k = str(e["date"])[:10]
            unf[k], dly[k] = unf.get(k, 0) + s["unfilled"], dly.get(k, 0) + s["delayed"]
    wf = pd.Timestamp(((res or {}).get("watch") or {}).get("from") or "2100-01-01")
    rows = []
    for d in days[days >= first]:
        k = str(d.date())
        n = [h for h in H if k in have[h]]
        rows.append({"交易日": k, "現在的換股日格": d in sig, "有名單": "、".join(n), "正式封存": k in off, "帳戶計入": d > first, "影子線計入": d >= wf, "當天到期的名單": out_.get(k, 0), "沒買到席數": unf.get(k, 0), "延賣席數": dly.get(k, 0),
                     "說明": "" if n else "不是換股日，沒有新名單" if d not in sig else "換股日但沒有名單紀錄"})
    return pd.DataFrame(rows)


def unfilled(B, log: list[dict]) -> pd.DataFrame:
    """有席位沒買到的名單日，三種算法並列。假設買到的那一欄用當天收盤價（漲停價）進場，實際排不排得到不知道。"""
    from .seatbook import COST_ETF, COST_STOCK, score_list, tradable_arrays
    A, tix, rows = tradable_arrays(B), {str(t): j for j, t in enumerate(B.tickers)}, []
    for e in log or []:
        s = score_list(B, e, A, tix)
        if not s or not s["matured"] or not s["unfilled"] or not s["comparable"]:
            continue
        w, r, x = np.asarray(s["weights"], float), [], s["entry_i"]
        for q in s["seats"]:
            j = tix.get(q["ticker"])
            r.append(q["ret"] if q["state"] != "未成交" else float(np.prod(1 + A["R"][x + 1: s["plan_i"], j]) * (1 + np.nan_to_num(A["GAP"][s["plan_i"], j])) - 1))
        got = float(w @ np.array(r)) - COST_STOCK * float(w.sum())
        rows.append({"名單日": str(e["date"])[:10], "期間": e.get("h"), "沒買到": s["unfilled"], "席數": s["n_seats"], "真實（沒買到留現金）": s["ex"]["w"], "假設漲停價買到（未證實）": got - (s["bench"] - COST_ETF), "現金的影響": s["ex"]["w"] - (got - (s["bench"] - COST_ETF))})
    return pd.DataFrame(rows)
