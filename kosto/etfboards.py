"""ETF 兩張榜（v3.51.0，RC17 6.4）：資產成長榜、現金流榜。目的不同就分開排，不混成一個總分；殖利率不能代替總報酬。

· 資產成長：含息再投資的淨報酬（基金費用已經反映在淨值，不再扣一次）、波動、最大回撤、修復天數、和 0050 的差、同類平均差。只在同一類裡排。
· 現金流：實際每單位配了多少、次數、穩不穩、除息後股價剩多少、同期含息總報酬。配息來源（股利、利息、資本利得、收益平準金）公開資料沒有逐檔拆分，一律寫「未知」，不猜。
· compare()：並排比幾檔時只看它們都存在的那段時間；共同期間不到 60 個交易日就只列出來、不下結論，不推估還沒上市以前的歷史。
· 沒有的欄位（追蹤差、買賣價差、折溢價）寫未知，不補。槓桿反向、期貨商品不列。"""
from __future__ import annotations

import numpy as np
import pandas as pd

YEAR = 245
MIN_COMMON = 60
UNKNOWN = "未知（公開資料沒有逐檔揭露）"
CATS = ("市值型", "台股配息", "台股主題", "主動式", "海外股票", "債券")


def _stats(x: pd.Series) -> dict:
    """一段含息淨值的年化、波動、最大回撤、最長修復天數。"""
    v = x.dropna().to_numpy(float)
    if len(v) < 2:
        return {}
    r = np.diff(np.log(v))
    pk = np.maximum.accumulate(v)
    under, cur, worst = v < pk * (1 - 1e-12), 0, 0
    for u in under:
        cur = cur + 1 if u else 0
        worst = max(worst, cur)
    n = len(v) - 1
    return {"n": n, "total": float(v[-1] / v[0] - 1), "cagr": float((v[-1] / v[0]) ** (YEAR / n) - 1) if n >= YEAR else None, "vol": float(r.std(ddof=1) * np.sqrt(YEAR)) if n > 20 else None, "mdd": float((v / pk - 1).min()), "recover": int(worst), "healed": not bool(under[-1])}


def growth(tr: pd.DataFrame, tb: pd.DataFrame, cat: str, years: int = 3, bench: str = "0050") -> pd.DataFrame:
    """資產成長榜。期間＝近 years 年；上市不滿的用自己有的全部日子，欄位寫明，不年化、排在後面。"""
    rows = []
    n = years * YEAR
    b = tr[bench] if bench in tr else None
    for t in [t for t in tb.index[tb["cat"] == cat] if t in tr]:
        x = tr[t].dropna().iloc[-(n + 1):]
        s = _stats(x)
        if not s:
            continue
        o = _stats(b.reindex(x.index)) if b is not None and t != bench else {}
        rows.append({"ticker": t, "name": str(tb.at[t, "name"]), "days": s["n"], "full": s["n"] >= n - 5, "cagr": s["cagr"], "total": s["total"], "vol": s["vol"], "mdd": s["mdd"], "recover": s["recover"], "healed": s["healed"],
                     "vs_0050": s["total"] - o["total"] if o and cat != "債券" and cat != "海外股票" else None, "amount": tb.at[t, "成交額"] if "成交額" in tb else None})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    full = d[d["full"]]
    d["vs_peer"] = d["total"] - full["total"].mean() if len(full) >= 2 else np.nan
    d.loc[~d["full"], "vs_peer"] = np.nan
    return d.sort_values(["full", "cagr", "total"], ascending=[False, False, False], na_position="last").reset_index(drop=True)


def cash(tr: pd.DataFrame, tb: pd.DataFrame, divs: list, cat: str | None = None) -> pd.DataFrame:
    """現金流榜。近一年每單位實際配息、次數、最低一次占平均、近一年股價（不含息）變化、同期含息總報酬。依含息總報酬排，不依殖利率。"""
    if not divs or tr.empty:
        return pd.DataFrame()
    v = pd.DataFrame(divs, columns=["date", "ticker", "cash"])
    v["date"] = pd.to_datetime(v["date"])
    end = tr.index[-1]
    rows = []
    for t in [t for t in tb.index if t in tr and (cat is None or tb.at[t, "cat"] == cat) and tb.at[t, "cat"] in CATS]:
        g = v[(v["ticker"] == t) & (v["date"] > end - pd.Timedelta(days=365)) & (v["date"] <= end)].sort_values("date")
        if g.empty:
            continue
        x = tr[t].dropna()
        x = x[x.index >= end - pd.Timedelta(days=365)]
        c, paid = g["cash"].to_numpy(float), float(g["cash"].sum())
        px = float(tb.at[t, "close"])
        s = _stats(x)
        full = len(x) >= YEAR - 10
        p0 = (px + paid) / (1 + s["total"]) if s else np.nan                                             # 近似：年初價＝（現價＋配息）÷（1＋含息報酬），沒有考慮再投資時點
        rows.append({"ticker": t, "name": str(tb.at[t, "name"]), "cat": tb.at[t, "cat"], "paid": paid, "times": len(c), "low": float(c.min() / c.mean()), "yield": paid / px if px > 0 else np.nan, "price": px / p0 - 1 if s and p0 > 0 else np.nan, "total": s.get("total") if s else np.nan, "full": full,
                     "source": UNKNOWN})
    d = pd.DataFrame(rows)
    if d.empty:
        return d
    b = tr["0050"].dropna() if "0050" in tr else pd.Series(dtype=float)
    b = b[b.index >= end - pd.Timedelta(days=365)]
    d["vs_0050"] = d["total"] - (_stats(b).get("total", np.nan) if len(b) else np.nan)
    d["eaten"] = (d["price"] < 0) & (d["total"] < d["yield"])                                           # 配息有一部分是用股價下跌換來的
    return d.sort_values(["full", "total"], ascending=[False, False]).reset_index(drop=True)


def compare(tr: pd.DataFrame, codes: list) -> dict:
    """幾檔並排：只看共同存在的期間。"""
    have, gone = [c for c in codes if c in tr and tr[c].notna().sum() > 1], [c for c in codes if c not in tr or tr[c].notna().sum() <= 1]
    if len(have) < 1:
        return {"rows": [], "missing": gone, "days": 0, "ok": False, "text": "沒有任何一檔有資料"}
    x = tr[have].dropna()
    days = max(len(x) - 1, 0)
    ok = days >= MIN_COMMON and len(have) >= 2
    return {"rows": [{"ticker": c, **_stats(x[c])} for c in have] if days >= 1 else [], "missing": gone, "days": days, "from": str(x.index[0].date()) if days else "", "to": str(x.index[-1].date()) if days else "", "ok": ok,
            "text": f"共同期間 {days} 個交易日" + ("" if ok else f"，不到 {MIN_COMMON} 日或只有一檔，只列出來、不比較") + (f"；沒有資料：{'、'.join(gone)}" if gone else "") + "。不推估上市以前的歷史"}
