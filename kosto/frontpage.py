"""v3.49.6 首頁第一眼（RC13 第 12 頁）：資料到哪一天、今天能不能動、最主要的一個原因；名單成績的絕對損益與相對 0050 並排。純函式，不碰畫面。"""
from __future__ import annotations

import numpy as np
import pandas as pd

H_ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def status(cutoff, expected, phase: str, contract_ok: bool | None = True, contract_why: str = "", quotes_ok: bool | None = None, quotes_why: str = "") -> dict:
    """mode：stop＝停止新增（只看風險提醒）、observe＝只觀察、review＝可進人工複核。原因只列最重要的一個。"""
    c, e = pd.Timestamp(cutoff).date(), pd.Timestamp(expected).date() if expected is not None else None
    if e is not None and c < e:
        return {"mode": "stop", "zh": "停止新增", "why": f"研究資料只到 {c:%m/%d}，應該要有 {e:%m/%d}"}
    if contract_ok is False:
        return {"mode": "stop", "zh": "停止新增", "why": contract_why or "資料契約沒過"}
    if phase != "盤中":
        return {"mode": "observe", "zh": "只觀察", "why": {"休市": "今天休市", "盤前": "還沒開盤", "盤前試撮": "試撮時段，價格不是成交"}.get(phase, "已收盤，等下一個交易日")}
    if quotes_ok is False:
        return {"mode": "observe", "zh": "只觀察", "why": quotes_why or "即時報價不合格"}
    return {"mode": "review", "zh": "可人工複核", "why": "資料與報價都合格；仍由你決定是否下單"}


def record(entries: pd.DataFrame | None) -> list[dict]:
    """已到期名單的絕對與相對成績。entries＝forward.entry_returns。沒有到期就寫 0 份，不用未到期的湊。
    v3.51.0（RC17 P0-E）：賺不賺錢、贏不贏 0050 都看扣成本以後（個股與 0050 各扣自己的來回成本、每席同一段時間）；舊資料沒有這些欄位才退回扣成本前。"""
    out = []
    for h in ("short", "mid", "long"):
        g = entries[(entries["h"] == h) & entries["matured"].astype(bool)] if entries is not None and len(entries) else pd.DataFrame()
        net = {"net_w", "bench_net", "excess_net_net"} <= set(g)
        if net and len(g):
            g = g[g["comparable"].astype(bool)] if "comparable" in g else g
            g = g.assign(ret=g["net_w"], bench=g["net_w"] - g["excess_net_net"])
        g = g.dropna(subset=["ret", "bench"]) if len(g) else g
        n = len(g)
        if not n:
            out.append({"h": h, "zh": H_ZH[h], "n": 0})
            continue
        r, b = g["ret"].astype(float).to_numpy(), g["bench"].astype(float).to_numpy()
        out.append({"h": h, "zh": H_ZH[h], "n": n, "win_abs": int((r > 0).sum()), "win_rel": int((r > b).sum()), "rel_but_loss": int(((r > b) & (r <= 0)).sum()),
                    "ret": float(r.mean()), "bench": float(b.mean()), "worst": float(r.min()), "net": net})
    return out


def record_text(x: dict) -> str:
    if not x["n"]:
        return f"{x['zh']}：還沒有到期的名單"
    return (f"{x['zh']} {x['n']} 份到期：賺錢 {x['win_abs']}、贏 0050 {x['win_rel']}（其中 {x['rel_but_loss']} 份贏了仍虧錢）；平均 {x['ret']:+.2%}，同期 0050 {x['bench']:+.2%}" + ("（都扣了成本）" if x.get("net") else ""))


def same_signal(log: list | None, a: str = "short", b: str = "mid") -> dict:
    """兩個期間的名單實際重疊多少（同一天、同檔數）。"""
    d = {}
    for e in log or []:
        if e.get("h") in (a, b) and e.get("picks"):
            d.setdefault(e["date"], {})[e["h"]] = list(e["picks"])
    ov = [len(set(x[a]) & set(x[b])) / max(len(x[a]), 1) for x in d.values() if a in x and b in x]
    return {"days": len(ov), "mean": float(np.mean(ov)) if ov else None, "min": float(np.min(ov)) if ov else None, "same": int(sum(o >= 1 - 1e-12 for o in ov))}


def same_config(cfg: dict, a: str = "short", b: str = "mid") -> bool:
    """兩個期間是否用同一組分數（模型設定相同、標籤期間相同）。"""
    ma, mb = dict(cfg["horizons"][a]["model"]), dict(cfg["horizons"][b]["model"])
    la, lb = ma.pop("label_horizon", a), mb.pop("label_horizon", b)
    return ma == mb and la == lb


# ================================================================ v3.49.7 三個問題（RC14 第 15 頁）
MODE3 = {"wait": "僅觀察", "stop": "資料不足", "observe": "僅觀察", "review": "可研究"}
ZH_FIRST = {"price": ("證交所／櫃買中心每日收盤", "交易日約 14:30 後"), "institutional": ("證交所／櫃買中心三大法人", "交易日約 15:00～16:30"), "margin": ("證交所／櫃買中心融資融券", "交易日約 21:00 後"),
            "valuation": ("證交所／櫃買中心本益比、淨值比", "交易日約 17:00 後"), "revenue": ("公開資訊觀測站月營收", "每月 10 日前；模型一律從 10 日起才使用"), "world": ("國際市場收盤", "美股在隔天清晨收盤")}


def gate(s: dict, watch: list | None = None, last_trade=None, avail: float | None = None) -> dict:
    """把資料、契約、凍結底線、報價合成一個狀態。凍結底線要求人工解除的因子存在時，最多只能「僅觀察」。"""
    hold = [w for w in watch or [] if w.get("frozen") == "hold"]
    m, why = s["mode"], s["why"]
    if m == "review" and hold:
        m, why = "observe", f"{len(hold)} 個必要因子的缺值率超過凍結底線，等人工確認"
    return {"mode": m, "zh": MODE3[m], "why": why, "holds": [w["factor"] for w in hold], "last_trade": last_trade, "avail": avail,
            "act": {"stop": "不要用這份名單新增部位；下面的名單保留原本的日期，只供回顧", "wait": "今天的資料還在整理；下面是前一個交易日的定版，不給價位", "observe": "可以看、可以研究；現在不提供操作提示", "review": "可以進入人工複核；是否下單由你決定"}[m]}


def source_of_factor(name: str) -> str:
    if name in ("k_hands", "k_paid", "k_calm") or name.startswith(("c_short", "c_margin")):          # 同時用到幾種資料的，以最晚公布的那一種為準
        return "margin"
    if name.startswith(("t_", "k_", "g_seg")) or name == "f_size":
        return "price"
    if name.startswith("c_"):
        return "institutional"
    if name.startswith("f_rev"):
        return "revenue"
    if name.startswith("g_"):
        return "world"
    return "valuation"


def explain(B, lt: dict, rule: str, size: int, other: set | None = None, top: int = 12) -> list[dict]:
    """名單每一檔：名次、續抱或新入、最大正負因子、是否和另一個期間同源；細項＝原始值、同池百分位、實際係數、貢獻、來源、資料日、公布時間。"""
    from .optimize import pool_view
    F, W = list(B.factors), lt.get("weights") or {}
    rl = list(B.meta["rules"])
    rk = np.asarray(B.a["RANKS"][rl.index(rule)][-1:])
    v = pool_view(np.asarray(B.a["U"][-1:]), (rk >= 1) & (rk <= size), np.asarray(B.a["TRADE"][-1:], bool))
    pos = {int(j): k for k, j in enumerate(v.members[0])}
    tix = {str(t): j for j, t in enumerate(B.tickers)}
    w = np.array([float(W.get(f, 0.0)) for f in F])
    asof, zh = B.meta.get("data_dates") or {}, B.meta.get("factor_zh") or F
    out = []
    for n, p in enumerate(lt.get("picks") or [], 1):
        j = tix.get(str(p["ticker"]))
        z = v.Z[0][pos[j]] if j in pos else np.zeros(len(F))
        c = z * w
        o = [k for k in np.argsort(-np.abs(c)) if abs(w[k]) > 1e-9][:top]
        det = []
        for k in o:
            s = source_of_factor(F[k])
            miss = not int(B.a["U"][-1, j, k]) if j is not None else True
            raw = float(B.a["LATEST_RAW"][j, k]) if j is not None and "LATEST_RAW" in B.a else float("nan")
            det.append({"factor": F[k], "zh": zh[k], "raw": None if miss or not np.isfinite(raw) else raw, "pct": None if miss else float(z[k] + .5), "coef": float(w[k]), "contrib": float(c[k]),
                        "source": ZH_FIRST[s][0], "asof": asof.get(s), "published": ZH_FIRST[s][1], "missing": miss})
        hi = max(det, key=lambda d: d["contrib"], default=None)
        lo = min(det, key=lambda d: d["contrib"], default=None)
        out.append({"rank": n, "ticker": str(p["ticker"]), "name": p.get("name", ""), "state": "續抱" if p.get("kept") else "新入", "w": p.get("w"), "score": p.get("score"),
                    "plus": hi if hi and hi["contrib"] > 0 else None, "minus": lo if lo and lo["contrib"] < 0 else None, "same": str(p["ticker"]) in (other or set()), "n_missing": sum(d["missing"] for d in det), "detail": det})
    return out


def costs(items: list[dict], amount: float, cm=None) -> dict:
    """這一批（amount 元）照名次比重買進再賣出的成本、可成交量與買不到的最壞情況。items＝[{ticker, w, adv}]，adv＝20 日均成交金額（缺＝容量未知）。"""
    from .ledger import CostModel
    cm = cm or CostModel()
    rows, tot = [], 0.0
    for x in items:
        a = amount * float(x["w"])
        fee = 2 * max(cm.min_fee_board, a * cm.comm)
        c = fee + a * cm.tax_stock + 2 * a * cm.slip_stock
        adv = x.get("adv")
        known = adv is not None and np.isfinite(adv) and adv > 0
        rows.append({"ticker": x["ticker"], "amount": a, "cost": c, "rate": c / a if a > 0 else None, "min_fee": a * cm.comm < cm.min_fee_board, "adv_share": a / adv if known else None, "capacity": "容量未知" if not known else ("足夠" if a <= .005 * adv else "超過 20 日均量 0.5%")})
        tot += c
    top = max((r["amount"] for r in rows), default=0.0)
    return {"rows": rows, "cost": tot, "rate": tot / amount if amount > 0 else None, "min_fee_n": sum(r["min_fee"] for r in rows), "unknown_n": sum(r["capacity"] == "容量未知" for r in rows),
            "worst_unfilled": {"all": amount, "top": top, "text": f"最壞是全部買不到（{amount:,.0f} 元留在現金或 0050）；只有第一名買不到時，少買 {top:,.0f} 元。買不到的錢不會平均加到其他檔"}}


def performance(books: dict | None, h: str) -> dict:
    """費後超額、絕對損益、最大回撤放同一列；沒有封存名單或帳就寫明，不拿回測代填。"""
    x = ((books or {}).get("h") or {}).get(h) or {}
    a = x.get("B0R")
    if not a:
        return {"ok": False, "text": f"還沒有可結算的封存名單（{x.get('state') or '尚未開始'}）。沒有匯入券商成交，因此也沒有個人實績。"}
    c, m = x.get("compare") or {}, x.get("matched") or {}
    return {"ok": True, "grade": a.get("grade", ""), "days": a["days"], "net": a["net_pnl"], "ret": a["twr"], "mdd": a["mdd"], "excess": c.get("log_excess"), "bench": c.get("b_twr"), "bench_mdd": c.get("b_mdd"), "matched": m.get("twr"),
            "exposure": m.get("avg_exposure"), "es5": a.get("es5"), "recover": a.get("recover"), "real": ((books or {}).get("REAL") or {}).get("state", "缺件")}


def us_reference(research: dict | None) -> list[dict]:
    """美股舊研究的參考組合：三段期間對 SPY 的年化差（百分點）。全部未過，只供參考；不因為某一段比較好就改稱已驗證。"""
    r = research or {}
    out = []
    for h, H in (("short", 5), ("mid", 20), ("long", 60)):
        ref = (r.get("reference") or {}).get(h)
        if not ref:
            continue
        g = {x["period"]: x["excess"] for x in r.get("grid") or [] if x["h"] == h and x["model"] == ref[0] and str(x["uni"]) in (f"SP{ref[1]}", str(ref[1]))}
        out.append({"H": H, "model": f"{ref[0]} {ref[1]}", **{k: (None if k not in g else round(g[k] * 100, 2)) for k in ("dev", "val", "blind")}, "passed": bool((r.get("passed") or {}).get(h))})
    return out


def etf_group(row: dict) -> tuple[str, str, str, str]:
    """ETF 先分組再比較：（市場、資產、策略、避險與槓桿）。名稱判斷不出來的寫「未標示」，不猜。"""
    n, t = str(row.get("name") or ""), str(row.get("type") or "")
    lev = "槓桿" if any(k in n for k in ("正2", "2X", "槓桿")) else ("反向" if any(k in n for k in ("反1", "反向")) else "無槓桿")
    hedge = "匯率避險" if "避險" in n else ("未避險" if t in ("海外股票", "債券") else "台幣資產")
    asset = "債券" if t == "債券" else ("期貨商品" if t == "期貨商品" else "股票")
    market = "海外" if t in ("海外股票", "債券", "期貨商品") else "台灣"
    st = "主動式" if t == "主動式" else ("市值型" if row.get("大盤型") and not row.get("配息") else ("配息" if row.get("配息") else ("主題" if asset == "股票" else "一般")))
    return market, asset, st, hedge if lev == "無槓桿" else f"{hedge}・{lev}"


def approx_0050(B, n: int = 50) -> dict:
    """0050 成分的近似（最新一期前 50 大市值加權）。只用來估穿透曝險，畫面標「近似」；有實際成分檔時改用實際值。"""
    if "MCAP" not in B.a:
        return {}
    m = np.nan_to_num(np.asarray(B.a["MCAP"][-1], float))
    ix = np.argsort(-m)[:n]
    s = float(m[ix].sum())
    return {str(B.tickers[j]): float(m[j] / s) for j in ix if m[j] > 0} if s > 0 else {}
