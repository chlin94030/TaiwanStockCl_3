"""v3.49.7 合併曝險（RC14 第 13 頁「合併風險」）：短、中、長線與各批次、ETF 穿透後，再看單一公司與同一條供應鏈會虧多少；重疊股先合併成淨委託，
先扣未成交、鎖住的部位與待交割款，剩下的額度才拿來新增。純函式，不接券商。

ETF 成分不明或過期時，不當成 0：未知比重單獨列出，並用「全部都是同一家公司」當上界。
"""
from __future__ import annotations

from collections import defaultdict

SHOCK = {"company": 0.30, "chain": 0.20}                          # 壓力情境：單一公司 −30%、同一條供應鏈 −20%（研究設定，不是預測）
LIMIT = {"company": 0.15, "chain": 0.35}                          # 占淨值上限（研究設定）


def look_through(lines: list[dict], nav: float, etf: dict | None = None, groups: dict | None = None, limit: dict | None = None, shock: dict | None = None) -> dict:
    """lines＝[{ticker, value, h?, slot?}]（元）；etf＝{代號: {成分代號: 占基金比重 0–1}}；groups＝{代號: 供應鏈}。"""
    if nav <= 0:
        raise ValueError("淨值必須大於 0")
    etf, groups, limit, shock = etf or {}, groups or {}, {**LIMIT, **(limit or {})}, {**SHOCK, **(shock or {})}
    direct, via, src, unknown = defaultdict(float), defaultdict(float), defaultdict(set), 0.0
    for x in lines:
        t, v = str(x["ticker"]), float(x["value"])
        if v < 0:
            raise ValueError("只支援現股多頭")
        if v == 0:
            continue
        if t in etf or x.get("etf"):
            comp = etf.get(t) or {}
            if sum(comp.values()) > 1 + 1e-6 or any(w < 0 for w in comp.values()):
                raise ValueError(f"{t} 成分比重不合法")
            for c, w in comp.items():
                via[str(c)] += v * w
                src[str(c)].add(t)
            unknown += v * max(0.0, 1 - sum(comp.values()))
        else:
            direct[t] += v
            src[t].add(str(x.get("h") or "個股"))
    comp_rows = [{"ticker": t, "direct": direct[t] / nav, "via_etf": via[t] / nav, "total": (direct[t] + via[t]) / nav, "chain": groups.get(t, "未分類"), "from": sorted(src[t])}
                 for t in {**direct, **via}]
    comp_rows.sort(key=lambda r: (-r["total"], r["ticker"]))
    ch = defaultdict(float)
    for r in comp_rows:
        ch[r["chain"]] += r["total"]
    chains = [{"chain": k, "total": v, "loss": v * shock["chain"]} for k, v in sorted(ch.items(), key=lambda kv: -kv[1])]
    for r in comp_rows:
        r["loss"] = r["total"] * shock["company"]
    unk = unknown / nav
    warn = [f"{r['ticker']} 合計 {r['total']:.1%}，超過單一公司 {limit['company']:.0%}" for r in comp_rows if r["total"] > limit["company"] + 1e-9]
    warn += [f"{c['chain']} 合計 {c['total']:.1%}，超過同一供應鏈 {limit['chain']:.0%}" for c in chains if c["chain"] != "未分類" and c["total"] > limit["chain"] + 1e-9]
    if unk > 1e-6:
        warn.append(f"有 {unk:.1%} 的 ETF 成分不明；最壞情況全部加在最大的一家公司")
    top = comp_rows[0]["total"] if comp_rows else 0.0
    return {"company": comp_rows, "chain": chains, "unknown": unk, "worst_company": top + unk, "invested": sum(float(x["value"]) for x in lines) / nav,
            "overlap": [r["ticker"] for r in comp_rows if len(r["from"]) > 1], "warnings": warn}


def net_orders(orders: list[dict]) -> list[dict]:
    """同一檔不同期間、不同批次的買賣先相抵，只送淨額。orders＝[{ticker, side(B/S), shares, h?}]。"""
    q, by = defaultdict(int), defaultdict(list)
    for o in orders:
        if o["side"] not in ("B", "S") or int(o["shares"]) < 0:
            raise ValueError("委託格式不合法")
        q[o["ticker"]] += int(o["shares"]) * (1 if o["side"] == "B" else -1)
        by[o["ticker"]].append(o)
    return [{"ticker": t, "side": "B" if n > 0 else "S", "shares": abs(n), "gross": sum(int(o["shares"]) for o in by[t]), "legs": len(by[t])} for t, n in sorted(q.items()) if n]


def gate(buys: list[dict], nav: float, cash: float, held: list[dict], pending: list[dict] = (), locked: list[dict] = (), settle_due: float = 0.0, etf: dict | None = None,
         groups: dict | None = None, limit: dict | None = None, risk_left: float | None = None, stress: float = 0.5) -> dict:
    """新買進的順序檢查：① 待交割款、② 未成交買單、③ 賣不掉的部位，先占用現金與額度；④ 風險額度；⑤ 單一公司；⑥ 同一供應鏈。
    buys＝[{ticker, value}]，依名單順位。回傳核准金額與每一檔被砍的原因；不放大其他檔。"""
    limit = {**LIMIT, **(limit or {})}
    free = max(0.0, cash - settle_due - sum(float(x["value"]) for x in pending))
    base = [*held, *locked, *pending]
    out, add = [], []
    left_risk = None if risk_left is None else max(0.0, risk_left * nav - sum(float(x["value"]) for x in pending) * stress)
    for b in buys:
        t, want = str(b["ticker"]), float(b["value"])
        lt = look_through(base + add, nav, etf, groups, limit)
        cur = {r["ticker"]: r["total"] for r in lt["company"]}
        g = (groups or {}).get(t)
        ch = {c["chain"]: c["total"] for c in lt["chain"]}
        caps = [("可用現金（已扣待交割與未成交）", free), ("單一公司上限", max(0.0, limit["company"] - cur.get(t, 0.0) - (lt["unknown"] if t in cur else 0.0)) * nav)]
        if g:
            caps.append(("同一供應鏈上限", max(0.0, limit["chain"] - ch.get(g, 0.0)) * nav))
        if left_risk is not None:
            caps.append(("剩餘風險額度", left_risk / stress if stress > 0 else want))
        why, cap = min(caps, key=lambda x: x[1])
        ok = min(want, cap)
        out.append({"ticker": t, "want": want, "ok": ok, "why": "" if ok >= want - 1e-9 else why})
        if ok > 0:
            add.append({"ticker": t, "value": ok, "h": b.get("h")})
            free -= ok
            if left_risk is not None:
                left_risk -= ok * stress
    return {"orders": out, "cash_left": free, "after": look_through(base + add, nav, etf, groups, limit)}
