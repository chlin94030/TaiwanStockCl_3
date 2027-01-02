"""v3.55.0 前瞻結算（RC21 P0-5、第 6 節）：每天把已經封存的名單拿來對答案，不用等人來按。

A 帳  每一份封存名單，隔天開盤買、1／3／5／10／20／40／60 個交易日後第一個能賣的開盤賣，扣掉全部成本，和同一段 0050 比。
      每份名單在每個期限只會結清一次；狀態分成：持有中、已結清、延後賣出（已結清）、賣不掉、未成交、缺行情，不混在一起。
B 帳  把封存的「股票／0050／現金」真正配置（acct）放進和歷史重播同一個逐單引擎（kosto/rc20_ledger.py）：同一套成本、低消、量的上限、賣不掉照抱。
      每 5 個交易日換股；名單沒選滿八檔時，剩下的就是現金，不會自動放大。
只有「能證明早於開盤」的封存才算證據；補算的、收盤前的、逾時的都另外列，不進統計。

v3.58.0（RC23-02、05、09）：0050 對齊到每一席真正賣掉的那個開盤；不重疊份數看真正出場日；同一份名單同時給「每席一樣多」和「照封存的權重」兩種算法。
口徑名稱和歷史盲走（kosto/rc21_walk.py）同一套：rebalance_rank＝換股日、續抱規則之下的名單；fresh_rank、fresh_equal＝每日新買一籃；continuous＝連續資金。不同口徑不可以接在一起。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rc20_ledger as L
from . import rc21_stats as T
from .rc21_walk import HS

DONE = ("已結清", "延後賣出")
BASIS = {"rebalance_rank": "換股日名單、照名次權重", "fresh_rank": "每日新買一籃、照名次權重", "fresh_equal": "每日新買一籃、每席一樣多", "continuous": "一筆錢連續操作"}


class Tape:
    """含息開盤指數、收盤指數、下一個能賣的日子。"""

    def __init__(self, B):
        M = self.M = L.Market.of(B)
        R, G = np.nan_to_num(M.R), np.nan_to_num(M.GAP)
        self.C = np.cumprod(1 + R, axis=0)
        self.O = np.vstack([np.ones((1, R.shape[1])), self.C[:-1]]) * (1 + G)
        self.D = D = R.shape[0]
        self.nxt = np.full((D + 1, R.shape[1]), D)
        for t in range(D - 1, -1, -1):
            self.nxt[t] = np.where(M.sell[t], t, self.nxt[t + 1])
        bc = np.cumprod(1 + np.nan_to_num(M.br))
        self.bo = np.r_[1.0, bc[:-1]] * (1 + np.nan_to_num(M.bgap))
        self.bc = bc
        self.ix = {str(t): j for j, t in enumerate(M.tickers)}
        self.day = {str(d.date()): i for i, d in enumerate(M.days)}

    def at(self, day: str) -> int | None:
        return self.day.get(str(day)[:10])


def rate(amt: float, px, adv, vol, cost: L.Cost = L.Cost()) -> tuple[np.ndarray, np.ndarray]:
    """一席買進、賣出各要付多少比例；沒有當時的均量與波動（舊名單）就用保守的固定值。"""
    px, adv, vol = (np.asarray(x, float) for x in (px, adv, vol))
    fee = max(cost.fee, cost.min_fee / max(amt, 1.0))
    with np.errstate(invalid="ignore", divide="ignore"):
        sp = (cost.odd if cost.lot == 1 else 1.0) * np.maximum(cost.floor, np.where(px > 0, cost.ticks * L.tick(np.nan_to_num(px)) / px, .001))
        im = np.where(adv > 0, cost.impact * vol * np.sqrt(amt / np.where(adv > 0, adv, 1.0)), .001)
    c = np.nan_to_num(fee + sp + im, nan=.003)
    return c, c + cost.tax


def seats(Z: Tape, e: dict, capital: float, cost: L.Cost = L.Cost()) -> list[dict]:
    """一份名單在每個期限、每一席的狀態與費後報酬。"""
    t = Z.at(e["date"])
    ac = e.get("acct") or {}
    n = len(e["picks"])
    if t is None or not n:
        return []
    w = np.asarray(e.get("w") or [1 / n] * n, float)
    q = lambda k: ac.get(k) if len(ac.get(k) or []) == n else [np.nan] * n                                      # noqa: E731
    ci, co = rate(capital / max(8, n), q("px"), q("adv"), q("vol"), cost)
    out = []
    for k, tk in enumerate(e["picks"]):
        j, b, base = Z.ix.get(str(tk)), t + 1, {"slot": k + 1, "ticker": str(tk), "w": float(w[k])}
        for H in HS:
            r = {**base, "H": H, "net": None, "bench": None, "plan_bench": None, "exit": None, "exit_i": -1}
            x = b + H
            if b >= Z.D:
                r["state"] = "持有中"
            elif j is None:
                r["state"] = "缺行情"
            elif not Z.M.buy[b, j]:
                r |= {"state": "未成交", "net": 0.0}
            elif x >= Z.D:
                r |= {"state": "持有中", "net": float(Z.C[Z.D - 1, j] / Z.O[b, j] - 1), "interim": True}
            else:
                u = int(Z.nxt[x, j])
                g = (Z.O[u, j] if u < Z.D else Z.C[Z.D - 1, j]) / Z.O[b, j]
                r |= {"state": "賣不掉" if u >= Z.D else "已結清" if u == x else "延後賣出", "net": float(g * (1 - co[k]) / (1 + ci[k]) - 1), "exit": None if u >= Z.D else str(Z.M.days[u].date())}
            if b < Z.D and x < Z.D:
                f = cost.fee + cost.etf_slip
                net = lambda q: float(Z.bo[q] / Z.bo[b] * (1 - f - cost.etf_tax) / (1 + f) - 1)                  # noqa: E731,B023
                r["plan_bench"] = net(x)                                                                       # 固定持有期的 0050，另外列
                r["bench"] = net(u) if r["state"] in DONE else net(x) if r["state"] == "未成交" else None         # 這一席真正賣掉那天的 0050；還賣不掉就沒有可比的對象
                r["exit_i"] = u if r["state"] in DONE else x if r["state"] == "未成交" else -1
            out.append(r)
    return out


def lists(Z: Tape, logs: dict, capital: float, basis: str = "rebalance_rank") -> pd.DataFrame:
    """logs＝{線: {期間: [封存]}}。每一份名單 × 期限一列；還沒到期的也在，狀態寫清楚。"""
    from . import sealtime as ST
    rows = []
    for key, hs in logs.items():
        for h, log in hs.items():
            for e in log or []:
                p = ST.proof(e) if e.get("sealed") else {"ok": False, "kind": "沒有正式封存"}
                s = pd.DataFrame(seats(Z, e, capital))
                if not len(s):
                    continue
                for H, g in s.groupby("H"):
                    n = g["state"].value_counts()
                    due = bool(g["plan_bench"].notna().all())
                    done = due and int(n.get("賣不掉", 0)) == 0 and int(n.get("缺行情", 0)) == 0
                    v, bq = g["net"].astype(float).fillna(0.0), g["bench"].astype(float).fillna(0.0)
                    rest = max(0.0, 1 - float(g["w"].sum()))                                                 # 沒用到的權重＝現金；0050 那邊用固定持有期補滿，兩邊比的是同一筆錢
                    b_w = float((bq * g["w"]).sum() + rest * float(g["plan_bench"].iloc[0])) if due else None
                    rows.append({"line": key, "h": h, "date": str(e["date"]), "H": int(H), "proved": bool(p["ok"]), "why": p.get("kind") or "", "state": "已結清" if done else "還有賣不掉或缺行情" if due else "持有中", "seats": len(g), "filled": int(len(g) - n.get("未成交", 0) - n.get("缺行情", 0)), "late": int(n.get("延後賣出", 0)), "stuck": int(n.get("賣不掉", 0)),
                                 "ret": float((v * g["w"]).sum()) if done else None, "bench": b_w if done else None, "plan_bench": float(g["plan_bench"].iloc[0]) if due else None, "ret_eq": float(v.mean()) if done else None, "bench_eq": float(bq.mean()) if done else None, "exit_i": int(g["exit_i"].max()) if done else -1, "basis": basis, "win": int(((g["net"].astype(float) > 0) & g["state"].isin(DONE)).sum()), "beat": int(((g["net"].astype(float) > g["bench"].astype(float)) & g["state"].isin(DONE)).sum()), "settled": int(g["state"].isin(DONE).sum()),
                                 "marked": float((v * g["w"]).sum()), "spec": e.get("spec")})
    return pd.DataFrame(rows)


def summary(t: pd.DataFrame, Z: Tape, specs: dict | None = None) -> list[dict]:
    """每條線 × 期間 × 期限：到期幾份、結清幾份、不重疊幾份、費後比 0050 多多少。份數不到 24 份只報數字、不下判斷。"""
    out = []
    for (k, h, H), g in (t.groupby(["line", "h", "H"], sort=False) if len(t) else ()):
        d = g[g["proved"] & (g["state"] == "已結清")].sort_values("date")
        x = (d["ret"].astype(float) - d["bench"].astype(float)).to_numpy()
        i = np.array([Z.at(q) for q in d["date"]], int)
        s = T.spaced(i, x, int(H), d["exit_i"].to_numpy(int)) if len(x) else {"n": 0}
        xe = (d["ret_eq"].astype(float) - d["bench_eq"].astype(float)).to_numpy()
        grid = np.full(int(i.max() - i.min()) + 1, np.nan) if len(i) else np.zeros(0)                          # 依交易日曆排：沒有名單的日子留空，不把不相鄰的兩天接起來
        if len(i):
            grid[i - i.min()] = x
        n = int(d["settled"].sum())
        want = (specs or {}).get(k)
        sp = d["spec"] if "spec" in d else pd.Series([None] * len(d), index=d.index)
        m = (sp == want).to_numpy() if want else np.zeros(len(d), bool)                                       # 只有封存當時就記了規格、而且和登錄表相同的，才能當升級的證據
        ss = T.spaced(i[m], x[m], int(H), d["exit_i"].to_numpy(int)[m]) if m.any() else {"n": 0}
        out.append({"line": k, "h": h, "H": int(H), "lists": int(len(g)), "proved": int(g["proved"].sum()), "holding": int((g["state"] == "持有中").sum()), "done": int(len(d)), "stuck": int((g["state"] == "還有賣不掉或缺行情").sum()), "spaced": int(s.get("n") or 0), "handoff": int(s.get("handoff") or 0), "spec": want, "spec_ok": int(m.sum()), "spec_none": int(sp.isna().sum()), "spec_bad": int((sp.notna() & ~m).sum()) if want else 0, "spaced_spec": int(ss.get("n") or 0), "basis": str(g["basis"].iloc[0]) if "basis" in g else None, "vs0050_eq": float(xe.mean()) if len(xe) else None, "ret": float(d["ret"].astype(float).mean()) if len(d) else None, "vs0050": float(x.mean()) if len(x) else None,
                    "ci": T.block_mean(grid, int(H) + 5) if len(x) >= 20 else None, "win": float(d["win"].sum() / n) if n else None, "beat": float(d["beat"].sum() / n) if n else None, "fill": float(d["filled"].sum() / d["seats"].sum()) if len(d) else None})
    return out


def account(B, log: list, H: int, capital: float, step: int = 5, cost: L.Cost = L.Cost(), Z: Tape | None = None, only_proved: bool = True) -> dict | None:
    """封存的真正配置 → 同一個逐單引擎。從第一份封存開始，每 step 個交易日換一批。"""
    from . import sealtime as ST
    Z = Z or Tape(B)
    M = Z.M
    es = sorted((e for e in log or [] if e.get("acct") is not None and Z.at(e["date"]) is not None and (not only_proved or (e.get("sealed") and ST.proof(e)["ok"]))), key=lambda e: e["date"])
    if not es:
        return None
    by, t0 = {Z.at(e["date"]): e for e in es}, Z.at(es[0]["date"])
    pos = np.arange(t0, Z.D, step)
    if len(pos) == 0 or t0 + 1 >= Z.D:
        return None
    g = np.clip(np.searchsorted(M.pos, pos, side="right") - 1, 0, len(M.pos) - 1)                    # 賣出時的價格、均量、波動：那一天以前最近一個訊號日的；買進用封存當下記的
    px, adv, vol = M.px[g].copy(), M.adv[g].copy(), M.vol[g].copy()
    plans, lost = [], []
    for i, t in enumerate(pos):
        e = by.get(int(t))
        if e is None:
            plans.append(None)                                                                      # 那一天沒有合格封存：整批現金，不拿別天的補
            lost.append(str(M.days[t].date()))
            continue
        a = e["acct"]
        js = np.array([Z.ix.get(str(x), -1) for x in e["picks"]], int)
        ok = js >= 0
        for k in ("px", "adv", "vol"):
            v = a.get(k)
            if v is not None and len(v) == len(js):
                {"px": px, "adv": adv, "vol": vol}[k][i, js[ok]] = np.asarray(v, float)[ok]
        plans.append((js[ok], np.asarray(a["stock"], float)[ok], float(a["etf"])))
    Q = L.replace(M, px=px, adv=adv, vol=vol, pos=pos)
    x = L.simulate(Q, plans, H, step, 0, capital, cost)
    b = L.buy_hold(Q, 0, capital, cost)
    return {"from": str(x["days"][0].date()), "to": str(x["days"][-1].date()), "days": len(x["days"]), "nav": [round(float(v), 6) for v in x["nav"]], "bench": [round(float(v), 6) for v in b["nav"]], "ret": float(x["nav"][-1] - 1), "ret_0050": float(b["nav"][-1] - 1), "min_cash": x["min_cash"], "cost": float(sum(x["cost"].values())), "unsealed_days": lost,
            "mdd": float((x["nav"] / np.maximum.accumulate(x["nav"]) - 1).min())}


def official(auto: dict) -> dict:
    """正式名單（B0）的封存紀錄整理成同一個形狀。"""
    out: dict = {}
    for e in auto.get("picks_log") or []:
        out.setdefault(e["h"], []).append(e)
    return {"B0": out} if out else {}


def build(B, cfg: dict, auto: dict, H_of: dict | None = None) -> dict:
    Z = Tape(B)
    cap = float(cfg["research"]["capital"])
    H_of = H_of or {h: int(cfg["horizons"][h]["days"]) for h in ("short", "mid", "long")}
    logs = {**official(auto), **(auto.get("lines") or {})}
    logs = {k: {h: v for h, v in hs.items() if isinstance(v, list)} for k, hs in logs.items() if isinstance(hs, dict)}
    t = lists(Z, logs, cap)
    dl = {k: {h: v for h, v in hs.items() if isinstance(v, list)} for k, hs in (auto.get("daylines") or {}).items() if isinstance(hs, dict)}
    td = lists(Z, dl, cap, "fresh_rank") if dl else pd.DataFrame()
    acc = {}
    for k, hs in logs.items():
        for h, v in hs.items():
            a = account(B, v, H_of.get(h, 20), cap, int(cfg["research"]["signal_step"]), Z=Z)
            if a:
                acc[f"{k}|{h}"] = a
    from .rc20_daily import LINES, registered_spec
    from .loop import load_registry
    rg = load_registry()
    specs = {k: registered_spec(k, rg) for k in LINES}
    s = summary(t, Z, specs)
    last = Z.D - 1
    new = t[(t["state"] == "已結清") & t["proved"] & (t["exit_i"] == last)] if len(t) else t                     # RC23-25：今天才第一次結清的；累計另外放 done_total
    return {"basis": BASIS, "daily": summary(td, Z, specs) if len(td) else [], "daily_detail": td.to_dict("records") if len(td) else [], "asof": str(Z.M.days[-1].date()), "synthetic": bool(B.meta.get("synthetic")), "rows": s, "accounts": acc, "detail": t.to_dict("records"), "due_today": int(len(new)), "done_total": int((t["state"].eq("已結清") & t["proved"]).sum()) if len(t) else 0}
