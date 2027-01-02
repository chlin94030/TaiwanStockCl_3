"""v3.55.0 歷史驗效的總指揮（RC21 第 4、7 節）：讀資料包 → 五個起點逐日盲走 → 分層抽日、隨機對照、六種市場 → 敏感度 → 截斷檢查 → 寫檔。
只讀資料、只寫 evidence/rc21；不碰正式名單、不下單。資料不夠的部分寫進 blocked.json，不擋其他能做的。"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import rc20_ledger as L
from . import rc21_report as R
from . import rc21_walk as K

VARIANT = {"基準": {}, "滑價與衝擊 1.5 倍": {"ticks": .75, "impact": 1.5, "floor": .00075}, "滑價與衝擊 2 倍": {"ticks": 1.0, "impact": 2.0, "floor": .001}, "衝擊係數 0.7": {"impact": .7}, "衝擊係數 0.5": {"impact": .5},
           "整張成交": {"lot": 1000}, "零股價差和整股一樣": {"odd": 1.0}, "手續費不打折": {"fee": .001425}, "一筆最多吃 0.5% 量": {"participation": .005}}
CAPS = (300_000, 1_000_000, 3_000_000, 10_000_000)


def pools(res: dict | None, cfg: dict) -> dict:
    """母池沿用正式研究選定的；沒有就用設定檔第一個。母池不同時分開成另一次試驗，不混在一起比。"""
    if res and res.get("horizons"):
        return res
    p = cfg.get("pools") or {}
    r, s = (p.get("rules") or ["INST2Y"]), int((p.get("sizes") or [100])[0])
    r = "INST2Y" if "INST2Y" in r else r[0]
    return {"horizons": {h: {"chosen_pool": {"rule": r, "size": s}} for h in ("short", "mid", "long")}}


def candidates() -> tuple:
    """每一條登錄、有可能走到升級審查的線（參賽者代號）。敏感度、逐單、截斷檢查都要涵蓋它們（RC23-14：以前 R22 沒有）。"""
    from .rc20_daily import LINES
    return tuple(dict.fromkeys(["B0R", *(v[0] for v in LINES.values())]))


def sensitivity(A, log=lambda *_: None, ids: tuple | None = None) -> pd.DataFrame:
    """同一份名單，只改一種交易假設，看答案會不會翻。預設跑全部登錄線。"""
    rows, ids = [], ids or candidates()
    for h in A.pool:
        mem, _ = A.Z(h)
        E = K.lineup(A, h, ids)
        for k, e in E.items():
            pl = A.plan(h, e["scores"], mem, **(e.get("kw") or {}))[0]
            for v, kw in VARIANT.items():
                x = L.simulate(A.M, pl, A.H[h], A.step, A.start, A.capital, L.replace(A.cost, **kw))
                s = L.stats(x)
                rows.append({"h": h, "model": k, "改什麼": v, "資金": A.capital, "cagr": s["cagr"], "mdd": s["mdd"], "cost_yr": s["cost_yr"], "fill": s.get("fill"), "min_cash": x["min_cash"]})
            for c in CAPS:
                x = L.simulate(A.M, pl, A.H[h], A.step, A.start, float(c), A.cost)
                s = L.stats(x)
                rows.append({"h": h, "model": k, "改什麼": "資金規模", "資金": c, "cagr": s["cagr"], "mdd": s["mdd"], "cost_yr": s["cost_yr"], "fill": s.get("fill"), "min_cash": x["min_cash"]})
    return pd.DataFrame(rows)


def fixed_picks(B, cfg: dict, res: dict, i: int) -> dict:
    """第 i 個訊號日，每一條寫死權重的登錄線從零開始買的前八名與名次權重（看訂單會不會因為截斷而不同）。"""
    from .rc20_daily import LINES, fixed_weights
    from .rc20_replay import Arena
    from .rc20_weights import SHAPE23 as W23
    A = Arena(B, cfg, res)
    A.start, out = 0, {}
    for h in A.pool:
        mem, Z = A.Z(h)
        for k, (ent, hz, *_r) in LINES.items():
            w = fixed_weights(k)
            if not w or h not in w or not len(mem[i]):
                continue
            v = A.vec(w[h])
            sc = [None] * A.S
            sc[i] = Z[i] @ v
            out[f"{k}|{h}"] = [A.M.tickers[j] for j in K.fresh(A, h, sc, mem, i, None, 2 if ent.startswith("FIX.R22") else None, *((W23["K"], W23["corr"]) if ent.startswith("FIX.R23") else ()))]
    return out


def leak(st, cfg: dict, B, cuts: list, log=lambda *_: None, tol: int = 0, res: dict | None = None) -> list[dict]:
    """防偷看：把原始資料截到過去某個訊號日重建，和完整資料那一天逐格比。有一格不同就是用到了未來。
    v3.58.0（RC23-14）：先比「應該要有的」——欄位集合、當天母池成員、缺值的位置；以前只比兩邊都有的，少一欄或少一檔會被當成完全相同。最後比每條寫死權重線的前八名。"""
    from .bundle import build_bundle
    from .panel import build_panel
    out, full = [], {t: j for j, t in enumerate(B.tickers)}
    for c in cuts:
        d = pd.Timestamp(c)
        i = int(pd.DatetimeIndex(B.sig_dates).get_indexer([d])[0])
        if i < 0:
            continue
        Q = build_bundle(build_panel(st, start=cfg["data"]["start"], end=d), cfg, log=lambda *_: None)
        q = int(pd.DatetimeIndex(Q.sig_dates).get_indexer([d])[0])
        row = {"cut": str(d.date()), "blocks": {}, "ok": True}
        if q < 0:
            out.append(row | {"ok": False, "why": "截斷後這一天不是訊號日"})
            continue
        com = [t for t in Q.tickers if t in full]
        top = max(cfg["pools"]["sizes"])
        live = lambda X, ii: {X.tickers[j] for j in np.flatnonzero(((np.asarray(X.a["RANKS"])[:, ii] > 0) & (np.asarray(X.a["RANKS"])[:, ii] <= top)).any(0))}            # noqa: E731  當天進得了任一母池的股票；名次在最大母池以外的，資料包本來就只留曾經進過的
        m1, m2 = live(B, i), live(Q, q)
        row["blocks"]["母池成員"] = {"cells": len(m1 | m2), "different": len(m1 ^ m2), "factors": sorted(m1 ^ m2)[:20]}
        a, b = np.array([full[t] for t in com]), np.array([Q.tickers.index(t) for t in com])
        for key, fs in (("U", (B.factors, Q.factors)), ("X1_U", (B.meta.get("x1_factors"), Q.meta.get("x1_factors"))), ("N20_U", (B.meta.get("n20_factors"), Q.meta.get("n20_factors")))):
            if key not in B.a and key not in Q.a:
                continue
            gone = sorted(set(fs[0] or []) ^ set(fs[1] or []))
            if gone or key not in B.a or key not in Q.a:
                row["blocks"][key + " 欄位"] = {"cells": len(set(fs[0] or []) | set(fs[1] or [])), "different": max(1, len(gone)), "factors": gone[:20]}
            if key not in B.a or key not in Q.a:
                continue
            both = [f for f in fs[0] if f in fs[1]]
            x = np.asarray(B.a[key])[i][a][:, [fs[0].index(f) for f in both]].astype(int)
            y = np.asarray(Q.a[key])[q][b][:, [fs[1].index(f) for f in both]].astype(int)
            dif = np.abs(x - y) > tol
            row["blocks"][key] = {"cells": int(dif.size), "different": int(dif.sum()), "factors": [both[j] for j in np.flatnonzero(dif.any(0))][:20]}
        r1, r2 = np.asarray(B.a["RANKS"])[:, i][:, a], np.asarray(Q.a["RANKS"])[:, q][:, b]
        row["blocks"]["母池名次"] = {"cells": int(r1.size), "different": int((r1 != r2).sum()), "factors": []}
        if res:
            try:
                p1, p2 = fixed_picks(B, cfg, res, i), fixed_picks(Q, cfg, res, q)
                bad = sorted(k for k in set(p1) | set(p2) if p1.get(k) != p2.get(k))
                row["blocks"]["登錄線前八名"] = {"cells": len(set(p1) | set(p2)), "different": len(bad), "factors": bad[:20]}
            except Exception as e:  # noqa: BLE001
                row["blocks"]["登錄線前八名"] = {"cells": 0, "different": 1, "factors": [f"{type(e).__name__}: {e}"]}
        row["ok"] = all(v["different"] == 0 for v in row["blocks"].values())
        out.append(row)
        log(f"  截斷到 {d.date()} 重建：" + ("每一格都一樣" if row["ok"] else "有差異 " + str({k: v["different"] for k, v in row["blocks"].items() if v["different"]})))
    return out


def bundles(B, cfg: dict, n: int, log):
    """五個換股起點的資料包：0 是原來那一包，1～4 要有原始資料才能重建（訊號日從第 1＋k 個交易日開始數）。"""
    yield 0, B
    root = Path(cfg["data"]["dir"])
    if n <= 1 or not (root / "raw" / "price").is_dir():
        return
    from .bundle import build_bundle
    from .panel import build_panel
    from .store import Store
    P = build_panel(Store(root), start=cfg["data"]["start"], end=pd.Timestamp(B.days[-1]))
    for k in range(1, n):
        yield k, build_bundle(P, {**cfg, "research": {**cfg["research"], "signal_phase": k}}, log=lambda *_: None)


def replay(B, cfg: dict, res: dict | None, rc: dict, out_dir: Path, log=print, budget_min: float = 120.0, ids=K.MAIN, meta: dict | None = None) -> dict:
    from .rc20 import SPEC_ID
    from .rc20_out import fingerprint, run_id
    from .rc20_replay import Arena
    t0, res = time.time(), pools(res, cfg)
    parts, blocked, sens, orders = [], [], None, []
    n = int(rc.get("phases", 5))
    H, M = None, None
    for k, Bk in bundles(B, cfg, n, log):
        if k and time.time() - t0 > .7 * budget_min * 60:
            blocked.append({"what": f"換股起點 {k}", "why": "時間不夠"})
            continue
        A = Arena(Bk, cfg, res)
        if k == 0:
            H, M = A.H, A.M
            try:
                sens = sensitivity(A, log)
                for h in A.pool:
                    mem, _ = A.Z(h)
                    for m, e in K.lineup(A, h, candidates()).items():
                        orders.append(A.play(h, A.plan(h, e["scores"], mem, **(e.get("kw") or {}))[0], log=True)["orders"].drop(columns=["d", "i", "j"]).assign(h=h, model=m))
            except Exception as e:  # noqa: BLE001
                blocked.append({"what": "敏感度與逐單", "why": f"{type(e).__name__}: {e}"})
        parts.append(K.run(A, k, int(rc.get("controls", 1000)), ids, log=log))
        del A, Bk
    if len(parts) < n:
        blocked.append({"what": f"換股起點只跑了 {len(parts)}／{n} 個", "why": "沒有原始資料可以重建平移的資料包" if len(parts) == 1 else "時間不夠或歷史太短"})
    syn = bool(B.meta.get("synthetic"))
    log("  彙整：分層抽日、隨機對照、六種市場…")
    out = R.summarise(parts, H, M.days, M.br, syn, int(rc.get("draws", 5000)), log)
    np_ = B.meta.get("n_pit") or {}
    if np_.get("state") != "OK":
        blocked.append({"what": "市場共識的盈餘意外（N）", "why": np_.get("why") or "沒有公告前的共識快照", "instead": "改跑季節性 EPS 意外＋月營收跳升（S 線），另外登錄，不掛 N 的名字"})
    for f in ("q_accr", "q_roic", "v_fcf", "q_delever"):
        c = ((B.meta.get("n20") or {}).get("cover_last") or {}).get(f)
        if c is not None and c < .2:
            blocked.append({"what": f"財報因子 {f}", "why": f"只有 {c:.0%} 的股票有資產負債表／現金流量表", "instead": "同業估值與獲利品質其他欄位照常"})
    if pd.Timestamp(B.sig_dates[0]) < pd.Timestamp("2020-10-26"):
        blocked.append({"what": "2020-10-26 以前的盤中零股", "why": "那時候還沒有盤中零股交易，用零股買滿八檔其實做不到", "instead": "敏感度表另外列「整張成交」與不同資金規模"})
    cuts = []
    if int(rc.get("leak_cuts", 0)) and (Path(cfg["data"]["dir"]) / "raw" / "price").is_dir() and time.time() - t0 < .85 * budget_min * 60:
        from .store import Store
        s = pd.DatetimeIndex(B.sig_dates)
        rng = np.random.default_rng([int(rc.get("seed", 0)), len(s)])
        pick = sorted(rng.choice(np.arange(len(s) // 3, len(s) - 13), int(rc["leak_cuts"]), replace=False))
        try:
            cuts = leak(Store(cfg["data"]["dir"]), cfg, B, [s[i] for i in pick], log, res=res)
        except Exception as e:  # noqa: BLE001
            blocked.append({"what": "截斷未來重建", "why": f"{type(e).__name__}: {e}"})
    else:
        blocked.append({"what": "截斷未來重建", "why": "沒有原始資料或時間不夠"})
    R.finalise(out, cuts)
    out |= {"leak": cuts, "blocked": blocked, "run_id": run_id(B), "spec": SPEC_ID, "asof": str(B.sig_dates[-1].date()), "seconds": round(time.time() - t0), "grade": "合成資料：只驗證程式" if syn else "真實歷史重播（回顧式：規則是看過這段歷史以後才寫的）"}
    if sens is not None:
        out["sensitivity"] = sens.round(6).to_dict("records")
    man = {"synthetic": syn, "run_id": out["run_id"], "asof": out["asof"], "spec": SPEC_ID, "fingerprint": fingerprint(B), "grade": out["grade"], "cost": {k: getattr(L.Cost(), k) for k in L.Cost.__dataclass_fields__}, "rc21": rc, **(meta or {})}
    ex = {"availability_by_year.csv": R.availability(B, {}), "blocked.json": blocked, "leak_check.json": cuts, "fold_integrity.csv": folds(M.days, B, syn)}
    if sens is not None:
        ex["sensitivity.csv"] = sens
    if orders:
        ex["orders.csv"] = pd.concat(orders)
    z = R.write(out, parts, Path(out_dir), ex, man)
    log(f"  寫入 {z.name}（{z.stat().st_size / 1e6:.1f} MB，{out['seconds']} 秒）")
    return out


def folds(days, B, syn: bool) -> pd.DataFrame:
    """每一年的交易日有沒有缺，以及現在的歷史長度容得下幾個完整外層年度。"""
    from . import rc20_validate as V
    from .tradedays import check
    days = pd.DatetimeIndex(days)
    rows = []
    for y in range(days[0].year, days[-1].year + 1):
        c = check(days, max(pd.Timestamp(y, 1, 1), days[0]), min(pd.Timestamp(y + 1, 1, 1), days[-1] + pd.Timedelta(days=1)), exact=not syn)
        rows.append({"kind": "年度", "period": str(y), "complete": c["complete"], "basis": c["basis"], "have": c["have"], "expected": c["expected"], "why": c["why"]})
    for nm, mt, inn in (("嚴格 3＋3", 3, 3), ("寬鬆 2＋3", 2, 3), ("固定權重 0＋3", 0, 3)):
        det: list = []
        for w, d in zip(V.years(days, B.sig_dates[0], mt, inn, 12, det, exact=not syn), det):
            rows.append({"kind": nm, "period": d["outer"], "complete": w[3], "basis": d["basis"], "have": None, "expected": None, "why": d["why"] or ("" if d["time_up"] else "這一年還沒過完")})
    return pd.DataFrame(rows)


def load(art: Path) -> dict | None:
    p = Path(art) / "evidence" / "rc21" / "rc21.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except ValueError:
        return None
