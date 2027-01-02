"""v3.55.0 把五個換股起點的盲走合起來，算出每個模型、每個期限的答案，並寫出可以重算的檔案（RC21 4.5、7.3）。"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import rc21_stats as T
from . import rc21_walk as K
from .rc20 import name_of

MIN_CONTROL = ("fill", "win", "beat")
VS = {"b": "0050", "ew": "同母池等權", "cm": "同產業同規模的隨機籃"}


def zh(k: str) -> str:
    return K.NAMES.get(k) or ("0050 買進持有" if k == "0050" else name_of(k))


def _f(x):
    return None if x is None or not np.isfinite(x) else float(x)


def summarise(parts: list, H_main: dict, days, br, synthetic: bool, B: int = 5000, log=lambda *_: None) -> dict:
    """parts＝每個起點 rc21_walk.run 的結果。"""
    C = pd.concat([p["cohort"] for p in parts], ignore_index=True).sort_values(["date", "phase"], kind="stable")
    S = pd.concat([p["seats"] for p in parts], ignore_index=True)
    X = pd.concat([p["stats"] for p in parts], ignore_index=True)
    D = pd.concat([p["deciles"] for p in parts], ignore_index=True)
    days = pd.DatetimeIndex(days)
    step = len(parts)
    out = {"synthetic": synthetic, "phases": step, "hs": list(K.HS), "h": {}, "from": str(C["date"].min().date()), "to": str(C["date"].max().date()), "signal_days": int(C["date"].nunique())}
    want = days[(days >= C["date"].min()) & (days <= C["date"].max())]
    out["coverage"] = {"trading_days": len(want), "with_list": int(np.isin(want, C["date"].unique()).sum())}
    ps, series = {}, {}
    for h, c in C.groupby("h", sort=False):
        H0 = H_main[h]
        z = {"H": H0, "models": {}, "days": int(c["date"].nunique())}
        dt = np.sort(c["date"].unique())
        st = c.drop_duplicates("date").set_index("date")["state"].reindex(dt).to_numpy()
        cell = T.cells(dt, st)
        W, info = T.stratified(cell, B)
        z["draws"] = info
        z["state_days"] = {K.STATES[s]: int((st == s).sum()) for s in range(6)}
        di = days.get_indexer(pd.DatetimeIndex(dt))
        ev = K.events(days, br, di)
        for k, g in c.groupby("model", sort=False):
            g = g.set_index("date").reindex(dt)
            s = S[(S["h"] == h) & (S["model"] == k)]
            m = {"name": zh(k), "from": str(g["ret1"].first_valid_index().date()) if g["ret1"].notna().any() else None, "by": {}}
            for H in K.HS:
                r, L = g[f"ret{H}"].to_numpy(float), int(np.ceil((H + 5) * step / 5))
                if np.isfinite(r).sum() < 20:
                    continue
                f, net = s["filled"].to_numpy(bool), s[f"net{H}"].to_numpy(float)
                bh = s[f"b{H}"].to_numpy(float)                                                    # 每一席自己的 0050：對到真正賣掉的那個開盤
                fin = np.isfinite(net) & np.isfinite(bh)
                due = g[f"b{H}"].notna() | (g[f"open{H}"].fillna(0) > 0)
                q = {"lists": int(np.isfinite(r).sum()), "seats": int(np.isfinite(bh).sum()), "fill": float(f[np.isfinite(bh)].mean()), "win": float((net[fin] > 0).mean()) if fin.any() else None, "beat": float((net[fin] > bh[fin]).mean()) if fin.any() else None,
                     "list_win": float((r[np.isfinite(r)] > 0).mean()), "list_beat": float((r - g[f"b{H}"].to_numpy(float))[np.isfinite(r)].__gt__(0).mean()), "mean": float(np.nanmean(r)), "median": float(np.nanmedian(r)), "q05": float(np.nanquantile(r, .05)),
                     "late": float((s[f"late{H}"].to_numpy()[fin] > 0).mean()) if fin.any() else None, "due": int(due.sum()), "open": int((g[f"open{H}"].fillna(0) > 0).sum())}
                for v in VS:
                    e = r - g[f"{v}{H}"].to_numpy(float)
                    q[f"vs_{v}"] = T.block_mean(e, L) | {"median": float(np.nanmedian(e))}
                q["ic"] = T.block_mean(g[f"ic{H}"].to_numpy(float), L)                             # 毛報酬
                q["icn"] = T.block_mean(g[f"icn{H}"].to_numpy(float), L)                           # 買得到的那些、扣成本後
                for nm, a_, b_ in (("rank", "rr", "rb"), ("hold", "rp", "pb")):                    # 同一份名單換口徑：名次權重；續抱規則之下真正持有的名單
                    e = g[f"{a_}{H}"].to_numpy(float) - g[f"{b_}{H}"].to_numpy(float)
                    q[f"vs_b_{nm}"] = T.block_mean(e, L) | {"median": float(np.nanmedian(e)) if np.isfinite(e).any() else None}
                q["rank_minus_equal"] = T.block_mean((g[f"rr{H}"] - g[f"rb{H}"] - g[f"ret{H}"] + g[f"b{H}"]).to_numpy(float), L)
                q["vs_cr"] = T.block_mean(r - g[f"cr{H}"].to_numpy(float), L)
                q["controls"] = float((g["controls"].reindex(g.index[np.isfinite(r)]) >= 1).mean()) if "controls" in g else None
                q["pct"] = float(np.nanmean(g[f"cp{H}"].to_numpy(float)))
                q["lift"] = _f(np.nanmean(g[f"hit{H}"]) / np.nanmean(g[f"base{H}"])) if np.nanmean(g[f"base{H}"]) > 0 else None
                q["next16"] = _f(np.nanmean(r - g[f"n9_{H}"].to_numpy(float)))
                q["spaced"] = T.spaced(di, r - g[f"b{H}"].to_numpy(float), H, g[f"end{H}"].fillna(-1).to_numpy(int))
                q["draw_b"] = T.draw_summary(T.draw_means(W, cell, r - g[f"b{H}"].to_numpy(float)))
                q["draw_cm"] = T.draw_summary(T.draw_means(W, cell, r - g[f"cm{H}"].to_numpy(float)))
                q["draw_eq"] = T.draw_summary(T.draw_means(W, cell, r - g[f"b{H}"].to_numpy(float), equal=True))
                m["by"][str(H)] = q
            if str(H0) not in m["by"]:
                continue
            r, b, cm = (g[f"{v}{H0}"].to_numpy(float) for v in ("ret", "b", "cm"))
            ok = np.isfinite(r)
            m["state"] = {K.STATES[q]: {"n": int((ok & (st == q)).sum()), "ret": _f(r[ok & (st == q)].mean()), "ex": _f((r - b)[ok & (st == q)].mean()), "ctrl": _f(np.nanmean((r - cm)[ok & (st == q)])), "win": _f((r > b)[ok & (st == q)].mean())} for q in range(6) if (ok & (st == q)).sum() >= 5}
            y = pd.DatetimeIndex(dt).year
            m["year"] = {str(q): {"n": int((ok & (y == q)).sum()), "ret": _f(r[ok & (y == q)].mean()), "ex": _f((r - b)[ok & (y == q)].mean()), "ctrl": _f(np.nanmean((r - cm)[ok & (y == q)])), "win": _f((r > b)[ok & (y == q)].mean())} for q in sorted(set(y[ok]))}
            m["event"] = {}
            for e, a in ev.items():
                w = ok & np.isfinite(a)
                if w.sum() >= 3:
                    gx = pd.Series((r - b)[w]).groupby(a[w]).mean()                              # 同一件事的幾天先平均成一份
                    m["event"][e] = {"events": int(len(gx)), "days": int(w.sum()), "ex": float(gx.mean()), "win": float((gx > 0).mean())}
            x = s[np.isfinite(s[f"net{H0}"].to_numpy(float))]
            m["calibration"] = T.calibrate(x["date"], x[f"exit{H0}"], x["pct"], (x[f"net{H0}"].to_numpy(float) > x[f"b{H0}"].to_numpy(float)).astype(float)) if len(x) else {"rows": [], "usable": False, "why": "沒有資料"}
            d = D[(D["h"] == h) & (D["model"] == k)]
            m["deciles"] = [_f(d[f"d{q}"].mean()) for q in range(10)]
            a = X[(X["h"] == h) & (X["model"] == k)]
            o = X[(X["h"] == h) & (X["model"] == "0050")].set_index("phase")
            if len(a):
                dl = a.set_index("phase")["log_yr"] - o["log_yr"].reindex(a["phase"].to_numpy())
                m["account"] = {"from": str(a["from"].min()), "cagr": [float(a["cagr"].min()), float(a["cagr"].median()), float(a["cagr"].max())], "mdd": float(a["mdd"].max()), "vs0050_log": [float(dl.min()), float(dl.median()), float(dl.max())], "wins": int((dl > 0).sum()), "phases": int(a["phase"].nunique()), "phase_ids": sorted(int(v) for v in a["phase"].unique()),
                                "mdd_0050": float(o["mdd"].max()), "cost_yr": float(a["cost_yr"].median()), "turnover_yr": float(a["turnover_yr"].median()), "min_cash": float(a["min_cash"].min())}
            z["models"][k] = m
            series[(h, k)] = (dt, r - b)
            q = m["by"][str(H0)]
            for v in ("vs_b", "vs_cm"):
                ps[(h, k, v)] = q[v].get("p")
        o = X[(X["h"] == h) & (X["model"] == "0050")]
        z["bench"] = {"cagr": float(o["cagr"].median()), "mdd": float(o["mdd"].max())} if len(o) else {}
        out["h"][h] = z
        log(f"  {h}：{z['days']} 個決策日、{len(z['models'])} 個模型")
    adj = T.holm(ps)
    out["tests"] = len(adj)
    for h, z in out["h"].items():
        for k, m in z["models"].items():
            m["p_adj"] = {v: adj.get((h, k, v)) for v in ("vs_b", "vs_cm")}
            m["verdict"] = verdict(m, z["H"], synthetic)
            m["spec"] = spec_of(k)
        z["lead"] = max((k for k in z["models"] if k not in ("MOM", "LOWVOL")), key=lambda k: (z["models"][k]["verdict"]["passed"], z["models"][k]["by"][str(z["H"])]["vs_b"].get("lo") or -1), default=None)
        dt = series[(h, z["lead"])][0]
        z["ticks"] = {"d": [str(pd.Timestamp(d).date()) for d in dt], **{k: [None if not np.isfinite(v) else round(float(v), 4) for v in series[(h, k)][1]] for k in dict.fromkeys(("B0R", "CORE", z["lead"])) if (h, k) in series}}
    return finalise(out)


NEED_PHASES, NEED_P = (0, 1, 2, 3, 4), ("vs_b", "vs_cm")


def spec_of(k: str) -> str | None:
    """參賽者的規格指紋（和登錄表、每日封存、升級審查用同一個函式）。不是登錄線的回 None。"""
    try:
        from .rc20_daily import entrant_spec
        return entrant_spec(k)
    except Exception:  # noqa: BLE001
        return None


def verdict(m: dict, H: int, synthetic: bool) -> dict:
    """事先寫死的門檻，全部過才算「歷史上選得準」；過了也只是可以繼續前瞻，不會自動換掉現行模型。
    v3.58.0（RC23-04）：五個起點要真的是 0～4 各一個；每一個必要的調整後 p 都要有值，缺一個就是沒過，不能只看有值的那幾個。門檻本身沒有動。"""
    q, a = m["by"][str(H)], m.get("account") or {}
    ids = tuple(a.get("phase_ids") or ())
    five = ids == NEED_PHASES
    pj = m.get("p_adj") or {}
    have_p = all(pj.get(v) is not None and np.isfinite(pj[v]) for v in NEED_P)
    worst = max(pj[v] for v in NEED_P) if have_p else None
    y = [v["ex"] for v in m["year"].values() if v["n"] >= 40]
    t = [("樣本夠多", (q["spaced"].get("n") or 0) >= 24 and len(y) >= 3, f"不重疊 {q['spaced'].get('n', 0)} 份、{len(y)} 個年度"),
         ("贏 0050", (q["vs_b"].get("lo") or -1) > 0, f"每份 {100 * (q['vs_b'].get('mean') or 0):+.2f}%，90% 下限 {100 * (q['vs_b'].get('lo') or 0):+.2f}%"),
         ("贏同產業同規模的隨機籃", (q["vs_cm"].get("lo") or -1) > 0, f"每份 {100 * (q['vs_cm'].get('mean') or 0):+.2f}%，90% 下限 {100 * (q['vs_cm'].get('lo') or 0):+.2f}%"),
         ("排序有預測力", (q["ic"].get("lo") or -1) > 0, f"Rank IC {q['ic'].get('mean') or 0:+.3f}，90% 下限 {q['ic'].get('lo') or 0:+.3f}"),
         ("5,000 次抽日", (q["draw_b"].get("positive") or 0) >= .95 and (q["draw_eq"].get("positive") or 0) >= .90, f"{q['draw_b'].get('positive', 0):.0%} 的抽法贏 0050；六種市場一樣重時 {q['draw_eq'].get('positive', 0):.0%}"),
         ("每年穩定", bool(y) and sum(v > 0 for v in y) >= .6 * len(y), f"{len(y)} 年裡贏 {sum(v > 0 for v in y)} 年"),
         ("連續帳五個起點", five and a["wins"] >= 4 and a["mdd"] <= a["mdd_0050"] + .10, f"{len(ids) or a.get('phases', 0)} 個起點贏 {a.get('wins', 0)} 個，最大回撤 {a.get('mdd', 0):.0%}（0050 {a.get('mdd_0050', 0):.0%}）" + ("" if five else "；要 0～4 五個起點都跑完")),
         ("扣掉試了很多次", have_p and worst <= .10, f"調整後 p＝{worst:.2f}" if have_p else "有一項比較沒有 p（樣本不夠或沒跑），算沒過")]
    n = sum(bool(x[1]) for x in t)
    return {"ok": n == len(t) and not synthetic, "passed": n, "of": len(t), "tests": [{"name": x[0], "ok": bool(x[1]), "text": x[2]} for x in t], "text": ("合成資料，不是績效" if synthetic else "歷史驗效全部通過，繼續看前瞻" if n == len(t) else "沒有全部通過：" + "、".join(x[0] for x in t if not x[1]))}


def finalise(out: dict, leak: list | None = None) -> dict:
    """完整證據清單：八關是統計，這裡是「東西有沒有到齊」。任何一項缺了，歷史結論一律不算通過（RC23-04、14）。"""
    lk = leak or []
    ev = [("真實資料", not out.get("synthetic"), "合成資料" if out.get("synthetic") else "真實行情"),
          ("五個起點都跑完", int(out.get("phases") or 0) == 5, f"{out.get('phases') or 0}／5"),
          ("截斷未來重建，零差異", bool(lk) and all(x.get("ok") for x in lk), "還沒跑" if not lk else f"{sum(bool(x.get('ok')) for x in lk)}／{len(lk)} 個時點一致")]
    out["evidence"] = [{"name": a, "ok": bool(b), "text": c} for a, b, c in ev]
    full = all(x["ok"] for x in out["evidence"])
    for z in out["h"].values():
        for m in z["models"].values():
            v = m["verdict"]
            v["gates"] = v.get("gates", v["passed"] == v["of"])
            v["ok"] = bool(v["gates"] and full)
            if v["gates"] and not full:
                v["text"] = "八關都過，但證據還沒到齊：" + "、".join(x["name"] for x in out["evidence"] if not x["ok"])
    return out


def availability(B, first: dict) -> pd.DataFrame:
    """每一年、每一種資料有多少比例的（決策日 × 母池成員）真的有值。"""
    y = pd.DatetimeIndex(B.sig_dates).year.to_numpy()
    tr = np.asarray(B.a["TRADE"], bool)
    names = [(B.factors, "U"), (B.meta.get("x1_factors") or [], "X1_U"), (B.meta.get("n20_factors") or [], "N20_U")]
    rows = []
    for fs, key in names:
        if key not in B.a:
            continue
        U = np.asarray(B.a[key])
        for j, f in enumerate(fs):
            for q in np.unique(y):
                m = y == q
                den = tr[m].sum()
                rows.append({"factor": f, "year": int(q), "coverage": float(((U[m][:, :, j] > 0) & tr[m]).sum() / den) if den else 0.0, "days": int(m.sum())})
    t = pd.DataFrame(rows)
    t["可以用"] = t["coverage"] >= .6
    return t


def write(out: dict, parts: list, folder: Path, extra: dict | None = None, meta: dict | None = None) -> Path:
    """寫出 7.3 的檔案，包成一個 zip；每個檔案的雜湊寫在 SHA256SUMS。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    f: dict = {}
    csv = lambda t: t.to_csv(index=False).encode("utf-8-sig")                                       # noqa: E731
    pq = lambda t: (lambda b: (t.to_parquet(b, index=False), b.getvalue())[1])(io.BytesIO())        # noqa: E731
    P = pd.concat([p["pool"] for p in parts], ignore_index=True)
    f["predictions_all.parquet"] = pq(P)
    f["pool_history.parquet"] = pq(P[["phase", "date", "h", "ticker", "ok", "buyable", "relaxed"]])
    S = pd.concat([p["seats"] for p in parts], ignore_index=True)
    f["cohort_seats.csv"] = csv(S.drop(columns=["i", "j"]).round(6))
    C = pd.concat([p["cohort"] for p in parts], ignore_index=True)
    f["matched_controls.csv"] = csv(C.drop(columns=["i"]).round(6))
    st = pd.concat([p["stats"] for p in parts], ignore_index=True)
    f["account_stats.csv"] = csv(st.round(6))
    nav = pd.concat([pd.DataFrame(p["nav"]) for p in parts], axis=1).round(6)
    nav.index.name = "date"
    f["nav_daily.csv"] = csv(nav.reset_index())
    rows, bits = [], {}
    for h, c in C.groupby("h", sort=False):
        dt = np.sort(c["date"].unique())
        s = c.drop_duplicates("date").set_index("date")["state"].reindex(dt).to_numpy()
        cell = T.cells(dt, s)
        W, info = T.stratified(cell, out["h"][h]["draws"]["B"])
        bits[h] = np.packbits(W)
        rows += [{"h": h, "date": str(pd.Timestamp(d).date()), "state": K.STATES[q] if q >= 0 else "歷史不夠", "cell": int(e), "times_drawn": int(n)} for d, q, e, n in zip(dt, s, cell, W.sum(0))]
    f["stratified_dates.csv"] = csv(pd.DataFrame(rows))
    b = io.BytesIO()
    np.savez_compressed(b, seed=T.SEED, **bits)
    f["stratified_draws.npz"] = b.getvalue()
    for k, v in (extra or {}).items():
        f[k] = v if isinstance(v, bytes) else csv(v) if isinstance(v, pd.DataFrame) else json.dumps(v, ensure_ascii=False, indent=1, default=str).encode()
    f["summary.json"] = json.dumps(out, ensure_ascii=False, default=str).encode()
    f["vintage_manifest.json"] = json.dumps({**(meta or {}), "files": {k: {"bytes": len(v), "sha256": hashlib.sha256(v).hexdigest()} for k, v in f.items()}}, ensure_ascii=False, indent=1, default=str).encode()
    f["SHA256SUMS"] = "".join(f"{hashlib.sha256(v).hexdigest()}  {k}\n" for k, v in f.items()).encode()
    z = folder / "rc21_evidence.zip"
    with zipfile.ZipFile(z.with_suffix(".part"), "w", zipfile.ZIP_DEFLATED) as a:
        for k, v in f.items():
            a.writestr(k, v)
    z.with_suffix(".part").replace(z)
    (folder / "rc21.json").write_text(json.dumps(out | {"meta": meta or {}}, ensure_ascii=False, default=str), encoding="utf-8")
    return z
