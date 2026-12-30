"""v3.55.0 用「使用者電腦裡真的跑出來的歷史報告」做的驗效（RC21：部署前就能做的真實檢查）。

輸入：每一版完整報告（kosto_full_report_v*.zip 解開後的資料夾）裡的每日淨值、每一期名單、市場階段。都是真實行情、已扣當時的成本（個股來回 67.1 基點），
      合計 8 個版本 × 3 個期間、2021-01-13～2026-10-22 每個交易日、每版每期 280 份名單。
能回答：選的股票之後 1～60 個交易日贏不贏 0050、贏不贏同母池等權；換日期、換市場、去掉最好的幾週還成不成立；事後挑最好的版本下一年還好不好。
不能回答（報告裡沒有落選股票的行情）：同一天隨機抽 1,000 籃、Rank IC、十分位。這些由 python cli.py rc21-replay 在有資料包的地方做（每 5 個交易日自動一次）。
一定要一起講的限制：這些版本是看過同一段歷史以後一版一版改出來的，所以全部是「回顧式」，不是樣本外。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import rc20_validate as V
from . import rc21_stats as T
from . import rc21_walk as K
from . import tradedays

H0 = {"short": 5, "mid": 20, "long": 60}
ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def read(root: Path) -> dict:
    """{(版本, 期間): {nav, picks, desc, built}}；只收 synthetic=false 的。"""
    out = {}
    for d in sorted(Path(root).iterdir()):
        j = d / "results_summary.json"
        if not j.is_file():
            continue
        m = json.loads(j.read_text(encoding="utf-8"))
        if m["meta"].get("synthetic") is not False:
            continue
        for h in H0:
            n = pd.read_csv(d / f"nav_{h}.csv", encoding="utf-8-sig", index_col=0, parse_dates=True)
            p = pd.read_csv(d / f"picks_history_{h}.csv", encoding="utf-8-sig", parse_dates=["date"])
            c = m["horizons"][h]
            out[(d.name, h)] = {"nav": n, "picks": p, "desc": c["chosen"].get("variant"), "pool": f"{c['chosen_pool']['rule']}{c['chosen_pool']['size']}", "built": m["meta"]["built"][:10], "hold": m["protocol"]["holdout_start"]}
    return out


def picks_cost(root: Path, v: str, h: str) -> pd.DataFrame:
    f = pd.ExcelFile(Path(root) / v / "report.xlsx")
    x = f.parse(next(n for n in f.sheet_names if n.startswith(f"{ZH[h][0]}_每期")), dtype={"picks": str})
    x["date"] = pd.to_datetime(x["date"])
    return x


def study(root: Path, B: int = 5000, log=lambda *_: None) -> dict:
    D = read(root)
    if not D:
        raise SystemExit("沒有找到真實報告")
    any_ = next(iter(D.values()))["nav"]
    days = any_.index
    b = any_["0050"].pct_change().fillna(0.0).to_numpy()
    st = K.states(b, np.arange(len(days)))
    # 開頭 270 天的波動歷史不夠三年：用市場階段檔的指數往前補（2019 年起），只拿來判斷狀態
    ms = pd.read_csv(next(Path(root).glob("*/market_stage.csv")), encoding="utf-8-sig", index_col=0, parse_dates=True)["index"]
    long_ = ms.pct_change().fillna(0.0)
    s2 = K.states(long_.to_numpy(), np.arange(len(long_)))
    s2 = pd.Series(s2, index=long_.index).reindex(days).fillna(-1).astype(int).to_numpy()
    st = np.where(st >= 0, st, s2)
    cell = T.cells(days, st)
    W, info = T.stratified(cell, B)
    ev = K.events(days, b, np.arange(len(days)))
    cal = tradedays.check(days, days[0], days[-1] + pd.Timedelta(days=1))
    out = {"synthetic": False, "kind": "真實報告的回顧式驗效", "from": str(days[0].date()), "to": str(days[-1].date()), "trading_days": len(days), "calendar": {k: cal[k] for k in ("complete", "basis", "have", "expected", "why")}, "versions": sorted({v for v, _ in D}), "draws": {k: info[k] for k in ("B", "seed", "thin")} | {"cells": len(info["cells"])},
           "state_days": {K.STATES[q]: int((st == q).sum()) for q in range(6)}, "h": {}}
    lists, ps, rets = [], {}, {}
    for (v, h), x in D.items():
        n = x["nav"]
        s, z, e = (n[c].to_numpy(float) for c in ("策略", "0050", "母池等權"))
        m = {"version": v, "desc": x["desc"], "pool": x["pool"], "built": x["built"], "by": {}}
        L = lambda a, H: np.r_[a[H:] / a[:-H] - 1, np.full(H, np.nan)]                                                  # noqa: E731
        for H in K.HS:
            r, q, w = L(s, H), L(z, H), L(e, H)
            ok = np.isfinite(r)
            m["by"][str(H)] = {"n": int(ok.sum()), "win": float((r[ok] > 0).mean()), "beat": float((r > q)[ok].mean()), "beat_ew": float((r > w)[ok].mean()), "mean": float(r[ok].mean()), "vs_b": T.block_mean(r - q, H + 5) | {"median": float(np.median((r - q)[ok]))}, "vs_ew": T.block_mean(r - w, H + 5),
                               "spaced": T.spaced(np.arange(len(r)), r - q, H), "draw": T.draw_summary(T.draw_means(W, cell, r - q)), "draw_eq": T.draw_summary(T.draw_means(W, cell, r - q, equal=True)), "draw_ew": T.draw_summary(T.draw_means(W, cell, r - w))}
        H = H0[h]
        r, q, w = L(s, H), L(z, H), L(e, H)
        ok, y = np.isfinite(r), days.year
        m["state"] = {K.STATES[g]: {"n": int((ok & (st == g)).sum()), "ret": float(r[ok & (st == g)].mean()), "ex": float((r - q)[ok & (st == g)].mean()), "ex_ew": float((r - w)[ok & (st == g)].mean()), "win": float((r > q)[ok & (st == g)].mean())} for g in range(6) if (ok & (st == g)).sum() >= 5}
        m["event"] = {k: {"events": int(len(g)), "ex": float(g.mean()), "win": float((g > 0).mean())} for k, a in ev.items() if (ok & np.isfinite(a)).sum() >= 3 for g in [pd.Series((r - q)[ok & np.isfinite(a)]).groupby(a[ok & np.isfinite(a)]).mean()]}
        ry = {}
        for g in sorted(set(y)):
            t = np.flatnonzero(y == g)
            a0 = max(t[0] - 1, 0)
            ry[str(g)] = {"ret": float(s[t[-1]] / s[a0] - 1), "b": float(z[t[-1]] / z[a0] - 1), "ew": float(e[t[-1]] / e[a0] - 1)}
        m["year"] = ry
        dr, dq, de = (np.r_[0.0, a[1:] / a[:-1] - 1] for a in (s, z, e))
        rets[(v, h)] = dr
        yr = len(days) / 243
        dd = lambda a: float((a / np.maximum.accumulate(a) - 1).min())                                                       # noqa: E731
        m["account"] = {"cagr": float(s[-1] ** (1 / yr) - 1), "cagr_0050": float(z[-1] ** (1 / yr) - 1), "cagr_ew": float(e[-1] ** (1 / yr) - 1), "mdd": dd(s), "mdd_0050": dd(z), "vs0050": V.paired(dr, dq, V.BLOCK[h]), "vsew": V.paired(dr, de, V.BLOCK[h])}
        t2 = np.flatnonzero(days >= pd.Timestamp("2022-01-01"))[0] - 1
        for nm, a in (("since2022", t2), ("since2024", np.flatnonzero(days >= pd.Timestamp("2024-01-01"))[0] - 1)):
            k = (len(days) - 1 - a) / 243
            m["account"][nm] = {"cagr": float((s[-1] / s[a]) ** (1 / k) - 1), "cagr_0050": float((z[-1] / z[a]) ** (1 / k) - 1), "cagr_ew": float((e[-1] / e[a]) ** (1 / k) - 1)}
        c = picks_cost(root, v, h)
        c = c[np.isfinite(c["ret"]) & np.isfinite(c["bench"])].reset_index(drop=True)                              # 還沒到期的不算
        g = np.log1p(c["ret"]) - np.log1p(c["bench"])
        so = np.sort(g.to_numpy())[::-1]
        ann = 243 / H                                                                                              # 每一份抱 H 天
        m["lists"] = {"n": int(len(c)), "win": float((c["ret"] > 0).mean()), "beat": float((c["ret"] > c["bench"]).mean()), "mean_ex": float((c["ret"] - c["bench"]).mean()), "median_ex": float((c["ret"] - c["bench"]).median()), "ci": T.block_mean((c["ret"] - c["bench"]).to_numpy(), max(2, H // 5 + 1)), "ex_yr": float(g.mean() * ann), "ex_yr_no5": float(so[5:].sum() / len(so) * ann), "ex_yr_no10": float(so[10:].sum() / len(so) * ann),
                      "cost_yr": float(c["cost"].mean() * ann), "ex_yr_cost15": float((g - .5 * c["cost"]).mean() * ann), "ex_yr_cost2": float((g - c["cost"]).mean() * ann), "turnover": float(c["turnover"].mean()), "fill": float(c["n_filled"].sum() / c["n_picks"].sum())}
        tk = c["picks"].str.split("|").explode()
        m["lists"] |= {"stocks": int(tk.nunique()), "top_stock": str(tk.value_counts().index[0]), "top_share": float(tk.value_counts().iloc[0] / len(c))}
        lists.append(c.assign(version=v, h=h, excess=c["ret"] - c["bench"])[["version", "h", "date", "stage", "exposure", "n_picks", "n_filled", "turnover", "cost", "ret", "bench", "excess", "picks"]])
        ps[(v, h)] = m["by"][str(H)]["vs_b"]["p"]
        out["h"].setdefault(h, {})[v] = m
        log(f"{v} {h} 完成")
    adj = T.holm(ps)
    for (v, h), p in adj.items():
        out["h"][h][v]["p_adj"] = p
    out["walk"], out["overfit"] = {}, {}
    for h in H0:
        vs = sorted(v for v, q in D if q == h)
        a = np.stack([rets[(v, h)] for v in vs], 1)
        out["walk"][h] = persistence(days, a, vs, b)
        z = np.stack([b, *[a[:, j] for j in range(a.shape[1])]], 1)
        out["overfit"][h] = {"pbo": V.pbo(a), "cpcv": V.cpcv(z, H0[h])}
    out["overlay"] = overlay(pd.DataFrame({f"{v}|{h}": x["nav"]["策略"] for (v, h), x in D.items()} | {"0050": any_["0050"]}), ms)
    allr = np.stack([b, *[r for r in rets.values()]], 1)
    out["overfit"]["all"] = {"lines": allr.shape[1] - 1, "pbo": V.pbo(allr[:, 1:]), "cpcv": V.cpcv(allr, 60)}
    return out | {"_lists": pd.concat(lists, ignore_index=True), "_nav": pd.DataFrame({f"{v}|{h}": D[(v, h)]["nav"]["策略"] for v, h in D} | {"0050": any_["0050"]} | {f"母池等權|{v}|{h}": D[(v, h)]["nav"]["母池等權"] for v, h in D}), "_state": pd.DataFrame({"date": days, "state": [K.STATES[q] if q >= 0 else "歷史不夠" for q in st], "cell": cell, "times_drawn": W.sum(0)})}


OVER = {"HALF": "一半模型、一半 0050", "TREND": "0050 跌破 200 日均線時，個股換成現金", "DOWN": "0050 近 60 日跌超過 5% 時，個股減半留現金", "RELMOM": "模型近 120 日輸 0050 時，改持 0050", "VOL": "把波動壓在每年 18% 以內（不放大）"}


def overlay(nav: pd.DataFrame, mkt: pd.Series, slip: float = .0035) -> dict:
    """組合層的五條規則（參數用教科書的常見值，沒有調過），套在 24 條真實淨值上：當天收盤判斷、隔天生效，每次換手付單邊 0.35%。
    看的是「幾條線變好」，不是哪一條最好——只挑最好的那條等於又調了一次參數。"""
    b = nav["0050"].pct_change().fillna(0.0)
    m = mkt.reindex(mkt.index.union(nav.index)).ffill()
    up200 = (m >= m.rolling(200).mean()).reindex(nav.index)
    dn60 = (m / m.shift(60) - 1 < -.05).reindex(nav.index)
    lines = [c for c in nav.columns if "|" in c and not c.startswith("母池")]
    out: dict = {k: [] for k in OVER}
    yr = len(nav) / 243
    st = lambda r: (float(np.log1p(r).sum() / yr), float(((1 + r).cumprod() / (1 + r).cumprod().cummax() - 1).min()))          # noqa: E731
    for c in lines:
        r = nav[c].pct_change().fillna(0.0)
        rel = (nav[c] / nav[c].shift(120) >= nav["0050"] / nav["0050"].shift(120)) | nav[c].shift(120).isna()
        v = r.rolling(20).std() * np.sqrt(243)
        w = {"HALF": (pd.Series(.5, nav.index), "b"), "TREND": (up200.astype(float), "c"), "DOWN": (1 - .5 * dn60.astype(float), "c"), "RELMOM": (rel.astype(float), "b"), "VOL": ((.18 / v).clip(upper=1.0).fillna(1.0).round(1), "c")}
        g0, d0 = st(r)
        for k, (x, to) in w.items():
            x = x.shift(1).fillna(1.0 if k != "HALF" else .5)
            y = x * r + (1 - x) * (b if to == "b" else 0.0) - x.diff().abs().fillna(0.0) * slip * (2 if to == "b" else 1)
            g, d = st(y)
            by = {str(t): float(np.log1p(y[y.index.year == t]).sum() - np.log1p(r[r.index.year == t]).sum()) for t in sorted(set(nav.index.year))}
            out[k].append({"line": c, "g": g, "g0": g0, "mdd": d, "mdd0": d0, "invested": float(x.mean()), "by": by})
    s = {}
    for k, z in out.items():
        dg, dd = np.array([x["g"] - x["g0"] for x in z]), np.array([x["mdd"] - x["mdd0"] for x in z])
        s[k] = {"name": OVER[k], "lines": len(z), "better_growth": int((dg > 0).sum()), "better_mdd": int((dd > 0).sum()), "dg": float(np.median(dg)), "dmdd": float(np.median(dd)), "invested": float(np.mean([x["invested"] for x in z])),
                "years": {t: {"median": float(np.median([x["by"][t] for x in z])), "better": int(sum(x["by"][t] > 0 for x in z))} for t in z[0]["by"]}}
    return s


def b0_report(folder: Path) -> dict:
    """現行模型 B0 在最近一份真實驗效報告（2026-12-24）裡的成績：各段期間對 0050，以及逐日的滾動半年超額（依年份彙整）。"""
    c = Path(folder) / "csv"
    t = pd.read_csv(c / "策略vs基準.csv", encoding="utf-8-sig")
    rows = []
    for _, r in t.iterrows():
        rows.append({"name": r["策略"], **{f"{p}_{k}": float(r[f"{p}_{q}"]) for p in ("3m", "1y", "3y", "all") for k, q in (("ret", "策略"), ("b", "基準"), ("mdd", "策略回撤"), ("mdd_b", "基準回撤"))}})
    s = pd.read_csv(c / "滾動超額.csv", encoding="utf-8-sig", parse_dates=["日期"]).set_index("日期")["滾動半年超額"]
    y = {str(k): {"days": int(len(g)), "ahead": float((g > 0).mean()), "median": float(g.median())} for k, g in s.groupby(s.index.year)}
    return {"asof": str(s.index[-1].date()), "rows": rows, "rolling": y, "curve": {"d": [str(d.date()) for d in s.index[::5]], "v": [round(float(v), 4) for v in s.to_numpy()[::5]]}}


def write(o: dict, b0: dict | None, folder: Path) -> list[str]:
    """歷史選股明細、各模型費後績效、每日淨值、抽日表；總結另外寫一份給 App 讀。"""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    kw = {"index": False, "encoding": "utf-8-sig"}
    li = o.pop("_lists").rename(columns={"version": "版本", "h": "期間", "date": "名單日", "stage": "市場階段", "exposure": "個股水位", "n_picks": "選幾檔", "n_filled": "買到幾檔", "turnover": "換手", "cost": "成本", "ret": "費後報酬", "bench": "同期 0050", "excess": "費後超額", "picks": "股票代號"})
    li.round(6).to_csv(folder / "歷史選股明細.csv", **kw)
    n = o.pop("_nav").round(6)
    n.index.name = "日期"
    n.reset_index().to_csv(folder / "每日淨值.csv", **kw)
    o.pop("_state").to_csv(folder / "分層抽日表.csv", **kw)
    rows, hz = [], []
    for h, z in o["h"].items():
        for v, m in z.items():
            a, q = m["account"], m["by"][str(H0[h])]
            rows.append({"版本": v, "期間": h, "母池": m["pool"], "模型": m["desc"], "年化": a["cagr"], "0050 年化": a["cagr_0050"], "同母池等權年化": a["cagr_ew"], "最大回撤": a["mdd"], "0050 最大回撤": a["mdd_0050"], "2022 起年化": a["since2022"]["cagr"], "2022 起 0050": a["since2022"]["cagr_0050"], "2024 起年化": a["since2024"]["cagr"], "2024 起 0050": a["since2024"]["cagr_0050"],
                         "任一天進場贏 0050 的比例": q["beat"], "平均超額": q["vs_b"]["mean"], "超額 90% 下限": q["vs_b"]["lo"], "超額中位數": q["vs_b"]["median"], "贏同母池等權": q["vs_ew"]["mean"], "不重疊份數": q["spaced"]["n"], "5000 次抽日贏的比例": q["draw"]["positive"], "六種市場等重贏的比例": q["draw_eq"]["positive"], "扣掉試很多次的 p": m["p_adj"],
                         "名單數": m["lists"]["n"], "名單勝率": m["lists"]["beat"], "年化超額（名單）": m["lists"]["ex_yr"], "去掉最好 5 份": m["lists"]["ex_yr_no5"], "去掉最好 10 份": m["lists"]["ex_yr_no10"], "成本 1.5 倍": m["lists"]["ex_yr_cost15"], "成本 2 倍": m["lists"]["ex_yr_cost2"], "成交率": m["lists"]["fill"]})
            for H, q in m["by"].items():
                hz.append({"版本": v, "期間": h, "持有交易日": int(H), "起點數": q["n"], "正報酬比例": q["win"], "贏 0050 比例": q["beat"], "平均報酬": q["mean"], "平均超額": q["vs_b"]["mean"], "90% 下限": q["vs_b"]["lo"], "90% 上限": q["vs_b"]["hi"], "超額中位數": q["vs_b"]["median"], "贏同母池等權": q["vs_ew"]["mean"], "不重疊份數": q["spaced"]["n"], "抽日贏的比例": q["draw"]["positive"], "六種市場等重": q["draw_eq"]["positive"]})
    pd.DataFrame(rows).round(6).to_csv(folder / "各模型費後績效比較.csv", **kw)
    pd.DataFrame(hz).round(6).to_csv(folder / "各持有天數.csv", **kw)
    s = [{"版本": v, "期間": h, "市場": k, **q} for h, z in o["h"].items() for v, m in z.items() for k, q in m["state"].items()]
    pd.DataFrame(s).round(6).to_csv(folder / "六種市場.csv", **kw)
    s = [{"版本": v, "期間": h, "年": k, "報酬": q["ret"], "0050": q["b"], "同母池等權": q["ew"]} for h, z in o["h"].items() for v, m in z.items() for k, q in m["year"].items()]
    pd.DataFrame(s).round(6).to_csv(folder / "逐年.csv", **kw)
    s = [{"版本": v, "期間": h, "事件": k, **q} for h, z in o["h"].items() for v, m in z.items() for k, q in m["event"].items()]
    pd.DataFrame(s).round(6).to_csv(folder / "重大事件.csv", **kw)
    pd.DataFrame([{"規則": z["name"], "24 條線幾條報酬變好": z["better_growth"], "幾條回撤變小": z["better_mdd"], "年化對數報酬變化（中位數）": z["dg"], "最大回撤變化（中位數）": z["dmdd"], "平均個股水位": z["invested"], **{f"{y} 年變化": q["median"] for y, q in z["years"].items()}} for z in o["overlay"].values()]).round(6).to_csv(folder / "組合層規則.csv", **kw)
    s = [{"期間": h, **r} for h, z in o["walk"].items() for r in z["rows"]]
    pd.DataFrame(s).round(6).to_csv(folder / "年初選冠軍下一年如何.csv", **kw)
    if b0:
        o["b0"] = b0
        pd.DataFrame(b0["rows"]).round(6).to_csv(folder / "現行模型_1224報告.csv", **kw)
    (folder / "summary.json").write_text(json.dumps(o, ensure_ascii=False), encoding="utf-8")
    return sorted(p.name for p in folder.iterdir())


def app_json(o: dict, ver: str = "v1.9") -> dict:
    """App 用的精簡版：每一版每一期間的重點，加上最新一版逐日的超額（畫刻度圖）。"""
    nav, st = o["_nav"], o["_state"]
    out = {k: o[k] for k in ("from", "to", "trading_days", "versions", "state_days", "draws", "overlay", "walk", "calendar")} | {"synthetic": False, "h": {}}
    b = nav["0050"].to_numpy(float)
    for h, z in o["h"].items():
        s, H = nav[f"{ver}|{h}"].to_numpy(float), H0[h]
        x = [None if i + H >= len(s) else round(float(s[i + H] / s[i] - b[i + H] / b[i]), 4) for i in range(len(s))]
        out["h"][h] = {"H": H, "ticks": {"d": [str(d.date()) for d in nav.index], "v": x}, "versions": {}}
        for v, m in z.items():
            q = m["by"][str(H)]
            out["h"][h]["versions"][v] = {"pool": m["pool"], "desc": m["desc"], "by": {k: {"a": {t: w["vs_b"].get(t) for t in ("mean", "lo", "hi")}, "b": {"mean": w["vs_ew"].get("mean")}, "beat": w["beat"], "n": w["n"], "spaced": w["spaced"]["n"]} for k, w in m["by"].items()}, "state": m["state"], "year": m["year"], "event": m["event"], "p_adj": m["p_adj"],
                                          "draw": q["draw"]["positive"], "draw_eq": q["draw_eq"]["positive"], "account": {k: m["account"][k] for k in ("cagr", "cagr_0050", "cagr_ew", "mdd", "mdd_0050", "since2022", "since2024")}, "lists": {k: m["lists"][k] for k in ("n", "beat", "ex_yr", "ex_yr_no5", "ex_yr_no10", "ex_yr_cost15", "ex_yr_cost2")}}
        pb, cp = o["overfit"][h]["pbo"], o["overfit"][h]["cpcv"]
        out["h"][h]["overfit"] = {"pbo": pb.get("pbo"), "cpcv": cp.get("excess_q"), "positive": cp.get("positive")}
    return out


def persistence(days, a: np.ndarray, vs: list, b: np.ndarray) -> dict:
    """每年年初選「到目前為止最好的那一版」，看它下一年排第幾、贏不贏 0050。事後挑冠軍有沒有用，這是最直接的檢查。"""
    y = pd.DatetimeIndex(days).year.to_numpy()
    rows = []
    for t in sorted(set(y))[2:]:
        tr, te = y < t, y == t
        g = np.log1p(a[tr]).sum(0)
        j = int(np.argmax(g))
        q = np.expm1(np.log1p(a[te]).sum(0))
        rows.append({"year": int(t), "picked": vs[j], "ret": float(q[j]), "mean": float(q.mean()), "best": vs[int(np.argmax(q))], "best_ret": float(q.max()), "b": float(np.expm1(np.log1p(b[te]).sum())), "rank": int((q > q[j]).sum() + 1), "of": len(vs), "days": int(te.sum())})
    r = pd.DataFrame(rows)
    return {"rows": rows, "beat_0050": int((r["ret"] > r["b"]).sum()), "beat_mean": int((r["ret"] > r["mean"]).sum()), "years": len(r), "mean_rank": float(r["rank"].mean())}
