"""v3.32 內部稽核：隨機進場（D+O 日）回溯驗證、資料與程式檢查。只做驗證與顯示，不改選股模型。

隨機進場驗證（使用者要求「過去三年隨機選時間點 D、持有 O 日，確認短中長期都顯著勝過 0050」）：
* 任何一天 D 進場、持有 O 個交易日：策略報酬 NAV[D+O]/NAV[D]−1 減 0050 同期報酬 ＝ 超額。
* 「隨機 n 個時間點」只用來畫分布、算勝率（固定亂數種子，可重現）；顯著性用「所有可能進場日」：
  - Newey–West t（O 日報酬互相重疊 → 自我相關，用 Bartlett 權重、落後 O−1 期修正）；
  - 區塊自助法（每日超額報酬以 max(O, 20) 天為一塊抽樣 2,000 次）→ 單尾 p 值；
  - 多個（模型 × O）同時檢定 → Benjamini–Hochberg 的 q 值（控制錯誤發現率）。
* 預先寫好的判斷（docs/v3.32_audit.md）：平均超額 > 0、勝率 ≥ 55%、NW t ≥ 1.96、自助法 p ≤ 0.05、q ≤ 0.10 → 「顯著勝出」；
  平均超額 > 0 但沒全過 →「勝出但不顯著」；平均超額 ≤ 0 →「落後」。
* 誠實限制：台股模型的設計（因子、母池、參數）用了 2019～2025 的資料，過去三年大部分在「開發期」→ 只有最近 12 個月歷史留出與上線後的前瞻紀錄是真的樣本外；
  另外分開列出。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import sessions as SS

OS = (5, 20, 60, 120, 250)
O_ZH = {5: "1 週", 20: "1 個月", 60: "1 季", 120: "半年", 250: "1 年"}
RULE = {"win": 0.55, "t": 1.96, "p": 0.05, "q": 0.10}


def _clean(nav: pd.Series, bench: pd.Series) -> tuple[pd.Series, pd.Series]:
    s = pd.Series(nav, dtype=float).dropna()
    b = pd.Series(bench, dtype=float).reindex(s.index).ffill()
    ok = (s > 0) & (b > 0)
    return s[ok], b[ok]


def window_excess(nav: pd.Series, bench: pd.Series, O: int, since=None) -> pd.Series:
    """每個進場日 D（since 之後、D+O 有資料）：策略 O 日報酬 − 0050 O 日報酬。index＝進場日。"""
    s, b = _clean(nav, bench)
    if len(s) <= O:
        return pd.Series(dtype=float)
    rs = s.shift(-O) / s - 1
    rb = b.shift(-O) / b - 1
    ex = (rs - rb).dropna()
    if since is not None:
        ex = ex[ex.index >= pd.Timestamp(since)]
    return ex


def nw_t(x: np.ndarray, lag: int) -> float:
    """Newey–West（Bartlett）t：平均值 ÷ 長期標準誤；lag＝重疊的期數。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 10:
        return np.nan
    m = x.mean()
    e = x - m
    lag = int(min(max(lag, 0), n - 1))
    lrv = float(e @ e) / n
    for k in range(1, lag + 1):
        w = 1 - k / (lag + 1)
        lrv += 2 * w * float(e[k:] @ e[:-k]) / n
    if lrv <= 0:
        return np.nan
    return float(m / np.sqrt(lrv / n))


def block_boot_p(daily_ex: np.ndarray, O: int, n_boot: int = 2000, block: int | None = None, seed: int = 0) -> float:
    """每日超額（對數）區塊自助法：抽出的平均 × O ≤ 0 的比例＝單尾 p（「其實沒有超額」的機率）。"""
    d = np.asarray(daily_ex, float)
    d = d[np.isfinite(d)]
    T = len(d)
    if T < 40:
        return np.nan
    L = int(block or max(O, 20))
    L = min(L, max(T // 3, 1))
    rng = np.random.default_rng(seed)
    nb = int(np.ceil(T / L))
    starts = rng.integers(0, T, size=(n_boot, nb))
    idx = (starts[:, :, None] + np.arange(L)[None, None, :]) % T
    means = d[idx.reshape(n_boot, -1)[:, :T]].mean(axis=1)
    return float((means <= 0).mean())


def window_test(nav: pd.Series, bench: pd.Series, O: int, years: float = 3.0, end=None, n_random: int = 200,
                seed: int = 7, n_boot: int = 2000) -> dict:
    """隨機進場（D+O）檢驗一格。"""
    s, b = _clean(nav, bench)
    if not len(s):
        return {"n": 0}
    end = pd.Timestamp(end) if end is not None else s.index[-1]
    s, b = s[s.index <= end], b[b.index <= end]
    since = end - pd.DateOffset(years=years)
    ex = window_excess(s, b, O, since)
    if len(ex) < max(20, O // 2):
        return {"n": int(len(ex)), "O": O}
    rng = np.random.default_rng(seed + O)
    pick = np.sort(rng.choice(len(ex), size=min(n_random, len(ex)), replace=False))
    smp = ex.iloc[pick]
    seg = s[s.index >= since]
    bseg = b.reindex(seg.index)
    dly = (np.log(seg / seg.shift(1)) - np.log(bseg / bseg.shift(1))).dropna().to_numpy()
    out = {"O": O, "n": int(len(ex)), "n_random": int(len(smp)), "mean": float(ex.mean()), "median": float(ex.median()),
           "win": float((ex > 0).mean()), "p05": float(ex.quantile(0.05)), "p95": float(ex.quantile(0.95)),
           "rand_mean": float(smp.mean()), "rand_win": float((smp > 0).mean()), "t": nw_t(ex.to_numpy(), O - 1),
           "p_boot": block_boot_p(dly, O, n_boot=n_boot, seed=seed), "since": str(since.date()), "end": str(end.date()),
           "sample": [float(x) for x in smp.to_numpy()], "sample_dates": [str(d.date()) for d in smp.index],
           "ann": float((1 + ex.mean()) ** (252 / O) - 1) if ex.mean() > -1 else np.nan}
    return out


def bh_q(p: list) -> list:
    """Benjamini–Hochberg q 值（NaN 不參與）。"""
    p = np.asarray(p, float)
    q = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if not m:
        return q.tolist()
    pv = p[ok]
    order = np.argsort(pv)
    ranked = pv[order] * m / (np.arange(m) + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    qq = np.empty(m)
    qq[order] = np.clip(ranked, 0, 1)
    q[np.where(ok)[0]] = qq
    return q.tolist()


def verdict(c: dict) -> tuple[str, str]:
    """(代碼, 中文)：sig＝顯著勝出、pos＝勝出但不顯著、neg＝落後、na＝資料不足。"""
    if not c or not c.get("n") or not np.isfinite(c.get("mean", np.nan)):
        return "na", "資料不足"
    if c["mean"] <= 0:
        return "neg", "落後"
    ok = (c.get("win", 0) >= RULE["win"] and np.isfinite(c.get("t", np.nan)) and c["t"] >= RULE["t"]
          and np.isfinite(c.get("p_boot", np.nan)) and c["p_boot"] <= RULE["p"]
          and (not np.isfinite(c.get("q", np.nan)) or c["q"] <= RULE["q"]))
    return ("sig", "顯著勝出") if ok else ("pos", "勝出但不顯著")


def matrix(series: dict, Os=OS, years: float = 3.0, end=None, n_boot: int = 2000) -> pd.DataFrame:
    """series＝{名稱: (策略 NAV, 基準 NAV, 基準名稱, 類別)} → 每個（名稱 × O）一列，含 BH q 值與判斷。"""
    rows = []
    for name, (nav, bench, bname, kind) in series.items():
        for O in Os:
            c = window_test(nav, bench, O, years=years, end=end, n_boot=n_boot)
            rows.append({"name": name, "kind": kind, "bench": bname, **c, "O": O})
    df = pd.DataFrame(rows)
    if not len(df):
        return df
    df["q"] = bh_q(df["p_boot"].tolist()) if "p_boot" in df else np.nan
    v = [verdict(r) for r in df.to_dict("records")]
    df["code"], df["verdict"] = [a for a, _ in v], [b for _, b in v]
    return df


def summary(df: pd.DataFrame) -> dict:
    """每個名稱：幾格顯著勝出／勝出／落後。"""
    out = {}
    for name, g in df.groupby("name", sort=False):
        out[name] = {"sig": int((g["code"] == "sig").sum()), "pos": int((g["code"] == "pos").sum()), "neg": int((g["code"] == "neg").sum()),
                     "na": int((g["code"] == "na").sum()), "cells": int(len(g)), "kind": g["kind"].iloc[0], "bench": g["bench"].iloc[0]}
    return out


# ---------------------------------------------------------------------------------------------- 資料與程式檢查
HALTS = (("2025-06-11", "2025-06-17", "一拆四停止交易"),)              # 0050 受益憑證分割，停止交易期間沒有報酬是正常的


HZ_ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def zero_runs(r, days, n: int = 3) -> list[dict]:
    """連續 n 天以上報酬剛好是 0 的每一段；已知的停止交易另外標明。"""
    r, out, i = np.asarray(r, float), [], 0
    while i < len(r):
        j = i
        while j < len(r) and r[j] == 0:
            j += 1
        if j - i >= n:
            a, b = str(days[i].date()), str(days[j - 1].date())
            out.append({"from": a, "to": b, "n": j - i, "known": next((w for s, e, w in HALTS if a <= e and b >= s), "")})
        i = max(j, i + 1)
    return out


def used_coverage(B, res: dict | None, n: int = 20) -> list[tuple]:
    """[(期間, 因子, 母池覆蓋率)]：正式模型每一個有權重的因子，在最近 n 個換股日的模型母池裡有值的比例。"""
    if not (res or {}).get("horizons"):
        return []
    rules, F, out = list(B.meta.get("rules") or []), list(B.factors), []
    for h, hb in res["horizons"].items():
        cp, w = hb.get("chosen_pool") or {}, (hb.get("latest") or {}).get("weights") or {}
        if cp.get("rule") not in rules or "U" not in B.a:
            continue
        rk = np.asarray(B.a["RANKS"][rules.index(cp["rule"])][-n:])
        m = (rk >= 1) & (rk <= int(cp.get("size") or 0))
        for f, x in w.items():
            if f in F and abs(float(x)) > 1e-9 and m.any():
                out.append((HZ_ZH.get(h, h), f, float((np.asarray(B.a["U"][-n:, :, F.index(f)]) > 0)[m].mean())))
    return out


def data_checks(B, res: dict | None = None, today=None) -> list[dict]:
    """研究資料包的健康檢查：基準（0050 含息）、異常報酬、資料新舊、可交易檔數、因子覆蓋、訊號日、美股對齊。
    status：ok／warn／fail。"""
    out = []

    def add(item, status, detail, why=""):
        out.append({"item": item, "status": status, "detail": detail, "why": why})
    days = pd.DatetimeIndex(B.days)
    bench = np.asarray(B.a.get("BENCH", np.zeros(len(days))), float)
    big = int((np.abs(bench) > 0.105).sum())
    add("基準 0050 單日報酬都在漲跌幅限制內", "ok" if big == 0 else "fail", f"超過 ±10.5% 的天數 {big}",
        "0050 一天最多漲跌 10%；超過＝分割、除息或資料錯誤沒有處理好，會讓模型看起來比較好或比較差")
    zero = float((bench == 0).mean()) if len(bench) else 1.0
    run, odd = zero_runs(bench, days), 0
    if "Q_TAIEX" in B.a and B.meta.get("q_days"):
        t_ = pd.Series(np.asarray(B.a["Q_TAIEX"], float), index=pd.DatetimeIndex(B.meta["q_days"])).pct_change().reindex(days)
        odd = int(((bench == 0) & (t_.abs().to_numpy() >= 0.01)).sum())
    bad = [r for r in run if not r["known"]]                             # v3.52.0：0050 一跳是 0.05 元，平盤收盤本來就常有；要看的是連續好幾天、或大盤動了它卻沒動
    add("基準 0050 每天都有報酬", "ok" if zero < 0.08 and not bad and odd <= 2 else "warn",
        f"平盤的日子占 {zero:.1%}（一跳 0.05 元，屬正常）；連續 3 天以上沒有變動 " + (f"{len(bad)} 段：" + "、".join(f"{r['from']}～{r['to']}" for r in bad[:3]) if bad else "0 段")
        + ("；" + "、".join(f"{r['from']}～{r['to']} {r['known']}" for r in run if r["known"]) if any(r["known"] for r in run) else "") + f"；大盤漲跌超過 1% 而 0050 平盤 {odd} 天", "連續沒有變動，或大盤大動而 0050 沒動，才代表缺資料")
    if "Q_TAIEX" in B.a and B.meta.get("q_days"):
        tx = pd.Series(np.asarray(B.a["Q_TAIEX"], float), index=pd.DatetimeIndex(B.meta["q_days"])).pct_change()
        bb = pd.Series(bench, index=days).reindex(tx.index)
        ok = tx.notna() & bb.notna() & (bb != 0)
        c = float(np.corrcoef(tx[ok], bb[ok])[0, 1]) if ok.sum() > 60 else np.nan
        add("0050 與加權指數同步（相關 ≥ 0.9）", "ok" if np.isfinite(c) and c >= 0.9 else ("warn" if np.isfinite(c) else "warn"),
            f"日報酬相關 {c:.3f}" if np.isfinite(c) else "沒有足夠的加權指數資料", "相關太低＝基準或指數資料錯位")
    q = (B.meta.get("data_quality") or {})
    if "bench_bad_days" in q:
        nb = int(q.get("bench_bad_days") or 0)
        add("基準 0050 原始資料沒有不可能的單日漲跌（v3.32 防護）", "ok" if nb == 0 else "warn",
            "沒有" if nb == 0 else f"{nb} 天超過 ±10.5%，已當作 0 報酬：{'、'.join(q.get('bench_bad_dates') or [])}",
            "有的話代表那天的分割或除息參考價沒有抓到，已自動防護，但要查資料源")
    sus = int(q.get("suspicious_returns", 0) or 0)
    add("個股異常報酬（超過漲跌幅且非除權息）已排除", "ok" if sus < 500 else "warn", f"已排除 {sus} 筆（當作 0 報酬）",
        "這些多半是資料源錯誤；數量突然變多要檢查資料源")
    xd = int(q.get("x_days_using_prev_close", 0) or 0)
    add("標 X 但沒有除權息紀錄的日子用前一日收盤當參考價", "ok", f"{xd} 筆", "證交所在創新板、全額交割等日子也會標 X")
    if today is not None:
        lag = SS.opens_between(days[-1], today)                        # v3.50.0 用交易日曆，不把國定假日算成落後
        add("研究資料是最新的（≤ 2 個交易日）", "ok" if lag <= 2 else ("warn" if lag <= 5 else "fail"), f"最新資料日 {days[-1].date()}，落後 {lag} 個交易日")
    if "OK" in B.a:
        n_ok = np.asarray(B.a["OK"]).sum(axis=1)
        recent = n_ok[-250:] if len(n_ok) > 250 else n_ok
        med = float(np.median(recent)) if len(recent) else 0
        low = int((recent < 0.5 * med).sum()) if med else 0
        add("每天可交易檔數穩定（沒有大量缺資料的日子）", "ok" if low <= 3 else "warn", f"近一年中位數 {med:.0f} 檔；不到一半的日子 {low} 天",
            "某天可交易檔數突然掉一半＝那天行情沒抓完整")
    cov = B.meta.get("coverage") or {}
    inactive = set(((B.meta.get("config") or {}).get("research") or {}).get("inactive_factors") or [])
    low = [f for f, v in cov.items() if v < 0.5 and f not in inactive]
    own = used_coverage(B, res)
    if own:                                                               # v3.52.0 有研究結果：只看正式模型真的有權重的因子、在模型母池裡的覆蓋率（沒有權重的再低也不影響名單）
        thin = [q for q in own if q[2] < 0.5]
        lo_ = min(own, key=lambda q: q[2])
        idle = [f for f in low if f not in {q[1] for q in own}]
        add("使用中的因子覆蓋率 ≥ 50%", "ok" if not thin else "warn", ("、".join(f"{h} {f} {v:.0%}" for h, f, v in thin[:6]) if thin else f"{len({q[1] for q in own})} 個有權重的因子在母池裡全部 ≥ 50%，最低 {lo_[1]} {lo_[2]:.0%}")
            + (f"；沒有權重、全市場覆蓋較低的 {len(idle)} 個不影響名單" if idle else ""), "覆蓋率低的因子在排名時被當成中性")
    else:
        add("使用中的因子覆蓋率 ≥ 50%", "ok" if not low else "warn", ("、".join(low[:6]) + (" 等" if len(low) > 6 else "")) if low else "全部 ≥ 50%",
            "覆蓋率低的因子在排名時被當成中性")
    sp = np.asarray(B.sig_pos)
    mono = bool(len(sp) and np.all(np.diff(sp) > 0) and sp[-1] < len(days))
    add("訊號日遞增且在交易日範圍內", "ok" if mono else "fail", f"訊號 {len(sp)} 個，最後 {B.sig_dates[-1].date() if len(sp) else '–'}")
    wk = list(B.meta.get("world_keys") or [])
    add("美股資料對齊到台股 T 日開盤前（不偷看）", "ok" if wk else "warn",
        f"{len(wk)} 個國際指標；美股用 T−1 日以前的收盤（panel.align_world）" if wk else "沒有國際資料")
    if res:
        hz = (res.get("horizons") or {})
        for h, hb in hz.items():
            nav = hb.get("nav")
            if isinstance(nav, pd.DataFrame) and "策略" in nav and "0050" in nav:
                bad = int((nav["策略"].pct_change().abs() > 0.2).sum())
                add(f"回測淨值沒有異常跳動（{hb.get('label', h)}）", "ok" if bad == 0 else "warn", f"單日 ±20% 以上 {bad} 天")
    return out


CODE_CHECKS = [   # 程式邏輯稽核（自動測試，tests/test_engine.py、tests/test_v332.py；每次修改都會跑）
    ("不偷看未來：截斷資料重建研究資料包，截斷日以前的因子排名、母池、階段、市場狀態、遠期報酬完全相同", "test_v332::test_bundle_truncation_no_lookahead"),
    ("不偷看未來：任一天之後的資料亂改，那天以前的所有因子值不變（含月營收公布日）", "test_engine::test_no_lookahead_in_factors"),
    ("成交時點：收盤決定、隔天開盤買、持有 H 天後開盤賣（開盤到開盤）", "test_engine::test_forward_returns_open_to_open"),
    ("含息報酬：除息日用官方參考價（股利再投入）、分割用漲跌價差（不會變成大跌）", "test_engine::test_panel_total_return_on_exdividend_and_split"),
    ("走勢前進法：每次重新估權重只用已經「到期」的遠期報酬", "test_v332::test_train_rows_only_matured、test_engine::test_walk_forward_uses_only_matured_labels"),
    ("同業比較只用當天已上市的公司（v3.32 修正前視）", "test_v332::test_peer_rel_uses_listed_only"),
    ("基準 0050 單日超過 ±10.5% 視為資料錯誤（v3.32 新增防護）", "test_v332::test_bench_guard"),
    ("漲停開盤買不到、跌停開盤賣不掉（延到下一個能賣的開盤）", "test_engine::test_backtest_overlapping_slots_and_limit_up_no_fill、test_v314::test_sell_block_toy"),
    ("交易成本：手續費 6 折、證交稅 0.3%、滑價單邊 0.1%；只對實際換手收", "test_engine::test_backtest_matches_buy_and_hold_when_always_same_stock、test_v323::test_drift_returns_and_costs"),
]
