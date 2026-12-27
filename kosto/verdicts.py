"""v3.49.8 停用、試行與升級的規則（RC15 第 15 頁、3.49.8 規格第三節第 4、5 題）：全部先寫死，到檢查日才判，不每天反覆試到通過。

· deflated()   折減夏普：扣掉「試過很多版本，最好的一個本來就會好看」。
· pbo()        過度擬合機率（CSCV）：把日期切成 16 塊，樣本內最好的版本，到樣本外落在後半的比例。
· kill()       四條停用線：資料或帳務污染（立即）、費後超額、排序能力、執行成本。前三條以外的情況只會延長觀察。
· pilot_cap()  v3.49.8～v3.50.0 的試行上限（後驗機率 80% 就給 10%）。v3.51.0 起封存：正式流程不再呼叫，改由 kosto.capgate 決定；
               留著是為了讓舊的模擬與舊測試照樣能重算（docs/v3.51.0_protocol.md 第 1c 節）。
"""
from __future__ import annotations

import itertools
import math

import numpy as np

from .governance import TRADING_DAYS, _cdf, ic_alarm, z_of

EULER = 0.5772156649015329
CHECK_EVERY = {"mid": 12, "short": 52, "long": 4}                  # 每累積這麼多份「不重疊、已到期」才檢查一次（約一年）
FLOOR_YR = -0.05                                                    # 年化費後超額低於 −5% 才談停用
PRIOR_IR = 0.5                                                      # 先驗：年化資訊比率 0 ± 0.5
STAGES = ((0.0, "還沒有證據：因模型新增的部位為 0，只做紙上封存"), (0.05, "只為了收集真實成交成本的小額試行"), (0.10, "試行"), (0.25, "擴大試行"), (0.40, "通過確認池"))


# ---------------------------------------------------------------- 多重試驗
def deflated(r, n_trials: int, sr_std: float | None = None) -> dict:
    """r：每日費後超額（對數）。n_trials：試過幾個版本。sr_std：各版本日夏普的標準差（不給＝用 1/√T，等於假設所有版本都沒有用）。"""
    r = np.asarray(r, float)
    r = r[np.isfinite(r)]
    T = len(r)
    if T < 60 or r.std(ddof=1) <= 0:
        return {"T": T, "dsr": None}
    sr = float(r.mean() / r.std(ddof=1))
    z = (r - r.mean()) / r.std(ddof=0)
    g3, g4 = float((z ** 3).mean()), float((z ** 4).mean())
    sd = float(sr_std) if sr_std else 1 / math.sqrt(T)
    n = max(int(n_trials), 1)
    sr0 = 0.0 if n == 1 else sd * ((1 - EULER) * z_of(1 - 1 / n) + EULER * z_of(1 - 1 / (n * math.e)))
    v = 1 - g3 * sr + (g4 - 1) / 4 * sr ** 2
    yr = math.sqrt(TRADING_DAYS)
    return {"T": T, "ir": sr * yr, "hurdle_ir": sr0 * yr, "dsr": _cdf((sr - sr0) * math.sqrt(T - 1) / math.sqrt(max(v, 1e-9))), "skew": g3, "kurt": g4, "n_trials": n}


def pbo(M, blocks: int = 16) -> dict:
    """M：日 × 版本 的每日費後超額。CSCV（Bailey 等 2017）：所有「一半當樣本內、一半當樣本外」的切法。"""
    M = np.asarray(M, float)
    M = M[np.isfinite(M).all(axis=1)]
    T, N = M.shape if M.ndim == 2 else (0, 0)
    if N < 3 or T < blocks * 10:
        return {"n": int(N), "T": int(T), "pbo": None}
    ix = np.array_split(np.arange(T), blocks)
    s1, s2, c = (np.array([f(M[i]) for i in ix]) for f in (lambda x: x.sum(0), lambda x: (x ** 2).sum(0), lambda x: np.full(N, len(x), float)))
    tot = (s1.sum(0), s2.sum(0), c.sum(0))

    def sr(a, b, n):
        m = a / n
        return m / np.sqrt(np.maximum(b / n - m ** 2, 1e-18))
    lam, deg = [], []
    for cb in itertools.combinations(range(blocks), blocks // 2):
        k = list(cb)
        a, b, n = s1[k].sum(0), s2[k].sum(0), c[k].sum(0)
        i, o = sr(a, b, n), sr(tot[0] - a, tot[1] - b, tot[2] - n)
        j = int(np.argmax(i))
        w = (float((o < o[j]).sum()) + 0.5 * float((o == o[j]).sum() - 1) + 1) / (N + 1)
        lam.append(math.log(w / (1 - w)))
        deg.append((i[j], o[j]))
    lam, deg = np.array(lam), np.array(deg)
    return {"n": int(N), "T": int(T), "splits": len(lam), "pbo": float((lam <= 0).mean()), "is_best_ir": float(deg[:, 0].mean() * math.sqrt(TRADING_DAYS)), "oos_of_best_ir": float(deg[:, 1].mean() * math.sqrt(TRADING_DAYS)),
            "loss_prob": float((deg[:, 1] < 0).mean())}


# ---------------------------------------------------------------- 停用
def t_ratio(v: float, z: float = 1.6449) -> float:
    """t 分配臨界值 ÷ 常態臨界值（Cornish–Fisher 展開；自由度小於 1 以 1 計）。"""
    v = max(float(v), 1.0)
    return (z + (z ** 3 + z) / (4 * v) + (5 * z ** 5 + 16 * z ** 3 + 3 * z) / (96 * v ** 2)) / z


def _ci(x: np.ndarray, z: float = 1.6449) -> tuple[float, float]:
    """不重疊樣本的 90% 區間；份數少，用 t 分配的近似（Cornish–Fisher 展開），比常態寬。"""
    n = len(x)
    se = x.std(ddof=1) / math.sqrt(n)
    t = t_ratio(n - 1, z) * z
    return float(x.mean() - t * se), float(x.mean() + t * se)


def kill(h: str, net, days: int, half_ok: bool = True, monthly_ic=None, fills: dict | None = None, dirty: list | None = None, floor_hit: bool = False) -> dict:
    """net：不重疊、已到期、可比名單的費後超額（依時間排序）。days：持有天數。fills＝{n, slip_real, slip_assumed, net}。dirty：未解的資料污染或帳差。
    回傳 {state: 停用／退回基準／延長觀察／還沒到檢查點, why, lines}。"""
    x = np.asarray([v for v in (net if net is not None else []) if v == v], float)
    need = CHECK_EVERY[h]
    per_yr = TRADING_DAYS / days
    lines = []
    if dirty:
        return {"state": "停用", "why": "資料污染或帳差未解：" + "、".join(dirty), "lines": [{"rule": "污染", "hit": True, "text": "立即停用受影響的輸出，修好並重算之前不恢復"}]}
    if floor_hit:
        return {"state": "停用", "why": "帳戶已觸及終身風險底線", "lines": [{"rule": "風險底線", "hit": True, "text": "由帳戶風控直接停用"}]}
    n_chk = len(x) // need
    perf = False
    if n_chk:
        first = 0
        for c in range(1, n_chk + 1):                                      # 每個檢查點各判一次；停過就一直是停（v3.49.9），不會因為下一次數字好轉就自己恢復，要重新登錄成新版本才重來
            y = x[: c * need]                                              # 只看到那個檢查點為止，之後的不提前偷看
            lo, hi = _ci(y)
            a, b = y[: len(y) // 2], y[len(y) // 2:]
            both = a.mean() < 0 and b.mean() < 0
            if not first and hi < 0 and y.mean() * per_yr < FLOOR_YR and both:
                first = c
        perf = first > 0
        lines.append({"rule": "費後超額", "hit": perf, "text": f"第 {n_chk} 次檢查（{len(y)} 份不重疊）：年化 {y.mean() * per_yr:+.1%}，90% 區間 {lo * per_yr:+.1%}～{hi * per_yr:+.1%}，前後兩半{'都為負' if both else '不一致'}"
                      + (f"；第 {first} 次檢查已停用，不自動恢復" if first and first < n_chk else "")})
    else:
        lines.append({"rule": "費後超額", "hit": False, "text": f"不重疊 {len(x)}／{need} 份，還沒到檢查點"})
    al = ic_alarm(monthly_ic)
    lines.append({"rule": "排序能力", "hit": al["on"], "text": f"最近 {al['n']} 個不重疊月有 {al['neg']} 個月 IC 為負（12 個月裡 10 個才算）" if al["n"] >= 12 else f"不重疊月 {al['n']}／12，還不能判"})
    f = fills or {}
    ero = int(f.get("n") or 0) >= 60 and f.get("slip_real") is not None and f["slip_real"] > 2 * f["slip_assumed"] and (f.get("net") or 0) <= 0
    lines.append({"rule": "執行成本", "hit": bool(ero), "text": f"真實成交 {int(f.get('n') or 0)}／60 筆" + (f"，滑價 {f['slip_real']:.2%}（假設 {f['slip_assumed']:.2%}）" if f.get("slip_real") is not None else "")})
    if perf or ero:
        return {"state": "退回基準", "why": "、".join(q["rule"] for q in lines if q["hit"]) + " 觸及停用線：新資金回到 0050，模型留在影子帳", "lines": lines}
    if al["on"]:
        return {"state": "人工檢視", "why": "排序能力警戒：停止加碼，查資料與因子，不自動改權重", "lines": lines}
    return {"state": "延長觀察" if n_chk else "還沒到檢查點", "why": "區間跨過 0 或樣本不足，不能下結論；照原規則繼續封存", "lines": lines}


# ---------------------------------------------------------------- 試行上限
def posterior(net, days: int) -> dict:
    """費後超額的後驗：先驗年化資訊比率 0 ± 0.5。份數少時自然往 0 收縮。"""
    x = np.asarray([v for v in (net if net is not None else []) if v == v], float)
    n = len(x)
    if n < 2 or x.std(ddof=1) <= 0:
        return {"n": n, "p_positive": 0.5, "mean_yr": 0.0}
    sd = float(x.std(ddof=1))
    per = TRADING_DAYS / days
    tau2, se2 = (PRIOR_IR * sd / math.sqrt(per)) ** 2, sd ** 2 / n
    m = x.mean() * tau2 / (tau2 + se2)
    s = math.sqrt(tau2 * se2 / (tau2 + se2))
    return {"n": n, "p_positive": _cdf(m / s), "mean_yr": float(m * per), "raw_mean_yr": float(x.mean() * per)}


def pilot_cap(net, days: int, h: str = "mid", robust: dict | None = None, confirmed: bool = False, killed: bool = False, pilot_opt_in: bool = False, authorised: float = 1.0, stress_room: float = 1.0, tradable: float = 1.0) -> dict:
    """（封存的舊規則，正式流程不再呼叫；現行規則見 kosto.capgate）衛星部位上限（占總資產）。證據等級：0 → 5%（使用者明確同意、只為收集成本）→ 10% → 25% → 40%。
    只在檢查點重算（v3.49.9）。10%：至少一個檢查點、後驗正值機率 ≥ 80%；25%：至少兩個檢查點、≥ 90%、穩健性六項全過；40%：通過正式確認池。最後和授權額、壓力後餘裕、可成交量取最小值。"""
    need = CHECK_EVERY[h]
    x = [v for v in (net if net is not None else []) if v == v]
    p = {**posterior(x[: len(x) // need * need], days), "seen": len(x)}                                 # v3.49.9 只看到最近一個檢查點；天天看等於一直重抽，沒有用的模型三年內會有 22% 被放行
    ok6 = bool(robust) and all(robust.values()) and len(robust) >= 6
    k = 0
    if not killed:
        k = 1 if pilot_opt_in else 0
        if p["n"] >= need and p["p_positive"] >= .80:
            k = 2
        if p["n"] >= 2 * need and p["p_positive"] >= .90 and ok6:
            k = 3
        if confirmed and ok6:
            k = 4
    base, zh = STAGES[k]
    lim = {"證據等級": base, "授權額": authorised, "壓力後餘裕": stress_room, "可成交量": tradable}
    cap = max(0.0, min(lim.values()))
    return {"cap": cap, "stage": k, "zh": zh if not killed else "已觸及停用線：0", "binding": min(lim, key=lim.get), "limits": lim, "posterior": p, "need": need}


# ---------------------------------------------------------------- 試過幾個版本
def trials(root=None) -> dict:
    """計數來源：config/research_registry.jsonl（現行各線）＋config/history_variants.jsonl（v1.5–v3.34 協議裡算過績效的候選）。
    台股選股的正式 N＝兩者的台股部分；另列 v3.14 自己估的 1,800（含參數網格）當最嚴格的敏感度。"""
    import json
    from pathlib import Path
    root = Path(root or Path(__file__).resolve().parents[1])

    def rows(name):
        p = root / "config" / name
        return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")] if p.is_file() else []
    reg = [x for x in rows("research_registry.jsonl") if x.get("counts_toward_N") and x.get("kind") == "line"]
    his = rows("history_variants.jsonl")
    tw = [x for x in his if x["market"] == "台股" and x["verdict"] != "只報告"]
    return {"lines": len(reg), "history_tw": len(tw), "history_us": sum(x["market"] == "美股" for x in his), "history_mix": sum(x["market"] == "組合" for x in his), "history_all": len(his),
            "n": len(reg) + len(tw), "n_strict": 1800}


def multiplicity(navs: dict, base_nav, bench, n: dict | None = None) -> dict:
    """navs＝{線名: 每日淨值}。用同一段日期算每日對數超額 → B0 的折減夏普（兩種 N）＋全部線的 CSCV 過度擬合機率。"""
    import pandas as pd
    n = n or trials()
    lr = lambda s: np.log(pd.Series(s).astype(float)).diff()                                              # noqa: E731
    t = pd.DataFrame({"B0": lr(base_nav), **{k: lr(v) for k, v in navs.items()}}).sub(lr(bench), axis=0)
    t = t.loc[:, t.notna().mean() > .95].dropna()
    if "B0" not in t or len(t) < 160:
        return {"error": "日期不足"}
    X = t.to_numpy(float)
    uniq = [j for j in range(X.shape[1]) if not any(np.allclose(X[:, j], X[:, k], atol=1e-12) for k in range(j))]       # 完全相同的線只算一次
    X = X[:, uniq]
    sr = X.mean(0) / np.maximum(X.std(0, ddof=1), 1e-12)
    sd = float(sr.std(ddof=1)) if len(sr) > 2 else None
    b = t["B0"].to_numpy(float)
    use = max(sd or 0.0, 1 / math.sqrt(len(t)))                                                          # v3.49.9：現行各線幾乎都是 B0 的小改版，彼此很像、離散度偏低；至少用「沒有用的策略光靠運氣的離散度」1/√T
    return {"days": len(t), "from": str(t.index[0].date()), "to": str(t.index[-1].date()), "lines": len(uniq), "trials": n, "sr_sd_yr": None if sd is None else sd * math.sqrt(TRADING_DAYS), "sr_sd_used_yr": use * math.sqrt(TRADING_DAYS),
            "b0": deflated(b, n["n"], use), "b0_strict": deflated(b, n["n_strict"], use), "b0_single": deflated(b, 1), "pbo": pbo(X), "rank_b0": int((sr > sr[0]).sum()) + 1,
            "status": "整段都是已看過的歷史資料；只用來估計運氣有多大，不是換模理由"}


# ---------------------------------------------------------------- 對目前狀態下判斷
SIX = ("滑價加倍", "可成交量減半", "晚一天成交", "扣掉最好的五檔", "換成同規模母池", "半年區塊勝率")


def robust_six(res: dict, h: str = "mid") -> dict:
    """六項壓力後是否仍有正的費後超額；缺任何一項就視為沒過（不能用缺資料換到較大的部位）。"""
    ev, hb = res.get("evidence") or {}, (res.get("horizons") or {}).get(h) or {}
    r0 = next((r for r in ((ev.get("simple") or {}).get(h) or {}).get("rows") or [] if str(r["version"]).startswith("B0（")), {})
    rb = r0.get("robust") or {}
    pools = [r.get("excess_log_yr") for r in ((ev.get("pools") or {}).get(h) or {}).get("rows") or []]
    g = (hb.get("validation") or {}).get("gates")
    seg = None
    if g is not None and len(g):
        q = g[g["閘門"].astype(str).str.startswith("半年區塊")]
        seg = bool(q["通過"].iloc[0]) if len(q) else None
    ok = lambda x: x is not None and x == x and x > 0                                                      # noqa: E731
    return {**{k: ok(rb.get(k)) for k in SIX[:3]}, SIX[3]: ok(r0.get("ex_best5")), SIX[4]: bool(pools) and all(ok(x) for x in pools), SIX[5]: bool(seg)}


def dirty_of(res: dict) -> list[str]:
    """未解的資料污染或帳差：封存鏈斷、紙上帳對不平。缺資料不算污染（另有閘門）。"""
    out = []
    ck = ((res.get("auto") or {}).get("lines") or {}).get("check") or {}
    if ck.get("ok") is False:
        out.append("影子線封存鏈不一致")
    for k, b in ((res.get("books") or {}).get("books") or {}).items() if isinstance((res.get("books") or {}).get("books"), dict) else ():
        if isinstance(b, dict) and b.get("identity") is False:
            out.append(f"{k} 帳對不平")
    return out


def formal_net(B, log: list[dict]) -> dict:
    """{期間: 依時間排序的費後超額}。只留結清、可比、互不重疊（看真正的最晚出場日）的名單；兩邊都扣成本。"""
    from . import forward
    t = forward.entry_returns(B, log) if log else None
    if t is None or t.empty:
        return {}
    return forward.independent(B, t[t["comparable"].astype(bool)], "excess_net_net")


def assess(B, log: list[dict], res: dict, fills: dict | None = None) -> dict:
    """每日研究呼叫。log＝時間能證明早於開盤的正式封存（kosto.sealtime.formal）。
    v3.51.0（RC17 P0-B、P0-C）：樣本改成每席同窗、兩邊都扣成本、依最晚真正出場日不重疊；上限改由 kosto.capgate 決定。
    這裡只存「證據上限」與停用線的狀態；此刻可以新增多少，要看當下的資料新鮮度、核准與帳戶，由讀的人用 capgate.gate() 現算。"""
    from . import capgate
    xs = formal_net(B, log)
    out = {}
    for h, days in (("short", 5), ("mid", 20), ("long", 60)):
        x = xs.get(h, [])
        days = next((int(e["days"]) for e in log or [] if e.get("h") == h and e.get("days")), days)
        mic = ((res.get("watch") or {}).get("score_ic") or {}).get(h)
        k = kill(h, x, days, monthly_ic=mic, fills=fills, dirty=dirty_of(res))
        out[h] = {"n": len(x), "kill": k, "robust": robust_six(res, h), "cap": capgate.evidence(x, h), "proven": sum(e.get("h") == h for e in log or [])}
    return {"rows": out, "rule": "capgate", "note": "證據上限是「最多可以到多少」，不是建議買多少；此刻可新增還要看資料、停用線、核准與帳戶"}
