"""v3.49.7 研究證據（RC14 第 5～7、11、12 頁）：每次只動一件事的對照，全部在同一份資料包、同一套交易與成本上算。

這裡的結果都是「歷史歸因」：資料已經看過，只能排除明顯較差的作法、決定下一個要前瞻驗證誰，不能當換模理由（STATUS）。
參數（降分幅度、狀態定義、候選門檻、區塊長度）寫死在本檔最上面，看到真實結果之前就固定；改動要改版號並登錄。

· mhead()       M 頭：硬擋／降分／不擋。流動性條件固定。追蹤被擋的高分股與實際替補股：同額、費後、最差 5%、回升、依急跌／反彈／盤整／趨勢分列。
· simple()      正式 B0 對 簡單對照（四族各 22.5%＋籌碼 10%，族內等權、不估權重）；籌碼 0%／10%／去重；動能＋營收風險占比上限 55%。
· deciles()     分數十等分的費後結果；只用以前的資料挑「前幾分位才買」，鎖定後看下一段。
· decay()       同一個母池下 5／20／60 日的排序能力衰減。
· pools()       同規模的流動性、法人兩年、KOSTO、修正 KOSTO 母池，排序固定用簡單對照。
· attribution() 各經濟來源占「名次差異」的比例：逐期算、看分布，不只看一天。
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from .backtest import choose, run
from .benchwin import window
from .optimize import PoolView
from .seatbook import tilt_weights
from .r349 import FAMILIES, rowpct

STATUS = "歷史歸因：資料已看過，不能當換模理由"
DEMOTE = 1.0                                                       # M 頭降分幅度（當日母池分數標準差的倍數）
DECILE_CUTS = (1, 2, 3, 5)                                         # 只買前 1／2／3／5 個十分位（事先登錄的候選）
BLOCK_DAYS, BOOT, SEED = 20, 2000, 20261224
SOURCE = {"動能": ("t_mom", "t_rs", "t_high", "t_ma", "t_ind_mom", "t_rmom", "g_seg_mom", "t_macd", "t_kd"), "營收": ("f_rev",), "估值與獲利": ("f_ep", "f_bp", "f_dy", "f_roe", "f_eps", "f_pe", "f_garp", "f_margin"),
          "低波動": ("t_low", "t_lowvol"), "籌碼轉移": ("k_hands",), "法人": ("c_",)}


# ---------------------------------------------------------------- 統計工具
def _widen(n: int, block: int, overlap: int) -> float:
    """區塊自助法在小樣本會太窄，兩個已知原因各乘一個倍數：① 有效份數只有 n÷block，用 t 分配；② 區塊切斷了重疊名單之間的相關（重疊 q 份 → 相關 1−k÷q），少算的變異數可以直接算出來。"""
    from .verdicts import t_ratio
    m = n / block
    w = t_ratio(m - 1) * np.sqrt(m / (m - 1)) if m > 1 else np.inf
    if overlap > 1:
        k = np.arange(1, overlap)
        full = 1 + 2 * (1 - k / overlap).sum()
        seen = 1 + 2 * ((1 - k / overlap) * np.clip(1 - k / block, 0, None)).sum()
        w *= np.sqrt(full / seen)
    return float(w)


KV = {.95: (1.6449, 2.1859, 0.3142, -0.3427), .975: (1.9600, 2.9694, 0.4160, -0.5324), .90: (1.2816, 1.3040, 0.5135, -0.3386)}      # Kiefer–Vogelsang（2005）Bartlett 核固定頻寬臨界值的三次式


FIRM_N, FIRM_IND = 150, 12


def firm(n: int, block: int = 1) -> bool:
    """這個樣本數能不能用「有／沒有」這種確定的話：至少 150 期，而且不重疊份數至少 12 份。模擬裡低於這個長度，號稱 90% 的區間在持續性風險下只蓋到 77～86%。
    滿 150 期也只是最低門檻，不是保證：同樣的壓力下號稱 90% 的區間實際蓋到 85～88%（docs/v3500/interval_stress.csv）。放行部位不用這個，用校準過的 kosto.capgate。"""
    return n >= FIRM_N and n // max(int(block), 1) >= FIRM_IND


def reading(lo: float, hi: float, n: int, block: int, pos: str, neg: str, none: str) -> str:
    """把區間翻成一句話；樣本不夠長時只描述方向，不下結論。"""
    if not (np.isfinite(lo) and np.isfinite(hi)) or not (lo > 0 or hi < 0):
        return none
    s = pos if lo > 0 else neg
    return s if firm(n, block) else f"方向上{s}，但只有 {n} 期、不重疊 {n // max(int(block), 1)} 份，區間還不可靠，不下結論"


def fixed_b_ci(x: np.ndarray, q=(0.05, 0.95), b: float = 0.5) -> tuple[float, float]:
    """固定頻寬的長期變異區間（只給平均數用）：把一半樣本長度以內的自相關都算進變異數，臨界值隨頻寬放大。風險會連續好幾個月偏同一邊時，區塊自助法看不到，這個看得到。
    v3.51.0（第二份審查）：兩邊的分位數可以不對稱，各查各的臨界值；以前只看上面那一邊，左右一律一樣寬。"""
    x = np.asarray(x, float)
    n = len(x)
    qa, qb = round(1 - min(q), 4), round(max(q), 4)
    if n < 8 or qa not in KV or qb not in KV:
        return float("nan"), float("nan")
    d, M = x - x.mean(), max(2, int(b * n))
    f = np.correlate(d, d, "full")[n - 1:] / n
    k = np.arange(1, M)
    v = max(float(f[0] + 2 * ((1 - k / M) * f[1:M]).sum()), 0.0)
    h = lambda a: (a[0] + a[1] * b + a[2] * b * b + a[3] * b ** 3) * np.sqrt(v / n)                        # noqa: E731
    return float(x.mean() - h(KV[qa])), float(x.mean() + h(KV[qb]))


def stationary_ci(x: np.ndarray, block: int, stat=np.mean, boot: int = BOOT, q=(0.05, 0.95), seed: int = SEED) -> tuple[float, float]:
    """平穩自助法（區塊長度隨機、幾何分配）；平均長度取「重疊份數」與「由一階自相關推出的長度」較大者。"""
    n = len(x)
    d = x - x.mean()
    rho = float(np.clip((d[1:] * d[:-1]).sum() / max((d * d).sum(), 1e-300), 0, .97))
    L = min(max(float(block), (2 * rho / (1 - rho * rho)) ** (2 / 3) * n ** (1 / 3)), n / 3)
    r = np.random.default_rng(seed + 1)
    new = r.random((boot, n)) < 1 / max(L, 1.0)
    new[:, 0] = True
    start = np.where(new, r.integers(0, n, (boot, n)), 0)
    t = np.arange(n)
    last = np.maximum.accumulate(np.where(new, t, 0), axis=1)
    ix = (np.take_along_axis(start, last, 1) + t - last) % n
    lo, hi = np.quantile(stat(x[ix], axis=1), q)
    return float(lo), float(hi)


def block_ci(x: np.ndarray, block: int, stat=np.mean, boot: int = BOOT, q=(0.05, 0.95), seed: int = SEED, overlap: bool = False, robust: bool | None = None) -> tuple[float, float]:
    """日期區塊自助法（環狀，固定長度）：重疊持有期間的報酬不是獨立樣本，用區塊保留相依。
    overlap=True：block 是「相鄰幾份名單的持有期重疊」→ 資料夠時區塊加倍，再照 _widen 放寬。v3.49.9 起；之前號稱 90% 的區間，模擬下來中線只蓋到 73～82%、長線 48～80%。
    robust（預設＝overlap）：再和平穩自助法、固定頻寬長期變異區間比，三個取最寬。v3.50.0 起（RC16 P0-09）：只處理重疊還不夠，風險會連續好幾個月偏同一邊時，舊區間最差只蓋到 47%；
    取最寬後，150 期以上 85～95%、只有 60 期時最差 77%（docs/v3500/interval_stress.csv）→ 不到 150 期一律不下結論，見 firm()。"""
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 2 * block or n < 8:
        return float("nan"), float("nan")
    lap = int(block) if overlap else 1
    if overlap and n >= 4 * block:
        block = 2 * block
    r = np.random.default_rng(seed)
    k = int(np.ceil(n / block))
    s = r.integers(0, n, (boot, k))
    ix = ((s[:, :, None] + np.arange(block)) % n).reshape(boot, -1)[:, :n]
    v = stat(x[ix], axis=1)
    a, b = np.quantile(v, q)
    c, w = float(stat(x[None], axis=1)[0]), _widen(n, block, lap)
    lo, hi = float(c + (a - c) * w), float(c + (b - c) * w)
    if overlap if robust is None else robust:
        s0, s1 = stationary_ci(x, block, stat, boot, q, seed)
        f0, f1 = fixed_b_ci(x, q) if stat is np.mean else (np.nan, np.nan)
        lo, hi = float(np.nanmin([lo, s0, f0])), float(np.nanmax([hi, s1, f1]))
    return lo, hi


def es(x, q: float = 0.05) -> float:
    x = np.sort(np.asarray(x, float)[np.isfinite(np.asarray(x, float))])
    return float(x[: max(1, int(np.ceil(len(x) * q)))].mean()) if len(x) else float("nan")


def daily(nav: pd.Series) -> np.ndarray:
    return np.diff(np.log(nav.to_numpy(float)))


def metrics(r) -> dict:
    """RC14 第 12 頁要求並列的欄位：費後超額、絕對報酬、回撤、最差 5% 日、修復天數、移除最佳 5 日、換手。"""
    a, b = daily(r.nav), daily(r.bench)
    d = a - b
    n = max(len(d), 1)
    l = np.r_[0.0, np.cumsum(a)]
    peak = np.maximum.accumulate(l)
    under, cur, worst = l < peak - 1e-12, 0, 0
    for u in under:
        cur = cur + 1 if u else 0
        worst = max(worst, cur)
    return {"excess_log_yr": float(d.sum() * 245 / n), "abs_log_yr": float(a.sum() * 245 / n), "bench_log_yr": float(b.sum() * 245 / n), "mdd": float(np.expm1((l - peak).min())),
            "es5_day": es(a), "recover_days": int(worst), "ex_best5": float(np.sort(d)[: max(n - 5, 0)].sum() * 245 / n), "turnover": float(r.turnover), "days": int(n)}


def paired(a, b) -> dict:
    """a 相對 b 的每日費後對數差：年化平均、90% 區塊區間。"""
    x = pd.concat([a.nav, b.nav], axis=1).dropna()
    d = daily(x.iloc[:, 0]) - daily(x.iloc[:, 1])
    lo, hi = block_ci(d, BLOCK_DAYS, robust=True)
    return {"diff_yr": float(d.mean() * 245), "lo": lo * 245, "hi": hi * 245, "clear": bool(firm(len(d), BLOCK_DAYS) and np.isfinite(lo) and (lo > 0 or hi < 0)), "firm": firm(len(d), BLOCK_DAYS)}


def states(R) -> np.ndarray:
    """每個換股日的市場狀態（只用當天以前的 0050）。急跌＝現行急跌定義；反彈＝60 日內曾急跌、已不在急跌、20 日報酬為正；盤整＝60 日報酬在 ±5% 內；其餘＝趨勢。"""
    from .watch import PANIC
    p = np.asarray(R.panic_days(PANIC), bool)
    nav = pd.Series(np.cumprod(1 + np.nan_to_num(np.asarray(R.B.a["BENCH"], float))))
    r20, r60 = (nav / nav.shift(20) - 1).to_numpy(), (nav / nav.shift(60) - 1).to_numpy()
    had = pd.Series(p.astype(float)).rolling(60, min_periods=1).max().to_numpy() > 0
    out = np.where(p, "急跌", np.where(had & (np.nan_to_num(r20) > 0), "反彈", np.where(np.abs(np.nan_to_num(r60)) < 0.05, "盤整", "趨勢")))
    return out[np.asarray(R.B.sig_pos, int)]


def base(R, res: dict, h: str):
    from . import tournament as T
    cp = res["horizons"][h]["chosen_pool"]
    v = T.variant_of(R, h, T.base_params(R.cfg, h))
    a = (cp["rule"], int(cp["size"]))
    return a, v, R.spec(h, v), R.view(*a), R.schedule(*a, h, v)[0]


def robust(R, view, W, spec) -> dict:
    """滑價加倍、晚一天成交、可成交量減半（等於資金加倍）。"""
    from .bundle import Bundle
    out = {}
    c = run(R.B, view, W, dataclasses.replace(spec, buy_cost=spec.buy_cost + 0.001, sell_cost=spec.sell_cost + 0.001), start_i=R.first_oos)
    out["滑價加倍"] = metrics(c)["excess_log_yr"]
    out["可成交量減半"] = metrics(run(R.B, view, W, dataclasses.replace(spec, capital=spec.capital * 2), start_i=R.first_oos))["excess_log_yr"]
    late = Bundle({**R.B.meta, "sig_pos": [int(p) + 1 for p in R.B.meta["sig_pos"]]}, R.B.a)
    out["晚一天成交"] = metrics(run(late, view, W, spec, start_i=R.first_oos))["excess_log_yr"]
    return out


# ---------------------------------------------------------------- ① M 頭
def mhead(R, res: dict, h: str = "mid") -> dict:
    B = R.B
    (rule, size), v, spec, view, W = base(R, res, h)
    sp = {"硬擋（現行）": spec, "降分": dataclasses.replace(spec, block_dtop=False, demote_dtop=DEMOTE), "不擋": dataclasses.replace(spec, block_dtop=False)}
    runs = {k: run(B, view, W, s, start_i=R.first_oos) for k, s in sp.items()}
    rows = [{"version": k, **metrics(r), **({f"vs_{x}": y for x, y in paired(r, runs["硬擋（現行）"]).items()} if k != "硬擋（現行）" else {})} for k, r in runs.items()]
    F, F60 = B.a["FWD"][{"short": 0, "mid": 1, "long": 2}[h]], B.a["FWD"][2]
    st, cost = states(R), spec.buy_cost + spec.sell_cost
    ev = {}
    from .seatbook import tradable_arrays
    sell, HD = tradable_arrays(B)["sell"], R.H(h)

    def locked(i, js):                                                                       # 到期日開盤賣不掉（鎖跌停或停牌）的比例：排除條件若有用，應該讓這個比例變低
        p = int(B.sig_pos[i]) + 1 + HD
        return float(np.mean(~np.asarray(sell[p, js], bool))) if p < len(B.days) and len(js) else np.nan

    def big(x):                                                                              # 誤殺：到期大漲（≥ +10%）的比例
        x = x[np.isfinite(x)]
        return float((x >= .10).mean()) if len(x) else np.nan
    for alt in ("不擋", "降分"):
        rec = []
        for i in range(R.first_oos, R.S):
            if W[i] is None:
                continue
            a = set(choose(B, view, i, W[i], [], spec)[0])                                        # 不含續抱：只看排除條件的影響
            b = set(choose(B, view, i, W[i], [], sp[alt])[0])
            out_, in_ = sorted(b - a), sorted(a - b)                                             # 被擋的高分股、實際替補
            fb, fr = F[i, out_], F[i, in_]
            if not len(out_) or not len(in_) or not np.isfinite(fb).any() or not np.isfinite(fr).any():
                continue
            lb, lr = fb[np.isfinite(fb) & (fb < 0)], fr[np.isfinite(fr) & (fr < 0)]
            rb = F60[i, [j for j in out_ if h != "long" and np.isfinite(F[i, j]) and F[i, j] < 0]]          # 長線本來就看 60 日，沒有「到期後回升」可看
            rr = F60[i, [j for j in in_ if h != "long" and np.isfinite(F[i, j]) and F[i, j] < 0]]
            rec.append({"i": i, "state": st[i], "blocked": float(np.nanmean(fb)) - cost, "repl": float(np.nanmean(fr)) - cost, "n": len(out_), "worst_b": float(np.nanmin(fb)), "worst_r": float(np.nanmin(fr)),
                        "lock_b": locked(i, out_), "lock_r": locked(i, in_), "rise_b": big(fb), "rise_r": big(fr),
                        "loss_b": len(lb) / max(np.isfinite(fb).sum(), 1), "loss_r": len(lr) / max(np.isfinite(fr).sum(), 1),
                        "rec_b": float(np.mean(rb[np.isfinite(rb)] >= 0)) if np.isfinite(rb).any() else np.nan, "rec_r": float(np.mean(rr[np.isfinite(rr)] >= 0)) if np.isfinite(rr).any() else np.nan})
        t = pd.DataFrame(rec)
        if t.empty:
            ev[alt] = []
            continue
        blk = max(1, R.H(h) // int(R.cfg["research"]["signal_step"]))
        out = []
        for s in ("全部", "急跌", "反彈", "盤整", "趨勢"):
            g = t if s == "全部" else t[t["state"] == s]
            if not len(g):
                out.append({"state": s, "dates": 0})
                continue
            d = (g["blocked"] - g["repl"]).to_numpy()
            lo, hi = block_ci(d, blk, overlap=True)
            out.append({"state": s, "dates": int(len(g)), "stocks_per_date": float(g["n"].mean()), "blocked": float(g["blocked"].mean()), "repl": float(g["repl"].mean()), "diff": float(d.mean()), "lo": lo, "hi": hi,
                        **{f"{k}_{w}": (float(np.nanmean(g[f"{k}_{c}"])) if g[f"{k}_{c}"].notna().any() else None) for k in ("lock", "rise") for w, c in (("blocked", "b"), ("repl", "r"))},
                        "es5_blocked": es(g["worst_b"]), "es5_repl": es(g["worst_r"]), "loss_blocked": float(g["loss_b"].mean()), "loss_repl": float(g["loss_r"].mean()),
                        "recover60_blocked": float(np.nanmean(g["rec_b"])) if g["rec_b"].notna().any() else None, "recover60_repl": float(np.nanmean(g["rec_r"])) if g["rec_r"].notna().any() else None})
        ev[alt] = out
    k = R.S - 1
    idx = view.members[k]
    cap = np.nan_to_num(B.a["CAP"][k, idx]) * spec.max_participation >= spec.capital / spec.top_k
    d = np.asarray(B.a["DTOP"][k, idx], bool)
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "demote_sd": DEMOTE, "runs": rows, "events": ev,
            "today": {"pool": int(len(idx)), "liquid": int(cap.sum()), "after_mhead": int((cap & ~d).sum()), "only_mhead": int((cap & d).sum()), "only_liquidity": int((~cap & ~d).sum()), "both": int((~cap & d).sum())}}


# ---------------------------------------------------------------- ② 簡單對照
def fixed_family(factors: list, core: float = 0.90, chip: float = 0.10, chip_kind: str = "orig") -> np.ndarray:
    """四族等權（各 core/4）、族內等權；籌碼 chip。長度＝因子數＋1（最後一欄＝去重籌碼）。"""
    w = np.zeros(len(factors) + 1)
    for k, (_, fs) in FAMILIES.items():
        if k == "chip":
            if chip_kind == "orig":
                for f in fs:
                    w[factors.index(f)] += chip / len(fs)
            continue
        for f in fs:
            w[factors.index(f)] += core / 4 / len(fs)
    if chip_kind == "dedup":
        w[-1] = chip
    return w.astype(np.float32)


def add_dedup(R, view) -> PoolView:
    """附加一欄「去重籌碼」：一半是法人合成，一半是籌碼轉移扣掉法人合成之後的殘差（逐日線性迴歸），兩者都排成 −0.5～0.5。"""
    F = list(R.B.factors)
    ci, kh = [F.index(f) for f in FAMILIES["chip"][1]], F.index("k_hands")
    Z = []
    for i, z in enumerate(view.Z):
        n = len(z)
        col = np.zeros(n)
        if n >= 12:
            inst = z[:, ci].mean(axis=1).astype(float)
            u = np.asarray(R.B.a["U"][i, view.members[i], kh]) > 0
            x = inst - inst.mean()
            t = z[:, kh].astype(float)
            b = float((x * t).sum() / (x * x).sum()) if (x * x).sum() > 0 else 0.0
            m = np.ones(n, bool)
            a = np.nan_to_num(rowpct(inst, m), nan=.5) - .5
            e = np.where(u, np.nan_to_num(rowpct(np.where(u, t - b * x, np.nan), u), nan=.5) - .5, 0.0)
            col = 0.5 * a + 0.5 * e
        Z.append(np.c_[z, col.astype(np.float32)])
    return PoolView(view.members, Z)


def source_of(name: str) -> str:
    for k, pre in SOURCE.items():
        if any(name.startswith(p) for p in pre):
            return k
    return "其他"


def cap_trend(R, view, W: list, limit: float = 0.55) -> list:
    """動能＋營收在名次差異裡的占比上限 55%：每次重估權重時，只用那天以前的橫斷面共變異數，把這兩族係數乘上同一個倍數 k ≤ 1。"""
    F = list(R.B.factors)
    m = np.array([source_of(f) in ("動能", "營收") for f in F])
    out, memo = list(W), {}
    for a in R.retrain:
        w = W[a]
        if w is None:
            continue
        S = np.zeros((len(F), len(F)))
        n = 0
        for i in range(max(0, a - 52), a):                                                      # 前約一年的橫斷面
            if len(view.Z[i]) >= 30:
                S += np.cov(view.Z[i], rowvar=False)
                n += 1
        if not n:
            continue
        w0 = np.asarray(w, float)

        def share(k):
            x = np.where(m, w0 * k, w0)
            c = x * (S @ x)
            return c[m].sum() / c.sum() if c.sum() > 0 else 0.0
        lo, hi = 0.0, 1.0
        if share(1.0) > limit:
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if share(mid) <= limit else (lo, mid)
            memo[a] = lo
        else:
            memo[a] = 1.0
    ks = sorted(memo)
    for i in range(len(W)):
        if W[i] is None:
            continue
        a = max((x for x in ks if x <= i), default=None)
        if a is not None:
            out[i] = np.where(m, np.asarray(W[i], float) * memo[a], W[i]).astype(np.float32)
    return out


def simple(R, res: dict, h: str = "mid") -> dict:
    B = R.B
    (rule, size), v, spec, view, W = base(R, res, h)
    F = list(B.factors)
    if any(f not in F for fs in FAMILIES.values() for f in fs[1]):
        return {"status": STATUS, "error": "資料包缺少簡單對照需要的因子"}
    V2 = add_dedup(R, view)
    S = len(W)
    fx = lambda c, k: [fixed_family(F, 1 - c, c, k)] * S                                         # noqa: E731
    cases = {"B0（正式）": (view, W), "簡單對照：四族各 22.5%＋籌碼 10%": (V2, fx(.10, "orig")), "簡單對照：籌碼 0%": (V2, fx(0.0, "orig")), "簡單對照：籌碼 10% 去重": (V2, fx(.10, "dedup")),
             "B0，動能＋營收占比上限 55%": (view, cap_trend(R, view, W))}
    runs = {k: run(B, a, w, spec, start_i=R.first_oos) for k, (a, w) in cases.items()}
    eq = "簡單對照：四族各 22.5%＋籌碼 10%"
    rows = [{"version": k, **metrics(r), "robust": robust(R, *cases[k], spec), **{f"vs_{x}": y for x, y in paired(r, runs[eq]).items()}} for k, r in runs.items()]
    p = paired(runs["B0（正式）"], runs[eq])
    dd = metrics(runs["B0（正式）"])["mdd"] - metrics(runs[eq])["mdd"]
    verdict = ("B0 同時有較高的費後超額（90% 區間下緣 > 0）且最大回撤沒有深超過 2 個百分點 → 保留複雜版" if p["lo"] > 0 and p["firm"] and dd >= -0.02 else
               "看不出複雜版比較好 → 依規則以簡單對照為並列基準，B0 不因此取得更高信任；換模仍須走前瞻確認")
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "rows": rows, "verdict": verdict, "b0_minus_simple": p, "mdd_diff": float(dd), "rule": "費後年化對數超額差的 90% 區間下緣 > 0，而且最大回撤差 ≥ −2 個百分點（事先寫死；差在 2 個百分點以內不算更深）"}


# ---------------------------------------------------------------- ③ 十分位與門檻
def deciles(R, res: dict, h: str = "mid", seg: int = 49) -> dict:
    B = R.B
    (rule, size), v, spec, view, W = base(R, res, h)
    F = B.a["FWD"][{"short": 0, "mid": 1, "long": 2}[h]]
    H, cost = R.H(h), spec.buy_cost + spec.sell_cost
    ob = np.arange(R.first_oos, R.S)
    M = np.full((len(ob), 10), np.nan)
    N10, S10, top8 = np.zeros((len(ob), 10)), np.zeros((len(ob), 10)), np.full(len(ob), np.nan)
    for q, i in enumerate(ob):
        p = int(B.sig_pos[i])
        if W[i] is None or p + H + 1 >= len(B.days):
            continue
        idx = view.members[i]
        ok = np.nan_to_num(B.a["CAP"][i, idx]) * spec.max_participation >= spec.capital / spec.top_k
        if spec.block_dtop:
            ok &= ~np.asarray(B.a["DTOP"][i, idx], bool)
        s, f = (view.Z[i] @ W[i])[ok], F[i, idx][ok]
        if len(s) < 40:
            continue
        g = np.minimum(9, (np.argsort(np.argsort(-s, kind="stable"), kind="stable") * 10) // len(s))
        be = window(B, p + 1, p + H + 1)[0]                                                      # 同期 0050：同樣開盤對開盤
        for k in range(10):
            x = f[g == k]
            x = x[np.isfinite(x)]
            if len(x):
                M[q, k] = x.mean() - cost - be
                N10[q, k], S10[q, k] = len(x), (x - cost - be).sum()
        z = f[np.argsort(-s, kind="stable")[: spec.top_k]]                                       # 真的會買的前 8 名（不含續抱、缺標籤留現金 0），名次權重、扣成本
        top8[q] = float((np.nan_to_num(z, nan=0.0) - np.where(np.isfinite(z), cost, 0.0)) @ tilt_weights(len(z))) - be
    good = np.isfinite(M).all(axis=1)
    M, dates, N10, S10, top8 = M[good], ob[good], N10[good], S10[good], top8[good]
    blk = max(1, H // int(R.cfg["research"]["signal_step"]))
    if len(M) < 20:
        return {"status": STATUS, "h": h, "dates": int(len(M)), "error": "到期日期不足"}
    tab = []
    for k in range(10):
        lo, hi = block_ci(M[:, k], blk, overlap=True)
        tab.append({"decile": k + 1, "dates": int(len(M)), "stocks": int(N10[:, k].sum()), "mean_stock": float(S10[:, k].sum() / max(N10[:, k].sum(), 1)), "median": float(np.median(M[:, k])), "mean": float(M[:, k].mean()), "lo": lo, "hi": hi, "loss": float((M[:, k] < 0).mean()), "es5": es(M[:, k])})
    cum = {c: M[:, :c].mean(axis=1) for c in DECILE_CUTS}
    seg_rows, picked = [], []
    a = max(2 * blk + 8, seg)
    while a < len(M):
        z = min(len(M), a + seg)
        pos = np.asarray(B.sig_pos)[dates]
        tr = slice(0, int(np.searchsorted(pos + H + 1, pos[a], side="right")))                    # v3.49.8 用實際到期日切：標籤在這一段第一天（含）以前已經到期的才進訓練，不再用「大約一個持有期」
        best = max(DECILE_CUTS, key=lambda c: (round(float(cum[c][tr].mean()), 6), c))            # 同分取較寬的門檻
        x = cum[best][a:z]
        seg_rows.append({"from": str(B.sig_dates[dates[a]].date()), "to": str(B.sig_dates[dates[z - 1]].date()), "cut": int(best), "train": float(cum[best][tr].mean()), "test": float(x.mean()), "n": int(z - a),
                         "all": float(M[a:z].mean())})
        picked.append(x - M[a:z].mean(axis=1))
        a = z
    x = np.concatenate(picked) if picked else np.zeros(0)
    lo, hi = block_ci(x, blk, overlap=True)
    t8 = block_ci(top8, blk, overlap=True)
    mono = float(pd.Series([t["mean"] for t in tab]).corr(pd.Series(range(10)), method="pearson")) if len(tab) == 10 else np.nan
    rank_only = not (np.isfinite(lo) and lo > 0)
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "table": tab, "walk": seg_rows, "oos_vs_pool": {"mean": float(x.mean()) if len(x) else None, "lo": lo, "hi": hi, "n": int(len(x))}, "monotone_corr": -mono, "top8": {"mean": float(top8.mean()), "lo": t8[0], "hi": t8[1], "n": int(len(top8)), "note": "扣成本、名次權重、不含續抱"},
            "rank_only": rank_only, "text": "高分沒有穩定改善：只顯示相對順位，不顯示分數門檻、也不換算成勝率" if rank_only else "鎖定門檻後的下一段平均仍勝過同池平均；仍屬歷史歸因"}


# ---------------------------------------------------------------- ④ 同池衰減
def decay(R, res: dict, h: str = "mid") -> dict:
    from .optimize import avg_rank_cols
    B = R.B
    (rule, size), v, spec, view, W = base(R, res, h)
    F = list(B.factors)
    fam = {k: np.array([source_of(f) == k for f in F]) for k in SOURCE}
    out = []
    for q, (hh, H) in enumerate((("short", 5), ("mid", 20), ("long", 60))):
        ic, top = {k: [] for k in ["總分", *SOURCE]}, []
        for i in range(R.first_oos, R.S):
            f = B.a["FWD"][q][i, view.members[i]]
            ok = np.isfinite(f)
            if W[i] is None or ok.sum() < 40:
                continue
            y = avg_rank_cols(f[ok][:, None].astype(float))[:, 0]
            w = np.asarray(W[i], float)
            for k in ic:
                m = np.ones(len(F), bool) if k == "總分" else fam[k]
                s = view.Z[i][ok] @ np.where(m, w, 0)
                ic[k].append(np.corrcoef(avg_rank_cols(s[:, None].astype(float))[:, 0], y)[0, 1] if np.std(s) > 0 else np.nan)
            s = view.Z[i][ok] @ w
            t = np.argsort(-s, kind="stable")[:8]
            top.append(float(f[ok][t].mean() - f[ok].mean()))
        blk = max(1, H // int(R.cfg["research"]["signal_step"]))
        row = {"H": H, "dates": len(top), "independent": len(top) // blk, "top8_vs_pool": float(np.mean(top)) if top else None, "per_day": float(np.mean(top) / H) if top else None}
        row["top8_lo"], row["top8_hi"] = block_ci(np.array(top), blk, overlap=True)
        for k, x in ic.items():
            x = np.array(x, float)
            lo, hi = block_ci(x, blk, overlap=True)
            row[k] = {"ic": float(np.nanmean(x)) if np.isfinite(x).any() else None, "lo": lo, "hi": hi}
        out.append(row)
    return {"status": STATUS, "pool": f"{rule}{size}", "rows": out}


# ---------------------------------------------------------------- ⑤ 母池
def pools(R, res: dict, h: str = "mid", sizes=(150, 300)) -> dict:
    from . import b1b as B1
    B = R.B
    F = list(B.factors)
    if any(f not in F for fs in FAMILIES.values() for f in fs[1]):
        return {"status": STATUS, "error": "資料包缺少簡單對照需要的因子"}
    (_, _), v, spec, _, _ = base(R, res, h)
    w = fixed_family(F)[:-1]
    fq = {"short": 0, "mid": 1, "long": 2}[h]
    from .research import Research
    src = [(r, R) for r in ("ADV", "INST2Y", "KOSTO") if r in B.meta["rules"]]
    if B1.available(B):
        src.append(("KOSTO 修正", Research(B1.make(B), R.cfg, log=lambda *_: None)))
    rows = []
    for n in sizes:
        ref = None
        for nm, X in src:
            view = X.view("KOSTO" if nm == "KOSTO 修正" else nm, n)
            r = run(X.B, view, [w] * R.S, spec, start_i=R.first_oos)
            if ref is None:
                ref = r
            mem = [set(m.tolist()) for m in view.members]
            ch = [1 - len(a & b) / max(len(b), 1) for a, b in zip(mem[R.first_oos:-4], mem[R.first_oos + 4:])]
            ins = []
            for i in range(R.first_oos, R.S):
                f = X.B.a["FWD"][fq][i]
                j = np.zeros(len(f), bool)
                j[view.members[i]] = True
                el = np.isfinite(f) & np.asarray(X.B.a["TRADE"][i], bool) & (np.nan_to_num(X.B.a["CAP"][i]) >= R.cfg["research"]["min_adv"])
                if (el & j).sum() >= 20 and (el & ~j).sum() >= 20:
                    ins.append(float(f[el & j].mean() - f[el & ~j].mean()))
            k = view.members[-1]
            sec = pd.Series([B.meta["sectors"][j] for j in k]).value_counts(normalize=True)
            rows.append({"pool": nm, "size": n, "members": int(len(k)), "coverage": float(np.mean([len(m) for m in view.members[R.first_oos:]]) / n), "monthly_change": float(np.mean(ch)) if ch else None,
                         "median_mcap": float(np.nanmedian(B.a["MCAP"][-1, k])) if len(k) else None, "top_sector": None if not len(sec) else [str(sec.index[0]), float(sec.iloc[0])],
                         "in_minus_out": float(np.mean(ins)) if ins else None, **metrics(r), **{f"vs_{x}": y for x, y in paired(r, ref).items()}})
    return {"status": STATUS, "h": h, "ranking": "固定用簡單對照的權重，只換母池", "rows": rows}


# ---------------------------------------------------------------- ⑥ 名次差異來源（逐期分布）
def attribution(R, res: dict, h: str = "mid") -> dict:
    B = R.B
    (rule, size), v, spec, view, W = base(R, res, h)
    F = list(B.factors)
    lab = [source_of(f) for f in F]
    keys = [*SOURCE, "其他"]
    rec, rho, nominal = [], [], []
    a, b = (F.index(f) if f in F else None for f in ("t_rs120", "t_mom120x20"))
    for i in range(R.first_oos, R.S):
        if W[i] is None or len(view.members[i]) < 40:
            continue
        w = np.asarray(W[i], float)
        idx = view.members[i]
        ok = np.nan_to_num(B.a["CAP"][i, idx]) * spec.max_participation >= spec.capital / spec.top_k
        if spec.block_dtop:
            ok &= ~np.asarray(B.a["DTOP"][i, idx], bool)
        z = view.Z[i][ok].astype(float)
        if len(z) < 20:
            continue
        s = z @ w
        c = ((z - z.mean(0)) * (s - s.mean())[:, None]).mean(0) * w
        if c.sum() <= 0:
            continue
        c = c / c.sum()
        rec.append([sum(x for x, l in zip(c, lab) if l == k) for k in keys])
        nominal.append([sum(abs(x) for x, l in zip(w, lab) if l == k) / np.abs(w).sum() for k in keys])
        if a is not None and b is not None and z[:, a].std() > 0 and z[:, b].std() > 0:
            rho.append(float(np.corrcoef(z[:, a], z[:, b])[0, 1]))
    if not rec:
        return {"status": STATUS, "error": "沒有足夠的日期"}
    X, N = np.array(rec), np.array(nominal)
    q = lambda x: [float(np.quantile(x, p)) for p in (.1, .5, .9)]                                 # noqa: E731
    tr = X[:, keys.index("動能")] + X[:, keys.index("營收")]
    return {"status": STATUS, "h": h, "pool": f"{rule}{size}", "dates": len(X), "rows": [{"source": k, "nominal": float(np.median(N[:, j])), "p10": q(X[:, j])[0], "median": q(X[:, j])[1], "p90": q(X[:, j])[2]} for j, k in enumerate(keys)],
            "trend": q(tr), "trend_over_55": float((tr > .55).mean()), "rho_rs_mom": q(np.array(rho)) if rho else None, "latest": {k: float(x) for k, x in zip(keys, X[-1])}}


ALL = {"mhead": mhead, "simple": simple, "deciles": deciles, "decay": decay, "pools": pools, "attribution": attribution}


def run_all(R, res: dict, log=lambda *_: None, h: str = "mid", also=("short", "long")) -> dict:
    """中線為主要問題；短、長線只補 M 頭與名次來源，不拿來挑結果。每一項失敗都記下原因，不靜默。"""
    from . import __version__
    out = {"version": __version__, "asof": str((res.get("protocol") or {}).get("last_date", "")), "status": STATUS, "primary": h, "synthetic": bool(R.B.meta.get("synthetic")), "errors": {}}
    for k, fn in ALL.items():
        try:
            out[k] = {h: fn(R, res, h)}
            if k in ("mhead", "attribution"):
                for x in also:
                    if (res.get("horizons") or {}).get(x):
                        out[k][x] = fn(R, res, x)
        except Exception as e:  # noqa: BLE001
            out["errors"][k] = f"{type(e).__name__}: {e}"
            log(f"研究證據 {k} 失敗：{e}")
    return out


def tables(ev: dict) -> dict[str, pd.DataFrame]:
    """報告壓縮檔用的平面表（CSV）。"""
    out = {}
    if not ev:
        return out
    for h, x in (ev.get("mhead") or {}).items():
        out[f"M頭_版本比較_{h}"] = pd.DataFrame(x["runs"])
        for alt, t in x["events"].items():
            out[f"M頭_被擋對替補_{alt}_{h}"] = pd.DataFrame(t)
    for h, x in (ev.get("attribution") or {}).items():
        out[f"名次來源分布_{h}"] = pd.DataFrame(x.get("rows") or [])
    m = ev.get("primary", "mid")
    s = (ev.get("simple") or {}).get(m) or {}
    if s.get("rows"):
        out["簡單對照"] = pd.DataFrame([{**{k: v for k, v in r.items() if k != "robust"}, **r["robust"]} for r in s["rows"]])
    d = (ev.get("deciles") or {}).get(m) or {}
    if d.get("table"):
        out["分數十等分"], out["門檻逐段驗證"] = pd.DataFrame(d["table"]), pd.DataFrame(d["walk"])
    d = (ev.get("decay") or {}).get(m) or {}
    if d.get("rows"):
        out["同池衰減"] = pd.DataFrame([{**{k: v for k, v in r.items() if not isinstance(v, dict)}, **{f"IC_{k}": v["ic"] for k, v in r.items() if isinstance(v, dict)}} for r in d["rows"]])
    p = (ev.get("pools") or {}).get(m) or {}
    if p.get("rows"):
        out["同規模母池"] = pd.DataFrame(p["rows"])
    return out
