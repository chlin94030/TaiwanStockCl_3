"""真實歷史的實驗台（3.58.0，docs/v3.58.0_protocol.md 第 3 節）。

    python verification/real_store.py <tw-stock-data> <tw-stock-extra> <資料夾>/data          先轉檔
    python verification/real_lab.py bundle <資料夾> b 0        設計段 2019～2026 的換股起點 0（0～4 各跑一次）
    python verification/real_lab.py bundle <資料夾> e 0        沒看過的段 2015-07～2018-12
    python verification/real_lab.py lines <資料夾> b 0         每一條線 × 三個期間：連續帳、每份名單，各加 N 次微小擾動
    python verification/real_lab.py sum <資料夾> b             五個起點合起來，和 0050、和現行模型配對比較

擾動：把每一檔的分數加上標準差 1 個百分位的雜訊再重選。八檔的組合對這麼小的差別很敏感，所以每條線都跑好幾次取平均，
只有比擾動本身還大的差距才算差距。"""
from __future__ import annotations

import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore", category=RuntimeWarning)
from kosto import rc20_ledger as L, rc20_weights as W, rc21_stats as T, rc21_walk as K  # noqa: E402
from kosto.bundle import Bundle, build_bundle  # noqa: E402
from kosto.config import load_config  # noqa: E402
from kosto.rc20_replay import Arena  # noqa: E402

YR = 245                                                                       # 一年幾個交易日：和 kosto/rc20_ledger.stats 同一個口徑（以前這支有幾處寫 252，年化會多算 1 個百分點左右）
POOL = {"short": ("BLEND", 500), "mid": ("BLEND", 500), "long": ("MCAP", 500)}                     # 和使用者正式環境相同
SPAN = {"b": ("2017-01-01", None, "2019-01-01"), "e": ("2014-01-01", "2019-06-28", "2015-07-01")}
LAST = {"b": None, "e": pd.Timestamp("2018-12-31")}                                                # e 段的名單日只到 2018 年底；後面半年只用來把 60 日的結果走完
SIGMA, REPS = .01, 5

MOD = {  # 各自對固定底座的增量：底座 80%、模組 20%
    "營收變化": {"f_rev_surprise": .5, "f_rev_accel": .5}, "EPS": {"f_eps_yoy": .5, "f_eps_rev": .5}, "本益比與殖利率": {"f_ep": .5, "f_dy": .5}, "成長合理價": {"f_garp": 1.0},
    "籌碼": {"c_foreign_hold": .34, "c_both20": .33, "x_crowd": -.33}, "投信買超": {"c_trust20": 1.0}, "KOSTO": {"k_paid": .5, "k_calm": .5}, "台美連動": {"u_catch": .5, "u_resid": .5},
    "短期動能": {"t_mom20": .5, "t_high20": .5}, "短期反轉": {"t_rev5": 1.0}, "低波動": {"t_lowvol": .5, "t_lowidio": .5}, "獲利品質": {"q_gmstable": .25, "q_accr": .25, "q_roic": .25, "v_fcf": .25}, "營收公布反應": {"e_revreact": 1.0}}
CUT = {"拿掉相對強度": ("t_rs120",), "拿掉三個趨勢": ("t_rs120", "t_mom120x20", "t_high252"), "拿掉營收": ("f_rev_yoy", "f_rev_yoy3", "f_rev_accel", "f_rev_streak", "f_rev_high", "f_rev_rel", "f_rev_surprise"), "拿掉本益比殖利率": ("f_ep", "f_dy", "f_bp")}


def cfg_of(root: Path, tag: str, phase: int = 0) -> dict:
    c = load_config(None)
    s, e, r = SPAN[tag]
    return {**c, "data": {**c["data"], "dir": str(root / "data"), "start": s, "end": e}, "research": {**c["research"], "start": r, "signal_phase": phase}}


def bundle(root: Path, tag: str, phase: int) -> None:
    from kosto.panel import build_panel
    from kosto.store import Store
    f = root / f"{tag}{phase}.npz"
    if f.is_file():
        return
    c = cfg_of(root, tag, phase)
    P = build_panel(Store(root / "data"), start=c["data"]["start"], end=c["data"]["end"])
    B = build_bundle(P, c, log=lambda *_: None)
    B.save(f)
    print(f.name, len(B.sig_dates), B.sig_dates[0].date(), B.sig_dates[-1].date(), len(B.tickers), flush=True)


def arena(root: Path, tag: str, phase: int) -> Arena:
    res = {"horizons": {h: {"chosen_pool": {"rule": r, "size": s}} for h, (r, s) in POOL.items()}}
    return Arena(Bundle.load(root / f"{tag}{phase}.npz"), cfg_of(root, tag, phase), res)


def vec(A: Arena, w: dict) -> np.ndarray:
    t = sum(abs(v) for f, v in w.items() if f in A.ix) or 1.0
    return A.vec({f: v / t for f, v in w.items() if f in A.ix})


def table(A: Arena, h: str, mem: list) -> dict:
    """{名稱: (分數, plan 的設定, 組)}。全部用同一個母池、同一本帳、同樣的換股節奏。"""
    from kosto import rc20
    E = rc20.entrants(A, h, light=True)
    b, kw, w = E["B0R"]["scores"], E["B0R"]["kw"], E["B0R"]["w"]
    _, Z = A.Z(h)
    out = {k: (e["scores"], e.get("kw") or {}, "模型") for k, e in E.items()}
    add = lambda nm, v, f=.2: out.__setitem__(nm, ([None if s is None else (1 - f) * s + f * (z @ v) for s, z in zip(b, Z)], kw, "增量"))      # noqa: E731
    for nm, m in MOD.items():
        add("＋" + nm, vec(A, m))
    for nm, fs in CUT.items():
        js, v = [A.ix[f] for f in fs if f in A.ix], []
        for x in w:
            if x is None:
                v.append(None)
                continue
            y = np.asarray(x, float).copy()
            y[js] = 0
            v.append(y / max(np.abs(y).sum(), 1e-9))
        out["－" + nm[2:]] = (A.linear(h, v), kw, "剔除")
    for k in (4, 12, 16, 20, 30):
        out[f"{k} 檔"] = (b, {**kw, "K": k}, "檔數")
    out["等權"] = (b, {**kw, "alloc": "equal"}, "配重")
    out["同產業 2 檔"] = (b, {**kw, "max_sector": 2}, "集中")
    out["同產業 3 檔"] = (b, {**kw, "max_sector": 3}, "集中")
    out["同產業資金 25%"] = (b, {**kw, "group_cap": .25}, "集中")
    for r in (.4, .5, .6):
        out[f"一起動的最多 2 檔（相關 {r}）"] = (b, {**kw, "corr": (r, 2)}, "集中")
    for k in (16, 20):
        out[f"{k} 檔、一起動的最多 2 檔"] = (b, {**kw, "K": k, "corr": (.5, 2)}, "集中")
    for q in (1.0, 4.0, 6.0):
        out[f"續抱到前 {int(8 * q)} 名"] = (b, {**kw, "hold": q}, "換手")
    return out


# 現行模型 2026-12-31 的權重（使用者驗效報告 docs/v3570/real/因子健康.csv），寫死：e 段在現行模型估權重以前，只能用固定的
F0 = {"mid": {"t_rs120": .1892, "f_rev_rel": .15, "t_mom120x20": .1241, "f_rev_accel": .1103, "t_high252": .0987, "f_rev_high": .082, "t_lowidio": .072, "f_ep": .0694, "f_size": -.0632, "f_rev_yoy3": .0219, "f_eps_yoy": .0192},
      "long": {"t_rs120": .3124, "f_rev_rel": .15, "t_high252": .1498, "t_mom120x20": .1445, "f_rev_accel": .054, "f_rev_high": .0493, "f_dy": .0492, "f_size": -.0484, "f_ep": .0424}}
F0["short"] = F0["mid"]
SHORT = {"營收": "營收變化", "籌碼": "籌碼", "品質": "獲利品質", "KOSTO": "KOSTO", "便宜": "本益比與殖利率", "反應": "營收公布反應", "合理": "成長合理價"}
MIX = [("營收",), ("籌碼",), ("品質",), ("KOSTO",), ("便宜",), ("反應",), ("合理",), ("營收", "籌碼"), ("營收", "品質"), ("營收", "KOSTO"), ("營收", "便宜"), ("營收", "反應"), ("籌碼", "品質"), ("反應", "便宜"), ("反應", "品質"), ("反應", "籌碼"),
       ("營收", "籌碼", "品質"), ("營收", "品質", "KOSTO"), ("營收", "籌碼", "KOSTO"), ("反應", "籌碼", "品質"), ("反應", "品質", "便宜")]


def mixes(A: Arena, h: str, mem: list) -> dict:
    """固定底座（現行權重寫死）＋每個模組 20%，底座至少 40%；另外看 12 檔、一起動的最多 2 檔。"""
    _, Z = A.Z(h)
    b = vec(A, F0[h])
    first = next((i for i, m in enumerate(mem) if len(m) >= 30), A.S)
    at = max(first, 0) if A.S < 250 else A.start                                                             # e 段：固定權重不用等訓練期
    A.start = at
    sc = lambda v: [None if i < at else z @ v for i, z in enumerate(Z)]                                   # noqa: E731
    out = {"底座": (sc(b), {}, "底座"), "底座 12 檔": (sc(b), {"K": 12}, "底座"), "底座 12 檔散": (sc(b), {"K": 12, "corr": (.5, 2)}, "底座")}
    for m in MIX:
        v = (1 - .2 * len(m)) * b + sum(.2 * vec(A, MOD[SHORT[k]]) for k in m)
        out["＋".join(m)] = (sc(v), {}, "混合")
        out["＋".join(m) + " 12 檔散"] = (sc(v), {"K": 12, "corr": (.5, 2)}, "混合")
    return out


ROUND = {  # 整數化、拿掉「用今天產業分類」的 f_rev_rel 與沒有用的 EPS 年增；旁邊放鄰近的寫法，看答案會不會因為一點點權重就翻掉
    "mid": {"中・品質四項": {"t_rs120": .12, "t_mom120x20": .08, "t_high252": .07, "f_rev_surprise": .14, "f_rev_accel": .18, "f_rev_high": .08, "f_ep": .07, "t_lowidio": .06, "q_gmstable": .05, "q_accr": .05, "q_roic": .05, "v_fcf": .05},
            "中・毛利穩定": {"t_rs120": .12, "t_mom120x20": .08, "t_high252": .07, "f_rev_surprise": .14, "f_rev_accel": .18, "f_rev_high": .08, "f_ep": .07, "t_lowidio": .06, "q_gmstable": .20},
            "中・籌碼": {"t_rs120": .12, "t_mom120x20": .08, "t_high252": .07, "f_rev_surprise": .14, "f_rev_accel": .18, "f_rev_high": .08, "f_ep": .07, "t_lowidio": .06, "c_foreign_hold": .07, "c_both20": .07, "x_crowd": -.06},
            "中・便宜": {"t_rs120": .15, "t_mom120x20": .10, "t_high252": .08, "f_rev_surprise": .15, "f_rev_accel": .17, "f_rev_high": .08, "f_ep": .14, "f_dy": .13},
            "中・趨勢多一點": {"t_rs120": .20, "t_mom120x20": .12, "t_high252": .10, "f_rev_surprise": .15, "f_rev_accel": .18, "f_rev_high": .08, "f_ep": .09, "t_lowidio": .08},
            "中・趨勢合計 15%": {"t_rs120": .06, "t_mom120x20": .04, "t_high252": .03, "t_lowidio": .02, "f_rev_surprise": .18, "f_rev_accel": .20, "f_rev_high": .09, "f_ep": .14, "q_gmstable": .06, "q_accr": .06, "q_roic": .06, "v_fcf": .06}},
    "long": {"長・便宜": {"t_rs120": .20, "t_mom120x20": .10, "t_high252": .10, "f_rev_surprise": .15, "f_rev_accel": .15, "f_rev_high": .05, "f_ep": .12, "f_dy": .13},
             "長・趨勢少一點": {"t_rs120": .15, "t_mom120x20": .08, "t_high252": .07, "f_rev_surprise": .17, "f_rev_accel": .17, "f_rev_high": .06, "f_ep": .15, "f_dy": .15},
             "長・趨勢多一點": {"t_rs120": .25, "t_mom120x20": .13, "t_high252": .12, "f_rev_surprise": .13, "f_rev_accel": .13, "f_rev_high": .04, "f_ep": .10, "f_dy": .10},
             "長・沒有趨勢": {"f_rev_surprise": .25, "f_rev_accel": .25, "f_rev_high": .10, "f_ep": .20, "f_dy": .20},
             "長・趨勢合計 15%": {"t_rs120": .08, "t_mom120x20": .04, "t_high252": .03, "f_rev_surprise": .22, "f_rev_accel": .20, "f_rev_high": .08, "f_ep": .17, "f_dy": .18}}}


def rounds(A: Arena, h: str, mem: list) -> dict:
    _, Z = A.Z(h)
    if A.S < 250:
        A.start = next((i for i, m in enumerate(mem) if len(m) >= 30), A.S)
    b, out = vec(A, F0[h]), {}
    sc = lambda v: [None if i < A.start else z @ v for i, z in enumerate(Z)]                                  # noqa: E731
    out["底座"] = (sc(b), {}, "底座")
    for nm, w in ROUND.get(h, {}).items():
        v = vec(A, w)
        out[nm + "　8 檔"] = (sc(v), {}, "候選")
        for k in (10, 12, 16):
            out[f"{nm}　{k} 檔散"] = (sc(v), {"K": k, "corr": (.5, 2)}, "候選")
    return out


def slow(A: Arena, h: str, mem: list) -> dict:
    """短線降換手的對照（RC23-A 第 11 項）：抱 10 日、抱 20 日、寬緩衝、預期多賺的要超過成本 2.5 倍才換。只跑短線。"""
    from kosto import rc20
    if h != "short":
        return {}
    E = rc20.entrants(A, h, light=True)["B0R"]
    b, kw = E["scores"], E["kw"]
    _, _, edge, _ = A.ortho(h)
    cst = rc20._round_trip(A, h)
    return {"B0R": (b, kw, "底座"), "換一檔要多賺成本的 2.5 倍": (b, {**kw, "edge": (edge, cst, 2.5)}, "換手"), "前 48 名都續抱": (b, {**kw, "hold": 6.0}, "換手"), "前 48 名都續抱、12 檔、連動上限": (b, {**kw, "hold": 4.0, "K": 12, "corr": (.5, 2)}, "換手")}


def jitter(s: list, rg, sig: float) -> list:
    return [None if v is None else v + rg.normal(0, sig, len(v)) for v in s]


def run_lines(root: Path, tag: str, phase: int, only=None, make=table, name: str = "lines", reps: int = REPS) -> None:
    A = arena(root, tag, phase)
    st0 = A.start
    F = {}
    out, t0 = {"days": A.M.days, "sig": pd.DatetimeIndex(A.B.sig_dates), "h": {}}, time.time()
    for h in A.pool:
        mem, _ = A.Z(h)
        A.start = st0
        X, H = make(A, h, mem), A.H[h]
        ref = L.buy_hold(A.M, A.start, A.capital, A.cost)
        z = {"from": A.start, "bench": np.asarray(ref["nav"]), "days": ref["days"], "lines": {}}
        for nm, (s, kw, grp) in X.items():
            if only and nm not in only:
                continue
            K_ = int(kw.get("K") or A.K)
            if K_ not in F:
                F[K_] = K.Fwd(A.M, A.capital, K_, A.cost, tuple(A.H.values()))
            f = F[K_]
            q = f.hs.index(H)
            navs, ex, st = [], [], []
            for r in range(reps + 1):                                                                  # 0＝原樣；1～＝加擾動
                pl, pk = A.plan(h, s if r == 0 else jitter(s, np.random.default_rng([358, phase, r, W.HZ.index(h)]), SIGMA), mem, **kw)
                x = A.play(h, pl)
                navs.append(np.asarray(x["nav"]))
                a = L.stats(x)
                st.append([a["cagr"], a["mdd"], a["cost_yr"], a["turnover_yr"]])
                ex.append([np.nan if p is None or not len(p[0]) else f.basket(i, p[0], p[1])[q] - f.basket_bench(i, p[0], p[1])[q] for i, p in enumerate(pl)])
                if r == 0:
                    names = pk
            z["lines"][nm] = {"group": grp, "nav": np.array(navs, np.float32), "ex": np.array(ex, np.float32), "stats": np.array(st), "picks": [None if p is None else list(p) for p in names], "kw": {k: v for k, v in kw.items() if k in ("K", "hold", "max_sector", "corr", "group_cap", "alloc")}}
        out["h"][h] = z
        print(tag, phase, h, len(X), "條", round(time.time() - t0), "秒", flush=True)
    out["tickers"] = A.M.tickers
    pickle.dump(out, open(root / f"{name}_{tag}{phase}.pkl", "wb"))


def summary(root: Path, tag: str, name: str = "lines", base_: str = "B0R") -> pd.DataFrame:
    """五個起點 × 擾動平均。年化用對數；和 0050、和 B0R 的差用同一天配對（先把起點與擾動平均成一條每日序列），區塊重抽。"""
    P = [pickle.load(open(root / f"{name}_{tag}{k}.pkl", "rb")) for k in range(5) if (root / f"{name}_{tag}{k}.pkl").is_file()]
    rows = []
    for h in ("short", "mid", "long"):
        H = {"short": 5, "mid": 20, "long": 60}[h]
        lr = lambda n: np.diff(np.log(np.maximum(n, 1e-9)), axis=-1)                                       # noqa: E731
        d0 = max(p["h"][h]["days"][0] for p in P)
        ser = lambda p, v: pd.Series(v, index=pd.DatetimeIndex(p["h"][h]["days"])[1:])                      # noqa: E731
        bench = pd.concat([ser(p, lr(p["h"][h]["bench"])) for p in P], axis=1).mean(axis=1)
        get = lambda nm: pd.concat([ser(p, lr(p["h"][h]["lines"][nm]["nav"]).mean(0)) for p in P if nm in p["h"][h]["lines"]], axis=1).mean(axis=1)      # noqa: E731
        base = get(base_) if base_ in P[0]["h"][h]["lines"] else None
        for nm, l0 in P[0]["h"][h]["lines"].items():
            x = get(nm)
            s = np.concatenate([p["h"][h]["lines"][nm]["stats"] for p in P])
            e = np.concatenate([np.nanmean(p["h"][h]["lines"][nm]["ex"], axis=0) for p in P])
            i = np.concatenate([np.searchsorted(p["days"], p["sig"]) for p in P])
            o = np.argsort(i)
            a = T.block_mean((x - bench)[x.index > d0].to_numpy(), H + 5)
            r = {"期間": h, "線": nm, "組": l0["group"], "起點": len(P), "次數": len(s), "年化": s[:, 0].mean(), "年化散布": s[:, 0].std(ddof=1), "最大回撤": s[:, 1].mean(), "最深": s[:, 1].max(), "成本每年": s[:, 2].mean(), "換手每年": s[:, 3].mean(), "贏0050次數": None,
                 "對0050每年": YR * a["mean"], "對0050下": YR * a["lo"], "對0050上": YR * a["hi"]}
            bm = [float(np.log(p["h"][h]["bench"][-1]) / (len(p["h"][h]["bench"]) / YR)) for p in P]
            r["贏0050次數"] = float(np.mean([np.log(n[-1]) / (len(n) / YR) > b for p, b in zip(P, bm) for n in p["h"][h]["lines"][nm]["nav"]]))
            if base is not None:
                c = T.block_mean((x - base)[x.index > d0].to_numpy(), H + 5)
                r |= {"對現行每年": YR * c["mean"], "對現行下": YR * c["lo"], "對現行上": YR * c["hi"]}
            v = e[o][np.isfinite(e[o])]
            r |= {"每份名單超額": float(v.mean()) if len(v) else None, "名單份數": len(v)}
            rows.append(r)
        b5 = [np.asarray(p["h"][h]["bench"], float) for p in P]                                             # 0050 也是五個起點平均，年化口徑和各線相同
        rows.append({"期間": h, "線": "0050", "組": "對照", "年化": float(np.mean([n[-1] ** (YR / len(n)) - 1 for n in b5])), "最大回撤": float(np.mean([1 - (n / np.maximum.accumulate(n)).min() for n in b5]))})
    return pd.DataFrame(rows)


def walk(root: Path, tag: str, phase: int, n_ctrl: int = 1000) -> None:
    """正式的逐日盲走（kosto/rc21_walk.py）：全部登錄線＋兩個簡單對照，每天 1,000 組同產業同規模的對照籃。"""
    from kosto import rc21
    A = arena(root, tag, phase)
    ids = tuple(dict.fromkeys([*K.MAIN, *rc21.candidates()]))
    t0 = time.time()
    if A.S < 250:                                                                                            # e 段：只留名單日在 2018 年底以前的
        A.S = int((pd.DatetimeIndex(A.B.sig_dates) <= LAST["e"]).sum())
    r = K.run(A, phase, n_ctrl, ids, log=lambda s: print(s, round(time.time() - t0), "秒", flush=True), keep_pool=False)
    r["br"], r["H"] = A.M.br, A.H
    pickle.dump(r, open(root / f"walk_{tag}{phase}.pkl", "wb"))


FROZEN = {"R20-CORE": None, "R20-CK": None, "R20-C": None, "R20-K": None, "R20-NINE": None, "R20-DEV": None, "R22-S": None, "R22-SM": None, "R22-M": None, "R22-L": None, "R22-LP": None, "R23-M": None,
          "X-M": {"mid": {"t_rs120": .12, "t_mom120x20": .08, "t_high252": .07, "f_rev_surprise": .14, "f_rev_accel": .18, "f_rev_high": .08, "f_ep": .07, "t_lowidio": .06, "q_gmstable": .05, "q_accr": .05, "q_roic": .05, "v_fcf": .05}},
          "X-L": {"long": {"t_rs120": .20, "t_mom120x20": .10, "t_high252": .10, "f_rev_surprise": .15, "f_rev_accel": .15, "f_rev_high": .05, "f_ep": .12, "f_dy": .13}}}      # 協定第 7 節，打開以前提交


def frozen(A: Arena) -> dict:
    """協定第 7 節凍結的固定權重線，寫成逐日盲走收得下的樣子。"""
    from kosto import rc20_daily as D
    out = {}
    for k, w in FROZEN.items():
        kw = dict(W.SHAPE23) if k[0] == "X" or k.startswith("R23-") else {"max_sector": W.CAP22} if k.startswith("R22-") else {}
        for h, v in (w or D.fixed_weights(k)).items():
            miss = [f for f in v if f not in A.ix]
            if miss:
                print("缺因子", k, h, miss)
            out.setdefault(h, {})[k] = {"scores": A.linear(h, {f: x for f, x in v.items() if f in A.ix}), "kw": kw, "w": v}
    return out


def unseen(root: Path, phase: int, n_ctrl: int = 1000) -> None:
    """沒看過的段（2016-01～2018-12）。固定權重線從母池夠 30 檔那天開始；現行模型要先學兩年，另外從它能開始的那天算，0050 也從同一天算。"""
    A = arena(root, "e", phase)
    d = pd.DatetimeIndex(A.B.sig_dates)
    learn = A.start                                                                                          # 名單日跑到資料結束，統計時只取 2018 年底以前的（_cut、unseen_sum）
    A.start = max(next(i for i, m in enumerate(A.Z("mid")[0]) if len(m) >= 30), int((d < "2016-01-01").sum()))
    r = K.run(A, phase, n_ctrl, (), log=lambda s: print(s, flush=True), keep_pool=False, lines=frozen(A))
    A.start = learn
    q = K.run(A, phase, n_ctrl, ("B0R",), log=lambda s: print(s, flush=True), keep_pool=False)
    pickle.dump({"fixed": r, "b0r": q, "H": A.H, "from": str(d[A.start].date())}, open(root / f"unseen{phase}.pkl", "wb"))


def _cut(s: pd.Series) -> tuple[float, float]:
    """連續帳只看到 2018 年底（名單日的最後一天），用當天的市值；後面半年是把 A 帳的 60 日走完用的。"""
    s = s[s.index <= LAST["e"]].to_numpy(float)
    return float((s[-1] / s[0]) ** (YR / max(1, len(s) - 1)) - 1), float((1 - s / np.maximum.accumulate(s)).max())


def unseen_sum(root: Path) -> pd.DataFrame:
    """協定第 5 節的判定：每份名單費後減 0050 的平均與 90% 區間、逐年、五個起點的連續帳、最大回撤、全部一起做 Holm。"""
    P = [pickle.load(open(root / f"unseen{k}.pkl", "rb")) for k in range(5)]
    HH, rows = P[0]["H"], []
    for part in ("fixed", "b0r"):
        C = pd.concat([p[part]["cohort"] for p in P], ignore_index=True)
        S = pd.concat([p[part]["stats"] for p in P], ignore_index=True)
        C = C[(C["date"] >= "2016-01-01") & (C["date"] <= LAST["e"])]
        for (h, k), c in C.groupby(["h", "model"]):
            H = HH[h]
            c = c.sort_values("date")
            x = (c[f"ret{H}"] - c[f"b{H}"]).to_numpy()
            a, m = T.block_mean(x, H + 5), T.block_mean((c[f"ret{H}"] - c[f"cm{H}"]).to_numpy(), H + 5)
            y = pd.Series(x, index=pd.DatetimeIndex(c["date"])).groupby(lambda t: t.year).mean()
            s = S[(S.h == h) & (S.model == k)]
            f = lambda m: [_cut(p[part]["nav"][f"{h}|{m}|{i}"]) for i, p in enumerate(P)]                      # noqa: E731,B023
            u, v = np.array(f(k)), np.array(f("0050"))
            rows.append({"期間": h, "線": k, "從": str(pd.Timestamp(c["date"].min()).date()), "名單份數": a["n"], "每份超額": a["mean"], "下": a.get("lo"), "上": a.get("hi"), "p": a.get("p"), "對同產業同規模": m["mean"], "對照下": m.get("lo"), "對照上": m.get("hi"),
                         **{f"{t}年": float(y.get(t, np.nan)) for t in (2016, 2017, 2018)}, "為正年數": int((y > 0).sum()), "年數": len(y), "年化": u[:, 0].mean(), "0050年化": v[:, 0].mean(), "最大回撤": u[:, 1].mean(), "0050回撤": v[:, 1].mean(), "成本每年": s["cost_yr"].mean(),
                         "贏的起點": int((u[:, 0] > v[:, 0]).sum())})
    t = pd.DataFrame(rows)
    q = T.holm({f"{r['期間']}|{r['線']}": r["p"] for _, r in t.iterrows() if r["p"] is not None and np.isfinite(r["p"])})
    t["p校正"] = [q.get(f"{r['期間']}|{r['線']}") for _, r in t.iterrows()]
    t["通過"] = [(r["下"] or -1) > 0 and r["為正年數"] >= 2 and r["贏的起點"] >= 4 and r["最大回撤"] <= r["0050回撤"] + .10 and (r["p校正"] if r["p校正"] is not None else 1) <= .10 for _, r in t.iterrows()]
    return t


def walk_sum(root: Path, tag: str) -> dict:
    from kosto import rc21_report as R
    P = [pickle.load(open(root / f"walk_{tag}{k}.pkl", "rb")) for k in range(5) if (root / f"walk_{tag}{k}.pkl").is_file()]
    out = R.summarise(P, P[0]["H"], P[0]["days"], P[0]["br"], False, 5000, print)
    f = root / f"leak_{tag}.pkl"
    if f.is_file():
        out["leak"] = pickle.load(open(f, "rb"))
        R.finalise(out, out["leak"])
    pickle.dump(out, open(root / f"walk_{tag}.pkl", "wb"))
    for h, z in out["h"].items():
        print("==", h, z["days"], "個名單日")
        for k, m in sorted(z["models"].items(), key=lambda q: -(q[1]["by"][str(z["H"])]["vs_b"].get("mean") or -9)):
            q = m["by"][str(z["H"])]
            g = lambda v: f"{100 * (q[v].get('mean') or 0):+.2f}[{100 * q[v]['lo']:+.2f},{100 * q[v]['hi']:+.2f}]" if q[v].get("lo") is not None else f"{100 * (q[v].get('mean') or 0):+.2f}[—]"      # noqa: E731
            a = m.get("account") or {}
            print(f"{m['name'][:20]:<22} 份{q['lists']} 對0050 {g('vs_b')} 名次權重 {g('vs_b_rank')} 續抱 {g('vs_b_hold')} 對照籃 {g('vs_cm')} IC {q['ic'].get('mean') or 0:+.3f} 年化 {100 * a.get('cagr', [0, 0])[1]:.0f}% 回撤 {100 * a.get('mdd', 0):.0f}% 過 {m['verdict']['passed']}/8")
    return out


if __name__ == "__main__":
    cmd, root = sys.argv[1], Path(sys.argv[2])
    if cmd == "bundle":
        bundle(root, sys.argv[3], int(sys.argv[4]))
    elif cmd == "lines":
        run_lines(root, sys.argv[3], int(sys.argv[4]), set(sys.argv[5].split("|")) if len(sys.argv) > 5 else None)
    elif cmd == "walk":
        walk(root, sys.argv[3], int(sys.argv[4]))
    elif cmd == "walksum":
        walk_sum(root, sys.argv[3])
    elif cmd == "unseen":
        unseen(root, int(sys.argv[3]))
    elif cmd == "unseensum":
        t = unseen_sum(root)
        t.to_csv(root / "unseen.csv", index=False, encoding="utf-8-sig")
        pd.set_option("display.width", 260, "display.max_columns", 40, "display.max_rows", 99)
        print(t.round(4).to_string())
    elif cmd == "mix":
        run_lines(root, sys.argv[3], int(sys.argv[4]), None, mixes, "mix", 3)
    elif cmd == "round":
        run_lines(root, sys.argv[3], int(sys.argv[4]), set(sys.argv[5].split("|")) if len(sys.argv) > 5 else None, rounds, sys.argv[6] if len(sys.argv) > 6 else "round", 3)
    elif cmd == "slow":                                                                                     # slow <資料夾> b <起點> <抱幾天>
        H_ = int(sys.argv[5])
        make = lambda A, h, mem: (A.H.__setitem__("short", H_) or slow(A, h, mem))                          # noqa: E731
        run_lines(root, sys.argv[3], int(sys.argv[4]), None, make, f"slow{H_}", 3)
    elif cmd == "sum":
        nm = sys.argv[4] if len(sys.argv) > 4 else "lines"
        t = summary(root, sys.argv[3], nm, "底座" if nm in ("mix", "round", "r15") else "B0R")
        t.to_csv(root / f"{nm}_{sys.argv[3]}.csv", index=False, encoding="utf-8-sig")
        print(t.round(3).to_string())
