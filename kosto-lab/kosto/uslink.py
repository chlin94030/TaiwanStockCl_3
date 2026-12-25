"""v3.38 美股權值股 × 台股個股連動（docs/v3.38_protocol.md；只顯示，不進選股模型）。

問題：美股（特別是權值股）昨晚怎麼走，台股哪些個股明天開盤會跟？「跟多少」能不能事先算準？
做法（看結果之前寫好）：
* 美國指標＝研究資料包 WORLD 裡已對齊到「台股 T 日開盤前最後一個美股收盤」的權值股與指數（不偷看）。
* 台股＝市值前 300 大；開盤跳空（GAP）與開盤→收盤（OC）分開看。
* 訓練期 2023-01-01～2025-06-30 估係數，檢驗期 2025-07-01 起完全不用來估係數。
* 四個預先宣告的連動模型（預測台股個股開盤跳空＝β × 美股前一晚報酬，不含常數項）：
  M0 全部用費半；M1 全部用那斯達克；M2 每檔用訓練期最連動的一個美股（權值股或指數，相關最高且 β > 0）；
  M3 費半＋M2 選出的那一個（兩個變數一起估；選到費半就等於 M0）。
* v3.49.7（RC14 第 9 頁）：母池只用「訓練期最後一天」當時的市值，之後的市值不能改寫歷史樣本；模型在選擇期挑，成績只報之後沒看過的檢驗期；
  負的 R² 照實顯示；費半與 SOXX、那斯達克與 QQQ 是不同商品，有歷史就分開估，沒有就標「近似」，不假裝相同。
* v3.49.8（RC15 第 10、13 頁與 3.49.8 規格第 2.2 節）：
  - 母池真的用市值（MCAP）。以前註解寫市值、程式讀的是 20 日平均成交額（CAP），高周轉的題材股會擠掉大型股。查詢日早於第一筆市值就拒絕，不拿未來第一列代替。
  - 每檔從 28 個美國變數挑相關最高的一個，300 檔合計約 8,400 次比較 → 附 Benjamini–Hochberg 錯誤發現率 5% 之後還剩幾檔。
  - 新增 M4：驅動變數事先依產業指定（CORE），不從資料挑；係數向同產業平均收縮（經驗貝氏）。選擇期由 6 個月延長為 12 個月。
  - 成績多列「相對 0050 的跳空」與平均絕對誤差（基點），以及每檔是不是真的比只看費半好；開盤前的預測要先封存（kosto.gapcast），事後才評分。
* 檢驗期指標：合併 R²（1 − Σ(實際−預測)² ÷ Σ實際²）、預測與實際的相關、
  「大夜晚」（費半 |漲跌| ≥ 1.5%）每天的橫斷面等級相關（哪些股票跳得多）平均。
* 選用規則：依 M0→M3 的順序，較複雜的模型檢驗期 R² 要比目前選用的多 0.01 以上才換；選出的模型用在「明天開盤預估」。
* 同一套也算開盤→收盤（OC），用來看美股消息是不是開盤就反映完（預期 OC 的 R² 接近 0）。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from .xmarket import driver_returns, tw_arrays

HEAVY = [("NVDA", "輝達"), ("AAPL", "蘋果"), ("MSFT", "微軟"), ("GOOGL", "Alphabet"), ("AMZN", "亞馬遜"), ("META", "Meta"),
         ("AVGO", "博通"), ("TSLA", "特斯拉"), ("TSM", "台積電 ADR"), ("AMD", "超微"), ("MU", "美光"), ("QCOM", "高通"),
         ("ASML", "艾司摩爾"), ("AMAT", "應用材料"), ("LRCX", "科林研發"), ("KLAC", "科磊"), ("ARM", "安謀"), ("INTC", "英特爾"),
         ("SMCI", "美超微"), ("DELL", "戴爾"), ("ANET", "Arista"), ("VRT", "Vertiv"), ("COHR", "Coherent")]
INDEXES = [("SOX", "費城半導體"), ("IXIC", "那斯達克"), ("GSPC", "標普 500")]
ETFS = [("SOXX", "費半 ETF"), ("QQQ", "那斯達克 100 ETF")]        # 有歷史收盤時另外估，不沿用指數係數
ZH = dict(HEAVY + INDEXES + ETFS)
TRAIN = ("2023-01-01", "2024-06-30")       # 估係數（v3.49.8：選擇期由 6 個月改 12 個月，訓練期相應縮短）
SELECT = ("2024-07-01", "2025-06-30")      # 挑模型（M0～M4），用訓練期係數
TEST_FROM = "2025-07-01"                   # 只報成績；係數用訓練＋選擇期重估，模型不再更換
BIG_NIGHT = 0.015
MODELS = [("M0", "全部用費半"), ("M1", "全部用那斯達克"), ("M2", "每檔用最連動的一個美股"), ("M3", "費半＋最連動的一個美股"),
          ("M4", "費半＋產業事先指定的美股，係數向同產業收縮")]
SWITCH = 0.01
# 事前依供應鏈關係指定、不看資料（產業鏈族群名稱裡的關鍵字 → 美股）；沒有對應的產業只用費半
CORE = [("半導體", "TSM"), ("電腦", "NVDA"), ("通信網路", "AVGO"), ("光電", "AAPL"), ("電子零組件", "NVDA"), ("被動元件", "AAPL"), ("連接器", "NVDA"), ("其他電子", "NVDA"), ("軟體", "MSFT"), ("電子商務", "AMZN"), ("汽車", "TSLA")]


def core_of(group: str) -> str | None:
    return next((k for w, k in CORE if w in str(group)), None)


def fdr(p: np.ndarray, q: float = 0.05) -> np.ndarray:
    """Benjamini–Hochberg：回傳哪些檢定在錯誤發現率 q 之下仍然成立。"""
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    out = np.zeros(len(p), bool)
    if not ok.any():
        return out
    ix = np.flatnonzero(ok)
    o = ix[np.argsort(p[ix], kind="stable")]
    m = len(o)
    hit = np.flatnonzero(p[o] <= q * np.arange(1, m + 1) / m)
    if len(hit):
        out[o[: hit[-1] + 1]] = True
    return out


def corr_p(r: float, n: int) -> float:
    """相關係數的雙尾 p 值（Fisher z 近似）。"""
    if not np.isfinite(r) or n < 10:
        return float("nan")
    import math
    return math.erfc(abs(math.atanh(min(0.999999, max(-0.999999, r)))) * math.sqrt(n - 3) / math.sqrt(2))


def shrink(b: np.ndarray, se: np.ndarray, groups) -> np.ndarray:
    """經驗貝氏：每檔係數向同產業平均收縮，收縮比例由「同產業真正的差異」與「估計誤差」決定。同產業不足 4 檔時向全體平均收縮。"""
    b, se = np.asarray(b, float), np.asarray(se, float)
    out = b.copy()
    g = np.asarray(groups, dtype=object)
    good = np.isfinite(b) & np.isfinite(se) & (se > 0)
    if good.sum() < 4:
        return out
    for k in dict.fromkeys(g.tolist()):
        m = good & (g == k)
        ref = m if m.sum() >= 4 else good
        w = 1 / se[ref] ** 2
        mu = float((w * b[ref]).sum() / w.sum())
        tau2 = max(0.0, float(np.var(b[ref], ddof=1)) - float(np.mean(se[ref] ** 2)))
        out[m] = mu + (b[m] - mu) * tau2 / (tau2 + se[m] ** 2)
    return out


def _ols_se(X: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    k = X.shape[1]
    if ok.sum() < 60:
        return np.full(k, np.nan), np.full(k, np.nan)
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    e = y[ok] - X[ok] @ b
    V = np.linalg.pinv(X[ok].T @ X[ok]) * float(e @ e) / max(int(ok.sum()) - k, 1)
    return b, np.sqrt(np.clip(np.diag(V), 0, None))


def _ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    """不含常數項的最小平方（X：[n, k]）；資料不足回傳 NaN。"""
    ok = np.isfinite(y) & np.isfinite(X).all(axis=1)
    if ok.sum() < 60:
        return np.full(X.shape[1], np.nan)
    b, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    return b


def _corr(x, y) -> float:
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 30 or np.nanstd(x[ok]) == 0 or np.nanstd(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(x[ok], y[ok])[0, 1])


def _r2(pred: np.ndarray, y: np.ndarray) -> float:
    ok = np.isfinite(pred) & np.isfinite(y)
    if ok.sum() < 30:
        return np.nan
    den = float((y[ok] ** 2).sum())
    return float(1 - ((y[ok] - pred[ok]) ** 2).sum() / den) if den > 0 else np.nan


def _rank_ic(P: np.ndarray, Y: np.ndarray, rows: np.ndarray) -> float:
    vals = []
    for t in rows:
        p, y = P[t], Y[t]
        ok = np.isfinite(p) & np.isfinite(y)
        if ok.sum() >= 20:
            a, b = pd.Series(p[ok]).rank(), pd.Series(y[ok]).rank()
            if a.std() > 0 and b.std() > 0:
                vals.append(float(np.corrcoef(a, b)[0, 1]))
    return float(np.mean(vals)) if vals else np.nan


def universe_at(B, day, top: int) -> np.ndarray:
    """day 當天（含）以前最近一個換股日的市值前 top 檔（只收市值大於 0 的）。沒有更早的市值 → LookupError，不拿未來的第一列代替。"""
    if "MCAP" not in B.a:
        raise LookupError("資料包沒有市值（MCAP），不能用成交額代替")
    A = np.asarray(B.a["MCAP"], float)
    sd = pd.DatetimeIndex(B.sig_dates)
    if len(sd) != len(A):
        raise LookupError("市值的日期數和換股日對不上")
    k = int(sd.searchsorted(pd.Timestamp(day), "right")) - 1
    if k < 0:
        raise LookupError(f"{pd.Timestamp(day).date()} 以前沒有市值資料（第一筆是 {sd[0].date()}）")
    v = np.nan_to_num(A[k])
    o = np.argsort(-v, kind="stable")
    return o[v[o] > 0][:top]


def study(B, top: int = 300, train=TRAIN, test_from: str = TEST_FROM, select=SELECT) -> dict:
    """四個連動模型 × （開盤跳空、開盤→收盤）：訓練期估係數 → 選擇期挑模型 → 檢驗期只報成績；每檔個股的連動表。"""
    keys = [k for k, _ in HEAVY + INDEXES + ETFS]
    X = driver_returns(B, keys)
    if "SOX" not in X or X.shape[1] < 2:
        return {"ok": False, "why": "研究資料包沒有美股權值股資料"}
    R, GAP, OC = tw_arrays(B)
    days = pd.DatetimeIndex(B.days)
    try:
        cols = universe_at(B, train[1], top)
    except LookupError as e:
        return {"ok": False, "why": str(e)}
    tr = (days >= pd.Timestamp(train[0])) & (days <= pd.Timestamp(train[1]))
    se = (days >= pd.Timestamp(select[0])) & (days <= pd.Timestamp(select[1]))
    te = days >= pd.Timestamp(test_from)
    fin = tr | se                                                  # 定案係數用訓練＋選擇期
    if tr.sum() < 120 or se.sum() < 20 or te.sum() < 40:
        return {"ok": False, "why": f"資料不足（訓練 {int(tr.sum())} 天、選擇 {int(se.sum())} 天、檢驗 {int(te.sum())} 天）"}
    Xv = {k: X[k].to_numpy() for k in X.columns}
    avail = [k for k in keys if k in Xv]
    tick = list(B.tickers)
    out = {"ok": True, "train": train, "select": select, "test_from": test_from, "n_train": int(tr.sum()), "n_select": int(se.sum()), "n_test": int(te.sum()), "keys": avail,
           "universe_asof": train[1]}
    links = []
    preds = {y: {m: np.full((len(days), len(cols)), np.nan) for m, _ in MODELS} for y in ("gap", "oc")}
    presel = {m: np.full((len(days), len(cols)), np.nan) for m, _ in MODELS}
    act = {"gap": GAP[:, cols], "oc": OC[:, cols]}
    from .benchwin import arrays as _bw
    bgap = np.asarray(_bw(B)["gap"], float) if "BENCH" in B.a else np.full(len(days), np.nan)
    grp = list(B.meta.get("groups") or [""] * len(tick)) if getattr(B, "meta", None) else [""] * len(tick)
    pv = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c, j in enumerate(cols):
            yg = GAP[:, j]
            cors = {k: _corr(Xv[k][tr], yg[tr]) for k in avail}
            betas = {k: _ols(Xv[k][tr, None], yg[tr])[0] for k in avail}
            pv += [corr_p(cors[k], int((np.isfinite(Xv[k][tr]) & np.isfinite(yg[tr])).sum())) for k in avail]
            good = [k for k in avail if np.isfinite(cors[k]) and np.isfinite(betas[k]) and betas[k] > 0]
            best = max(good, key=lambda k: cors[k]) if good else "SOX"
            coef = {}
            for yk, Y in (("gap", GAP), ("oc", OC)):
                y = Y[:, j]
                for m, x_keys in (("M0", ["SOX"]), ("M1", ["IXIC"] if "IXIC" in Xv else ["SOX"]), ("M2", [best]),
                                  ("M3", ["SOX"] if best == "SOX" else ["SOX", best])):
                    Xm = np.column_stack([Xv[k] for k in x_keys])
                    b0, b = _ols(Xm[tr], y[tr]), _ols(Xm[fin], y[fin])
                    if yk == "gap":
                        coef[m] = (x_keys, [float(v) for v in b])
                        if np.isfinite(b0).all():
                            presel[m][:, c] = np.where(np.isfinite(Xm).all(axis=1), Xm @ b0, np.nan)
                    if np.isfinite(b).all():
                        preds[yk][m][:, c] = np.where(np.isfinite(Xm).all(axis=1), Xm @ b, np.nan)
            bg = betas.get(best, np.nan)
            boc = _ols(Xv[best][tr, None], OC[tr, j])[0]
            links.append({"ticker": tick[j], "j": int(j), "driver": best, "driver_zh": ZH.get(best, best), "beta_gap": float(bg),
                          "beta_oc": float(boc), "corr_train": float(cors.get(best, np.nan)),
                          "corr_test": _corr(Xv[best][te], yg[te]), "beta_sox": float(betas.get("SOX", np.nan)),
                          "corr_sox_train": float(cors.get("SOX", np.nan)), "coef": coef, "group": grp[j]})
        _core_model(links, cols, Xv, GAP, OC, tr, fin, grp, avail, preds, presel)
        sig = fdr(np.array(pv)).reshape(len(links), len(avail)) if links else np.zeros((0, 0), bool)
        for q, x in enumerate(links):
            x["fdr_ok"] = bool(sig[q, avail.index(x["driver"])]) if x["driver"] in avail else False
    te_rows = np.where(te)[0]
    big = te_rows[np.abs(np.nan_to_num(Xv["SOX"][te_rows])) >= BIG_NIGHT]
    rows = []
    for m, zh in MODELS:
        r = {"model": m, "zh": zh}
        for yk in ("gap", "oc"):
            P, Y = preds[yk][m][te_rows], act[yk][te_rows]
            r[f"r2_{yk}"] = _r2(P.ravel(), Y.ravel())
            r[f"corr_{yk}"] = _corr(P.ravel(), Y.ravel())
            r[f"ric_{yk}"] = _rank_ic(preds[yk][m], act[yk], big)
        r.update(_gap_error(preds["gap"], m, act["gap"], bgap, te_rows))
        rows.append(r)
    ev = pd.DataFrame(rows)
    sr = np.where(se)[0]
    sel = pd.DataFrame([{"model": m, "r2_gap": _r2(presel[m][sr].ravel(), act["gap"][sr].ravel())} for m, _ in MODELS])
    out["eval"], out["select_eval"] = ev, sel
    out["n_big"] = int(len(big))
    out["screen"] = {"tests": len(pv), "false_if_none_real": 0.05 * len(pv), "fdr_kept": int(sig.sum()) if len(links) else 0, "stocks_kept": int(sum(x["fdr_ok"] for x in links)), "stocks": len(links)}
    out["chosen"] = choose(sel)                                    # 只看選擇期；檢驗期成績不能回頭換模型
    out["links"] = pd.DataFrame(links)
    return out


def _core_model(links, cols, Xv, GAP, OC, tr, fin, grp, avail, preds, presel) -> None:
    """M4：每檔用「費半＋產業事先指定的美股」，兩段各估一次（訓練期給選擇期用；訓練＋選擇期給檢驗期用），係數向同產業收縮。"""
    g = [grp[j] for j in cols]
    keys = [["SOX"] + ([core_of(x)] if core_of(x) in avail else []) for x in g]
    for rows, yk, Y, store in ((tr, "gap", GAP, presel["M4"]), (fin, "gap", GAP, preds["gap"]["M4"]), (fin, "oc", OC, preds["oc"]["M4"])):
        b, se = np.full((len(cols), 2), np.nan), np.full((len(cols), 2), np.nan)
        for c, j in enumerate(cols):
            v, s = _ols_se(np.column_stack([Xv[k] for k in keys[c]])[rows], Y[rows, j])
            b[c, : len(v)], se[c, : len(v)] = v, s
        lab = [f"{x}|{'+'.join(k)}" for x, k in zip(g, keys)]
        for q in range(2):
            b[:, q] = shrink(b[:, q], se[:, q], lab)
        for c in range(len(cols)):
            Xm, bb = np.column_stack([Xv[k] for k in keys[c]]), b[c, : len(keys[c])]
            if np.isfinite(bb).all():
                store[:, c] = np.where(np.isfinite(Xm).all(axis=1), Xm @ bb, np.nan)
            if rows is fin and yk == "gap":
                links[c]["coef"]["M4"] = (keys[c], [float(x) for x in bb])


def _gap_error(P: dict, m: str, Y: np.ndarray, bgap: np.ndarray, rows: np.ndarray) -> dict:
    """檢驗期跳空的平均絕對誤差（基點）：絕對跳空，以及扣掉 0050 之後的相對跳空（預測值也扣掉當天全體預測的平均）；better＝比只看費半誤差小的檔數比例。"""
    a, y = P[m][rows], Y[rows]
    e0, e1 = np.abs(P["M0"][rows] - y), np.abs(a - y)
    both = np.isfinite(e0) & np.isfinite(e1)
    n = both.sum(0)
    ok = n >= 30
    d = np.array([(e0[both[:, c], c] - e1[both[:, c], c]).mean() if ok[c] else np.nan for c in range(a.shape[1])])
    rel, bg = y - bgap[rows, None], bgap[rows]
    fa = np.isfinite(a)
    pr = a - (np.where(fa, a, 0).sum(1) / np.where(fa.any(1), fa.sum(1), np.nan))[:, None]
    er = np.abs(pr - rel)
    er0 = np.abs(rel)                                                                          # 相對跳空的基準：直接猜 0
    f = np.isfinite(er) & np.isfinite(er0) & np.isfinite(bg)[:, None]
    return {"mae_gap_bp": float(e1[both].mean() * 1e4) if both.any() else np.nan, "gain_vs_sox_bp": float(np.nanmean(d) * 1e4) if ok.any() else np.nan,
            "better_share": float((d[ok] > 0).mean()) if ok.any() else np.nan, "mae_rel_bp": float(er[f].mean() * 1e4) if f.any() else np.nan,
            "gain_rel_vs_zero_bp": float((er0[f] - er[f]).mean() * 1e4) if f.any() else np.nan}


def choose(ev: pd.DataFrame, key: str = "r2_gap", step: float = SWITCH) -> str:
    """M0→M3 依序：較複雜的模型在「選擇期」的 R² 要比目前選用的多 step 以上才換。"""
    if ev is None or not len(ev):
        return "M0"
    s = ev.set_index("model")[key]
    cur = "M0"
    for m in ("M1", "M2", "M3", "M4"):
        if m in s and np.isfinite(s[m]) and (not np.isfinite(s.get(cur, np.nan)) or s[m] >= s[cur] + step):
            cur = m
    return cur


def expected_gap(links: pd.DataFrame, moves: dict, chosen: str = "M2") -> pd.DataFrame:
    """美股前一晚（含夜盤到現在）的漲跌 moves={key: 報酬} → 每檔台股用選用模型的訓練期係數預估開盤跳空。"""
    if links is None or not len(links):
        return pd.DataFrame()
    t = links.copy()
    exp, via = [], []
    for _, r in t.iterrows():
        ks, bs = (r.get("coef") or {}).get(chosen, ([], []))
        xs = [moves.get(k, np.nan) for k in ks]
        exp.append(float(np.dot(bs, xs)) if ks and np.isfinite(bs).all() and np.isfinite(xs).all() else np.nan)
        via.append("＋".join(ZH.get(k, k) for k in ks))
    t["exp_gap"], t["via"] = exp, via
    return t


def heavy_table(links: pd.DataFrame, key: str, n: int = 5, min_corr: float = 0.15) -> pd.DataFrame:
    """某一檔美股權值股：台股中「最連動的美股就是它」且訓練期相關夠高的個股（依相關排序）。"""
    if links is None or not len(links):
        return pd.DataFrame()
    t = links[(links["driver"] == key) & (links["corr_train"] >= min_corr)]
    return t.sort_values("corr_train", ascending=False).head(n)


def verdict(ev: pd.DataFrame, chosen: str) -> str:
    """一句話：連動能事先算準多少、開盤後還剩多少。"""
    if ev is None or not len(ev):
        return ""
    s = ev.set_index("model")
    g, o = s.loc[chosen, "r2_gap"], s.loc[chosen, "r2_oc"]
    base = s.loc["M0", "r2_gap"]
    txt = (f"檢驗期（沒用來估係數、也沒用來挑模型的資料）「{dict(MODELS)[chosen]}」：開盤跳空的 R² {g:+.1%}"
           + (f"（只看費半 {base:+.1%}）" if chosen != "M0" and np.isfinite(base) else ""))
    if np.isfinite(g) and g <= 0:
        return txt + "——比直接猜 0 還差，這組係數不能用來預估開盤。"
    if np.isfinite(o) and o <= 0:
        txt += f"；開盤→收盤的 R² {o:+.1%}，比直接猜 0 還差——美股消息在開盤就反映完，開盤後追價沒有優勢。"
    elif np.isfinite(o) and np.isfinite(g) and o < 0.5 * g:
        txt += f"；開盤→收盤只剩 {o:+.1%}——美股消息大多在台股開盤就反映完，開盤後追價沒有優勢。"
    elif np.isfinite(o):
        txt += f"；開盤→收盤也有 {o:+.1%}（統計上的延續，未扣交易成本）。"
    return txt


LIVE = {"SOX": "SOXX", "IXIC": "QQQ", "GSPC": "SPY"}       # 指數用 ETF 看即時（含盤前盤後）
PROXY_OF = {"SOX": "SOXX", "IXIC": "QQQ", "GSPC": "SPY"}   # v3.49.8 補上標普：以前 SPY 的即時漲跌乘上指數係數沒有標近似


def is_proxy(key: str, keys_available=()) -> bool:
    """用 ETF 的即時漲跌乘上指數的係數＝近似。係數本身就是用 ETF 歷史估的才不算。"""
    return key in PROXY_OF and PROXY_OF[key] not in set(keys_available or ())


def live_move(chg: float, ext_chg: float) -> float:
    """最近一個正規時段的漲跌 ⊕ 之後的盤前／盤後／夜盤。"""
    c = chg if chg is not None and np.isfinite(chg) else np.nan
    e = ext_chg if ext_chg is not None and np.isfinite(ext_chg) else 0.0
    return (1 + c) * (1 + e) - 1 if np.isfinite(c) else (e if e else np.nan)
