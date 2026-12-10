"""v3.38 美股權值股 × 台股個股連動（docs/v3.38_protocol.md；只顯示，不進選股模型）。

問題：美股（特別是權值股）昨晚怎麼走，台股哪些個股明天開盤會跟？「跟多少」能不能事先算準？
做法（看結果之前寫好）：
* 美國指標＝研究資料包 WORLD 裡已對齊到「台股 T 日開盤前最後一個美股收盤」的權值股與指數（不偷看）。
* 台股＝市值前 300 大；開盤跳空（GAP）與開盤→收盤（OC）分開看。
* 訓練期 2023-01-01～2025-06-30 估係數，檢驗期 2025-07-01 起完全不用來估係數。
* 四個預先宣告的連動模型（預測台股個股開盤跳空＝β × 美股前一晚報酬，不含常數項）：
  M0 全部用費半；M1 全部用那斯達克；M2 每檔用訓練期最連動的一個美股（權值股或指數，相關最高且 β > 0）；
  M3 費半＋M2 選出的那一個（兩個變數一起估；選到費半就等於 M0）。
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
ZH = dict(HEAVY + INDEXES)
TRAIN = ("2023-01-01", "2025-06-30")
TEST_FROM = "2025-07-01"
BIG_NIGHT = 0.015
MODELS = [("M0", "全部用費半"), ("M1", "全部用那斯達克"), ("M2", "每檔用最連動的一個美股"), ("M3", "費半＋最連動的一個美股")]
SWITCH = 0.01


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


def study(B, top: int = 300, train=TRAIN, test_from: str = TEST_FROM) -> dict:
    """四個連動模型 × （開盤跳空、開盤→收盤）的檢驗期成績、選用的模型、每檔個股的連動表。"""
    keys = [k for k, _ in HEAVY + INDEXES]
    X = driver_returns(B, keys)
    if "SOX" not in X or X.shape[1] < 2:
        return {"ok": False, "why": "研究資料包沒有美股權值股資料"}
    R, GAP, OC = tw_arrays(B)
    days = pd.DatetimeIndex(B.days)
    cap = np.nan_to_num(np.asarray(B.a["CAP"][-1], float)) if "CAP" in B.a else np.nanmean(np.abs(np.nan_to_num(R)), axis=0)
    cols = np.argsort(-cap)[:top]
    tr = (days >= pd.Timestamp(train[0])) & (days <= pd.Timestamp(train[1]))
    te = days >= pd.Timestamp(test_from)
    if tr.sum() < 120 or te.sum() < 40:
        return {"ok": False, "why": f"資料不足（訓練 {int(tr.sum())} 天、檢驗 {int(te.sum())} 天）"}
    Xv = {k: X[k].to_numpy() for k in X.columns}
    avail = [k for k in keys if k in Xv]
    tick = list(B.tickers)
    out = {"ok": True, "train": train, "test_from": test_from, "n_train": int(tr.sum()), "n_test": int(te.sum()), "keys": avail}
    links = []
    preds = {y: {m: np.full((len(days), len(cols)), np.nan) for m, _ in MODELS} for y in ("gap", "oc")}
    act = {"gap": GAP[:, cols], "oc": OC[:, cols]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for c, j in enumerate(cols):
            yg = GAP[:, j]
            cors = {k: _corr(Xv[k][tr], yg[tr]) for k in avail}
            betas = {k: _ols(Xv[k][tr, None], yg[tr])[0] for k in avail}
            good = [k for k in avail if np.isfinite(cors[k]) and np.isfinite(betas[k]) and betas[k] > 0]
            best = max(good, key=lambda k: cors[k]) if good else "SOX"
            coef = {}
            for yk, Y in (("gap", GAP), ("oc", OC)):
                y = Y[:, j]
                for m, x_keys in (("M0", ["SOX"]), ("M1", ["IXIC"] if "IXIC" in Xv else ["SOX"]), ("M2", [best]),
                                  ("M3", ["SOX"] if best == "SOX" else ["SOX", best])):
                    Xm = np.column_stack([Xv[k] for k in x_keys])
                    b = _ols(Xm[tr], y[tr])
                    if yk == "gap":
                        coef[m] = (x_keys, [float(v) for v in b])
                    if np.isfinite(b).all():
                        preds[yk][m][:, c] = np.where(np.isfinite(Xm).all(axis=1), Xm @ b, np.nan)
            bg = betas.get(best, np.nan)
            boc = _ols(Xv[best][tr, None], OC[tr, j])[0]
            links.append({"ticker": tick[j], "j": int(j), "driver": best, "driver_zh": ZH.get(best, best), "beta_gap": float(bg),
                          "beta_oc": float(boc), "corr_train": float(cors.get(best, np.nan)),
                          "corr_test": _corr(Xv[best][te], yg[te]), "beta_sox": float(betas.get("SOX", np.nan)),
                          "corr_sox_train": float(cors.get("SOX", np.nan)), "coef": coef})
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
        rows.append(r)
    ev = pd.DataFrame(rows)
    out["eval"] = ev
    out["n_big"] = int(len(big))
    out["chosen"] = choose(ev)
    out["links"] = pd.DataFrame(links)
    return out


def choose(ev: pd.DataFrame, key: str = "r2_gap", step: float = SWITCH) -> str:
    """M0→M3 依序：較複雜的模型檢驗期 R² 要比目前選用的多 step 以上才換。"""
    if ev is None or not len(ev):
        return "M0"
    s = ev.set_index("model")[key]
    cur = "M0"
    for m in ("M1", "M2", "M3"):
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
    txt = (f"檢驗期（沒用來估係數的資料）選用「{dict(MODELS)[chosen]}」：開盤跳空可以解釋 {max(g, 0):.0%}"
           + (f"（只看費半 {max(base, 0):.0%}）" if chosen != "M0" and np.isfinite(base) else ""))
    if np.isfinite(o) and np.isfinite(g) and o < 0.5 * g:
        txt += f"；開盤→收盤只剩 {max(o, 0):.0%}——美股消息大多在台股開盤就反映完，開盤後追價沒有優勢。"
    elif np.isfinite(o):
        txt += f"；開盤→收盤也有 {max(o, 0):.0%}——開盤後還會延續一段，盤中也值得看美股夜盤。"
    return txt


LIVE = {"SOX": "SOXX", "IXIC": "QQQ", "GSPC": "SPY"}       # 指數用 ETF 看即時（含盤前盤後）


def live_move(chg: float, ext_chg: float) -> float:
    """最近一個正規時段的漲跌 ⊕ 之後的盤前／盤後／夜盤。"""
    c = chg if chg is not None and np.isfinite(chg) else np.nan
    e = ext_chg if ext_chg is not None and np.isfinite(ext_chg) else 0.0
    return (1 + c) * (1 + e) - 1 if np.isfinite(c) else (e if e else np.nan)
