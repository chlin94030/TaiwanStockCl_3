"""v3.26 巴菲特式選股的預先登錄檢驗（docs/v3.26_protocol.md；規則在看任何結果之前寫好）。

巴菲特（1930–2026）的做法拆成可以用台股資料檢驗的幾件事：
* 「用合理價格買好公司」：好公司＝股東權益報酬率（ROE）高、而且好幾季都高（持續性）、股價波動小；合理價＝盈餘殖利率（1/本益比）高。
* 「長期持有」：每季才換股一次（每 12 個換股日，約 60 個交易日）。
* 「別人恐懼時我貪婪」：0050 距一年高點跌超過 15% 時才全押，平常留兩成現金。
* 「大多數人買指數基金就好」（給家人的 90/10 建議）：九成 0050＋一成現金，只當對照。
資料限制（照實說明）：沒有負債比、自由現金流、護城河的直接資料；ROE 用證交所本益比與股價淨值比推算（PB/PE）。
門檻與 v3.23 贏 0050 研究相同（報酬多 3 個百分點、回撤少 1 個百分點、前後兩段都不能明顯變差、2/3 年份贏、自助法、BH-FDR）；
換股日平移（門檻 6）本版不做 → 就算其他門檻全過，也只標「待換股日平移確認」，不改模型。
影子模型 W13（watch.py）：中線／長線模型「不新買 ROE 持續性最低的 30%」，從 2026-12-03 起前瞻追蹤 120 個交易日。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .beat0050 import (CASH_Y, _bench, _costs, _days, _mid_model, _R, _trade_cost, bh_q, drift_returns, evaluate_series, gates,
                       mix_returns)
from .metrics import TDAYS

ROE, EP, LOWVOL = "f_roe", "f_ep", "t_lowvol"
TOP_N = 300                      # 市值前 300 大（排除太小、流動性差的股票）
PICK = 20                        # 等權 20 檔（巴菲特集中，但回測要夠分散才看得出因子效果）
EVERY = 12                       # 每 12 個換股日（約一季）才換股
PERSIST = (0, 13, 26, 39)        # ROE 持續性：現在、約 3、6、9 個月前的 ROE 百分位取最低
FEAR_IN, FEAR_OUT, CORE = 0.15, 0.05, 0.8
Q_LOW = 0.3                      # W13：母池內 ROE 持續性最低 30% 不新買
CANDS = [("BF1", "好公司合理價：ROE＋ROE 持續性＋盈餘殖利率＋低波動，市值前 300 大選 20 檔、每季換股"),
         ("BF2", "只看好公司：ROE＋ROE 持續性＋低波動（不看價格），市值前 300 大選 20 檔、每季換股"),
         ("BF3", "別人恐懼我貪婪：0050 八成＋現金兩成；0050 距一年高點 ≥15% 時全押，回到 5% 以內恢復")]
REFS = [("R0", "0050"), ("BF4", "90/10：九成 0050＋一成現金（巴菲特給家人的建議，台股版）"), ("R2", "中線模型（目前主力）")]


def _rank(x: np.ndarray) -> np.ndarray:
    """百分位名次（0～1），缺值為 NaN。"""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() >= 2:
        out[ok] = pd.Series(x[ok]).rank(pct=True).to_numpy()
    return out


def _u(B, i: int, f: str) -> np.ndarray | None:
    F = list(B.factors)
    if f not in F or i < 0:
        return None
    u = np.asarray(B.a["U"][i, :, F.index(f)], float)
    return np.where(u > 0, u / 65535.0, np.nan)


def persist(B, i: int, f: str = ROE) -> np.ndarray:
    """ROE 持續性：最近四個季點（PERSIST）的全市場百分位取最低；任一點缺值 → NaN（只用當天以前的資料）。"""
    us = [_u(B, i - k, f) for k in PERSIST]
    if any(u is None for u in us):
        return np.full(len(B.tickers), np.nan)
    return np.min(np.vstack(us), axis=0)


def pool(B, i: int, n: int = TOP_N) -> np.ndarray:
    ri = B.meta["rules"].index("MCAP")
    rk = np.asarray(B.a["RANKS"][ri][i])
    tr = np.asarray(B.a["TRADE"][i], bool)
    return np.where((rk >= 1) & (rk <= n) & tr)[0]


def score(B, i: int, cols: np.ndarray, value: bool = True) -> np.ndarray:
    """池內等權平均名次：ROE、ROE 持續性、低波動（＋盈餘殖利率）；任一缺值 → NaN（不選）。"""
    parts = [_u(B, i, ROE), persist(B, i), _u(B, i, LOWVOL)] + ([_u(B, i, EP)] if value else [])
    if any(p is None for p in parts):
        return np.full(len(cols), np.nan)
    M = np.vstack([_rank(p[cols]) for p in parts])
    return np.where(np.isfinite(M).all(0), M.mean(0), np.nan)


def picks_at(B, i: int, value: bool = True, n: int = PICK) -> np.ndarray:
    cols = pool(B, i)
    s = score(B, i, cols, value)
    ok = np.isfinite(s)
    if ok.sum() < n:
        return np.array([], int)
    return cols[ok][np.argsort(-s[ok])[:n]]


def stock_strategy(B, R, value: bool = True, start_i: int | None = None) -> tuple[pd.Series, list]:
    """每 EVERY 個換股日等權買進 PICK 檔、持有到下次（權重隨漲跌漂移），換股日收盤後生效＝隔天開盤附近執行，含手續費、稅、滑價。"""
    Rr, D = _R(B), len(B.days)
    sp = np.asarray(B.sig_pos, int)
    s0 = R.first_oos if start_i is None else start_i
    buy_c, sell_c = _costs(R.cfg)
    starts, ws, cur = [], [], []
    for i in range(s0, len(sp), EVERY):
        p = picks_at(B, i, value)
        if not len(p):
            continue
        starts.append(int(sp[i]) + 1)
        ws.append({int(j): 1.0 / len(p) for j in p})
        cur = [B.tickers[j] for j in p]
    r = drift_returns(Rr, starts, ws, D, _trade_cost(buy_c, sell_c))
    return pd.Series(r, index=_days(B)), cur


def fear_states(B, into: float = FEAR_IN, out: float = FEAR_OUT) -> pd.Series:
    """True＝恐懼（全押）。換股日收盤判斷、隔一個交易日生效；0050 含息淨值距 252 日高點 ≥ into 進入，回到 out 以內離開。"""
    b = (1 + _bench(B)).cumprod()
    dd = 1 - b / b.rolling(252, min_periods=60).max()
    days = _days(B)
    st, on = pd.Series(np.nan, index=days), False
    for p in np.asarray(B.sig_pos, int):
        x = dd.iloc[p]
        if np.isfinite(x):
            on = (x >= into) if not on else (x > out)
        if p + 2 < len(days):
            st.iloc[p + 2] = float(on)
    return st.ffill().fillna(0.0).astype(bool)


def quality_mask(R, rule: str, size: int, q: float = Q_LOW) -> np.ndarray | None:
    """W13：每個換股日，母池內 ROE 持續性最低 q 的股票不新買（只用當天以前的資料；缺值不算）。"""
    B = R.B
    if ROE not in B.factors:
        return None
    view = R.view(rule, size)
    nn = np.zeros((len(view.members), len(B.tickers)), bool)
    for i, m in enumerate(view.members):
        p = persist(B, i)[m]
        ok = np.isfinite(p)
        if ok.sum() >= 20:
            nn[i, m[ok & (p <= np.quantile(p[ok], q))]] = True
    return nn


def returns(B, R, res: dict) -> dict:
    days = _days(B)
    sp = np.asarray(B.sig_pos, int)
    s0 = int(sp[R.first_oos]) + 1
    idx = days[s0:]
    r0 = _bench(B).reindex(idx).fillna(0)
    cash = pd.Series(CASH_Y / TDAYS, index=idx)
    out, cur = {"R0": r0}, {}
    for key, val in (("BF1", True), ("BF2", False)):
        r, cur[key] = stock_strategy(B, R, val)
        out[key] = r.reindex(idx).fillna(0)
    fear = fear_states(B).reindex(idx).fillna(False)
    out["BF3"] = mix_returns([(1.0, CORE, r0), (0.0, 1 - CORE, cash)], fear)
    out["BF4"] = 0.9 * r0 + 0.1 * cash
    try:
        rule, size, v = _mid_model(R, res)
        out["R2"] = R.evaluate(rule, size, "mid", v, keep=True)["_res"].nav.pct_change().reindex(idx).fillna(0)
    except Exception:  # noqa: BLE001
        pass
    b = (1 + _bench(B)).cumprod()
    dd = float(1 - b.iloc[-1] / b.tail(252).max())
    cur["fear"] = {"on": bool(fear.iloc[-1]) if len(fear) else False, "dd": dd, "date": str(days[-1].date())}
    return {"returns": out, "current": cur, "holdout": B.sig_dates[min(R.holdout, R.S - 1)], "start": str(idx[0].date())}


def summary(R, res: dict | None = None) -> dict:
    """每日研究呼叫（選用研究）。"""
    B = R.B
    out = {"asof": str(pd.Timestamp(B.days[-1]).date()), "errors": [], "rows": [], "refs": []}
    try:
        c = returns(B, R, res or {})
        rb = c["returns"]["R0"]
        out["start"], out["holdout"], out["current"] = c["start"], str(pd.Timestamp(c["holdout"]).date()), c["current"]
        for k, nm in CANDS:
            if k in c["returns"]:
                out["rows"].append({"key": k, "name": nm, **evaluate_series(c["returns"][k], rb, c["holdout"])})
        for k, nm in REFS:
            if k in c["returns"]:
                out["refs"].append({"key": k, "name": nm, **evaluate_series(c["returns"][k], rb, c["holdout"])})
        qs = bh_q([x.get("p_one") for x in out["rows"]])
        for x, q in zip(out["rows"], qs):
            x["q"] = q
            g = gates(x)
            g["g7"] = bool(np.isfinite(q) and q <= 0.10)
            x["gates"] = g
            x["pass"] = all(bool(g.get(k)) for k in ("g1", "g2", "g3", "g4", "g5", "g7"))
        navs = pd.DataFrame({k: (1 + v).cumprod() for k, v in c["returns"].items()})
        out["nav"] = navs.iloc[::5].astype(np.float32)
    except Exception as e:  # noqa: BLE001
        out["errors"].append(f"巴菲特研究：{e}")
    w = (res or {}).get("watch") or {}
    out["watch"] = [r for r in w.get("rows", []) if r.get("key") == "W13"]
    return out
