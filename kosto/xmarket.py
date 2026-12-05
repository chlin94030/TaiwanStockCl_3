"""v3.31 台美即時連動＋消息→股價換算（只做顯示、試算與前瞻紀錄，不改選股模型）。

為什麼這樣做（整體思考）：
1. 消息本身很難直接量化（同一則「輝達財報」可能利多也可能利空），但「市場對消息的第一個反應」可以：
   最直接受影響的美股（輝達、台積電 ADR、超微、博通、美光、費半／那斯達克）漲跌多少，就是這則消息的「衝擊大小」。
2. 2026-12-07（台北週一）起美股 Nasdaq／NYSE Arca 夜盤 21:00～03:55（美東）＝台北冬令 10:00～16:55，和台股 10:00～13:30 重疊：
   消息在台股盤中發生時，美股會「同時」反應，不必等到隔天開盤。
3. 衝擊 → 台股：用歷史資料估每個細族群（與個股）對美股指標的傳導係數 β，分成
   開盤跳空、開盤到收盤、當天、隔天、之後 5 日 → 「預期漲跌幅＝β × 衝擊」，80% 區間＝±1.28 × 殘差標準差，上漲機率＝常態近似。
   也看「大消息」（|衝擊| ≥ 3%）是不是傳導更強或隔天回吐（非線性）。
4. 盤中即時：預期（美股前一晚＋夜盤到現在）vs 台股實際（證交所即時）→ 超前／同步／落後。
   落後＝「可能補漲／補跌」只是觀察（歷史上美股前一晚的訊號大多在台股開盤就反映完），12/07 起每天記錄，
   依 docs/v3.31_protocol.md 預先寫好的方法檢驗「夜盤漲跌能不能改善台股當天預測」，滿 60 個交易日才判斷。
資料：研究資料包 WORLD（台股 T 日開盤前最後一個美股收盤，不偷看）、R（日報酬）、OC（開盤到收盤）；
即時：美股＝Yahoo（含盤前盤後與夜盤，Yahoo 沒有夜盤時用那斯達克期貨），台股＝證交所即時（QuoteHub）。
"""
from __future__ import annotations

import functools
import math
import warnings

import numpy as np
import pandas as pd


def _quiet(fn):
    """空的族群、零變異的個股會讓 numpy 發 RuntimeWarning（結果已處理成 NaN）→ 在這裡靜音，不影響其他程式。"""
    @functools.wraps(fn)
    def wrap(*a, **k):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(*a, **k)
    return wrap

DRIVERS = [("NVDA", "輝達"), ("TSM", "台積電 ADR"), ("AMD", "超微"), ("AVGO", "博通"), ("MU", "美光"), ("SOX", "費城半導體"),
           ("IXIC", "那斯達克")]
LIVE_SYM = {"NVDA": "NVDA", "TSM": "TSM", "AMD": "AMD", "AVGO": "AVGO", "MU": "MU", "SOX": "SOXX", "IXIC": "QQQ"}   # 夜盤可交易的代理（指數用 ETF）
HORIZONS = [("gap", "開盤"), ("oc", "開盤→收盤"), ("day", "當天"), ("next", "隔天"), ("d5", "5 日")]
Z80 = 1.2816
BIG = 0.03
NEWS_MAP = [   # 消息類型 → 用哪一個美股反應來量化（台股盤中看夜盤、盤後看美股正規時段）
    ("輝達財報、AI 晶片、黃仁勳發言、GTC", "NVDA", "AI 伺服器、散熱、電源、CoWoS"),
    ("台積電法說、先進製程、ADR 異動", "TSM", "晶圓代工、設備、廠務、封測"),
    ("超微／博通新品、ASIC 訂單、雲端自研晶片", "AVGO", "ASIC、網通、高速傳輸"),
    ("記憶體報價、HBM、美光財報", "MU", "記憶體、模組、記憶體控制 IC"),
    ("出口管制、關稅、半導體類股整體", "SOX", "半導體上中下游"),
    ("利率、通膨、Fed、美國景氣、科技股整體", "IXIC", "大型電子、權值股"),
]


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def world_frame(B) -> pd.DataFrame:
    keys = list(B.meta.get("world_keys") or [])
    if "WORLD" not in B.a or not keys:
        return pd.DataFrame(index=pd.DatetimeIndex(B.days))
    return pd.DataFrame(np.asarray(B.a["WORLD"], float), index=pd.DatetimeIndex(B.days), columns=keys)


def driver_returns(B, keys=None) -> pd.DataFrame:
    """每個台股交易日 T：美國指標「前一晚」報酬（WORLD 已對齊到 T 開盤前最後一個美股收盤）；沒有新收盤（美國假日）＝NaN。"""
    W = world_frame(B)
    keys = [k for k, _ in DRIVERS] if keys is None else list(keys)
    out = {}
    for k in keys:
        if k in W:
            s = W[k].ffill()
            r = s / s.shift(1) - 1
            out[k] = r.where((r != 0) & (r.abs() < 0.3))
    return pd.DataFrame(out, index=W.index)


def tw_arrays(B):
    """台股日報酬（當天、開盤跳空、開盤到收盤），去掉異常值。"""
    R = np.asarray(B.a["R"], float)
    OC = np.asarray(B.a["OC"], float) if "OC" in B.a else np.full_like(R, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        GAP = np.where(np.isfinite(OC), (1 + R) / (1 + OC) - 1, np.nan)
    R = np.where(np.abs(R) < 0.5, R, np.nan)
    GAP = np.where(np.abs(GAP) < 0.105, GAP, np.nan)
    OC = np.where(np.abs(OC) < 0.2, OC, np.nan)
    return R, GAP, OC


def horizon_series(y_day: np.ndarray, y_gap: np.ndarray, y_oc: np.ndarray) -> dict:
    """一條日報酬 → 各期間：開盤、開盤→收盤、當天、隔天、5 日（當天起連續 5 個交易日，複利）。"""
    n = len(y_day)
    nxt = np.full(n, np.nan)
    nxt[:-1] = y_day[1:]
    d5 = np.full(n, np.nan)
    lg = np.log1p(np.where(np.isfinite(y_day), y_day, 0.0))
    ok = np.isfinite(y_day).astype(float)
    cs, co = np.concatenate([[0], np.cumsum(lg)]), np.concatenate([[0], np.cumsum(ok)])
    for t in range(n - 4):
        if co[t + 5] - co[t] >= 4:
            d5[t] = math.expm1(cs[t + 5] - cs[t])
    return {"gap": y_gap, "oc": y_oc, "day": y_day, "next": nxt, "d5": d5}


def _fit(x: np.ndarray, y: np.ndarray, min_n: int = 60) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < min_n:
        return {"beta": np.nan, "alpha": np.nan, "sd": np.nan, "t": np.nan, "corr": np.nan, "n": n}
    xv, yv = x[ok], y[ok]
    vx = np.var(xv, ddof=1)
    if vx <= 0:
        return {"beta": np.nan, "alpha": np.nan, "sd": np.nan, "t": np.nan, "corr": np.nan, "n": n}
    b = float(np.cov(xv, yv)[0, 1] / vx)
    a = float(yv.mean() - b * xv.mean())
    res = yv - a - b * xv
    sd = float(np.std(res, ddof=2))
    se = sd / math.sqrt(vx * (n - 1)) if sd > 0 else np.nan
    return {"beta": b, "alpha": a, "sd": sd, "t": b / se if se and np.isfinite(se) and se > 0 else np.nan,
            "corr": float(np.corrcoef(xv, yv)[0, 1]), "n": n}


FROZEN = "2026-12-04"          # 前瞻檢驗用的固定係數：只用到這一天的資料（docs/v3.31_protocol.md）


@_quiet
def transmission(B, groups: dict, keys=None, since: str = "2023-01-01", min_n: int = 120, until: str | None = None) -> pd.DataFrame:
    """每個細族群 × 美國指標 × 期間：β、殘差、t、相關、樣本數；另附大消息（|衝擊| ≥ 3%）的平均反應。until＝只用到這一天（前瞻檢驗固定係數）。"""
    X = driver_returns(B, keys)
    if X.shape[1] == 0:
        return pd.DataFrame()
    days = pd.DatetimeIndex(B.days)
    sel = days >= pd.Timestamp(since)
    if until is not None:
        sel &= days <= pd.Timestamp(until)
    R, GAP, OC = tw_arrays(B)
    rows = []
    for g, js in groups.items():
        js = [j for j in js if 0 <= j < R.shape[1]]
        if not js:
            continue
        with np.errstate(invalid="ignore"):
            yd = np.nanmean(R[:, js], axis=1)
            yg = np.nanmean(GAP[:, js], axis=1)
            yo = np.nanmean(OC[:, js], axis=1)
        H = horizon_series(yd, yg, yo)
        for k in X.columns:
            x = X[k].to_numpy()
            xs = np.where(sel, x, np.nan)
            row = {"group": g, "driver": k, "n_members": len(js)}
            for h, _ in HORIZONS:
                f = _fit(xs, H[h], min_n)
                row.update({f"b_{h}": f["beta"], f"a_{h}": f["alpha"], f"sd_{h}": f["sd"], f"t_{h}": f["t"], f"c_{h}": f["corr"]})
                big = np.isfinite(xs) & (np.abs(xs) >= BIG) & np.isfinite(H[h])
                row[f"big_{h}"] = float(np.mean(H[h][big] * np.sign(xs[big]))) if big.sum() >= 5 else np.nan   # 大消息：順著衝擊方向的平均反應
            row["n"] = int((np.isfinite(xs) & np.isfinite(H["day"])).sum())
            row["n_big"] = int((np.isfinite(xs) & (np.abs(xs) >= BIG)).sum())
            rows.append(row)
    out = pd.DataFrame(rows)
    return out


def best_driver(trans: pd.DataFrame) -> pd.DataFrame:
    """每個族群最連動的美國指標（當天相關最高、β 為正）。"""
    if trans is None or not len(trans):
        return pd.DataFrame()
    t = trans[trans["b_day"] > 0].copy()
    t = t.sort_values("c_day", ascending=False).drop_duplicates("group")
    return t.sort_values("c_day", ascending=False).reset_index(drop=True)


def timing_profile(trans: pd.DataFrame, driver: str, min_corr: float = 0.15) -> dict:
    """消息反應的時間軸（只看和這個指標連動明顯的族群）：5 日總反應中，開盤反映多少、盤中、隔天、之後 3 天。"""
    t = trans[(trans["driver"] == driver) & (trans["c_day"] >= min_corr)] if len(trans) else trans
    if not len(t):
        return {}
    b = {h: float(t[f"b_{h}"].median()) for h, _ in HORIZONS}
    tot = b["d5"] if np.isfinite(b["d5"]) and abs(b["d5"]) > 1e-9 else np.nan
    rest = b["d5"] - b["day"] - b["next"] if np.isfinite(tot) else np.nan
    share = {"開盤": b["gap"] / tot, "盤中": b["oc"] / tot, "隔天": b["next"] / tot, "之後 3 天": rest / tot} if np.isfinite(tot) else {}
    big = {h: float(t[f"big_{h}"].median()) for h, _ in HORIZONS if f"big_{h}" in t}
    return {"n_groups": int(len(t)), "beta": b, "share": share, "big": big}


def translate(row: dict | pd.Series, shock: float) -> dict:
    """衝擊 shock（美國指標漲跌）→ 族群各期間：預期漲跌、80% 區間、上漲機率。"""
    out = {}
    for h, _ in HORIZONS:
        b, a, sd = _f(row.get(f"b_{h}")), _f(row.get(f"a_{h}")), _f(row.get(f"sd_{h}"))
        if not np.isfinite(b):
            out[h] = {"exp": np.nan, "lo": np.nan, "hi": np.nan, "p_up": np.nan}
            continue
        e = (a if np.isfinite(a) else 0.0) + b * shock
        s = sd if np.isfinite(sd) and sd > 0 else np.nan
        out[h] = {"exp": e, "lo": e - Z80 * s if np.isfinite(s) else np.nan, "hi": e + Z80 * s if np.isfinite(s) else np.nan,
                  "p_up": 0.5 * (1 + math.erf(e / (s * math.sqrt(2)))) if np.isfinite(s) else np.nan}
    return out


def direction_text(p_up: float, exp: float) -> str:
    if not np.isfinite(p_up):
        return "–"
    if p_up >= 0.65:
        return "偏漲"
    if p_up <= 0.35:
        return "偏跌"
    return "方向不明"


@_quiet
def stock_links(B, keys=None, top: int = 300, days: int = 500, min_n: int = 200) -> pd.DataFrame:
    """成交金額（市值）前 top 名個股 × 美國指標：當天報酬對前一晚美股的 β、相關、殘差（「關聯性高的個股」）。"""
    X = driver_returns(B, keys)
    if X.shape[1] == 0:
        return pd.DataFrame()
    R, _, _ = tw_arrays(B)
    cap = np.nan_to_num(np.asarray(B.a["CAP"][-1], float)) if "CAP" in B.a else np.nanmean(np.abs(np.nan_to_num(R)), axis=0)
    cols = np.argsort(-cap)[:top]
    sl = slice(max(0, len(B.days) - days), len(B.days))
    tick = list(B.tickers)
    rows = []
    for k in X.columns:
        x = X[k].to_numpy()[sl]
        for j in cols:
            f = _fit(x, R[sl, j], min_n)
            if np.isfinite(f["beta"]):
                rows.append({"ticker": tick[j], "driver": k, "beta": f["beta"], "corr": f["corr"], "sd": f["sd"], "t": f["t"], "n": f["n"]})
    return pd.DataFrame(rows)


def top_linked(links: pd.DataFrame, driver: str, n: int = 8, min_corr: float = 0.2) -> pd.DataFrame:
    if links is None or not len(links):
        return pd.DataFrame()
    t = links[(links["driver"] == driver) & (links["corr"] >= min_corr) & (links["beta"] > 0)]
    return t.sort_values("corr", ascending=False).head(n).reset_index(drop=True)


def best_link_of(links: pd.DataFrame, ticker: str) -> dict | None:
    """一檔台股最連動的美國指標（相關最高、β 為正）。"""
    if links is None or not len(links):
        return None
    t = links[(links["ticker"] == ticker) & (links["beta"] > 0)]
    if not len(t):
        return None
    r = t.sort_values("corr", ascending=False).iloc[0]
    return {"driver": r["driver"], "beta": float(r["beta"]), "corr": float(r["corr"]), "sd": float(r["sd"])}


# ---------------------------------------------------------------------------------------------- 盤中即時
def combine(prev: float, ovn: float) -> float:
    """美股前一晚（正規收盤對前一收盤）⊕ 夜盤到現在（相對正規收盤）＝台股昨天收盤後到現在，美股總共動了多少。"""
    p = prev if np.isfinite(_f(prev)) else 0.0
    o = ovn if np.isfinite(_f(ovn)) else 0.0
    return (1 + p) * (1 + o) - 1


def live_status(expected: float, actual: float, sd: float) -> tuple[str, str]:
    """(代碼, 中文)：實際 vs 預期，差距超過半個標準差 → 超前／落後。"""
    if not (np.isfinite(_f(expected)) and np.isfinite(_f(actual))):
        return "na", "–"
    band = 0.5 * sd if np.isfinite(_f(sd)) and sd > 0 else 0.005
    g = actual - expected
    if g > band:
        return "ahead", "超前（漲多／跌少）"
    if g < -band:
        return "behind", "落後（可能補漲／補跌）" if expected > 0 else "落後（跌得比預期多）"
    return "sync", "同步"


def live_rows(trans: pd.DataFrame, prev: dict, ovn: dict, actual: dict, names: dict | None = None, min_corr: float = 0.15) -> list[dict]:
    """每個族群：最連動的指標、美股總衝擊（前一晚⊕夜盤）、預期當天、實際（即時）、差距、狀態。"""
    bd = best_driver(trans)
    out = []
    for _, r in bd.iterrows():
        if r["c_day"] < min_corr:
            continue
        k = r["driver"]
        shock = combine(prev.get(k, np.nan), ovn.get(k, np.nan))
        if not np.isfinite(_f(prev.get(k))) and not np.isfinite(_f(ovn.get(k))):
            continue
        tr = translate(r, shock)
        e = tr["day"]["exp"]
        a = _f(actual.get(r["group"]))
        code, txt = live_status(e, a, _f(r["sd_day"]))
        out.append({"group": r["group"], "name": (names or {}).get(r["group"], r["group"]), "driver": k, "beta": float(r["b_day"]),
                    "corr": float(r["c_day"]), "prev": _f(prev.get(k)), "ovn": _f(ovn.get(k)), "shock": shock, "exp": e,
                    "lo": tr["day"]["lo"], "hi": tr["day"]["hi"], "p_up": tr["day"]["p_up"], "actual": a,
                    "gap": a - e if np.isfinite(a) and np.isfinite(e) else np.nan, "code": code, "status": txt})
    return sorted(out, key=lambda x: -abs(x["exp"]) if np.isfinite(x["exp"]) else 0)


# ---------------------------------------------------------------------------------------------- 前瞻檢驗（docs/v3.31_protocol.md）
def forward_check(B, log: list | None, trans: pd.DataFrame, groups: dict, start: str = "2026-12-07", min_days: int = 60) -> dict:
    """12/07 起每天：只用美股前一晚預測族群當天 vs 加上夜盤到台股 13:30 的漲跌，哪個誤差小（平均絕對誤差）。"""
    from .overnight import SYMS
    if not log:
        return {"n": 0, "need": min_days}
    X = driver_returns(B)
    days = pd.DatetimeIndex(B.days)
    R, _, _ = tw_arrays(B)
    bd = best_driver(trans)
    sym_of = {k: LIVE_SYM.get(k, k) for k in X.columns}
    known = {s for s, _ in SYMS}
    errs_a, errs_b = [], []
    for rec in log:
        d = pd.Timestamp(rec.get("date"))
        if d < pd.Timestamp(start) or d not in days:
            continue
        i = days.get_loc(d)
        for _, r in bd.iterrows():
            js = groups.get(r["group"]) or []
            sym = sym_of.get(r["driver"])
            o = (rec.get(sym) or {}) if sym in known else {}
            if not js or not o.get("n") or not np.isfinite(_f(o.get("ret_1330"))):
                continue
            with np.errstate(invalid="ignore"):
                y = float(np.nanmean(R[i, js]))
            p = _f(X[r["driver"]].iloc[i]) if r["driver"] in X else np.nan
            if not np.isfinite(y) or not np.isfinite(p):
                continue
            a0, b0 = _f(r["a_day"]), _f(r["b_day"])
            a0 = a0 if np.isfinite(a0) else 0.0
            errs_a.append(abs(y - (a0 + b0 * p)))
            errs_b.append(abs(y - (a0 + b0 * combine(p, o["ret_1330"]))))
    n_days = len({rec.get("date") for rec in log if pd.Timestamp(rec.get("date")) >= pd.Timestamp(start)})
    if not errs_a:
        return {"n": 0, "days": n_days, "need": min_days}
    ma, mb = float(np.mean(errs_a)), float(np.mean(errs_b))
    return {"n": len(errs_a), "days": n_days, "need": min_days, "mae_prev": ma, "mae_ovn": mb, "gain": 1 - mb / ma if ma > 0 else np.nan,
            "ready": n_days >= min_days}
