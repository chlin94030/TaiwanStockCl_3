"""v3.37 持股健檢：停損還是續抱？（docs/v3.37_protocol.md；只顯示、不進選股模型）

想回答的問題：買貴了、現在小賠，要停損，還是等它回來？
原則（寫在看結果之前）：
1. 成本價不會影響股價接下來怎麼走；該問的是「從現在起，這檔還值不值得抱」，不是「我有沒有賠」。
2. 第一層仍是模型規則（回測驗證過）：排名在續抱門檻內就續抱；v1.1 測過機械式停損，反而拖累績效，所以不設固定停損。
3. 第二層看「前景」：獲利上修、營收驚喜、營收成長加速、營收年增相對同業、營收創新高、EPS 年增在全市場的百分位平均（展望分數）。
4. 第三層看「歷史機率」：過去 5 年每個換股日、所有可交易股票中，和這檔「距 60 日高點的跌幅」與「展望分數」同一級的情況，
   之後 20／60／120 個交易日內「曾經漲回到成本」的比例，以及之後 60 日報酬中位數，和全部股票比較。
5. 判斷規則（固定）：
   * 模型推薦或在續抱門檻內 → 續抱（模型規則）。
   * 模型已跌出門檻（模型規則＝下次檢查日換股，回測驗證過）：
     - 展望分數 ≥ 0.6 且歷史 60 日內回到成本的比例 ≥ 50% → 「模型規則是換股；想等回來也有依據」（不攤平、設檢查點）。
     - 展望分數 ≤ 0.4，或比例 < 35% → 「換股（模型與前景一致）」。
     - 其他 → 「傾向換股」。
   * 不在模型選股範圍（模型不評分）：同樣的門檻 →「可以等，但設檢查點」／「換股比等回來好」／「觀察：不加碼」。
   * 急跌風險高（融資使用率＋波動前 20%）另外提醒：崩跌時最常連續跌停。
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

OUTLOOK = (("f_eps_rev", "獲利上修"), ("f_rev_surprise", "營收驚喜"), ("f_rev_accel", "營收成長加速"),
           ("f_rev_rel", "營收年增相對同業"), ("f_rev_high", "營收創新高"), ("f_eps_yoy", "EPS 年增"))
DD_BANDS = ((-0.10, 1.0, "距 60 日高 10% 以內"), (-0.20, -0.10, "距 60 日高 −10%～−20%"),
            (-0.30, -0.20, "距 60 日高 −20%～−30%"), (-9.0, -0.30, "距 60 日高 −30% 以上"))
OUT_BANDS = ((0.6, 1.01, "展望佳（前 40%）"), (0.4, 0.6, "展望普通"), (-0.01, 0.4, "展望弱（後 40%）"))
RULE = {"good": 0.6, "weak": 0.4, "p_wait": 0.5, "p_switch": 0.35, "years": 5, "min_n": 200, "big_loss": -0.20}
HORIZONS = (20, 60, 120)


def _pct(u) -> np.ndarray:
    u = np.asarray(u, float)
    return np.where(u > 0, (u - 1) / 65534, np.nan)


def outlook(U_k: np.ndarray, factors: list[str]) -> tuple[np.ndarray, dict]:
    """展望分數（0～1，至少 3 項有資料才算）與各項百分位 {因子: 陣列}。U_k＝[N, F] uint16 百分位。"""
    parts = {f: _pct(U_k[:, factors.index(f)]) for f, _ in OUTLOOK if f in factors}
    if not parts:
        return np.full(U_k.shape[0], np.nan), {}
    M = np.vstack(list(parts.values()))
    ok = np.isfinite(M).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc = np.where(ok >= min(3, len(parts)), np.nanmean(M, axis=0), np.nan)
    return sc, parts


def _band(x: float, bands) -> int | None:
    if x is None or not np.isfinite(x):
        return None
    for i, (lo, hi, _) in enumerate(bands):
        if lo <= x < hi:
            return i
    return None


def base_table(B, years: int = RULE["years"]) -> pd.DataFrame:
    """過去 years 年每個換股日 × 每檔可交易股票：距 60 日高、展望分數、之後 20／60／120 日內最高價（相對當天）、之後 60 日報酬。
    價格＝日報酬累乘（含息）；只用當天以前的資料分組，之後的價格只拿來算結果。"""
    R = np.nan_to_num(np.asarray(B.a["R"], np.float64), nan=0.0)
    P = np.cumprod(1 + R, axis=0)
    D = len(P)
    pos = np.asarray(B.sig_pos, int)
    days = pd.DatetimeIndex(B.days)
    start = days[-1] - pd.Timedelta(days=int(365.25 * years))
    factors = list(B.factors)
    rows = []
    for k, i in enumerate(pos):
        if days[i] < start or i < 20:
            continue
        sc, _ = outlook(B.a["U"][k], factors)
        elig = B.a["TRADE"][k].astype(bool) if "TRADE" in B.a else np.ones(P.shape[1], bool)
        r = {"k": k, "dd60": P[i] / P[max(0, i - 59):i + 1].max(axis=0) - 1, "out": sc,
             "r60": (P[i + 60] / P[i] - 1) if i + 60 < D else np.full(P.shape[1], np.nan)}
        for w in HORIZONS:                                             # 之後 w 個交易日內的最高收盤（相對當天）
            r[f"max{w}"] = P[i + 1:i + w + 1].max(axis=0) / P[i] - 1 if i + w < D else np.full(P.shape[1], np.nan)
        m = elig & np.isfinite(r["dd60"])
        rows.append(pd.DataFrame({key: (v[m] if isinstance(v, np.ndarray) else v) for key, v in r.items()}))
    if not rows:
        return pd.DataFrame(columns=["k", "dd60", "out", "r60"] + [f"max{w}" for w in HORIZONS])
    tab = pd.concat(rows, ignore_index=True)
    return tab.astype({c: "float32" for c in tab.columns if c != "k"}).astype({"k": "int32"})        # v3.40：省一半記憶體


def recover_stats(tab: pd.DataFrame, need: float, dd60: float, out: float, min_n: int = RULE["min_n"]) -> dict:
    """need＝漲回成本需要的漲幅（cost/現價 − 1；賺錢時 ≤ 0）。同一級（跌幅帶 × 展望帶）的歷史比例；樣本不夠就只用跌幅帶。"""
    if tab is None or not len(tab):
        return {}
    bd, bo = _band(dd60, DD_BANDS), _band(out, OUT_BANDS)
    tb = tab.assign(bd=[_band(x, DD_BANDS) for x in tab["dd60"].to_numpy()])
    same_d = tb[tb["bd"] == bd] if bd is not None else tb.iloc[:0]
    grp, label = same_d, DD_BANDS[bd][2] if bd is not None else "全部"
    if bo is not None and len(same_d):
        ob = same_d["out"].apply(lambda x: _band(x, OUT_BANDS))
        g2 = same_d[ob == bo]
        if len(g2) >= min_n:
            grp, label = g2, f"{label}、{OUT_BANDS[bo][2]}"
    if len(grp) < min_n:
        grp, label = tb, "全部股票（同級樣本不足）"

    def stats(g):
        o = {"n": int(len(g))}
        for w in HORIZONS:
            x = g[f"max{w}"].dropna()
            o[f"p{w}"] = float((x >= need - 1e-12).mean()) if len(x) else np.nan
        r = g["r60"].dropna()
        o["med60"], o["up60"] = (float(r.median()), float((r > 0).mean())) if len(r) else (np.nan, np.nan)
        return o
    return {"group": label, "need": float(need), "same": stats(grp), "all": stats(tb)}


def advise(pnl: float, model: str, out: float, st: dict, risk: str | None = None, rule: dict = RULE) -> tuple[str, str, list[str]]:
    """固定規則 → (代碼, 標題, 說明)。model＝pick／keep／out／na（同 plan.holding_advice）。"""
    p60 = ((st or {}).get("same") or {}).get("p60")
    notes = []
    has_out = out is not None and np.isfinite(out)
    o_txt = (f"展望分數 {out:.2f}（" + ("佳" if out >= rule["good"] else "弱" if out <= rule["weak"] else "普通") + "）") if has_out else "展望資料不足"
    p_txt = f"類似情況 60 個交易日內曾漲回成本的比例 {p60:.0%}" if p60 is not None and np.isfinite(p60) else ""
    if model in ("pick", "keep"):
        code, head = "hold", "續抱（模型規則）"
        notes.append("模型排名仍在續抱門檻內：照模型續抱，小賠不用停損（v1.1 測過機械式停損會拖累績效）。")
    elif pnl is not None and np.isfinite(pnl) and pnl >= 0:
        code, head = "own", "沒有賠錢的問題，看要不要換股"
        notes.append("模型已不在名單內：要不要賣是「換股會不會更好」的問題，跟成本無關。")
    elif has_out and out >= rule["good"] and p60 is not None and np.isfinite(p60) and p60 >= rule["p_wait"]:
        if model == "out":
            code, head = "wait", "模型規則是換股；想等回來也有依據"
            notes.append("模型排名已跌出門檻：回測驗證過的做法是下次檢查日換股。")
            notes.append(f"如果你選擇等：{o_txt}、{p_txt}，有依據。不攤平；60 個交易日後或下次財報再檢查，展望轉弱或虧損超過 20% 就換股。")
        else:
            code, head = "wait", "可以等，但設檢查點"
            notes.append(f"{o_txt}、{p_txt}：等它回來有依據。不攤平；60 個交易日後或下次財報再檢查，展望轉弱或虧損超過 20% 就換股。")
    elif (has_out and out <= rule["weak"]) or (p60 is not None and np.isfinite(p60) and p60 < rule["p_switch"]):
        code, head = "switch", "換股（模型與前景一致）" if model == "out" else "換股比等回來好"
        notes.append(f"{o_txt}" + (f"、{p_txt}" if p_txt else "") + "：等回來的機會不高；換成模型名單內的股票，資金回本的機會通常比較大。")
    else:
        code, head = ("watch", "傾向換股") if model == "out" else ("watch", "觀察：不加碼")
        notes.append(f"{o_txt}" + (f"、{p_txt}" if p_txt else "") + "：不算差也不算好。"
                     + ("模型規則是下次檢查日換股；" if model == "out" else "") + "不加碼；跌破 −20% 或展望轉弱就換股。")
    if pnl is not None and np.isfinite(pnl) and pnl <= rule["big_loss"] and code not in ("hold",):
        notes.append(f"目前虧損 {pnl:+.0%} 已經不小：不要攤平，先確認這檔在資金的 10%～15% 以內。")
    if risk == "高":
        notes.append("急跌風險高（融資使用率＋波動在前 20%）：v3.17 的 6 次崩跌中這一組平均跌 31%，57% 出現 2 次以上收盤跌停。部位不要太重。")
    notes.append("提醒：成本價不會影響股價接下來怎麼走；「賠錢的股票抱太久、賺錢的太早賣」是最常見的投資偏誤。")
    return code, head, notes


def stock_now(B, j: int) -> dict:
    """這檔股票最新一天：距 60 日高、展望分數與各項百分位。"""
    R = np.nan_to_num(np.asarray(B.a["R"][:, j], np.float64), nan=0.0)
    P = np.cumprod(1 + R)
    sc, parts = outlook(B.a["U"][-1], list(B.factors))
    names = dict(OUTLOOK)
    return {"dd60": float(P[-1] / P[-60:].max() - 1) if len(P) >= 20 else np.nan, "outlook": float(sc[j]),
            "parts": {names[f]: (float(v[j]) if np.isfinite(v[j]) else None) for f, v in parts.items()}}
