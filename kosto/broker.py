"""v3.49.7 成交回報閉環（同儕規格「Closed-Loop Validation」、RC14 第 12～14 頁）：匯入自己的成交明細 → 對帳 → 拆解差異 → 估計實際滑價與未成交 → 回灌重播參數。

不接券商、不送單、不上傳：檔案只在使用者自己的電腦上、當次工作階段內處理，不寫進紀錄檔；含帳號、姓名、身分證等欄位時整份拒收，請先刪掉那幾欄。
拆解順序固定、逐步替換，各步差額加總必須等於總差（整數分，一分不差）：
  建議（全部照名單、開盤價、模型費率） → 使用者偏離（沒下的、名單外自己買的） → 股數差 → 沒成交 → 成交價差（有決策時點報價時再拆成等待與價差） → 費稅差 → 實帳
校準：先鎖住估計期間，再逐月比較「預測與實際」；樣本不到 MIN_N 筆的分組不單獨估，不滿 MIN_ALL 筆不回灌。
"""
from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import replace

import numpy as np
import pandas as pd

from .books import BookError, Books, Fees, cents, day_str, tick, yuan
from .sessions import CLOSED, settle_date

COLS = {"date": ("date", "成交日期", "日期", "交易日期"), "ticker": ("ticker", "股票代號", "代號", "商品代號", "證券代號"), "side": ("side", "買賣", "買賣別", "交易別"),
        "shares": ("shares", "成交股數", "股數", "成交數量"), "price": ("price", "成交價", "成交價格", "成交單價", "價格"), "fee": ("fee", "手續費"), "tax": ("tax", "交易稅", "證交稅"),
        "ordered": ("ordered", "委託股數", "委託數量"), "time": ("time", "成交時間"), "decision_price": ("decision_price", "下單時價格", "決策價"), "odd": ("odd", "零股")}
PRIVATE = ("帳號", "帳戶", "姓名", "戶名", "身分證", "統編", "客戶", "電話", "地址", "email", "account", "name", "密碼", "token", "卡號", "分公司")
MIN_N, MIN_ALL = 30, 60


class PrivateColumn(BookError):
    """檔案含有可識別個人或帳戶的欄位。"""


def parse(text: str | bytes) -> pd.DataFrame:
    """CSV（逗號或 tab）→ 標準欄位。缺必要欄位、看不懂買賣別、非正數一律拒收並指出第幾列。"""
    if isinstance(text, bytes):
        for enc in ("utf-8-sig", "cp950"):
            try:
                text = text.decode(enc)
                break
            except UnicodeDecodeError:
                continue
        else:
            raise BookError("檔案編碼看不懂（請存成 UTF-8 或 Big5 的 CSV）")
    f = pd.read_csv(io.StringIO(text), dtype=str, sep="\t" if "\t" in text.split("\n", 1)[0] else ",").rename(columns=lambda c: str(c).strip())
    bad = [c for c in f.columns if any(p in c.lower() for p in PRIVATE)]
    if bad:
        raise PrivateColumn(f"檔案含有可能識別個人或帳戶的欄位：{'、'.join(bad)}。請刪掉這些欄再匯入")
    out = pd.DataFrame(index=f.index)
    for k, names in COLS.items():
        c = next((c for c in f.columns if c in names or c.lower() in names), None)
        if c is not None:
            out[k] = f[c].str.strip()
    miss = [k for k in ("date", "ticker", "side", "shares", "price") if k not in out]
    if miss:
        raise BookError(f"缺少欄位：{'、'.join(COLS[k][1] for k in miss)}")
    num = lambda s: pd.to_numeric(s.str.replace(",", "", regex=False), errors="coerce")                       # noqa: E731
    for k in ("shares", "price", "fee", "tax", "ordered", "decision_price"):
        if k in out:
            out[k] = num(out[k])
    out["side"] = out["side"].map(lambda x: "B" if str(x).upper().startswith(("B", "買", "現買")) or "買" in str(x) else ("S" if str(x).upper().startswith("S") or "賣" in str(x) else None))
    out["date"] = pd.to_datetime(out["date"].str.replace("/", "-", regex=False), errors="coerce")
    for n, r in enumerate(out.itertuples(index=False), 2):
        if pd.isna(r.date) or r.side is None or not (r.shares > 0) or not (r.price > 0) or float(r.shares) != int(r.shares):
            raise BookError(f"第 {n} 列看不懂（日期、買賣、股數或價格不合法）")
    out["date"], out["shares"], out["ticker"] = out["date"].dt.strftime("%Y-%m-%d"), out["shares"].astype(int), out["ticker"].str.upper()
    out["odd"] = out["odd"].isin(["1", "true", "True", "是", "零股", "Y"]) if "odd" in out else (out["shares"] % 1000 != 0)
    return out.sort_values(["date"], kind="stable").reset_index(drop=True)


def real_book(fills: pd.DataFrame, capital: float, fees: Fees = Fees(), etf=("0050",), prices: dict | None = None) -> Books:
    """成交明細 → 個人實帳（REAL）。費稅有填就用實際值。prices＝{日期: {代號: 收盤}}，有給才做每日估值。"""
    b = Books(fees, strict_cash=False, strict_tick=False, name="REAL")
    days = sorted(set(fills["date"]))
    b.flow(days[0], capital, key="F0")
    for d in sorted(set(days) | {day_str(x) for x in (prices or {}) if day_str(x) >= days[0]}):
        for k, r in fills[fills["date"] == d].iterrows():
            q, parts = int(r["shares"]), []
            if q // 1000:
                parts.append((q // 1000 * 1000, False))
            if q % 1000:
                parts.append((q % 1000, True))
            for i, (x, odd) in enumerate(parts):
                o = f"{k}-{i}"
                lim = float(r["price"])
                b.order(d, o, r["ticker"], r["side"], x, lim, odd, r["ticker"] in etf)
                share = x / q
                fee = None if pd.isna(r.get("fee")) else round(float(r["fee"]) * share)
                tax = None if pd.isna(r.get("tax")) else round(float(r["tax"]) * share)
                if i == len(parts) - 1 and len(parts) > 1:                                                  # 尾差歸到最後一張，合計等於明細
                    fee = None if fee is None else float(r["fee"]) - round(float(r["fee"]) * parts[0][0] / q)
                    tax = None if tax is None else float(r["tax"]) - round(float(r["tax"]) * parts[0][0] / q)
                b.fill(d, o, o, x, lim, fee=fee, tax=tax)
        if prices and d in prices:
            b.mark(d, prices[d], allow_stale=True)
    return b


# ---------------------------------------------------------------- 差異歸因
def attribute(plan: list[dict], fills: pd.DataFrame, end_price: dict, fees: Fees = Fees(), etf=("0050",)) -> dict:
    """plan＝[{ticker, side, shares, ref}]（ref＝當天參考成交價，例如開盤）；end_price＝{代號: 期末收盤}。損益＝Σ±股數×(期末−成交)−費稅，單位元。"""
    sg = lambda s: 1 if s == "B" else -1                                                                   # noqa: E731

    def cost(t, side, q, p):
        a, e = q * cents(p), t in etf
        c = sum(fees.commission(x * cents(p), odd) for x, odd in ((q // 1000 * 1000, False), (q % 1000, True)) if x)
        return c + (fees.tax(a, e) if side == "S" else 0)

    def pnl(rows):
        """rows＝[(代號, 買賣, 股數, 價格, 費稅分)] → 分"""
        return sum(sg(s) * q * (cents(end_price[t]) - cents(p)) - c for t, s, q, p, c in rows)
    P = {(str(x["ticker"]), x["side"]): x for x in plan}
    if len(P) != len(plan):
        raise BookError("建議單同一檔同方向重複，請先合併")
    A = {}
    for r in fills.itertuples(index=False):
        x = A.setdefault((r.ticker, r.side), {"q": 0, "amt": 0, "cost": 0, "ordered": 0, "dec": 0.0, "has_dec": True, "has_ord": True, "known": True})
        x["q"] += int(r.shares)
        x["amt"] += int(r.shares) * cents(r.price)
        fee, tax = getattr(r, "fee", np.nan), getattr(r, "tax", np.nan)
        x["known"] &= not pd.isna(fee)
        x["cost"] += (0 if pd.isna(fee) else cents(fee)) + (0 if pd.isna(tax) else cents(tax))
        od, dp = getattr(r, "ordered", np.nan), getattr(r, "decision_price", np.nan)
        x["has_ord"] &= not pd.isna(od)
        x["ordered"] = max(x["ordered"], 0 if pd.isna(od) else int(od))
        x["has_dec"] &= not pd.isna(dp)
        x["dec"] += 0.0 if pd.isna(dp) else int(r.shares) * cents(dp)
    lack = [t for t, _ in {**P, **A} if t not in end_price]
    if lack:
        raise BookError(f"缺期末價格：{'、'.join(sorted(set(lack)))}")
    ref = {k: float(x["ref"]) for k, x in P.items()}
    for k, a in A.items():
        ref.setdefault(k, a["amt"] / a["q"] / 100)                                                          # 名單外的交易沒有參考價：以實際均價當參考，差異全歸「使用者偏離」
    row = lambda k, q, p=None: (k[0], k[1], q, ref[k] if p is None else p, cost(k[0], k[1], q, ref[k] if p is None else p))           # noqa: E731
    s0 = [row(k, int(x["shares"])) for k, x in P.items()]
    s1 = [row(k, int(P[k]["shares"]) if k in P else A[k]["q"]) for k in A]                                  # 只留使用者真的有下的；名單外的加進來
    s2 = [row(k, (a["ordered"] if a["has_ord"] and a["ordered"] >= a["q"] else a["q"]) if k in P else a["q"]) for k, a in A.items()]
    s3 = [row(k, a["q"]) for k, a in A.items()]
    exact = lambda f: sum(sg(k[1]) * (a["q"] * cents(end_price[k[0]]) - f(a)) for k, a in A.items())        # noqa: E731
    c_ref = sum(cost(k[0], k[1], a["q"], ref[k]) for k, a in A.items())
    dec = all(a["has_dec"] for a in A.values()) and bool(A)
    v4a = (int(round(exact(lambda a: a["dec"]))) - c_ref) if dec else None
    v4 = exact(lambda a: a["amt"]) - c_ref
    act = {k: (a["cost"] if a["known"] else cost(k[0], k[1], a["q"], a["amt"] / a["q"] / 100)) for k, a in A.items()}
    v5 = exact(lambda a: a["amt"]) - sum(act.values())
    seq = [("建議（全照名單、參考價、模型費率）", pnl(s0)), ("使用者偏離（沒下的、名單外的）", pnl(s1)), ("股數差", pnl(s2)), ("沒成交", pnl(s3))]
    seq += [("等待（決策價到參考價）", v4a), ("成交價差", v4)] if dec else [("執行差（沒有決策價，等待與價差不拆）", v4)]
    seq += [("費稅差（實帳）", v5)]
    rows, last = [], None
    for n, v in seq:
        rows.append({"step": n, "pnl": yuan(v), "diff": None if last is None else yuan(v - last)})
        last = v
    tot = seq[-1][1] - seq[0][1]
    ok = sum(cents(r["diff"]) for r in rows[1:]) == tot
    return {"rows": rows, "total": yuan(tot), "check": ok, "missed": sorted({k[0] for k in P if k not in A}), "extra": sorted({k[0] for k in A if k not in P}),
            "fill_rate": (sum(a["q"] for a in A.values() if a["has_ord"]) / max(sum(a["ordered"] for a in A.values() if a["has_ord"]), 1)) if any(a["has_ord"] for a in A.values()) else None,
            "fees_known": all(a["known"] for a in A.values())}


# ---------------------------------------------------------------- 校準
def _bucket(p: float) -> str:
    return "＜50" if p < 50 else ("50–100" if p < 100 else ("100–500" if p < 500 else "≥500"))


def calibrate(obs: pd.DataFrame, until: str) -> dict:
    """obs＝[{date, ticker, side, shares, price, ref, odd, ordered?, etf?}]，只用 until（含）以前的紀錄。滑價＝對自己不利為正（bps 與檔數）。"""
    o = obs[obs["date"].astype(str) <= until].copy()
    filled = o[o["shares"] > 0].copy()
    if len(filled) < MIN_ALL:
        return {"state": "樣本不足", "n": int(len(filled)), "need": MIN_ALL, "until": until}
    s = np.where(filled["side"] == "B", 1.0, -1.0)
    filled["bps"] = s * (filled["price"] / filled["ref"] - 1) * 1e4
    filled["ticks"] = [sg * (p - r) / tick(r, bool(e), d) for sg, p, r, e, d in zip(s, filled["price"], filled["ref"], filled.get("etf", pd.Series(False, index=filled.index)), filled["date"])]
    filled["bucket"] = filled["ref"].map(_bucket)
    g = {}
    for (odd, side), x in filled.groupby(["odd", "side"]):
        if len(x) >= MIN_N:
            g[f"{'零股' if odd else '整股'}{'買' if side == 'B' else '賣'}"] = _dist(x)
    pb = {b: _dist(x) for b, x in filled.groupby("bucket") if len(x) >= MIN_N}
    un = None
    if "ordered" in o and o["ordered"].notna().any():
        z = o[o["ordered"].notna()]
        un = {k: float(1 - x["shares"].sum() / x["ordered"].sum()) for k, x in (("整股", z[~z["odd"]]), ("零股", z[z["odd"]])) if len(x) >= MIN_N}
    c = {"state": "可用", "until": until, "n": int(len(filled)), "all": _dist(filled), "group": g, "price": pb, "unfilled": un}
    c["sha256"] = hashlib.sha256(json.dumps(c, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return c


def _dist(x: pd.DataFrame) -> dict:
    return {"n": int(len(x)), "bps_median": round(float(x["bps"].median()), 4), "bps_mean": round(float(x["bps"].mean()), 4), "bps_p95": round(float(x["bps"].quantile(.95)), 4),
            "ticks_median": round(float(x["ticks"].median()), 4), "ticks_p95": round(float(x["ticks"].quantile(.95)), 4)}


def to_policy(cal: dict, pol, stress: bool = False):
    """校準結果 → 重播參數（回傳新的 Policy；不改預設值）。stress＝True 用第 95 百分位。樣本不足 → 原樣退回並說明。滑價不取負值（不假設自己總能買得比開盤便宜）。"""
    if cal.get("state") != "可用":
        return pol, f"沒有回灌：{cal.get('state')}（{cal.get('n', 0)}／{cal.get('need', MIN_ALL)} 筆）"
    k = "p95" if stress else "mean"
    board = [v for n, v in cal["group"].items() if n.startswith("整股")] or [cal["all"]]
    odd = [v for n, v in cal["group"].items() if n.startswith("零股")] or [cal["all"]]
    slip = max(0.0, max(v[f"bps_{k}"] for v in board)) / 1e4
    tk = max(0, math.ceil(max(v["ticks_p95" if stress else "ticks_median"] for v in odd) - 1e-9))
    return replace(pol, slip_stock=slip, odd_ticks=int(tk)), f"整股滑價 {slip * 1e4:.1f} bps、零股 {tk} 檔（{'第 95 百分位' if stress else '平均／中位'}，估計到 {cal['until']}、{cal['n']} 筆）"


def monitor(obs: pd.DataFrame, cal: dict) -> pd.DataFrame:
    """鎖住估計期間後逐月比較：實際平均滑價、和校準值的差、落在第 95 百分位內的比例、未成交比例。"""
    if cal.get("state") != "可用":
        return pd.DataFrame()
    o = obs[(obs["date"].astype(str) > cal["until"])].copy()
    rows = []
    for m, x in o.groupby(o["date"].astype(str).str[:7]):
        f = x[x["shares"] > 0]
        b = np.where(f["side"] == "B", 1.0, -1.0) * (f["price"] / f["ref"] - 1) * 1e4
        rows.append({"month": m, "n": int(len(f)), "bps": float(b.mean()) if len(f) else None, "error": float(b.mean() - cal["all"]["bps_mean"]) if len(f) else None,
                     "within_p95": float((b <= cal["all"]["bps_p95"]).mean()) if len(f) else None,
                     "unfilled": float(1 - x["shares"].sum() / x["ordered"].sum()) if "ordered" in x and x["ordered"].notna().any() else None})
    return pd.DataFrame(rows)


def promotion_gate(stress_rows: list[dict]) -> dict:
    """費後優勢消失就停止升格：基準、滑價加倍、晚一天、量減半、零股全不成交、移除最佳 5 日，任何一項相對 0050 的對數超額 ≤ 0 → 停止。沒有算出來的也算沒過。"""
    need = ("基準", "滑價加倍", "晚一天成交", "可成交量減半", "零股全不成交", "移除最佳 5 日")
    by = {r["情境"]: r.get("對數超額") for r in stress_rows}
    fail = [n for n in need if by.get(n) is None or not math.isfinite(float(by[n])) or float(by[n]) <= 0]
    return {"ok": not fail, "fail": fail, "text": "費後優勢在所有壓力情境都還在（仍需前瞻確認）" if not fail else "停止升格：" + "、".join(fail) + " 沒有費後優勢"}


# ---------------------------------------------------------------- v3.49.8 用當天封存的名單自動對帳（RC15 第 3、15 頁：到期名單、未成交、交割、費用要對得起來）
def sealed_plan(B, log: list[dict], h: str, fill_day: str, capital: float) -> dict:
    """fill_day 前一個交易日封存的那份名單 → 當天應該下的單：每席金額＝本金 × 封存權重，股數＝金額 ÷ 當天開盤價（零股無條件捨去）。
    不事後改名單、不補位；開盤鎖漲停或沒有開盤價的那一席標「買不到」，股數 0。沒有正式封存就回傳原因，不用回算的名單代替。"""
    from .seatbook import tradable_arrays
    qd = [str(pd.Timestamp(x).date()) for x in B.meta.get("q_days") or []]
    if fill_day not in qd or qd.index(fill_day) == 0:
        return {"error": f"資料包沒有 {fill_day} 的開盤價"}
    k = qd.index(fill_day)
    x = next((e for e in log or [] if e.get("h") == h and str(e.get("date")) == qd[k - 1]), None)
    if x is None or not x.get("sealed"):
        return {"error": f"{qd[k - 1]} 沒有{'正式封存的' if x else ''}名單（{h}）"}
    tix, A = {t: j for j, t in enumerate(B.tickers)}, tradable_arrays(B)
    picks = str(x["picks"]).split() if isinstance(x["picks"], str) else list(x["picks"])
    from .seatbook import tilt_weights
    w = np.asarray(x.get("w") if x.get("w") is not None and len(x["w"]) == len(picks) else tilt_weights(len(picks)), float)
    di = int(pd.DatetimeIndex(B.days).searchsorted(pd.Timestamp(fill_day)))
    rows = []
    for s, (t, q) in enumerate(zip(picks, w), 1):
        j = tix.get(t)
        o = float(B.a["Q_O"][k, j]) if j is not None else np.nan
        c = pd.Series(np.asarray(B.a["Q_C"][:, j], float)).ffill().iloc[-1] if j is not None else np.nan
        ok = j is not None and o > 0 and di < len(A["buy"]) and bool(A["buy"][di, j])
        rows.append({"seat": s, "ticker": t, "side": "B", "weight": float(q), "shares": int(capital * q // o) if ok else 0, "ref": round(o, 2) if o > 0 else None, "end": round(float(c), 2) if c == c and c > 0 else None, "buyable": ok})
    return {"list_date": qd[k - 1], "fill_day": fill_day, "h": h, "rows": rows, "sealed_at": x.get("at"), "settle": _settle(fill_day) if k + 2 >= len(qd) else qd[k + 2]}


def _settle(day) -> str:
    """T＋2 交割日：照交易日曆（國定假日、只交割不交易的日子都算對）；行事曆還沒有的年份才退回平日。"""
    d = pd.Timestamp(day)
    return settle_date(d, 2) if (d + pd.Timedelta(days=20)).year in CLOSED["TW"] else str((d + pd.offsets.BDay(2)).date())


def sealed_check(plan: dict, fills: pd.DataFrame) -> dict:
    """逐席對帳：照名單買到、部分買到、沒下單、當天買不到、名單外；滑價相對開盤（對自己不利為正）。"""
    f = fills[(fills["date"].astype(str) == plan["fill_day"]) & (fills["side"] == "B")]
    out = []
    for r in plan["rows"]:
        g = f[f["ticker"] == r["ticker"]]
        q = int(g["shares"].sum()) if len(g) else 0
        p = float((g["shares"] * g["price"]).sum() / q) if q else None
        st = "開盤買不到" if not r["buyable"] and not q else "沒下單" if not q else "部分買到" if r["shares"] and q < r["shares"] else "買到"
        out.append({**r, "filled": q, "avg_price": p, "state": st, "slip_bp": round((p / r["ref"] - 1) * 1e4, 1) if p and r["ref"] else None})
    names = {r["ticker"] for r in plan["rows"]}
    n = {s: sum(r["state"] == s for r in out) for s in ("買到", "部分買到", "沒下單", "開盤買不到")}
    sl = [r["slip_bp"] for r in out if r["slip_bp"] is not None]
    return {"rows": out, "count": n, "extra": sorted(set(f["ticker"]) - names), "slip_median_bp": float(np.median(sl)) if sl else None, "fills": int(len(sl)), "need": MIN_ALL}
