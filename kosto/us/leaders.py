"""v3.57.0 美股「指數龍頭」（docs/v3.57.0_protocol.md 第 2 節）：標普 500、那斯達克 200、費半三個母池，四個固定候選。研究與每日名單共用同一份程式。

以前的參考名單只看波動或拉回，不看公司多大，常挑到沒聽過的公司。這裡先用成交額圈出每個指數的龍頭，再在龍頭裡比。
沒有候選通過「長期贏過指數」的門檻；App 會把每一組真實的差距寫在旁邊，ETF 排在個股前面。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import model as M

CANDS = {"LEAD": "龍頭趨勢", "LMOM": "龍頭動能", "LDIP": "龍頭拉回", "LSAFE": "龍頭穩健"}
WEIGHTS = {"LMOM": {"SIZE": .35, "MOMVOL": .30, "HIGH252": .20, "LOWIDIO": .15}, "LDIP": {"SIZE": .40, "REV5": .30, "MOMVOL": .30}, "LSAFE": {"SIZE": .40, "LOWVOL": .35, "HIGH252": .25}}
POOLS = {"SPX": ("標普 500", 100, "SPY", 10), "NDX": ("那斯達克 200", 50, "QQQ", 10), "SEMI": ("費城半導體", 0, "SOXX", 5)}      # 名稱、只取成交額前幾大（0＝全部）、對照 ETF、名單檔數
CAP = .20


def uptrend(C: pd.DataFrame) -> pd.DataFrame:
    """一年動能（扣最近一個月）> 0，而且站上 200 日均線。"""
    return (C.shift(21) / C.shift(252) - 1 > 0) & (C > C.rolling(200, min_periods=150).mean())


def top(ok: pd.DataFrame, adv: pd.DataFrame, n: int) -> pd.DataFrame:
    return ok if not n else ok & (adv.where(ok).rank(axis=1, ascending=False, method="first") <= n)


TWINS = (("GOOGL", "GOOG"), ("FOXA", "FOX"), ("NWSA", "NWS"), ("FWONK", "FWONA"), ("BRK-B", "BRK-A"), ("DISCA", "DISCK"), ("UAA", "UA"), ("LBTYA", "LBTYK"), ("CMCSA", "CMCSK"), ("VIAB", "VIA"), ("LLYVK", "LLYVA"))


def one_class(ok: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    """同一家公司有兩種股票時，只留當天成交額大的那一種（協定 2.7）：Alphabet 不會佔兩個名額。"""
    out, cols = ok.copy(), set(ok.columns)
    for p, q in TWINS:
        for a in [c for c in cols if c == p or (c.startswith(p + "-") and c[len(p) + 1:].isdigit())]:      # 已下市的代號後面帶年月（FOXA-201903）
            b = q + a[len(p):]
            if b not in cols:
                continue
            both = ok[a] & ok[b]
            big = adv[a].fillna(0) >= adv[b].fillna(0)
            out[b] = ok[b] & ~(both & big)
            out[a] = ok[a] & ~(both & ~big)
    return out


def scores(cand: str, F: dict, U: pd.DataFrame, up: pd.DataFrame):
    """（分數, 可以挑的格子）。LEAD 不打分數，照成交額排。"""
    mask = U & up.reindex_like(U).fillna(False).astype(bool) if cand in ("LEAD", "LDIP") else U
    if cand == "LEAD":
        return F["SIZE"].where(mask), mask
    return M.score({k: F[k] for k in WEIGHTS[cand]}, mask, WEIGHTS[cand]), mask


def lead_weights(adv: np.ndarray, k: int, cap: float = CAP) -> np.ndarray:
    """照成交額平方根加權，單檔最多 20%；每一檔的基本額是 1／K，湊不滿 K 檔就留下空額（由對照 ETF 補）。"""
    n = len(adv)
    if not n:
        return np.zeros(0)
    w = np.sqrt(np.maximum(adv, 0))
    w = w / w.sum() * n / k
    for _ in range(20):                                                      # 超過上限的削平，多出來的分給沒到上限的
        over = w > cap
        ex = (w[over] - cap).sum()
        w[over] = cap
        free = ~over & (w < cap)
        if ex < 1e-12 or not free.any():
            break
        w[free] += ex * w[free] / w[free].sum()
    return np.minimum(w, cap)


def chooser(mask: np.ndarray, adv: np.ndarray, cols: list[str], etf: str, k: int):
    def f(s: int, held: list):
        j = np.flatnonzero(mask[s] & np.isfinite(adv[s]))
        j = j[np.argsort(-adv[s, j])][:k]
        w = lead_weights(adv[s, j], k)
        rest = 1 - w.sum()
        names = [cols[i] for i in j]
        return (names + [etf], np.r_[w, rest]) if rest > 1e-9 else (names, w / w.sum())
    return f


# ------------------------------------------------------------------ 每日名單（us.yml 收盤後產生；規則和 scripts/us_round7.py 逐條相同）
APP = {"SPX": {"zh": "標普 500", "set": "sp500", "top": 100, "etf": "SPY", "k": 10, "why": "從標普 500 成交最熱的 100 家", "tested": True},
       "NDX": {"zh": "那斯達克 100", "set": "ndx", "top": 50, "etf": "QQQ", "k": 10, "why": "從那斯達克 100 成交最熱的 50 家", "tested": True},
       "SEMI": {"zh": "費城半導體", "set": "sox", "top": 0, "etf": "SOXX", "k": 5, "why": "從費半 30 家設計、製造、設備公司", "tested": True},
       "NGX": {"zh": "那斯達克第 101～200 大", "set": "ngx", "top": 50, "etf": "QQQ", "k": 10, "why": "從下一批可能升進那斯達克 100 的公司", "tested": False}}
VIEW_WHY = {"LEAD": "一年是漲的、站在 200 日線上、成交最大", "LMOM": "公司夠大、漲得穩、離一年高點近", "LDIP": "趨勢往上、這五天剛好拉回", "LSAFE": "公司夠大、波動小、離一年高點近"}
FACTS = ("SIZE", "MOMVOL", "HIGH252", "LOWIDIO", "LOWVOL", "REV5", "MOM12_1", "MA200", "UP")
LOG_KEEP = 16 * 500                                                       # 四個母池 × 四種看法，約兩年


def research() -> dict:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "us_round7.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def default_view(R: dict, pool: str, h: str = "mid") -> str:
    """協定 2.5：三段歷史裡最差的那段最好的候選；沒測過的次世代 100 跟著那斯達克 100。"""
    return (R.get("show") or {}).get(f"{'NDX' if pool == 'NGX' else pool}|{h}") or "LEAD"


def eligible(C: pd.DataFrame, RAW: pd.DataFrame, adv: pd.DataFrame) -> pd.DataFrame:
    return (RAW >= 5) & (C.notna().cumsum() >= 260) & adv.notna()


def today(C: pd.DataFrame, V: pd.DataFrame, RAW: pd.DataFrame, info: pd.DataFrame, prev: dict | None = None, R: dict | None = None) -> dict:
    """今天四個母池 × 四種看法的名單。C 還原收盤、RAW 實際收盤、V 量；info 有 sp500／ndx／sox／ngx 四欄；prev＝前一份（續抱用）。"""
    R = R if R is not None else research()
    adv = (RAW * V).rolling(60, min_periods=40).mean()
    F = {**M.factors(C, None, need={"MOMVOL", "HIGH252", "LOWIDIO", "LOWVOL", "REV5", "MOM12_1"}), "SIZE": adv}
    up, ok, day = uptrend(C), eligible(C, RAW, adv), C.index[-1]
    last = lambda x: x.iloc[[-1]]                                          # noqa: E731
    facts = pd.DataFrame({k: v.iloc[-1] for k, v in F.items()}).assign(MA200=C.iloc[-1] / C.rolling(200, min_periods=150).mean().iloc[-1] - 1, UP=up.iloc[-1].astype(bool))
    out = {"asof": str(day.date()), "pools": {}, "facts": facts.astype({k: "float32" for k in facts if k != "UP"}), "protocol": "docs/v3.57.0_protocol.md 第 2 節"}
    for p, a in APP.items():
        mem = info[a["set"]].reindex(C.columns).fillna(False).astype(bool) if a["set"] in info else pd.Series(False, index=C.columns)
        base = one_class(last(ok) & mem.to_numpy(), last(adv))
        U = top(base, last(adv), a["top"])
        pool = [t for t in C.columns if bool(U.at[day, t])]
        young = [t for t in C.columns if mem[t] and C[t].notna().any() and int(C[t].notna().sum()) < 260]
        x = {"n": int(mem.sum()), "eligible": len(pool), "tickers": pool, "young": young, "default": default_view(R, p), "views": {}}
        for v in CANDS:
            s, mask = scores(v, {k: last(F[k]) for k in F}, U, last(up))
            if v == "LEAD":
                names, w = chooser(mask.to_numpy(bool), last(adv).to_numpy(), list(C.columns), a["etf"], a["k"])(0, [])
                rk = s.iloc[0].rank(ascending=False)
            else:
                held = (((((prev or {}).get("pools") or {}).get(p) or {}).get("views") or {}).get(v) or {}).get("names") or []
                names = M.pick(s.iloc[0], a["k"], held, M.HORIZONS["mid"]["hyst"])
                w, rk = M.rank_weights(len(names)), s.iloc[0].rank(ascending=False)
            x["views"][v] = {"names": list(names), "w": [round(float(q), 5) for q in w], "rank": {t: int(r) for t, r in rk.dropna().items() if r <= 30}}
        out["pools"][p] = x
    return out


def log(L: dict, B: dict, prev: list | None = None) -> list:
    """逐日留下名單與當天收盤價，之後對答案用；同一天同一格只留第一筆。"""
    out = list(prev or [])
    have = {(x["date"], x["pool"], x["view"]) for x in out[-64:]}
    raw = B["RAW"].iloc[-1]
    for p, x in L["pools"].items():
        for v, y in x["views"].items():
            if (L["asof"], p, v) not in have:
                out.append({"date": L["asof"], "pool": p, "view": v, "names": y["names"], "w": y["w"], "px": [round(float(raw.get(t, np.nan)), 4) for t in y["names"]]})
    return out[-LOG_KEEP:]


LATE_MAX = 5                                                          # 出場日沒有開盤價，最多再等幾個交易日；等不到就不可比


def settle(B: dict, H: int = 20, cost: float = .001) -> pd.DataFrame:
    """上線之後的真實紀錄：隔天開盤買、抱 H 個交易日後開盤賣，兩邊扣成本，減掉同一段時間的指數 ETF。只算到期的。
    v3.58.0（RC23-11）：看不到真正的開盤成交價就不能算成交。以前缺開盤會拿收盤頂替、缺 ETF 會當成 0%，憑空生出報酬。
    state：已結清｜延後結清（下一個有開盤的日子賣）｜不可比（why 寫原因；net、etf、diff 都是空的，列仍然留著，分母看得到）。"""
    C, O = B["C"].astype(float), B["O"].astype(float)
    ix = {str(pd.Timestamp(d).date()): k for k, d in enumerate(C.index)}
    rows = []
    for x in B.get("leaders_log") or []:
        i = ix.get(x["date"])
        if i is None or i + 1 + H >= len(C):
            continue
        e, d, bad, late = i + 1, i + 1 + H, [], 0
        etf = APP[x["pool"]]["etf"]
        op = lambda t, k: float(O[t].iloc[k]) if t in O.columns and k < len(O) and np.isfinite(O[t].iloc[k]) and O[t].iloc[k] > 0 else np.nan       # noqa: E731
        ret = lambda t, k: op(t, k) / op(t, e) * (1 - cost) ** 2 - 1                                       # noqa: E731,B023
        if not np.isfinite(op(etf, e)) or not np.isfinite(op(etf, d)):
            bad.append(f"{etf} 沒有開盤價")
        r = b = 0.0
        for t, w in zip(x["names"], x["w"]):
            if not np.isfinite(op(t, e)):
                bad.append(f"{t} 進場日沒有開盤價")
                continue
            k = next((k for k in range(d, min(d + LATE_MAX + 1, len(O))) if np.isfinite(op(t, k)) and np.isfinite(op(etf, k))), None)
            if k is None:
                bad.append(f"{t} 出場日起 {LATE_MAX} 天內沒有開盤價")
                continue
            late += k > d
            r, b = r + w * ret(t, k), b + (w * ret(etf, k) if not bad else 0.0)
        rest = max(0.0, 1 - float(sum(x["w"])))
        b = np.nan if bad else b + rest * ret(etf, d)
        rows.append({"date": x["date"], "pool": x["pool"], "view": x["view"], "i": i, "net": np.nan if bad else r, "etf": b, "diff": np.nan if bad else r - b, "state": "不可比" if bad else "延後結清" if late else "已結清", "why": "；".join(bad)})
    return pd.DataFrame(rows, columns=["date", "pool", "view", "i", "net", "etf", "diff", "state", "why"])


def record(B: dict, H: int = 20) -> dict:
    """{母池|看法: {到期, 可比, 不可比, 不重疊, 平均多多少}}；不重疊不到 12 份不下判斷。"""
    t, out = settle(B, H), {}
    for (p, v), g in t.groupby(["pool", "view"]):
        end, x, ok = -1, [], g[g["diff"].notna()].sort_values("i")
        for r in ok.itertuples():
            if r.i > end:
                x.append(r.diff)
                end = r.i + H
        out[f"{p}|{v}"] = {"matured": len(g), "comparable": len(ok), "lost": len(g) - len(ok), "independent": len(x), "diff": float(np.mean(x)) if x else None}
    return out


def why(L: dict, pool: str, t: str, view: str) -> list[tuple[str, str]]:
    """這一檔為什麼在名單上：（說法, 數字），全部照當天收盤算。"""
    f, xs = L["facts"], L["pools"][pool]["tickers"]
    if t not in f.index:
        return []
    r, sz = f.loc[t], f.loc[[q for q in xs if q in f.index], "SIZE"].rank(ascending=False)
    out = [("成交熱度", f"第 {int(sz[t])} 名" if t in sz.index else "–")]
    if view in ("LEAD", "LMOM", "LDIP") and np.isfinite(r["MOM12_1"]):
        out.append(("一年", f"{100 * r['MOM12_1']:+.0f}%"))
    if view in ("LEAD", "LDIP") and np.isfinite(r["MA200"]):
        out.append(("200 日線", f"{100 * r['MA200']:+.0f}%"))
    if view in ("LMOM", "LSAFE") and np.isfinite(r["HIGH252"]):
        out.append(("離高點", f"{100 * (r['HIGH252'] - 1):.0f}%"))
    if view == "LSAFE" and np.isfinite(r["LOWVOL"]):
        out.append(("波動", f"{-100 * r['LOWVOL'] * np.sqrt(252):.0f}%"))
    if view == "LDIP" and np.isfinite(r["REV5"]):
        out.append(("五天", f"{-100 * r['REV5']:+.1f}%"))
    return [(k, v.replace("-", "−")) for k, v in out]
