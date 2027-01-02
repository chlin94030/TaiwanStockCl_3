"""v1.9 前瞻紀錄：每天實際公布的名單，照「隔日開盤買進、持有 H 個交易日、開盤賣出」計算（不經回測挑選；是重播，不是券商成交）。"""
from __future__ import annotations

import numpy as np
import pandas as pd


from .seatbook import COST_STOCK

COST_RT = COST_STOCK                                               # 個股來回 0.671%（手續費 6 折、滑價單邊 0.1%、證交稅 0.3%）
COLS_FORMAL = ("原始已到期", "完整可比", "排除", "勝率分母")


LAYER = {"A": "收件時間與權重都能驗", "B": "名單有封存，權重是事後照名次重建的", "C": "歷史重建，沒有事前封存", "D": "券商成交"}      # RC23-21：四層分開數，不混讀


def layer(x: dict, source: str) -> str:
    """這一份名單是哪一種證據。A 要同時成立：能證明早於開盤、權重是封存當時存下的；缺一個就往下掉。D 只由券商回報產生（kosto/rc20_events 以外的對帳），這裡不會給。"""
    from .sealtime import proof
    if not x.get("sealed"):
        return "C"
    return "A" if source == "封存" and proof(x)["ok"] else "B"


def layers(t: pd.DataFrame) -> dict:
    """{期間: {層: {到期, 全部}}}；給首頁與驗效頁的「到期 N」用。"""
    out: dict = {}
    for h, g in (t.groupby("h") if len(t) and "layer" in t else ()):
        m = g["matured"].astype(bool) & g["comparable"].astype(bool)
        out[str(h)] = {k: {"all": int((g["layer"] == k).sum()), "done": int(((g["layer"] == k) & m).sum())} for k in ("A", "B", "C")}
    return out


def entry_returns(B, log: list[dict]) -> pd.DataFrame:
    """每一筆名單一列，不會因為缺行情而消失。逐席規則見 kosto.seatbook：買不到或查不到的席位留現金，名次權重不重分配。
    ret_w／net_w＝用封存當時的權重（weight_source 寫明是存下來的還是重建的）；ret／ret_half＝等權、半斜率的情境；net_* 再扣個股來回成本（只扣有買到的席位、只扣到期的）；
    bench＝同一段時間的 0050（延後賣出的席位，0050 也算到真正賣掉那天）、bench_net 再扣 0050 自己的來回成本。
    v3.51.0：excess_net_net＝兩邊都扣成本（判斷輸贏只用這個）；excess_net_gross＝只有個股扣成本（舊口徑）；entry_i／exit_i＝進場與最晚真正出場是第幾天，不重疊的計數要用它。
    settled＝每一席都結清；comparable＝能不能進正式統計，excluded_why＝原因。"""
    if not log or "R" not in B.a:
        return pd.DataFrame()
    from .seatbook import score_list, tradable_arrays
    A, tix = tradable_arrays(B), {t: j for j, t in enumerate(B.tickers)}
    rows = []
    for x in log:
        s = score_list(B, x, A, tix)
        if s is None:
            continue
        rows.append({**x, "ret": s["eq"][0], "bench": s["bench"], "matured": s["matured"], "held_days": s["held_days"], "ret_w": s["w"][0], "net_w": s["w"][1], "basis": s["basis"],
                     "ret_half": s["half"][0], "net_eq": s["eq"][1], "net_half": s["half"][1], "net_full": s["full"][1], "bench_net": s["bench_net"], "n_seats": s["n_seats"], "missing": s["missing"], "unfilled": s["unfilled"],
                     "stuck": s["stuck"], "delayed": s["delayed"], "comparable": s["comparable"], "excluded_why": s["excluded_why"], "stress_net": s["stress_net"], "settled": s["settled"], "entry_i": s["entry_i"], "exit_i": s["exit_i"],
                     "layer": layer(x, s["weight_source"]), "weight_source": s["weight_source"], "excess_net_net": s["ex"]["w"], "excess_net_gross": s["w"][1] - s["bench"], "xnn_eq": s["ex"]["eq"], "xnn_half": s["ex"]["half"], "xnn_full": s["ex"]["full"]})
    return pd.DataFrame(rows)


def summary(B, log: list[dict]) -> pd.DataFrame:
    """各期間摘要。v3.49.8：只有「到期、席位完整、0050 同樣開盤對開盤」的名單進正式統計（完整可比）；其餘照樣計數並列出排除原因，不混進平均與勝率。"""
    t = entry_returns(B, log)
    if t.empty:
        return pd.DataFrame()
    t["excess"] = t["ret"] - t["bench"]
    t["x_w"], t["x_both"] = t["excess_net_gross"], t["excess_net_net"]
    v = t.dropna(subset=["ret"])
    g = v.groupby("h")
    out = pd.DataFrame({"筆數": g.size(), "已到期": g["matured"].sum(), "平均報酬": g["ret"].mean(), "0050同期": g["bench"].mean(),
                        "平均超額": g["excess"].mean(), "勝過0050比例": g["excess"].apply(lambda s: float((s > 0).mean()))})
    win = lambda s: float((s > 0).mean()) if len(s) else np.nan                                                  # noqa: E731
    m, o = v[v["comparable"]].groupby("h"), v[~v["matured"].astype(bool)].groupby("h")
    out["原始已到期"] = t[t["matured"]].groupby("h").size()
    out["完整可比"] = m.size()
    out["排除"] = out["原始已到期"].fillna(0) - out["完整可比"].fillna(0)
    out["排除原因"] = t[t["matured"] & ~t["comparable"]].groupby("h")["excluded_why"].apply(lambda s: "；".join(f"{k} {n} 份" for k, n in s.value_counts().items()))
    out["勝率分母"] = m.size()
    for k in ("A", "B", "C"):
        out[f"到期・{LAYER[k]}"] = m["layer"].apply(lambda s, k=k: int((s == k).sum()))
    q = t[t["matured"] & t["stress_net"].notna() & t["bench_net"].notna()]
    out["全部到期、保守值（兩邊都扣成本）"] = (q["stress_net"] - q["bench_net"]).groupby(q["h"]).mean()          # v3.49.9：含被排除的；賣不掉的最後價再打七折
    # v3.42 已到期／持有中分開（上面的「平均超額」含還沒到期、以市價計的名單）
    out["已到期平均超額"], out["已到期勝率"] = m["excess"].mean(), m["excess"].apply(win)
    # v3.49.7 正式名單的名次權重、扣成本、同樣開盤對開盤；v3.49.8 另列兩邊都扣成本、以及同一批名單的三種斜率
    out["到期費後超額（名次權重）"], out["到期費後勝率"] = m["x_w"].mean(), m["x_w"].apply(win)
    out["到期費後超額（兩邊都扣成本）"], out["到期費後勝率（兩邊都扣成本）"] = m["x_both"].mean(), m["x_both"].apply(win)
    for k, zh in (("xnn_eq", "等權"), ("xnn_half", "半斜率")):                                                   # v3.51.0 情境也用兩邊都扣成本，和主欄同一種口徑
        out[f"到期費後超額（{zh}）"] = m[k].mean()
    out["持有中平均超額"] = o["excess"].mean()
    # v3.49.1 同儕審查 R-09：每天一份名單、持有 H 天 → 相鄰名單高度重疊。另列「不重疊」的份數；v3.49.8 起毛等權與費後名次權重並列，不再只取毛等權
    ind, inw = independent(B, v[v["comparable"]]), independent(B, v[v["comparable"]], "x_w")
    out["不重疊已到期份數"] = pd.Series({h: len(z) for h, z in ind.items()}, dtype=float)
    out["不重疊平均超額"] = pd.Series({h: float(np.mean(z)) if z else np.nan for h, z in ind.items()}, dtype=float)
    inb = independent(B, v[v["comparable"]], "x_both")
    out["不重疊費後超額（兩邊都扣成本）"] = pd.Series({h: float(np.mean(z)) if z else np.nan for h, z in inb.items()}, dtype=float)      # v3.49.9：全 App 判斷輸贏只用這個口徑
    out["不重疊費後超額（名次權重）"] = pd.Series({h: float(np.mean(z)) if z else np.nan for h, z in inw.items()}, dtype=float)
    return out.reindex([h for h in ("short", "mid", "long") if h in out.index])


def tilt_table(B, log: list[dict], boot: int = 4000) -> list[dict]:
    """v3.49.8（RC15 第 14 頁第二個問題）：同一批封存名單，只換斜率。等權 12.5%、半斜率 15.625%→9.375%、現行 18.75%→6.25%；配對差的 90% 日期區塊區間。只看正式可比的名單。"""
    from .evidence import block_ci
    t = entry_returns(B, log)
    if t.empty:
        return []
    out = []
    for h, g in t[t["comparable"]].groupby("h"):
        g = g.sort_values("date")
        H = int(g["days"].iloc[0]) if "days" in g else 20
        for nm, k in (("等權", "eq"), ("半斜率", "half"), ("現行", "full")):
            d = (g[f"net_{k}"] - g["net_eq"]).to_numpy(float)
            lo, hi = block_ci(d, H, boot=boot, overlap=True)
            out.append({"h": h, "tilt": nm, "lists": len(g), "net": float(g[f"net_{k}"].mean()), "excess_net_net": float(g[f"xnn_{k}"].mean()), "vs_equal": float(d.mean()), "lo": lo, "hi": hi})
    return out


def independent_rows(B, matured: pd.DataFrame) -> dict:
    """{期間: [列的位置]}：由最早一份開始，下一份的進場日必須在上一份「最晚真正出場」之後。
    v3.51.0（RC17 P0-B）：以前用名目持有天數算，賣不掉順延的名單會多算出一份；資金還鎖在上一份裡，不能再拿去買下一份。"""
    out = {}
    if matured is None or matured.empty:
        return out
    days = pd.DatetimeIndex(B.days)
    real = "entry_i" in matured and "exit_i" in matured
    g0 = matured.reset_index(drop=True)
    for h, g in g0.groupby("h"):
        free, keep = -10**9, []                                                     # free＝上一份最晚在第幾天出場
        for i, x in g.sort_values("date").iterrows():
            t = int(days.searchsorted(pd.Timestamp(x["date"])))
            e, z = (int(x["entry_i"]), x["exit_i"]) if real else (t + 1, t + int(x.get("days", 20)) + 1)
            if e > free:
                keep.append(i)
                free = int(z) if z is not None and z == z else 10**9                 # 還沒結清：資金一直鎖著，後面的都不能再算
        out[h] = keep
    return out


def independent(B, matured: pd.DataFrame, col: str = "excess") -> dict:
    """已到期紀錄中，持有期互不重疊的子集合的超額報酬（col 那一欄）；怎麼算不重疊見 independent_rows。"""
    g = matured.reset_index(drop=True) if matured is not None and len(matured) else matured
    return {h: [float(g[col].iloc[i]) for i in ix] for h, ix in independent_rows(B, matured).items()}


def formal_counts(B, log: list[dict], step: int = 5, chain: list | None = None) -> pd.DataFrame:
    """v3.49.5（RC12 p.4「前瞻數量需要先對帳」）：每個期間分列——每日名單份數、其中封存（23:00 後定版）份數、
    輪動批次數（每 step 個交易日一批）、已到期份數、不重疊的已到期區間數。正式統計只用封存且到期的不重疊區間；未封存的只能標為重播／描述。
    v3.51.0（RC17）：不重疊改看真正的最晚出場日；多兩欄：能證明早於開盤的封存份數、可以當放行依據的份數（時間可證明、每席結清、行情可比、不重疊）。"""
    if not log:
        return pd.DataFrame()
    from . import sealtime as ST
    ok = {id(e) for e in ST.formal(log, chain)}
    days = pd.DatetimeIndex(B.days)
    tag = [{**e, "_ok": id(e) in ok, "_seal": bool(e.get("sealed"))} for e in log]
    t = entry_returns(B, tag) if getattr(B, "a", None) and "R" in B.a else pd.DataFrame()                       # 沒有行情陣列（只有日期）時用名目天數，不判斷結清與可比
    if t.empty:
        t = pd.DataFrame(tag)
        t["entry_i"] = [int(days.searchsorted(pd.Timestamp(d))) + 1 for d in t["date"]]
        t["exit_i"] = t["entry_i"] + t.get("days", pd.Series(20, index=t.index)).fillna(20).astype(int)
        t["matured"], t["settled"], t["comparable"] = t["exit_i"] < len(days), False, False
    rows = []
    for h in sorted({e.get("h") for e in log}):
        g = [e for e in log if e.get("h") == h]
        m = t[(t["h"] == h) & t["matured"].astype(bool)]
        n = lambda q: len(independent_rows(B, q).get(h, [])) if len(q) else 0                                    # noqa: E731,B023
        rows.append({"期間": h, "每日名單": len(g), "封存": sum(bool(e.get("sealed")) for e in g), "能證明早於開盤": sum(id(e) in ok for e in g),
                     "輪動批次": len({int(days.searchsorted(pd.Timestamp(e["date"]))) // step for e in g}), "已到期": len(m), "已結清": int(m["settled"].astype(bool).sum()),
                     "不重疊已到期": n(m), "封存且不重疊已到期（正式樣本）": n(m[m["_seal"]]), "可當放行依據": n(m[m["_ok"] & m["comparable"].astype(bool)])})
    return pd.DataFrame(rows)


def seat_sensitivity(B, log: list[dict]) -> dict:
    """v3.51.0（RC17 4.2）同一批到期名單換兩種看法，只當敏感度，不能拿來挑最好的一組：
    shifts＝不重疊序列從第幾份開始（每個起點各取一組）；drop＝每次拿掉一份的平均超額範圍。"""
    t = entry_returns(B, log)
    out = {}
    if t.empty:
        return out
    for h, g in t[t["comparable"].astype(bool)].groupby("h"):
        g = g.sort_values("date").reset_index(drop=True)
        x, H = g["excess_net_net"].to_numpy(float), int(g["days"].iloc[0]) if "days" in g else 20
        sh = []
        for k in range(min(len(g), H + 1)):
            v = independent(B, g.iloc[k:], "excess_net_net").get(h, [])
            if v:
                sh.append({"start": str(g["date"].iloc[k])[:10], "n": len(v), "mean": float(np.mean(v))})
        loo = (x.sum() - x) / (len(x) - 1) if len(x) > 1 else np.array([])
        out[h] = {"n": len(x), "mean": float(x.mean()), "shifts": sh, "flip": bool(sh) and min(q["mean"] for q in sh) < 0 < max(q["mean"] for q in sh), "drop_lo": float(loo.min()) if len(loo) else None, "drop_hi": float(loo.max()) if len(loo) else None}
    return out
