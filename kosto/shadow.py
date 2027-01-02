"""v3.49.8 影子線當日封存（RC15 第 13、15 頁）。

觀察名單（kosto.watch）的前瞻數字是「從歷史起點重跑，再切出登錄日之後」——會帶入登錄前的部位，也會在程式修正後跟著變。那只能叫回算。
這裡把每條線當天選出的名單與權重原樣存下來，和 B0 用同一條規則封存（資料定版、台北 23:00 之後、不覆寫）；
正式比較只用「同一天都有封存、都到期、席位完整、0050 同樣開盤對開盤」的名單配對。舊日回算不得併入。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .replay import linear_weights
from .seatbook import tilt_weights

KEEP = 800                                                           # 每條線每個期間保留幾份；要放得下 12 份不重疊的長線名單（v3.49.9；以前 260 份：長線最多 4 份、中線剛好 12 份，漏一天就不夠）
NEED = 12                                                            # 不重疊份數不到 12 份不下判斷
TILT = {"TILT0": 0.0, "TILT5": 0.5}


def latest_picks(B, view, W: list, spec, tranches: pd.DataFrame | None, S: int) -> list[str]:
    """最新換股日的名單（含續抱規則）。最新一期還沒有進場日，不在回測的逐批表裡，所以要用同一份資金上一期的名單再選一次。"""
    from .backtest import choose
    nt = max(1, spec.H // spec.step)
    prev = []
    if tranches is not None and len(tranches):
        r = tranches[tranches["i"] == S - 1 - nt]
        if len(r):
            t = {x: k for k, x in enumerate(B.tickers)}
            prev = [t[x] for x in r.iloc[0]["picks"] if x in t]
    w = W[S - 1]
    if w is None:
        return []
    picks, _, sm = choose(B, view, S - 1, w, prev, spec)
    return [B.tickers[j] for j in sorted(picks, key=lambda j: -sm.get(j, 0))]


def entry(key: str, picks: list[str]) -> dict:
    w = tilt_weights(len(picks), TILT[key]).tolist() if key in TILT else linear_weights(len(picks))
    return {"picks": picks, "w": [round(float(x), 9) for x in w]}


def seal(prev: dict | None, lists: dict | None, res: dict, now=None) -> dict:
    """lists＝{"date", "rows": {key: {h: {"picks", "w", "days"}}}}（kosto.watch.evaluate 產生）。名單日和今天的研究不同 → 不寫。"""
    st = {k: dict(v) for k, v in (prev or {}).items()}
    d = str((res.get("protocol") or {}).get("last_date", ""))
    if not lists or lists.get("date") != d:
        return st
    from . import sealtime as ST
    m = ST.qualify(d, bool((res.get("data_status") or {}).get("final")), now)                                          # v3.51.0（RC17 P0-A）和正式名單同一個資格判斷
    for key, hs in lists["rows"].items():
        if d < str(hs.get("since", "")):
            continue
        box = st.setdefault(key, {})
        for h, x in hs.items():
            if h == "since":
                continue
            old = list(box.get(h) or [])
            if any(e["date"] == d and e.get("sealed") for e in old) or (old and max(e["date"] for e in old) > d):
                continue                                              # 已封存不覆寫；日期倒退不寫
            if m["state"] == "late" and any(e["date"] == d and not e.get("late") for e in old):
                continue                                              # 已經可以成交了：開盤前寫過的預覽留著，不換成事後的版本
            e = {"date": d, "h": h, "days": int(x["days"]), "picks": x["picks"], "w": x["w"], **({"acct": x["acct"]} if x.get("acct") else {}), **({"spec": x["spec"]} if x.get("spec") else {}), **({} if x["picks"] else {"state": "空手"})}
            e |= ST.stamp(e, m, res.get("meta")) if m["ok"] else {"late": m["why"], "at": m["at"].isoformat(timespec="seconds")} if m["state"] == "late" else {}
            box[h] = ([q for q in old if q["date"] != d] + [e])[-KEEP:]
    return st


def compare(B, lines: dict | None, base_log: list | None, chain: list | None = None) -> list[dict]:
    """每條線：封存份數、到期可比份數、不重疊份數、和 B0 同一天名單的費後差（各自封存時的權重）。
    v3.51.0（RC17 P0-B、P0-E）：每一席和同一段時間的 0050 比；比 0050 的那一欄兩邊都扣成本（excess_net_net）；不重疊看兩份名單最晚真正出場的那一天；
    過了截止才封存的不收；判斷只看「能證明早於開盤」的份數（proven）。"""
    from . import forward as FW
    from . import sealtime as ST
    from .evidence import block_ci, reading
    from .loop import official_map
    off = official_map(chain)
    late = ("過了截止", "內容被改過", "時間不對")
    pb = {(str(e["date"]), e["h"]): ST.proof(e, off.get(str(e["date"]))) for e in base_log or [] if e.get("sealed")}
    b = FW.entry_returns(B, [e for e in base_log or [] if e.get("sealed") and pb[(str(e["date"]), e["h"])]["kind"] not in late])
    bx = {(str(r.date), r.h): r for r in b.itertuples()} if len(b) else {}
    out = []
    for key, hs in (lines or {}).items():
        for h, log in hs.items():
            ps = [(e, ST.proof(e)) for e in log if e.get("sealed")]
            sl = [e for e, p in ps if p["kind"] not in late]
            good = {str(e["date"]) for e, p in ps if p["ok"] and pb.get((str(e["date"]), h), {}).get("ok")}
            t = FW.entry_returns(B, sl) if sl else pd.DataFrame()
            rows = []
            for r in (t.itertuples() if len(t) else ()):
                q = bx.get((str(r.date), h))
                if not r.comparable or q is None or not q.comparable:
                    continue
                rows.append({"date": str(r.date), "h": h, "days": int(r.days), "excess": float(r.excess_net_net - q.excess_net_net), "x0050": float(r.excess_net_net), "entry_i": int(r.entry_i), "exit_i": int(max(r.exit_i, q.exit_i))})
            g = pd.DataFrame(rows)
            H = int(sl[0]["days"]) if sl else 0
            n = lambda q: len(FW.independent(B, q).get(h, [])) if len(q) else 0                             # noqa: E731,B023
            ind, prov = n(g), n(g[g["date"].isin(good)]) if len(g) else 0
            lo, hi = block_ci(g["excess"].to_numpy(float), H, overlap=True) if len(g) else (np.nan, np.nan)
            m = lambda k: float(g[k].mean()) if len(g) else None                                            # noqa: E731,B023
            out.append({"key": key, "h": h, "listed": len(log), "sealed": len(sl), "rejected": len(ps) - len(sl), "comparable": len(g), "independent": ind, "proven": prov, "vs_b0": m("excess"), "excess_net_net": m("x0050"), "lo": lo, "hi": hi,
                        "text": "還沒有到期的封存名單" if not len(g) else (f"不重疊只有 {ind} 份，不下判斷" if ind < NEED else f"能證明早於開盤的只有 {prov} 份，不下判斷" if prov < NEED else reading(lo, hi, len(g), H, "比 B0 好", "比 B0 差", "分不出來"))})
    return out
