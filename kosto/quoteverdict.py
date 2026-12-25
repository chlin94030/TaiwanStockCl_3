"""v3.49.6 報價判斷（quote-2）：全 App 只有這一份規則，四個問題分開回答。

四個輸出（RC13 第 6、7 頁；不再用一個狀態混著講）
  feed     來源健康：OK／STALE（快照或收件逾 20 秒）／INCIDENT（逾 10 分鐘）／NONE
  display  主欄能不能放價格：最後成交 ≤ 120 秒才放；否則留空，另列最後成交
  review   能不能進「人工複核」提示（仍不自動下單）：條件全部成立才 True
  depth    委買賣是否兩邊都有：TWO／ONE／CROSSED／UNKNOWN；只有要主張「量」時才看檔量

時間
  trade_ts 最後成交時間。富果＝lastTrade.time；證交所快照沒有成交時間，只能由「累計量有增加的兩次快照」推定，取保守的那一端
           （成交發生在上一次快照之後 → 用上一次快照時間）。z 只是「這次快照看到的成交價」，不是新的一筆成交。
  vendor_ts 供應商快照時間；recv 用單調時鐘算經過秒數（系統時間被校正也不會變年輕）；decide＝判斷時刻。
  必須 trade ≤ vendor ≤ recv ≤ decide（容忍 2 秒時鐘差）。未來時間、順序顛倒、時間不明 → 一律不觸發，也不改寫成 0 秒。
時段：08:30–09:00、13:25–13:30 是集合競價試算（TWSE 交易制度），揭示的是模擬成交，不進人工複核。
冷門與故障分開：來源正常但沒有新成交＝NO_NEW_TRADE；來源沒更新＝FEED_STALE。
門檻（20／60／120／600 秒）是本專案設定，不是交易所標準。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RULE = "quote-2"
TZ = "Asia/Taipei"
SNAP_OK, TRADE_OK, BLANK_AFTER, INCIDENT_AFTER = 20.0, 60.0, 120.0, 600.0
SKEW = 2.0                                                         # 時鐘容忍（秒）
AUCTIONS = ((510, 540), (805, 811))                                # 台北分鐘：08:30–09:00、13:25–13:30（13:30 那一分鐘仍可能是暫緩收盤）
TRADE_KINDS = ("trade", "fugle")
STATE_ZH = {"review": "可人工複核", "no_action": "只顯示・不給操作", "thin": "近期無成交", "blank": "現價暫停", "incident": "報價事故",
            "conflict": "來源衝突・隔離", "closed": "非盤中"}


def _now_ep(now) -> float:
    t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    t = t.tz_localize(TZ) if t.tzinfo is None else t
    return float(t.timestamp())


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) else None


def stamps(q: dict, now=None) -> dict:
    """四個時刻（epoch 秒）。沒有的就是 None——不拿別的時間代替。recv 有單調時鐘年齡時以它為準。"""
    q = q or {}
    ne = _now_ep(now)
    age = _num(q.get("recv_age"))
    if age is None:
        age = _num(q.get("age"))
    recv = ne - age if age is not None else _num(q.get("recv_ts"))
    return {"trade_ts": _num(q.get("trade_ts")), "vendor_ts": _num(q.get("vendor_ts")), "recv_ts": recv, "decide_ts": ne}


def in_session(now=None) -> bool:
    from .sessions import clock, local
    try:
        return clock("TW", local("TW", now if now is not None else pd.Timestamp.now(tz=TZ)))["phase"] == "盤中"
    except Exception:  # noqa: BLE001
        return False


def in_auction(now=None) -> bool:
    t = pd.Timestamp(_now_ep(now), unit="s", tz="UTC").tz_convert(TZ)
    m = t.hour * 60 + t.minute
    return any(a <= m < b for a, b in AUCTIONS)


def order_fault(s: dict) -> str:
    """時間順序：trade ≤ vendor ≤ recv ≤ decide（容忍 SKEW 秒）。回傳空字串＝正常。"""
    names = (("trade_ts", "成交"), ("vendor_ts", "快照"), ("recv_ts", "收件"), ("decide_ts", "判斷"))
    have = [(s[k], z) for k, z in names if s[k] is not None]
    for (a, za), (b, zb) in zip(have, have[1:]):
        if a > b + SKEW:
            return f"{za}時間晚於{zb}時間 {a - b:.0f} 秒"
    return ""


def depth(q: dict) -> str:
    """委買賣狀態。size 欄只是附帶資訊，不主張可成交量。"""
    b, a = _num((q or {}).get("bid")), _num((q or {}).get("ask"))
    b, a = (b if b and b > 0 else None), (a if a and a > 0 else None)
    if b is None and a is None:
        return "UNKNOWN"
    if b is None or a is None:
        return "ONE"
    return "CROSSED" if b >= a else "TWO"


def feed_state(ages: dict) -> str:
    known = [ages[k] for k in ("vendor", "recv") if ages[k] is not None]
    if not known:
        return "NONE"
    return "INCIDENT" if max(known) > INCIDENT_AFTER else "STALE" if max(known) > SNAP_OK else "OK"


def verdict(q: dict | None, now=None, session: bool | None = None, delayed_only: bool = False, auction: bool | None = None) -> dict:
    """回傳 {state, zh, show_price, review, feed, trade_state, depth, ages, ttl, reasons}。ttl＝這個 review 最多還能亮幾秒（畫面用它自行到期）。"""
    s = stamps(q, now)
    ages = {k: (s["decide_ts"] - s[f"{k}_ts"]) if s[f"{k}_ts"] is not None else None for k in ("trade", "vendor", "recv")}
    sess = in_session(now) if session is None else bool(session)
    dp = depth(q)

    def out(state, show, why, review=False, ttl=0.0, trade_state=""):
        return {"state": state, "zh": STATE_ZH[state], "show_price": show, "review": review, "feed": fs, "trade_state": trade_state, "depth": dp, "ages": ages,
                "ttl": round(max(0.0, ttl), 3), "reasons": why, "rule": RULE}
    fs = feed_state(ages)
    if not sess:
        return out("closed", True, ["非盤中"])
    if q and q.get("conflict"):
        return out("conflict", False, ["兩來源同一筆成交的價格不符"])
    if delayed_only or not q:
        return out("blank", False, ["只有延遲分 K，沒有即時成交"], trade_state="FEED_STALE")
    if fs == "INCIDENT":
        return out("incident", False, [f"收件或快照已 {max(a for a in (ages['recv'], ages['vendor']) if a is not None) / 60:.0f} 分鐘"], trade_state="FEED_STALE")
    fault = order_fault(s)
    if fault:
        return out("no_action", ages["trade"] is not None and -SKEW <= ages["trade"] <= BLANK_AFTER, [f"時間順序不合理：{fault}"])
    ts = "UNKNOWN" if ages["trade"] is None else "FRESH" if ages["trade"] <= TRADE_OK else ("NO_NEW_TRADE" if fs == "OK" else "FEED_STALE")
    why = []
    src = str(q.get("src") or "")
    if in_auction(now) if auction is None else auction:
        why.append("集合競價試算時段，揭示的是模擬成交")
    if q.get("trial") or src == "trial":
        why.append("試撮價不是成交")
    if q.get("halted"):
        why.append("暫停交易或暫緩撮合")
    if src not in TRADE_KINDS:
        why.append({"pz": "最近成交（時間未明）", "bid": "只有委買價", "ask": "只有委賣價", "limit_up": "漲停鎖住，沒有賣方", "limit_down": "跌停鎖住，沒有買方"}.get(
            src, f"來源 {src or '未知'} 沒有可驗證的成交時間"))
    if ages["trade"] is None:
        why.append("成交時間未明（需兩次快照的累計量確認）")
    elif ages["trade"] > TRADE_OK:
        why.append(f"最後成交 {ages['trade']:.0f} 秒前（＞{TRADE_OK:.0f}）" + ("；來源正常，近期無新成交" if ts == "NO_NEW_TRADE" else ""))
    for k, nm in (("vendor", "快照"), ("recv", "收件")):
        if ages[k] is None:
            why.append(f"沒有{nm}時間")
        elif ages[k] > SNAP_OK:
            why.append(f"{nm} {ages[k]:.0f} 秒前（＞{SNAP_OK:.0f}）")
    if q.get("suspect"):
        why.append("兩來源價差過大，等下一筆成交確認")
    if q.get("tier") == "browse":
        why.append("備援容量外，只顯示")
    if dp != "TWO":
        why.append({"UNKNOWN": "沒有委買賣報價", "ONE": "只有單邊報價", "CROSSED": "委買價不低於委賣價"}[dp])
    if ages["trade"] is not None and ages["trade"] > BLANK_AFTER:
        return out("thin" if ts == "NO_NEW_TRADE" else "blank", False, why, trade_state=ts)
    if why:
        return out("no_action", True, why, trade_state=ts)
    ttl = min(TRADE_OK - ages["trade"], SNAP_OK - ages["vendor"], SNAP_OK - ages["recv"])
    return out("review", True, [], True, ttl, ts)


def same_event_conflict(rows: list[dict], tick: float = 1e-9) -> bool:
    """第一層：同標的、同日、同時刻、同序號（serial）卻價格不同 → 衝突，隔離。只有同一秒不足以證明是同一筆。"""
    keyed = {}
    for r in rows:
        if not r.get("serial") or not r.get("time") or not r.get("date"):
            continue
        k = (str(r.get("ticker")), str(r["date"]), str(r["time"])[:8], str(r["serial"]))
        keyed.setdefault(k, []).append(float(r.get("price", np.nan)))
    return any(len(v) > 1 and (np.nanmax(v) - np.nanmin(v)) > tick for v in keyed.values())


def divergence(rows: list[dict], within: float = 10.0, pct: float = 0.005, ticks: int = 3) -> bool:
    """第二層：不能證明同一筆，但兩來源最後成交相隔 ≤ 10 秒、價差超過 max(0.5%, 3 檔) → 可疑，先撤提示、不取平均。"""
    from .books import tick
    x = [(float(r["trade_ts"]), float(r["price"])) for r in rows if _num(r.get("trade_ts")) is not None and _num(r.get("price")) is not None and str(r.get("src")) in TRADE_KINDS]
    for i, (ta, pa) in enumerate(x):
        for tb, pb in x[i + 1:]:
            if abs(ta - tb) <= within and abs(pa - pb) > max(pct * min(pa, pb), ticks * tick(min(pa, pb))):
                return True
    return False


class TradeTracker:
    """證交所快照 → 最後成交時間的保守推定（每檔一份狀態）。

    累計量比上一次快照多 → 這段期間有成交，發生在（上次快照, 這次快照]；取左端當成交時間，寧可報老、不報新。
    累計量沒變 → 沒有新成交：成交時間不變，價格沿用上次看到的成交價（z 可能變成 "-"）。
    第一次看到、換日、累計量變小、沒有量或沒有快照時間 → 成交時間未明，不觸發提示。"""

    def __init__(self):
        self.s: dict = {}

    def update(self, ch, r: dict) -> dict:
        r = dict(r)
        vol, vt, day = _num(r.get("volume")), _num(r.get("vendor_ts")), str(r.get("date") or "")
        px = _num(r.get("price")) if str(r.get("src")) == "trade" else None
        p = self.s.get(ch)
        if vol is None or vt is None or p is None or p["day"] != day or vol < p["vol"]:
            if vol is not None and vt is not None:
                self.s[ch] = {"day": day, "vol": vol, "vt": vt, "px": px, "lo": None, "hi": None}
            else:
                self.s.pop(ch, None)
            r.update(trade_ts=None, trade_ts_hi=None, trade_basis="unknown")
            return r
        if vt < p["vt"]:                                            # 較舊的快照晚到：不倒退
            r.update(trade_ts=p["lo"], trade_ts_hi=p["hi"], trade_basis="volume_step" if p["lo"] else "unknown", late=True)
            return r
        if vol > p["vol"]:
            p.update(lo=p["vt"], hi=vt, px=px)
        elif p["px"] is None and px is not None:
            p["px"] = px
        p.update(vol=vol, vt=vt)
        if px is None and p["px"] is not None and p["lo"] is not None:
            r.update(price=p["px"], src="trade", carried=True)
            pv = _num(r.get("prev"))
            r["chg"] = p["px"] / pv - 1 if pv else np.nan
        r.update(trade_ts=p["lo"], trade_ts_hi=p["hi"], trade_basis="volume_step" if p["lo"] is not None else "unknown")
        return r
