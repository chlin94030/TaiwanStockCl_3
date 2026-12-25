"""v3.49.6 報價品質監測。

3.49.5 版有三個錯：宣稱「不論有沒有人看畫面」，其實沒人看就沒有紀錄；「獨立複算」用的是同一個函式的輸出，抓不到畫面真正的錯；
心跳只留 2.8 小時，前段會被誤判成缺格。現在：
* 開啟監測（KOSTO_MONITOR=1）時，標的＝開盤前封存的預定清單，背景照清單輪詢；沒開監測時只記「頁面正在看」的代號，並標 basis=viewer。
* 本模組只統計可用率與延遲。誤亮一律由 verification/independent_audit.py 從原始封包與畫面紀錄重算，這裡不自己打分數。
* 心跳以「分鐘」為單位記錄，保留 3 天。
* capacity()／outage()：備援容量的精確算式（RC13 第 6 頁），只說明設計上限，不是實測。
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np
import pandas as pd

from . import quoteverdict as QV

TZ = "Asia/Taipei"


def grid(day, every: int = 60, start: str = "09:00:00", end: str = "13:29:59") -> list[float]:
    """交易日盤中的觀測格起點（epoch 秒，每分鐘一格）；非交易日（含臨時休市）回傳空。"""
    from .sessions import trading
    d = pd.Timestamp(day).date()
    if not trading("TW", d):
        return []
    t0 = pd.Timestamp(f"{d} {start}").tz_localize(TZ)
    t1 = pd.Timestamp(f"{d} {end}").tz_localize(TZ)
    return [float(x.timestamp()) for x in pd.date_range(t0, t1, freq=f"{every}s")]


class Monitor:
    """觀測紀錄（記憶體內）。record() 由 QuoteHub 背景執行緒呼叫。"""

    def __init__(self, maxlen: int = 40000):
        self.obs: deque = deque(maxlen=maxlen)
        self.beats: dict[int, int] = {}                   # epoch 分鐘 → 次數

    def beat(self, ts: float) -> bool:
        """記心跳；回傳這一分鐘是不是第一次。"""
        m = int(float(ts) // 60)
        new = m not in self.beats
        self.beats[m] = self.beats.get(m, 0) + 1
        if new and len(self.beats) > 4400:
            for k in sorted(self.beats)[:-4320]:
                self.beats.pop(k)
        return new

    def record(self, ts: float, rows: list[dict], targets, basis: str = "viewer") -> int:
        """rows：hub.get() 的列；targets：應觀測的頻道。沒有列的標的記為缺報。"""
        by = {r.get("_ch"): r for r in rows}
        now = pd.Timestamp(ts, unit="s", tz="UTC")
        for ch in targets:
            r = by.get(ch)
            if r is None:
                self.obs.append({"ts": ts, "ch": ch, "state": "missing", "cat": "缺報", "basis": basis})
                continue
            v = QV.verdict(r, now, session=True, delayed_only=bool(r.get("delayed_only")))
            a, s = v["ages"], QV.stamps(r, now)
            self.obs.append({"ts": ts, "ch": ch, "state": v["state"], "cat": category(v, r), "feed": r.get("feed"), "feed_state": v["feed"], "trade_state": v["trade_state"],
                             "depth": v["depth"], "price": r.get("price"), "trade_age": a["trade"], "vendor_age": a["vendor"], "recv_age": a["recv"],
                             "transport": (s["recv_ts"] - s["vendor_ts"]) if s["recv_ts"] is not None and s["vendor_ts"] is not None else None, "tier": r.get("tier"),
                             "date": r.get("date"), "time": r.get("time"), "serial": r.get("serial"), "ticker": r.get("ticker"), "basis": basis})
        return len(targets)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame(list(self.obs))


def category(v: dict, r: dict) -> str:
    """每格一類；冷門（來源正常、沒有新成交）與故障（來源沒更新）分開。"""
    s = v["state"]
    if s == "review":
        return "合格"
    if s == "conflict" or r.get("suspect"):
        return "來源不一致"
    if s == "incident" or v["feed"] in ("STALE", "INCIDENT", "NONE"):
        return "只剩延遲分K" if r.get("delayed_only") else "來源沒更新"
    if r.get("delayed_only"):
        return "只剩延遲分K"
    why = " ".join(v.get("reasons") or [])
    for k, z in (("時間順序", "時間順序不合理"), ("試", "集合競價試算"), ("暫停", "暫停交易"), ("容量外", "備援容量外")):
        if k in why:
            return z
    if v["trade_state"] == "NO_NEW_TRADE":
        return "冷門無新成交"
    if v["trade_state"] == "UNKNOWN":
        return "成交時間未明"
    return "單邊或無報價" if v["depth"] != "TWO" else "其他"


def _pct(x) -> dict:
    a = pd.to_numeric(pd.Series(x), errors="coerce").dropna()
    if not len(a):
        return {"n": 0, "p50": None, "p95": None, "p99": None}
    return {"n": int(len(a)), "p50": float(a.quantile(.5)), "p95": float(a.quantile(.95)), "p99": float(a.quantile(.99))}


def metrics(obs: pd.DataFrame, scheduled: int | None = None, refs: pd.DataFrame | None = None) -> dict:
    """每日統計。scheduled＝預定格數（含程序沒在跑的缺格）；refs＝券商參照價（ticker, date, time, serial?, price）。
    沒有任何一筆配得上參照價 → ref.state＝「無法判定」，不寫成 0 差異。"""
    if obs is None or not len(obs):
        return {"scheduled": scheduled or 0, "observed": 0, "availability": None, "cats": {}, "latency": {}, "ref": None, "basis": None}
    n = int(scheduled if scheduled is not None else len(obs))
    good = int((obs["state"] == "review").sum())
    cats = obs["cat"].value_counts().to_dict()
    if n > len(obs):
        cats["缺格（程序未執行）"] = n - len(obs)
    lat = {k: _pct(obs[k]) for k in ("trade_age", "vendor_age", "transport", "recv_age") if k in obs}
    ref = None
    if refs is not None and len(refs):
        key = ["ticker", "date", "time"] + (["serial"] if "serial" in refs and "serial" in obs and refs["serial"].notna().any() else [])
        o = obs.dropna(subset=["price"]).copy()
        rf = refs.copy()
        for k in key:
            o[k], rf[k] = o[k].astype(str), rf[k].astype(str)
        o["time"], rf["time"] = o["time"].str[:8], rf["time"].str[:8]
        m = o.merge(rf.drop_duplicates(key), on=key, how="left", suffixes=("", "_ref"))
        hit = m["price_ref"].notna()
        if hit.any():
            bp = (m.loc[hit, "price"].astype(float) / m.loc[hit, "price_ref"].astype(float) - 1).abs() * 1e4
            ref = {"state": "已比對", "matched": int(hit.sum()), "total": int(len(m)), "match_rate": float(hit.mean()), "bp_p50": float(bp.median()), "bp_max": float(bp.max())}
        else:
            ref = {"state": "無法判定", "matched": 0, "total": int(len(m)), "match_rate": 0.0, "bp_p50": None, "bp_max": None}
    return {"scheduled": n, "observed": int(len(obs)), "availability": good / n if n else None, "cats": cats, "latency": lat, "ref": ref,
            "basis": sorted(obs["basis"].dropna().unique()) if "basis" in obs else None}


def grid_gaps(beats, grid_ts) -> int:
    """觀測格那一分鐘沒有心跳＝程序沒在跑（缺格）。beats 可為 Monitor.beats 或 epoch 秒的序列。"""
    have = set(beats) if isinstance(beats, dict) else {int(float(b) // 60) for b in beats}
    return sum(1 for g in grid_ts if int(g // 60) not in have)


# ------------------------------------------------------------------------------------------------ 備援容量（精確算式）
def capacity(n: int, latency: float = 0.0, batch: int = 8, period: float = 10.0, snap: float = QV.SNAP_OK) -> float:
    """n 檔輪流、每輪 batch 檔、每 period 秒一輪：單檔有多少時間比例的快照年齡 ≤ snap 秒（穩態上限）。"""
    cycle = math.ceil(n / batch) * period
    return min(1.0, max(0.0, snap - latency) / cycle)


def outage(n: int, length: float = 2917.0, start: float = 30.0, batch: int = 8, period: float = 10.0, snap: float = QV.SNAP_OK, latency: float = 0.0) -> dict:
    """主來源在 t=0 給出最後一次快照後停 length 秒；t≥start 起備援每 period 秒一輪、輪流服務。
    回傳最後一組第一次收到的秒數、第一輪就等超過 60 秒的檔數、整段合格時間比例、輪數與 HTTP 請求數（富果每檔一次）。"""
    groups = math.ceil(n / batch)
    rounds = math.floor((length - start - 1e-9) / period) + 1
    sizes = [min(batch, n - g * batch) for g in range(groups)]
    ok = 0.0
    for g in range(groups):
        rec = [0.0] + [start + period * r for r in range(g, rounds, groups)]
        cov = 0.0
        for a, b in zip(rec, rec[1:] + [length]):
            cov += max(0.0, min(snap - latency if a > 0 else snap, b - a))
        ok += sizes[g] * cov
    first = [start + period * g for g in range(groups)]
    return {"n": n, "steady": capacity(n, latency, batch, period, snap), "last_first": first[-1], "over60": sum(s for f, s in zip(first, sizes) if f > 60),
            "qualified": ok / (n * length), "rounds": rounds, "http": rounds * batch if n >= batch else rounds * n}
