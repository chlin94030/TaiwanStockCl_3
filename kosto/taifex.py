"""v3.38 台指期（期交所 MIS）：近月台指期的即時報價（日盤 08:45～13:45、夜盤 15:00～05:00）＋盤中走勢。

* 報價：POST https://mis.taifex.com.tw/futures/api/getQuoteList（MarketType 0＝日盤、1＝夜盤；CID＝TXF），
  和 v3.33 開盤報的夜盤報價同一個來源；在非價差合約裡取成交量最大的＝近月。
* 走勢：先試期交所的 1 分 K（getChartData1M；欄位不公開，解析不到就放棄），
  解析不到時用「這個 App 執行期間每次抓到的報價」累積成線（剛啟動時只有幾個點，會標註）。
* 任何一步失敗都回傳 None／上一筆好資料，並記到系統狀態（netsafe 的 taifex）。只顯示，不進模型。
"""
from __future__ import annotations

import datetime as dt
import os
import re
import time

import numpy as np
import pandas as pd

from . import netsafe as NS

URL = os.getenv("KOSTO_TAIFEX_HOST") or "https://mis.taifex.com.tw/futures/api/"
NAME = "台指期"
_HIST: dict[str, list[tuple[pd.Timestamp, float]]] = {}
KEEP_H = 50


def _f(x) -> float:
    try:
        v = float(str(x).replace(",", ""))
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def session(now: pd.Timestamp) -> str:
    """台北時間 → "day"（08:45～13:45）／"night"（15:00～05:00）／"closed"；週末依夜盤跨日規則。"""
    t = now.time()
    wd = now.weekday()
    if wd < 5 and dt.time(8, 45) <= t < dt.time(13, 45):
        return "day"
    if (wd < 5 and t >= dt.time(15, 0)) or (0 < wd <= 5 and t < dt.time(5, 0)):
        return "night"
    return "closed"


def market_type(now: pd.Timestamp) -> str:
    """要問哪一個時段：日盤中→0；夜盤中→1；收盤後到夜盤前→0（今天日盤收盤）；05:00～08:45→1（昨晚夜盤）。"""
    s = session(now)
    if s == "day":
        return "0"
    if s == "night":
        return "1"
    t = now.time()
    return "0" if dt.time(13, 45) <= t < dt.time(15, 0) else "1"


def pick_front(rows: list[dict]) -> dict | None:
    """非價差（名稱沒有 /）、有成交價的合約中，成交量最大的＝近月。"""
    best, bv = None, -1.0
    for q in rows or []:
        nm = str(q.get("DispCName") or q.get("DispEName") or "")
        if "/" in nm:
            continue
        last, ref = _f(q.get("CLastPrice")), _f(q.get("CRefPrice"))
        if not (np.isfinite(last) and last > 0 and np.isfinite(ref) and ref > 0):
            continue
        v = _f(q.get("CTotalVolume"))
        v = v if np.isfinite(v) else 0.0
        if v > bv:
            best, bv = q, v
    return best


def parse_quote(q: dict, mtype: str, now: pd.Timestamp) -> dict:
    last, ref = _f(q.get("CLastPrice")), _f(q.get("CRefPrice"))
    diff = _f(q.get("CDiff"))
    diff = diff if np.isfinite(diff) else last - ref
    return {"name": str(q.get("DispCName") or NAME), "sid": str(q.get("SymbolID") or ""), "last": last, "ref": ref, "diff": diff,
            "chg": diff / ref if ref else np.nan, "open": _f(q.get("COpenPrice")), "high": _f(q.get("CHighPrice")), "low": _f(q.get("CLowPrice")),
            "vol": _f(q.get("CTotalVolume")), "time": str(q.get("CTime") or ""), "session": "夜盤" if mtype == "1" else "日盤",
            "asof": now, "src": "期交所 MIS"}


def quote(now: pd.Timestamp | None = None, session_=None, timeout: float = 6) -> dict | None:
    """近月台指期報價；失敗時回傳上一筆（stale 秒數）。"""
    now = now if now is not None else pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    mt = market_type(now)
    body = {"MarketType": mt, "SymbolType": "F", "KindID": "1", "CID": "TXF", "ExpireMonth": "", "RowSize": "全部",
            "PageNo": "", "SortColumn": "", "AscDesc": "A"}
    key = f"taifex:{mt}"
    t0 = time.time()
    try:
        s = session_ or _session()
        r = s.post(URL + "getQuoteList", json=body, headers={**NS.UA, "Content-Type": "application/json"}, timeout=timeout)
        r.raise_for_status()
        rows = ((r.json() or {}).get("RtData") or {}).get("QuoteList") or []
        q = pick_front(rows)
        if q is None:
            raise ValueError("沒有可用的台指期合約")
        out = parse_quote(q, mt, now)
        NS.record("taifex", True, int((time.time() - t0) * 1000))
        NS.remember(key, out)
        _append(out["last"], now)
        return {**out, "stale": 0}
    except Exception as e:  # noqa: BLE001
        NS.record("taifex", False, int((time.time() - t0) * 1000), f"{type(e).__name__}: {str(e)[:80]}")
        d, age = NS.recall(key)
        return {**d, "stale": age} if d else None


def _session():
    import requests
    return requests.Session()


def _append(px: float, now: pd.Timestamp):
    if not np.isfinite(px):
        return
    h = _HIST.setdefault("TX", [])
    ts = pd.Timestamp(now).floor("min")
    if h and h[-1][0] == ts:
        h[-1] = (ts, px)
    else:
        h.append((ts, px))
    cut = ts - pd.Timedelta(hours=KEEP_H)
    while h and h[0][0] < cut:
        h.pop(0)


def accumulated() -> pd.Series:
    h = _HIST.get("TX") or []
    return pd.Series([p for _, p in h], index=pd.DatetimeIndex([t for t, _ in h]), dtype=float)


# ---------------------------------------------------------------------------------------------- 1 分 K（盡力而為）
_TIME_KEYS = ("DateTime", "Datetime", "Time", "T", "CTime", "TradeTime", "Date")
_PX_KEYS = ("Close", "C", "CLastPrice", "Price", "P", "Last", "ClosePrice")


def _parse_time(v, day: pd.Timestamp) -> pd.Timestamp | None:
    s = str(v).strip()
    try:
        if re.fullmatch(r"\d{13}", s):
            return pd.Timestamp(int(s), unit="ms", tz="UTC").tz_convert("Asia/Taipei").tz_localize(None)
        if re.fullmatch(r"\d{10}", s):
            return pd.Timestamp(int(s), unit="s", tz="UTC").tz_convert("Asia/Taipei").tz_localize(None)
        if re.fullmatch(r"\d{14}", s):
            return pd.Timestamp(dt.datetime.strptime(s, "%Y%m%d%H%M%S"))
        if re.fullmatch(r"\d{12}", s):
            return pd.Timestamp(dt.datetime.strptime(s, "%Y%m%d%H%M"))
        if re.fullmatch(r"\d{6}", s):
            return day + pd.Timedelta(hours=int(s[:2]), minutes=int(s[2:4]), seconds=int(s[4:]))
        if re.fullmatch(r"\d{4}", s):
            return day + pd.Timedelta(hours=int(s[:2]), minutes=int(s[2:]))
        if re.fullmatch(r"\d{1,2}:\d{2}(:\d{2})?", s):
            p = [int(x) for x in s.split(":")]
            return day + pd.Timedelta(hours=p[0], minutes=p[1], seconds=p[2] if len(p) > 2 else 0)
        t = pd.Timestamp(s)
        return t.tz_convert("Asia/Taipei").tz_localize(None) if t.tzinfo else t
    except (ValueError, OverflowError):
        return None


def _find_records(js) -> list[dict]:
    """在回應裡找「一串有時間和價格欄位的紀錄」。"""
    stack = [js]
    while stack:
        x = stack.pop()
        if isinstance(x, list) and len(x) >= 3 and all(isinstance(r, dict) for r in x[:3]):
            k = set(x[0])
            if k & set(_TIME_KEYS) and k & set(_PX_KEYS):
                return x
        if isinstance(x, dict):
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(v for v in x if isinstance(v, (dict, list)))
    return []


def parse_chart(js, now: pd.Timestamp) -> pd.Series:
    """1 分 K 回應 → 價格序列（台北時間）；夜盤跨午夜：時間比現在晚超過 1 小時的視為前一天。"""
    recs = _find_records(js)
    if not recs:
        return pd.Series(dtype=float)
    tk = next(k for k in _TIME_KEYS if k in recs[0])
    pk = next(k for k in _PX_KEYS if k in recs[0])
    day = pd.Timestamp(now).normalize()
    pts = {}
    for r in recs:
        t, p = _parse_time(r.get(tk), day), _f(r.get(pk))
        if t is None or not (np.isfinite(p) and p > 0):
            continue
        if t > now + pd.Timedelta(hours=1):
            t -= pd.Timedelta(days=1)
        pts[t] = p
    return pd.Series(pts, dtype=float).sort_index()


def chart(sid: str, now: pd.Timestamp | None = None, session_=None, timeout: float = 6) -> pd.Series:
    now = now if now is not None else pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    if not sid:
        return pd.Series(dtype=float)
    try:
        s = session_ or _session()
        r = s.post(URL + "getChartData1M", json={"SymbolID": sid}, headers={**NS.UA, "Content-Type": "application/json"},
                   timeout=timeout)
        r.raise_for_status()
        return parse_chart(r.json(), now)
    except Exception:  # noqa: BLE001
        return pd.Series(dtype=float)


def sync_data(now: pd.Timestamp | None = None) -> dict | None:
    """給台美同步走勢用的格式：{"s", "prev", "price", "time", "src", "acc"}；acc＝走勢是 App 累積的點。"""
    now = now if now is not None else pd.Timestamp.now(tz="Asia/Taipei").tz_localize(None)
    q = quote(now)
    if not q:
        return None
    key = "taifex:chart"
    s = chart(q.get("sid", ""), now)
    acc = False
    if len(s) >= 5:
        NS.remember(key, s)
    else:
        old, _ = NS.recall(key)
        s = old if isinstance(old, pd.Series) and len(old) else accumulated()
        acc = not (isinstance(old, pd.Series) and len(old))
    if not len(s) or s.index[-1] < now - pd.Timedelta(minutes=2):
        s = pd.concat([s, pd.Series([q["last"]], index=[pd.Timestamp(now).floor("min")])])
        s = s[~s.index.duplicated(keep="last")].sort_index()
    return {"s": s, "prev": q["ref"], "price": q["last"], "time": s.index[-1], "stale": q.get("stale", 0), "acc": acc, "quote": q}
