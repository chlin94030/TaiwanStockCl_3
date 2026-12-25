"""v2.1.1 當日分時走勢：Yahoo Finance chart API（免金鑰，1～2 分鐘一筆）＋台股盤中最新價（證交所 MIS，約 5 秒延遲）。

平盤（昨收）的取法：Yahoo 的 previousClose／chartPreviousClose 不可靠——2026-11-04 實測 ^TWII 給 44,920.1，
實際昨收是 43,307.54（＝收盤 42,948.91 − 今日漲跌 −358.63）。因此依序使用：
  1. fulldayPrice − fulldayChange（Yahoo 自己算好的今日漲跌，^TWII 也正確）
  2. regularMarketPrice ÷ (1 + regularMarketChangePercent)
  3. previousClose、chartPreviousClose（最後才用）
台股盤中再以證交所 MIS 的「昨收」覆蓋（官方數字），並把 MIS 最新成交價接在走勢最後（Yahoo 台股可能延遲）。

只用於顯示，不影響選股模型。
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests

YAHOO = os.getenv("KOSTO_YAHOO_HOST") or "https://query1.finance.yahoo.com/v8/finance/chart/"   # 環境變數只供測試
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
TZ = "Asia/Taipei"
TAIEX = "^TWII"                      # Yahoo 沒有櫃買指數的分時（^TWOII 不存在）→ 櫃買只顯示 MIS 即時數字


def yahoo_symbol(ticker: str, board: str) -> str:
    b = str(board).upper()
    return f"{ticker}.TWO" if b.startswith("TP") or b == "OTC" else f"{ticker}.TW"


def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _periods(meta: dict) -> list[tuple[int, int]]:
    tp = meta.get("tradingPeriods")
    if isinstance(tp, dict):                       # 有盤前盤後時是 {"pre":…, "regular":…, "post":…}
        tp = tp.get("regular") or []
    out = []
    for g in tp or []:
        for p in (g if isinstance(g, list) else [g]):
            if isinstance(p, dict) and "start" in p and "end" in p:
                out.append((int(p["start"]), int(p["end"])))
    if not out:
        r = ((meta.get("currentTradingPeriod") or {}).get("regular") or {})
        if "start" in r and "end" in r:
            out.append((int(r["start"]), int(r["end"])))
    return sorted(set(out))


def prev_close(meta: dict) -> float:
    fp, fc = _f(meta.get("fulldayPrice")), _f(meta.get("fulldayChange"))
    px, pct = _f(meta.get("regularMarketPrice")), _f(meta.get("regularMarketChangePercent"))
    for v in (fp - fc if np.isfinite(fp) and np.isfinite(fc) else np.nan,
              px - fc if np.isfinite(px) and np.isfinite(fc) and not np.isfinite(fp) else np.nan,
              px / (1 + pct / 100) if np.isfinite(px) and np.isfinite(pct) and pct > -100 else np.nan,
              _f(meta.get("previousClose")), _f(meta.get("chartPreviousClose"))):
        if np.isfinite(v) and v > 0:
            return float(v)
    return np.nan


def _local(ts) -> pd.DatetimeIndex:
    return pd.to_datetime(np.asarray(ts, dtype="int64"), unit="s", utc=True).tz_convert(TZ).tz_localize(None)


def parse_chart(payload: dict, sym: str = "") -> dict | None:
    """Yahoo chart JSON → 最近一個交易時段的分時資料（時間一律換成台北時間、不帶時區）。"""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        return None
    m = res[0] or {}
    meta = m.get("meta") or {}
    ts = m.get("timestamp") or []
    q = (((m.get("indicators") or {}).get("quote") or [{}])[0]) or {}
    n = len(ts)

    def col(name):
        a = list(q.get(name) or [])
        return (a + [None] * n)[:n]
    cl, op, vo = col("close"), col("open"), col("volume")
    rows = [(int(t), _f(c), _f(o), _f(v)) for t, c, o, v in zip(ts, cl, op, vo) if np.isfinite(_f(c))]
    if not rows:
        return None
    per = _periods(meta)
    last_t = rows[-1][0]
    start, end = rows[0][0], last_t
    for s, e in per:                                # 取包含最後一筆資料的交易時段
        if s - 600 <= last_t <= e + 600:
            start, end = s, e
    rows = [r for r in rows if start - 600 <= r[0] <= end + 600] or rows
    t = np.array([r[0] for r in rows])
    v = np.array([r[1] for r in rows], float)
    vol = np.array([r[3] for r in rows], float)
    prev = prev_close(meta)
    if not np.isfinite(prev) or abs(v[0] / prev - 1) > 0.35:          # 平盤明顯不合理 → 退回第一筆開盤
        prev = float(rows[0][2]) if np.isfinite(rows[0][2]) else float(v[0])
    hi, lo = _f(meta.get("regularMarketDayHigh")), _f(meta.get("regularMarketDayLow"))
    rmt = int(meta.get("regularMarketTime") or last_t)
    same = start - 600 <= rmt <= end + 4 * 3600                       # meta 的高低是不是這個時段的
    hi = float(max(hi, v.max())) if same and np.isfinite(hi) and abs(hi / v.max() - 1) < 0.2 else float(v.max())
    lo = float(min(lo, v.min())) if same and np.isfinite(lo) and abs(lo / v.min() - 1) < 0.2 else float(v.min())
    px = _f(meta.get("regularMarketPrice"))
    last = float(px) if same and np.isfinite(px) and abs(px / v[-1] - 1) < 0.2 else float(v[-1])
    opn = rows[0][2] if np.isfinite(rows[0][2]) else rows[0][1]
    tz = meta.get("exchangeTimezoneName") or TZ
    return {"sym": sym or meta.get("symbol", ""), "t": _local(t), "v": v, "vol": vol, "prev": float(prev),
            "last": last, "high": hi, "low": lo, "open": float(opn),
            "start": _local([start])[0], "end": _local([end])[0],
            "date": pd.Timestamp(start, unit="s", tz="UTC").tz_convert(tz).date(),
            "time": _local([min(rmt, end) if same else last_t])[0], "tz": tz, "live_point": False}


def fetch(sym: str, interval: str = "2m", timeout: float = 4, session=None) -> dict | None:
    from . import netsafe as NS                       # v3.35：重試＋主機切換＋上一筆備援
    s = session

    def get(rng):
        key = f"intraday:{sym}:{interval}:{rng}"
        try:
            d = parse_chart(NS.yahoo_chart(sym, {"range": rng, "interval": interval, "includePrePost": "false"}, timeout=timeout, session=s), sym)
            NS.remember(key, d)
            return d
        except Exception:  # noqa: BLE001
            d, _ = NS.recall(key, 1800)
            if d is None:
                raise
            return d
    d = get("1d")
    if d is None or len(d["v"]) < 3:                # 開盤前：1d 可能還沒有今天的資料 → 取最近 5 天的最後一個時段
        d5 = get("5d")
        d = d5 if d5 is not None else d
    return d


def fetch_many(syms, interval: str = "2m", timeout: float = 4, workers: int = 8) -> dict:
    syms = [s for s in dict.fromkeys(syms) if s]
    if not syms:
        return {}
    sess = requests.Session()

    def safe(s):
        try:
            return s, fetch(s, interval, timeout, sess)
        except Exception:  # noqa: BLE001
            return s, None
    with ThreadPoolExecutor(max_workers=min(workers, len(syms))) as ex:
        return {s: d for s, d in ex.map(safe, syms) if d is not None}


TW_OPEN, TW_CLOSE = (9, 0), (13, 30)


def tw_session(day) -> tuple[pd.Timestamp, pd.Timestamp]:
    d = pd.Timestamp(day).normalize()
    return d + pd.Timedelta(hours=TW_OPEN[0], minutes=TW_OPEN[1]), d + pd.Timedelta(hours=TW_CLOSE[0], minutes=TW_CLOSE[1])


def merge_live(d: dict | None, q: dict | None, now: pd.Timestamp | None = None) -> dict | None:
    """台股：用證交所 MIS 的即時價補上最新一點、以官方昨收為平盤。
    q：quotes.parse_mis 的一列（price、prev、open、high、low、date=YYYYMMDD、time=HH:MM:SS）。"""
    if not q or not np.isfinite(_f(q.get("price"))):
        return d
    # 委買／委賣價不是成交價 → 不接在走勢上；漲跌停鎖住時成交都在漲跌停價 → 視同成交價
    trade = str(q.get("src", "trade") or "trade") in ("trade", "pz", "limit_up", "limit_down", "fugle")
    now = now if now is not None else pd.Timestamp.now(tz=TZ).tz_localize(None)
    try:
        day = pd.Timestamp(str(q.get("date") or now.date())).date()
        hh = str(q.get("time") or "")
        qt = pd.Timestamp(f"{day} {hh}") if len(hh) >= 5 else now
    except (ValueError, TypeError):
        day, qt = now.date(), now
    s0, s1 = tw_session(day)
    qt = min(max(qt, s0), s1)
    px, prev = float(q["price"]), _f(q.get("prev"))
    if d is None or d["date"] < day:                 # Yahoo 還沒有今天的分時 → 只用開盤與最新價兩點
        if not trade:                                # 只有委買／委賣（還沒有成交）→ 不能畫成今天的走勢
            return d
        o = _f(q.get("open"))
        pts = [(s0, o)] if np.isfinite(o) and qt > s0 else []
        pts.append((qt, px))
        d = {"sym": "", "t": pd.DatetimeIndex([p[0] for p in pts]), "v": np.array([p[1] for p in pts], float),
             "vol": np.full(len(pts), np.nan), "prev": prev if np.isfinite(prev) else px, "last": px,
             "high": px, "low": px, "open": o if np.isfinite(o) else px, "start": s0, "end": s1, "date": day,
             "time": qt, "tz": TZ, "live_point": True, "sparse": True}
    elif d["date"] == day:
        d = dict(d)
        if trade:
            if qt > d["t"][-1]:
                d["t"] = d["t"].append(pd.DatetimeIndex([qt]))
                d["v"] = np.append(d["v"], px)
                d["vol"] = np.append(d["vol"], np.nan)
                d["live_point"] = True
            if qt >= pd.Timestamp(d["time"]):            # v3.49.4 比分時最後一點還舊的報價（例如證交所被擋、快取停在 09:01）不能蓋掉最新價
                d["last"], d["time"] = px, qt
    else:
        return d
    if np.isfinite(prev) and prev > 0:
        d["prev"] = prev
    for k, f in (("high", max), ("low", min)):
        x = _f(q.get(k))
        if np.isfinite(x):
            d[k] = f(d[k], x)
        elif trade:
            d[k] = f(d[k], px)
    return d


def snap_ticks(d: dict | None, etf: bool = False) -> dict | None:
    """台股個股：平盤、最新、開高低對齊到有效升降單位（Yahoo 回推的昨收會有 112.9999 這類浮點誤差）。"""
    if d is None:
        return None
    from .ta import round_tick
    d = dict(d)
    for k in ("prev", "last", "high", "low", "open"):
        if np.isfinite(_f(d.get(k))) and d[k] > 0:
            d[k] = round_tick(float(d[k]), "near", etf)
    return d


def frac(d: dict) -> np.ndarray:
    """每一點在交易時段中的位置（0＝開盤、1＝收盤）；盤中尚未走完的時段會留白。"""
    span = (d["end"] - d["start"]).total_seconds()
    if span <= 0:
        return np.linspace(0, 1, len(d["v"]))
    return np.clip(np.asarray((d["t"] - d["start"]).total_seconds(), float) / span, 0, 1)


def thin(x: np.ndarray, y: np.ndarray, n: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """點太多時抽樣（保留最高、最低與最後一點），給迷你圖用。"""
    if len(y) <= n:
        return x, y
    idx = set(np.linspace(0, len(y) - 1, n).round().astype(int).tolist()) | {int(np.argmax(y)), int(np.argmin(y)), len(y) - 1}
    idx = np.array(sorted(idx))
    return x[idx], y[idx]


def status(d: dict, now: pd.Timestamp | None = None) -> str:
    """'盤中 10:32'／'11/04 收盤'。"""
    now = now if now is not None else pd.Timestamp.now(tz=TZ).tz_localize(None)
    if d["start"] <= now <= d["end"] + pd.Timedelta(minutes=5):
        return f"盤中 {d['time']:%H:%M}"
    return f"{pd.Timestamp(d['date']):%m/%d} 收盤"


def best_quote(q: dict | None, d: dict | None, close: float, chg: float, research_day, etf: bool = False, today=None) -> dict:
    """v2.3.1 顯示用的現價（所有頁面同一套規則，避免「走勢圖是今天、價格卻是前一個交易日」）：
      1. 證交所即時（成交價／試撮價／漲跌停鎖住價／委買／委賣，src 標明來源）
      2. 今天的分時（Yahoo，可能延遲數分鐘）——證交所這一刻沒有給價格時
      3. 研究資料的收盤（標明日期，例如「11/06 收盤」）
    回傳 px、chg、prev（今天的參考價＝證交所昨收，除權息日為除權息參考價）、src、live（是否為比研究資料新的價格）、
    lock（up／down／""）、label、date、open／high／low、volume（張）。"""
    from .ta import limit_prices
    q = _drop_stale(q, d, today)                      # v3.49.4 證交所快取比分時還舊 → 用比較新的那一個
    out = _best_quote(q, d, close, chg, research_day, etf, limit_prices)
    td = pd.Timestamp(today).date() if today is not None else pd.Timestamp.now(tz=TZ).date()
    if out["live"] and out.get("date") is not None and out["date"] < td and out["src"] not in ("bid", "ask"):
        out["label"] = f"{pd.Timestamp(out['date']):%m/%d} 收盤"          # 例：隔天開盤前看到的是前一日的收盤，不是今天的報價
    # v3.14（同儕評審 4.3）：每個報價標明來源、時間、是否過期（證交所報價比現在舊 5 分鐘以上＝過期）
    out["src_zh"] = SRC_ZH.get(out["src"], "證交所")
    tm = str((q or {}).get("time") or "")[:5] if out["src"] not in ("yahoo", "close") else ""
    out["time"] = tm if len(tm) == 5 and tm[2] == ":" else ""
    out["stale_min"] = None
    if out["time"] and out.get("date") == td:
        nowt = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz=TZ).tz_localize(None)
        nowt = nowt.tz_localize(None) if getattr(nowt, "tzinfo", None) is not None else nowt
        try:
            qt = pd.Timestamp(f"{td} {out['time']}")
            m = (nowt - qt).total_seconds() / 60
            out["stale_min"] = int(m) if m >= 5 and nowt.hour * 60 + nowt.minute <= 13 * 60 + 35 else None
        except (ValueError, TypeError):
            pass
    out["newer_than_close"] = out["live"]
    return _apply_verdict(out, q, d, today)


def _apply_verdict(out: dict, q: dict | None, d: dict | None, today=None) -> dict:
    """v3.49.6：所有元件讀同一份判斷（quoteverdict quote-2）。
    live／fresh＝可進人工複核（條件全部成立）；其餘只顯示。ttl＝這個提示最多還能亮幾秒；px_ttl＝現價還能顯示幾秒（畫面自行到期，不靠重新整理）。
    盤中最後成交逾 120 秒、或只剩延遲分 K → 主欄現價留空，另列最後成交。"""
    from . import quoteverdict as QV
    nowt = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz=TZ)
    nowt = nowt.tz_localize(TZ) if nowt.tzinfo is None else nowt.tz_convert(TZ)
    ref_day = nowt.date()
    src = out.get("src")
    off = {"state": "closed", "zh": "收盤資料", "show_price": True, "review": False, "ttl": 0.0, "reasons": [], "feed": "NONE", "trade_state": "", "depth": "UNKNOWN",
           "ages": {"trade": None, "vendor": None, "recv": None}}
    if src == "yahoo":
        same_day = d is not None and pd.Timestamp(d["date"]).date() == ref_day
        v = QV.verdict(None, nowt, delayed_only=True) if same_day else dict(off, zh="非盤中")
    elif src == "close" or not q:
        v = off
    elif out.get("date") is not None and out["date"] != ref_day:
        v = QV.verdict(q, nowt)
        v = dict(off, zh="非今日報價") if v["state"] == "closed" else dict(v, state="no_action", zh=QV.STATE_ZH["no_action"], review=False, ttl=0.0,
                                                                       reasons=["不是今天的報價"] + list(v["reasons"]))
    else:
        v = QV.verdict(q, nowt, delayed_only=bool(q.get("delayed_only")))
    out["verdict"], out["verdict_zh"], out["verdict_why"] = v["state"], v["zh"], list(v.get("reasons") or [])
    out["fresh"] = out["live"] = bool(v["review"])
    out["judged_mono"] = time.monotonic()                         # 判斷時刻：畫面送出前還要扣掉這段時間（v3.49.6 E2E 抓到的誤亮）
    out["ttl"], out["feed_state"], out["trade_state"], out["depth"] = v["ttl"], v["feed"], v["trade_state"], v["depth"]
    ta = v["ages"].get("trade")
    out["age_seconds"] = ta
    out["trade_ts"], out["vendor_ts"], out["recv_age"], out["feed"] = (q or {}).get("trade_ts"), (q or {}).get("vendor_ts"), v["ages"].get("recv"), (q or {}).get("feed")
    out["px_ttl"] = max(0.0, QV.BLANK_AFTER - ta) if ta is not None else (max(0.0, QV.BLANK_AFTER - (v["ages"].get("recv") or 0.0)) if v["state"] == "no_action" else None)
    if not v["show_price"]:
        out["px_last"], out["chg_last"] = out["px"], out["chg"]
        out["px"], out["chg"] = np.nan, np.nan
        tm = str((q or {}).get("time") or "")[:8] if src != "yahoo" else (f"{pd.Timestamp(d['time']):%H:%M}" if d is not None else "")
        if ta is not None and src != "yahoo":
            tm = f"{nowt - pd.Timedelta(seconds=ta):%H:%M:%S}"
        head = "近期無成交" if v["state"] == "thin" else "現價暫停"
        out["label"] = (f"{head}・最後成交 {tm}" if src != "yahoo" else f"現價暫停・分 K 只到 {tm}") if tm else head
    return out


MARGIN = 2.0                                                      # 從伺服器組好畫面到瀏覽器顯示的餘裕（秒）


def left(sec, bq: dict | None) -> float:
    """可顯示秒數扣掉「判斷之後已經過的時間」與傳輸餘裕。"""
    j = (bq or {}).get("judged_mono")
    return float(sec or 0.0) - (max(0.0, time.monotonic() - j) if j is not None else 0.0) - MARGIN


def gate(bq: dict | None, phase: str) -> dict:
    """v3.49.6 即時買進提示的唯一閘門。mode：live＝可人工複核（附可亮秒數）；plan＝非盤中，照收盤資料規劃；hold＝盤中但報價不合格，不給提示。"""
    if phase not in ("盤中", "盤前試撮"):
        return {"mode": "plan", "ttl": 0.0, "why": ""}
    if phase == "盤前試撮":
        return {"mode": "hold", "ttl": 0.0, "why": "盤前試撮，不是成交"}
    if bq and bq.get("live") and bq.get("verdict") == "review":
        t = left(bq.get("ttl"), bq)
        if t > 0:
            return {"mode": "live", "ttl": t, "why": ""}
        return {"mode": "hold", "ttl": 0.0, "why": "報價即將過期，等下一筆"}
    why = (bq or {}).get("verdict_why") or ["沒有即時報價"]
    return {"mode": "hold", "ttl": 0.0, "why": str(why[0])}


SRC_ZH = {"trade": "證交所成交", "trial": "證交所試撮", "bid": "證交所委買", "ask": "證交所委賣", "yahoo": "Yahoo 分時", "close": "收盤資料",
          "fugle": "富果即時", "yahoo_tw": "Yahoo 奇摩"}


def _drop_stale(q: dict | None, d: dict | None, today=None) -> dict | None:
    """v3.49.4：q 是 QuoteHub 的一列（age＝有效年齡）。它比 Yahoo 分時最後一點還舊 60 秒以上、而且本身已超過 2 分鐘 → 不用它。
    （實機：證交所從 09:01 起被擋，09:50 的畫面仍拿 09:01 的快取當現價，而分時其實已經到 09:30。）"""
    if not q or d is None or "age" not in q:
        return q
    try:
        age = float(q["age"])
        nowt = pd.Timestamp(today) if today is not None else pd.Timestamp.now(tz=TZ)
        nowt = nowt.tz_convert(TZ).tz_localize(None) if nowt.tzinfo is not None else nowt
        dt = pd.Timestamp(d["time"])
    except (KeyError, TypeError, ValueError):
        return q
    if not np.isfinite(age) or age <= 120 or dt.date() != nowt.date():
        return q
    return None if dt > nowt - pd.Timedelta(seconds=age) + pd.Timedelta(seconds=60) else q


def source_line(bq: dict) -> str:
    """「證交所成交 10:32:05」；v3.49.6：只寫有根據的成交時間。證交所快照的時間不是成交時間 → 寫「快照 10:33・成交時間未明」。
    收盤資料／Yahoo 分時已在 label 說明 → 空字串。"""
    if not bq.get("newer_than_close", bq.get("live")):
        return ""
    ts, z = bq.get("trade_ts"), bq.get("src_zh", "證交所")
    if ts is not None and ts == ts and bq.get("verdict") not in ("closed", None):
        return f"{z} {pd.Timestamp(float(ts), unit='s', tz='UTC').tz_convert(TZ):%H:%M:%S}"
    if not bq.get("time"):
        return ""
    if bq.get("verdict") not in ("closed", None):
        return f"{z.replace('成交', '')}快照 {bq['time']}" + (f"・已過 {bq['stale_min']} 分" if bq.get("stale_min") else "") + "・成交時間未明"
    return f"{z} {bq['time']}" + (f"・已過 {bq['stale_min']} 分" if bq.get("stale_min") else "")


def _best_quote(q, d, close, chg, research_day, etf, limit_prices) -> dict:
    rd = pd.Timestamp(research_day).date() if research_day is not None else None
    qd = None
    if q:
        try:
            qd = pd.Timestamp(str(q.get("date") or "")).date() if q.get("date") else None
        except (ValueError, TypeError):
            qd = None
    # 證交所報價的日期不比研究資料新（例如晚上研究已更新、或隔天開盤前證交所還是前一日的資料）→ 不是「今天的新價格」
    if q and np.isfinite(_f(q.get("price"))) and not (qd is not None and rd is not None and qd <= rd):
        px = float(q["price"])
        prev = _f(q.get("prev"))
        if not np.isfinite(prev) and d is not None:
            prev = _f(d.get("prev"))
        src = str(q.get("src") or "trade")
        return {"px": px, "prev": prev, "chg": px / prev - 1 if np.isfinite(prev) and prev > 0 else np.nan, "src": src, "live": True,
                "date": qd,
                "lock": str(q.get("lock") or ""), "label": {"bid": "委買價", "ask": "委賣價", "yahoo": "分時・可能延遲 20 分"}.get(src, ""),
                "open": _f(q.get("open")), "high": _f(q.get("high")), "low": _f(q.get("low")), "volume": _f(q.get("volume"))}
    if d is not None and (rd is None or d["date"] > rd) and np.isfinite(_f(d.get("last"))) and _f(d.get("prev")) > 0:
        px, prev = float(d["last"]), float(d["prev"])
        up, dn = limit_prices(prev, etf)
        lock = "up" if np.isfinite(up) and px >= up - 1e-9 else ("down" if np.isfinite(dn) and px <= dn + 1e-9 else "")
        vol = np.nansum(np.asarray(d.get("vol"), float)) / 1000 if d.get("vol") is not None and np.isfinite(d["vol"]).any() else np.nan
        return {"px": px, "prev": prev, "chg": px / prev - 1, "src": "yahoo", "live": True, "lock": lock, "date": d["date"],
                "label": "分時・可能延遲 20 分", "open": _f(d.get("open")), "high": _f(d.get("high")), "low": _f(d.get("low")),
                "volume": vol if vol and vol > 0 else np.nan}
    lab = f"{pd.Timestamp(rd):%m/%d} 收盤" if rd is not None else "收盤"
    return {"px": _f(close), "prev": np.nan, "chg": _f(chg), "src": "close", "live": False, "lock": "", "label": lab, "date": rd,
            "open": np.nan, "high": np.nan, "low": np.nan, "volume": np.nan}
