"""v3.49.4 即時報價的備援來源（證交所 MIS 被擋時用）＋各來源的限流、退避與健康紀錄。

背景（使用者 2026-12-21 09:50 實機截圖）：證交所 MIS 從 09:01 起持續被擋，App 一直用 2,917 秒前的快取報價，
而且畫面上只寫「用 2917 秒前的報價」，沒有改用其他來源。3.29 的設計刻意「不整片退回 20 分鐘前的 Yahoo」，
但沒有處理「快取比 Yahoo 還舊」的情況。

做法（只做顯示，不影響選股模型）：
* 每個來源各自限流、退避、記健康狀態（最近成功、最近錯誤的種類與 HTTP 狀態、每分鐘請求數、觀察到的延遲）。
* 每一筆報價帶「有效年齡」：快照型來源（證交所 MIS、富果）＝距離抓取的秒數；成交時間型來源（Yahoo 奇摩、Yahoo 分時）
  ＝距離來源自己標的時間的秒數（延遲 20 分鐘的資料就會顯示 1,200 秒，不會被當成即時）。沒有時間戳的列一律丟掉（fail-closed）。
* QuoteHub 依有效年齡挑最新的一筆，並標明來源。

來源（依序嘗試）：
  fugle     富果行情 API（使用者自己的 FUGLE_API_KEY；授權的即時行情，不受證交所擋 IP 影響）——最可靠
  yahoo_tw  Yahoo 奇摩股市網頁用的報價服務（實驗性：格式未在本環境實測，解析失敗就自動退避、不影響其他來源）
  yahoo     Yahoo Finance 分時（既有來源；台股約延遲 20 分鐘，用來源自己的時間標示）
"""
from __future__ import annotations

import os
import time
from collections import deque

import numpy as np
import pandas as pd
import requests

TZ = "Asia/Taipei"
FEED_ZH = {"twse": "證交所", "fugle": "富果即時", "yahoo_tw": "Yahoo 奇摩", "yahoo": "Yahoo 分時（約延遲 20 分）"}
YTW = (os.environ.get("KOSTO_YTW_HOST") or "https://tw.stock.yahoo.com").rstrip("/") + "/_td-stock/api/resource/StockServices.stockList"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Referer": "https://tw.stock.yahoo.com/", "Accept-Language": "zh-TW,zh;q=0.9"}


class FeedError(RuntimeError):
    """kind：blocked（403／429／503／HTML 擋頁）、http、network、empty、parse。"""

    def __init__(self, kind: str, msg: str, status: int | None = None, retry_after: float | None = None):
        super().__init__(msg)
        self.kind, self.status, self.retry_after = kind, status, retry_after


def retry_after(r) -> float | None:
    """HTTP Retry-After（秒數或 HTTP 日期）→ 秒；沒有就 None。RC12 Q5：尊重伺服器要求的等待時間。"""
    v = (getattr(r, "headers", None) or {}).get("Retry-After")
    if v in (None, ""):
        return None
    try:
        return max(0.0, float(v))
    except (TypeError, ValueError):
        pass
    try:
        t = pd.Timestamp(v)
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return max(0.0, (t - pd.Timestamp.now(tz="UTC")).total_seconds())
    except (TypeError, ValueError):
        return None


def classify(e: BaseException) -> str:
    if isinstance(e, FeedError):
        return e.kind
    if isinstance(e, requests.HTTPError):
        code = getattr(getattr(e, "response", None), "status_code", None)
        return "blocked" if code in (403, 429, 503) else "http"
    if isinstance(e, (requests.ConnectionError, requests.Timeout)):
        return "network"
    if isinstance(e, ValueError):
        return "parse"
    s = str(e)
    return "blocked" if any(k in s for k in ("403", "429", "Forbidden", "Too Many")) else "error"


def check_response(r, name: str) -> None:
    """HTTP 狀態與內容類型檢查：被擋時常回 403／429，或回 200 但內容是 HTML 擋頁（不是 JSON）。"""
    code = getattr(r, "status_code", 200)
    if code in (403, 429, 503):
        ra = retry_after(r)
        raise FeedError("blocked", f"{name} HTTP {code}" + (f"（Retry-After {ra:.0f} 秒）" if ra is not None else ""), code, ra)
    if code >= 400:
        raise FeedError("http", f"{name} HTTP {code}", code)
    ct = str((getattr(r, "headers", None) or {}).get("Content-Type", "") or "")
    if "html" in ct.lower():
        body = str(getattr(r, "text", "") or "")[:60].replace("\n", " ")
        raise FeedError("blocked", f"{name} 回傳 HTML（疑似擋頁）：{body}", code)


# ------------------------------------------------------------------------------------------------ 時間與數字
def _num(x) -> float:
    if isinstance(x, dict):
        x = x.get("raw", x.get("fmt"))
    try:
        v = float(str(x).replace(",", "").strip())
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) and v > 0 else np.nan


def to_epoch(x, tz: str = TZ) -> float | None:
    """來源時間 → epoch 秒。數字依大小判斷秒／毫秒／微秒；字串用 ISO（沒有時區＝台北時間）。"""
    if x is None or x == "":
        return None
    if isinstance(x, dict):
        x = x.get("raw", x.get("fmt"))
    try:
        v = float(x)
        if not np.isfinite(v) or v <= 0:
            return None
        return v / 1e6 if v > 1e14 else v / 1e3 if v > 1e11 else v
    except (TypeError, ValueError):
        pass
    try:
        t = pd.Timestamp(str(x))
    except (TypeError, ValueError):
        return None
    if t.tzinfo is None:
        t = t.tz_localize(tz)
    return float(t.timestamp())


def local_hms(ep: float) -> tuple[str, str]:
    t = pd.Timestamp(ep, unit="s", tz="UTC").tz_convert(TZ)
    return f"{t:%Y%m%d}", f"{t:%H:%M:%S}"


def ychan(ch: str) -> str | None:
    """證交所頻道 → Yahoo 代號：tse_2330.tw→2330.TW、otc_6488.tw→6488.TWO、tse_t00.tw→^TWII、otc_o00.tw→^TWOII。"""
    s = str(ch)
    if "_" not in s:
        return None
    ex, rest = s.split("_", 1)
    code = rest.rsplit(".", 1)[0]
    if code == "t00":
        return "^TWII"
    if code == "o00":
        return "^TWOII"
    if not code or code.startswith(("t0", "o0")):
        return None
    return f"{code}.TWO" if ex == "otc" else f"{code}.TW"


def code_of_y(sym: str) -> str:
    return {"^TWII": "t00", "^TWOII": "o00"}.get(sym, str(sym).split(".")[0])


# ------------------------------------------------------------------------------------------------ Yahoo 奇摩（實驗性）
P_KEYS = ("regularMarketPrice", "price", "lastPrice", "close")
PREV_KEYS = ("regularMarketPreviousClose", "previousClose", "referencePrice", "chartPreviousClose", "prevClose")
T_KEYS = ("regularMarketTime", "lastUpdated", "time", "timestamp")


def _first(d: dict, keys):
    for k in keys:
        if k in d and d[k] not in (None, "", "-"):
            return d[k]
    return None


def _items(js):
    """在任意巢狀 JSON 裡找出帶 symbol 的報價物件。"""
    out, stack = [], [js]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if "symbol" in x and _first(x, P_KEYS) is not None:
                out.append(x)
            stack.extend(v for v in x.values() if isinstance(v, (dict, list)))
        elif isinstance(x, list):
            stack.extend(x)
    return out


def parse_yahoo_tw(js) -> pd.DataFrame:
    """寬鬆解析：價格、昨收、時間取第一個找得到的欄位；**沒有時間戳或價格的列丟掉**（不能確定新舊就不用）。"""
    rows = []
    for it in _items(js):
        sym = str(it.get("symbol", ""))
        px, ep = _num(_first(it, P_KEYS)), to_epoch(_first(it, T_KEYS))
        if not sym or not np.isfinite(px) or ep is None:
            continue
        prev = _num(_first(it, PREV_KEYS))
        d, tm = local_hms(ep)
        rows.append({"ticker": code_of_y(sym), "name": it.get("symbolName") or it.get("name") or "", "price": px, "src": "yahoo_tw",
                     "prev": prev, "open": _num(_first(it, ("regularMarketOpen", "open"))),
                     "high": _num(_first(it, ("regularMarketDayHigh", "high"))), "low": _num(_first(it, ("regularMarketDayLow", "low"))),
                     "volume": _num(_first(it, ("volume", "regularMarketVolume"))), "bid": np.nan, "ask": np.nan,
                     "limit_up": _num(it.get("limitUpPrice")), "limit_down": _num(it.get("limitDownPrice")), "lock": "",
                     "time": tm, "date": d, "qts": ep,
                     "chg": (px / prev - 1) if np.isfinite(prev) and prev > 0 else np.nan})
    df = pd.DataFrame(rows)
    return df.drop_duplicates("ticker", keep="last") if len(df) else df


def yahoo_tw_quotes(chs, session=None, timeout: float = 4.0) -> pd.DataFrame:
    syms = [y for y in (ychan(c) for c in chs) if y]
    if not syms:
        return pd.DataFrame()
    from .netsafe import guard
    guard("yahoo")
    s = session or requests.Session()
    url = f"{YTW};fields=avgPrice%2Corderbook;symbols={','.join(syms)}"
    r = s.get(url, params={"bkt": "", "device": "desktop", "ecma": "modern", "intl": "tw", "lang": "zh-Hant-TW", "partner": "none",
                           "region": "TW", "site": "finance", "tz": TZ, "returnMeta": "true"}, headers=UA, timeout=timeout)
    check_response(r, "Yahoo 奇摩")
    try:
        js = r.json()
    except ValueError as e:
        raise FeedError("parse", f"Yahoo 奇摩 不是 JSON：{e}") from e
    df = parse_yahoo_tw(js)
    if df.empty:
        raise FeedError("empty", "Yahoo 奇摩 沒有可用的報價（缺價格或時間戳）")
    return df


# ------------------------------------------------------------------------------------------------ Yahoo 分時（延遲）
def yahoo_chart_quotes(chs, timeout: float = 4.0, session=None, chart=None) -> pd.DataFrame:
    """Yahoo Finance 1 分 K 的最後一點（台股約延遲 20 分鐘）；時間用 Yahoo 自己的 regularMarketTime。"""
    from . import intraday as IDY
    from . import netsafe as NS
    get = chart or (lambda sym: NS.yahoo_chart(sym, {"range": "1d", "interval": "1m", "includePrePost": "false"}, timeout=timeout,
                                                 session=session))
    rows, errs = [], []
    for ch in chs:
        sym = ychan(ch)
        if not sym or sym == "^TWOII":                     # Yahoo 沒有櫃買指數分時
            continue
        try:
            d = IDY.parse_chart(get(sym), sym)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
            continue
        if d is None:
            continue
        ep = float(pd.Timestamp(d["time"]).tz_localize(TZ).timestamp())
        dd, tm = local_hms(ep)
        rows.append({"ticker": code_of_y(sym), "name": "", "price": float(d["last"]), "src": "yahoo", "prev": float(d["prev"]),
                     "open": float(d["open"]), "high": float(d["high"]), "low": float(d["low"]), "volume": np.nan, "bid": np.nan,
                     "ask": np.nan, "limit_up": np.nan, "limit_down": np.nan, "lock": "", "time": tm, "date": dd, "qts": ep,
                     "chg": float(d["last"]) / float(d["prev"]) - 1 if d["prev"] > 0 else np.nan})
    if not rows and errs:
        raise errs[-1]
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ 來源物件
class Feed:
    """一個備援來源：fetch(channels) → DataFrame（含 ticker、price、time、date；成交時間型另含 qts）。
    snapshot＝True：抓到的就是當下快照（年齡＝距離抓取）；False：年齡＝距離來源標的時間。"""

    def __init__(self, name: str, fetch, *, batch: int, max_req: int = 1, window: float = 5.0, snapshot: bool = False,
                 backoff=(30, 60, 120, 240, 300), clock=time.time, per_symbol: bool = False, rpm: int | None = None):
        self.name, self.fetch, self.batch = name, fetch, batch
        self.max_req, self.window, self.snapshot, self.backoff, self.clock = max_req, window, snapshot, tuple(backoff), clock
        self.reqs: deque = deque()
        self.done: deque = deque(maxlen=600)
        self.blocked_until = self.last_ok = 0.0
        self.fail_n = self.n_ok = self.n_err = 0
        self.last_err = self.last_kind = ""
        self.lags: deque = deque(maxlen=50)
        self.per_symbol, self.rpm = per_symbol, rpm       # v3.49.6 每檔一個 HTTP 請求的來源：以「HTTP 請求數」守帳號額度，不是輪數
        self.http: deque = deque()
        self.raw = None                                   # 原始封包留存函式（開監測時由 App 設定）

    def _http_left(self) -> int:
        now = self.clock()
        while self.http and now - self.http[0] > 60.0:
            self.http.popleft()
        return 10 ** 9 if self.rpm is None else self.rpm - len(self.http)

    @property
    def zh(self) -> str:
        return FEED_ZH.get(self.name, self.name)

    def allowed(self) -> bool:
        now = self.clock()
        if now < self.blocked_until:
            return False
        while self.reqs and now - self.reqs[0] > self.window:
            self.reqs.popleft()
        return len(self.reqs) < self.max_req and self._http_left() > 0

    def run(self, chs) -> pd.DataFrame | None:
        """守限流呼叫一次；失敗記錄並退避，回傳 None。"""
        if not chs or not self.allowed():
            return None
        now = self.clock()
        self.reqs.append(now)
        chs = list(chs)[: min(self.batch, self._http_left())]
        self.http.extend([now] * (len(chs) if self.per_symbol else 1))
        try:
            df = self.fetch(chs)
            if df is None or not len(df):
                raise FeedError("empty", f"{self.zh} 沒有回傳報價")
        except Exception as e:  # noqa: BLE001
            self.n_err += 1
            self.fail_n += 1
            wait = self.backoff[min(self.fail_n - 1, len(self.backoff) - 1)]
            ra = getattr(e, "retry_after", None)
            self.blocked_until = self.clock() + max(wait, ra or 0.0)          # 伺服器要求等更久就照辦
            self.last_kind = classify(e)
            self.last_err = f"{self.last_kind}｜{type(e).__name__}: {str(e)[:90]}"
            return None
        t = self.clock()
        self.fail_n = 0
        self.n_ok += 1
        self.last_ok = t
        self.done.append(t)
        if df.attrs.get("limited"):                       # 這輪途中碰到 429：已拿到的照用，之後依伺服器要求停手
            self.blocked_until = t + float(df.attrs["limited"])
            self.last_kind, self.last_err = "blocked", "blocked｜HTTP 429（額度用完，依 Retry-After 停手）"
        if not self.snapshot and "qts" in df:
            q = pd.to_numeric(df["qts"], errors="coerce").dropna()
            if len(q):
                self.lags.append(float(t - q.max()))
        return df

    def lag(self) -> float:
        """觀察到的資料延遲（秒）：快照型＝0；成交時間型＝最近幾次「抓取時間－最新一筆時間」的中位數。"""
        return 0.0 if self.snapshot or not self.lags else float(np.median(list(self.lags)))

    def health(self) -> dict:
        now = self.clock()
        return {"name": self.name, "zh": self.zh, "ok_age": (now - self.last_ok) if self.last_ok else None,
                "blocked_for": max(0.0, self.blocked_until - now), "last_err": self.last_err, "kind": self.last_kind,
                "per_min": sum(1 for x in self.done if now - x <= 60), "http_per_min": sum(1 for x in self.http if now - x <= 60), "rpm": self.rpm, "n_ok": self.n_ok, "n_err": self.n_err,
                "lag": self.lag(), "snapshot": self.snapshot}


def make_feeds(fugle_key: str | None = None, order: str | None = None, clock=time.time, rpm: int | None = None) -> list[Feed]:
    """依序建立備援來源。order（環境變數或 Secrets 的 KOSTO_FEEDS）可調整順序。兩個 Yahoo 路徑除了要列在 KOSTO_FEEDS，還要通過
    來源授權清冊（netsafe.source_ok("yahoo")），兩者缺一就不建立（v3.49.6：全 App 只有一個 Yahoo 開關）。
    rpm：富果帳號每分鐘 HTTP 請求上限（免費方案 60；預設用 48。同一把金鑰同時給電腦與雲端用時請設 24）。"""
    from .netsafe import source_ok
    from .quotehub import code_of
    from .quotes import fugle_quotes
    want = [x.strip() for x in (order or os.environ.get("KOSTO_FEEDS") or "fugle").split(",") if x.strip()]
    rpm = int(rpm or os.environ.get("KOSTO_FUGLE_RPM") or 48)
    sess = requests.Session()
    out = []
    for nm in want:
        if nm == "fugle" and fugle_key:
            f = Feed("fugle", None, batch=8, max_req=1, window=10.0, snapshot=True, clock=clock, per_symbol=True, rpm=rpm)
            f.fetch = lambda chs, f=f: fugle_quotes([code_of(c) for c in chs if not code_of(c).startswith(("t0", "o0"))], fugle_key, timeout=3.0, session=sess, raw=f.raw)
            out.append(f)
        elif nm == "yahoo_tw" and source_ok("yahoo"):
            out.append(Feed("yahoo_tw", lambda chs: yahoo_tw_quotes(chs, session=sess), batch=40, max_req=1, window=4.0, clock=clock))
        elif nm == "yahoo" and source_ok("yahoo"):
            out.append(Feed("yahoo", lambda chs: yahoo_chart_quotes(chs, timeout=3.0, session=sess), batch=8, max_req=1, window=8.0, clock=clock, per_symbol=True))
    return out
