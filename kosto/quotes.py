"""盤中即時報價：臺灣證券交易所「基本市況報導」(mis.twse.com.tw，上市＋上櫃，約 5 秒延遲，免費)。

取不到（非交易時間、網路限制）時回傳空表，App 會改用最近收盤價。
"""
from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import requests

MIS = (os.environ.get("KOSTO_MIS_HOST") or "https://mis.twse.com.tw").rstrip("/") + "/stock"     # 環境變數只供測試／展示用
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Referer": "https://mis.twse.com.tw/stock/index.jsp", "Accept-Language": "zh-TW,zh;q=0.9"}
INDEX_CH = {"加權指數": "tse_t00.tw", "櫃買指數": "otc_o00.tw"}


def _num(x):
    try:
        v = float(str(x).split("_")[0])
    except (TypeError, ValueError):
        return np.nan
    return v if v > 0 else np.nan


def _levels(x) -> list[float]:
    """五檔價格 '0.0000_132.5000_132.0000_' → [0.0, 132.5, 132.0]；0＝市價委託（漲跌停鎖住時常排在最前面）。"""
    out = []
    for s_ in str(x or "").split("_"):
        try:
            v = float(s_)
        except ValueError:
            continue
        if np.isfinite(v) and v >= 0:
            out.append(v)
    return out


def parse_mis(payload: dict) -> pd.DataFrame:
    rows = []
    for m in payload.get("msgArray", []) or []:
        last = _num(m.get("z"))
        bl, al = _levels(m.get("b")), _levels(m.get("a"))
        bid = next((v for v in bl if v > 0), np.nan)
        ask = next((v for v in al if v > 0), np.nan)
        up, dn = _num(m.get("u")), _num(m.get("w"))
        src = "trade"
        # v2.2.1 這一瞬間沒有成交（z 為 "-"）：不用買賣「中間值」（31.83、103.8 這種不能下單的價格），
        # 依序改用 pz（最近成交／試撮價）→ 漲跌停鎖住 → 最佳委買價 → 最佳委賣價。
        # v2.3.1 漲跌停鎖住時委買（委賣）第一檔常是「市價」（0），舊版因此取不到價格、整檔改顯示前一日收盤 → 現在跳過 0、
        # 並在「買方在漲停價（或市價）、沒有賣方」時直接以漲停價為現價（跌停反之）。
        if not np.isfinite(last):
            lock_up = np.isfinite(up) and not np.isfinite(ask) and (bool(bl) and bl[0] == 0 or (np.isfinite(bid) and bid >= up - 1e-9))
            lock_dn = np.isfinite(dn) and not np.isfinite(bid) and (bool(al) and al[0] == 0 or (np.isfinite(ask) and ask <= dn + 1e-9))
            tz = _num((m.get("trade") or {}).get("z")) if isinstance(m.get("trade"), dict) else np.nan   # 最近一筆成交（2026 新欄位）
            for nm, v in (("pz", _num(m.get("pz"))), ("trade", tz), ("limit_up", up if lock_up else np.nan), ("limit_down", dn if lock_dn else np.nan),
                          ("bid", bid), ("ask", ask)):
                if np.isfinite(v):
                    last, src = v, nm
                    break
            else:
                src = ""
        prev = _num(m.get("y"))
        lock = ("up" if np.isfinite(up) and np.isfinite(last) and last >= up - 1e-9 else
                "down" if np.isfinite(dn) and np.isfinite(last) and last <= dn + 1e-9 else "")
        rows.append({"ticker": m.get("c", ""), "name": m.get("n", ""), "price": last, "src": src, "prev": prev,
                     "open": _num(m.get("o")), "high": _num(m.get("h")), "low": _num(m.get("l")),
                     "volume": _num(m.get("v")), "bid": bid, "ask": ask, "limit_up": up, "limit_down": dn, "lock": lock,
                     "time": m.get("t") or m.get("%", ""), "date": m.get("d", ""),
                     "chg": (last / prev - 1) if np.isfinite(last) and np.isfinite(prev) and prev > 0 else np.nan})
    df = pd.DataFrame(rows)
    return df.drop_duplicates("ticker", keep="last") if len(df) else df


def channel(ticker: str, board: str) -> str:
    return f"{'otc' if str(board).upper().startswith('TP') or str(board).upper() == 'OTC' else 'tse'}_{ticker}.tw"


class Quotes:
    def __init__(self, timeout: int = 6, cooldown: int = 90):        # v2.5：失敗後冷卻 300→90 秒（盤中不要整整 5 分鐘都沒有報價）
        self.s = requests.Session()
        self.s.headers.update(UA)
        self.timeout, self.cooldown = timeout, cooldown
        self._warm = 0.0
        self._fail = 0.0                 # 上次失敗時間：失敗後 cooldown 秒內不再嘗試（避免每次重新整理都卡住）
        self.error = ""

    def _warmup(self):
        if time.time() - self._warm > 600:
            try:
                self.s.get(f"{MIS}/index.jsp", timeout=self.timeout)
            except requests.RequestException:
                pass
            self._warm = time.time()

    def fetch(self, channels: list[str]) -> pd.DataFrame:
        """channels: ['tse_2330.tw', 'otc_6488.tw', ...]（每次最多 50 檔，自動分批）。"""
        if not channels:
            return pd.DataFrame()
        if time.time() - self._fail < self.cooldown:
            return pd.DataFrame()
        self.error = ""
        self._warmup()
        out = []
        for i in range(0, len(channels), 50):
            part = channels[i:i + 50]
            err = None
            for attempt in range(2):                     # v2.5：連線錯誤時換新連線重試一次（證交所偶爾斷掉閒置連線）
                try:
                    r = self.s.get(f"{MIS}/api/getStockInfo.jsp",
                                   params={"ex_ch": "|".join(part), "json": "1", "delay": "0", "_": int(time.time() * 1000)},
                                   timeout=self.timeout)
                    r.raise_for_status()
                    out.append(parse_mis(r.json()))
                    err = None
                    break
                except (requests.RequestException, ValueError) as e:
                    err = e
                    self.s = requests.Session()
                    self.s.headers.update(UA)
                    self._warm = 0.0
                    if attempt == 0:
                        time.sleep(0.8)
                        self._warmup()
            if err is not None:
                self.error = f"即時報價暫時無法取得（{type(err).__name__}），改用分時資料（可能延遲約 20 分鐘）或最近收盤價"
                self._fail = time.time()
                _health("twse", False, f"{type(err).__name__}: {err}")
                break
        if out:
            _health("twse", True)
        return pd.concat(out, ignore_index=True) if out else pd.DataFrame()

    def get_batch(self, channels: list[str]) -> pd.DataFrame:
        """v3.29 給 QuoteHub：一次請求（最多約 80 檔），失敗或空回應就丟例外（由 QuoteHub 統一退避、限流），這裡不重試。"""
        self._warmup()
        try:
            r = self.s.get(f"{MIS}/api/getStockInfo.jsp",
                           params={"ex_ch": "|".join(channels), "json": "1", "delay": "0", "_": int(time.time() * 1000)}, timeout=self.timeout)
            r.raise_for_status()
            js = r.json()
        except (requests.RequestException, ValueError) as e:
            self.s = requests.Session()                      # 證交所偶爾斷掉閒置連線 → 下次換新連線、重新暖機
            self.s.headers.update(UA)
            self._warm = 0.0
            _health("twse", False, f"{type(e).__name__}: {e}")
            raise
        df = parse_mis(js)
        if channels and df.empty:
            _health("twse", False, "empty")
            raise RuntimeError(f"證交所沒有回傳報價（{js.get('rtmessage') or js.get('rtcode') or 'empty'}）")
        _health("twse", True)
        return df


def _health(src: str, ok: bool, err: str = ""):
    """v3.35：記到 netsafe 的資料源健康紀錄（系統狀態頁）。"""
    try:
        from . import netsafe as NS
        NS.record(src, ok, 0, err)
    except Exception:  # noqa: BLE001
        pass


FUGLE = os.environ.get("KOSTO_FUGLE_HOST", "https://api.fugle.tw/marketdata/v1.0/stock")      # v3.42 測試可指向模擬伺服器


def fugle_quotes(tickers, key: str, timeout: float = 5.0, session=None) -> pd.DataFrame:
    """v3.29 選用的第二個即時來源：富果行情 API（使用者自己的 FUGLE_API_KEY）。證交所被擋時，只補畫面上的幾檔（最多 30 檔）。
    欄位：lastPrice／closePrice、previousClose／referencePrice、openPrice、highPrice、lowPrice、total.tradeVolume、lastUpdated（微秒）。"""
    s = session or requests.Session()
    rows = []
    for t in list(dict.fromkeys(tickers))[:30]:
        try:
            r = s.get(f"{FUGLE}/intraday/quote/{t}", headers={"X-API-KEY": key}, timeout=timeout)
            if r.status_code == 429:
                break
            r.raise_for_status()
            j = r.json()
        except (requests.RequestException, ValueError):
            continue
        last = _num(j.get("lastPrice") or j.get("closePrice"))
        prev = _num(j.get("previousClose") or j.get("referencePrice"))
        tot = j.get("total") or {}
        tm = None
        try:
            tm = pd.Timestamp(int(j.get("lastUpdated")), unit="us", tz="UTC").tz_convert("Asia/Taipei") if j.get("lastUpdated") else None
        except (TypeError, ValueError, OverflowError):
            tm = None
        bids, asks = j.get("bids") or [], j.get("asks") or []
        rows.append({"ticker": str(t), "name": j.get("name", ""), "price": last, "src": "fugle", "prev": prev,
                     "open": _num(j.get("openPrice")), "high": _num(j.get("highPrice")), "low": _num(j.get("lowPrice")),
                     "volume": _num(tot.get("tradeVolume")), "bid": _num((bids[0] or {}).get("price")) if bids else np.nan,
                     "ask": _num((asks[0] or {}).get("price")) if asks else np.nan, "limit_up": np.nan, "limit_down": np.nan,
                     "lock": "up" if j.get("isLimitUpPrice") else ("down" if j.get("isLimitDownPrice") else ""),
                     "time": f"{tm:%H:%M:%S}" if tm is not None else "",
                     "date": f"{tm:%Y%m%d}" if tm is not None else str(j.get("date", "")).replace("-", ""),
                     "chg": (last / prev - 1) if np.isfinite(last) and np.isfinite(prev) and prev > 0 else np.nan})
    return pd.DataFrame(rows)


def now_tw() -> pd.Timestamp:
    """台北現在時間（KOSTO_FAKE_NOW 只供測試／展示：例如 2026-11-24 10:30）。"""
    fake = os.environ.get("KOSTO_FAKE_NOW")
    if fake:
        try:
            return pd.Timestamp(fake).tz_localize("Asia/Taipei") if pd.Timestamp(fake).tzinfo is None else pd.Timestamp(fake).tz_convert("Asia/Taipei")
        except (ValueError, TypeError):
            pass
    return pd.Timestamp.now(tz="Asia/Taipei")


def market_phase(now: pd.Timestamp | None = None) -> str:
    """台北時間：盤前 / 盤中 / 盤後 / 休市（週末）。"""
    from .sessions import local, trading
    now = local("TW", now if now is not None else now_tw())
    if not trading("TW", now.date()):
        return "休市"
    hm = now.hour * 60 + now.minute
    if hm < 8 * 60 + 30:
        return "盤前"
    if hm < 13 * 60 + 30:
        return "盤中" if hm >= 9 * 60 else "盤前試撮"
    return "盤後"
