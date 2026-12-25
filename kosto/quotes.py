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


def _first_size(px, qty) -> float:
    """最佳一檔（跳過 0＝市價）的張數；沒有就 NaN。只供顯示，不主張可成交量。"""
    p, q = _levels(px), _levels(qty)
    return next((float(q[i]) for i, v in enumerate(p) if v > 0 and i < len(q)), np.nan)


def _tlong(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v / 1000.0 if np.isfinite(v) and v > 1e11 else None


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
                     "vendor_ts": _tlong(m.get("tlong")),                     # v3.49.5 證交所快照時間（毫秒）
                     "trade_ts": None,                                        # v3.49.6 快照沒有成交時間；由 TradeTracker 依累計量推定
                     "bid_size": _first_size(m.get("b"), m.get("g")), "ask_size": _first_size(m.get("a"), m.get("f")),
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
        self.raw = None                  # v3.49.6 原始封包留存（kosto/rawlog.py；預設關）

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
        from .feeds import FeedError, check_response, classify
        self._warmup()
        try:
            r = self.s.get(f"{MIS}/api/getStockInfo.jsp",
                           params={"ex_ch": "|".join(channels), "json": "1", "delay": "0", "_": int(time.time() * 1000)}, timeout=self.timeout)
            if self.raw is not None:
                self.raw("twse", "getStockInfo", getattr(r, "status_code", 0), getattr(r, "text", ""))
            check_response(r, "證交所")                      # v3.49.4 分清楚是被擋（403／429／HTML 擋頁）還是網路問題
            r.raise_for_status()
            js = r.json()
        except (requests.RequestException, ValueError, FeedError) as e:
            self.s = requests.Session()                      # 證交所偶爾斷掉閒置連線 → 下次換新連線、重新暖機
            self.s.headers.update(UA)
            self._warm = 0.0
            _health("twse", False, f"{classify(e)}｜{type(e).__name__}: {e}")
            raise
        df = parse_mis(js)
        if channels and df.empty:
            _health("twse", False, "empty")
            raise FeedError("empty", f"證交所沒有回傳報價（{js.get('rtmessage') or js.get('rtcode') or 'empty'}）")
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


def parse_fugle(t: str, j: dict) -> dict:
    """富果 intraday/quote → 一列。v3.49.6：官方文件寫明 lastPrice「包含試撮」，所以成交價只用 lastTrade.price、成交時間只用 lastTrade.time；
    試撮階段（isTrial）標 trial；沒有 lastTrade 就沒有成交時間，不再拿 lastUpdated 代替。bids／asks 價格 0＝市價委託，跳過。"""
    from .feeds import to_epoch
    lt = j.get("lastTrade") if isinstance(j.get("lastTrade"), dict) else {}
    lr = j.get("lastTrial") if isinstance(j.get("lastTrial"), dict) else {}
    trial = bool(j.get("isTrial"))
    px, src = _num(lt.get("price")), "fugle"
    if not np.isfinite(px):
        px, src = (_num(lr.get("price")), "trial") if trial else (_num(j.get("closePrice")), "pz")
    prev = _num(j.get("previousClose") or j.get("referencePrice"))
    ref = _num(j.get("referencePrice"))
    prev = ref if np.isfinite(ref) else prev                                    # 除權息日以參考價算漲跌
    trade_ep, vendor_ep = to_epoch(lt.get("time")), to_epoch(j.get("lastUpdated"))
    halt = j.get("tradingHalt")
    halted = bool((halt.get("isHalted") if isinstance(halt, dict) else halt) or j.get("isTradingHalt") or j.get("isLimitUpHalt") or j.get("isLimitDownHalt")
                  or j.get("isDelayedOpen") or j.get("isDelayedClose"))
    show = trade_ep if trade_ep is not None else vendor_ep
    tm = pd.Timestamp(show, unit="s", tz="UTC").tz_convert("Asia/Taipei") if show is not None else None

    def best(xs):
        for x in xs or []:
            v = _num((x or {}).get("price"))
            if np.isfinite(v):
                return v, _num((x or {}).get("size"))
        return np.nan, np.nan
    (bid, bs), (ask, as_) = best(j.get("bids")), best(j.get("asks"))
    tot = j.get("total") or {}
    return {"ticker": str(t), "name": j.get("name", ""), "price": px, "src": src, "prev": prev, "open": _num(j.get("openPrice")), "high": _num(j.get("highPrice")),
            "low": _num(j.get("lowPrice")), "volume": _num(tot.get("tradeVolume")), "bid": bid, "ask": ask, "bid_size": bs, "ask_size": as_, "limit_up": np.nan,
            "limit_down": np.nan, "lock": "up" if j.get("isLimitUpPrice") else ("down" if j.get("isLimitDownPrice") else ""),
            "time": f"{tm:%H:%M:%S}" if tm is not None else "", "date": f"{tm:%Y%m%d}" if tm is not None else str(j.get("date", "")).replace("-", ""),
            "trade_ts": trade_ep if src == "fugle" else None, "trade_basis": "vendor_trade_time" if trade_ep is not None and src == "fugle" else "unknown",
            "vendor_ts": vendor_ep, "trial": trial, "halted": halted, "serial": lt.get("serial"),
            "chg": (px / prev - 1) if np.isfinite(px) and np.isfinite(prev) and prev > 0 else np.nan}


def fugle_quotes(tickers, key: str, timeout: float = 5.0, session=None, raw=None) -> pd.DataFrame:
    """富果行情 API（使用者自己的 FUGLE_API_KEY；一檔一個 HTTP 請求）。429 立即停手並回報 Retry-After；raw＝原始封包留存函式（不含金鑰）。"""
    from .feeds import FeedError, retry_after
    s = session or requests.Session()
    rows, limited = [], None
    for t in list(dict.fromkeys(tickers))[:30]:
        try:
            r = s.get(f"{FUGLE}/intraday/quote/{t}", headers={"X-API-KEY": key}, timeout=timeout)
            if raw is not None:
                raw("fugle", f"intraday/quote/{t}", getattr(r, "status_code", 0), getattr(r, "text", ""))
            if r.status_code == 429:
                limited = FeedError("blocked", "富果 HTTP 429（額度用完）", 429, retry_after(r))
                break
            r.raise_for_status()
            j = r.json()
        except (requests.RequestException, ValueError):
            continue
        rows.append(parse_fugle(t, j))
    if limited is not None and not rows:
        raise limited
    df = pd.DataFrame(rows)
    if limited is not None:
        df.attrs["limited"] = limited.retry_after or 60.0
    return df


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
