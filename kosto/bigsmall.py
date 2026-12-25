"""v3.42 大戶／散戶買賣超（bar 圖）。

三種資料，畫面上都會標明是哪一種：
1. 即時（盤中）：富果逐筆成交（使用者自己的 FUGLE_API_KEY，/intraday/trades）。每一筆依「成交金額」分大單／中單／小單，
   依成交價對最佳一檔判斷主動買（外盤，價格≥賣一）或主動賣（內盤，價格≤買一），夾在中間的用 tick rule。
   台股逐筆資料沒有身分別，「大單＝大戶、小單＝散戶」是業界慣用的近似，不是真的知道是誰下的單。
2. 每日：三大法人買賣超合計 vs 融資增減（融資以散戶為主，常被當散戶指標）。
3. 每週：集保股權分散表，大戶（≥400 張）與散戶（<50 張）持股比例的週變化（百分點）。
"""
from __future__ import annotations

import threading
import time

import numpy as np
import pandas as pd

BIG_CHOICES = {"100萬": 1e6, "300萬": 3e6, "500萬": 5e6, "1000萬": 1e7}
SMALL_AMT = 5e5            # 小單：單筆 < 50 萬元
AFTER_SERIAL = 99999999    # 盤後定價那一筆，不算
PAGE = 500


def _ts(x):
    """富果 time：微秒 epoch（整數）或 ISO 字串 → 台北時間。"""
    try:
        if isinstance(x, (int, float, np.integer)) or (isinstance(x, str) and x.isdigit()):
            v = int(x)
            unit = "us" if v > 1e14 else ("ms" if v > 1e11 else "s")
            return pd.Timestamp(v, unit=unit, tz="UTC").tz_convert("Asia/Taipei").tz_localize(None)
        t = pd.Timestamp(x)
        return t.tz_convert("Asia/Taipei").tz_localize(None) if t.tzinfo else t
    except (TypeError, ValueError, OverflowError):
        return None


def page_array(rows) -> np.ndarray:
    """一頁 data[] → (n, 6) float 陣列 [time(μs), price, size, bid, ask, serial]，省記憶體（約 48 bytes／筆）。"""
    out = np.full((len(rows or []), 6), np.nan)
    for i, r in enumerate(rows or []):
        if not isinstance(r, dict):
            continue
        t = _ts(r.get("time"))
        out[i, 0] = (t - pd.Timestamp("1970-01-01")).value / 1e3 if t is not None else np.nan
        for k, c in (("price", 1), ("size", 2), ("bid", 3), ("ask", 4), ("serial", 5)):
            try:
                out[i, c] = float(r.get(k)) if r.get(k) not in (None, "") else np.nan
            except (TypeError, ValueError):
                pass
    return out


def frame_from_arrays(arrs) -> pd.DataFrame:
    a = np.vstack([x for x in arrs if len(x)]) if any(len(x) for x in arrs) else np.zeros((0, 6))
    a = a[np.isfinite(a[:, 0]) & np.isfinite(a[:, 1]) & (np.nan_to_num(a[:, 2]) > 0) & (a[:, 5] != AFTER_SERIAL)]
    df = pd.DataFrame({"time": pd.to_datetime(a[:, 0] * 1e3), "price": a[:, 1], "size": a[:, 2], "bid": a[:, 3],
                       "ask": a[:, 4], "serial": a[:, 5]})
    if df.empty:
        return df
    if df["serial"].notna().all():
        df = df.drop_duplicates("serial", keep="last")
    return df.sort_values(["time", "serial"]).reset_index(drop=True)


def parse_trades(rows) -> pd.DataFrame:
    """富果 trades data[] → DataFrame(time, price, size(張), bid, ask, serial)，依時間排序、去掉盤後定價與重複序號。"""
    out = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        try:
            ser = int(r.get("serial", -1))
        except (TypeError, ValueError):
            ser = -1
        if ser == AFTER_SERIAL:
            continue
        t = _ts(r.get("time"))
        try:
            px, sz = float(r.get("price")), float(r.get("size"))
        except (TypeError, ValueError):
            continue
        if t is None or not np.isfinite(px) or not np.isfinite(sz) or sz <= 0:
            continue
        b = r.get("bid")
        a = r.get("ask")
        out.append((t, px, sz, float(b) if b not in (None, "") else np.nan, float(a) if a not in (None, "") else np.nan, ser))
    df = pd.DataFrame(out, columns=["time", "price", "size", "bid", "ask", "serial"])
    if df.empty:
        return df
    df = df.drop_duplicates("serial", keep="last") if (df["serial"] >= 0).all() else df
    return df.sort_values(["time", "serial"]).reset_index(drop=True)


def classify(df: pd.DataFrame, big_amt: float = 3e6, small_amt: float = SMALL_AMT) -> pd.DataFrame:
    """加上 side（+1 外盤主動買、−1 內盤主動賣、0 無法判斷）、amount（元）、cls（大／中／小）、known（side 是否有依據）。
    v3.49.7（RC14 第 7 頁）：買一＝賣一（同價）或買一＞賣一（交叉、不同時點拼在一起）時五檔不可用來分內外盤 → 無法判定，也不拿 tick rule 硬猜。"""
    if df is None or df.empty:
        return df
    d = df.copy()
    px = d["price"].to_numpy(float)
    side = np.zeros(len(d))
    ask, bid = d["ask"].to_numpy(float), d["bid"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        bad = np.isfinite(ask) & np.isfinite(bid) & (bid >= ask)
        side[np.isfinite(ask) & (px >= ask) & ~bad] = 1
        side[(side == 0) & np.isfinite(bid) & (px <= bid) & ~bad] = -1
    prev = np.r_[np.nan, px[:-1]]
    last = 0.0
    for i in range(len(d)):                                  # 夾在買賣一之間（或沒有五檔）→ tick rule
        if side[i] == 0 and i > 0 and not bad[i]:
            side[i] = 1 if px[i] > prev[i] else (-1 if px[i] < prev[i] else last)
        if side[i] != 0:
            last = side[i]
    if len(d):
        has_book = np.isfinite(ask[0]) or np.isfinite(bid[0])
        if not has_book:                                     # 開盤第一筆（集合競價）不分內外盤
            side[0] = 0
    d["side"], d["known"] = side, side != 0
    d["amount"] = px * d["size"].to_numpy(float) * 1000
    d["cls"] = np.where(d["amount"] >= big_amt, "big", np.where(d["amount"] < small_amt, "small", "mid"))
    return d


def buckets(d: pd.DataFrame, freq: str = "5min") -> pd.DataFrame:
    """每 freq 的大／中／小單淨買（張）＝外盤 − 內盤。"""
    if d is None or d.empty or "side" not in d:
        return pd.DataFrame()
    x = d.assign(net=d["size"] * d["side"])
    g = x.groupby([pd.Grouper(key="time", freq=freq), "cls"])["net"].sum().unstack("cls").fillna(0.0)
    for c in ("big", "mid", "small"):
        if c not in g:
            g[c] = 0.0
    g = g[["big", "mid", "small"]]
    g.columns = ["big_net", "mid_net", "small_net"]
    return g[(g != 0).any(axis=1)]


def totals(d: pd.DataFrame) -> dict:
    """今日各類單的主動買、主動賣（張與金額）與淨額。"""
    out = {}
    if d is None or d.empty or "side" not in d:
        return out
    for c in ("big", "mid", "small"):
        m = d["cls"] == c
        b, s = m & (d["side"] > 0), m & (d["side"] < 0)
        out[c] = {"buy": float(d.loc[b, "size"].sum()), "sell": float(d.loc[s, "size"].sum()),
                  "buy_amt": float(d.loc[b, "amount"].sum()), "sell_amt": float(d.loc[s, "amount"].sum()),
                  "n": int(m.sum())}
        out[c]["net"] = out[c]["buy"] - out[c]["sell"]
        out[c]["net_amt"] = out[c]["buy_amt"] - out[c]["sell_amt"]
    vol = float(d["size"].sum())
    out["volume"] = vol
    out["unknown_vol"] = float(d.loc[d["side"] == 0, "size"].sum())                         # 無法判定內外盤的張數，另列，不歸到任何一邊
    out["big_share"] = float(d.loc[d["cls"] == "big", "size"].sum() / vol) if vol > 0 else np.nan
    out["first"], out["last"] = d["time"].iloc[0], d["time"].iloc[-1]
    return out


def read(tt: dict) -> list[str]:
    if not tt or "big" not in tt:
        return []
    b, s = tt["big"], tt["small"]
    out = []
    if b["net"] == 0 or s["net"] == 0:
        if b["net"] != 0:
            out.append("大單" + ("淨買為主：大戶偏買。" if b["net"] > 0 else "淨賣為主：大戶偏賣。"))
    elif b["net"] > 0 and s["net"] < 0:
        out.append("大單淨買、小單淨賣：大戶買、散戶賣，籌碼往大戶集中（短線偏多的典型樣子）。")
    elif b["net"] < 0 and s["net"] > 0:
        out.append("大單淨賣、小單淨買：大戶倒貨給散戶，要小心（短線偏空的典型樣子）。")
    elif b["net"] > 0 and s["net"] > 0:
        out.append("大小單都淨買：買盤全面，但追價者多，留意隔天的獲利了結。")
    elif b["net"] < 0 and s["net"] < 0:
        out.append("大小單都淨賣：賣壓全面。")
    if np.isfinite(tt.get("big_share", np.nan)):
        out.append(f"大單占今日成交量 {tt['big_share'] * 100:.0f}%。")
    return out


# ------------------------------------------------------------------ 富果逐筆成交：增量抓取（每次重新整理只抓新的頁）
class TradeBook:
    """每檔股票記住已抓到的逐筆成交與 offset（sort=asc 分頁，盤中新成交只會接在後面，不會重複）。最多記 max_symbols 檔。"""

    def __init__(self, max_symbols: int = 6, clock=time.time):
        self.books: dict[str, dict] = {}
        self.max_symbols = max_symbols
        self.clock = clock
        self.lock = threading.Lock()

    def _get(self, sym: str, day: str) -> dict:
        bk = self.books.get(sym)
        if bk is None or bk["day"] != day:
            bk = self.books[sym] = {"day": day, "arrs": [], "n": 0, "offset": 0, "done": False, "err": "", "ts": 0.0}
        bk["used"] = self.clock()
        if len(self.books) > self.max_symbols:
            old = min((k for k in self.books if k != sym), key=lambda k: self.books[k].get("used", 0))
            del self.books[old]
        return bk

    def update(self, sym: str, fetch_page, day: str, max_pages: int = 6) -> dict:
        """fetch_page(offset) → (status_code, payload)。回傳該檔的記錄（arrs／n／done／err）；frame_from_arrays(bk["arrs"]) 轉成表。"""
        with self.lock:
            bk = self._get(sym, day)
            for _ in range(max_pages):
                code, payload = fetch_page(bk["offset"])
                if code == 429:
                    bk["err"] = "富果 API 達到速率上限，稍後自動補抓"
                    break
                if code != 200 or not isinstance(payload, dict):
                    bk["err"] = f"富果 API 回應 {code}"
                    break
                pday = str(payload.get("date") or day)
                if pday != bk["day"]:                       # 換日：重來
                    bk = self.books[sym] = {"day": pday, "arrs": [], "n": 0, "offset": 0, "done": False, "err": "", "ts": 0.0,
                                            "used": self.clock()}
                data = payload.get("data") or []
                if data:
                    bk["arrs"].append(page_array(data))
                    bk["n"] += len(data)
                bk["offset"] += len(data)
                bk["err"] = ""
                if len(data) < PAGE:
                    bk["done"] = True
                    break
                bk["done"] = False
            bk["ts"] = self.clock()
            return bk


def fugle_page_fn(sym: str, key: str, base: str, timeout: float = 6.0, session=None):
    import requests
    s = session or requests.Session()

    def page(offset: int):
        try:
            r = s.get(f"{base}/intraday/trades/{sym}", headers={"X-API-KEY": key},
                      params={"sort": "asc", "offset": int(offset), "limit": PAGE}, timeout=timeout)
            return r.status_code, (r.json() if r.status_code == 200 else None)
        except (requests.RequestException, ValueError):
            return 0, None
    return page


# ------------------------------------------------------------------ 每日、每週（不用金鑰）
def daily_proxy(df: pd.DataFrame, n: int = 20) -> pd.DataFrame:
    """每日：三大法人合計買賣超（張） vs 融資增減（張，散戶指標）。
    v3.49.7：三欄都沒有資料＝缺值（NaN），不是 0；parts＝當天有幾個法人欄位有資料。"""
    if df is None or df.empty or "foreign" not in df:
        return pd.DataFrame()
    d = df.tail(n + 1).copy()
    x = d[[c for c in ("foreign", "trust", "dealer") if c in d]]
    out = pd.DataFrame({"inst": x.sum(axis=1, min_count=1), "parts": x.notna().sum(axis=1)})
    if "mbal" in d and d["mbal"].notna().sum() >= 2:
        out["margin"] = d["mbal"].diff()
    return out.tail(n)


def weekly_holders(df: pd.DataFrame, n: int = 12) -> pd.DataFrame:
    """每週：大戶（≥400 張）與散戶（<50 張）持股比例的週變化（百分點）。
    v3.49.7：零變動的那一週也是一筆資料（51、52、52、53 → +1、0、+1），不再刪掉；有 tdcc_date 欄時以公布日期為準。"""
    if df is None or df.empty or "big400" not in df or df["big400"].notna().sum() < 3:
        return pd.DataFrame()
    cols = [c for c in ("big400", "retail50", "big1000") if c in df]
    w = df[cols].dropna(how="all")
    if "tdcc_date" in df:                                                     # 有集保資料日：一個資料日一筆
        w = w.groupby(pd.to_datetime(df.loc[w.index, "tdcc_date"])).last()
    else:
        w = w.resample("W-FRI").last().dropna(how="all")
        same = (w.diff().abs().sum(axis=1) == 0).to_numpy()                   # 沒有公布日期時，最後連續不變的幾週分不出「零變動」還是「還沒公布」→ 不列；中間的零變動週照列
        k = len(w)
        while k > 1 and same[k - 1]:
            k -= 1
        w = w.iloc[:k]
    dw = w.diff().dropna(how="all").tail(n)
    out = pd.DataFrame({"big": dw["big400"]})
    if "retail50" in dw:
        out["retail"] = dw["retail50"]
    out.index = [pd.Timestamp(i) for i in out.index]
    return out


def weekly_read(w: pd.DataFrame) -> str:
    if w is None or w.empty:
        return ""
    b1 = float(w["big"].iloc[-1])
    b4 = float(w["big"].tail(4).sum())
    r4 = float(w["retail"].tail(4).sum()) if "retail" in w else np.nan
    s = f"最近一週大戶持股 {b1:+.2f} 個百分點；近 4 週大戶 {b4:+.2f}"
    if np.isfinite(r4):
        s += f"、散戶 {r4:+.2f}"
        if b4 > 0.3 and r4 < 0:
            s += " → 籌碼往大戶集中"
        elif b4 < -0.3 and r4 > 0:
            s += " → 籌碼渙散（大戶減、散戶增）"
    return s + "。"
