"""v3.29 全 App 共用的證交所即時報價（盤中「可能延遲 20 分」的根本修正）。

問題：每個頁面、每個自動更新區塊（頁首、⚡ 現在最值得買、選股卡片、總覽 300 檔、產業鏈…）各自每 15～30 秒向證交所 MIS 要報價，
一次刷新就是好幾個請求；證交所 MIS「每 5 秒超過 3 個請求就會封鎖 IP」（twstock 專案說明），Streamlit 雲端的 IP 又和其他 App 共用
→ 常被擋 → 每檔都退回 Yahoo 分時（台股延遲約 20 分鐘）。

做法：
* 一個程序只有一個 QuoteHub（App 用 st.cache_resource 共用）。頁面只「登記要哪些代號」＋讀快取，不直接打證交所。
* 背景執行緒依登記清單輪詢：全 App 每 6 秒最多 2 個請求、每個請求最多 80 檔（300 檔約 12 秒輪完一圈）；盤中每檔最快 5 秒更新一次
  （證交所本來就是 5 秒一個快照），盤後 2 分鐘一次；3 分鐘沒有頁面要的代號就不再更新（沒人看就不打證交所）。
* 失敗或被擋：20→40→80→160→300 秒退避，期間沿用快取（標示幾秒前），不會整片退回 20 分鐘前的 Yahoo。
* 盤中軌跡：每檔每次更新記一點（時間、價格、量），補上 Yahoo 分時延遲的那段，走勢圖不再停在 20 分鐘前。
只做顯示，不影響選股模型。
"""
from __future__ import annotations

import threading
import time
from collections import deque

import numpy as np
import pandas as pd

MAX_REQ, WINDOW = 2, 6.0          # 證交所：每 5 秒 3 個就封鎖 → 我們每 6 秒最多 2 個（另有每 10 分鐘一次的暖機請求）
BATCH = 80
LIVE_MIN_AGE, IDLE_MIN_AGE = 5.0, 120.0
WANT_TTL = 180.0
BACKOFF = (20, 40, 80, 160, 300)
TRACK_MAX = 3000
TRADE_SRC = ("trade", "pz", "limit_up", "limit_down", "fugle")


def code_of(ch: str) -> str:
    """'tse_2330.tw' → '2330'；'tse_t00.tw' → 't00'。"""
    s = str(ch)
    return s.split("_", 1)[1].rsplit(".", 1)[0] if "_" in s else s


class QuoteHub:
    def __init__(self, fetch, live_fn=None, clock=time.time, max_req: int = MAX_REQ, window: float = WINDOW, batch: int = BATCH):
        self.fetch = fetch                       # fetch(list[channel]) → DataFrame（quotes.parse_mis 欄位）；失敗就丟例外
        self.live_fn = live_fn or (lambda: True)  # 現在是不是盤中（決定多快更新）
        self.clock = clock
        self.max_req, self.window, self.batch = max_req, window, batch
        self.lock = threading.RLock()
        self.cache: dict = {}
        self.want: dict = {}
        self.reqs: deque = deque()
        self.done: deque = deque(maxlen=600)
        self.fail_n = 0
        self.blocked_until = 0.0
        self.last_ok = 0.0
        self.last_err = ""
        self.n_ok = self.n_err = 0
        self.tracks: dict = {}
        self._thread = None

    # ------------------------------------------------------------------ 頁面用
    def request(self, chs) -> None:
        now = self.clock()
        with self.lock:
            for c in chs:
                self.want[c] = now

    def get(self, chs) -> pd.DataFrame:
        """快取裡有的代號（不論多舊；age＝幾秒前更新）。"""
        now = self.clock()
        with self.lock:
            rows = []
            for c in chs:
                r = self.cache.get(c)
                if r is not None:
                    x = {k: v for k, v in r.items() if k != "_ts"}
                    x["age"] = now - r["_ts"]
                    rows.append(x)
        return pd.DataFrame(rows)

    def track(self, ch) -> list:
        with self.lock:
            return list(self.tracks.get(ch, {}).get("pts", []))

    def health(self) -> dict:
        now = self.clock()
        with self.lock:
            per_min = sum(1 for t in self.done if now - t <= 60)
            return {"ok_age": (now - self.last_ok) if self.last_ok else None, "blocked_for": max(0.0, self.blocked_until - now),
                    "last_err": self.last_err, "per_min": per_min, "cached": len(self.cache), "wanted": len(self.want),
                    "n_ok": self.n_ok, "n_err": self.n_err}

    # ------------------------------------------------------------------ 輪詢
    def _min_age(self) -> float:
        try:
            return LIVE_MIN_AGE if self.live_fn() else IDLE_MIN_AGE
        except Exception:  # noqa: BLE001
            return LIVE_MIN_AGE

    def due(self, prefer=()) -> list:
        now = self.clock()
        ma = self._min_age()
        with self.lock:
            for c in [c for c, t in self.want.items() if now - t > WANT_TTL]:
                self.want.pop(c, None)
            ts = {c: self.cache.get(c, {}).get("_ts", 0.0) for c in self.want}
        cand = [c for c, t in ts.items() if now - t >= ma]
        pset = set(prefer)
        first = [c for c in prefer if c in cand]
        rest = sorted((c for c in cand if c not in pset), key=lambda c: ts[c])
        return (first + rest)[: self.batch]

    def allowed(self) -> bool:
        now = self.clock()
        if now < self.blocked_until:
            return False
        while self.reqs and now - self.reqs[0] > self.window:
            self.reqs.popleft()
        return len(self.reqs) < self.max_req

    def tick(self, prefer=()) -> int:
        """一步：挑最久沒更新的（prefer 優先）最多 batch 檔、限流允許就向證交所要一次。回傳拿到幾檔。"""
        chs = self.due(prefer)
        if not chs:
            return 0
        with self.lock:
            if not self.allowed():
                return 0
            self.reqs.append(self.clock())
        try:
            df = self.fetch(chs)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return 0
        return self._ok(chs, df)

    def _fail(self, e) -> None:
        with self.lock:
            self.n_err += 1
            self.fail_n += 1
            self.blocked_until = self.clock() + BACKOFF[min(self.fail_n - 1, len(BACKOFF) - 1)]
            self.last_err = f"{type(e).__name__}: {str(e)[:80]}"

    def _ok(self, chs, df) -> int:
        now = self.clock()
        by_code = {code_of(c): c for c in chs}
        n = 0
        with self.lock:
            self.fail_n = 0
            self.n_ok += 1
            self.last_ok = now
            self.done.append(now)
            for r in (df.to_dict("records") if df is not None and len(df) else []):
                ch = by_code.get(str(r.get("ticker", "")))
                if ch is None:
                    continue
                self.cache[ch] = {**r, "_ts": now}
                n += 1
                self._track(ch, r, now)
        return n

    def _track(self, ch, r, now) -> None:
        px = r.get("price")
        try:
            px = float(px)
        except (TypeError, ValueError):
            return
        if not np.isfinite(px) or str(r.get("src") or "trade") not in TRADE_SRC:
            return
        day, tm = str(r.get("date") or ""), str(r.get("time") or "")
        tr = self.tracks.get(ch)
        if tr is None or tr["day"] != day:
            tr = self.tracks[ch] = {"day": day, "pts": []}
        if tr["pts"] and tr["pts"][-1][0] == tm:
            return
        tr["pts"].append((tm, px, r.get("volume"), day))
        if len(tr["pts"]) > TRACK_MAX:
            del tr["pts"][: len(tr["pts"]) - TRACK_MAX]

    # ------------------------------------------------------------------ 背景執行緒
    def start(self, sleep=time.sleep) -> None:
        if self._thread is not None and self._thread.is_alive():
            return

        def loop():
            while True:
                try:
                    n = self.tick()
                    busy = bool(self.due())
                except Exception:  # noqa: BLE001
                    n, busy = 0, False
                sleep(0.5 if (n or busy) else 2.0)
        self._thread = threading.Thread(target=loop, name="kosto-quotehub", daemon=True)
        self._thread.start()

    def fill(self, chs, wait: float = 3.0, sleep=time.sleep) -> None:
        """頁面第一次要到快取裡沒有的代號：同步補一次（仍守限流，最多等 wait 秒），避免第一次畫面就退回 Yahoo。"""
        self.request(chs)
        with self.lock:
            missing = [c for c in chs if c not in self.cache]
        t0 = self.clock()
        while missing and self.clock() - t0 < wait:
            if self.tick(prefer=missing) == 0:
                if self.clock() < self.blocked_until:
                    return
                sleep(0.3)
            with self.lock:
                missing = [c for c in missing if c not in self.cache]


def status_text(h: dict, live: bool) -> tuple[str, str]:
    """(燈號, 文字)：頁首的報價狀態。"""
    if not live:
        return "green", ""
    if h.get("blocked_for", 0) > 0:
        age = h.get("ok_age")
        return "red", (f"證交所暫時擋住，{h['blocked_for']:.0f} 秒後重試" + (f"（用 {age:.0f} 秒前的報價）" if age is not None else ""))
    age = h.get("ok_age")
    if age is None:
        return "amber", "即時報價連線中"
    if age <= 20:
        return "green", f"即時報價 {age:.0f} 秒前"
    return ("amber" if age <= 120 else "red"), f"即時報價 {age:.0f} 秒前更新"


def merge_track(d: dict | None, pts: list, day=None) -> dict | None:
    """把 QuoteHub 記下的盤中軌跡（HH:MM:SS, 價, 量, YYYYMMDD）接在 Yahoo 分時最後一點之後（Yahoo 台股約延遲 20 分鐘）。"""
    if d is None or not pts:
        return d
    rows = []
    for tm, px, _vol, dd in pts:
        try:
            t = pd.Timestamp(f"{pd.Timestamp(str(dd)).date()} {tm}")
        except (ValueError, TypeError):
            continue
        if pd.Timestamp(t).date() != pd.Timestamp(d["date"]).date():
            continue
        rows.append((t, float(px)))
    if not rows:
        return d
    last = d["t"][-1]
    new = [(t, p) for t, p in rows if t > last + pd.Timedelta(seconds=30)]
    if not new:
        return d
    keep, prev_t = [], last
    for t, p in new:                                       # 每 30 秒最多一點（迷你圖不需要 5 秒一點）
        if t - prev_t >= pd.Timedelta(seconds=30):
            keep.append((t, p))
            prev_t = t
    if keep[-1][0] != new[-1][0]:
        keep.append(new[-1])
    d = dict(d)
    d["t"] = d["t"].append(pd.DatetimeIndex([t for t, _ in keep]))
    d["v"] = np.append(d["v"], [p for _, p in keep])
    d["vol"] = np.append(d["vol"], np.full(len(keep), np.nan))
    d["last"] = keep[-1][1]
    d["time"] = max(pd.Timestamp(d["time"]), keep[-1][0])
    d["high"] = max(d["high"], max(p for _, p in keep))
    d["low"] = min(d["low"], min(p for _, p in keep))
    d["live_point"] = True
    return d
