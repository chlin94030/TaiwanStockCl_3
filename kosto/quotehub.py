"""v3.29 全 App 共用的證交所即時報價（盤中「可能延遲 20 分」的根本修正）。

問題：每個頁面、每個自動更新區塊（頁首、現在最值得買、選股卡片、總覽 300 檔、產業鏈…）各自每 15～30 秒向證交所 MIS 要報價，
一次刷新就是好幾個請求；證交所 MIS「每 5 秒超過 3 個請求就會封鎖 IP」（twstock 專案說明），Streamlit 雲端的 IP 又和其他 App 共用
→ 常被擋 → 每檔都退回 Yahoo 分時（台股延遲約 20 分鐘）。

做法：
* 一個程序只有一個 QuoteHub（App 用 st.cache_resource 共用）。頁面只「登記要哪些代號」＋讀快取，不直接打證交所。
* 背景執行緒依登記清單輪詢：全 App 每 6 秒最多 2 個請求、每個請求最多 80 檔（300 檔約 12 秒輪完一圈）；盤中每檔最快 5 秒更新一次
  （證交所本來就是 5 秒一個快照），盤後 2 分鐘一次；3 分鐘沒有頁面要的代號就不再更新（沒人看就不打證交所）。
* 失敗或被擋：20→40→80→160→300 秒退避，期間沿用快取（標示幾秒前），不會整片退回 20 分鐘前的 Yahoo。
* 盤中軌跡：每檔每次更新記一點（時間、價格、量），補上 Yahoo 分時延遲的那段，走勢圖不再停在 20 分鐘前。
只做顯示，不影響選股模型。

v3.49.4（實機：證交所從 09:01 起持續被擋，畫面用 2,917 秒前的報價）：
* 備援來源（kosto/feeds.py：富果、Yahoo 奇摩、Yahoo 分時）：證交所超過 STALE_AFTER 秒沒有新報價時，背景依序向備援來源要
  「頁面正在看」的代號；每個來源各自限流、退避。
* get() 依「有效年齡」挑最新的一筆（快照型＝距離抓取、成交時間型＝距離來源時間），標明來源（feed）。
* 退避結束後先送 1 檔的探測請求，通了才恢復整批（不再用整批 80 檔去碰還在擋的證交所）。

v3.49.6（RC13 第 6、7 頁）：
* 收件年齡用單調時鐘；證交所的成交時間由累計量變化推定（quoteverdict.TradeTracker），同一筆成交不會因為重抓快照而變年輕。
* 備援服務分級：富果每 10 秒最多 8 檔、16 檔以內才維持得住 20 秒快照規則 → 依「持倉 → 正在看的個股 → 今日名單」取前 16 檔保證服務，
  其餘標 tier=browse，只顯示、不給提示（不讓提示一亮一滅）。
* 開盤前預定清單（set_plan）：開啟監測時，不論有沒有人看畫面都會照清單輪詢並記錄；沒開監測時，只有頁面在看的代號會更新。
"每 5 秒 3 個請求" 是 twstock 專案的說明，不是證交所公告；證交所沒有公布 MIS 的額度。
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
TRADE_SRC = ("trade", "pz", "limit_up", "limit_down", "fugle", "yahoo_tw")
SERVE = 16                         # v3.49.6 備援保證服務檔數（8 檔／10 秒 → 週期 20 秒）
STALE_AFTER = 30.0                 # v3.49.4 盤中證交所超過 30 秒沒有新報價 → 開始用備援來源補


def code_of(ch: str) -> str:
    """'tse_2330.tw' → '2330'；'tse_t00.tw' → 't00'。"""
    s = str(ch)
    return s.split("_", 1)[1].rsplit(".", 1)[0] if "_" in s else s


class QuoteHub:
    def __init__(self, fetch, live_fn=None, clock=time.time, max_req: int = MAX_REQ, window: float = WINDOW, batch: int = BATCH,
                 alts=None, stale_after: float = STALE_AFTER, mono=None, rawlog=None):
        self.fetch = fetch                       # fetch(list[channel]) → DataFrame（quotes.parse_mis 欄位）；失敗就丟例外
        self.live_fn = live_fn or (lambda: True)  # 現在是不是盤中（決定多快更新）
        self.clock = clock
        self.mono = mono or (time.monotonic if clock is time.time else clock)      # 經過秒數一律用單調時鐘
        from .quoteverdict import TradeTracker
        self.trades = TradeTracker()
        self.rawlog = rawlog
        self.plan: dict = {}
        self.next_plan: list = []                 # 頁面最近一次提出的服務清單；背景執行緒在交易日 08:00–09:00 自動封存，不需要有人開畫面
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
        self.alts = list(alts or [])              # v3.49.4 備援來源（kosto/feeds.Feed），依序嘗試
        self.focus: dict = {}                     # 優先服務的代號 → (最後要求時刻, 優先序 1 持倉／2 正在看／3 名單)
        self.alt_cache: dict = {a.name: {} for a in self.alts}
        self.stale_after = stale_after
        self.probe_n = 0
        from .quote_guard import Monitor               # v3.49.5 固定觀測格（RC12 p.11）
        self.monitor = Monitor()
        self.obs_every = 60.0
        self._last_obs = 0.0

    # ------------------------------------------------------------------ 頁面用
    def request(self, chs, focus: int = 0) -> None:
        """focus：0 一般、1 持倉或已下未成委託、2 正在看的個股、3 今日名單。備援容量有限時依此順序保證前 SERVE 檔。"""
        now = self.clock()
        with self.lock:
            for c in chs:
                self.want[c] = now
                if focus:
                    old = self.focus.get(c)
                    keep = old is not None and now - old[0] <= WANT_TTL and old[1] < int(focus)
                    self.focus[c] = (now, old[1] if keep else int(focus))

    def served(self) -> list:
        """備援期間保證服務的代號（最多 SERVE 檔）。"""
        now = self.clock()
        with self.lock:
            live = [(p, i, c) for i, (c, (t, p)) in enumerate(self.focus.items()) if now - t <= WANT_TTL]
        return [c for _, _, c in sorted(live)][:SERVE]

    def set_plan(self, day: str, chs, sealed_by: str = "") -> dict:
        """開盤前預定清單。只能設一次；09:00 之後才設的標 ontime=False（分母仍照清單算，但不算盤前封存）。"""
        import hashlib
        now = self.clock()
        t = pd.Timestamp(now, unit="s", tz="UTC").tz_convert("Asia/Taipei")
        if self.plan.get("day") == day:
            return self.plan
        chs = list(dict.fromkeys(chs))
        self.plan = {"day": day, "targets": chs, "sealed_at": now, "ontime": str(t.date()) == day and t.hour * 60 + t.minute < 540, "by": sealed_by,
                     "hash": hashlib.sha256("|".join([day, *chs]).encode()).hexdigest()}
        if self.rawlog is not None:
            self.rawlog.write("plan", **{k: v for k, v in self.plan.items()})
        return self.plan

    def _el(self, r: dict) -> float:
        """距離收件幾秒（單調時鐘；舊格式只有牆鐘時間就用牆鐘）。"""
        return max(0.0, self.mono() - r["_m"]) if "_m" in r else max(0.0, self.clock() - r["_ts"])

    def _cands(self, c, now) -> list:
        """(有效年齡, 來源, 列)。證交所與快照型來源＝距離抓取；成交時間型＝距離來源自己標的時間。"""
        out = []
        r = self.cache.get(c)
        if r is not None:
            out.append((self._el(r), "twse", r))
        for a in self.alts:
            r = self.alt_cache.get(a.name, {}).get(c)
            if r is None:
                continue
            q = r.get("qts")
            el = self._el(r)
            age = el if a.snapshot or q is None or not np.isfinite(float(q)) else max(now - float(q), el)
            out.append((age, a.name, r))
        return out

    def _pick(self, cand: list, now: float):
        """不同意義的時間不直接比大小（RC12 Q1）。
        1. 有可驗證成交時間的列 → 取最後成交時間最新的；同時間先取證交所／富果。
        2. 都沒有 → 取收件最新、且不是延遲分 K 的列（只顯示）。
        3. 只剩延遲分 K → delayed_only。
        兩層比對：同一序號價格不符＝conflict（隔離）；最後成交相近但價差過大＝suspect（撤提示、等下一筆）。"""
        from .quoteverdict import divergence, same_event_conflict
        ok = [(a, f, r) for a, f, r in cand if str(r.get("src") or "") in ("trade", "fugle", "yahoo_tw")]
        tr = [(float(r["trade_ts"]), 0 if f in ("twse", "fugle") else 1, a, f, r) for a, f, r in ok if r.get("trade_ts") is not None and np.isfinite(float(r["trade_ts"]))]
        rows = [r for *_, r in cand]
        conflict, suspect = same_event_conflict(rows), divergence([r for a, _, r in cand if a <= 120])
        if tr:
            _, _, age, feed, r = max(tr, key=lambda x: (x[0], -x[1]))
            return age, feed, r, False, conflict, suspect
        live = [(a, f, r) for a, f, r in cand if str(r.get("src") or "") != "yahoo"]
        if live:
            age, feed, r = min(live, key=lambda x: self._el(x[2]))
            return age, feed, r, False, conflict, suspect
        age, feed, r = min(cand, key=lambda x: x[0])
        return age, feed, r, True, conflict, suspect

    def get(self, chs) -> pd.DataFrame:
        """快取裡有的代號（不論多舊）。age／recv_age＝距離收件（單調時鐘）、feed＝來源、delayed_only＝只剩延遲分 K、conflict／suspect＝來源不一致、
        tier＝serve／browse（備援容量外）。"""
        now = self.clock()
        srv = set(self.served())
        with self.lock:
            rows = []
            for c in chs:
                cand = self._cands(c, now)
                if not cand:
                    continue
                age, feed, r, delayed, conflict, suspect = self._pick(cand, now)
                x = {k: v for k, v in r.items() if k not in ("_ts", "_m")}
                x["recv_ts"], x["recv_age"] = r["_ts"], self._el(r)
                x["age"] = x["recv_age"] if not delayed and feed in ("twse", "fugle") else age
                x["feed"], x["delayed_only"], x["conflict"], x["suspect"] = feed, bool(delayed), bool(conflict), bool(suspect)
                x["tier"] = "browse" if feed == "fugle" and c not in srv else "serve"
                x["_ch"] = c
                rows.append(x)
        return pd.DataFrame(rows)

    def best_age(self, chs=None) -> tuple[float | None, str]:
        """(要看的代號裡最新一筆的中位數有效年齡, 主要來源)；給頁首狀態用。"""
        now = self.clock()
        with self.lock:
            chs = list(chs) if chs is not None else list(self.want)
            best = [self._pick(cs, now)[:2] for cs in (self._cands(c, now) for c in chs) if cs]
        if not best:
            return None, ""
        feeds = pd.Series([b[1] for b in best]).value_counts()
        return float(np.median([b[0] for b in best])), str(feeds.index[0])

    def track(self, ch) -> list:
        with self.lock:
            return list(self.tracks.get(ch, {}).get("pts", []))

    def health(self) -> dict:
        now = self.clock()
        with self.lock:
            per_min = sum(1 for t in self.done if now - t <= 60)
            h = {"ok_age": (now - self.last_ok) if self.last_ok else None, "blocked_for": max(0.0, self.blocked_until - now),
                 "last_err": self.last_err, "per_min": per_min, "cached": len(self.cache), "wanted": len(self.want),
                 "n_ok": self.n_ok, "n_err": self.n_err}
            ts = [float(r["trade_ts"]) for r in self.cache.values() if r.get("trade_ts") is not None and np.isfinite(float(r["trade_ts"]))]
            h["last_trade_ts"] = max(ts) if ts else None           # v3.49.7 首頁「最後有效成交」：快取裡最晚的一筆可確認成交時間
            h["fresh_share"] = (sum(1 for c in self.want if c in self.cache and self._el(self.cache[c]) <= 20) / len(self.want)) if self.want else None
            if self.alts:                                   # v3.49.4 備援來源的健康與目前最新報價的年齡
                h["feeds"] = [a.health() for a in self.alts]
        if self.alts:
            age, feed = self.best_age()
            h["best_age"], h["best_feed"] = age, feed
        return h

    # ------------------------------------------------------------------ 輪詢
    def _min_age(self) -> float:
        try:
            return LIVE_MIN_AGE if self.live_fn() else IDLE_MIN_AGE
        except Exception:  # noqa: BLE001
            return LIVE_MIN_AGE

    def propose(self, chs) -> None:
        with self.lock:
            self.next_plan = list(dict.fromkeys(chs))[:SERVE]

    def _auto_plan(self, now: float) -> None:
        """交易日 08:00 起自動封存；09:00 後才封存的標 ontime=False。"""
        if self.rawlog is None or not self.next_plan:
            return
        t = pd.Timestamp(now, unit="s", tz="UTC").tz_convert("Asia/Taipei")
        day, m = str(t.date()), t.hour * 60 + t.minute
        if self.plan.get("day") == day or not 480 <= m < 810:
            return
        from .sessions import trading
        if trading("TW", t.date()):
            self.set_plan(day, self.next_plan, sealed_by="背景自動")

    def _keep_plan(self, now: float) -> None:
        """開啟監測且有當日清單：清單內的代號持續輪詢，不需要有人在看畫面。"""
        if self.rawlog is None or not self.plan:
            return
        if self.plan["day"] == str(pd.Timestamp(now, unit="s", tz="UTC").tz_convert("Asia/Taipei").date()):
            for c in self.plan["targets"]:
                self.want[c] = now

    def due(self, prefer=()) -> list:
        now = self.clock()
        ma = self._min_age()
        with self.lock:
            self._keep_plan(now)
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
            if self.fail_n > 0:                     # v3.49.4 剛被擋過：先用 1 檔探測，通了才恢復整批
                chs = chs[:1]
                self.probe_n += 1
        try:
            df = self.fetch(chs)
        except Exception as e:  # noqa: BLE001
            self._fail(e)
            return 0
        return self._ok(chs, df)

    def observe(self) -> int:
        """背景迴圈每次呼叫：記心跳；盤中每 obs_every 秒記一格。觀測秒數每分鐘不同（避免固定第 30 秒看不到第 0–5 秒的錯誤）。
        標的＝當日預定清單；沒有清單時只能記「頁面正在看」的代號，並標 basis=viewer（沒人看就沒有紀錄）。"""
        now = self.clock()
        if self.monitor.beat(now) and self.rawlog is not None:
            self.rawlog.write("beat")
        self._auto_plan(now)
        try:
            if not self.live_fn():
                return 0
        except Exception:  # noqa: BLE001
            return 0
        slot = now - (now % self.obs_every)
        off = (int(slot // self.obs_every) * 37) % int(self.obs_every)
        if slot <= self._last_obs or now - slot < off:
            return 0
        self._last_obs = slot
        day = str(pd.Timestamp(now, unit="s", tz="UTC").tz_convert("Asia/Taipei").date())
        plan = self.rawlog is not None and self.plan.get("day") == day
        with self.lock:
            targets = list(self.plan["targets"]) if plan else list(self.want)
        if not targets:
            return 0
        return self.monitor.record(now, self.get(targets).to_dict("records"), targets, basis="plan" if plan else "viewer")

    def primary_stale(self) -> bool:
        now = self.clock()
        return now < self.blocked_until or not self.last_ok or now - self.last_ok > self.stale_after

    def alt_tick(self, prefer=()) -> int:
        """v3.49.4 證交所停住（被擋或超過 stale_after 秒沒有新報價）時，依序請備援來源補「頁面正在看」的代號。
        每次只用一個來源（第一個允許且有回應的），各來源自己限流、退避。回傳補到幾檔。"""
        if not self.alts:                           # v3.49.5（RC12 Q3）：個別標的連續逾期才補，不再看全站是否停住
            return 0
        try:
            if not self.live_fn():                  # 盤後、休市不用備援（證交所 2 分鐘一次已足夠）
                return 0
        except Exception:  # noqa: BLE001
            pass
        now = self.clock()
        with self.lock:
            for c in [c for c, t in self.want.items() if now - t > WANT_TTL]:
                self.want.pop(c, None)
            ages = {}
            for c in self.want:
                cand = self._cands(c, now)
                ages[c] = min(x[0] for x in cand) if cand else float("inf")
            twse_ok = {c: self._el(self.cache[c]) <= self.stale_after if c in self.cache else False for c in self.want}
        need = [c for c, a in ages.items() if a > max(self.stale_after, self._min_age())]
        if not need and not any(not twse_ok.get(c, True) and ages.get(c, 0) >= 8.0 for c in self.served()):
            return 0
        srv = self.served()
        # 保證服務的代號：快照快滿 10 秒就先補，才守得住 20 秒規則；其餘照最舊的先補
        first = sorted((c for c in srv if c in ages and ages[c] >= 8.0), key=lambda c: -ages[c]) if any(ages.get(c, 0) >= 8.0 for c in srv) else []
        done = set(first)
        mid = [c for c in prefer if c in set(need) and c not in done]
        done |= set(mid)
        need = first + mid + sorted((c for c in need if c not in done), key=lambda c: -ages[c])
        for a in self.alts:
            if not a.allowed():
                continue
            df = a.run([c for c in need if not twse_ok.get(c, False)] or need)
            if df is None:
                continue
            t, m = self.clock(), self.mono()
            by_code = {code_of(c): c for c in need}
            n = 0
            with self.lock:
                for r in df.to_dict("records"):
                    ch = by_code.get(str(r.get("ticker", "")))
                    if ch is None:
                        continue
                    self.alt_cache[a.name][ch] = {**r, "_ts": t, "_m": m}
                    n += 1
                    if a.snapshot or a.name == "yahoo_tw":
                        self._track(ch, r, t)
            if n:
                return n
        return 0

    def _fail(self, e) -> None:
        with self.lock:
            self.n_err += 1
            self.fail_n += 1
            self.blocked_until = self.clock() + max(BACKOFF[min(self.fail_n - 1, len(BACKOFF) - 1)], getattr(e, "retry_after", None) or 0.0)
            try:
                from .feeds import classify
                kind = classify(e)
            except Exception:  # noqa: BLE001
                kind = "error"
            self.last_err = f"{kind}｜{type(e).__name__}: {str(e)[:80]}"
        if self.rawlog is not None:
            self.rawlog.write("fail", src="twse", why=self.last_err, backoff=round(self.blocked_until - self.clock(), 1))

    def _ok(self, chs, df) -> int:
        now, m = self.clock(), self.mono()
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
                r = self.trades.update(ch, r)
                self.cache[ch] = {**r, "_ts": now, "_m": m}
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
                    n += self.alt_tick()                    # v3.49.4 證交所停住時用備援來源補
                    self.observe()                          # v3.49.5 固定觀測格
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
                    if self.alts:                            # v3.49.4 證交所擋住時，第一次畫面先用備援來源補
                        self.alt_tick(prefer=missing)
                    return
                sleep(0.3)
            with self.lock:
                missing = [c for c in missing if c not in self.cache]


def status_text(h: dict, live: bool) -> tuple[str, str]:
    """(燈號, 文字)：頁首的報價狀態。"""
    if not live:
        return "green", ""
    ba, bf = h.get("best_age"), h.get("best_feed")
    if bf and bf != "twse" and ba is not None and (h.get("blocked_for", 0) > 0 or (h.get("ok_age") or 1e9) > ba):
        from .feeds import FEED_ZH                            # v3.49.4 證交所停住、改用備援來源
        why = f"證交所暫時擋住（{h['blocked_for']:.0f} 秒後重試）" if h.get("blocked_for", 0) > 0 else "證交所沒有新報價"
        lvl = "green" if ba <= 20 else "amber" if ba <= 120 else "red"
        return lvl, f"{why}，改用{FEED_ZH.get(bf, bf)}（{ba:.0f} 秒前）"
    if h.get("blocked_for", 0) > 0:
        age = h.get("ok_age")
        if age is not None and age > 120:                  # v3.49.5（RC12 Q2）：逾 120 秒不再「用舊報價」，現價留空
            return "red", f"證交所暫時擋住，{h['blocked_for']:.0f} 秒後重試；現價暫停（最後成功 {age / 60:.0f} 分鐘前）"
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
