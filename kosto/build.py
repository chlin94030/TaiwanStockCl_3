"""Incremental, resumable, time-budgeted data builder (designed for GitHub Actions 6-hour jobs).

Each download group (see store.GROUPS) keeps its own state file so the four daily groups can run
as parallel matrix jobs. Official whole-market endpoints are used first; if they are blocked for a
run, the builder falls back to FinMind per-stock requests (when a token is available).
"""
from __future__ import annotations

import threading
import time

import pandas as pd

from .sources.finmind import FinMind, QuotaExhausted
from .sources.official import DAILY_DATASETS, Http, Official, SourceError, revenue_available_date, today_tw, weekdays
from .store import GROUPS, Store

RECENT_DAYS = 4  # empty results this close to today are retried next run (data may not be published yet)


class Builder:
    def __init__(self, cfg: dict, group: str, token: str = "", budget_minutes: float = 330, log=print, end=None,
                 boards=("TWSE", "TPEX")):
        if group not in GROUPS:
            raise ValueError(f"group must be one of {list(GROUPS)}")
        self.cfg, self.group, self.log, self.boards = cfg, group, log, tuple(boards)
        self.store = Store(cfg["data"]["dir"], state_name=group)
        self.deadline = time.time() + budget_minutes * 60
        self.http = Http(cfg["data"]["pause_sec"], cfg["data"]["max_retries"], log=log)
        self.off = Official(self.http)
        self.fm = FinMind(token, cfg["data"]["finmind_hourly_quota"], log=log, stop_at=self.deadline) if token else None
        self.start = pd.Timestamp(cfg["data"]["start"])
        self.end = pd.Timestamp(end or cfg["data"].get("end") or today_tw())
        self.recent_cut = self.end - pd.Timedelta(days=RECENT_DAYS)

    def out_of_time(self) -> bool:
        return time.time() > self.deadline

    # ------------------------------------------------------------------ entry
    def run(self) -> dict:
        report = {}
        for ds in GROUPS[self.group]:
            if self.out_of_time():
                break
            t0 = time.time()
            if ds in DAILY_DATASETS:
                report[ds] = self.daily(ds)
            elif ds == "exright":
                report[ds] = self.exright()
            elif ds == "shares":
                report[ds] = self.shares()
            elif ds == "revenue":
                report[ds] = self.revenue()
            elif ds == "info":
                report[ds] = self.info()
            elif ds == "holders":
                report[ds] = self.holders()
            elif ds == "world":
                report[ds] = self.world()
            elif ds == "index":
                report[ds] = self.index()
            elif ds == "mkt":
                report[ds] = self.mkt()
            elif ds == "fin":
                report[ds] = self.fin()
            elif ds == "bs":
                report[ds] = self.fin("bs")
            elif ds == "etf_div":
                report[ds] = self.etf_div()
            elif ds == "etf":
                report[ds] = self.etf()
            self.log(f"[{ds}] {report.get(ds)}  ({time.time()-t0:.0f}s, http={self.http.calls})")
        self.store.save_state()
        return report

    # ------------------------------------------------------------------ daily whole-market
    def daily(self, ds: str) -> dict:
        providers = self.cfg["data"]["providers"][ds]
        twse_m, tpex_m = DAILY_DATASETS[ds]
        stats = {"fetched": 0, "rows": 0, "blocked": False, "fallback": None}
        if "official" in providers:
            for board, method in (("TWSE", twse_m), ("TPEX", tpex_m)):
                if board not in self.boards:
                    continue
                key = f"{ds}:{board}"
                done = self.store.done_set(key)
                all_days = [d for d in weekdays(self.start, self.end)]
                todo = [d for d in all_days if d.strftime("%Y-%m-%d") not in done]
                # newest few first so a daily update is never starved by a long backfill
                todo = todo[-3:][::-1] + todo[:-3]
                buf, marks, fails = [], [], 0
                for i, d in enumerate(todo):
                    if self.out_of_time():
                        break
                    try:
                        f = getattr(self.off, method)(d)
                        if f.empty and ds == "margin" and i == 0:
                            f = self._wait_today(ds, board, method, d)
                        fails = 0
                    except SourceError as e:
                        fails += 1
                        self.log(f"  {key} {d.date()} 失敗: {e}")
                        if fails >= 3:
                            stats["blocked"] = True
                            self._flag(key, str(e))
                            break
                        continue
                    if not f.empty and self.short(key, d, len(f)):                 # v3.55.0（RC21）家數突然少一成以上：先不收，下一次再抓；連三次都這樣才當成真的
                        continue
                    if not f.empty:
                        buf.append(f)
                        marks.append(d.strftime("%Y-%m-%d"))
                    elif d < self.recent_cut:
                        marks.append(d.strftime("%Y-%m-%d"))  # holiday
                    stats["fetched"] += 1
                    if len(buf) >= 20 or (i == len(todo) - 1):
                        stats["rows"] += self._flush(ds, buf, key, marks)
                        buf, marks = [], []
                    if stats["fetched"] % 100 == 0:
                        self.log(f"  {key}: {stats['fetched']} 日完成，最新 {d.date()}")
                stats["rows"] += self._flush(ds, buf, key, marks)
                if not stats["blocked"]:
                    self._flag(key, None)
        if (stats["blocked"] or "official" not in providers) and "finmind" in providers and self.fm:
            stats["fallback"] = self.finmind_backfill(ds)
        return stats

    def _wait_today(self, ds, board, method, d):
        """v1.9：晚上更新時若「今天」的融資融券還沒公布，每 3 分鐘重試（v3.26：原 5 分鐘），最多到台北 22:45；
        先確認今天是交易日（當天收盤行情有資料）才等，假日不浪費時間。"""
        now = pd.Timestamp.now(tz="Asia/Taipei")
        if d.date() != now.date() or now.hour < 21:                 # 21:00 前的更新不等融資，直接先出
            return pd.DataFrame()
        try:
            px = self.off.twse_price(d) if board == "TWSE" else self.off.tpex_price(d)
        except SourceError:
            return pd.DataFrame()
        if px.empty:
            return pd.DataFrame()
        f = pd.DataFrame()
        while f.empty and pd.Timestamp.now(tz="Asia/Taipei") < now.normalize() + pd.Timedelta(hours=22, minutes=45):
            self.log(f"  {ds}:{board} 今日資料尚未公布，3 分鐘後重試")
            time.sleep(180)
            try:
                f = getattr(self.off, method)(d)
            except SourceError:
                f = pd.DataFrame()
        return f

    def short(self, key: str, d, n: int, lim: float = .9, tries: int = 3) -> bool:
        """資料退化防護：和 60 天內最近一天的家數比，少一成以上就先不寫入（來源被截斷時，不能拿半份蓋掉或補進歷史）。"""
        st = self.store.state
        c = st.setdefault("rows", {}).setdefault(key, {})
        k = d.strftime("%Y-%m-%d")
        near = min((x for x in c if x != k), key=lambda x: abs((pd.Timestamp(x) - d).days), default=None)
        if near is not None and abs((pd.Timestamp(near) - d).days) <= 60 and n < lim * c[near]:
            w = st.setdefault("short", {}).setdefault(key, {})
            w[k] = int(w.get(k, 0)) + 1
            if w[k] < tries:
                self.log(f"  {key} {k} 只有 {n} 檔（{near} 有 {c[near]} 檔），先不收，第 {w[k]} 次")
                self.store.save_state()
                return True
            self.log(f"  {key} {k} 連續 {tries} 次都只有 {n} 檔，收下並標記")
        c[k] = int(n)
        if len(c) > 400:                                                             # 只留最近用得到的
            for x in sorted(c)[: len(c) - 400]:
                del c[x]
        return False

    def _flag(self, key, err):
        b = self.store.state.setdefault("blocked", {})
        if err:
            b[key] = f"{pd.Timestamp.now(tz='Asia/Taipei'):%Y-%m-%d %H:%M} {err}"[:200]
        else:
            b[key] = ""
        self.store.save_state()

    def _flush(self, ds, buf, key, marks) -> int:
        n = 0
        if buf:
            n = sum(len(x) for x in buf)
            self.store.append(ds, pd.concat(buf, ignore_index=True))
        if marks:
            self.store.mark_done(key, marks)
            self.store.save_state()
        return n

    # ------------------------------------------------------------------ yearly ex-rights reference prices
    def exright(self) -> dict:
        stats = {"years": 0, "rows": 0}
        if "official" not in self.cfg["data"]["providers"]["exright"]:
            return self._fm_or_skip("exright")
        done = self.store.done_set("exright")
        for year in range(self.start.year, self.end.year + 1):
            if self.out_of_time():
                break
            if str(year) in done and year < self.end.year:
                continue
            s, e = pd.Timestamp(year, 1, 1), min(pd.Timestamp(year, 12, 31), self.end)
            try:
                f = pd.concat([self.off.twse_exright(s, e), self.off.tpex_exright(s, e)], ignore_index=True)
            except SourceError as err:
                self.log(f"  exright {year} 失敗: {err}")
                self._flag("exright", str(err))
                return dict(stats, fallback=self._fm_or_skip("exright"))
            self.store.append("exright", f)
            stats["rows"] += len(f)
            stats["years"] += 1
            if year < self.end.year:
                self.store.mark_done("exright", [str(year)])
        return stats

    # ------------------------------------------------------------------ shares (TWSE MI_QFIIS monthly; TPEx has shares in quotes)
    def shares(self) -> dict:
        stats = {"months": 0, "rows": 0}
        if "official" not in self.cfg["data"]["providers"]["shares"]:
            return self._fm_or_skip("shares")
        done = self.store.done_set("shares:TWSE")
        months = pd.period_range(self.start, self.end, freq="M")
        for m in months:
            if self.out_of_time():
                break
            key = str(m)
            if key in done and m < months[-1]:
                continue
            for d in pd.bdate_range(m.start_time, min(m.end_time, self.end))[:6]:
                try:
                    f = self.off.twse_shares(d)
                except SourceError as err:
                    self.log(f"  shares {d.date()} 失敗: {err}")
                    self._flag("shares:TWSE", str(err))
                    return dict(stats, fallback=self._fm_or_skip("shares"))
                if not f.empty:
                    self.store.append("shares", f)
                    stats["rows"] += len(f)
                    stats["months"] += 1
                    if m < months[-1]:
                        self.store.mark_done("shares:TWSE", [key])
                    break
        return stats

    # ------------------------------------------------------------------ monthly revenue (MOPS)
    def revenue(self) -> dict:
        stats = {"months": 0, "rows": 0}
        if "official" not in self.cfg["data"]["providers"]["revenue"]:
            return self._fm_or_skip("revenue")
        done = self.store.done_set("revenue")
        start = (self.start - pd.DateOffset(months=14)).to_period("M")  # YoY needs 12 months before start
        months = [m for m in pd.period_range(start, self.end, freq="M")
                  if revenue_available_date(m.year * 100 + m.month) <= self.end + pd.Timedelta(days=25)]
        for m in months:
            if self.out_of_time():
                break
            key = str(m)
            recent = revenue_available_date(m.year * 100 + m.month) > self.end - pd.Timedelta(days=40)
            if key in done and not recent:
                continue
            try:
                f = self.off.revenue(m.year, m.month)
            except SourceError as err:
                self.log(f"  revenue {key} 失敗: {err}")
                self._flag("revenue", str(err))
                return dict(stats, fallback=self._fm_or_skip("revenue"))
            if not f.empty:
                self.store.append("revenue", f)
                stats["rows"] += len(f)
                stats["months"] += 1
                if not recent:
                    self.store.mark_done("revenue", [key])
        return stats

    # ------------------------------------------------------------------ stock list / sector
    def info(self) -> dict:
        try:
            fm = self.fm or FinMind("", log=self.log)
            f = fm.info()
        except Exception as e:  # noqa: BLE001 - info is optional
            self.log(f"  info 失敗（不影響回測，只少了產業別）: {e}")
            return {"rows": 0}
        self.store.append("info", f)
        return {"rows": len(f)}

    # ------------------------------------------------------------------ TDCC weekly big-holder snapshot (選用)
    def holders(self) -> dict:
        """集保股權分散表只提供「最新一週」→ 每次執行抓一次、逐週累積歷史（抓不到不影響研究）。"""
        try:
            f = self.off.tdcc_holders()
        except Exception as e:  # noqa: BLE001 - optional dataset
            self.log(f"  holders 失敗（不影響研究，只少了大戶持股）: {e}")
            return {"rows": 0}
        self.store.append("holders", f)
        return {"rows": len(f), "date": str(f["date"].max().date()) if len(f) else None}

    # ------------------------------------------------------------------ v1.7 國際市場（美股/日韓/匯率）日收盤
    def world(self) -> dict:
        """Yahoo Finance 日收盤，增量更新（重抓最近 20 天以補修正值）；抓不到不影響研究，只是國際因子與擇時暫停。"""
        from .sources import world as W
        old = self.store.read("world")
        last = old.groupby("ticker")["date"].max() if not old.empty else pd.Series(dtype="datetime64[ns]")
        keys = list(W.CORE) + [k for k in W.PEER_KEYS + W.RATE_KEYS + W.ETF_KEYS if k not in W.CORE]
        fresh = [k for k in keys if k in last.index]                     # 已有歷史：只補最近 20 天
        new = [k for k in keys if k not in last.index]                    # v2.1 新加入的國際同業：補完整歷史
        parts = []
        try:
            if fresh:
                st0 = pd.Timestamp(last.reindex(fresh).min()) - pd.Timedelta(days=20)
                parts.append(W.fetch(fresh, start=st0, end=self.end + pd.Timedelta(days=2), log=self.log))
            if new:
                parts.append(W.fetch(new, start=self.start - pd.Timedelta(days=90), end=self.end + pd.Timedelta(days=2), log=self.log))
        except Exception as e:  # noqa: BLE001 - optional dataset
            self.log(f"  world 失敗（不影響研究，只少了國際連動因子）: {e}")
            return {"rows": 0}
        f = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame()
        if f.empty:
            return {"rows": 0}
        self.store.append("world", f)
        return {"rows": len(f), "symbols": int(f["ticker"].nunique()) if len(f) else 0,
                "last": str(f["date"].max().date()) if len(f) else None}

    # ------------------------------------------------------------------ v1.9 加權指數日 K（每月一次請求）
    def index(self) -> dict:
        stats = {"months": 0, "rows": 0}
        done = self.store.done_set("index")
        st0 = max(pd.Timestamp(self.start), pd.Timestamp(self.end) - pd.DateOffset(months=30))   # App 只畫近兩年（q_days 500 日）
        months = pd.period_range(st0, self.end, freq="M")
        todo = [m for m in months if str(m) not in done or m >= months[-2]]
        todo = todo[-2:][::-1] + todo[:-2]                      # 先抓最新兩個月，再補歷史
        for m in todo:
            if self.out_of_time():
                break
            try:
                f = self.off.twse_index_month(m.start_time)
            except SourceError as e:
                self.log(f"  index {m} 失敗（不影響研究，只少了大盤 K 線）: {e}")
                break
            if not f.empty:
                self.store.append("index", f)
                stats["rows"] += len(f)
                stats["months"] += 1
                if m < months[-2]:
                    self.store.mark_done("index", [str(m)])
                    self.store.save_state()
        return stats

    # ------------------------------------------------------------------ v2.0 上市官方大盤合計（三大法人＋融資金額）
    def mkt(self) -> dict:
        """每日 2 個小請求；最新日優先，歷史回補每次最多 data.mkt_minutes 分鐘（預設 10 分鐘，約 110 天）。"""
        stats = {"days": 0, "rows": 0}
        cap = time.time() + float(self.cfg["data"].get("mkt_minutes", 10)) * 60
        st0 = max(self.start, self.end - pd.DateOffset(months=int(self.cfg["data"].get("mkt_months", 26))))
        done = self.store.done_set("mkt")
        todo = [d for d in weekdays(st0, self.end) if d.strftime("%Y-%m-%d") not in done][::-1]
        buf, marks = [], []
        for d in todo:
            if self.out_of_time() or time.time() > cap:
                break
            try:
                f = self.off.twse_mkt(d)
            except SourceError as e:
                self.log(f"  mkt {d.date()} 失敗（不影響研究）: {e}")
                break
            complete = (not f.empty and all(c in f for c in ("foreign", "margin_amt"))
                        and bool(f[["foreign", "margin_amt"]].notna().all(axis=None)))
            if not f.empty:
                buf.append(f)
            if complete or (f.empty and d < self.recent_cut):     # 當天融資還沒公布 → 不標記完成，下次再抓
                marks.append(d.strftime("%Y-%m-%d"))
            stats["days"] += 1
        stats["rows"] = self._flush("mkt", buf, "mkt", marks)
        return stats

    # ------------------------------------------------------------------ v2.1 每季財報（MOPS 綜合損益表彙總）
    def fin(self, ds: str = "fin") -> dict:
        """ds＝fin 綜合損益、bs 資產負債與現金流量（v3.54.0；排在最後，失敗不影響別的資料）。近 3 年每季（長歷史 fin_years 可以更長）；申報期限（Q1 5/15、Q2 8/14、Q3 11/14、Q4 隔年 3/31）過後 20 天就不再重抓。"""
        stats = {"quarters": 0, "rows": 0}
        done = self.store.done_set(ds)
        end = pd.Timestamp(self.end)
        quarters = []
        for y in range(end.year - int(self.cfg["data"].get("fin_years", 3)), end.year + 1):
            for q in (1, 2, 3, 4):
                qend = pd.Timestamp(y, 3 * q, 1) + pd.offsets.MonthEnd(0)
                if end < qend + pd.Timedelta(days=25):            # 季底後 25 天才可能有人申報
                    continue
                dl = {1: pd.Timestamp(y, 5, 15), 2: pd.Timestamp(y, 8, 14), 3: pd.Timestamp(y, 11, 14), 4: pd.Timestamp(y + 1, 3, 31)}[q]
                quarters.append((y, q, dl))
        todo = [(y, q, dl) for y, q, dl in quarters if f"{y}Q{q}" not in done][::-1]     # 最新季優先
        for y, q, dl in todo[: int(self.cfg["data"].get("fin_max_quarters", 6))]:
            if self.out_of_time():
                break
            try:
                f = self.off.income(y, q) if ds == "fin" else self.off.balance(y, q)
            except Exception as e:                                # 財報只用於顯示 → 任何錯誤都不可中斷其他資料
                self.log(f"  {ds} {y}Q{q} 失敗（不影響研究，只少了財報比較）: {str(e)[:120]}")
                break
            if f.empty:
                self.log(f"  {ds} {y}Q{q}：公開資訊觀測站沒有回傳資料（可能尚未公布或網頁格式改變）")
            else:
                had = self.store.state.setdefault("rows", {}).setdefault(ds, {})
                if len(f) < .9 * int(had.get(f"{y}Q{q}", 0)):                               # v3.55.0 這一季以前收過更多家：這次是半份，不覆蓋
                    self.log(f"  {ds} {y}Q{q} 只回傳 {len(f)} 家，之前有 {had[f'{y}Q{q}']} 家；保留原來的")
                    self._flag(f"{ds}:{y}Q{q}", f"只回傳 {len(f)} 家，保留之前的 {had[f'{y}Q{q}']} 家")
                    continue
                had[f"{y}Q{q}"] = len(f)
                self.store.append(ds, f)
                self.store.save_state()
                stats["rows"] += len(f)
            stats["quarters"] += 1
            if end > dl + pd.Timedelta(days=20) and not f.empty:
                self.store.mark_done(ds, [f"{y}Q{q}"])
                self.store.save_state()
        return stats

    # ------------------------------------------------------------------ v2.0 ETF 行情與配息
    def etf_div(self) -> dict:
        stats = {"years": 0, "rows": 0}
        years = int(self.cfg["data"].get("etf_years", 6))
        done = self.store.done_set("etf_div")
        for year in range(max(self.start.year, self.end.year - years), self.end.year + 1):
            if self.out_of_time():
                break
            if str(year) in done and year < self.end.year:
                continue
            s, e = pd.Timestamp(year, 1, 1), min(pd.Timestamp(year, 12, 31), self.end)
            try:
                f = pd.concat([self.off.twse_exright_etf(s, e), self.off.tpex_exright_etf(s, e)], ignore_index=True)
            except SourceError as err:
                self.log(f"  etf_div {year} 失敗（不影響研究）: {err}")
                break
            if not f.empty:
                self.store.append("etf_div", f)
                stats["rows"] += len(f)
            stats["years"] += 1
            if year < self.end.year:
                self.store.mark_done("etf_div", [str(year)])
                self.store.save_state()
        return stats

    def etf(self) -> dict:
        """上市＋上櫃 ETF 日行情；兩個市場交錯、最新日優先，歷史回補每次最多 data.etf_minutes 分鐘（預設 25 分鐘），約 4 個晚上補滿。"""
        stats = {"days": 0, "rows": 0}
        cap = time.time() + float(self.cfg["data"].get("etf_minutes", 25)) * 60
        st0 = max(self.start, self.end - pd.DateOffset(years=int(self.cfg["data"].get("etf_years", 6))))
        tp0 = self.end - pd.DateOffset(years=3)                       # 上櫃 ETF 多為債券型，只補近 3 年
        todo = {}
        for board in ("TWSE", "TPEX"):
            done = self.store.done_set(f"etf:{board}")
            todo[board] = [d for d in weekdays(st0 if board == "TWSE" else tp0, self.end) if d.strftime("%Y-%m-%d") not in done][::-1]
        queue = []
        for k in range(max(len(v) for v in todo.values()) if todo else 0):
            for board in ("TWSE", "TPEX"):
                if k < len(todo[board]):
                    queue.append((board, todo[board][k]))
        buf = {"TWSE": [], "TPEX": []}
        marks = {"TWSE": [], "TPEX": []}
        failed = set()
        for board, d in queue:
            if self.out_of_time() or time.time() > cap or len(failed) == 2:
                break
            if board in failed:
                continue
            try:
                f = self.off.twse_etf(d) if board == "TWSE" else self.off.tpex_etf(d)
            except SourceError as e:
                self.log(f"  etf {board} {d.date()} 失敗（不影響研究）: {e}")
                failed.add(board)
                continue
            if not f.empty:
                buf[board].append(f)
                marks[board].append(d.strftime("%Y-%m-%d"))
            elif d < self.recent_cut:
                marks[board].append(d.strftime("%Y-%m-%d"))
            stats["days"] += 1
            if len(buf[board]) >= 40:
                stats["rows"] += self._flush("etf", buf[board], f"etf:{board}", marks[board])
                buf[board], marks[board] = [], []
        for board in ("TWSE", "TPEX"):
            stats["rows"] += self._flush("etf", buf[board], f"etf:{board}", marks[board])
        return stats

    # ------------------------------------------------------------------ FinMind per-stock fallback
    def _fm_or_skip(self, ds):
        if "finmind" in self.cfg["data"]["providers"].get(ds, []) and self.fm:
            return self.finmind_backfill(ds)
        return "skipped(no finmind token)"

    def _tickers(self) -> list[str]:
        info = self.store.read("info")
        if not info.empty:
            return sorted(info["ticker"].astype(str).unique())
        try:
            info = self.fm.info()
            self.store.append("info", info)
            return sorted(info["ticker"].unique())
        except Exception:  # noqa: BLE001
            return []

    def finmind_backfill(self, ds: str) -> dict:
        tickers = self._tickers()
        state = self.store.state.setdefault("finmind", {}).setdefault(ds, {})
        stats = {"tickers": 0, "rows": 0, "remaining": None}
        buf = []
        method = getattr(self.fm, ds)
        try:
            for i, t in enumerate(tickers):
                if self.out_of_time():
                    break
                last = state.get(t)
                s = (pd.Timestamp(last) + pd.Timedelta(days=1)) if last else self.start
                if ds == "revenue" and not last:
                    s = self.start - pd.DateOffset(months=14)
                if s > self.end:
                    continue
                f = method(t, s, self.end)
                if not f.empty:
                    buf.append(f)
                state[t] = str(self.end.date())
                stats["tickers"] += 1
                if len(buf) >= 50:
                    stats["rows"] += self._fm_flush(ds, buf)
                    buf = []
        except QuotaExhausted as e:
            self.log(f"  {e}")
        stats["rows"] += self._fm_flush(ds, buf)
        stats["remaining"] = sum(1 for t in tickers if state.get(t) != str(self.end.date()))
        return stats

    def _fm_flush(self, ds, buf) -> int:
        if not buf:
            return 0
        f = pd.concat(buf, ignore_index=True)
        self.store.append(ds, f)
        self.store.save_state()
        return len(f)


def build(cfg, group, token="", budget_minutes=330, log=print, end=None) -> dict:
    return Builder(cfg, group, token, budget_minutes, log, end).run()


# ====================================================================== progress (for the app & workflow)
def progress(cfg: dict, end=None) -> dict:
    """How complete is the database? Used to auto-continue the first build and to show a progress bar."""
    start = pd.Timestamp(cfg["data"]["start"])
    end = pd.Timestamp(end or cfg["data"].get("end") or today_tw())
    cut = end - pd.Timedelta(days=RECENT_DAYS)
    need_days = {d.strftime("%Y-%m-%d") for d in weekdays(start, cut)}
    out = {"groups": {}, "blocked": {}, "checked_at": str(pd.Timestamp.now(tz="Asia/Taipei").floor("s"))}
    info_n = None
    try:
        info = Store(cfg["data"]["dir"], "misc").read("info")
        info_n = len(info) if not info.empty else None
    except Exception:  # noqa: BLE001
        pass
    for g, dss in GROUPS.items():
        st = Store(cfg["data"]["dir"], state_name=g).state
        done = st.get("done", {})
        fmst = st.get("finmind", {})
        parts = []
        for ds in dss:
            if ds in DAILY_DATASETS:
                off = [len(need_days & set(done.get(f"{ds}:{b}", []))) / max(len(need_days), 1) for b in ("TWSE", "TPEX")]
                pct = sum(off) / 2
                if ds in fmst and info_n:
                    fm = sum(1 for v in fmst[ds].values() if pd.Timestamp(v) >= cut) / info_n
                    pct = max(pct, fm)
                parts.append(pct)
            elif ds == "exright":
                yrs = {str(y) for y in range(start.year, end.year)}
                parts.append(len(yrs & set(done.get("exright", []))) / max(len(yrs), 1) if yrs else 1.0)
            elif ds == "shares":
                ms = {str(m) for m in pd.period_range(start, end, freq="M")[:-1]}
                parts.append(len(ms & set(done.get("shares:TWSE", []))) / len(ms) if ms else 1.0)
            elif ds == "revenue":
                ms = {str(m) for m in pd.period_range(start - pd.DateOffset(months=14), end, freq="M")
                      if revenue_available_date(m.year * 100 + m.month) <= end - pd.Timedelta(days=40)}
                got = set(done.get("revenue", []))
                pct = len(ms & got) / len(ms) if ms else 1.0
                if "revenue" in fmst and info_n:
                    pct = max(pct, len(fmst["revenue"]) / info_n)
                parts.append(pct)
        pct = sum(parts) / len(parts) if parts else 0.0
        out["groups"][g] = round(min(pct, 1.0), 4)
        for k, v in st.get("blocked", {}).items():
            if v:
                out["blocked"][k] = v
    out["percent"] = round(sum(out["groups"].values()) / len(out["groups"]), 4)
    out["complete"] = all(v >= 0.995 for v in out["groups"].values())
    return out


def auto_build(cfg: dict, token: str = "", budget_minutes: float = 600, log=print) -> dict:
    """Local one-machine build: TWSE and TPEx run in two parallel threads (different websites,
    each still politely paced), then the small monthly/yearly tables. Safe to stop and rerun."""
    errors = []

    def board_worker(board):
        for ds in DAILY_DATASETS:
            try:
                Builder(cfg, ds, token, budget_minutes, log=lambda m, b=board: log(f"[{b}] {m}"), boards=(board,)).run()
            except Exception as e:  # noqa: BLE001
                errors.append(f"{board} {ds}: {e}")
                log(f"[{board}] {ds} 錯誤：{e}")

    th = [threading.Thread(target=board_worker, args=(b,), daemon=True) for b in ("TWSE", "TPEX")]
    for t in th:
        t.start()
    for t in th:
        t.join()
    try:
        Builder(cfg, "misc", token, budget_minutes, log=log).run()
    except Exception as e:  # noqa: BLE001
        errors.append(f"misc: {e}")
    p = progress(cfg)
    p["errors"] = errors
    return p
