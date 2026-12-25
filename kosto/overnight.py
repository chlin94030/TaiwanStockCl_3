"""v3.26 美股夜盤（Nasdaq 23 小時交易）：台股盤中就看得到美股個股的成交價。

事實（2026-12）：Nasdaq／NYSE Arca 夜盤 21:00～03:55（美東；03:55～04:00 暫停後接盤前）＝台北冬令 10:00～16:55（夏令 09:00～15:55），
2026-12-07（台北週一）起；美國時間 21:00～24:00 的成交算隔天的交易日；只收限價單、價格區間＝參考價 ±20%（至少 ±3 美元）；
主要限制：成交量薄、價差大、多半只能下限價單；ETF 夜盤沒有盤中淨值參考（iNAV）、申購買回只在正規時段 → 價格容易偏離。
所以本版「只顯示、只紀錄」：
* App：輝達、台積電 ADR、超微、博通、美光的夜盤價（相對前一個美股正規收盤），台積電 ADR 相對 2330 的即時溢價。
* 每日研究：把當天台股時段（台北 09:00～13:30）的夜盤漲跌記下來（overnight_log），滿 120 個交易日後，
  依 docs/v3.26_protocol.md 預先寫好的方法檢驗「夜盤漲跌 → 台股電子股當天尾盤、隔天開盤」有沒有穩定關係；之前不進模型。
資料：Yahoo Finance chart API（includePrePost＝true）；Yahoo 若沒有提供夜盤成交，就顯示「沒有夜盤資料」，改看那斯達克期貨。
"""
from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

from .intraday import UA, YAHOO, _f

START = "2026-12-07"
SYMS = [("NVDA", "輝達"), ("TSM", "台積電 ADR"), ("AMD", "超微"), ("AVGO", "博通"), ("MU", "美光"),
        ("SOXX", "費半 ETF"), ("QQQ", "那斯達克 100 ETF"), ("SMCI", "美超微"), ("DELL", "戴爾"), ("VRT", "Vertiv"),
        ("ANET", "Arista"), ("AAPL", "蘋果")]            # v3.31 加上費半／那指 ETF（指數本身沒有夜盤）與 AI 伺服器、蘋果供應鏈
ET, TPE = ZoneInfo("America/New_York"), ZoneInfo("Asia/Taipei")
TW_CUT = (13, 30)                     # 台股收盤
BAR_MIN = 5                           # 5 分鐘 K 的時間戳是「開始時間」：13:30 那根要到 13:35 才走完，不能算進 13:30 以前
KEEP = 500


def session(day) -> tuple[pd.Timestamp, pd.Timestamp]:
    """台北日期 day 當天重疊的夜盤（前一個美東日 21:00 → 當天 04:00），回傳台北時間（不帶時區）。"""
    d = pd.Timestamp(day).date()
    a = dt.datetime.combine(d - dt.timedelta(days=1), dt.time(21, 0), ET).astimezone(TPE).replace(tzinfo=None)
    b = dt.datetime.combine(d, dt.time(4, 0), ET).astimezone(TPE).replace(tzinfo=None)
    return pd.Timestamp(a), pd.Timestamp(b)


def active(now: pd.Timestamp | None = None) -> bool:
    """現在是不是美股夜盤時段（台北週一～週五、START 之後）。v3.49.8：隔天美股休市就沒有夜盤（感恩節、聖誕節…用交易行事曆判斷；行事曆沒有涵蓋的年份只看星期）。"""
    from .quotes import now_tw
    now = pd.Timestamp(now) if now is not None else now_tw()
    now = now.tz_convert("Asia/Taipei").tz_localize(None) if now.tzinfo else now
    if now.normalize() < pd.Timestamp(START) or now.weekday() >= 5:
        return False
    if not us_open(now):
        return False
    a, b = session(now.normalize())
    return bool(a <= now < b)


def us_open(day) -> bool:
    """這個台北日期的夜盤屬於哪一個美股交易日：同一天。美股那天休市 → 沒有夜盤。"""
    from . import sessions as SS
    d = pd.Timestamp(day).date()
    return SS.trading("US", d) if d.year in SS.CLOSED["US"] else d.weekday() < 5


def parse_ext(payload: dict) -> dict | None:
    """Yahoo chart（含盤前盤後）→ {"t": 台北時間, "c": 收盤, "v": 量, "regular": [(起, 迄)], "meta": meta}。"""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        return None
    m = res[0] or {}
    meta = m.get("meta") or {}
    ts = m.get("timestamp") or []
    q = (((m.get("indicators") or {}).get("quote") or [{}])[0]) or {}
    n = len(ts)
    cl = (list(q.get("close") or []) + [None] * n)[:n]
    vo = (list(q.get("volume") or []) + [None] * n)[:n]
    rows = [(int(t), _f(c), _f(v)) for t, c, v in zip(ts, cl, vo) if np.isfinite(_f(c))]
    if not rows:
        return None
    tloc = pd.to_datetime([r[0] for r in rows], unit="s", utc=True).tz_convert("Asia/Taipei").tz_localize(None)
    reg = []
    tp = meta.get("tradingPeriods")
    if isinstance(tp, dict):
        tp = tp.get("regular") or []
    for g in tp or []:
        for p in (g if isinstance(g, list) else [g]):
            if isinstance(p, dict) and "start" in p and "end" in p:
                reg.append((int(p["start"]), int(p["end"])))
    return {"t": tloc, "ts": np.array([r[0] for r in rows]), "c": np.array([r[1] for r in rows]), "v": np.array([r[2] for r in rows]),
            "regular": sorted(set(reg)), "meta": meta}


def fetch_ext(sym: str, timeout: float = 6, session_=None, rng: str = "5d") -> dict | None:
    from . import netsafe as NS                       # v3.35：重試＋主機切換
    return parse_ext(NS.yahoo_chart(sym, {"range": rng, "interval": "5m", "includePrePost": "true"}, timeout=timeout, session=session_))


def stats(d: dict | None, day, now: pd.Timestamp | None = None) -> dict:
    """台北日期 day 的夜盤：基準＝夜盤開始前最後一筆正規時段成交（前一個美股收盤）；
    ret＝目前（或夜盤結束）最後一筆 ÷ 基準 − 1；ret_1330＝台股收盤 13:30 以前最後一筆；n＝夜盤時段內的 5 分鐘 K 數。"""
    out = {"day": str(pd.Timestamp(day).date()), "n": 0, "ret": np.nan, "ret_1330": np.nan, "price": np.nan, "base": np.nan, "time": None,
           "prev_ret": np.nan, "spark": [], "ext_ret": np.nan, "ext_time": None}
    if not d or not len(d["c"]):
        return out
    a, b = session(day)
    if now is not None:
        b = min(b, pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now))
    t, c, ts = d["t"], d["c"], d["ts"]
    in_reg = np.zeros(len(ts), bool)
    for s_, e_ in d["regular"]:
        in_reg |= (ts >= s_) & (ts < e_ + 60)
    before = np.where((t < a) & in_reg)[0] if in_reg.any() else np.where(t < a)[0]
    base = float(c[before[-1]]) if len(before) else _f(d["meta"].get("previousClose"))
    if in_reg.any():                                   # v3.31 前一個正規時段的漲跌（最後一個正規收盤 ÷ 再前一個正規收盤）
        rb = np.where((t < a) & in_reg)[0]
        if len(rb):
            et = pd.to_datetime(ts[rb], unit="s", utc=True).tz_convert("America/New_York").date
            cl = pd.Series(c[rb], index=range(len(rb))).groupby(np.asarray(et)).last()
            if len(cl) >= 2 and cl.iloc[-2] > 0:
                out["prev_ret"] = float(cl.iloc[-1] / cl.iloc[-2] - 1)
    w = np.where((t >= a) & (t <= b))[0]
    out["base"] = base
    if len(before) and np.isfinite(base) and base > 0:                # v3.31 正規收盤之後到現在（盤後＋夜盤）的最新價
        aft = np.where((t > t[before[-1]]) & (t <= b) & ~in_reg)[0] if in_reg.any() else np.where((t > t[before[-1]]) & (t <= b))[0]
        if len(aft):
            out["ext_ret"], out["ext_time"] = float(c[aft[-1]] / base - 1), str(t[aft[-1]])[:16]
    if not len(w) or not np.isfinite(base) or base <= 0:
        return out
    cut = pd.Timestamp.combine(pd.Timestamp(day).date(), dt.time(*TW_CUT))
    w13 = w[t[w] + pd.Timedelta(minutes=BAR_MIN) <= cut]      # v3.49.8 只收 13:30 以前已經走完的 5 分鐘 K
    step = max(1, len(w) // 60)
    out.update({"n": int(len(w)), "price": float(c[w[-1]]), "ret": float(c[w[-1]] / base - 1), "time": str(t[w[-1]])[:16],
                "spark": [float(x) for x in c[w][::step]] + ([float(c[w[-1]])] if (len(w) - 1) % step else []),
                "ret_1330": float(c[w13[-1]] / base - 1) if len(w13) else np.nan})
    return out


def live(day=None, fetch=None, now=None) -> list[dict]:
    """App 用：各檔今天的夜盤統計。fetch(sym) 可替換（測試）。"""
    from .quotes import now_tw
    now = pd.Timestamp(now) if now is not None else now_tw().tz_localize(None)
    now = now.tz_convert("Asia/Taipei").tz_localize(None) if now.tzinfo else now
    day = pd.Timestamp(day or now.date())
    sess = requests.Session()

    def one(sym):
        try:
            return fetch(sym) if fetch else fetch_ext(sym, session_=sess)
        except Exception:  # noqa: BLE001
            return None
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=6) as ex:                   # v3.31 12 檔並行抓（約 1 秒）
        got = list(ex.map(one, [s for s, _ in SYMS]))
    return [{"sym": sym, "name": nm, **stats(d, day, now)} for (sym, nm), d in zip(SYMS, got)]


def adr_premium(adr_usd: float, fx: float, tw_px: float, ratio: float = 5.0) -> float:
    """台積電 ADR 溢價：ADR（美元）× 匯率 ÷ 5 股 ÷ 2330 股價 − 1。"""
    try:
        v = float(adr_usd) * float(fx) / ratio / float(tw_px) - 1
    except (TypeError, ValueError, ZeroDivisionError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def update_log(prev: list | None, B, fetch=None) -> list:
    """每日研究：記下研究資料最新交易日（台北）的夜盤統計（只紀錄；START 之前不記）。
    v3.49.8：重跑時抓不到（n＝0）或抓得比較少，保留先前已經存到的那一筆，不用空值蓋掉；美股休市的日子標 closed。"""
    log = list(prev or [])
    day = pd.Timestamp(B.days[-1]).normalize()
    if day < pd.Timestamp(START):
        return log
    rows = live(day, fetch=fetch, now=pd.Timestamp.combine(day.date(), dt.time(23, 59)))
    rec = {"date": str(day.date()), **{r["sym"]: {k: r[k] for k in ("n", "ret", "ret_1330")} for r in rows}, **({} if us_open(day) else {"closed": True})}
    old = next((x for x in log if isinstance(x, dict) and x.get("date") == rec["date"]), None)
    for sym, v in (old or {}).items():
        if isinstance(v, dict) and int(v.get("n") or 0) > int((rec.get(sym) or {}).get("n") or 0):
            rec[sym] = v
    log = [x for x in log if x.get("date") != rec["date"]] + [rec]
    return log[-KEEP:]


def log_frame(log: list | None) -> pd.DataFrame:
    rows = []
    for x in log or []:
        r = {"date": x.get("date")}
        for sym, _ in SYMS:
            v = x.get(sym) or {}
            r[sym] = v.get("ret_1330", np.nan) if v.get("n") else np.nan
        rows.append(r)
    return pd.DataFrame(rows)
