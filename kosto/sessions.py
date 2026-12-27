"""Trading dates for decisions. Times are in venue time, never browser time.
See TWSE holidaySchedule (ROC 115/116), NYSE Hours & Calendars. Unknown year blocks decisions.
"""
import json
from datetime import timedelta
from pathlib import Path
from zoneinfo import ZoneInfo
import pandas as pd

TZ = {"TW": "Asia/Taipei", "US": "America/New_York"}
CLOSED = {
    "TW": {
        2026: "0101 0212 0213 0216 0217 0218 0219 0220 0227 0403 0406 0501 0619 0925 0928 1009 1026 1225",
        2027: "0101 0202 0203 0204 0205 0208 0209 0210 0301 0405 0406 0430 0609 0915 0928 1011 1025 1224 1231"},
    "US": {
        2026: "0101 0119 0216 0403 0525 0619 0703 0907 1126 1225",
        2027: "0101 0118 0215 0326 0531 0618 0705 0906 1125 1224",
        2028: "0117 0221 0414 0529 0619 0704 0904 1123 1225"},
}
EARLY = {"2026-11-27","2026-12-24","2027-11-26","2028-07-03","2028-11-24"}
SETTLEMENT = {"2026-02-12","2026-02-13","2027-02-02","2027-02-03"}

def _temporary():
    """3.47 P0-03 臨時休市（交易所臨時公告，例如颱風）：config/daily/closures.json。"""
    try:
        raw = json.loads((Path(__file__).resolve().parents[1] / "config/daily/closures.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raw = {}
    return {m: {str(k): str(v) for k, v in (raw.get(m) or {}).items()} for m in TZ}

TEMPORARY = _temporary()

def local(m, now=None):
    z = ZoneInfo(TZ[m])
    t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=z)
    return t.tz_convert(z) if t.tzinfo else t.tz_localize(z)

def trading(m, d, strict=True):
    if d.strftime("%Y-%m-%d") in TEMPORARY.get(m, {}):
        return False
    holidays = CLOSED[m].get(d.year)
    if holidays is None:
        return False if strict else d.weekday() < 5
    return d.weekday() < 5 and d.strftime("%m%d") not in holidays.split()

def is_open(day, m="TW") -> bool:
    """v3.50.0 這一天有沒有開盤：週末、國定假日、臨時休市都算沒有；行事曆還沒有的年份退回「週一到週五」。畫面與新鮮度判斷一律用這個，不要自己數平日。"""
    return trading(m, pd.Timestamp(day).date(), strict=False)


def calendar_state(m="TW", now=None, warn_days: int = 120) -> dict:
    """v3.51.0（第二份審查 NEW-P2-06）行事曆還能用多久。超過最後一年，is_open() 會退回「週一到週五」，國定假日會被當成交易日 → 到期前就要提醒。
    level：ok｜soon（剩不到 warn_days 天）｜out（今年的行事曆已經沒有）。"""
    d = local(m, now).date()
    last = max(CLOSED[m])
    left = (pd.Timestamp(f"{last}-12-31").date() - d).days
    lv = "out" if d.year > last else "soon" if left < warn_days else "ok"
    zh = {"TW": "台股", "US": "美股"}[m]
    return {"market": m, "last": last, "left": left, "level": lv,
            "text": f"{zh}行事曆到 {last} 年底" + ("" if lv == "ok" else f"，剩 {left} 天；{last + 1} 年的休市日公布後要更新" if lv == "soon" else f"，{d.year} 年的休市日還沒有，國定假日可能被當成交易日")}


def last_open(day, m="TW") -> pd.Timestamp:
    """day 當天有開盤就是當天，否則往前找最近一個開盤日。"""
    d = pd.Timestamp(day)
    d = pd.Timestamp(d.date())
    while not is_open(d, m):
        d -= pd.Timedelta(days=1)
    return d


def next_open(day, m="TW") -> pd.Timestamp:
    """day 之後（不含當天）的第一個開盤日。"""
    d = pd.Timestamp(pd.Timestamp(day).date()) + pd.Timedelta(days=1)
    while not is_open(d, m):
        d += pd.Timedelta(days=1)
    return d


def opens_between(a, b, m="TW") -> int:
    """a 之後（不含）到 b（含）有幾個開盤日。"""
    a, b = pd.Timestamp(pd.Timestamp(a).date()), pd.Timestamp(pd.Timestamp(b).date())
    return sum(is_open(d, m) for d in pd.date_range(a + pd.Timedelta(days=1), b)) if b > a else 0


def settling(m, d):
    """是否為交割日。台股：交易日＋「只交割、不交易」日；颱風等臨時停市不交割、順延。"""
    if d.strftime("%Y-%m-%d") in TEMPORARY.get(m, {}):
        return False
    return trading(m, d) or (m == "TW" and str(d) in SETTLEMENT)


def settle_date(day, n=2, m="TW"):
    """T＋n 交割日（YYYY-MM-DD）。交易曆沒有的年份直接拒絕，不猜。"""
    d = pd.Timestamp(day).date()
    k = 0
    while k < n:
        d += timedelta(days=1)
        if CLOSED[m].get(d.year) is None:
            raise ValueError(f"缺 {d.year} 年交易曆，無法推算交割日")
        k += settling(m, d)
    return str(d)


def hours(m, day):
    if m == "TW":
        return 540, 810
    return 570, 780 if str(day)[:10] in EARLY else 960

def clock(m, now=None):
    t = local(m, now)
    d = t.date()
    start, end = hours(m,d)
    mm = t.hour * 60 + t.minute
    phase = ("缺交易曆" if d.year not in CLOSED[m] else "僅交割" if m=="TW" and str(d) in SETTLEMENT
             else "休市" if not trading(m, d) else "盤前" if mm<start else "盤中" if mm<end else "盤後")
    expected = d if trading(m,d) and mm>=end else d-timedelta(days=1)
    for _ in range(20):
        if trading(m,expected):
            break
        if expected.year not in CLOSED[m]:
            expected = None
            break
        expected -= timedelta(days=1)
    else:
        expected = None
    if d.year not in CLOSED[m]:
        expected = None
    return {"time":t, "phase":phase, "asof":str(expected) if expected else None,
            "close":f"{end//60:02d}:{end%60:02d}", "zone":TZ[m]}

def period_end(d, period="week"):
    d = pd.Timestamp(d).date()
    if not trading("TW", d, strict=False):
        return False
    nxt = d+timedelta(days=1)
    while not trading("TW", nxt, strict=False):
        nxt += timedelta(days=1)
    return nxt.month != d.month if period=="month" else nxt.isocalendar()[:2] != d.isocalendar()[:2]

