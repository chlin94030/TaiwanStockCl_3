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

