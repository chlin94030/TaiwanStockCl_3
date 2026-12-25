"""v3.33 重大事件行事曆與「一日路線圖」（時間一律換成台北時間）。

來源（2026-12 查證；日期若有變動以官方公告為準，每年底更新一次，見 docs/v3.33_notes.md）：
* 聯準會 FOMC：Fed 2026-11-12 新聞稿（2027 修訂行事曆；10/26–27 只討論策略、不做利率決策；12 月會議提前到 11/16–17）、
  Fed FOMC 行事曆頁（2026-12-08～09）。決策日美東 14:00 發布聲明、14:30 主席記者會。
* 美國 CPI、非農就業（Employment Situation）：BLS 發布時程，美東 08:30。
* 美股休市與提早收盤：NYSE Holidays & Trading Hours。
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import pandas as pd

TZ = "Asia/Taipei"
ET = ZoneInfo("America/New_York")

FOMC = ["2026-12-09", "2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-11-17"]
FOMC_STRATEGY = ["2027-10-27"]                       # 策略會議，不做利率決策
CPI = ["2026-12-10", "2027-01-13", "2027-02-11", "2027-03-10", "2027-04-13", "2027-05-12", "2027-06-10", "2027-07-14",
       "2027-08-11", "2027-09-14", "2027-10-14", "2027-11-10", "2027-12-10"]
NFP = ["2026-12-04", "2027-01-08", "2027-02-05", "2027-03-05", "2027-04-02", "2027-05-07", "2027-06-04", "2027-07-02",
       "2027-08-06", "2027-09-03", "2027-10-08", "2027-11-05", "2027-12-03"]
US_CLOSED = {"2026-12-25": "聖誕節", "2027-01-01": "元旦", "2027-01-18": "馬丁路德金恩紀念日", "2027-02-15": "總統日",
             "2027-03-26": "耶穌受難日", "2027-05-31": "陣亡將士紀念日", "2027-06-18": "六月節（補假）", "2027-07-05": "獨立紀念日（補假）",
             "2027-09-06": "勞動節", "2027-11-25": "感恩節", "2027-12-24": "聖誕節（補假）"}
US_EARLY = {"2026-12-24": "聖誕夜", "2027-11-26": "感恩節隔天"}          # 美東 13:00 提早收盤
SOURCES = [("Fed：2027 FOMC 修訂行事曆（2026-11-12）", "https://www.federalreserve.gov/newsevents/pressreleases/monetary20261112a.htm"),
           ("Fed：FOMC 行事曆", "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"),
           ("BLS：CPI 發布時程", "https://www.bls.gov/schedule/news_release/cpi.htm"),
           ("BLS：非農就業發布時程", "https://www.bls.gov/schedule/news_release/empSit.htm"),
           ("NYSE：休市與交易時間", "https://www.nyse.com/trade/hours-calendars")]
WHY = {"fomc": "利率決策與主席記者會：利率、美元、科技股同時大動，台股隔天開盤直接反映",
       "cpi": "通膨數據：高於預期 → 殖利率升、科技股壓力；低於預期反之",
       "nfp": "就業數據：太強＝升息壓力、太弱＝衰退疑慮，兩邊都可能大波動",
       "closed": "美股休市：當晚沒有美股訊號，夜盤成交稀少",
       "early": "美股提早收盤：成交量小、波動通常不大",
       "strategy": "聯準會策略會議（不做利率決策）"}


def _et(day: str, hh: int, mm: int) -> pd.Timestamp:
    """美東當地時間 → 台北時間（自動處理夏令時間）。"""
    t = pd.Timestamp(f"{day} {hh:02d}:{mm:02d}").tz_localize(ET)
    return t.tz_convert(TZ)


def all_events() -> list[dict]:
    """[{t（台北、含時區）, name, kind, imp（1～3）, why}]，依時間排序。"""
    ev = []
    ev += [{"t": _et(d, 14, 0), "name": "聯準會利率決策（14:30 記者會）", "kind": "fomc", "imp": 3} for d in FOMC]
    ev += [{"t": _et(d, 14, 0), "name": "聯準會策略會議（不做利率決策）", "kind": "strategy", "imp": 1} for d in FOMC_STRATEGY]
    ev += [{"t": _et(d, 8, 30), "name": "美國 CPI 消費者物價", "kind": "cpi", "imp": 3} for d in CPI]
    ev += [{"t": _et(d, 8, 30), "name": "美國非農就業", "kind": "nfp", "imp": 2} for d in NFP]
    ev += [{"t": _et(d, 9, 30), "name": f"美股休市（{nm}）", "kind": "closed", "imp": 1} for d, nm in US_CLOSED.items()]
    ev += [{"t": _et(d, 13, 0), "name": f"美股提早收盤（{nm}）", "kind": "early", "imp": 1} for d, nm in US_EARLY.items()]
    for e in ev:
        e["why"] = WHY.get(e["kind"], "")
    return sorted(ev, key=lambda e: e["t"])


def _tz(now) -> pd.Timestamp:
    now = pd.Timestamp(now)
    return now.tz_localize(TZ) if now.tzinfo is None else now.tz_convert(TZ)


def upcoming(now, days: float = 7, min_imp: int = 1) -> list[dict]:
    """now 之後 days 天內的事件。"""
    now = _tz(now)
    return [e for e in all_events() if now <= e["t"] <= now + pd.Timedelta(days=days) and e["imp"] >= min_imp]


def between(a, b, min_imp: int = 1) -> list[dict]:
    a, b = _tz(a), _tz(b)
    return [e for e in all_events() if a <= e["t"] <= b and e["imp"] >= min_imp]


def near(t, before_min: float = 10, after_min: float = 90, min_imp: int = 2) -> list[dict]:
    """t 這個時間點附近的重大事件：事件在 t 之前 after_min 分鐘內發生，或 t 之後 before_min 分鐘內就要發生。"""
    t = _tz(t)
    return [e for e in all_events() if e["imp"] >= min_imp and t - pd.Timedelta(minutes=after_min) <= e["t"] <= t + pd.Timedelta(minutes=before_min)]


def next_event(now, min_imp: int = 2) -> dict | None:
    up = [e for e in all_events() if e["t"] >= _tz(now) and e["imp"] >= min_imp]
    return up[0] if up else None


WEEK = "一二三四五六日"


def when_text(t, now=None, with_date: bool = True) -> str:
    """'12/10（四）21:30'；同一天只寫時間＋「今晚／今天」。"""
    t = _tz(t)
    if now is not None and _tz(now).date() == t.date():
        return f"{'今晚' if t.hour >= 18 else '今天'} {t:%H:%M}"
    return (f"{t:%m/%d}（{WEEK[t.weekday()]}）{t:%H:%M}" if with_date else f"{t:%H:%M}")


def us_session(day) -> dict:
    """台北日期 day 會碰到的美股時段（台北時間，含夏令）：夜盤開始（美東前一晚 21:00，Nasdaq／NYSE Arca 23 小時交易）、
    盤前（04:00）、正規開盤（09:30）、收盤（16:00＝台北隔天清晨）。"""
    d = pd.Timestamp(day).normalize()
    prev = (d - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    cur = d.strftime("%Y-%m-%d")
    return {"overnight": _et(prev, 21, 0), "pre": _et(cur, 4, 0), "open": _et(cur, 9, 30), "close": _et(cur, 16, 0)}


def daily_route(day, now=None) -> list[dict]:
    """台北日期 day 的「一日路線圖」：台股固定時點＋美股時段＋當天的重大事件。
    [{t, label, kind（tw／us／event／kosto）, imp, state（past／now／next）}]，依時間排序。"""
    d = pd.Timestamp(day).normalize()
    loc = lambda hh, mm: (d + pd.Timedelta(hours=hh, minutes=mm)).tz_localize(TZ)   # noqa: E731
    from . import sessions as SS
    st = []
    if SS.is_open(d):                                                     # v3.50.0 國定假日不列台股時刻（以前 12/25 休市仍寫「09:00 台股開盤」）
        st += [{"t": loc(5, 43), "label": "開盤報出刊", "kind": "kosto", "imp": 2},
               {"t": loc(8, 30), "label": "試撮開始", "kind": "tw", "imp": 1},
               {"t": loc(9, 0), "label": "台股開盤", "kind": "tw", "imp": 3},
               {"t": loc(13, 30), "label": "台股收盤", "kind": "tw", "imp": 3},
               {"t": loc(15, 0), "label": "台指期夜盤", "kind": "tw", "imp": 1},
               {"t": loc(15, 13), "label": "選股名單更新", "kind": "kosto", "imp": 2}]
    if SS.is_open(d, "US"):                                               # 美股自己的行事曆：台股休市、美股照開的日子要看得到
        us = us_session(d)
        on = us["overnight"]
        if on.date() == d.date():
            st.append({"t": on, "label": "美股夜盤開始", "kind": "us", "imp": 2})
        st += [{"t": us["pre"], "label": "美股盤前", "kind": "us", "imp": 1},
               {"t": us["open"], "label": "美股開盤", "kind": "us", "imp": 3}]
    for e in all_events():
        if e["t"].date() == d.date():
            st.append({"t": e["t"], "label": e["name"], "kind": "event", "imp": e["imp"]})
    st = sorted(st, key=lambda x: x["t"])
    if now is not None:
        now = _tz(now)
        nxt = next((k for k, x in enumerate(st) if x["t"] > now), None)
        for k, x in enumerate(st):
            x["state"] = "past" if x["t"] <= now else ("next" if k == nxt else "later")
    return st
