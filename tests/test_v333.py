"""v3.33：重大即時快訊（kosto/flash.py）、行事曆（kosto/events.py）、開盤報週一版與編輯式版面（kosto/morning.py、kosto/paper.py）、
插圖（kosto/art.py）、App 版面（顯示設定、快訊列、手機底部分頁列）。"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import art as A
from kosto import events as EV
from kosto import flash as F
from kosto import morning as M
from kosto import paper as P

ROOT = Path(__file__).resolve().parents[1]
TZ = "Asia/Taipei"


def _series(base, shock, n=60, end="2026-12-10 21:59", tail=10):
    idx = pd.date_range(end=end, periods=n, freq="1min")
    v = np.r_[np.full(n - tail, base), np.linspace(base, base * (1 + shock), tail)] if shock else np.full(n, base)
    return pd.Series(v, idx)


def test_events_calendar_and_timezones():
    ev = EV.all_events()
    assert ev == sorted(ev, key=lambda e: e["t"])
    fomc = [e for e in ev if e["kind"] == "fomc"]
    assert str(fomc[0]["t"]) == "2026-12-10 03:00:00+08:00"                     # 美東 12/9 14:00（冬令）＝台北 12/10 03:00
    cpi = [e for e in ev if e["kind"] == "cpi" and e["t"].date() == pd.Timestamp("2027-06-10").date()]
    assert cpi and cpi[0]["t"].hour == 20 and cpi[0]["t"].minute == 30          # 夏令：08:30 ET＝台北 20:30
    assert not any(e["kind"] == "fomc" and e["t"].month == 10 and e["t"].year == 2027 for e in ev)   # 2027/10 策略會議不做決策
    assert any(e["kind"] == "strategy" for e in ev)
    us = EV.us_session("2026-12-08")
    assert us["overnight"].strftime("%m-%d %H:%M") == "12-08 10:00" and us["open"].strftime("%H:%M") == "22:30"
    assert EV.us_session("2027-06-08")["overnight"].strftime("%H:%M") == "09:00"
    near = EV.near(pd.Timestamp("2026-12-10 21:45", tz=TZ))
    assert [e["kind"] for e in near] == ["cpi"]
    rt = EV.daily_route("2026-12-10", pd.Timestamp("2026-12-10 12:00", tz=TZ))
    labels = [x["label"] for x in rt]
    assert labels[0].startswith("聯準會") and "台股開盤" in labels and "美國 CPI 消費者物價" in labels
    assert sum(x["state"] == "next" for x in rt) == 1
    assert EV.when_text(pd.Timestamp("2026-12-10 21:30", tz=TZ), pd.Timestamp("2026-12-10 09:00", tz=TZ)) == "今晚 21:30"
    assert "Fed" in EV.SOURCES[0][0] and all(u.startswith("https://") for _, u in EV.SOURCES)


def test_window_move_levels_and_thresholds():
    s = _series(21000, -0.015)
    w = F.window_move(s, 10, pd.Timestamp("2026-12-10 21:59", tz=TZ))
    assert abs(w["move"] + 0.015) < 1e-9 and not w["stale"] and w["rec"] == 0.0
    assert F.level_of(-0.015, "index") == 2 and F.level_of(-0.021, "index") == 3 and F.level_of(0.004, "index") == 0
    assert F.thresholds("index", 10) == (0.006, 0.01, 0.02)                   # 你提的 10 分鐘 1～2%
    a, b = F.thresholds("index", 40), F.thresholds("index", 10, F.SENS["只看大事"])
    assert abs(a[1] - 0.02) < 1e-12 and abs(b[1] - 0.015) < 1e-12
    y = F.window_move(_series(4.20, 0.02), 10, kind="yield")                    # 殖利率用基點
    assert abs(y["move"] - 8.4) < 1e-6
    stale = F.window_move(s, 10, pd.Timestamp("2026-12-10 23:30", tz=TZ))      # 很久沒有新資料＝休市
    assert stale["stale"]
    rec = pd.concat([s, pd.Series([21000 * (1 - 0.015 / 2)], [s.index[-1] + pd.Timedelta(minutes=1)])])
    assert F.window_move(rec, 10)["rec"] > 0.4


def test_scan_alerts_causes_and_headline():
    now = pd.Timestamp("2026-12-10 21:59", tz=TZ)
    data = {"NQF": {"s": _series(21000, -0.016), "prev": 21100.0}, "ESF": {"s": _series(6400, -0.011), "prev": 6410.0},
            "TNX": {"s": _series(4.2, 0.025), "prev": 4.2}, "DXY": {"s": _series(100.0, 0.006), "prev": 100.0},
            "VIX": {"s": _series(16.0, 0.2), "prev": 15.0}, "GC": {"s": _series(4000.0, 0.0), "prev": 4000.0}}
    sc = F.scan(data, 10, 1.0, now)
    assert sc["NQF"]["level"] == 2 and sc["TNX"]["level"] >= 2 and sc["GC"]["level"] == 0
    al = F.alerts(sc)
    assert F.main_alert(al)["key"] == "NQF"                                     # 大盤優先
    cs = F.causes(sc, now, [{"title": "美國CPI高於預期 聯準會升息壓力", "link": "x", "source": "y", "time": now}], EV.near(now))
    keys = [c["key"] for c in cs]
    assert keys[0] == "event" and "hawkish" in keys
    hk = next(c for c in cs if c["key"] == "hawkish")
    assert hk["news"] and hk["conf"] == "較可能"
    hd = F.headline(al, cs)
    assert hd.startswith("那指期 10 分鐘 -1.60%（警示）") and "美國 CPI" in hd
    semi = {"NQF": {"s": _series(21000, -0.004), "prev": 21000.0}, "SOXX": {"s": _series(300.0, -0.025), "prev": 300.0},
            "NVDA": {"s": _series(180.0, -0.05), "prev": 180.0}}
    cs2 = F.causes(F.scan(semi, 10, 1.0, now), now, [], [])
    assert cs2 and cs2[0]["key"] == "semi"
    tw = {"TWII": {"s": _series(27000.0, -0.015, end="2026-12-10 10:30"), "prev": 27100.0}}
    cs3 = F.causes(F.scan(tw, 10, 1.0, pd.Timestamp("2026-12-10 10:30", tz=TZ)), None, [], [])
    assert cs3[0]["key"] == "tw"
    tagged = F.tag_news([{"title": "川普宣布新關稅"}, {"title": "伊朗飛彈攻擊"}])
    assert tagged[0]["tags"] == ["川普／關稅"] and tagged[1]["tags"] == ["地緣政治"]


def test_stance_rules_and_watch_points():
    now = pd.Timestamp("2026-12-10 21:59", tz=TZ)
    base = {"NQF": {"s": _series(21000, -0.016), "prev": 21100.0}, "VIX": {"s": _series(16.0, 0.3), "prev": 15.0}}
    sc = F.scan(base, 10, 1.0, now)
    al = F.alerts(sc)
    ctx = {"phase": "盤後", "regime": "normal", "tone": "amber", "scan": sc, "now": now, "m4": {"n": 40, "oc300": 0.004}}
    st = F.stance(al, ctx)
    assert st["code"] == "watch" and st["zh"] == "空手觀望" and "開低不殺" in st["long"] and "下一個交易日" in st["long"]
    assert any("收復一半跌幅" in x for x in st["next"]) and any("VIX" in x for x in st["next"]) and len(st["next"]) <= 4
    big = F.scan({"NQF": {"s": _series(21000, -0.025), "prev": 21100.0}}, 10, 1.0, now)
    assert F.stance(F.alerts(big), {**ctx, "regime": "correction"})["code"] == "trim"
    rec = _series(21000, -0.03, tail=8)                                          # 急跌 3% 後收復到 −1.4%：仍是警示、已收復一半以上
    rec = pd.concat([rec, pd.Series([21000 * (1 - 0.014)], [rec.index[-1] + pd.Timedelta(minutes=1)])])
    sc_r = F.scan({"NQF": {"s": rec, "prev": 21100.0}}, 10, 1.0, now + pd.Timedelta(minutes=1))
    a_r = F.alerts(sc_r)
    assert a_r[0]["level"] == 2 and a_r[0]["rec"] > 0.5
    assert F.stance(a_r, {**ctx, "regime": "normal", "tone": "green"})["code"] == "add"
    assert F.stance(a_r, {**ctx, "regime": "crash", "tone": "red"})["code"] == "watch"
    up = F.scan({"NQF": {"s": _series(21000, 0.015), "prev": 21000.0}}, 10, 1.0, now)
    assert F.stance(F.alerts(up), ctx)["code"] == "hold_up"
    assert F.stance([], ctx)["code"] == "hold"


def test_alert_log_dedupe():
    lg = F.AlertLog()
    a = {"key": "NQF", "zh": "那指期", "kind": "index", "move": -0.012, "level": 2, "window": 10, "last": 1.0}
    t0 = pd.Timestamp("2026-12-10 22:00", tz=TZ)
    assert len(lg.add([a], t0)) == 1
    assert lg.add([a], t0 + pd.Timedelta(minutes=5)) == []                   # 同等級 30 分鐘內不重複
    assert len(lg.add([{**a, "level": 3, "move": -0.022}], t0 + pd.Timedelta(minutes=6))) == 1   # 升級才再記
    assert len(lg.add([a], t0 + pd.Timedelta(minutes=50))) == 1
    assert len(lg.recent(t0 + pd.Timedelta(minutes=50))) == 3


def test_parse_yahoo_1m():
    ts = [1796684460 + 60 * i for i in range(5)]
    d = F.parse({"chart": {"result": [{"meta": {"chartPreviousClose": 100}, "timestamp": ts,
                                       "indicators": {"quote": [{"close": [100, None, 101, 102, 103]}]}}]}})
    assert len(d["s"]) == 4 and d["prev"] == 100.0 and d["price"] == 103.0 and d["s"].index.tz is None
    assert F.parse({}) is None


def _rep(now="2026-12-05 05:43"):
    rng = np.random.default_rng(3)

    def q(px, chg, n=22):
        sp = list(px / np.cumprod(1 + rng.normal(0.001, 0.012, n))[::-1])
        sp[-1] = px
        return {"price": px, "prev": px / (1 + chg), "chg": chg, "bar_date": "2026-12-04", "spark": sp}
    quotes = {"DJI": q(44800, -0.004), "GSPC": q(6420, -0.006), "IXIC": q(21300, -0.011), "SOX": q(7120, -0.021), "VIX": q(19.4, 0.08),
              "TNX": q(4.31, 0.01), "DXY": q(101.2, 0.002), "TSM": q(312.0, -0.018), "NVDA": q(182.0, -0.031)}
    live = {"quotes": quotes, "night": {"TX": {"name": "台指期", "last": 27620.0, "ref": 27850.0, "chg": -0.0083, "time": "05:00:00", "src": "期交所"}},
            "news": [],
            "taiex": {"date": "2026-12-04", "close": 27850.0, "high250": 29900.0, "dd250": -0.069, "dd120": -0.05, "r20": -0.02, "r5": -0.013,
                      "spark": list(27000 + np.cumsum(rng.normal(15, 160, 60)))}}
    res = {"horizons": {"mid": {"latest": {"picks": [{"ticker": "2330", "name": "台積電", "kept": True}, {"ticker": "3017", "name": "奇鋐"}]}}}}
    return M.build({}, live, res, pd.Timestamp(now, tz=TZ))


def test_weekly_edition_and_daily_extras():
    assert M.edition(pd.Timestamp("2026-12-05 05:43", tz=TZ)) == "weekly"       # 週六清晨（美股週五收盤後）
    assert M.edition(pd.Timestamp("2026-12-07 06:00", tz=TZ)) == "weekly"       # 週一清晨更新的仍是週一版
    assert M.edition(pd.Timestamp("2026-12-08 05:43", tz=TZ)) == "daily"
    rep = _rep()
    assert rep["date"] == "2026-12-07" and rep["edition"] == "weekly"
    wk = rep["week"]
    keys = [r["key"] for r in wk["review"]]
    assert keys[0] == "TWII" and "SOX" in keys and abs(wk["review"][0]["chg"] + 0.013) < 1e-9
    tnx = next(r for r in wk["review"] if r["key"] == "TNX")
    assert "bp" in tnx                                                        # 殖利率週變化用基點
    assert [e["name"] for e in wk["ahead"]] == ["聯準會利率決策（14:30 記者會）", "美國 CPI 消費者物價"]
    assert wk["focus"] and wk["focus"][0]["title"].startswith("事件週")
    assert rep["stance"]["zh"] in {"空手觀望", "分批加碼", "減碼避險", "續抱・不追高", "照計畫執行"}
    assert rep["picks"][0]["ticker"] == "2330" and rep["taiex"]["spark"]
    assert [m["key"] for m in rep["movers"]] == ["TSM", "NVDA"]
    d = _rep("2026-12-08 05:43")
    assert d["edition"] == "daily" and "week" not in d
    st = M.stance({"link": {"pred": {"gap": -0.012}}, "analysis": {"regime": ["normal", "正常"]}})
    assert st["code"] == "add" and st["ev"] == "tested"
    st = M.stance({"link": {"pred": {"gap": 0.015}}, "analysis": {"regime": ["crash", "急跌"]}})
    assert st["code"] == "trim"
    fx = M.facts({"link": {"m3": {"n": 30, "oc300": -0.003, "neg": 0.6}, "m4": {"n": 20, "oc300": 0.004}, "m1": {"test": {"hit": 0.7, "n_hit": 100}}}})
    assert len(fx) == 3 and "開高不追" in fx[0]


def _xml_ok(svg: str):
    ET.fromstring(svg.replace("&", "&amp;") if "&amp;" not in svg else svg)


def test_art_svgs_are_valid():
    for c in A.WEATHER_ZH:
        _xml_ok(A.weather_icon(c))
    for m in A.MOOD:
        _xml_ok(A.cover(list(range(60)), m, label="預估開盤 +0.8%", chg=0.008))
        _xml_ok(A.cover([], m, night=True))
    _xml_ok(A.stamp("空手觀望", "#e8590c"))
    _xml_ok(A.stamp("續抱・不追高", "#4e9cf5"))
    for k in A.ICONS:
        _xml_ok(A.icon(k))
    _xml_ok(A.mark(40))
    assert A.bars([1, 2, 3]).startswith("<svg") and A.bars([1]) == ""
    assert A.weather_of(0.02) == "sunny" and A.weather_of(-0.02) == "storm" and A.weather_of(None) == "cloudy"
    assert A.dots_bg().startswith("url(\"data:image/svg+xml,")


def test_paper_html_sections_and_document():
    rep = _rep()
    h = P.paper_html(rep, now=pd.Timestamp("2026-12-05 06:00", tz=TZ))
    for s in ("KOSTO 開盤報", "週一版", "今日頭條", "上週回顧・下週怎麼看", "下週觀盤重點", "下週行事曆", "三個觀盤重點", "美股一分鐘",
              "今天的路線圖", "今天怎麼做", "名單速覽", "冷知識" if rep.get("facts") else "消息雷達", "本週行事曆", "kp-stamp", "kp-cover-svg"):
        assert s in h, s
    assert "night" in P.paper_html(rep, night=True)[:40]
    doc = P.document(rep)
    assert doc.startswith("<!DOCTYPE html>") and "viewport" in doc and ".kp-metro" in doc and "KOSTO 開盤報 2026-12-07" in doc
    assert "@media (max-width: 720px)" in P.PAPER_CSS and "@media (max-width: 1100px)" in P.PAPER_CSS
    t = P.teaser_html(rep)
    assert "kp-teaser" in t and "./daily" in t
    assert "立即產生" in P.teaser_placeholder()
    assert P.pct(0.0001) == "<span class=''>+0.0%</span>"


def test_cli_and_workflow_weekly_edition():
    cli = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert "same_run_day" in cli
    for f in ("morning_workflow_COPY.txt", ".github/workflows/morning.yml"):
        y = (ROOT / f).read_text(encoding="utf-8")
        assert 'cron: "43 21 * * 5"' in y and "週一版" in y


def test_app_and_docs_v333():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for s in ("def page_flash", "def page_daily", "def flash_state", "def flash_strip_html", "def flash_header", "def prefs_popover",
              "def save_prefs", "def prefs_css", "def tab_bar", "url_path=\"daily\"", "url_path=\"flash\"", "daily_teaser()", "PP.paper_html(",
              "PP.document(", "flash_log().add(", "st.context.cookies", "def daily_report", "kq-herowx"):
        assert s in app, s
    assert re.search(r"QNAV = \[\(\"home\", \"🏠\", \"總覽\"\), \(\"daily\"", app)
    from kosto import ui
    css = ui.css(True)
    for s in (".kq-flash", ".kq-tabbar", ".kq-ftile", ".kq-falert", "Noto+Serif+TC", "@media (max-width: 760px)"):
        assert s in css, s
    doc = (ROOT / "docs" / "v3.33_notes.md").read_text(encoding="utf-8")
    for s in ("快訊", "10 分鐘", "週一版", "開盤報", "手機", "平板", "模型不變", "未回測"):
        assert s in doc, s
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
