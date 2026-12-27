"""v3.49.6 報價判斷 quote-2、來源授權、監測與獨立稽核。封包都是去識別化的模擬資料，欄位格式取自證交所 MIS 與富果官方文件。"""
import importlib.util
import itertools
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

from kosto import feeds as FD
from kosto import intraday as IDY
from kosto import netsafe as NS
from kosto import quote_guard as QG
from kosto import quotehub as QH
from kosto import quotes as QT
from kosto import quoteverdict as QV
from kosto import rawlog

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
T0 = pd.Timestamp("2026-12-21 10:00:00", tz="Asia/Taipei").timestamp()
spec = importlib.util.spec_from_file_location("independent_audit", ROOT / "verification" / "independent_audit.py")
AU = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AU)


def at(s):
    return pd.Timestamp(s, unit="s", tz="UTC")


def row(trade=10, vendor=5, recv=3, now=T0, **kw):
    r = {"ticker": "2330", "src": "trade", "price": 2100.0, "bid": 2095.0, "ask": 2100.0, "trade_ts": None if trade is None else now - trade,
         "vendor_ts": None if vendor is None else now - vendor, "recv_age": recv}
    r.update(kw)
    return r


# ================================================================ 1. 規則
def test_boundaries_are_inclusive_and_one_second_over_fails():
    assert QV.verdict(row(60, 20, 20), at(T0), True)["review"] is True
    for k in ({"trade": 60.01}, {"vendor": 20.01, "trade": 25}, {"recv": 20.01, "vendor": 20, "trade": 30}):
        assert QV.verdict(row(**{**dict(trade=10, vendor=5, recv=3), **k}), at(T0), True)["review"] is False
    v = QV.verdict(row(119.9, 5, 3), at(T0), True)
    assert v["state"] == "no_action" and v["show_price"] and v["trade_state"] == "NO_NEW_TRADE"
    assert QV.verdict(row(120.1, 5, 3), at(T0), True)["show_price"] is False


def test_thin_trading_and_feed_failure_are_different_answers():
    thin = QV.verdict(row(400, 5, 3), at(T0), True)
    dead = QV.verdict(row(400, 300, 300), at(T0), True)
    inc = QV.verdict(row(700, 650, 640), at(T0), True)
    assert (thin["state"], thin["feed"], thin["trade_state"]) == ("thin", "OK", "NO_NEW_TRADE")
    assert (dead["state"], dead["feed"], dead["trade_state"]) == ("blank", "STALE", "FEED_STALE")
    assert (inc["state"], inc["feed"]) == ("incident", "INCIDENT")


def test_future_unknown_and_disordered_times_never_trigger():
    bad = [row(-30, -30, 1), row(5, -10, 1), row(None, 5, 3), row(10, None, 3), row(3, 15, 1), row(10, 5, None)]
    for r in bad:
        assert QV.verdict(r, at(T0), True)["review"] is False, r
    assert QV.verdict(row(3, 4, 3), at(T0), True)["review"] is True                      # 2 秒內的時鐘差可容忍
    assert "時間順序" in QV.verdict(row(1, 10, 1), at(T0), True)["reasons"][0]


def test_two_sided_quote_auction_trial_halt_suspect_browse():
    for kw in ({"ask": np.nan}, {"bid": np.nan}, {"bid": 2105.0}, {"trial": True}, {"halted": True}, {"suspect": True}, {"tier": "browse"}, {"src": "pz"}, {"src": "limit_up"}):
        assert QV.verdict(row(**kw), at(T0), True)["review"] is False, kw
    for hm, ok in (("08:45:00", False), ("09:00:30", True), ("13:24:59", True), ("13:25:00", False), ("13:29:59", False)):
        t = pd.Timestamp(f"2026-12-21 {hm}", tz="Asia/Taipei").timestamp()
        assert QV.verdict(row(now=t), at(t), True)["review"] is ok, hm


ORDER = {"review": 0, "no_action": 1, "thin": 2, "blank": 2, "incident": 3}


def test_verdict_is_monotone_when_any_age_grows():
    r = random.Random(1)
    n = 0
    for _ in range(20_000):
        v0 = r.uniform(0, 700)
        a = {"recv": r.uniform(0, v0), "vendor": v0, "trade": v0 + r.expovariate(1 / 60)}
        k = r.choice(["recv", "vendor", "trade"])
        b = dict(a)
        b[k] += r.expovariate(1 / 60)
        b["vendor"] = max(b["vendor"], b["recv"])
        b["trade"] = max(b["trade"], b["vendor"])
        x, y = (QV.verdict(row(**z), at(T0), True, auction=False) for z in (a, b))
        assert ORDER[y["state"]] >= ORDER[x["state"]] and (x["show_price"] or not y["show_price"])
        n += x["review"] != y["review"]
    assert n > 100


def test_ttl_is_exactly_when_the_rule_would_fail():
    r = random.Random(2)
    for _ in range(3000):
        rc = r.uniform(0, 20)
        vd = r.uniform(rc, 20)
        td = r.uniform(vd, 60)
        base = row(td, vd, rc)
        v = QV.verdict(base, at(T0), True, auction=False)
        assert v["review"] and v["ttl"] >= 0
        if v["ttl"] < 0.05:
            continue
        for dt, ok in ((v["ttl"] - 0.01, True), (v["ttl"] + 0.01, False)):
            if dt > 0:
                assert QV.verdict({**base, "recv_age": rc + dt}, at(T0 + dt), True, auction=False)["review"] is ok


# ================================================================ 2. 成交時間推定與解析
def mis(code="2330", z="2100.00", v=1000, t=T0, b="2095_2090_", a="2100_2105_", day="20261221"):
    return {"c": code, "n": "模擬", "z": z, "y": "2090", "o": "2090", "h": "2110", "l": "2085", "v": str(v), "u": "2295", "w": "1885", "b": b, "a": a, "g": "10_5_", "f": "8_3_",
            "t": "10:00:00", "d": day, "tlong": str(int(t * 1000))}


def test_same_trade_does_not_get_younger_with_new_snapshots():
    """3.49.5 把快照時間當成交時間：同一筆成交每抓一次就「變年輕」。現在累計量沒變，成交時間不動。"""
    tr = QV.TradeTracker()
    ages = []
    vols = [1000, 1000, 1005, 1005, 1005, 1005, 1005, 1005, 1005, 1005, 1005, 1005, 1005, 1005, 1005]
    for i, v in enumerate(vols):
        t = T0 + 5 * i
        r = tr.update("c", QT.parse_mis({"msgArray": [mis(v=v, t=t)]}).iloc[0].to_dict())
        ages.append(None if r["trade_ts"] is None else t - r["trade_ts"])
    assert ages[:2] == [None, None]                                                        # 沒看到量增加之前，成交時間未明
    assert ages[2] == 5.0 and all(b - a == 5.0 for a, b in zip(ages[2:], ages[3:]))          # 之後每秒老一秒
    assert ages[-1] == 65.0                                                               # 超過 60 秒 → 不再可複核


def test_tracker_carries_price_when_z_is_dash_and_resets_safely():
    tr = QV.TradeTracker()
    up = lambda **k: tr.update("c", QT.parse_mis({"msgArray": [mis(**k)]}).iloc[0].to_dict())   # noqa: E731
    up(v=1000, t=T0)
    a = up(v=1010, t=T0 + 5, z="2105.00")
    b = up(v=1010, t=T0 + 10, z="-")
    assert a["price"] == 2105 and b["price"] == 2105 and b["src"] == "trade" and b["trade_ts"] == T0
    c = up(v=1012, t=T0 + 15, z="-")                                                       # 有新成交但這次快照沒給成交價 → 不拿舊價冒充
    assert c["src"] != "trade"
    late = up(v=1011, t=T0 + 3, z="2100.00")
    assert late["trade_ts"] is None or late["trade_ts"] <= T0 + 10
    d = up(v=5, t=T0 + 86400, day="20261222")
    assert d["trade_ts"] is None                                                           # 換日歸零


FUGLE = {"date": "2026-12-21", "symbol": "2330", "name": "模擬", "referencePrice": 2090, "previousClose": 2100, "lastPrice": 2150, "closePrice": 2100,
         "bids": [{"price": 0, "size": 9}, {"price": 2095, "size": 87}], "asks": [{"price": 2100, "size": 80}], "total": {"tradeVolume": 5000},
         "lastTrade": {"bid": 2095, "ask": 2100, "price": 2100, "size": 5, "time": int((T0 - 8) * 1e6), "serial": 77}, "lastTrial": {"price": 2150, "time": int((T0 - 1) * 1e6)},
         "lastUpdated": int((T0 - 1) * 1e6), "serial": 78}


def test_fugle_uses_last_trade_not_last_price_that_includes_trials():
    r = QT.parse_fugle("2330", FUGLE)
    assert r["price"] == 2100 and r["trade_ts"] == pytest.approx(T0 - 8) and r["vendor_ts"] == pytest.approx(T0 - 1) and r["bid"] == 2095
    assert r["prev"] == 2090                                                              # 除權息日以參考價計漲跌
    t = QT.parse_fugle("2330", {**{k: v for k, v in FUGLE.items() if k != "lastTrade"}, "isTrial": True})
    assert t["src"] == "trial" and t["trade_ts"] is None
    n = QT.parse_fugle("2330", {k: v for k, v in FUGLE.items() if k != "lastTrade"})
    assert n["trade_ts"] is None and n["src"] == "pz"                                      # 不再拿 lastUpdated 代替成交時間
    assert QT.parse_fugle("2330", {**FUGLE, "isLimitUpHalt": True})["halted"] and QT.parse_fugle("2330", {**FUGLE, "tradingHalt": {"isHalted": True}})["halted"]


# ================================================================ 3. QuoteHub：時鐘、分級、額度、預定清單
class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


def ch(i):
    return f"tse_{1000 + i}.tw"


def fake_fugle(clk, calls):
    def fetch(chs):
        calls.append(list(chs))
        return pd.DataFrame([{**QT.parse_fugle(QH.code_of(c), {**FUGLE, "lastTrade": {**FUGLE["lastTrade"], "time": int((clk.t - 1) * 1e6)}, "lastUpdated": int(clk.t * 1e6)})} for c in chs])
    return fetch


def test_wall_clock_jump_does_not_make_quotes_younger():
    wall, mono = Clock(), Clock(100.0)
    hub = QH.QuoteHub(lambda chs: QT.parse_mis({"msgArray": [mis(code=QH.code_of(c), t=wall.t) for c in chs]}), clock=wall, mono=mono)
    hub.request([ch(1)])
    hub.tick()
    wall.t += 5 - 3600                                                                    # 系統時間被往回校正一小時
    mono.t += 25
    r = hub.get([ch(1)]).iloc[0]
    assert r["recv_age"] == pytest.approx(25) and not QV.verdict(r.to_dict(), at(wall.t), True)["review"]


def test_fallback_serves_sixteen_and_marks_the_rest_browse():
    clk, calls = Clock(), []

    def down(chs):
        raise RuntimeError("403 Forbidden")
    f = FD.Feed("fugle", fake_fugle(clk, calls), batch=8, max_req=1, window=10.0, snapshot=True, clock=clk, per_symbol=True, rpm=48)
    hub = QH.QuoteHub(down, clock=clk, alts=[f])
    allc = [ch(i) for i in range(40)]
    ok = {c: 0 for c in allc}
    n = 0
    for s in range(600):
        if s % 30 == 0:
            hub.request(allc)
            hub.request(allc[5:9], focus=1)
            hub.request(allc[9:25], focus=3)
        hub.tick()
        hub.alt_tick()
        clk.t += 1
        if s >= 120:
            n += 1
            for r in hub.get(allc).to_dict("records"):
                ok[r["_ch"]] += QV.verdict(r, at(clk.t), True)["review"]
    srv = hub.served()
    assert srv == allc[5:21] and len(srv) == QH.SERVE                                       # 持股 4 檔先、再來名單前 12 檔
    assert min(ok[c] for c in srv) / n > 0.85                                              # 保證服務的 16 檔幾乎一直合格
    assert max(ok[c] for c in allc if c not in srv) == 0                                    # 容量外的不會一亮一滅
    assert max(len(x) for x in calls) <= 8 and sum(len(x) for x in calls) <= 48 * 10 + 8     # HTTP 請求數守帳號額度


def test_capacity_table_matches_rc13_p6():
    want = {8: (1.0, 30, 0, .9966, 1.0), 16: (1.0, 40, 0, .9949, .9), 24: (.6667, 50, 0, .6655, .6), 40: (.4, 70, 8, .4021, .36), 80: (.2, 120, 48, .2045, .18)}
    for n, (st, lf, o60, q, lat2) in want.items():
        o = QG.outage(n)
        assert (round(o["steady"], 4), o["last_first"], o["over60"], round(o["qualified"], 4), round(QG.capacity(n, 2), 4)) == (st, lf, o60, q, lat2)
        assert o["rounds"] == 289 and o["http"] == 2312


def test_plan_is_sealed_before_open_and_polled_without_any_viewer(tmp_path):
    clk = Clock(pd.Timestamp("2026-12-21 07:50", tz="Asia/Taipei").timestamp())
    log = rawlog.RawLog(tmp_path, clock=clk, mono=clk)
    from kosto import sessions as SS
    live = lambda: SS.clock("TW", at(clk.t))["phase"] == "盤中"                              # noqa: E731
    vol = itertools.count(1000)
    hub = QH.QuoteHub(lambda chs: QT.parse_mis({"msgArray": [mis(code=QH.code_of(c), v=next(vol), t=clk.t) for c in chs]}), clock=clk, rawlog=log, live_fn=live)
    hub.propose([ch(1), ch(2)])
    for _ in range(int(3600 * 1.5 / 5)):                                                   # 07:50 → 09:20，沒有任何頁面呼叫 request()
        hub.tick()
        hub.observe()
        clk.t += 5
    assert hub.plan["ontime"] and hub.plan["targets"] == [ch(1), ch(2)]
    ob = hub.monitor.frame()
    assert set(ob["basis"]) == {"plan"} and len(ob) >= 2 * 18 and ob["state"].eq("review").mean() > 0.9
    assert hub.set_plan("2026-12-21", [ch(9)])["targets"] == [ch(1), ch(2)]                 # 當天不能換清單
    sec = {int(t % 60) for t in ob["ts"]}
    assert len(sec) > 5                                                                    # 觀測秒數每分鐘不同，不是固定第 30 秒
    off = QH.QuoteHub(lambda chs: (_ for _ in ()).throw(AssertionError("沒開監測、沒人看，不該有請求")), clock=clk, live_fn=lambda: True)
    off.propose([ch(1)])
    for _ in range(20):
        off.tick()
        off.observe()
        clk.t += 5
    assert len(off.monitor.obs) == 0


def test_heartbeat_covers_whole_session():
    m = QG.Monitor()
    g = QG.grid("2026-12-21")
    for t in np.arange(g[0], g[-1] + 60, 0.5):                                             # 每 0.5 秒一次、整個盤中（3.49.5 只留得住 2.8 小時）
        m.beat(float(t))
    assert QG.grid_gaps(m.beats, g) == 0 and len(g) == 270
    assert QG.grid("2026-07-10") == [] and QG.grid("2026-10-23") == []                      # 颱風停市日沒有觀測格


def test_two_layer_conflict():
    clk = Clock()
    a = row(8, 2, 1, ticker="2330", serial=None, price=2100.0)
    assert QV.divergence([a, {**a, "src": "fugle", "price": 2101.0}]) is False
    assert QV.divergence([a, {**a, "src": "fugle", "price": 2125.0}]) is True
    assert QV.divergence([a, {**a, "src": "fugle", "price": 2125.0, "trade_ts": clk.t - 40}]) is False
    assert QV.same_event_conflict([{"ticker": "2330", "date": "20261221", "time": "10:00:00", "serial": "7", "price": p} for p in (2100, 2105)])


# ================================================================ 4. 獨立稽核：真的抓得到錯
def _session(tmp_path, seconds=1500, seed=5, hack=None, widen=None):
    """模擬 25 分鐘盤中：hub 收封包、畫面每 15 秒重畫一次並記錄亮燈。hack／widen 用來植入錯誤。"""
    r = random.Random(seed)
    clk = Clock(pd.Timestamp("2026-12-21 08:55", tz="Asia/Taipei").timestamp())
    log = rawlog.RawLog(tmp_path, clock=clk, mono=clk)
    st = {c: {"v": 1000, "px": 100.0 + i, "gap": g, "last": 0.0} for i, (c, g) in enumerate((("1001", 6), ("1002", 25), ("1003", 90), ("1004", 400)))}
    down = [(300, 420), (900, 980)]

    def fetch(chs):
        el = clk.t - t0
        if any(a <= el < b for a, b in down):
            log.raw("twse", "getStockInfo", 403, "<html>")
            raise RuntimeError("403")
        arr = []
        snap = np.floor(clk.t / 5) * 5
        for c in chs:
            x = st[QH.code_of(c)]
            arr.append(mis(code=QH.code_of(c), z=f"{x['px']:.2f}" if r.random() < .8 else "-", v=x["v"], t=snap, b=f"{x['px'] - .1:.2f}_", a=f"{x['px'] + .1:.2f}_"))
        body = json.dumps({"msgArray": arr})
        log.raw("twse", "getStockInfo", 200, body)
        return QT.parse_mis(json.loads(body))
    t0 = clk.t
    hub = QH.QuoteHub(fetch, clock=clk, rawlog=log)
    chs = [f"tse_{c}.tw" for c in st]
    hub.set_plan("2026-12-21", chs)
    lit = 0
    for s in range(seconds):
        for x in st.values():
            if r.random() < 1 / x["gap"]:
                x["v"] += r.randrange(1, 9)
                x["px"] = round(x["px"] + r.choice([-.1, 0, .1]), 2)
        hub.tick()
        hub.observe()
        if s % 15 == 7:
            for q in hub.get(chs).to_dict("records"):
                v = QV.verdict(q, at(clk.t), True)
                if hack:
                    q, v = hack(dict(q), dict(v))
                if v["review"]:
                    lit += 1
                    log.write("screen", ticker=q["ticker"], where="t", state="review", ttl=v["ttl"], px=q["price"], trade_ts=q["trade_ts"], vendor_ts=q["vendor_ts"],
                              recv_age=q["recv_age"], feed=q["feed"])
        clk.t += 1
    return log.path("2026-12-21"), lit


def _audit(p):
    with open(p, encoding="utf-8") as f:
        return AU.audit(f)


def test_independent_audit_passes_on_correct_system(tmp_path):
    p, lit = _session(tmp_path)
    a = _audit(p)
    assert lit > 50 and a["prompts"] == lit and a["verdict"] == "通過" and a["chain_ok"] and a["plan"][0]["ontime"] and a["beat_gap_minutes"] == 0
    out = subprocess.run([sys.executable, "-I", str(ROOT / "verification" / "independent_audit.py"), str(p)], capture_output=True, text=True)
    assert out.returncode == 0 and '"通過"' in out.stdout


@pytest.mark.parametrize("name,hack,expect", [
    ("成交門檻放寬到 90 秒", lambda q, v: (q, {**v, "review": True, "ttl": 5.0}) if q["trade_ts"] and v["ages"]["trade"] and v["ages"]["trade"] < 90 and v["depth"] == "TWO" else (q, v), "成交逾時"),
    ("到期秒數多給 15 秒", lambda q, v: (q, {**v, "ttl": v["ttl"] + 15}), "快照或收件逾時"),
    ("成交時間未明也亮", lambda q, v: (q, {**v, "review": True, "ttl": 5.0}) if pd.isna(q["trade_ts"]) else (q, v), "成交時間未明"),
    ("畫面顯示錯價", lambda q, v: ({**q, "price": q["price"] + 1}, v), "price")])
def test_independent_audit_catches_injected_faults(tmp_path, name, hack, expect):
    p, _ = _session(tmp_path, hack=hack)
    a = _audit(p)
    assert a["verdict"] == "發現誤亮", name
    assert (a["price_mismatch_n"] > 0) if expect == "price" else (expect in a["false_lit"]), (name, a["false_lit"])


def test_audit_detects_tampering_and_refuses_to_score_empty_logs(tmp_path):
    p, _ = _session(tmp_path, seconds=700)
    lines = p.read_text(encoding="utf-8").splitlines(True)
    k = next(i for i, x in enumerate(lines) if '"kind": "screen"' in x)
    assert AU.audit(iter(lines[:k] + lines[k + 1:]))["verdict"] == "紀錄被改動"
    q = rawlog.RawLog(tmp_path / "e", clock=Clock(), mono=Clock())
    q.write("beat")
    assert _audit(q.path("2026-12-21"))["verdict"].startswith("無法判定")
    src = (ROOT / "verification" / "independent_audit.py").read_text(encoding="utf-8")
    assert "import kosto" not in src and "from kosto" not in src


def test_rawlog_chain_survives_restart(tmp_path):
    c = Clock()
    rawlog.RawLog(tmp_path, clock=c, mono=c).write("beat")
    rawlog.RawLog(tmp_path, clock=c, mono=c).write("beat")
    a = _audit(rawlog.RawLog(tmp_path, clock=c, mono=c).path("2026-12-21"))
    assert a["chain_ok"]


# ================================================================ 5. 來源授權：預設零請求
def test_yahoo_is_off_by_default_everywhere(monkeypatch, tmp_path):
    for k in ("KOSTO_YAHOO", "KOSTO_CONTEXT", "KOSTO_YAHOO_HOST", "KOSTO_FEEDS"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(NS, "CONSENT", str(tmp_path / "c.json"))
    seen = []

    def spy(self, method, url, *a, **k):
        seen.append(url)
        raise requests.ConnectionError("測試攔截")
    monkeypatch.setattr(requests.Session, "request", spy)
    from kosto import daily_data, flash, income, morning, overnight, sync
    from kosto.sources import world
    from kosto.us import data as usd
    calls = [lambda: NS.yahoo_chart("2330.TW", {}), lambda: IDY.fetch("2330.TW"), lambda: world.fetch(log=lambda *_: None), lambda: world._quote_one("SOX", 2),
             lambda: world._bars("^SOX", "1mo", "1d"), lambda: income.fetch_us(["SPY"]), lambda: usd._get("SPY", {}), lambda: FD.yahoo_tw_quotes(["tse_2330.tw"]),
             lambda: FD.yahoo_chart_quotes(["tse_2330.tw"]), lambda: daily_data.fetch_watch("US", "SPY AAPL")]
    for f in calls:
        try:
            f()
        except Exception as e:  # noqa: BLE001
            assert isinstance(e, NS.SourceDisabled), e
    assert flash and morning and overnight and sync
    assert [f.name for f in FD.make_feeds("KEY", "fugle,yahoo_tw,yahoo")] == ["fugle"]
    assert not [u for u in seen if "yahoo" in u]                                             # 預設狀態下，對 Yahoo 的請求數＝0
    NS.set_consent("yahoo", True, "2026-12-22 10:00")
    assert NS.source_ok("yahoo")
    with pytest.raises(Exception):
        NS.yahoo_chart("2330.TW", {})
    assert [u for u in seen if "yahoo" in u]
    monkeypatch.setenv("KOSTO_YAHOO", "0")
    assert not NS.source_ok("yahoo")


def test_every_yahoo_call_site_is_guarded_and_registered():
    reg = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))["sources"]
    hosts = {h for r in reg for h in r["hosts"]}
    assert {"query1.finance.yahoo.com", "query2.finance.yahoo.com", "tw.stock.yahoo.com", "mis.twse.com.tw", "api.fugle.tw"} <= hosts
    for p in [*(ROOT / "kosto").rglob("*.py"), ROOT / "app.py"]:
        s = p.read_text(encoding="utf-8")
        if ("YAHOO +" in s or "HOSTS[" in s or "in HOSTS" in s or "{YTW}" in s) and "def " in s:
            assert "guard(\"yahoo\")" in s or "source_ok(\"yahoo\")" in s, p


# ================================================================ 6. 畫面：只有一個出口
def test_all_buy_prompts_go_through_one_gate():
    assert APP.count("def prompt(") == 1 and APP.count("def quote_gate(") == 1
    for w in ("名單卡", "現在最值得買", "盯盤", "個股診斷"):
        assert f'"{w}")' in APP or f'"{w}", g["ttl"])' in APP
    assert "現在可以投資" not in APP and "可以買進（第" not in APP and "不論有沒有人看畫面；" not in APP


def test_best_quote_blank_price_path_and_ttl():
    now = pd.Timestamp("2026-12-21 10:00:00", tz="Asia/Taipei")
    q = {**row(10, 5, 3, now=now.timestamp()), "date": "20261221", "time": "09:59:50", "prev": 2090.0}
    b = IDY.best_quote(q, None, 2090.0, 0.0, "2026-12-18", today=now)
    assert b["live"] and b["verdict"] == "review" and b["ttl"] == pytest.approx(15) and b["px_ttl"] == pytest.approx(110)
    b = IDY.best_quote({**q, "trade_ts": now.timestamp() - 300}, None, 2090.0, 0.0, "2026-12-18", today=now)
    assert not b["live"] and np.isnan(b["px"]) and b["px_last"] == 2100 and b["label"].startswith("近期無成交・最後成交 09:55:00")
    from kosto import ui
    assert ui.price(b["px"]) and "提示已到期" in ui.expiring("x", 5, "提示已到期") and ui.expiring("x", 0, "off") == "<span class='kq-muted'>off</span>"
