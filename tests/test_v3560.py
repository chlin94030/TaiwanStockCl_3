"""3.56.0：研究資料晚一天（守候接力、App 怎麼知道有新資料、「整理中」和「落後」分開）；滿分 100；一檔一列的名單。"""
import datetime as dt
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import deck as DK
from kosto import facets as FA
from kosto import freshness as F
from kosto import lens as LX
from kosto import remote as RM

ROOT = Path(__file__).resolve().parents[1]
s_ = importlib.util.spec_from_file_location("fc356", ROOT / "scripts" / "fresh_check.py")
FC = importlib.util.module_from_spec(s_)
s_.loader.exec_module(FC)
TPE, HOL = FC.TPE, FC.local_holidays(2026) | FC.local_holidays(2027)


def at(d, hm):
    return dt.datetime(*map(int, d.split("-")), *map(int, hm.split(":")), tzinfo=TPE)


def state(px, inst=None, mg=None, seal=None, relay=None):
    return {"complete": True, "research": {"last_date": "2026-12-22", "data_date": px}, "latest": {"institutional": inst or px, "margin": mg or px}, "seal": {"official": seal or px}, "relay": relay}


# ------------------------------------------------------------------ 守候
def test_pending_walks_through_price_institutions_margin_and_seal():
    n = lambda st, d, hm: FC.pending(st, at(d, hm), HOL)                                             # noqa: E731
    y, t = "2026-12-29", "2026-12-30"
    assert n(state(y), t, "11:59") is None                                                          # 中午以前沒有事做
    assert n(state(y), t, "13:00")[0] == "price" and n(state(y), t, "13:00")[3] == at(t, "14:45")
    assert n(state(t, y, y, y), t, "15:10")[0] == "institutional" and n(state(t, t, y, y), t, "17:00")[0] == "margin"
    assert n(state(t, t, t, y), t, "22:00")[0] == "seal" and n(state(t, t, t, t), t, "23:30") is None
    assert n(state(t, t, t, y), "2026-12-31", "01:00")[:3:2] == ("seal", dt.date(2026, 12, 30))       # 過了午夜還是在忙前一天
    assert n(state(y), "2026-12-31", "09:00") is None
    assert n(state("2026-12-24"), "2026-12-25", "15:00") is None and n(state("2026-12-24"), "2026-12-26", "15:00") is None      # 休市與週末不守
    st = state(t, t, t)
    st.pop("seal")
    assert n(st, t, "23:30") is None                                                                # 舊狀態檔沒有封存欄位：不守封存


class World:
    """假的一天：時間、證交所公布時間、GitHub 上其他執行、每日流程跑多久。"""

    def __init__(self, start, day="2026-12-30", pub=None, st=None):
        self.t, self.day, self.st = at(day, start), day, st or state("2026-12-29")
        self.pub = {"price": "14:52", "institutional": "16:08", "margin": "21:12", "seal": "23:00"} | (pub or {})
        self.busy, self.hand, self.runs, self.asked = 0, 0, [], 0

    def ask(self, kind, d):
        self.asked += 1
        p = self.pub[kind]
        return None if p == "blocked" else self.t >= at(self.day, p) if p else False

    def sleep(self, s):
        assert s > 0
        self.t += dt.timedelta(seconds=s)

    def handed(self):
        self.hand += 1
        return True

    def once(self, event="workflow_dispatch"):
        return FC.wait(lambda: self.st, lambda: self.t, self.sleep, event, HOL, self.ask, lambda: self.busy, self.handed, lambda x: None)

    def work(self, minutes=25):
        """每日流程跑完：這時候已經公布的都進來了；寫狀態檔與接力。"""
        t0 = self.t
        self.t += dt.timedelta(minutes=minutes)
        d = self.day
        ok = lambda k: self.pub[k] not in (None, "blocked") and t0 >= at(d, self.pub[k])                # noqa: E731
        o = self.st
        px = d if ok("price") else o["research"]["data_date"]
        new = state(px, d if ok("institutional") else o["latest"]["institutional"], d if ok("margin") else o["latest"]["margin"], d if t0 >= at(d, "23:00") and ok("margin") else o["seal"]["official"])
        new["relay"] = FC.tally(new, o.get("relay"), self.t, HOL)
        self.st = new
        self.runs.append((t0.strftime("%H:%M"), self.t.strftime("%H:%M"), px))


@pytest.fixture()
def whole_gap(monkeypatch):
    """v3.58.0 起只守公布前 60 分鐘（RC23-A 第 08 項：空等太多）。接力的機制沒變，這兩項把守候範圍開回整段空檔來測；新的範圍在 tests/test_v3580.py。"""
    monkeypatch.setattr(FC, "NEAR", {k: 1e9 for k in FC.NEAR})
    monkeypatch.setattr(FC, "WAIT_MAX", 320 * 60)


def test_one_trigger_after_noon_is_enough_for_the_whole_day(whole_gap):
    """以前每一段都要等 GitHub 再觸發一次。現在一天只觸發一次（13:40），四段全部自己接上，每一段都在公布後 5 分鐘內開始。"""
    w = World("13:40")
    for _ in range(8):
        skip, why = w.once("schedule" if not w.runs else "workflow_dispatch")
        if skip:
            break
        w.work()
    assert skip and "都到齊" in why
    starts = [r[0] for r in w.runs]
    assert len(starts) == 4 and starts[0] <= "14:57" and starts[1] <= "16:13" and "21:12" <= starts[2] <= "21:17" and "23:00" <= starts[3] <= "23:05"
    assert w.runs[0][2] == "2026-12-30" and w.st["seal"]["official"] == "2026-12-30"
    old = lambda hm, st: FC.decide(st, at("2026-12-30", hm), HOL)[0]                                 # noqa: E731
    assert old("13:40", state("2026-12-29")) is True                                                # 3.55.0：同一次觸發看一眼就結束，整晚沒有第二次就整晚是昨天的資料


def test_a_long_wait_hands_over_before_github_stops_the_job(whole_gap):
    w = World("16:20", st=state("2026-12-30", "2026-12-30", "2026-12-29", "2026-12-29"), pub={"margin": "23:50"})
    FC_GRACE = dict(FC.GRACE)
    try:
        FC.GRACE["margin"] = 600
        skip, why = w.once()
    finally:
        FC.GRACE.update(FC_GRACE)
    assert skip and "接著守" in why and w.hand == 1 and w.t <= at("2026-12-30", "21:41")


def test_two_runs_never_fight_and_a_stuck_source_stops_the_loop():
    w = World("15:00")
    w.busy = 1
    t0 = w.t
    assert w.once("schedule")[0] is True and w.t == t0                                                # 定時觸發看到有人在守：馬上結束
    assert w.once()[0] is True and (w.t - t0).total_seconds() <= FC.YIELD + 20                       # 接力的讓前一輪收尾，最多等 5 分鐘
    w = World("15:00", pub={"price": None})                                                           # 臨時休市、來源壞掉：一直說沒有
    n = 0
    while n < 20:
        skip, why = w.once()
        if skip:
            break
        w.work(5)
        n += 1
    assert skip and "先停手" in why and n == FC.TRIES
    b = World("15:00", pub={"price": "blocked"})
    assert b.once()[0] is False and at("2026-12-30", "15:05") <= b.t <= at("2026-12-30", "15:10")       # 連不上就看時間


def test_waiting_only_happens_on_public_repos_in_github(monkeypatch):
    pub, prv = (lambda p, b=None: {"private": False}), (lambda p, b=None: {"private": True})
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    assert FC.may_wait(pub) is False
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert FC.may_wait(pub) is True and FC.may_wait(prv) is False and FC.may_wait(lambda p, b=None: None) is False
    sent = []
    api = lambda p, b=None: sent.append((p, b)) or ({"private": False} if p == "" else {})              # noqa: E731
    assert "下一輪" in FC.handoff(state("2026-12-29"), at("2026-12-30", "15:30"), HOL, api)
    assert sent[-1][0].endswith("/dispatches") and sent[-1][1]["inputs"] == {"mode": "auto", "check": "true"}
    assert FC.handoff(state("2026-12-30"), at("2026-12-30", "23:30"), HOL, api) == ""
    assert FC.handoff(state("2026-12-29", relay={"key": "x", "n": FC.TRIES}), at("2026-12-30", "15:30"), HOL, api) == ""


def test_older_counts_only_earlier_unfinished_runs(monkeypatch):
    monkeypatch.setenv("GITHUB_RUN_ID", "50")
    r = {"workflow_runs": [{"id": 60, "status": "queued"}, {"id": 50, "status": "in_progress"}, {"id": 40, "status": "in_progress"}, {"id": 30, "status": "completed"}, {"id": 20, "status": "queued", "created_at": "2026-12-01T00:00:00Z"}]}
    assert FC.older(lambda p: r) == 1 and FC.older(lambda p: None) is None


def test_published_reads_the_small_twse_files_and_never_guesses():
    d = dt.date(2026, 12, 30)
    assert FC.published("price", d, lambda u: {"data": [["115/12/29", 1], ["115/12/30", 1]]}) is True
    assert FC.published("price", d, lambda u: {"data": [["115/12/29", 1]]}) is False
    assert FC.published("institutional", d, lambda u: {"stat": "OK", "data": [["外資", 1]]}) is True
    assert FC.published("margin", d, lambda u: {"stat": "很抱歉，沒有符合條件的資料!"}) is False
    assert FC.published("margin", d, lambda u: {"stat": "OK", "tables": [{"data": []}]}) is False
    assert FC.published("margin", d, lambda u: "<html>") is None and FC.published("seal", d) is True

    def boom(u):
        raise OSError
    assert FC.published("price", d, boom) is None


def test_the_workflow_already_gives_the_check_what_it_needs():
    """不用改流程檔：init 沒有自己的時間上限（GitHub 預設 6 小時），有權杖，而且可以啟動流程。"""
    import yaml
    y = yaml.safe_load((ROOT / ".github" / "workflows" / "pipeline.yml").read_text(encoding="utf-8"))
    ini = y["jobs"]["init"]
    assert "timeout-minutes" not in ini and FC.WAIT_MAX < 350 * 60 and y["permissions"]["actions"] == "write"
    st = next(x for x in ini["steps"] if x.get("id") == "fresh")
    assert "GH_TOKEN" in st["env"] and "fresh_check.py" in st["run"]
    last = y["jobs"]["finish"]["steps"][-1]
    assert "RUN_STARTED" in last["env"] and "GH_TOKEN" in last["env"] and "progress --write" in last["run"]


# ------------------------------------------------------------------ 整理中 ≠ 落後
def test_stage_separates_waiting_from_late():
    s = lambda t, d: F.stage(pd.Timestamp(t), d)                                                      # noqa: E731
    assert s("2026-12-30 13:06", "2026-12-29") == "fresh"                                            # 使用者的截圖：盤中看到 12/29 是正確的
    assert s("2026-12-30 22:36", "2026-12-29") == "wait"                                             # 使用者的截圖：3.55.0 在這裡寫「今日排名暫停」
    assert s("2026-12-31 00:10", "2026-12-29") == "wait" and s("2026-12-31 00:31", "2026-12-29") == "late"
    assert s("2026-12-30 13:29", "2026-12-28") == "late" and s("2026-12-31 09:00", "2026-12-30") == "fresh"
    assert s("2026-12-26 12:00", "2026-12-24") == "fresh" and s("2026-12-28 13:40", "2026-12-24") == "wait"
    assert F.expected_data_day(pd.Timestamp("2026-12-30 22:36")) == pd.Timestamp("2026-12-30")           # 燈號仍然寫「應到 12/30」
    x = F.steps(pd.Timestamp("2026-12-30 17:00"), "2026-12-30", {"institutional": "2026-12-30", "margin": "2026-12-29"}, "2026-12-29")
    assert [q["state"] for q in x] == ["ok", "ok", "next", "next"] and x[2]["at"] == "21:00"


def test_asset_mark_does_not_use_the_api_quota(monkeypatch):
    calls = []

    class R:
        def __init__(self, code, loc=""):
            self.status_code, self.headers = code, {"Location": loc}
    hop = {"https://github.com/a/old/releases/download/t/b.npz": R(301, "https://github.com/a/new/releases/download/t/b.npz"),
           "https://github.com/a/new/releases/download/t/b.npz": R(302, "https://release-assets.githubusercontent.com/github-production-release-asset/1/abc-123?sig=x&se=9")}
    monkeypatch.setattr(RM.requests, "head", lambda u, **k: calls.append(u) or hop.get(u, R(404)))
    monkeypatch.setattr(RM.requests, "get", lambda *a, **k: pytest.fail("用到 API 額度"))
    assert RM.asset_mark("a/old", "t", "b.npz") == "abc-123" and len(calls) == 2
    monkeypatch.setattr(RM, "release_info", lambda *a: {"assets": {"b.npz": {"updated_at": "Z"}}})
    assert RM.asset_mark("priv/x", "t", "b.npz", "tok") == "Z"                                        # 私人 repo 才查 API


def test_timing_does_not_count_the_wait():
    j = {"jobs": [{"name": "data (price)", "started_at": "2026-12-30T06:53:00Z", "completed_at": "2026-12-30T06:54:00Z"}]}
    x = F.run_timing(j, "2026-12-30T05:40:00Z", "13,43 7-11 * * 1-5", "schedule", {}, pd.Timestamp("2026-12-30T07:20:00Z"))
    assert x["waited_min"] == 73 and x["started"] == "12/30 14:53" and x["total_min"] == 27.0


# ------------------------------------------------------------------ 滿分 100
def det(*xs):
    fs = ("t_rs120", "f_rev_rel", "f_ep", "t_lowvol")
    return [{"factor": f, "zh": f, "coef": c, "contrib": c * (p - .5), "pct": p} for f, (c, p) in zip(fs, xs)]


def test_score_is_the_weighted_average_percentile_out_of_100():
    p = FA.points(det((.5, .9), (.3, .8), (.15, .7), (.05, .4)))
    assert p["s100"] == pytest.approx(100 * (.5 * .9 + .3 * .8 + .15 * .7 + .05 * .4))
    assert p["s100"] == pytest.approx(50 + sum(p[k] for k in FA.BLOCKS))                              # 50 加上各面加減分還是等於總分
    assert FA.points(det((.5, 1), (.5, 1)))["s100"] == 100 and FA.points(det((.5, 0), (.5, 0)))["s100"] == 0 and FA.points([])["s100"] == 50
    a, b = FA.points(det((.5, .9), (.3, .8), (.2, .5))), FA.points(det((.5, .92), (.3, .6)))              # 有缺項的那一檔不會因為少一項就被放大：名次照舊
    assert (a["total"] > b["total"]) == (a["s100"] > b["s100"])


def R(n, tech=20.0, pos=90.0, sector="航運業", bad=-.07):
    p = {**{k: 0.0 for k in FA.BLOCKS}, "tech": tech, "fund": 10.0, "calm": -1.0}
    p |= {"total": tech + 9, "k": 1.0, "s100": 50 + tech + 9}
    return {"rank": n, "t": f"26{n:02d}", "name": f"公司{n}", "sector": sector, "pos": {"tech": pos, "fund": 75.0, "value": 83.0, "chip": 66.0, "calm": 50.0}, "pts": p, "px": "261.0", "chg": "", "pct": .0215, "spark": np.arange(60.0),
            "say": {"tech": "半年比 0050 多漲 50 個百分點；離一年高點 3%", "fund": "11 月營收年增 84%；連 8 個月成長", "value": "本益比 7.1 倍", "chip": "外資買超", "calm": "平穩"}, "care": ["同產業 3 檔"], "ind": {k: [] for k in FA.FACETS},
            "detail": [], "wrong": [], "line": "", "tag": {"cost": {"pct": .0069, "total": 1, "amount": 1, "fee": 0, "tax": 0, "spread": 0, "impact": 0}, "swing": {"H": 5, "bad": bad, "q25": 0, "q75": 0, "mdd": .3}}}


def test_board_is_one_short_row_per_stock_with_details_folded():
    rs = [R(1), R(2, 18), R(3, 15, sector="半導體業")]
    sh = {"tech": .5, "fund": .4, "value": .1, "chip": 0.0, "calm": 0.0}
    h = LX.board(rs, sh, days=5)
    assert h.count("<details class='lx-r'>") == 3 and "滿分 100" in h and "aria-label='總分 79，滿分 100'" in h
    first = h[h.index("<details class='lx-r'>"):h.index("</summary>")]
    assert "公司1" in first and "79</text>" in first and "半年比 0050 多漲 50 個百分點；11 月營收年增 84%" in first and "離一年高點" not in first
    assert "來回成本" not in first and "同產業 3 檔" not in first and "同產業 3 檔" in h                     # 其他都要點開才看到
    assert first.count("<li class='k-") == 4 and "k-chip md ref" in first                              # 沒有直接加分的那一面畫成空心
    assert "平均 50" in h and "＝ 79 分" in h and not re.search("推薦|必買", h)
    assert LX.board([]) == "" and LX.headline(rs, "短線") == "短線研究名單 <span class='nb'>3 檔</span>"                    # v3.58.0：標題不再用最高分的股票（RC23-B 7.1：和可新增 0% 互相打架）


def test_plane_and_common_show_concentration():
    rs = [R(i, 20 - i, bad=-.05 - .01 * i) for i in range(1, 7)] + [R(7, 5, sector="半導體業"), R(8, 3, sector="電機機械")]
    s = LX.plane(rs, 5, -.05)
    assert s.count("<circle") == 8 and "0050" in s and "公司8" in s and s.count("class='n'") == 8
    c = LX.common(rs, {"tech": 1.0})
    assert "航運業占 6／8 檔，會一起漲跌，不算分散" in c and c.count("<i title=") == 8
    assert LX.plane(rs[:2], 5) == ""


def test_labels_do_not_sit_on_each_other():
    pts = [(100, 100, "長榮"), (108, 104, "萬海"), (103, 112, "陽明"), (300, 60, "台積電")]
    out = LX._place(pts, 560, 330, 13)
    box = []
    for (_, _, s), (x, y, an) in zip(pts, out):
        w = 13 * len(s)
        x0 = x - (w if an == "end" else w / 2 if an == "middle" else 0)
        box.append((x0, y - 11, x0 + w, y))
    for i, a in enumerate(box):
        for b in box[i + 1:]:
            assert not (a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3])


def test_css_follows_the_house_rules():
    assert LX.CSS.count("{") == LX.CSS.count("}") and not re.search(r"font-weight:(650|7[05]0|800|900)|border-radius:14px", LX.CSS)
    assert "stToolbarActionButton" in LX.CSS and "stToolbarActions" in LX.CSS                          # 手機：右下角「Manage app」不再蓋住底部選單
    assert "滿分 100" in DK.legend()
    assert json.loads((ROOT / "kosto" / "release.json").read_text(encoding="utf-8"))["version"]


def test_flow_cycle_and_money_tiles():
    st = F.steps(pd.Timestamp("2026-12-30 22:36"), "2026-12-29", {"institutional": "2026-12-29", "margin": "2026-12-29"}, "2026-12-29")
    h = LX.flow(st)
    assert "12/30 的資料" in h and h.count("class='run'") == 3 and h.count("class='next'") == 1 and "收盤價" in h
    assert "12/29 已定版" in re.sub("<[^>]+>", "", LX.flow(F.steps(pd.Timestamp("2026-12-30 09:00"), "2026-12-29", {"institutional": "2026-12-29", "margin": "2026-12-29"}, "2026-12-29")))
    assert "今晚換" in LX.cycle(5, 5, "12/30", True) and "再 <b>2</b> 個交易日" in LX.cycle(3, 5, "01/04")


# ------------------------------------------------------------------ 真的把每日流程最後一步跑一次（接一個假的 GitHub）
def test_write_status_really_asks_github_for_the_next_round(tmp_path, monkeypatch):
    import http.server
    import threading

    import cli
    import kosto.build as KB
    got = []

    class H(http.server.BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def out(self, c, b=b""):
            self.send_response(c)
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self.out(200, json.dumps({"private": False} if self.path == "/repos/a/b" else {"workflow_runs": []}).encode())

        def do_POST(self):
            got.append((self.path, json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.out(204)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        monkeypatch.setenv("no_proxy", "127.0.0.1")
        for k, v in {"GITHUB_ACTIONS": "true", "GH_TOKEN": "x", "GITHUB_REPOSITORY": "a/b", "GITHUB_API_URL": f"http://127.0.0.1:{srv.server_port}", "GITHUB_REF_NAME": "main", "RUN_STARTED": "2026-12-30T07:00:00Z", "RUN_EVENT": "schedule"}.items():
            monkeypatch.setenv(k, v)
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr(cli, "latest_dates", lambda cfg: {"price": "2026-12-30", "institutional": "2026-12-29", "margin": "2026-12-29"})
        monkeypatch.setattr(KB, "progress", lambda cfg: {"complete": True, "percent": 1.0, "groups": {}, "blocked": {}})
        said = []
        monkeypatch.setattr(cli, "log", lambda m, *a, **k: said.append(str(m)))
        real = cli.fresh_check

        def fake_now():                                                                                 # 只換掉「現在幾點」，其他都是真的
            m = real()

            class D(dt.datetime):
                @classmethod
                def now(cls, tz=None):
                    return at("2026-12-30", "16:50") if tz is not None else dt.datetime(2026, 12, 30, 16, 50)
            m.dt = type("X", (), {**{k: getattr(dt, k) for k in ("date", "timedelta", "timezone", "time")}, "datetime": D})
            return m
        monkeypatch.setattr(cli, "fresh_check", fake_now)
        p = tmp_path / "status" / "status.json"
        p.parent.mkdir()
        p.write_text(json.dumps({"research": {"last_date": "2026-12-22", "data_date": "2026-12-30"}}), encoding="utf-8")
        st = cli.write_status({}, str(p), {"stage": "done"})
        assert got == [("/repos/a/b/actions/workflows/pipeline.yml/dispatches", {"ref": "main", "inputs": {"mode": "auto", "check": "true"}})], said
        assert st["relay"]["key"] == "2026-12-30|institutional" and st["relay"]["n"] == 1 and any("已請 GitHub 開下一輪" in x for x in said)
        assert not any("沒有成功" in x for x in said)
        cli.write_status({}, str(p), {"stage": "done"})
        assert json.loads(p.read_text(encoding="utf-8"))["relay"]["n"] == 2                                # 同一樣東西一直沒來：記第幾輪
        for _ in range(6):
            cli.write_status({}, str(p), {"stage": "done"})
        assert len(got) == FC.TRIES - 1                                                                  # 到上限就停，不會一直開
    finally:
        srv.shutdown()
        srv.server_close()


def test_no_name_is_used_without_being_defined():
    """3.56.0 發版前抓到：cli.py 的接力用了沒有匯入的 pd，又被 except 吞掉。這裡逐檔查「用到、但哪裡都沒定義」的名字。"""
    import builtins
    import symtable
    bad = []
    for f in sorted([*ROOT.glob("*.py"), *(ROOT / "kosto").rglob("*.py"), *(ROOT / "scripts").glob("*.py")]):
        src = f.read_text(encoding="utf-8")
        if re.search(r"^\s*from \S+ import \*", src, re.M):
            continue
        top = symtable.symtable(src, str(f), "exec")
        known = {s.get_name() for s in top.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()} | set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__"}
        stack, made = [top], set()
        while stack:
            t = stack.pop()
            made |= {s.get_name() for s in t.get_symbols() if s.is_declared_global() and s.is_assigned()}
            stack += t.get_children()
        stack = [top]
        while stack:
            t = stack.pop()
            bad += [f"{f.name}:{t.get_lineno()} {t.get_name()} {s.get_name()}" for s in t.get_symbols() if s.is_referenced() and s.is_global() and not s.is_parameter() and not s.is_assigned() and s.get_name() not in known | made]      # symtable 把名叫 top 的函式誤認成模組，參數要另外排除
            stack += t.get_children()
    assert not bad, bad


def test_steps_never_show_an_older_day_than_the_data_in_hand():
    n = pd.Timestamp("2026-10-27 08:03")
    x = F.steps(n, "2026-10-23", {"institutional": "2026-10-23", "margin": "2026-10-23"}, "2026-10-23")      # 日曆上 10/23 休市（示範用的合成資料有這一天）
    assert {str(i["day"].date()) for i in x} == {"2026-10-23"} and all(i["done"] for i in x)
    y = F.steps(pd.Timestamp("2026-12-30 22:36"), "2026-12-29", {}, "2026-12-29")
    assert str(y[0]["day"].date()) == "2026-12-30" and not y[0]["done"]


# ------------------------------------------------------------------ 送審前補上（3.56.0 的程式不變）：這兩項原本只在對照表寫「有測試」
@pytest.mark.parametrize("day,hm,have,late", [("2026-12-30", "15:00", "2026-12-29", True), ("2026-12-30", "20:59", "2026-12-29", True), ("2026-12-30", "15:00", "2026-12-30", False),
                                              ("2026-12-30", "12:59", "2026-12-29", False), ("2026-12-30", "21:00", "2026-12-29", False), ("2026-12-25", "15:00", "2026-12-24", False)])
def test_a_manual_run_gives_way_until_todays_price_is_in(monkeypatch, day, hm, have, late):
    """上傳新版或手動執行：交易日下午今天的收盤價還沒進來，就先不算一兩個小時的選用研究；進來了、太早、太晚、休市日都照常算。"""
    import cli

    class D(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return at(day, hm)
    monkeypatch.setenv("KOSTO_DEFER_EXTRAS", "0")
    monkeypatch.setattr(dt, "datetime", D)
    assert cli.defer_extras({"data_status": {"price": have, "complete": True}}) is late


def test_when_the_state_cannot_be_judged_the_app_stays_paused():
    import ast
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    node = next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == "paused")
    out = {}
    for name, gate in (("壞掉", lambda: 1 / 0), ("落後", lambda: {"mode": "stop"}), ("整理中", lambda: {"mode": "wait"}), ("可看", lambda: {"mode": "observe"})):
        env = {"front_gate": gate}
        exec(ast.get_source_segment(src, node), env)
        out[name] = env["paused"]()
    assert out == {"壞掉": True, "落後": True, "整理中": True, "可看": False}
