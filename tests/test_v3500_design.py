"""3.50.0 介面與跨頁一致：牽繩小圖、研究短評、名單重點、整合候選都要對得上同一份資料；過期就暫停；每一頁屬於一個區；兩個指標分開。"""
import ast
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import briefs as BR, desk as DK, gauges as GA, leash as LS, mag, morning as MG, note as NT, openers as OPN, plates as PL, ta as TA

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u2604\u260E-\u26FF]")


def const(name: str):
    """從 app.py 取出一個寫死的常數（不啟動 Streamlit）。"""
    for n in ast.parse(APP).body:
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == name for t in n.targets):
            return ast.literal_eval(n.value)
    raise KeyError(name)


def fn(name: str, env: dict):
    """單獨執行 app.py 裡的一個純函式。"""
    for n in ast.parse(APP).body:
        if isinstance(n, ast.FunctionDef) and n.name == name:
            exec(compile(ast.Module([n], []), name, "exec"), env)                                          # noqa: S102
            return env[name]
    raise KeyError(name)


@pytest.fixture(scope="module")
def B():
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp())
    s = Store(d)
    write_demo(s, 60, 9, start="2020-01-02", end="2023-06-30", world=True, holders=True, fin=True)
    cfg = load_config(overrides={"data": {"dir": str(d)}, "research": {"start": "2021-06-01"}, "pools": {"sizes": [30], "rules": ["ADV", "MCAP"]}})
    return build_bundle(build_panel(s), cfg, log=lambda *_: None)


# ------------------------------------------------------------------ 同一個數字，每一頁都一樣
def test_note_leash_and_adjusted_close_agree_with_total_returns(B):
    """3.49.9 的研究短評把價格乘上參考價（等於價格平方），離均線與漲幅大約變成兩倍。這裡用三條獨立路徑互相核對：研究短評、牽繩小圖、每日報酬。"""
    a, n = B.a, 0
    adj = TA.adj_close(B)
    for j in range(len(B.tickers)):
        r = np.nan_to_num(np.asarray(a["R"][:, j], float))
        k = np.flatnonzero(np.isfinite(np.asarray(a["Q_C"][:, j], float)))
        if len(k) < 300 or not np.asarray(a["TRADE"][-1])[j]:
            continue
        nav = np.cumprod(1 + r)
        x = NT.numbers(B, j)
        want = nav[-1] / nav[-240:].mean() - 1
        assert x["d240"] == pytest.approx(want, abs=2e-6)
        assert LS.from_returns(r) == pytest.approx(want, abs=2e-6)
        assert LS.deviation(adj[:, j]) == pytest.approx(want, abs=2e-4)
        assert x["r20"] == pytest.approx(nav[-1] / nav[-21] - 1, abs=2e-6) and x["r120"] == pytest.approx(nav[-1] / nav[-121] - 1, abs=2e-6)
        assert x["high"] == pytest.approx(nav[-1] / nav[-252:].max() - 1, abs=2e-6)
        n += 1
    assert n >= 30


def test_adjusted_close_removes_ex_dividend_drops_but_keeps_the_last_price(B):
    q, adj = np.asarray(B.a["Q_C"], float), TA.adj_close(B)
    assert adj.shape == q.shape
    last = np.isfinite(q[-1])
    assert np.allclose(adj[-1][last], q[-1][last], rtol=1e-6)
    for j in np.flatnonzero(last)[:20]:
        c = adj[:, j]
        r = np.asarray(B.a["R"][-len(c):, j], float)
        ok = np.isfinite(c[1:]) & np.isfinite(c[:-1]) & np.isfinite(r[1:])
        assert np.nanmax(np.abs((c[1:] / c[:-1] - 1 - r[1:])[ok])) < 2e-3


# ------------------------------------------------------------------ 牽繩
def test_leash_needs_a_full_240_days_and_says_so():
    px = np.linspace(100, 160, 240)
    assert LS.deviation(px) == pytest.approx(160 / px.mean() - 1)
    assert LS.deviation(px[1:]) is None and LS.from_returns(np.zeros(500), listed=100) is None
    assert "不滿 240 日" in LS.glyph(None) and "不滿 240 日" in LS.say(None)


def test_leash_glyph_uses_one_scale_and_marks_out_of_range_instead_of_clipping_silently():
    x = lambda h: float(re.search(r"<circle cx='([\d.]+)'", h)[1])                                         # noqa: E731
    a, b, c = (x(LS.glyph(d)) for d in (-.2, 0.0, .2))
    assert b - a == pytest.approx(c - b, abs=.11) and a < b < c
    hi, lo = LS.glyph(1.5), LS.glyph(-.7)
    assert "<circle" not in hi and "<circle" not in lo and "+150%" in hi and "-70%" in lo and "l9 5.5" in hi and "l-9 5.5" in lo
    assert not re.search("var\\(--(up|dn)\\)|#d3262f|#12804a", hi + lo)                                    # 位置不是漲跌，不用紅綠
    assert "aria-label='在 240 日均線上方 20.0%'" in LS.glyph(.2)


def test_wordmark_rises_above_the_line_and_sinks_below_it():
    y = lambda d: float(re.search(r"translateY\((-?[\d.]+)px\)", LS.mark(d))[1])                           # noqa: E731
    assert y(.10) == pytest.approx(-11) and y(-.10) == pytest.approx(11) and y(0) == 0 and y(None) == 0
    assert y(3.0) == -30 and y(-.9) == 24                                                                  # 有上下限，不會飛出刊頭
    assert "240 日均線" in LS.mark(.1) and LS.mark_note(None) == "" and "+10.0%" in LS.mark_note(.1)


# ------------------------------------------------------------------ 名單重點與並排比較
D1 = [{"factor": "t_rs120", "zh": "相對0050強度（120日）", "contrib": .10}, {"factor": "f_rev_rel", "zh": "營收年增率相對同業", "contrib": .05}, {"factor": "t_lowidio", "zh": "低特異波動(反向)", "contrib": -.03}]
D2 = [{"factor": "t_rs120", "zh": "相對0050強度（120日）", "contrib": .02}, {"factor": "f_rev_rel", "zh": "營收年增率相對同業", "contrib": .08}, {"factor": "t_lowidio", "zh": "低特異波動(反向)", "contrib": .01}]


def test_rank_moves_never_invent_a_previous_list():
    assert BR.moves(["a", "b", "c"], ["b", "a", "x"]) == {"a": "上升 1", "b": "下降 1", "c": "新進"}
    assert BR.moves(["a"], ["a"]) == {"a": "持平"} and BR.moves(["a", "b"], []) == {"a": "", "b": ""}


def test_cards_always_show_the_counter_evidence_and_missing_data():
    h = BR.cards([{"t": "2330", "name": "甲", "sector": "半導體", "w": .2, "d": .1, "mv": "新進", "detail": D1, "missing": 1}, {"t": "2317", "name": "乙", "sector": "電子", "w": .1, "d": None, "mv": "", "detail": D2, "missing": 0}], "待證 0／12 份")
    assert h.count("反證") == 2 and "低特異波動 <u>-0.030</u>" in h and "模型內沒有扣分項；不代表沒有風險" in h
    assert "2／3 項有值" in h and "3／3 項有值" in h and h.count("待證 0／12 份") == 2 and "20%" in h
    assert "（120日）" not in h and BR.cards([], "x") == ""


def test_compare_uses_one_ruler_and_prints_signs():
    rows = [{"t": "1", "name": "甲", "rank": 1, "d": .1, "detail": D1, "w": .2}, {"t": "2", "name": "乙", "rank": 2, "d": .3, "detail": D2, "w": .1}]
    h = BR.compare(rows)
    w = [float(x) for x in re.findall(r"width:([\d.]+)%'", h)]
    v = [abs(float(x)) for x in re.findall(r"<u>([+-][\d.]+)</u>", h)]
    assert len(w) == len(v) and max(w) == 50 and all(a == pytest.approx(b / max(v) * 50, abs=.06) for a, b in zip(w, v))
    assert f"<strong>{sum(x['contrib'] for x in D1):+.3f}</strong>" in h and f"<strong>{sum(x['contrib'] for x in D2):+.3f}</strong>" in h
    assert BR.compare(rows[:1]) == ""


def test_versus_counts_only_real_overlap():
    h = BR.versus([{"t": "1", "name": "a"}, {"t": "2", "name": "b"}], [{"t": "2", "name": "b"}, {"t": "3", "name": "c"}], "B0", "KX")
    assert "<b>1</b><span>檔相同" in h and h.count("class='diff'") == 2 and h.count("class='same'") == 2


# ------------------------------------------------------------------ 資料品質與模型信心分開
def test_data_quality_never_hides_a_failure_behind_passes():
    ok = GA.dq("2026-12-24", "2026-12-24", {"price": "2026-12-24", "institutional": "2026-12-24", "margin": "2026-12-24", "valuation": "2026-12-24"}, {"final": True}, False, {"saved": "x"}, {"bench_bad_days": 0}, {"ok": True, "text": "上次異地備份距今 3 天"})
    assert ok["ok"] == ok["n"] == 7 and ok["why"] == ""
    bad = GA.dq("2026-10-23", "2026-12-24", {"price": "2026-10-23", "institutional": "2026-10-23", "margin": "2026-10-22", "valuation": "2026-10-23"}, {"final": True}, True, {"saved": "x"}, {"bench_bad_days": 2}, {"ok": False, "text": "還沒有異地備份的紀錄"})
    assert bad["ok"] == 2 and "應該要有 12/24" in bad["why"] and "%" not in bad["text"]
    un = GA.dq("2026-12-24", None, None, None, None, None, None, None)
    assert un["ok"] == 0 and un["unknown"] == 7                                                            # 不知道不算過


def test_model_confidence_waits_for_the_checkpoint_and_stop_wins():
    row = lambda n, cap, state="延長觀察": {"n": n, "cap": {"cap": cap, "need": 12}, "kill": {"state": state}}                                                    # noqa: E731
    assert GA.mc(None)["level"] == "wait" and GA.mc(row(3, 0))["text"] == "待證 3／12"
    assert GA.mc(row(12, .05))["level"] == "low" and GA.mc(row(30, .25))["level"] == "mid" and GA.mc(row(60, .40))["level"] == "high"
    assert GA.mc(row(60, .40, "退回基準"))["level"] == "stop"


def test_gauge_page_shows_both_without_a_combined_score():
    q = GA.dq("2026-10-23", "2026-12-24", None, None, None, None, None, None)
    rows = {"mid": {"n": 0, "cap": {"cap": 0.0, "need": 12}, "kill": {"state": "還沒到檢查點"}}}
    h = GA.html(q, GA.mc(rows["mid"]), rows, {"mid": "中線"})
    assert "資料品質" in h and "模型信心" in h and "待證" in h and "沒過" in h and "不明" in h
    assert h.count("class=on") == 1 and all(f"{x:.0%}" in h for x in GA.LADDER) and "總分" not in h


def test_offsite_backup_line_round_trips_and_future_or_broken_rows_do_not_count(tmp_path):
    p = tmp_path / "o.jsonl"
    assert GA.offsite("2026-12-25", p)["days"] is None and not GA.offsite("2026-12-25", p)["ok"]
    line = GA.offsite_line(b"abc", "2026-12-01", "家裡電腦")
    p.write_text("# 說明\n" + line + "\n" + '{"date":"2026-12-20","sha256":"zz","where":"x"}\n' + GA.offsite_line(b"x", "2027-01-01", "未來") + "\n", encoding="utf-8")
    r = GA.offsite("2026-12-25", p)
    assert r["days"] == 24 and r["ok"] and r["last"]["where"] == "家裡電腦"
    assert not GA.offsite("2027-01-02", p.with_name("none"))["ok"] and GA.offsite("2026-12-25", p)["last"]["sha256"] == json.loads(line)["sha256"]
    p.write_text(line + "\n", encoding="utf-8")
    assert not GA.offsite("2027-01-02", p)["ok"] and "超過 31 天" in GA.offsite("2027-01-02", p)["text"]


def test_restore_drill_reports_missing_records_and_writes_nothing():
    from kosto import vault as VT
    now = {"picks_log": [{"date": "2026-12-01", "h": "mid"}, {"date": "2026-12-02", "h": "mid"}], "seals": [{"date": "2026-12-01"}]}
    raw = VT.pack(now, "2026-12-02", "3.50.0")
    assert GA.verify_backup(raw, now)["ok"]
    less = GA.verify_backup(raw, {"picks_log": now["picks_log"][:1], "seals": now["seals"]})
    assert not less["ok"] and "比備份少" in less["text"]
    assert not GA.verify_backup(raw[:-20], now)["ok"] and not GA.verify_backup(b"x", now)["ok"]


# ------------------------------------------------------------------ 五區、開版、過期
def test_every_page_belongs_to_exactly_one_of_five_zones():
    z, tab = const("ZONES"), const("TABBAR")
    urls = re.findall(r'url_path="(\w+)"', APP)
    flat = [k for v in z.values() for k in v]
    assert len(z) == 5 and sorted(flat) == sorted(set(urls)) and len(flat) == len(set(flat)) == 22                    # v3.54.0 多一頁「重新競爭」
    assert [t for _, t in tab] == list(z) and all(k in z[t] for k, t in tab)
    hub = const("HUB")
    assert [n for n, _ in hub] == list(z)                                                                  # 首頁最下面的目錄和選單同一套
    assert {k.split("?")[0] for _, items in hub for k, _, _ in items} == set(flat) - {"home"} and all(k.split("?")[0] in z[n] for n, items in hub for k, _, _ in items)


def test_openers_carry_one_number_the_zone_and_the_score_source():
    for k in OPN.PAGES:
        h = OPN.html(k, num=LS.number("0/12", "份", "說明"), dept="驗效")
        assert h.count("class='kq-no'") == 1 and ">驗效<" in h and ("分數來源" in h) == (k in OPN.SOURCE)
    assert "B0" in OPN.SOURCE["picks"] and "兩套規則" in OPN.SOURCE["score"] and OPN.html("lab", title="甲").count("<h1>甲</h1>") == 1
    assert "class='v lg'" in LS.number("+12.3%") and "class='v'" in LS.number("8")


def test_stale_data_turns_actions_into_a_dated_state():
    env = {"paused": lambda: True, "data_day": lambda b: pd.Timestamp("2026-10-23"), "B": None, "RES": {}, "cap_state": lambda: {"mid": {"addable": 0.0}}}      # v3.51.0 證據上限與「此刻可新增」分開（docs/v3.51.0_protocol.md 第 1c 節）
    fn("model_cap", env)
    f = fn("act_text", env)
    assert f("修正中、出現部分止穩訊號：可開始分批布局") == "10/23 當時：修正中、出現部分止穩訊號"
    env["paused"] = lambda: False
    t = f("多頭格局：照模型操作")
    assert t.startswith("多頭格局（模型待證") and "照模型操作" not in t
    env["cap_state"] = lambda: {"mid": {"addable": .05}}
    assert f("多頭格局：照模型操作") == "多頭格局：照模型操作"


def test_paused_pages_explain_themselves():
    n = const("PAUSE_NOTE")
    assert {"score", "rebound", "screens", "stock", "alloc", "etf", "live", "chain", "insight", "market", "world"} <= set(n) and all(v.endswith("。") for v in n.values())
    assert const("COVER_HEAD")["stop"] == "今日排名暫停"
    for k in ("home", "picks", "daily"):                                                                 # 這三頁自己有完整的過期版面
        assert k not in n


def test_morning_report_drops_commands_when_the_list_is_stale():
    rep = {"analysis": {"oneliner": "可以分批布局", "paragraphs": [{"title": "模型名單怎麼看", "text": "回到買進區分批"}, {"title": "昨晚美股", "text": "費半小漲"}]}, "stance": {"code": "plan", "zh": "照計畫執行", "color": "#2743d3"},
           "advice": {"conservative": [{"text": "名單回到買進區再買", "ev": "ref"}, {"text": "先看期貨", "ev": "ref"}]}, "picks": [{"ticker": "2330"}], "focus": [{"title": "追價上限", "text": "x"}]}
    keep = json.dumps(rep, ensure_ascii=False)
    out = MG.pause(rep, pd.Timestamp("2026-10-23"), 43)
    t = json.dumps(out, ensure_ascii=False, default=str)
    assert json.dumps(rep, ensure_ascii=False) == keep and "照計畫執行" not in t and "買進區" not in t and "追價" not in t and "10/23" in t and "43" in t
    assert out["picks"] == [] and "費半小漲" in t and "先看期貨" in t                                          # 市場的部分照登


@pytest.mark.parametrize("asof,now,want", [
    ("2026-10-23", "2026-12-25 10:00", True),
    ("2026-12-24", "2026-12-25 10:00", False),                                                            # 12/25 休市
    ("2026-12-24", "2026-12-28 13:00", False),                                                            # 盤中：前一個交易日就是最新
    ("2026-12-24", "2026-12-28 15:00", False),                                                            # 剛收盤，每日研究還沒跑
    ("2026-12-24", "2026-12-28 20:00", True),
    ("2026-12-28", "2026-12-28 20:00", False)])
def test_daily_desk_knows_when_its_list_expired(asof, now, want):
    assert DK.stale({"scope": "TW", "asof": asof}, pd.Timestamp(now, tz="Asia/Taipei")) is want


def test_daily_desk_renames_only_on_screen():
    assert DK.zh("產業及跨市 +1.2") == "同業動能 +1.2" and DK.zh("籌碼") == "籌碼"
    assert '"產業及跨市"' in (ROOT / "kosto" / "daily_model.py").read_text(encoding="utf-8")                  # 內部鍵不動，前瞻紀錄與手機版的識別碼才接得上
    ui = (ROOT / "mobile" / "src" / "ui.js").read_text(encoding="utf-8")
    assert "SHOW={'產業及跨市':'同業動能'}" in ui and "'產業及跨市'" in (ROOT / "mobile" / "src" / "engine.js").read_text(encoding="utf-8")


# ------------------------------------------------------------------ 手機離線版
def test_offline_file_is_built_from_the_current_sources():
    node = shutil.which("node")
    if not node:
        pytest.skip("沒有 Node")
    d = Path(tempfile.mkdtemp())
    shutil.copytree(ROOT / "mobile", d / "mobile")
    subprocess.run([node, "scripts/compose.mjs", "../out.html"], cwd=d / "mobile", check=True, capture_output=True, timeout=60)
    assert (d / "out.html").read_bytes() == (ROOT / "KOSTO_348_Offline.html").read_bytes()
    assert (d / "mobile" / "worker" / "index.js").read_bytes() == (ROOT / "mobile" / "worker" / "index.js").read_bytes()


def test_offline_version_stops_giving_prices_when_expired_and_uses_no_emoji():
    ui, css = ((ROOT / "mobile" / "src" / f).read_text(encoding="utf-8") for f in ("ui.js", "style.css"))
    assert ui.count("late()?") >= 4 and "追價上限、停損參考：資料過期，暫停" in ui and "今日排名暫停" in ui and not EMOJI.search(ui)
    assert "3.50.0 牽繩版式" in css and "border-radius:0!important" in css


# ------------------------------------------------------------------ 版面與說明文字
def test_no_price_colours_for_reasons_and_no_unsupported_return_claims():
    card = APP[APP.index("def decide_card("):APP.index("def decide_section(")]
    assert "ui.UP" not in card and "ui.DOWN" not in card
    guide = APP[APP.index("def page_guide("):APP.index("# ==", APP.index("def page_guide("))]
    assert "報酬較高" not in guide and "全股票配置" not in guide and "上限是 0%" in guide and "加入主畫面" in guide and "offsite_backup.jsonl" in guide
    assert "個股負責超額" not in APP and "因模型新增的部位上限是 0%" in APP


def test_new_figures_print_the_numbers_they_draw():
    s = PL.shift_plate([{"name": "甲", "sub": "x", "a": .47, "b": .77}, {"name": "乙", "a": None, "b": .5}], .90)
    assert "47% → 77%" in s and s.count("<circle") == 2 and PL.shift_plate([], .9) == ""
    d = pd.read_csv(ROOT / "docs" / "v3500" / "interval_stress.csv", encoding="utf-8-sig")
    assert d["舊_涵蓋率"].min() < .5 and d[d["期數"] >= 150]["新_涵蓋率"].min() >= .85


def test_us_round_six_table_matches_the_saved_study():
    from kosto.us import view as UV
    d = UV.round6()
    h = UV.round6_html(d)
    assert len(d["factors"]) == d["tests"] == 15 and h.count("不支持") == 15 - d["supported"] and all(r["factor"] in UV.R6_ZH for r in d["factors"])
    assert UV.round6_html({}) == ""


def test_one_mark_everywhere():
    """網站圖示、手機圖示、開盤報刊頭是同一個圖形：立柱、底線、繩子、圓圈。"""
    from kosto import art
    svg = (ROOT / "mobile" / "src" / "icon.svg").read_text(encoding="utf-8")
    m = art.mark(46)
    for k in ("M150 214Q214 330 300 226", "352"):
        assert k in svg and k in m
    assert (ROOT / "static" / "icon.png").read_bytes()[:4] == b"\x89PNG"


def test_layout_rules_cover_phone_and_tablet():
    for k in (".kq-bks", ".kq-cmp", ".kq-vs", ".kq-dqs", ".kq-sts", ".kq-pause", ".kq-no .v.lg"):
        assert k in mag.CSS, k
    assert mag.CSS.count("@media (max-width:760px)") >= 3


def test_validation_page_is_split_into_chapters_and_nothing_is_lost():
    """驗證頁原本一頁兩萬八千像素：分成四章；每一節都還在，而且只出現一次。"""
    b = APP[APP.index("def page_validate("):APP.index("def page_lab(")]
    ch = re.findall(r'\(\("現況".*?\)\)', APP[APP.index("CHAPTERS = ("):APP.index("def page_validate(")], re.S)[0]
    assert re.findall(r'\("([^"]{2,4})", "', ch) == ["現況", "研究證據", "歷史體檢", "歷年檢驗"]
    part = re.split(r"\n    with (?:now|proof|check|past):\n", b)
    assert len(part) == 5
    for i, fs in ((1, ("live_section", "govern_section", "diagnostics_html", "snapshot_html", "replay_section")), (2, ("evidence_section", "structure_section", "factor_section")),
                  (3, ("checkup_section", "bujin_section", "validate_html", "audit_section")),
                  (4, ("buffett_html", "plateau_html", "crowd_html", "beat0050_html", "v320_html", "v319_html", "weather_html", "v318_html", "crash_history_html", "v316_html", "v315_html"))):
        for f in fs:
            assert b.count(f) == 1 and f in part[i], (f, i)
    assert "expanded=True" not in part[4] and ".st-key-kq_chap" in mag.CSS


def test_tables_use_words_instead_of_emoji_marks():
    from kosto import review as rv
    from kosto import ui
    f = lambda t: re.search(r"<td class=''>(.*?)</td>", ui.table(["x"], [[t]]))[1]                                  # noqa: E731
    assert [f(t) for t in ("\u2705", "\u274c", "\u274c 中線 −4.1", "\u274c（觀察）", "\u26a0 不符", "\u2705 中線", "\u274c 未通過", "K5 ★")] == \
        ["採用", "未過", "未過，中線 −4.1", "未過（觀察）", "注意：不符", "採用：中線", "未通過", "K5 ★"]
    h = ui.table(["狀態"], [[ui.esc(x[5])] for x in rv.IDEAS]) + ui.mcard("a", "", "", rv.IDEAS[0][5])
    assert not re.search("[\u2705\u274c\u26a0\U0001F300-\U0001FAFF]", h) and any(x[5].startswith("\u274c") for x in rv.IDEAS)       # 資料原文沒有動
