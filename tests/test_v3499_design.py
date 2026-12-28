"""3.49.9 雜誌版面與研究短評：圖上的數字要和資料一致；每一頁都有開版；導覽不放表情符號；字型真的載得到。"""
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import mag, note as NT, openers, plates as PL, ui

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
EMOJI = re.compile("[\U0001F300-\U0001FAFF\u2600-\u2604\u260E-\u26FF]")


# ------------------------------------------------------------------ 版面規矩
def test_fonts_load_first_and_the_numeral_font_ships_with_the_app():
    """舊版把 @import 放在 :root 後面，瀏覽器會整條忽略：使用者從來沒看過設計用的字型。"""
    for dark in (True, False):
        css = ui.css(dark).replace("<style>", "").lstrip()
        assert css.startswith("@import url(") and css.count("@import") == 1
        assert css.index("@font-face") < css.index(":root")
    f = ROOT / "static" / "archivo.woff2"
    assert f.read_bytes()[:4] == b"wOF2" and (ROOT / "static" / "ARCHIVO_OFL.txt").exists()
    cfg = (ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8")
    assert "enableStaticServing = true" in cfg and cfg == (ROOT / "streamlit_config_COPY.txt").read_text(encoding="utf-8")


def test_every_page_has_an_opener_with_its_own_scene():
    urls = set(re.findall(r'url_path="(\w+)"', APP)) - {"home"}                                           # 首頁用封面，不用開版
    assert urls == set(openers.PAGES), urls ^ set(openers.PAGES)
    sc = [v[1] for v in openers.PAGES.values()]
    assert len(set(sc)) == len(sc)
    for k, (c, _, t, lead) in openers.PAGES.items():
        h = openers.html(k)
        assert h.count("<h1>") == 1 and "<svg" not in h                                                   # 3.52.0 使用者要求：頁首不放插圖，只留頁名、一句話和一個數字
        assert c in openers.DEPT and len(t) <= 14 and lead.endswith(("。", "？"))


def test_no_emoji_or_version_numbers_in_titles_and_navigation():
    nav = APP[APP.index("st.navigation("):]
    titles = re.findall(r'st\.Page\(.*?title="([^"]+)"', APP) + [v[2] for v in openers.PAGES.values()]
    assert len(titles) >= 40 and not [t for t in titles if EMOJI.search(t)] and "icon=" not in nav[:200]
    for t, want in (("研究證據（v3.49.6）：每次只動一件事", "研究證據：每次只動一件事"), ("第三輪（v3.6）", "第三輪"), ("★ 名單", "名單"), ("連動模型的檢驗（預先寫好的規則，docs/v3.38_protocol.md）", "連動模型的檢驗（預先寫好的規則）")):
        assert f">{want}<" in ui.section(t)
    assert "docs/" not in ui.section("甲", "不換模理由；預先宣告：docs/v3.26_protocol.md") and "不換模理由" in ui.section("甲", "不換模理由；預先宣告：docs/v3.26_protocol.md")


def _lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def test_text_colours_are_readable_on_both_papers():
    for dark, p in ui.PALETTE.items():
        for k in ("text", "strong", "muted", "ink", "ok", "warn", "bad", "up", "dn", "accent"):
            a, b = sorted((_lum(p[k]), _lum(p["bg"])), reverse=True)
            assert (a + .05) / (b + .05) >= 4.5, (dark, k)


def test_price_colours_are_never_used_as_status_lights():
    for p in ui.PALETTE.values():
        assert not {p["ok"], p["warn"], p["bad"]} & {p["up"], p["dn"]}
    assert "var(--up)" in ui.color_of(.01) and "var(--dn)" in ui.color_of(-.01) and "muted" in ui.color_of(float("nan"))


def test_reports_use_the_same_red_up_green_down_as_the_app():
    """每日研究的 HTML 報告以前正數是綠的、負數是紅的，和 App 相反。"""
    from kosto import paper, report, vreport
    assert ".pos{color:var(--up)}.neg{color:var(--dn)}" in report.CSS and "--up:#d3262f;--dn:#12804a" in report.CSS
    assert ".pos{color:#d3262f}.neg{color:#12804a}" in vreport.CSS
    doc = paper.document.__code__.co_consts
    assert any("--sans" in str(c) and "--kai" in str(c) for c in doc)                                    # 單獨打開的開盤報要自己帶字型變數


# ------------------------------------------------------------------ 圖版的數字
def test_cover_leash_is_the_real_distance_to_the_240_day_average():
    r = np.random.default_rng(4)
    px = 15000 * np.cumprod(1 + r.normal(.0003, .01, 400))
    svg, i = PL.cover(px, None)
    m = float(np.mean(px[-240:]))
    assert i["last"] == pytest.approx(px[-1]) and i["avg"] == pytest.approx(m) and i["dist"] == pytest.approx(px[-1] / m - 1)
    assert f"{abs(i['dist']):.1%}" in i["text"] and ("高" if i["dist"] >= 0 else "低") in i["text"] and i["text"] in svg
    svg, i = PL.cover([], None)
    assert i["dist"] is None and "示意" in i["land"] and "示意" in svg                                    # 沒有資料就寫明是示意


def _cells(svg, cls):
    return re.findall(rf"<text class='{cls}'[^>]*>([^<]*)</text>", svg)


def test_contribution_plate_totals_equal_the_factor_sums():
    r = np.random.default_rng(1)
    F = ["t_rs120", "f_rev_rel", "v_pe", "c_inst20", "t_lowidio", "t_high252"]
    rows = [{"t": f"{1000 + i}", "name": f"甲{i}", "detail": [{"factor": f, "contrib": float(v)} for f, v in zip(F, r.normal(0, .1, len(F)))]} for i in range(8)]
    tot = [f"{sum(d['contrib'] for d in x['detail']):+.2f}" for x in rows]
    for svg in (PL.contrib_plate(rows), PL.contrib_small(rows)):
        assert all(t in svg for t in tot)
    st = _cells(PL.contrib_plate(rows), "st")
    assert [x for x in st if re.fullmatch(r"[+-]\d\.\d\d", x)] == tot


def test_forest_marks_solid_only_when_the_interval_excludes_zero():
    s = PL.forest_plate([{"name": "a", "v": .02, "lo": .01, "hi": .03}, {"name": "b", "v": .02, "lo": -.01, "hi": .05}])
    c = re.findall(r"<circle [^>]*fill:var\(--(b|bg)\)", s)
    assert c == ["b", "bg"] and "+2.0%" in s and PL.forest_plate([]) == ""


def test_carton_funnel_and_stamps_show_the_given_numbers():
    w = [.19, .17, .15, .13, .12, .1, .08, .06]
    rows = [{"t": str(i), "name": "x", "w": q} for i, q in enumerate(w)]
    for h in (PL.carton(rows), PL.carton2(rows)):
        assert all(f">{q:.0%}<" in h for q in w)
    f = PL.funnel([(272, "研究範圍", ""), (44, "跌深", "d"), (0, "反彈", "")])
    assert re.findall(r"<b>([\d,]+)</b>", f) == ["272", "44", "0"] and "width:16.2%" in f and "width:100.0%" in f
    s = PL.stamps(5, 12)
    assert len(re.findall("<circle", s)) >= 12


def test_power_and_weight_figures_come_from_the_saved_tables():
    g = (ROOT / "kosto" / "govern_page.py").read_text(encoding="utf-8")
    assert "rule_power.json" in g and "PL.curves_plate" in g and "PL.weight_plate" in g and "round5()" in g


# ------------------------------------------------------------------ 研究短評：每個數字都能對回原始資料
@pytest.fixture(scope="module")
def B():
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp())
    st = Store(d)
    write_demo(st, 60, 9, start="2020-01-02", end="2023-06-30", world=True, holders=True, fin=True)
    cfg = load_config(overrides={"data": {"dir": str(d)}, "research": {"start": "2021-06-01"}, "pools": {"sizes": [30], "rules": ["ADV", "MCAP"]}})
    return build_bundle(build_panel(st), cfg, log=lambda *_: None)


def test_note_numbers_match_an_independent_calculation(B):
    a = B.a
    for j in range(0, len(B.tickers), 7):
        x = NT.numbers(B, j)
        c = np.asarray(a["Q_C"][:, j], float)
        k = np.flatnonzero(np.isfinite(c))
        assert x["close"] == pytest.approx(c[k[-1]])
        adj = np.cumprod(1 + np.nan_to_num(np.asarray(a["R"][-len(c):, j], float)))                         # v3.50.0 更正：原本照抄被測程式的錯（價格 × 參考價）；改用每日報酬重算才是獨立核對
        assert x["d60"] == pytest.approx(adj[-1] / np.mean(adj[-60:]) - 1, abs=1e-6)
        v, ym = np.asarray(a["REV_M"][:, j], float), [int(q) for q in B.meta["rev_ym"]]
        i = max(q for q in range(12, len(v)) if np.isfinite(v[q]) and np.isfinite(v[q - 12]) and v[q - 12] > 0)
        assert x["ym"] == ym[i] and x["yoy"] == pytest.approx(v[i] / v[i - 12] - 1) and ym[i] - ym[i - 12] == 100


def _ex(**k):
    return {"rank": 1, "ticker": "2330", "state": "新入", "minus": None, "detail": [{"factor": "t_rs120", "contrib": .1}, {"factor": "f_rev_rel", "contrib": .05}], **k}


def test_note_text_says_only_what_the_numbers_say():
    x = {"yoy": .12, "yoy3": .30, "ym": 202611, "streak": 5, "high": -.01, "r120": .4, "pe": 20.0, "pe_pos": .9, "pb": 3.0, "d60": .05, "ma60": 100.0, "d240": .1, "vol": .3, "amt": 5e8, "r20": .05}
    w = NT.write(x, _ex(), 8, 16, {"rev_ym": 202612, "rev_due": pd.Timestamp("2027-01-11"), "rep": "2026 年報", "rep_due": pd.Timestamp("2027-03-31")})
    assert "動能" in w["thesis"] and "營收" in w["thesis"] and "30%" in w["thesis"] and "連續 5 個月" in w["thesis"]
    assert any("90%" in t for t in w["con"]) and any("+12%" in t for t in w["con"])
    assert w["wrong"][0].startswith("模型名次跌出前 16 名") and "100.0" in w["wrong"][1] and "轉負" in w["wrong"][2] and "01/11" in w["wrong"][2]
    assert "03/31" in w["next"] and not re.search("目標價|看漲|必|保證", str(w))
    y = NT.write({}, _ex(detail=[]), 8, 16)
    assert y["numbers"] == [] and "沒有哪一族" in y["thesis"]                                             # 沒資料就不寫，不用形容詞補
    down = NT.write({**x, "yoy": -.2, "yoy3": .3}, _ex(), 8, 16)
    assert sum("最近一個月營收" in t for t in down["con"]) == 1                                         # 同一件事不講兩次


def test_note_explains_why_a_stock_was_not_chosen():
    d = [{"factor": "t_rs120", "contrib": .1}, {"factor": "v_pe", "contrib": -.2}]
    a = NT.write({"d60": -.1, "ma60": 50.0, "yoy": -.1, "ym": 202611}, _ex(state="未入選", rank=37, detail=d), 8, 16, {"rev_ym": 202612, "rev_due": pd.Timestamp("2027-01-11"), "rep": "", "rep_due": pd.Timestamp("2027-03-31")})
    assert "第 37 名" in a["thesis"] and "拉低名次的是" in a["thesis"] and a["wrong"][0] == "模型名次進到前 8 名（換股日檢查）" and "站回季線" in a["wrong"][1] and "轉正" in a["wrong"][2]
    b = NT.write({}, _ex(state="未入選", rank=0, detail=[]), 8, 16)
    assert "沒有評分" in b["thesis"] and "名次" not in b["thesis"]
    c = NT.write({}, _ex(state="未入選", rank=0, why="M 頭未化解", detail=[]), 8, 16)
    assert "M 頭未化解" in c["thesis"] and "解除" in c["wrong"][0] and "股票池" not in str(c)               # 被風控擋下和不在股票池是兩件事


def test_next_dates_follow_the_real_deadlines():
    class X:
        meta = {"rev_ym": [202609, 202610, 202611, 202612], "names": ["台積電", "富邦金", "某KY"], "sectors": ["半導體業", "金融保險業", "電子"]}
        tickers = ["2330", "2881", "9999"]
    f = lambda d, t: NT.next_events(X, pd.Timestamp(d), t)                                                # noqa: E731
    assert f("2027-01-20", "2330")["rev_ym"] == 202701 and f("2027-01-20", "2330")["rev_due"] == pd.Timestamp("2027-02-15")      # 農曆年展延
    X.meta["rev_ym"] = [202609]
    q = f("2026-11-02", "2330")
    assert q["rep_due"] == pd.Timestamp("2026-11-16") and q["rep"] == "2026 年第 3 季財報"                 # 11/14 是週六，證交所公告的截止日是 11/16
    assert f("2026-11-02", "2881")["rep_due"] == pd.Timestamp("2026-11-30") and f("2026-08-20", "9999")["rep_due"] == pd.Timestamp("2026-08-31")


def test_stock_page_uses_the_same_note_as_the_list():
    assert 'safe_block("研究短評", stock_note, t' in APP and APP.count("_note_card(") == 3
    from kosto import techcard as TC
    assert "K<D" not in Path(TC.__file__).read_text(encoding="utf-8")                                     # 沒有跳脫的 < 會把後面整排卡片吃掉


def test_magazine_layer_does_not_hide_focus_or_legal_text():
    assert ":focus-visible" in mag.CSS and "display:none" not in "".join(re.findall(r"stCaptionContainer[^}]*}", mag.CSS))
