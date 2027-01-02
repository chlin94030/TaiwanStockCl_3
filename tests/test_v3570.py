"""3.57.0：重點先講（長文收起來）、有刻度的走勢圖、分數讀得懂、名單分工與同產業上限、美股指數龍頭、開盤報簡報與短影片、
找標的各頁圖像化、產業鏈（現在最熱、我的股票在哪一格）、把使用者的看法拿去問歷史資料。舊測試全部保留，這裡只放新的。"""
import json
import math
import re
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import ask as AK
from kosto import chain as CH
from kosto import glyphs as GL
from kosto import hotview as HV
from kosto import keys as KY
from kosto import learn as LN
from kosto import place as PL
from kosto import pulse as PU
from kosto import read as RD
from kosto import scorebook as SB
from kosto import screens as SC
from kosto import screenview as SV
from kosto import slides as SL
from kosto import supply as S

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


# ------------------------------------------------------------------ 先給重點，長文收起來
def test_long_grey_notes_fold_and_short_ones_do_not():
    short = "<div class='kq-muted'>資料到 12/31。</div>"
    long_ = "<div class='kq-muted'>" + "這是一段很長的說明文字，" * 8 + "</div>"
    keep = long_.replace("kq-muted", "kq-muted keep")
    assert KY.slim(short) == short and KY.slim(keep) == keep
    x = KY.slim(long_)
    assert "<details class='ky-n'>" in x and "<summary>" in x and KY.seen(x).count("這是一段很長的說明文字") >= 8        # 內容一個字都沒刪，只是收起來
    assert KY.slim(x) == x                                                                                              # 收過的不會再收一次


def test_fold_never_breaks_html_nesting():
    src = "<section><div class='kq-muted'>" + "甲乙丙丁" * 20 + "<b>粗體</b><a href='./x'>連結</a></div><p>外面</p></section>"
    x = KY.slim(src)
    for t in ("section", "div", "details", "summary", "p", "b", "a"):
        assert len(re.findall(f"<{t}[ >]", x)) == x.count(f"</{t}>"), t
    assert x.endswith("<p>外面</p></section>")


def test_key_strip_shows_at_most_four_and_drops_empty():
    h = KY.strip([("87", "分"), ("", "空的不畫"), ("–", "沒有數字也不畫"), ("1", "a"), ("2", "b"), ("3", "c"), ("4", "d")])
    assert h.count("<li>") == 4 and "空的不畫" not in h and "沒有數字也不畫" not in h and KY.strip([]) == ""


# ------------------------------------------------------------------ 走勢圖一定有數字和刻度
def _days(n):
    return pd.bdate_range("2026-01-01", periods=n)


def test_sixty_day_chart_has_price_axis_percent_axis_and_dates():
    y = 100 * np.cumprod(1 + np.r_[0, np.random.default_rng(1).normal(.002, .02, 90)])
    d = _days(91)
    w = RD.window(d, y, pd.Series(np.linspace(50, 55, 91), index=d))
    assert w["n"] == 60 and w["ret"] == pytest.approx(y[-1] / y[-61] - 1) and w["bret"] == pytest.approx(55 / (50 + 5 * 30 / 90) - 1)
    c = RD.chart(w)
    pcts, axis = re.findall(r">([+−]?\d+%)<", c), re.findall(r"text-anchor='end'>([\d.,]+)</text>", c)
    assert len(pcts) >= 3 and len(axis) >= 3, "右邊要有漲跌 %，左邊要有價格"
    assert "最高" in c and "最低" in c and re.search(r"\d+/\d+<", c)
    for p, a in zip(pcts, axis):                                                                                         # 兩邊是同一組格線：% 對得上價格
        assert abs(float(p.replace("−", "-").rstrip("%")) - 100 * (float(a.replace(",", "")) / w["v"][0] - 1)) <= .6
    assert RD.window(d[:10], y[:10]) is None and RD.chart(None) == ""


def test_trend_cell_prints_change_and_range_and_uses_a_real_minus():
    h = RD.trend(np.linspace(1200, 1000, 61))
    assert "−16.7%" in h and "1000～1200" in h and "-16" not in h


def test_lost_points_add_up_to_100_minus_score():
    det = [{"factor": "f_garp", "zh": "成長合理價", "coef": .5, "contrib": .5 * .4}, {"factor": "t_high252", "zh": "接近一年新高", "coef": .3, "contrib": .3 * .1}, {"factor": "f_dy", "zh": "殖利率", "coef": .2, "contrib": .2 * -.3}]
    s100 = 50 + 100 * sum(q["contrib"] for q in det)
    xs = RD.lost(det)
    assert sum(q["lost"] for q in xs) == pytest.approx(100 - s100) and xs == sorted(xs, key=lambda q: -q["lost"])
    assert next(q for q in xs if q["factor"] == "f_garp")["beat"] == pytest.approx(90)                                    # 贏過 90% 的同池


def test_scorebook_uses_same_day_pool_average_and_orders_buckets():
    r = np.random.default_rng(3)
    sc, fw = [], []
    for _ in range(30):
        s = r.uniform(20, 95, 200)
        sc.append(s)
        fw.append(.001 * s + r.normal(0, .02, 200) + r.normal(0, .05))                                                    # 整天的漲跌（大盤）不能算到分數頭上
    b = SB.table(sc, fw)
    ex = [q["ex"] for q in b["rows"]]
    assert b["dates"] == 30 and ex == sorted(ex) and sum(q["ex"] * q["n"] for q in b["rows"]) / sum(q["n"] for q in b["rows"]) == pytest.approx(0, abs=5e-4)      # v3.58.0 每天一票、不再依檔數加權，所以不會剛好是 0
    assert SB.table([np.ones(5)], [np.ones(5)])["rows"] == []


# ------------------------------------------------------------------ 名單分工與同產業上限（只登錄成試驗線，正式模型不動）
def test_r22_lines_are_registered_before_any_forward_day_and_keep_the_gate():
    from kosto import rc20_weights as W
    for k, by in W.R22.items():
        for h, w in by.items():
            assert sum(w.values()) == pytest.approx(1) and min(w.values()) > 0, (k, h)
    from kosto import loop as LP
    rows = LP.load_registry()
    r22 = {q["variant_id"]: q for q in rows if str(q.get("variant_id", "")).startswith("R22-")}
    assert set(r22) == {"R22-S", "R22-SM", "R22-M", "R22-L", "R22-LP", "R22-B2"}
    assert all(str(q["preregistered_at"])[:10] == "2027-01-01" and str(q["forward_start_date"])[:10] >= "2027-01-04" for q in r22.values())
    a, b = W.R22["R22L"]["long"], W.R22["R22LP"]["long"]                                                                    # 兩條長線只差四分之一：看趨勢還是等拉回
    assert sum(abs(a.get(q, 0) - b.get(q, 0)) for q in {*a, *b}) / 2 == pytest.approx(.25)
    p = (ROOT / "docs" / "v3.57.0_protocol.md").read_text(encoding="utf-8")
    assert p.count("次修正") >= 3 and "同產業" in p and "R22-SM" in p


def test_industry_cap_groups_do_not_lump_all_electronics_together():
    assert CH.cap_group("2330", "電子工業") != CH.cap_group("2317", "電子工業")                                               # 來源把上市電子股都寫成「電子工業」，照字面會全部擠成一類
    assert CH.cap_group("2603", "航運業") == CH.cap_group("2615", "航運業") == "航運業"
    assert CH.industry("2603", "航運業") == "航運業" and CH.industry("2330", "電子工業") != "電子工業"


def test_fresh_list_respects_two_per_group():
    from kosto import rc21_walk as W
    n = 30
    A = SimpleNamespace(M=SimpleNamespace(adv=np.full((1, n), 1e12)), cfg={"research": {"max_participation": .05}}, capital=1e6, K=8, _dtop=np.zeros((1, n), bool), cap_ix=np.array([0] * 12 + [1] * 6 + list(range(2, 14))))
    s, m = [np.arange(n, 0, -1).astype(float)], [np.arange(n)]
    free, cap = W.fresh(A, "short", s, m, 0), W.fresh(A, "short", s, m, 0, max_sector=2)
    assert list(free) == list(range(8)) and len(cap) == 8
    g = A.cap_ix[cap]
    assert max(np.bincount(g)) == 2 and list(cap[:4]) == [0, 1, 12, 13]                                                      # 還是照分數由高到低，只是跳過第三檔


# ------------------------------------------------------------------ 美股：指數龍頭
def test_us_pools_come_from_the_three_indexes_and_have_chinese_names():
    from kosto.us import names as UN
    assert 100 <= len(UN.NDX_NOW) <= 103 and len(UN.NGX_NOW) >= 100 and len(UN.SOX_NOW) == 30
    assert not set(UN.NDX_NOW) & set(UN.NGX_NOW), "前 100 和第 101～200 不重疊"
    assert {"NVDA", "AAPL", "MSFT"} <= set(UN.NDX_NOW) and {"NVDA", "AVGO", "AMD"} <= set(UN.SOX_NOW)


def test_us_research_is_reported_as_failed_and_never_called_a_win():
    from kosto.us import leaders as LD
    r = LD.research()
    assert r["tests"] == 36 and r["passed"] == 0
    assert "0／36" in APP or "passed" in APP
    v = (ROOT / "kosto" / "us" / "leadview.py").read_text(encoding="utf-8")
    assert "沒有一種能證明贏過指數" in v


def test_us_leaders_never_list_two_share_classes_of_one_company():
    from kosto.us import leaders as LD
    cols = ["GOOGL", "GOOG", "MSFT", "FOXA", "FOX"]
    ok = pd.DataFrame(True, index=[0], columns=cols)
    adv = pd.DataFrame([[5., 9., 7., 1., 2.]], columns=cols)
    x = LD.one_class(ok, adv).iloc[0]
    assert int(x["GOOGL"]) + int(x["GOOG"]) == 1 and int(x["FOXA"]) + int(x["FOX"]) == 1 and bool(x["MSFT"])


def test_us_list_only_uses_data_up_to_that_day():
    from kosto.us import leaders as LD
    from kosto.us import names as UN
    rng, T = np.random.default_rng(5), 420
    cols = [*UN.SOX_NOW[:20], "SPY", "QQQ", "SOXX"]
    C = pd.DataFrame(100 * np.exp(np.cumsum(rng.normal(.0008, .02, (T, len(cols))), axis=0)), index=pd.bdate_range("2025-01-01", periods=T), columns=cols)
    V = pd.DataFrame(rng.uniform(1e6, 9e6, (T, len(cols))), index=C.index, columns=cols)
    info = pd.DataFrame({"sp500": False, "ndx": False, "sox": [c in UN.SOX_NOW for c in cols], "ngx": False}, index=cols)
    t = T - 30
    a = LD.today(C.iloc[:t], V.iloc[:t], C.iloc[:t], info)
    C2 = C.copy()
    C2.iloc[t:] *= rng.uniform(.5, 2, (T - t, len(cols)))
    b = LD.today(C2.iloc[:t], V.iloc[:t], C2.iloc[:t], info)
    assert a["pools"]["SEMI"]["views"] == b["pools"]["SEMI"]["views"] and a["asof"] == str(C.index[t - 1].date())
    # 畫面：每一欄都寫是什麼；手機沒有走勢線，也要有 60 日漲跌
    from kosto.us import leadview as LV
    h = LV.board({"C": C, "RAW": C, "summary": pd.DataFrame(index=cols)}, a, "SEMI", a["pools"]["SEMI"]["default"])
    n = len(a["pools"]["SEMI"]["views"][a["pools"]["SEMI"]["default"]]["names"])
    assert all(w in h for w in ("股價、今天", "近 60 日漲跌", "為什麼在名單上", "比重")) and h.count("class='ph'>60 日<b") == n


def test_text_on_filled_marks_follows_the_theme():
    """深色主題的藍是淺藍：白字放上去看不見，要跟著卡片底色走（淺色主題時就是白）。"""
    from kosto import place, read
    for css, sel in ((read.CSS, r"\.rd-ma td i"), (read.CSS, r"\.rd-mx i b"), (place.CSS, r"\.pl-f \.on i")):
        assert "color:var(--panel)" in re.search(sel + r" \{([^}]*)\}", css)[1]


def test_phone_list_keeps_the_number_it_is_sorted_by():
    from kosto import hotview as HV
    from kosto import screenview as SV
    assert ".hv-m > li > .v:last-child { display:none; }" in HV.CSS                       # 產業鏈那張表手機少一欄
    assert ".stMarkdown ul.sv-m > li > .v:last-child { display:block; }" in SV.CSS        # 線型清單照今天漲跌排，這一欄不能跟著不見


# ------------------------------------------------------------------ 開盤報：簡報與短影片
REP = {"date": "2026-10-27", "us_date": "2026-10-26", "generated_at": "2026-10-27T06:10:00+08:00", "headline": ["預估大盤開盤 +0.2%"], "us": {"summary": "美股上漲。", "rows": [{"key": k, "name": n, "price": p, "chg": c, "bar_date": "2026-10-26"} for k, n, p, c in (("SOX", "費半", 7120., .018), ("TSM", "台積電 ADR", 312., .021), ("GSPC", "標普 500", 6920., -.002), ("NVDA", "輝達", 182., .026), ("VIX", "VIX", 17.4, -.05))]},
       "night": {"tx": {"last": 25860., "chg": .0066}, "nq": {"chg": .004}}, "link": {"pred": {"gap": .002, "lo": -.003, "hi": .006, "g2330": .01, "tested": True, "bucket": "±0.3%"}}, "groups": {"groups": [{"group": g, "pred": v, "ev": "tested", "corr": .3, "hit": .6} for g, v in (("電子上游-半導體", .009), ("金融保險業", .001), ("航運業", -.004))]},
       "taiex": {"date": "2026-10-26", "close": 25673., "r5": -.004, "r20": .0218, "dd250": -.079, "spark": [23000. + 45 * i for i in range(60)]}, "analysis": {"regime": ["normal", "正常"], "oneliner": "市況正常。"}, "stance": {"zh": "照計畫", "why": "市況正常"},
       "news": {"items": [{"title": "示範新聞，" * 12, "link": "https://example.com", "source": "示範", "time": "2026-10-27T05:10:00+08:00"}]}, "picks": [{"ticker": "2330", "name": "台積電", "kept": False}], "movers": []}


def test_slides_are_short_and_the_shared_video_never_shows_the_stock_list():
    a, b = SL.build(REP), SL.build(REP, market_only=True)
    assert 2 <= len(b) <= len(a) <= 9
    for s in a:
        assert len(s["title"]) <= SL.TITLE_MAX + 4 and len(s.get("points") or []) <= 3, s["title"]
        assert all(len(re.sub(r"<[^>]+>", "", str(q))) <= SL.PT_MAX + 2 for q in s.get("points") or [])
    assert "2330" not in json.dumps(b, ensure_ascii=False, default=str), "影片會被轉傳，只講市場，不放個股名單"


def test_the_news_row_says_the_news_itself_not_how_many_there_are():
    two = {**REP, "news": {"items": [{"title": "記憶體合約價第四季續漲 - 示範報", "source": "示範"}, {"title": "電動車需求放緩", "source": "示範"}]}}
    row = next(x for x in SL.bullets(SL.build(two)) if x[0] == "消息")
    assert row[1] == "記憶體合約價第四季續漲" and row[2] == "另外還有 1 則"
    assert next(s for s in SL.build(two) if s["k"] == "news")["title"] == "兩則消息"
    th = {**two, "analysis": {**REP["analysis"], "themes": [{"tag": "記憶體", "n": 2}]}}
    row = next(x for x in SL.bullets(SL.build(th)) if x[0] == "消息")
    assert row[1] == "消息集中在記憶體" and row[2] == "記憶體合約價第四季續漲"


def test_player_is_self_contained_and_speech_is_opt_in():
    from kosto import show
    h = show.player(SL.build(REP))
    assert not re.search(r"(?:src|href)\s*=\s*['\"]https?://", h) and "speechSynthesis" in h and "zh-TW" in h
    assert h.count("{") == h.count("}")


def test_clip_fonts_are_bundled_and_cover_the_words_on_screen():
    from kosto import clip
    for f in (*clip.FILES.values(), "NOTO_OFL.txt"):
        assert (clip.FONT / f).is_file(), f
    PIL = pytest.importorskip("PIL")                                                                                          # 短影片只在 GitHub 上畫，App 端不需要這兩個套件
    assert PIL
    for s in SL.build(REP, market_only=True):
        t = clip.clean(s["title"])
        assert t and all(clip.has(clip.kind_for(c, "bold"), c) for c in t if not c.isspace()), t
    im = clip.frame(SL.build(REP, market_only=True)[0], 1.0)
    assert im.shape == (1280, 720, 3) and im.std() > 5
    assert "pillow" in (ROOT / "requirements-pipeline.txt").read_text(encoding="utf-8").lower() and "imageio" not in (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()


# ------------------------------------------------------------------ 找標的各頁
def test_every_strategy_has_a_picture():
    for k in SC.SCREENS:
        assert GL.body(k), k
        s = GL.svg(k, "x")
        assert s.count("<svg") == 1 and "NaN" not in s and "nan" not in s, k
    assert GL.svg("s_nothing") == ""


def _row(side, ex, hit, t, a, b, n=500):
    return {"name": "x", "side": side, "bull": side == "bull", "group": "量", "ex20": ex, "hit20": hit, "t20": t, "ex_a20": a, "ex_b20": b, "ex5": ex / 3, "ex_up20": ex, "ex_dn20": ex, "n20": n}


def test_screen_words_follow_the_preregistered_verdict():
    assert SV.word(_row("bull", .02, .56, 3, .02, .02)) == ("說得準", "ok") and SV.word(_row("bull", -.02, .44, -3, -.02, -.02)) == ("常說反", "bad")
    assert SV.word(_row("bear", -.02, .44, -3, -.02, -.02)) == ("說得準", "ok") and SV.word(_row("bull", .001, .5, .3, .001, .001)) == ("像擲硬幣", "") and SV.word(None)[0] == "還沒回測"


def test_scatter_turns_bearish_signals_around_so_up_always_means_right():
    ks = list(SC.SCREENS)
    bear = [k for k in ks if SC.SCREENS[k][1] == "bear"][:3]
    bull = [k for k in ks if SC.SCREENS[k][1] == "bull"][:3]
    rows = {**{k: _row("bear", -.02, .42, -3, -.02, -.02) for k in bear}, **{k: _row("bull", .02, .58, 3, .02, .02) for k in bull}}
    x = SV.scatter(rows)
    ys = [float(q) for q in re.findall(r"<circle cx='[\d.]+' cy='([\d.]+)'", x)] + [float(q) for q in re.findall(r"rotate\(45 [\d.]+ ([\d.]+)\)", x)]
    assert len(ys) == 6 and max(ys) - min(ys) < .2 and max(ys) < 200, "說對的都在上半部，不管偏多偏空"
    assert x.count("<title>") == 6 and SV.scatter({}) == ""


def test_price_ladder_labels_do_not_overlap_and_are_real_prices():
    s = SV.ladder(28.345, 26.36, 28.01, 29.04)
    v = re.findall(r"<text class='b[^']*' x='([\d.]+)' y='([\d.]+)'[^>]*>([\d.,]+)</text>", s)
    assert {q[2] for q in v} == {"28.35", "26.35", "28.00", "29.05"}
    for y in {q[1] for q in v}:
        xs = sorted(float(q[0]) for q in v if q[1] == y)
        assert all(b - a >= 60 for a, b in zip(xs, xs[1:]))
    assert SV.ladder(None, 1, 2, 3) == ""


# ------------------------------------------------------------------ 產業鏈
def _bundle(T=200, seed=2):
    """合成資料：每一格的代表個股都在，另外補一些非電子股。"""
    r = np.random.default_rng(seed)
    ts = sorted({t for d in S.SUBGROUPS.values() for t, _ in d["members"]} | {t for q in S.THEMES for t, _ in q.get("members", [])})
    ts += [f"{9000 + i}" for i in range(40)]
    N = len(ts)
    R = r.normal(0, .02, (T, N)) + r.normal(0, .01, (T, 1))
    C = 50 * np.cumprod(1 + R, axis=0)
    V = r.uniform(500, 5000, (T, N))
    days = pd.bdate_range("2026-01-01", periods=T)
    sec = ["電子工業"] * (N - 40) + ["航運業"] * 20 + ["食品工業"] * 20
    a = {"R": R, "Q_C": C, "Q_O": C, "Q_H": C, "Q_L": C, "Q_V": V, "Q_RF": np.vstack([np.full((1, N), np.nan), C[:-1]]), "Q_FI": r.normal(0, 50, (T, N)), "Q_TR": r.normal(0, 20, (T, N)), "REV_M": np.abs(r.normal(10, 3, (12, N))), "MCAP": np.abs(r.normal(100, 30, (T, N))), "BENCH": R.mean(1)}
    return SimpleNamespace(a=a, tickers=ts, days=days, meta={"sectors": sec, "q_days": list(days)})


def test_heat_is_a_rank_between_0_and_100_and_uses_only_the_past():
    assert sum(PU.WT.values()) == pytest.approx(1)
    B = _bundle()
    P = PU.panel(B)
    t = P["T"] - 40
    h = P["heat"][t]
    ok = np.isfinite(h)
    assert ok.sum() > 30 and h[ok].min() >= 0 and h[ok].max() <= 100 and np.isnan(P["heat"][:60]).all()
    B2 = _bundle()
    for k in ("Q_C", "Q_O", "Q_H", "Q_L", "Q_V", "Q_FI", "Q_TR"):
        B2.a[k] = B2.a[k].copy()
        B2.a[k][t + 1:] = B2.a[k][t + 1:] * np.random.default_rng(9).uniform(.5, 2, B2.a[k][t + 1:].shape)
    B2.a["Q_RF"] = np.vstack([np.full((1, B2.a["Q_C"].shape[1]), np.nan), B2.a["Q_C"][:-1]])                                # 參考價＝前一天收盤：沒有除權息
    assert np.allclose(PU.panel(B2)["heat"][t][ok], h[ok]), "之後的價格怎麼變，都不能改到當天的熱度"


def test_heat_table_words_and_distinct_groups():
    B = _bundle()
    P = PU.panel(B)
    rows = PU.table(P, B.tickers, [f"股{t}" for t in B.tickers])
    assert [q["rank"] for q in rows] == sorted(q["rank"] for q in rows) and rows[0]["heat"] >= rows[-1]["heat"]
    top = PU.distinct(rows, 8)
    for i, x in enumerate(top):
        for y in top[:i]:
            assert len(set(x["m"]) & set(y["m"])) <= .5 * min(len(x["m"]), len(y["m"]))
    assert PU.state([3, 2, 1, 2, 1], 70) == ("一直在前面", "up") and PU.state([60, 50, 40, 20, 5], 70) == ("剛竄上來", "up") and PU.state([5, 6, 9, 20, 40], 70) == ("正在退燒", "dn")
    assert PU.state([1, 2], 70)[0] == "剛開始看"
    h = HV.bump_figure(top, ["1"] * 5, len(rows)) + HV.cards(top[:6]) + HV.board(rows)
    assert "NaN" not in h and "nan" not in h and h.count("<title>") >= 8


def test_after_reports_losing_results_too_and_needs_enough_history():
    B = _bundle(T=420, seed=4)
    a = PU.after(PU.panel(B))
    assert a["n"] >= 8 and {"hot", "cold", "hot_win", "cold_win", "indep"} <= set(a)
    lose, win = HV.truth({"n": 50, "indep": 12, "hot": -.01, "cold": .004, "hot_win": .4, "cold_win": .55}), HV.truth({"n": 50, "indep": 12, "hot": .01, "cold": -.004, "hot_win": .6, "cold_win": .4})
    assert "多半輸給大盤" in lose and "不穩" in win and "偏樂觀" in lose and "資料還不夠長" in HV.truth({"n": 3})


def test_every_cell_is_explained_in_plain_words():
    assert set(LN.CELL) == set(S.SUBGROUPS)
    for g, x in LN.CELL.items():
        assert len(x) == 3 and all(4 <= len(q) <= 40 for q in x), (g, x)
    assert all(len(v) == 4 for v in LN.SECTOR.values()) and LN.sector("航運業")[0].startswith("用船") and LN.sector("外星產業") is None


def test_news_search_words_are_short_and_never_empty():
    B = _bundle(T=100)
    G = PU.groups(B.tickers, B.meta["sectors"])
    for g, d in G.items():
        q = LN.query(g, d["name"])
        assert 1 <= len(q) <= 14 and "（" not in q and "・" not in q, (g, q)
    assert LN.query("i_航運業", "航運業") == "航運" and LN.query("t_cyber", "x") == "資安" and set(LN.QUERY) - {"i_化學生技醫療"} <= set(G) | set(S.SUBGROUPS) | {"t_" + t["id"] for t in S.THEMES}


def test_locator_finds_the_cell_and_measures_with_data():
    B = _bundle()
    nm = [f"股{t}" for t in B.tickers]
    x = PL.locate(B, "2330", B.meta["sectors"], nm)
    assert x["g"] == "foundry" and x["layer"] == "L3" and not x["guess"] and "equip" in x["up"] and "adv_pkg" in x["down"]
    assert 0 < x["share"] <= 1 and sum(q["share"] for q in x["peers"]) <= 1 + 1e-9 and 1 <= x["place"] <= x["n"]
    h = PL.page(x)
    assert "晶圓代工" in h and "誰供貨給它" in h and "它賣給誰" in h and "重要性" in h and "獨特性" in h and "相關性" in h
    y = PL.locate(B, "9001", B.meta["sectors"], nm)
    assert y["g"] is None and "用船" in PL.page(y) and PL.locate(B, "0000", B.meta["sectors"], nm) is None
    m = PL.map_({}, "foundry", {"foundry"})
    assert m.count("<a class=") == len(S.SUBGROUPS) and m.count("你有") == 1


def test_supply_walk_matches_the_edges():
    assert PL.walk("equip") >= {"foundry", "adv_pkg", "server"} and "equip" not in PL.walk("equip") and PL.walk("server") == set()
    assert PL.LINKS == 13 and "foundry" in PL.walk("server", down=False)


# ------------------------------------------------------------------ 分頁裡面也要先給重點
def test_section_split_never_cuts_inside_another_block():
    from kosto import keys as KY
    from kosto import ui
    s = "<div>" + ui.section("裡面") + "</div>" + ui.section("外面") + "<details>" + ui.section("也在裡面") + "</details>"
    p = KY.pieces(s)
    assert [t for t, _ in p] == ["", "外面"] and "".join(q for _, q in p) == s


def test_every_registered_line_shows_its_own_counts(monkeypatch):
    """「每天封存」那張表：新登錄的線也要數得到（以前只認舊的代號開頭，R22 會一直是 0）。"""
    from kosto import arena_page as AP
    from kosto import rc20_daily as D20
    got: list[str] = []
    monkeypatch.setattr(AP, "put", lambda *x, **k: got.extend(x))
    AP.daily({"today": {}}, [], {}, D20.LINES, [{"key": k, "h": "short", "sealed": 7, "comparable": 0, "independent": 0, "proven": 0} for k in D20.LINES], None)
    assert len(re.findall(r">7<", got[0])) >= len(D20.LINES) and any(k.startswith("R22-") for k in D20.LINES)


# ------------------------------------------------------------------ 價位尺
def _px(**k):
    return {"n": 1, "t": "2603", "name": "甲", "w": .2, "px": 100.0, "px_html": "100", "chg_html": "", "lo": 97.0, "hi": 101.0, "cap": 103.0, "al": 92.0, "new": True, **k}


def test_price_ruler_says_where_the_price_is():
    from kosto import priceview as PB
    w = lambda p: PB.where(p, 97, 101, 103, 92)[1]                                                          # noqa: E731
    assert [w(v) for v in (91, 95, 97, 100, 101, 102, 104)] == ["bad", "low", "in", "in", "in", "near", "high"] and PB.where(100, None, 1, 1, 1)[1] == ""
    rs = [_px(), _px(n=2, t="2609", name="乙", px=90.0), _px(n=3, t="2615", name="丙", lo=None)]
    x = PB.board(rs, "註")
    assert "在參考區" in x and "低於警戒價" in x and "這一檔現在沒有參考價位" in x and x.count("<li>") == 3
    a, b = PB.scale(rs)
    assert a < .92 - 1 < 0 < 103 / 90 - 1 <= b + .03 and PB.LO <= a and b <= PB.HI                          # 八檔共用同一把尺
    f = PB.facts(rs, 2, 1, entry=.003)
    assert f[0][0].startswith("1<small>") and "乙" in f[1][0] and "已經低於" in f[1][1] and "2" in f[2][0] and f[3][0] == "等拉回沒比較好"
    assert not re.search("買進！|可進場|建議買|賣出", x)


def test_price_labels_never_overlap():
    from kosto import priceview as PB
    r = np.random.default_rng(3)
    for _ in range(200):
        px = float(np.exp(r.uniform(2.5, 8)))
        lo, hi = px * (1 - r.uniform(.002, .09)), px * (1 + r.uniform(-.02, .03))
        q = _px(px=px, lo=min(lo, hi * .999), hi=hi, cap=hi * (1 + r.uniform(.004, .03)), al=min(lo, hi) * (1 - r.uniform(.005, .12)))
        a, b = PB.scale([q])
        for w, fs in ((640, 12), (316, 12.5)):
            s = PB.ruler(q, a, b, w, 46, fs)
            t = sorted((float(x), len(z) * fs * .56) for x, z in re.findall(r"<text class='\w' x='([-\d.]+)' y='[\d.]+' text-anchor='middle'>([^<]+)</text>", s))
            assert all(x1 - w1 / 2 >= x0 + w0 / 2 - .6 for (x0, w0), (x1, w1) in zip(t, t[1:])), (q, t)
            assert t[0][0] - t[0][1] / 2 >= -1 and t[-1][0] + t[-1][1] / 2 <= w + 1


# ------------------------------------------------------------------ 使用者的看法，資料怎麼說
def _ft(**t):
    return pd.DataFrame({"factor": list(t), "t_all": list(t.values())})


def test_answers_follow_the_data_in_both_directions():
    a = AK.build({"short": _ft(t_mom20=-2.3, t_ma_align=-2.2, t_vol_surge=-3.2, t_max20=3.8, k_calm=4.0, t_rev5=3.4), "mid": _ft(f_rev_surprise=4.2, f_rev_accel=4.0, f_rev_high=3.9, f_eps_yoy=-1.1), "long": _ft(t_high252=3.4, t_mom120x20=1.1, t_rev5=.4)}, None, None)
    got = {q["q"]: q["a"] for q in a}
    assert got["短線該追漲勢嗎？"].startswith("平均會輸") and got["台股不看營收和 EPS 嗎？"] == "看營收，不看 EPS 年增" and got["長線看趨勢，還是等拉回？"].startswith("看趨勢")
    b = AK.build({"short": _ft(t_mom20=5, t_ma_align=5, t_max20=-3, k_calm=-3), "long": _ft(t_high252=-1, t_mom120x20=-1, t_rev5=4)}, None, None)
    got = {q["q"]: q["a"] for q in b}
    assert got["短線該追漲勢嗎？"] == "追漲有用" and got["長線看趨勢，還是等拉回？"] == "等拉回比較好"
    assert AK.build({}, None, None) == []
    # 全市場平均和 8 檔名單的答案相反時，要寫在同一張卡上
    but = {q["q"]: q["but"] for q in a}
    assert but["短線該追漲勢嗎？"][0] == "結論相反" and but["台股不看營收和 EPS 嗎？"][0] == "結論一致" and but["長線看趨勢，還是等拉回？"][0] == "結論一致"
    rev = {q["q"]: q["but"] for q in b}
    assert rev["短線該追漲勢嗎？"][0] == "結論一致" and rev["長線看趨勢，還是等拉回？"][0] == "結論相反" and all(x[0] in AK.cards(a) and x[1] in AK.cards(a) for x in but.values())


def test_past_list_results_are_copied_from_the_protocols():
    """名單測試的數字照抄以前的協定；哪一列、哪個數字，都要在原文裡找得到。"""
    import re
    for k, z in AK.PAST.items():
        rows = [q for q in (ROOT / z["doc"]).read_text(encoding="utf-8").splitlines() if q.startswith(f"| {z['row']} |")]
        nums = [[abs(float(v)) for v in re.findall(r"\d+(?:\.\d+)?", q.split("|", 2)[2])] for q in rows]
        assert any(all(any(abs(abs(z[h]) - g) < 1e-9 for g in got) for h in ("short", "mid", "long", "mdd") if h in z) for got in nums), (k, rows)


def test_four_answer_cards_do_not_overlap_on_a_phone():
    """四張卡時電腦版排兩欄；這條規則只能在寬螢幕生效，不然會蓋過手機的橫向滑動，前兩張疊在一起。"""
    a = AK.CSS.index("ol.ask:has(")
    assert AK.CSS[:a].rstrip().endswith("@media (min-width:681px) { .stMarkdown")


def test_registered_ideas_disclose_earlier_failures():
    """登錄過的想法以前測過、沒通過，協定和首頁都要寫。"""
    t = (ROOT / "docs/v3.57.0_protocol.md").read_text(encoding="utf-8")
    assert "補充揭露" in t and all(x in t for x in ("−4.2／−3.8／−3.5", "−19.3", "三次都沒有通過"))
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "真實歷史 2021–26：每年少賺 1～2 點" in src and "兩個都不建議" in src                                # v3.58.0 換成真實歷史重跑的數字


def test_down_day_groups_are_formed_the_day_before():
    r = np.random.default_rng(8)
    T, N = 300, 200
    R = r.normal(0, .01, (T, N)) + np.where(r.random(T) < .15, -.02, .002)[:, None]
    amt = np.ones((T, N))
    a = AK.down_days(R, amt, list(range(5)))
    assert a["n"] >= 10 and a["all"] < -.01 and a["special"] is not None
    assert abs(a["strong"] - a["all"]) < .004, "強弱和當天漲跌無關時，兩群應該差不多；差很多代表偷看了當天"


def test_concentration_answer_compares_net_seats():
    d = pd.DataFrame({"ticker": ["2603"] * 20 + ["2330"] * 20, "matured": True, "excess_net_net": [-.01] * 20 + [.01] * 20})
    s = AK.seats(d, {"2603": "航運業", "2330": "半導體業"})
    assert s["sector"] in ("航運業", "半導體業") and s["share"] == .5
    x = AK.build({}, None, {**s, "sector": "航運業", "in": -.01, "out": .01})[0]
    assert "航運業" in x["q"] and x["a"] == "沒有，反而拖累" and AK.seats(d.iloc[:5], {}) is None


# ------------------------------------------------------------------ 接線與版面規矩
def test_new_blocks_are_wired_in():
    for s in ("chain_hot_tab", "chain_where_tab", "SV.gallery(", "SV.truth(", "SV.score_card(", "SV.rebound_cards(", "ask_section", "KY.install()", ".player("):
        assert s in APP, s
    a = APP.index("def page_chain():")
    b = APP[a:APP.index("# ================================================================== navigation", a)]
    assert "chain_hot_tab" in b and "chain_where_tab" in b


def test_new_css_follows_the_house_rules():
    from kosto import ui
    for dark in (True, False):
        c = ui.css(dark)
        assert c.count("{") == c.count("}")
    for m in (HV, PL, SV, GL, AK, RD, KY):
        assert not re.search(r"font-weight:\s*(?:650|750|800|900)", m.CSS) and "border-radius:14px" not in m.CSS, m.__name__
    assert ".st-key-kq_show [data-testid='stElementContainer'] { height:auto !important" in KY.CSS, "手機上播放器比較高，外框要跟著長高，不然下面的按鈕會蓋上來"


def test_no_promise_and_no_order_words_in_new_text():
    for f in ("ask", "place", "pulse", "hotview", "learn", "screenview", "glyphs", "keys", "read", "slides", "show", "clip", "scorebook"):
        t = (ROOT / "kosto" / f"{f}.py").read_text(encoding="utf-8")
        for w in ("必買", "穩賺", "保證獲利", "一定會漲", "推薦"):
            assert w not in t, (f, w)


def test_nothing_in_the_new_modules_warns():
    B = _bundle(T=120)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = PU.panel(B)
        rows = PU.table(P, B.tickers, list(B.tickers))
        HV.cards(rows[:3])
        for t in ("2330", "2603" if "2603" in B.tickers else "9001", "9030"):
            PL.page(PL.locate(B, t, B.meta["sectors"], list(B.tickers)))
    assert math.isfinite(rows[0]["heat"])
