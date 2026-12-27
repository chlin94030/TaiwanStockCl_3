"""v3.51.0 畫面：第一眼的四格、六道柵欄、選股卡、並排比較、ETF 兩張榜、離線版標示（RC17 8.3 與 6.4）。舊測試原封不動，新測試另列在這個檔。"""
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import briefs as BR, capgate as CG, etfboards as EB, mag, openers as OPN, road as RO

ROOT = Path(__file__).resolve().parents[1]
OK = {"stale": False, "final": True, "signoff": [], "today": "2027-01-04", "fills": {}}
NONE = {"n": 0, "need": 12, "cap": 0.0, "why": "不重疊的到期名單 0／12 份"}


def g(ctx=None, kill="還沒到檢查點", ev=None, h="mid"):
    return CG.gate(h, ev or NONE, {"state": kill} if kill else None, {**OK, **(ctx or {})})


# ------------------------------------------------------------------ 六道柵欄
@pytest.mark.parametrize("ctx,kill,want", [({"stale": True}, "還沒到檢查點", 0), ({"final": False}, "還沒到檢查點", 1), ({}, "停用", 2), ({}, "還沒到檢查點", 3)])
def test_the_picture_is_chosen_by_the_real_gate_state(ctx, kill, want):
    x = g(ctx, kill)
    assert RO.stop_of(x) == want
    h = RO.plate({"mid": x})
    shown = re.findall(r"gate(\d)\.webp", h)
    assert shown[-1] == str(want) and shown == [str(i) for i in range(want + 1)]                            # 停格從第 1 道走到現在這一道，不會走過頭
    assert f"停在第 {want + 1} 道" in h and "<div class='v'>0%</div>" in h
    assert h.count("class='ok'") == want and h.count("class='at'") == 1 and h.count("class='wt'") == 5 - want
    assert "六道柵欄都開了" not in h


@pytest.mark.parametrize("ctx,kill", [({"stale": True}, "還沒到檢查點"), ({"final": False}, "還沒到檢查點"), ({}, "停用"), ({}, "還沒到檢查點")])
def test_both_gate_charts_say_the_same_thing_about_gates_not_reached_yet(ctx, kill):
    """停在前面的關卡時，後面已經符合條件的關卡（例如「還沒有真實成交」）兩張圖都畫成還沒輪到，不能一張黃、一張灰。"""
    from kosto import plates as PL
    x = g(ctx, kill)
    k = RO.stop_of(x)
    row, st = PL.gate_row(x, "中線"), RO.steps(x)
    assert re.findall(r"<li class='(\w+)", row) == ["ok"] * k + ["no"] * (6 - k)
    assert re.findall(r"<li class='(\w+)", st) == ["ok"] * k + ["at"] + ["wt"] * (5 - k)
    assert any(s["ok"] for s in x["steps"][k + 1:])                                                        # 這幾種情況後面都有「本身已符合」的關卡，確實測得到


def test_a_missing_or_unknown_state_never_shows_an_open_gate():
    x = CG.gate("mid", NONE, None, {})
    assert RO.stop_of(x) == 0 and x["addable"] == 0
    assert "gate6" not in RO.plate({"mid": x}) and RO.plate({}) == ""


def test_all_six_open_only_when_every_check_passes():
    ev = {"n": 14, "need": 12, "cap": .05, "used": 12}
    sign = [{"id": "x", "kind": "cost_pilot", "h": "mid", "cap": .05, "stress_room": .05, "tradable": .05, "date": "2027-01-04", "until": "2027-06-30", "decision": "approve"}]
    acc = CG.account(sign, "mid", "2027-01-05", None, None)
    x = CG.gate("mid", ev, {"state": "維持"}, {**OK, "today": "2027-01-05", "signoff": sign, "account": acc})
    if x["blockers"]:                                                                                      # 「維持」不是正式狀態名稱時，換成沒有停用線判定會用的字
        pytest.fail("正例應該六道都過：" + "、".join(x["blockers"]))
    h = RO.plate({"mid": x})
    assert RO.stop_of(x) == 6 and "六道都開了" in h and h.count("class='ok'") == 6 and "gate6.webp" in h


def test_other_horizons_are_told_apart_when_they_stop_elsewhere():
    h = RO.plate({"mid": g(), "short": g(kill="停用", h="short"), "long": g(h="long")})
    assert "長線也停在這一道" in h and "短線停在第 3 道" in h


def test_photos_missing_falls_back_to_the_vector_version(monkeypatch):
    monkeypatch.setattr(RO, "index", lambda: {})
    h = RO.plate({"mid": g()})
    assert "kq-gates" in h and "/road/gate" not in h and "0%" in h


def test_every_gate_photo_exists_and_reduced_motion_shows_only_the_last_frame():
    assert RO.ready() and len(RO.FOCUS) == 7
    css = mag.CSS if hasattr(mag, "CSS") else Path(mag.__file__).read_text(encoding="utf-8")
    assert ".kq-road .sh img.f { display:none; }" in css and "prefers-reduced-motion:no-preference" in css
    one = RO.plate({"mid": g()}, motion=False)
    assert re.findall(r"gate(\d)\.webp", one) == ["3"]


# ------------------------------------------------------------------ 第一眼的四格
def test_answer_bar_says_state_count_cap_and_gate_once_each():
    h = RO.answer([("狀態", "只供觀察", "./health", "k"), ("今日研究", "8 檔", "./picks", ""), ("新增上限", "0%", "./validate", ""), ("卡在", "前瞻證據", "./validate", "p")])
    assert h.count("<a ") == 4 and all(h.count(x) == 1 for x in ("只供觀察", "8 檔", "0%", "前瞻證據")) and "stop" not in h.split(">")[0]
    s = RO.answer([("排名", "暫停", "./health", "p"), ("資料截至", "12/23", "./health", ""), ("新增上限", "0%", "./validate", ""), ("下次檢查", "12/25 15:13", "./health", "")], True)
    assert "kq-ans stop" in s and "資料截至" in s and "下次檢查" in s


def test_phone_css_shrinks_the_cover_and_hides_the_repeated_state():
    css = Path(mag.__file__).read_text(encoding="utf-8")
    phone = css[css.index("v3.51.0 六道柵欄：一條路"):]
    assert ".kq-cover.ph h1, .kq-cover.ph .ld, .kq-cover.ph .nx { display:none; }" in phone                 # 狀態已經在四格裡，封面不再說一次
    assert ".kq-facts .du { display:none; }" in phone and ".kq-op.ph { display:block; position:relative; min-height:116px;" in phone
    assert "分數來源" in OPN.html("picks") and OPN.html("picks").count("kq-sc2") == 1                         # 縮成橫幅以後，分數來源仍然看得到


# ------------------------------------------------------------------ 選股卡
def det(*xs):
    return [{"factor": f"f{i}", "zh": f"因子{i}（說明）", "contrib": v} for i, v in enumerate(xs)]


ROWS = [{"rank": 1, "t": "2330", "name": "甲", "sector": "半導體業", "w": .2, "d": .1, "mv": "新進", "detail": det(.10, .05, -.03), "missing": 1},
        {"rank": 2, "t": "2317", "name": "乙", "sector": "其他電子業", "w": .18, "d": .3, "mv": "上升 1", "detail": det(.02, .08, .01), "missing": 0},
        {"rank": 3, "t": "1101", "name": "丙", "sector": "水泥工業", "w": .1, "d": None, "mv": "", "detail": det(-.02, -.05, .04), "missing": 0},
        {"rank": 4, "t": "2603", "name": "丁", "sector": "航運業", "w": .08, "d": .0, "mv": "下降 2", "detail": det(.06, .01, -.09), "missing": 0}]
KW = dict(days=20, asof="12/25", cost=.00671, worst="2026/11/03 那一份輸 0050")


def test_all_bars_on_the_page_share_one_ruler_and_one_zero_axis():
    m = BR.top(ROWS)
    assert m == pytest.approx(.10)                                                                         # 有畫出來的項目裡最大的一項
    h = BR.cards(ROWS, "待證 0／12 份", **KW)
    big = h.split("kq-rws")[0]
    for v in (.10, .05, .08, .02, .04):
        assert f"left:50%;width:{v / m * 50:.1f}%" in big
    assert f"left:{50 - .03 / m * 50:.1f}%;width:{.03 / m * 50:.1f}%" in big and f"left:{50 - .05 / m * 50:.1f}%" in big
    k = re.search(r"class='tg'><span class='br'>(.*?)</span></span>", h.split("kq-rws")[1], re.S)[1]          # 一行版：尺是兩倍，零軸仍在中間
    assert f"left:50.0%;width:{.06 / (2 * m) * 50:.1f}%" in k and f"left:{50 - .09 / (2 * m) * 50:.1f}%" in k


def test_card_front_has_six_facts_and_details_carry_date_weight_cost_and_counterexample():
    h = BR.cards(ROWS, "待證 0／12 份", held=["2330"], other=["2317"], other_zh="短線", **KW)
    a = h.split("<div class='bk'>")[1]
    front, back = a.split("<details>")
    assert "甲" in front and "2330" in front and "新進" in front and "持有 20 日" in front and "反證" in front and "你的持股裡已經有" in front
    assert "12/25" not in front and "0.67%" not in front                                                     # 細節不擠在正面
    assert "2／3 項有值，截至 12/25" in back and "20%（紙上權重，不是建議部位）" in back and "約 0.67%" in back and "輸 0050" in back
    b = h.split("<div class='bk'>")[2]
    assert "你的持股裡已經有" not in b and "短線也選到，同一組訊號" in b
    assert "勝率" not in h and "機率" not in h


def test_no_positive_or_no_negative_contribution_is_said_in_words():
    h = BR.cards([{**ROWS[0], "detail": det(.02, .01)}, {**ROWS[1], "detail": det(-.02, -.01)}], "x")
    assert "模型內沒有扣分項；不代表沒有風險" in h and "沒有明顯的加分項" in h


def test_duplicates_between_short_and_mid_are_written_once():
    s = BR.same_line(ROWS[:2], "中線")
    assert "重複的 2 檔" in s and "不等於多一個理由" in s and "因子" not in s and BR.same_line([], "中線") == ""


def test_race_starts_everyone_at_the_same_day_and_the_same_money():
    h = BR.race([{"name": "甲", "y": [1, 1.1, 1.2]}, {"name": "乙", "y": [1, .9, .8]}, {"name": "0050", "y": [1, 1.0, 1.05], "base": True}])
    d = re.findall(r"<path d='M([\d.]+) ([\d.]+) L", h)
    assert len({x for x in d}) == 1 and len(d) == 3                                                          # 三條線同一個起點
    assert "120.0 萬" in h and "80.0 萬" in h and "105.0 萬" in h and "stroke-dasharray:2 5" in h
    assert BR.race([{"name": "0050", "y": [1, 1.1, 1.2], "base": True}]) == "" and BR.race([{"name": "甲", "y": [1, np.nan, 2]}]) == ""


# ------------------------------------------------------------------ ETF 兩張榜
def _etf():
    d = pd.bdate_range("2023-01-02", periods=900)
    r = np.random.default_rng(3).normal(.0004, .01, (900, 4))
    tr = pd.DataFrame(100 * np.exp(np.cumsum(r, 0)), index=d, columns=["0050", "006208", "0056", "00999"])
    tr.loc[tr.index[:860], "00999"] = np.nan                                                                # 剛上市 40 天
    tb = pd.DataFrame({"name": ["五十", "五十乙", "高息", "新的"], "cat": ["市值型", "市值型", "台股配息", "市值型"], "close": tr.iloc[-1].to_numpy(), "成交額": [50., 20., 30., 1.]}, index=tr.columns)
    div = [[str((d[-1] - pd.Timedelta(days=x)).date()), "0056", 1.0] for x in (20, 110, 200, 290)] + [[str((d[-1] - pd.Timedelta(days=500)).date()), "0056", 9.0]]
    return tr, tb, div


def test_growth_board_ranks_total_return_and_never_annualises_a_new_listing():
    tr, tb, _ = _etf()
    x = EB.growth(tr, tb, "市值型").set_index("ticker")
    assert x.index[-1] == "00999" and pd.isna(x.at["00999", "cagr"]) and not x.at["00999", "full"] and pd.isna(x.at["00999", "vs_peer"])
    y = tr["0050"].iloc[-736:]
    assert x.at["0050", "total"] == pytest.approx(y.iloc[-1] / y.iloc[0] - 1) and "0056" not in x.index


def test_cash_board_is_ranked_by_total_return_not_yield_and_never_guesses_the_source():
    tr, tb, div = _etf()
    x = EB.cash(tr, tb, div).set_index("ticker")
    assert x.at["0056", "times"] == 4 and x.at["0056", "paid"] == pytest.approx(4.0)                          # 一年以前那筆 9 元不算
    assert x["source"].eq(EB.UNKNOWN).all() and "未知" in EB.UNKNOWN and list(x.index) == ["0056"]


def test_compare_uses_only_the_common_window():
    tr, _, _ = _etf()
    a = EB.compare(tr, ["0050", "00999"])
    assert a["days"] == 39 and not a["ok"] and "不推估上市以前的歷史" in a["text"]
    b = EB.compare(tr, ["0050", "006208", "沒有"])
    assert b["ok"] and b["days"] == 899 and b["missing"] == ["沒有"]


# ------------------------------------------------------------------ 離線版
def test_offline_app_always_shows_both_versions_and_labels_every_export():
    js = (ROOT / "mobile/src/ui.js").read_text(encoding="utf-8")
    assert "UI='3.51.0',RULE='3.48.0'" in js and "class=\"vline\"" in js and "新增上限一律當 0%" in js
    csv = js[js.index("function exportCSV"):][:900]
    assert "'資料截止','性質','計分規則','介面版本'" in csv and "late()?'':r.cap" in csv                       # 過期就不匯出追價上限
    log = js[js.index("if(k==='log')"):][:300]
    assert "asof:R.asof" in log and "nature:NATURE" in log
    assert "股上限'" not in js and "'試算 '+" in js                                                           # 沒有資格狀態時不寫成「可以買幾股」
    assert "APP='3.48.0'" in (ROOT / "mobile/src/engine.js").read_text(encoding="utf-8")                      # 計分引擎沒有動


def test_every_list_export_from_the_desktop_carries_its_cutoff_and_nature():
    app, desk = (ROOT / "app.py").read_text(encoding="utf-8"), (ROOT / "kosto/desk.py").read_text(encoding="utf-8")
    assert "性質=EXPORT_NOTE" in app and "資料截止=" in app and "不是成交，也不是可新增部位" in app
    assert "asof=s[\"asof\"],nature=nature" in desk and "資料截止=s[\"asof\"],性質=nature" in desk


# ------------------------------------------------------------------ 手機版的圖：字不縮小、不超出畫布
def _charts() -> dict:
    from kosto import plates as PL
    fr = [{"name": "相對強度 120 日（跳過最近 20 日）", "sub": "全母池排序相關 +0.012、平均換掉 3.4 檔、母池換 21%", "v": .012, "lo": -.02, "hi": .05}, {"name": "開盤買、收盤賣", "sub": "費半大漲・常態", "v": -.03, "lo": -.05, "hi": -.01}, {"name": "乙", "v": .0}]
    days = pd.bdate_range("2026-05-06", periods=120)
    y = lambda a: np.r_[1.0, np.cumprod(1 + a + .01 * np.sin(np.arange(119)))]                             # noqa: E731
    return {"區間圖": PL.forest_plate(fr, left=250, fmt=lambda q: f"{q:+.2%}", both=True),
            "前後圖": PL.shift_plate([{"name": "短線", "sub": "相鄰名單自相關 0.6", "a": .474, "b": .005}, {"name": "乙", "a": .3, "b": .04}], .05, both=True),
            "曲線圖": PL.curves_plate([{"name": f"年化資訊比率 {q}", "y": [q * .08 * k for k in range(1, 6)], "c": "b"} for q in (.5, 1, 1.5, 2)], [1, 2, 3, 4, 5], w=560, h=300, both=True, xlab=lambda i: f"第 {i} 次"),
            "權重圖": PL.weight_plate([{"name": "營收年增率相對同業中位數", "w": .175, "g": 6}, {"name": "低特異波動", "w": .10, "g": 5}, {"name": "丙", "w": .004, "g": None}], both=True),
            "走勢圖": BR.race([{"name": "合成4793", "y": y(.004)}, {"name": "台灣之光控股", "y": y(.0)}, {"name": "合成9551", "y": y(.001)}, {"name": "0050", "y": y(.0005), "base": True}], both=True, dates=days)}


@pytest.mark.parametrize("k", ["區間圖", "前後圖", "曲線圖", "權重圖", "走勢圖"])
def test_every_labelled_chart_has_a_phone_version_with_text_inside_the_canvas(k):
    from kosto import plates as PL
    h = _charts()[k]
    assert h.startswith("<div class='kq-desk p") and h.count("<svg") == 2
    ph = h[h.index("<div class='kq-mob p"):]
    w = float(re.search(r"viewBox='0 0 ([\d.]+) ", ph)[1])
    assert w == PL.PH_W <= 370                                                                             # 390 寬的手機，內容區 358：字幾乎不縮小（以前 560～980 整張縮，字剩 5～8 px）
    ph = re.sub(r"<g class='hv'>.*?</g>", "", ph)                                                          # 滑過才出現的小框另外有自己的邊界處理
    seen = 0
    for m in re.finditer(r"<text([^>]*)>(.*?)</text>", ph):
        x, t = float(re.search(r"x='(-?[\d.]+)'", m[1])[1]), re.sub("<[^>]+>", "", m[2])
        n, a = PL._tw(t, 13), (re.search(r"text-anchor='(\w+)'", m[1]) or [0, "start"])[1]
        lo, hi = (x, x + n) if a == "start" else (x - n, x) if a == "end" else (x - n / 2, x + n / 2)
        seen += 1
        if a != "middle" and len(t) <= 24:                                                                 # 很長的說明另外看
            assert lo >= -3 and hi <= w + 6, (k, t, round(lo), round(hi))
    assert seen >= 4


def test_the_desktop_chart_is_unchanged_unless_the_phone_version_is_asked_for():
    from kosto import plates as PL
    r = [{"name": "a", "v": .02, "lo": .01, "hi": .03}]
    one, two = PL.forest_plate(r), PL.forest_plate(r, both=True)
    assert one.count("<svg") == 1 and one in two and PL.forest_plate([], both=True) == ""
