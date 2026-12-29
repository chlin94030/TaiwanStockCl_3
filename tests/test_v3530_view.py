"""3.53.0 畫面與說明層：先寫加了幾分、再寫排在哪裡；沒有係數的面向只當參考；封存章跟著雜湊走；27 個比較一起校正；兩份審查指出會被當成買進指示的字全部拿掉。"""
import re
from pathlib import Path

import numpy as np
import pytest

from kosto import deck as DK, facets as FA, mint as MT, skin, stats

ROOT = Path(__file__).resolve().parents[1]


def row(n=1, **pts):
    p = {k: 0.0 for k in FA.BLOCKS} | pts
    p["total"] = sum(p[k] for k in FA.BLOCKS)
    pos = {"tech": 95.0, "fund": 60.0, "chip": 20.0, "value": 80.0, "calm": 50.0}
    return {"t": f"{2300 + n}", "j": n, "name": f"甲{n}", "sector": "半導體業", "rank": n, "pos": pos, "line": "技術在前 30%", "say": {k: "一句話" for k in FA.FACETS}, "care": ["要注意一", "要注意二"], "x": {},
            "ind": {k: [("t_rs120", "指標", .9), ("x", "沒有值", None)] for k in FA.FACETS}, "pts": p, "px": "100", "chg": "", "spark": list(range(20)), "detail": [], "missing": 0}


# ------------------------------------------------------------------ 分數條
def test_the_stack_is_drawn_to_one_scale_and_reads_the_same_numbers():
    rs = [row(1, tech=20, fund=8, calm=-4), row(2, tech=5, size=2, value=-1)]
    lim = DK.limits(rs)
    assert lim == (-4, 28)
    for r in rs:
        h = DK.stack(r["pts"], lim)
        w = {k: (float(a), float(b)) for k, a, b in re.findall(r"class='k-(\w+)' style='left:([\d.]+)%;width:([\d.]+)%'", h)}
        for k, (left, wid) in w.items():
            assert wid * 32 / 100 == pytest.approx(abs(r["pts"][k]), abs=.01) and 0 <= left <= 100 and left + wid <= 100.01
        zero = float(re.search(r"<s style='left:([\d.]+)%'", h)[1])
        assert zero == pytest.approx(100 * 4 / 32) and all((a >= zero - .01) == (r["pts"][k] > 0) for k, (a, _) in w.items())      # 加分在零線右邊，扣分在左邊
    assert "aria-label='技術面 +20.0、基本面 +8.0、穩定度 −4.0'" in DK.stack(rs[0]["pts"], lim) and DK.stack(None, lim) == ""


def test_a_facet_without_a_coefficient_is_only_a_reference():
    rs = [row(1, tech=20, fund=8)]
    h = DK.board(rs, {"tech": .6, "fund": .4, "value": 0.0, "chip": 0.0, "calm": 0.0}, None, pool="選池含法人", days=20)
    assert "直接加分 0%｜選池含法人" in h and "直接加分 0%｜只當參考" in h and h.count(" ref'><span class='lb'>") == 2 and "占分數 60%" in h
    assert not re.search(r"class='c k-chip \w+ ref'>.*?class='pt'>[+−]", h)
    assert DK.refs({"tech": 1.0, "fund": .0, "value": .1, "chip": .1}) == ("fund",) and DK.refs(None) == ()


def test_opposite_signs_are_said_out_loud():
    r = row(1, tech=-3.0, fund=2.0)
    r["pos"] = {**r["pos"], "fund": 30.0}
    h = DK.board([r], None, None)
    assert "但模型看的那幾項反而扣分" in h and "但模型看的那幾項有加分" in h


def test_long_lists_fold_on_phones_and_short_ones_do_not():
    assert "看全部 8 檔" in DK.board([row(n, tech=5) for n in range(1, 9)]) and "class='mo'" not in DK.board([row(n, tech=5) for n in range(1, 4)])
    assert ".kd-bd:has(> .mo:not([open])) > .r:nth-of-type(n+4)" in skin.CSS


def test_the_ring_and_the_words_agree():
    h = DK.ring(3, "0%")
    assert h.count("<path") == 6 and h.count("class='ok'") == 3 and h.count("class='at'") == 1 and "六關過了 3 關" in h and DK.ring(6, "5%").count("class='ok'") == 6


def test_the_race_needs_enough_days_and_the_same_dates():
    assert DK.race([0] * 5, [0] * 5) == "" and DK.race([0.0] * 12, [0.0] * 11) == "" and DK.race([float("nan")] * 12, [0.0] * 12) == ""
    h = DK.race(np.linspace(0, -.1, 20), np.linspace(0, .05, 20))
    assert "模型 -10.0%，同期 0050 +5.0%" in h and h.count("<path") == 3


def test_events_say_how_many_days_are_left():
    h = DK.events([("1/8", "非農", 12), ("1/11", "營收", 0), ("2/3", "沒有天數")])
    assert "12 天後" in h and "今天" in h and "<i>1月</i>8" in h and h.count("<small>") == 2


# ------------------------------------------------------------------ 票面
def test_the_seal_follows_the_digest():
    a, b = "ab" * 32, "ab" * 31 + "ac"
    assert MT.seal(a) == MT.seal(a) and MT.seal(a, True) != MT.seal(a, False) and "stroke-dasharray" in MT.seal(a, False) and "stroke-dasharray" not in MT.seal(a, True)
    x = "0" * 64
    assert MT.seal(x) != MT.seal("1" + x[1:]) and MT.seal("不是雜湊") and b != a
    from kosto.sealtime import digest
    e = {"date": "2026-12-22", "h": "mid", "days": 20, "picks": ["2330", "2317"], "w": [.6, .4]}
    assert MT.seal(digest(e)) != MT.seal(digest({**e, "w": [.61, .39]}))                                   # 權重動一點，圖就不一樣


def test_head_draws_the_seal_only_when_there_is_a_list():
    assert "mt-seal" not in DK.head(["a"], "標題") and "還沒正式封存" in DK.head(["a"], "標題", seed="ab" * 32, sealed=False) and "開盤前正式封存" in DK.head(["a"], "標題", seed="ab" * 32, sealed=True)
    assert "kd-hd off" in DK.head(["a"], "標題", stop=True)


def test_every_sector_gets_one_character():
    assert "光" in MT.chop("光電業") and "零" in MT.chop("電子零組件業") and "&lt;" in MT.chop("<b>") and "·" in MT.chop("")


# ------------------------------------------------------------------ 顏色
def test_facet_colours_exist_in_both_modes_and_never_borrow_price_colours():
    for p in skin.PALETTE.values():
        k = [p[f"k{x}"] for x in (*FA.FACETS, "size")]
        assert len(set(k)) == 6 and not set(k) & {p["up"], p["dn"], p["warn"]}
    css = skin.CSS
    assert all(f".k-{x} {{ --k:var(--k{x});" in css for x in (*FA.FACETS, "size")) and "prefers-reduced-motion" in css


# ------------------------------------------------------------------ 用詞
WORDS = re.compile("推薦|必買|穩賺|保證獲利")
OK_FILES = {"deck.py", "facets.py"}                                       # 說明「為什麼不用這些字」的檔頭


def test_no_visible_string_tells_the_reader_to_buy():
    """RC18 工單 06、另一份審查第 4 節：程式裡任何會顯示的字串都不能再有這些字（註解與說明文字除外）。"""
    import ast
    bad = []
    for f in [ROOT / "app.py", ROOT / "cli.py", *(ROOT / "kosto").glob("*.py"), *(ROOT / "kosto" / "us").glob("*.py")]:
        if f.name in OK_FILES:
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        docs = {id(n.body[0].value) for n in ast.walk(tree) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
        for n in ast.walk(tree):
            if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs and WORDS.search(re.sub(r"/\*.*?\*/", "", n.value, flags=re.S)):
                bad.append(f"{f.name}:{n.lineno}:{WORDS.search(n.value)[0]}")
    assert set(bad) <= {b for b in bad if b.startswith(("compare.py", "watch.py", "review.py"))} and len(bad) <= 3, bad       # 匯入別人檔案的欄位名、兩筆歷史登錄原文
    js = re.sub(r"//.*", "", (ROOT / "mobile" / "src" / "ui.js").read_text(encoding="utf-8"))
    assert not WORDS.search(js)


# ------------------------------------------------------------------ 檢定
def test_nothing_is_called_significant_unless_all_three_horizons_were_tested_together():
    r = np.random.default_rng(2)
    raw = lambda m=0.0: {**{k: (r.normal(m if k == "chip" else 0, .02, 300)).tolist() for k in FA.FACETS}, **{f"n{q}": r.normal(0, .02, 300).tolist() for q in range(4)}}      # noqa: E731
    one = FA.confirm({"mid": {"raw": raw(.02)}})
    assert one["n"] == 9 and not one["full"] and not any(v["ok"] for v in one["rows"].values())
    all3 = FA.confirm({h: {"raw": raw(.02 if h == "mid" else 0)} for h in ("short", "mid", "long")})
    assert all3["n"] == 27 and all3["full"] and all3["rows"][("mid", "chip")]["ok"] and sum(v["ok"] for v in all3["rows"].values()) <= 2


def test_holm_is_never_more_generous_than_a_single_test():
    p = [.001, .01, .03, .04, .2]
    a = stats.holm(p)
    assert all(x >= y for x, y in zip(a, p)) and a[0] == pytest.approx(.005) and a == sorted(a) and max(a) <= 1


def test_the_correction_table_names_its_limits():
    x = {"h": "mid", "pool": "P", "dates": 100, "first": "2019", "last": "2026", "facets": {k: {"hi": {"mean": .001, "t": 1, "n": 100}, "gap": {}} for k in FA.FACETS}, "count": [{"k": n, "mean": 0.0, "t": 0, "n": 100, "share": .2} for n in range(4)]}
    conf = {"n": 27, "full": True, "rows": {f"mid|{k}": {"mean": .001, "lo": -.002, "hi": .004, "ok": k == "chip"} for k in (*FA.FACETS, "n0", "n1", "n2", "n3")}}
    h = DK.proof_table(x, "中線", 20, conf)
    assert "三個期間 27 個比較一起做 Holm 校正" in h and h.count("校正後仍成立") == 1 and h.count("看不出差別") == 8 and "−0.20～+0.40" in h and "沒有扣成本" in h
    assert "三個期間算完才下結論" in DK.proof_table(x, "中線", 20, {**conf, "full": False, "rows": {k: {**v, "ok": False} for k, v in conf["rows"].items()}})
