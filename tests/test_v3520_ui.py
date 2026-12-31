"""3.52.0 畫面：使用者的三個要求——不要插圖佔版面、一頁看得完、理由寫清楚是技術／基本／籌碼哪一面（不再用「靠」「反證」）。"""
import ast
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

from kosto import deck as DK, openers, skin, ui

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def func(name: str, src: str = APP) -> str:
    n = next(x for x in ast.parse(src).body if isinstance(x, ast.FunctionDef) and x.name == name)
    return ast.get_source_segment(src, n)


def words(path: str) -> str:
    """檔案裡會顯示給人看的字：所有字串常數，不含文件字串與註解。"""
    t = ast.parse((ROOT / path).read_text(encoding="utf-8"))
    doc = {id(n.body[0].value) for n in ast.walk(t) if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)}
    return "\n".join(n.value for n in ast.walk(t) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in doc)


# ------------------------------------------------------------------ 用字
def test_the_two_words_the_user_could_not_understand_are_gone():
    for f in ("app.py", "kosto/deck.py", "kosto/facets.py", "kosto/desk.py", "kosto/compdecide.py", "kosto/note.py", "kosto/frontpage.py", "kosto/openers.py", "kosto/plates.py"):
        w = words(f)
        assert "反證" not in w and not re.search(r"[>「：]靠[^近山北]", w), f
    assert not re.search(r"\bBR\.(?:cards|tug|top|summary|same_line)\(", APP)                       # 舊元件留著給舊測試與回復用，App 不再叫用（裡面還有舊字樣）
    js = re.sub(r"//[^\n]*", "", (ROOT / "mobile/src/ui.js").read_text(encoding="utf-8"))
    assert "反證" not in js and "靠：" not in js


# ------------------------------------------------------------------ 沒有插圖
def test_home_and_picks_have_no_pictures():
    for n in ("page_home", "today_status", "cockpit", "tile_gate", "tile_market", "tile_live", "tile_next", "why_section", "list_board", "picks_head", "page_picks"):
        s = func(n)
        assert "<img" not in s and "PH." not in s and "static/art" not in s and "static/road" not in s, n
    assert "import photo" not in APP and "<img" not in "".join(openers.html(k) for k in openers.PAGES)


def test_an_expired_day_hides_the_old_list_on_the_front_page():
    """標題說「今日排名暫停」，下面就不能再擺一份有名次、有價格的名單。"""
    s = func("page_home")
    a = s[s.index("if paused() and not data_wait():"):s.index("header_tail(")]
    assert "st.expander(" in a and "回顧，不是今天的名單" in a and a.count("why_section") == 2 and a.index("st.expander(") < a.index("why_section")
    assert '"day"' in func("list_board") or 'day=f"{data_day(B):%m/%d} "' in func("board_kw")


# ------------------------------------------------------------------ 樣式：細線、字重、四種字級
def test_every_old_rule_is_rescaled_once():
    raw = "a{border-top:5px solid var(--ink);font-weight:900;font-size:34px} b{border-bottom:3px solid var(--ink)} c{font:900 64px/1 var(--sans)} d{font-size:13px;color:#2743d3}"
    c = skin.refine(raw)
    assert "top:5px" not in c and "3px solid var(--ink)" not in c and "900" not in c and "font-size:20.5px" in c and "29.2px" in c and "font-size:13px" in c and "#2552aa" in c
    assert skin.refine(c) == skin.refine(skin.refine(c)) or skin.px(15) == 15                      # 15px 以下不再縮
    for dark in (True, False):
        css = ui.css(dark)
        assert not re.search(r"font-weight:\s*(?:[89]00|650|750|850)", css.split("@font-face", 1)[1].split("}", 1)[1])
        assert not re.search(r"border(?:-top|-bottom)?:\s*[3-9]px solid var\(--(?:ink|kc|rc|lc)", css)


def lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .04045 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def ratio(a, b):
    x, y = sorted((lum(a), lum(b)), reverse=True)
    return (x + .05) / (y + .05)


def test_labels_can_be_read_in_both_modes():
    """「推薦」「風險高」這些標籤的字和底，兩種模式都要夠清楚。深色模式的「推薦」一開始是白字配淺藍，只有 2.1 倍。"""
    for dark, p in skin.PALETTE.items():
        for fg, bg in (("on", "accent"), ("tagtx", "tagbg"), ("ytx", "ybg"), ("gtx", "gbg"), ("muted", "bg"), ("text", "bg")):
            assert ratio(p[fg], p[bg]) >= 4.5, (dark, fg, bg)
        assert not {p["accent"], p["warn"], p["ok"]} & {p["up"], p["dn"]}
    assert set(skin.PALETTE[True]) == set(skin.PALETTE[False])


def test_state_words_no_longer_borrow_the_price_colours():
    for w in ("偏多", "偏空", "正向", "保守"):
        assert ui.UP not in ui.tone_badge(w) and ui.DOWN not in ui.tone_badge(w)
    from kosto import techcard as TC
    assert not {ui.UP, ui.DOWN} & set(TC.TONE_COLOR.values())
    from kosto import chainmap as CM
    for h in (TC.trend_bars(5), TC.trend_bars(1), CM.depth_bar(-2), CM.depth_bar(2), ui.steps([1, 2, 3])):               # 狀態用藍和琥珀
        assert not any(c in h for c in (ui.UP, ui.DOWN, "var(--up)", "var(--dn)")) and ("var(--gtx)" in h or "var(--ytx)" in h)
    for k in ("up", "dn"):
        assert f".kq-tt.{k} {{ color:var(--{'g' if k == 'up' else 'y'}tx) !important;" in skin.CSS


# ------------------------------------------------------------------ 元件
def test_head_tiles_and_gates():
    h = DK.head(["12/24", "", "資料到 12/24"], "標題", "說明", [("上限", "0%", ""), ("狀態", "暫停", "warn")])
    assert h.count("<h1>") == 1 and h.count("<span>") == 2 and "class='warn'" in h
    g = {"addable": 0.0, "steps": [{"k": k, "zh": k, "ok": i < 3, "why": "還差 12 份"} for i, k in enumerate("abcdef")]}
    x = DK.gates(g)
    assert x.count("<li") == 6 and x.count("<li class='ok'") == x.count("<path class='ok'") == 3 and x.count("<li class='at'") == x.count("<path class='at'") == 1 and "0%" in x and "還差 12 份" in x
    p = DK.perf([("短線", -.188, -.113), ("中線", -.179, -.128)], 39)
    assert "-18.8%" in p and "-11.3%" in p and "樣本還太少" in p and "還沒有上線以後的紀錄" in DK.perf([])
    q = DK.perf([("短線", -.13525, -.13075)])                                                      # 差用沒有四捨五入的數字相減：−13.5 和 −13.1 的差是 −0.5，不是 −0.4
    assert "<td>-13.5%</td><td>-13.1%</td><td>−0.5</td>" in q
    assert DK.spark([1, 2, 3, 4, 5, 6]).startswith("<svg") and DK.spark([1]) == ""


def test_the_seal_state_of_the_list_is_visible_where_a_horizon_is_chosen():
    s = func("seal_text") + func("picks_head")
    assert "開盤前已正式封存" in s and "沒有正式封存，這份不計入前瞻證據" in s and "歷史門檻" in s and "safe_value(seal_text, lt)" in s


# ------------------------------------------------------------------ 離線版：同一套面向，只顯示、不改分數
def test_offline_facets_are_display_only():
    node = shutil.which("node")
    if not node:
        pytest.skip("沒有 Node")
    d = Path(tempfile.mkdtemp())
    src = ["constants.js", "engine.js"]
    js = "\n".join((ROOT / "mobile/src" / f).read_text(encoding="utf-8") for f in src)
    u = (ROOT / "mobile/src/ui.js").read_text(encoding="utf-8")
    part = u[u.index("const FACES="):u.index("function how(){")]
    fmt = u[u.index("const fmt="):u.index("\n", u.index("const fmt="))]
    (d / "t.js").write_text(js + "\n" + fmt + "\nconst esc=x=>String(x);let s='TW',R;\n" + part + """
const f=sample('TW');R=calculate(f,groups0(f),20,Date.now());function groups0(a){return a.items[0].group}
const before=JSON.stringify(R.rows.map(r=>[r.t,r.score,r.parts]));
const out=R.rows.map(r=>({t:r.t,line:faceLine(r),pos:FACES.map(([k,ks])=>[k,facePos(r,ks)]),html:faceTable(r)}));
console.log(JSON.stringify({same:before===JSON.stringify(R.rows.map(r=>[r.t,r.score,r.parts])),out}))""", encoding="utf-8")
    r = subprocess.run([node, str(d / "t.js")], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-800:]
    x = json.loads(r.stdout)
    assert x["same"] and len(x["out"]) == 12
    tech = sorted(dict(q["pos"])["技術面"] for q in x["out"])
    assert tech[0] >= 0 and tech[-1] <= 100 and len(set(tech)) >= 10
    for q in x["out"]:
        p = dict(q["pos"])
        assert p["基本面"] is None and p["籌碼面"] is None and "看不到基本面和籌碼面" in q["html"]          # 只有價量的資料要直說，不能假裝有三面
        assert q["line"] == ("技術在前 30%" if p["技術面"] >= 70 else "技術面後 40%" if p["技術面"] < 40 else "技術面中段")


def test_small_moves_and_counts_read_properly():
    """還原價的漲跌常常不到一元：不能寫成「▼0」；「0／12 份」不能拆成兩行。"""
    from kosto import plates as PL
    assert ui.pts_fmt(-0.41, 687) == "0.41" and ui.pts_fmt(0, 687) == "0" and ui.pts_fmt(15, 1500) == "15" and "▼0.41" in ui.chg(-0.0006, px=687.0)
    g = {"addable": 0.0, "steps": [{"k": k, "zh": k, "ok": i < 3, "why": "中線不重疊的到期名單 0／12 份"} for i, k in enumerate("abcdef")]}
    assert "<span class='nb'>0／12 份</span>" in DK.gates(g) and PL._nb("名單 0／52 份") == "名單 <span class='nb'>0／52 份</span>"
    assert ".nb { white-space:nowrap; }" in skin.CSS
