"""v3.49.3：明亮雜誌風（電腦版）＋歷次審查意見的錯誤修正。全部是新測試；舊測試只改版本號。"""
import ast
import re
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from kosto import charts as C
from kosto import loop_page as LPG
from kosto import ui

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def _app_func(name: str, ns: dict):
    tree = ast.parse(APP)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), "app.py", "exec"), ns)  # noqa: S102
    return ns[name]


# ---------------------------------------------------------------- 1. 雜誌風版面
def test_magazine_layer_in_both_modes():
    light, dark = ui.css(False), ui.css(True)
    assert light.count("{") == dark.count("{")                                      # 同一套版面（v2.2.2 的規則）
    for s in ("v3.49.9 雜誌版面", "--serif:", ".kq-h .t { font-family:var(--sans)", "border-top: 1px solid var(--line)",                     # 3.49.9 改版：白紙、黑體大標；3.52.0 使用者要求精緻、資訊密度高：粗黑線一律改成細線（skin.refine）
              ".kq-top { display:block !important; background:transparent", "table.kq th, table.kq td { border-left:0", "[data-baseweb=\"tab-highlight\"]",
              ".kq-verdict { background:transparent"):
        assert s in light, s
    assert light.rfind("v3.49.9 雜誌版面") > light.rfind("v3.35 駕駛艙")               # 雜誌層在最後，才蓋得過前面各層
    assert "--bg:#f3f5fa" in light and "--panel:#ffffff" in light and "--ink:#0e1a33" in light and "--shadow:none" in light and "--shadow:none" in dark
    for k in ("ink", "ok", "warn", "bad", "off"):
        assert k in ui.PALETTE[True] and k in ui.PALETTE[False], k
    assert "border-radius:14px" not in dark and "#ea580c" not in dark                # 舊規則照舊


def test_status_lights_are_not_up_down_colors():
    """同儕審查：燈號（藍／琥珀／紫紅／灰）要和紅漲綠跌分開。"""
    h = ui.light("green", "正常")
    assert "var(--ok)" in h and ui.DOWN not in h and ui.UP not in h
    assert "var(--bad)" in ui.light("red", "x") and "var(--warn)" in ui.light("amber", "x") and "var(--off)" in ui.light("gray", "x")
    for lv in ("green", "amber", "red", "gray"):
        for dk in (True, False):
            c = ui.status_hex(lv, dk)
            assert c.startswith("#") and c.lower() not in (ui.UP.lower(), ui.DOWN.lower(), "#16a35f", "#f0464b")
    assert all(c.startswith("var(--") for _, c in LPG.LIGHT.values())
    assert [n for n, _ in LPG.LIGHT.values()] == ["警示", "留意", "正常", "未開始"]
    assert '{"green": "#16a35f", "amber": "#e9a23b", "red": "#f0464b"}' not in APP
    assert "status_hex(" not in APP                                                    # app 內用 CSS 變數，不依賴 DARK（驗證腳本會單獨執行函式）
    assert "style='stroke:var(--ok)'" in ui.gauge(.5, "5/8", color=ui.status_color("green"))


def test_streamlit_theme_is_light_magazine():
    for p in (ROOT / ".streamlit" / "config.toml", ROOT / "streamlit_config_COPY.txt"):
        t = p.read_text(encoding="utf-8")
        assert 'base = "light"' in t and 'backgroundColor = "#f3f5fa"' in t and 'primaryColor = "#2552aa"' in t, p                 # 3.52.0 強調色改深藍
        assert "disconnectedSessionTTL = 60" in t
    import plotly.io as pio
    cw = [c.lower() for c in pio.templates["kosto"].layout.colorway]
    assert C.UP.lower() not in cw and C.DOWN.lower() not in cw                       # 系列色不和漲跌色撞
    assert C.THEME[False][0] == "#ffffff"


# ---------------------------------------------------------------- 2. 時點來源徽章
def test_seal_badge_official_preview_none():
    ns = {"RES": None, "ui": ui}
    f = _app_func("seal_badge", ns)
    off = {"loop": {"role": "official", "seal": {"kind": "sealed_2300", "data_asof": "2026-12-18"}}}
    assert "正式封存 12/18" in f(off) and "kq-src ok" in f(off)
    part = {"loop": {"role": "official_partial", "seal": {"kind": "sealed_2300", "data_asof": "2026-12-18"}}}
    assert "資料不完整" in f(part)
    pre = {"loop": {"role": "audit", "seal": {"kind": "close_preview", "data_asof": "2026-12-18"}}}
    assert "收盤試算" in f(pre) and "不進驗效" in f(pre) and "kq-src prev" in f(pre)
    assert f({}) == "" and f({"loop": {}}) == ""
    assert "+ seal_badge())" in APP


# ---------------------------------------------------------------- 3. 換股日不再當資料日（3.49.2 F1 的同類錯誤）
def test_no_signal_date_as_data_date_labels():
    assert not re.search(r"資料到 \{B\.sig_dates\[-1\]", APP)
    assert "前一日收盤到 {B.sig_dates[-1]" not in APP
    assert 'RDAY = pd.Timestamp(B.meta["q_days"][-1]) if HAS_Q else data_day(B)' in APP
    assert '{"price": str(data_day(B).date())}' in APP
    assert APP.index("def data_day(") < APP.index("RDAY = ")                          # 定義在用之前


# ---------------------------------------------------------------- 4. 成本口徑寫明（同儕審查：0050 與個股滑價不同）
def test_cost_note_written():
    cfg = (ROOT / "config" / "default.yaml").read_text(encoding="utf-8")
    assert "0.671%" in cfg and "0.371%" in cfg and "0.471%" in cfg
    from kosto.backtest import Spec
    s = Spec(H=20, step=5)
    assert abs(2 * s.etf_cost + 0.001 - 0.00371) < 1e-6                              # 註記的數字與程式一致
    src = (ROOT / "kosto" / "vreport.py").read_text(encoding="utf-8")
    assert "成本口徑：個股來回 0.671%" in src


def test_version():
    from kosto import __version__
    assert __version__ == "3.54.0"
