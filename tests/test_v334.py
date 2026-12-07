"""v3.34：模型全面體檢（kosto/checkup.py）、我有 X 元怎麼買（kosto/allocator.py）、資安股地圖（kosto/cyber.py）、快訊不再整片橘色。"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import allocator as AL
from kosto import checkup as CK
from kosto import cyber as CY

ROOT = Path(__file__).resolve().parents[1]


def _toy_bundle(n_days=600, n=60, seed=1):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2023-01-02", periods=n_days)
    R = rng.normal(0.0004, 0.02, (n_days, n))
    R[:, 0] += 0.0015                                                 # 第 0 檔＝最大權值股，報酬較高
    sp = np.arange(0, n_days, 5)
    M = np.tile(np.r_[60.0, np.linspace(10, 1, n - 1)], (len(sp), 1))
    bench = (R[:, :50] * (M[0, :50] / M[0, :50].sum())).sum(axis=1)
    tick = ["2330"] + [f"{1000 + k}" for k in range(1, n)]
    return SimpleNamespace(days=days, tickers=tick, sig_pos=sp, a={"R": R, "MCAP": M, "BENCH": bench})


def test_anchor_stock_nav_and_cap_index():
    B = _toy_bundle()
    tk, j = CK.anchor(B)
    assert (tk, j) == ("2330", 0)
    nav = CK.stock_nav(B, 0)
    assert abs(nav.iloc[-1] - np.prod(1 + B.a["R"][:, 0])) < 1e-9
    full, w = CK.cap_index(B, 50)
    ex, wa = CK.cap_index(B, 50, exclude=0)
    assert np.allclose(full.values[1:], B.a["BENCH"][1:])                 # 前 50 大市值加權＝這個玩具的 0050
    assert abs(wa.dropna().iloc[-1] - 60 / (60 + np.linspace(10, 1, 59)[:49].sum())) < 1e-9
    assert not np.allclose(ex.values[1:], full.values[1:])
    at = CK.attribution(B, 0, since=B.days[300])
    assert abs(at["anchor"] + at["rest"] - at["total"]) < 1e-9 and 0 < at["anchor_share"] < 2


def test_anchor_falls_back_to_largest_cap():
    B = _toy_bundle()
    B.tickers = ["9999"] + B.tickers[1:]
    assert CK.anchor(B) == ("9999", 0)
    B.a["MCAP"] = B.a["MCAP"][:, ::-1].copy()
    B.tickers = list(reversed(B.tickers))
    assert CK.anchor(B)[0] == "9999"


def test_window_stats_and_active_start():
    idx = pd.bdate_range("2023-01-02", periods=800)
    nav = pd.Series(np.r_[np.ones(100), np.cumprod(1 + np.full(700, 0.001))], idx)
    ws = CK.window_stats(nav)
    assert set(ws) >= {"1m", "3m", "6m", "ytd", "1y", "2y", "all"}
    assert abs(ws["1m"]["ret"] - (1.001 ** 21 - 1)) < 1e-9 and ws["1y"]["mdd"] == 0.0
    assert CK.active_start(nav) == idx[100] - pd.Timedelta(days=1)


def test_relswitch_no_lookahead_and_weights():
    idx = pd.bdate_range("2023-01-02", periods=400)
    model = pd.Series(np.cumprod(1 + np.r_[np.full(200, -0.001), np.full(200, 0.002)]), idx)
    core = pd.Series(np.cumprod(1 + np.full(400, 0.0005)), idx)
    nav, w = CK.relswitch(model, core, look=126)
    assert len(nav) == 400 and set(w.unique()) <= {0.3, 0.7}
    assert w.iloc[150] == 0.7                                             # 模型落後 → 0050 七成
    assert w.iloc[-1] == 0.3                                              # 模型後來領先 → 0050 三成
    cut = 300                                                             # 改掉之後的資料，之前的淨值不變（不偷看）
    m2 = model.copy()
    m2.iloc[cut:] *= 0.5
    n2, _ = CK.relswitch(m2, core, look=126)
    assert np.allclose(nav.iloc[:cut].values, n2.iloc[:cut].values)
    assert CK.weights_of("K7", model, core) == {"0050": 0.3, "mid": 0.7}
    assert CK.weights_of("K8") == {"0050": 0.7, "mid": 0.3}


def test_candidates_evaluate_choose_rules():
    idx = pd.bdate_range("2021-01-04", periods=900)
    rng = np.random.default_rng(5)
    b = pd.Series(np.cumprod(1 + rng.normal(0.0006, 0.012, 900)), idx)
    good = pd.Series(np.cumprod(1 + rng.normal(0.0012, 0.012, 900)), idx)
    ts = pd.Series(np.cumprod(1 + rng.normal(0.0008, 0.02, 900)), idx)
    cands = CK.candidates({"short": good, "mid": good, "long": good}, b, ts)
    assert {"K1", "K2", "K3", "K4", "K5", "K6", "K7", "K8"} <= set(cands)
    ev = CK.evaluate(cands, b)
    assert set(ev["key"]) == set(cands) and ev.loc[ev["key"] == "K3", "ref_only"].iloc[0]
    pick = CK.choose(ev)
    assert pick["passed"] and pick["key"] not in CK.REF_ONLY
    bad = pd.Series(np.cumprod(1 + rng.normal(-0.0005, 0.02, 900)), idx)
    ev2 = CK.evaluate(CK.candidates({"mid": bad, "long": bad}, b, ts), b)
    p2 = CK.choose(ev2)
    assert p2["key"] == CK.FALLBACK and not p2["passed"]
    assert CK.choose(None)["key"] == CK.FALLBACK
    assert CK.RULE == {"mdd_tol": 0.02, "last1y_tol": 0.03}                # 規則先寫好（docs/v3.34_protocol.md）


def test_allocator_order_shares_fees_and_small_amounts():
    st = [{"code": c, "name": c, "price": p, "w": w, "why": "x"} for c, p, w in
          [("3017", 1200, 0.25), ("2383", 900, 0.2), ("6669", 2500, 0.18), ("2368", 300, 0.14), ("3653", 800, 0.12), ("2454", 2000, 0.11)]]
    core = {"code": "0050", "name": "元大台灣50", "price": 100.95}
    r = AL.plan(100_000, {"0050": 0.5, "stocks": 0.5}, core, None, st)
    rows = r["rows"]
    assert [x["code"] for x in rows][:2] == ["0050", "3017"] and rows[0]["role"] == "核心 ETF"
    spent = sum(x["cost"] + x["fee"] for x in rows)
    assert abs(spent + r["cash"] - 100_000) < 1e-6 and 0 <= r["cash"] < 100.95 + 50      # 零股湊不整的餘額留給 0050
    assert all(x["shares"] * x["price"] == x["cost"] for x in rows)
    assert AL.fee_of(10_000, 0.6, 1) == 8 and AL.fee_of(500, 0.6, 20) == 20
    small = AL.plan(20_000, {"0050": 0.3, "stocks": 0.7}, core, None, st, min_pos=3000)
    assert small["dropped"] and all(x["budget"] >= 3000 - 1e-9 for x in small["rows"] if x["role"] == "模型個股")
    tiny = AL.plan(10_000, {"0050": 0.0, "stocks": 1.0}, core, None, [{"code": "6669", "name": "x", "price": 2500, "w": 1.0}], min_pos=20_000)
    assert [x["code"] for x in tiny["rows"]] == ["0050"]                  # 一檔都不夠 → 全部放核心 ETF
    anc = AL.plan(100_000, {"0050": 0.6, "TSMC": 0.1, "stocks": 0.3}, core, {"code": "2330", "name": "台積電", "price": 1500.0}, st)
    assert [x["role"] for x in anc["rows"]][:2] == ["核心 ETF", "權值股"] and anc["rows"][1]["shares"] == 6
    assert AL.shares_for(1000, 0) == 0


def test_cyber_data():
    cats = {c[0] for c in CY.CATS}
    assert {"網路安全", "身分與存取（IAM／零信任）", "晶片與硬體信任根", "AI 安全", "系統整合與代理"} <= cats
    assert len(CY.TW) == 20 and len({t[0] for t in CY.TW}) == 20
    assert all(t[2] in {c[0].split("（")[0] for c in CY.CATS} for t in CY.TW)
    assert any("Gartner" in f[2] for f in CY.FACTS) and all(u == "" or u.startswith("https://") for *_, u in CY.FACTS)
    assert any("14.5%" in v for v in CY.VERDICT)


def test_flash_not_orange_and_app_docs():
    from kosto import flash as F
    from kosto import morning as M
    from kosto import ui
    assert "#e8590c" not in F.LEVEL_COL and F.STANCE["watch"][1] != "#e8590c" and M.STANCE_ZH["watch"][1] != "#e8590c"
    css = ui.css(True)
    assert "#ea580c" not in css and ".kq-mrow" in css
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for s in ("def checkup_section", "def checkup_data", "def money_section", "def cyber_html", "CK.choose(", "AL.plan(", "checkup_section()",
              "money_section()", "🛡️ 資安股", "tab=cyber"):
        assert s in app, s
    pro = (ROOT / "docs" / "v3.34_protocol.md").read_text(encoding="utf-8")
    for s in ("K1", "K8", "Calmar", "2 個百分點", "3 個百分點", "選股因子不變", "台積電"):
        assert s in pro, s
    notes = (ROOT / "docs" / "v3.34_notes.md").read_text(encoding="utf-8")
    for s in ("資安", "0050", "台積電", "10 萬", "橘"):
        assert s in notes, s
    assert '__version__ = "3.34.0"' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
