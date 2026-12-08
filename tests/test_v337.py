"""v3.37：展望（預期績效、業績成長）納入反彈清單與影子模型 W14；持股健檢（停損還是續抱）。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import holdcheck as HC
from kosto import qrebound as QR
from kosto import watch as W

ROOT = Path(__file__).resolve().parents[1]
FS = ["f_roe", "f_eps_yoy", "f_rev_yoy3", "f_eps_rev", "f_rev_surprise", "f_rev_accel", "t_mom20"]


def _toy(n_days=700, n=60, seed=5):
    rng = np.random.default_rng(seed)
    R = rng.normal(0.0003, 0.015, (n_days, n)).astype(np.float32)
    R[-20:, :10] -= 0.012                                   # 前 10 檔最近跌深
    R[-3:, :6] += 0.03                                      # 其中 6 檔開始反彈
    pos = np.arange(60, n_days, 5)
    S = len(pos)
    U = np.full((S, n, len(FS)), 40000, np.uint16)
    U[:, :, 3:6] = 50000
    U[:, :3, :6] = 60000                                    # 0～2：績優、展望佳
    U[:, 3:6, 3:6] = 10000                                  # 3～5：績優但展望弱
    U[:, 8:10, :3] = 5000                                   # 8、9：不是績優
    FWD = rng.normal(0.002, 0.03, (3, S, n)).astype(np.float32)
    days = pd.bdate_range("2023-06-01", periods=n_days)
    a = {"R": R, "U": U, "FWD": FWD, "MCAP": np.tile(np.linspace(2e11, 1e9, n), (S, 1)).astype(np.float32),
         "TRADE": np.ones((S, n), bool), "RSI14": np.full((S, n), 40, np.float32), "RANKS": np.ones((5, S, n), np.int16)}
    return SimpleNamespace(a=a, days=days, sig_dates=days[pos], sig_pos=pos, factors=FS, tickers=[f"{1000 + i}" for i in range(n)],
                           meta={"names": [f"股{i}" for i in range(n)], "sectors": ["電子"] * n})


# ------------------------------------------------------------------ 展望分數
def test_outlook_score_needs_three_items():
    U = np.zeros((3, 4), np.uint16)
    fs = ["f_eps_rev", "f_rev_surprise", "f_rev_accel", "x"]
    U[0, :3] = 65535
    U[1, :2] = 65535                                        # 只有兩項 → 不算
    U[2, :3] = 1
    sc, parts = HC.outlook(U, fs)
    assert abs(sc[0] - 1) < 1e-9 and np.isnan(sc[1]) and abs(sc[2]) < 1e-9 and set(parts) == {"f_eps_rev", "f_rev_surprise", "f_rev_accel"}
    sc2, p2 = HC.outlook(U, ["a", "b", "c", "d"])
    assert np.isnan(sc2).all() and p2 == {}


# ------------------------------------------------------------------ 反彈清單＋展望
def test_rebound_outlook_variant_filters_weak_outlook():
    B = _toy()
    fn = QR.counts(B)
    assert fn["drop_q"] >= fn["drop_q_g"] >= fn["drop_q_g_b"] and "drop_q_g" in fn
    L = QR.latest(B, need_bounce=False, use_outlook=True)
    assert L and all(x["j"] not in (3, 4, 5, 8, 9) for x in L) and all(x["outlook"] >= QR.OUT_MIN for x in L)
    L0 = QR.latest(B, need_bounce=False, use_outlook=False)
    assert any(x["j"] in (3, 4, 5) for x in L0)                      # 不加展望時，展望弱的績優股也會出現
    bt = QR.backtest(B)
    assert set(bt) >= {"drop_q_g", "drop_q_g_b", "verdict", "verdict_g"}
    assert QR.verdict({"drop_q_g_b": {"20 日": {"mean": 0.01, "hit": 0.6, "dates": 40}}}, key="drop_q_g_b")[0] == "pass"


# ------------------------------------------------------------------ 持股健檢
def test_base_table_and_recover_stats():
    B = _toy()
    tab = HC.base_table(B, years=5)
    assert len(tab) > 1000 and {"dd60", "out", "r60", "max20", "max60", "max120"} <= set(tab.columns)
    assert (tab["dd60"] <= 1e-9).all()
    m = tab.dropna(subset=["max20", "max60", "max120"])
    assert (m["max60"] >= m["max20"] - 1e-9).all() and (m["max120"] >= m["max60"] - 1e-9).all()       # 越長越容易碰到
    s5 = HC.recover_stats(tab, 0.05, -0.15, 0.5, min_n=50)
    s20 = HC.recover_stats(tab, 0.20, -0.15, 0.5, min_n=50)
    assert s5["same"]["p60"] > s20["same"]["p60"] and s5["same"]["n"] >= 50
    assert HC.recover_stats(tab, -0.05, -0.15, 0.5, min_n=50)["same"]["p20"] > 0.9          # 已經賺錢：幾乎一定「回到成本」
    big = HC.recover_stats(tab, 0.05, -0.15, 0.5, min_n=10 ** 9)
    assert big["group"].startswith("全部股票")
    assert HC.recover_stats(pd.DataFrame(), 0.1, -0.1, 0.5) == {}


def test_base_table_uses_only_past_for_grouping():
    B = _toy()
    i = int(B.sig_pos[-30])
    R = np.nan_to_num(np.asarray(B.a["R"], float))
    P = np.cumprod(1 + R, axis=0)
    tab = HC.base_table(B, years=5)
    k = len(B.sig_pos) - 30
    row = tab[tab["k"] == k].iloc[0]
    assert abs(row["dd60"] - (P[i, 0] / P[i - 59:i + 1, 0].max() - 1)) < 1e-6
    assert abs(row["max20"] - (P[i + 1:i + 21, 0].max() / P[i, 0] - 1)) < 1e-6


def test_stock_now():
    B = _toy()
    x = HC.stock_now(B, 0)
    assert x["dd60"] < 0 and x["outlook"] > 0.85 and set(x["parts"]) >= {"獲利上修", "營收驚喜"}


def test_advise_rules():
    st = lambda p: {"same": {"p60": p}}                       # noqa: E731
    assert HC.advise(-0.05, "keep", 0.3, st(0.2))[0] == "hold"                               # 模型規則優先
    assert HC.advise(-0.08, "out", 0.7, st(0.6))[0] == "wait"
    assert HC.advise(-0.08, "out", 0.7, st(0.4))[:2] == ("watch", "傾向換股")
    assert HC.advise(-0.08, "na", 0.7, st(0.6))[:2] == ("wait", "可以等，但設檢查點")
    assert "模型規則是換股" in HC.advise(-0.08, "out", 0.7, st(0.6))[1]
    assert HC.advise(-0.08, "out", 0.3, st(0.8))[0] == "switch"                              # 展望弱
    assert HC.advise(-0.08, "out", 0.5, st(0.2))[0] == "switch"                              # 回到成本機率低
    assert HC.advise(0.05, "out", 0.5, st(1.0))[0] == "own"
    c, h, n = HC.advise(-0.25, "out", 0.7, st(0.6), risk="高")
    assert c == "wait" and any("不要攤平" in x for x in n) and any("跌停" in x for x in n) and any("成本價不會影響" in x for x in n)
    assert HC.advise(-0.08, "na", float("nan"), {})[0] == "watch"


# ------------------------------------------------------------------ 影子模型 W14
def test_w14_registered_and_weights():
    it = {x["key"]: x for x in W.ITEMS}["W14"]
    assert it["since"] == "2026-12-09" and it["hz"] == ("mid", "long") and it["kind"] == "return"
    F = ["a", "f_eps_rev", "f_rev_surprise", "b"]
    R = SimpleNamespace(B=SimpleNamespace(factors=F), cfg={"research": {"overlay": {"b": 0.1}}})
    w0 = np.array([0.5, 0.0, 0.0, 0.5], np.float32)          # 原模型 a 0.5、b 0.5（其中 b 0.1 是疊加）
    out, spec = W.variant(R, "W14", "mid", "MCAP", 500, None, [w0, None], "spec")
    w = out[0]
    assert out[1] is None and spec == "spec"
    assert abs(w[1] - 0.075) < 1e-6 and abs(w[2] - 0.075) < 1e-6 and abs(w.sum() - 1) < 1e-5 and abs(w[3] - (0.1 + 0.75 * 0.4 / 0.9)) < 1e-5
    assert W.variant(SimpleNamespace(B=SimpleNamespace(factors=["a"]), cfg={"research": {}}), "W14", "mid", "MCAP", 500, None, [w0], "s") is None


# ------------------------------------------------------------------ App 接線與文件
def test_app_wiring_and_docs():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def holdcheck_section" in src and 'safe_block("持股健檢", holdcheck_section' in src and "def hold_base" in src
    assert 'key="rb_out"' in src and "use_outlook=use_outlook" in src and "verdict_g" in src
    assert (ROOT / "docs" / "v3.37_protocol.md").exists()
    assert '__version__ = "3.37' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
