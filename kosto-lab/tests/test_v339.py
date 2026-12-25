"""v3.39：進場方式檢驗（等拉回 vs 開盤買）。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import entry as EN

ROOT = Path(__file__).resolve().parents[1]


def _bundle(n_days=320, n=12, seed=4, jump=0.0):
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2025-01-01", periods=n_days)
    r = rng.normal(0.001, 0.012, (n_days, n))
    C = 100 * np.cumprod(1 + r, axis=0)
    gap = rng.normal(0, 0.006, (n_days, n))
    O = np.vstack([C[:1], C[:-1]]) * (1 + gap)
    H = np.maximum(O, C) * (1 + np.abs(rng.normal(0, 0.004, (n_days, n))))
    L = np.minimum(O, C) * (1 - np.abs(rng.normal(0, 0.004, (n_days, n))))
    if jump:                                                        # 前 3 檔每天開高 jump、整天不回頭（一定超過追價上限、也不會拉回）
        for j in range(3):
            for t in range(1, n_days):
                O[t, j] = C[t - 1, j] * (1 + jump)
                C[t, j], H[t, j], L[t, j] = O[t, j], O[t, j] * 1.001, O[t, j] * 0.999
    V = np.full((n_days, n), 1e6)
    R = np.vstack([np.zeros(n), C[1:] / C[:-1] - 1])                # 還原報酬（沒有除權息）＝收盤對收盤
    R = np.vstack([np.zeros(n), C[1:] / C[:-1] - 1])
    a = {"Q_O": O, "Q_H": H, "Q_L": L, "Q_C": C, "Q_V": V, "R": R.astype(np.float32), "BENCH": np.full(n_days, 0.0005)}
    pos = np.arange(80, n_days - 25, 5)
    return SimpleNamespace(a=a, days=days, sig_pos=pos, sig_dates=days[pos], tickers=[f"{3000 + i}" for i in range(n)],
                           meta={"q_days": [str(d.date()) for d in days]})


def _tranches(B, k=4, slots=4):
    rows = []
    for m, i in enumerate(range(len(B.sig_pos))):
        picks = [B.tickers[(m + q) % len(B.tickers)] for q in range(k)]
        rows.append({"i": i, "date": B.sig_dates[i], "slot": m % slots, "picks": picks})
    return pd.DataFrame(rows)


def test_new_buys_only_counts_new_names():
    tr = pd.DataFrame({"i": [0, 1, 2], "slot": [0, 0, 1], "picks": [["a", "b"], ["b", "c"], ["a"]]})
    assert EN.new_buys(tr) == [(0, ["a", "b"]), (1, ["c"]), (2, ["a"])]


def test_fill_rules():
    A = {"O": np.array([[10.0], [9.8], [9.5]]), "L": np.array([[9.9], [9.6], [9.4]]), "C": np.array([[10.0], [10.0], [10.0]])}
    assert EN._fill(A, 0, 0, 2, 9.7) == (1, 9.7)                    # 第二天盤中碰到限價
    assert EN._fill(A, 0, 0, 2, 9.85) == (1, 9.8)                   # 開盤就低於限價 → 開盤價
    assert EN._fill(A, 0, 0, 2, 9.0) is None


def test_simulate_and_summary_shapes():
    B = _bundle()
    tr = _tranches(B)
    sim = EN.simulate(B, tr, "mid", 20, {i: ["3010", "3011"] for i in tr["i"]})
    assert set(sim["rule"]) == {"A", "B", "C", "D", "E", "F"}
    a = sim[sim["rule"] == "A"]
    assert a["filled"].all() and np.allclose(a["ret"], a["ret_A"])
    sm = EN.summarize(sim).set_index("rule")
    assert sm.loc["A", "fill"] == 1.0 and sm.loc["C", "fill"] <= sm.loc["B", "fill"] <= 1.0
    assert sm.loc["D", "avg_0050"] == sim[sim["rule"] == "D"]["ret_0050"].mean()
    c = sim[sim["rule"] == "C"]
    u = c[~c["filled"]]                                                 # v3.49.8：買不到只能等期滿再買 0050；整段 0050 只當情境上限
    assert (u["ret_cash"] == 0).all() and np.allclose(u["ret_bound"], u["bench"]) and (u["ret_0050"] < u["bench"]).all()


def test_gap_up_names_are_skipped_by_current_rule_and_counted():
    B = _bundle(jump=0.04)                                          # 前 3 檔每天開高 4%
    tr = _tranches(B, k=4)
    sim = EN.simulate(B, tr, "mid", 20)
    b = sim[(sim["rule"] == "B") & sim["ticker"].isin(["3000", "3001", "3002"])]
    a = sim[(sim["rule"] == "A") & sim["ticker"].isin(["3000", "3001", "3002"])]
    assert a["over_chase"].all() and b["filled"].mean() < 0.5
    ms = EN.missed(sim)
    assert ms["n"] > 0 and 0 < ms["share"] < 1
    nb = EN.no_buy_days(sim, thr=0.5)
    assert nb["n"] >= 1 and "avg_A" in nb


def test_decide_rule():
    t = pd.DataFrame({"rule": ["A", "B", "C", "E"], "avg_0050": [0.012, 0.010, 0.013, 0.0105], "h1": [0.011, 0.009, 0.008, 0.0095],
                      "h2": [0.013, 0.011, 0.018, 0.0115]})
    d = EN.decide(t)
    assert d["changed"] and d["rule"] == "A"                         # C 平均最高但前半比 B 差；E 只多 0.05pp
    t2 = t.assign(h1=[0.008, 0.009, 0.008, 0.0095])
    assert not EN.decide(t2)["changed"]
    assert EN.decide(pd.DataFrame())["rule"] == "B"


def test_summary_and_advice():
    B = _bundle()
    tr = _tranches(B)
    R = SimpleNamespace(B=B)
    out = EN.summary(R, {"mid": (tr, "X", 100, None, 20)}, with_alts=False)
    d = out["mid"]
    assert isinstance(d["table"], pd.DataFrame) and len(d["table"]) == 6 and d["n_lists"] > 0
    assert "依預先寫好的判定" in EN.advice(d)
    assert "error" in EN.summary(SimpleNamespace(B=SimpleNamespace(a={}, meta={})), {})


def test_wiring():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def entry_section" in src and 'safe_block("進場方式檢驗", entry_section, h)' in src and "def entry_compute" in src
    assert "價位都比追價上限高（不是沒推薦）" not in src and "取得新價" in src
    cli = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert 'res["entry"] = entry.summary(R, setups)' in cli and '"entry"' in cli
    assert (ROOT / "docs" / "v3.39_protocol.md").exists() and '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
