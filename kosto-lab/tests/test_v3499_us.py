"""v3.49.9 美股：股息稅、台幣帳、前瞻結算、名單紀錄保全。"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _r5():
    s = importlib.util.spec_from_file_location("us_round5", ROOT / "scripts" / "us_round5.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_withholding_tax_only_hits_dividends_not_splits():
    m = _r5()
    raw = np.array([[100.0], [99.0], [49.5], [50.0], [np.nan], [51.0]])                                     # 第 1 天除息 2 元、第 2 天一拆二、第 4 天缺日
    adj = np.array([[1.0], [(99 + 2) / 100], [(99 + 2) / 100], [(99 + 2) / 100 * 50 / 49.5], [np.nan], [(99 + 2) / 100 * 51 / 49.5]])
    x = m.after_tax(adj, raw)[:, 0]
    assert x[1] / x[0] == pytest.approx((99 + 2 * .7) / 100, rel=1e-4)                                      # 只拿到七成股息
    assert x[2] == pytest.approx(x[1]) and x[3] / x[2] == pytest.approx(50 / 49.5) and np.isnan(x[4]) and x[5] / x[3] == pytest.approx(51 / 50)
    assert m.after_tax(adj, raw, tax=0.0)[-1, 0] == pytest.approx(adj[-1, 0])


def test_top_decile_and_ic_match_a_direct_loop():
    m = _r5()
    r = np.random.default_rng(0)
    T, N = 400, 150
    d, c = pd.bdate_range("2019-06-03", periods=T), [f"S{k}" for k in range(N)]
    C = np.exp(np.cumsum(r.normal(0, .02, (T, N)), 0))
    O = C * np.exp(r.normal(0, .005, (T, N)))
    O[300:, 3] = np.nan                                                                                     # 中途下市
    C[300:, 3] = np.nan
    F = {k: pd.DataFrame(r.normal(size=(T, N)), d, c) for k in m.B0_PRICE}
    U = pd.DataFrame(r.random((T, N)) < .9, d, c)
    t = m.factors_study(F, U, O, C, 10)
    x = next(q for q in t if q["factor"] == "RS120" and q["H"] == 20)["2014–2021"]
    last, got = pd.DataFrame(C).ffill().to_numpy(), []
    for s in range(10, T - 21, 5):
        y = np.where(np.isfinite(O[s + 21]), O[s + 21], last[s + 21]) / O[s + 1] - 1
        k = U.iloc[s].to_numpy() & np.isfinite(y)
        a = F["RS120"].iloc[s].to_numpy()[k]
        got.append(y[k][np.argsort(-a)[: int(round(k.sum() * .1))]].mean() - y[k].mean())
    assert x["dates"] == len(got) and x["top"] == pytest.approx(np.mean(got), abs=1e-5)


def test_saved_round5_results_are_consistent_with_their_own_rules():
    d = json.loads((ROOT / "kosto" / "data" / "us_round5.json").read_text(encoding="utf-8"))
    assert d["tests"] == 12 and d["supported"] == sum(r["support"] for r in d["factors"]) == 0
    for r in d["factors"]:
        assert r["support"] == (all(r[p]["top"] > 0 for p in ("2004–2013", "2014–2021", "2022–2026")) and r["全期"]["lo"] > 0)
    for r in d["lines"]:
        assert r["pass"] == all(r[f"TWD_{p}"]["pass"] for p in ("dev", "val", "blind"))
        for q in ("USD_dev", "TWD_dev"):
            assert r[q]["excess"] == pytest.approx(r[q]["cagr"] - r[q]["bench"], abs=2e-4)
    assert not any(r["pass"] for r in d["lines"]) and .003 < d["div_drag"]["dev"] < .009


def _bundle(T=80):
    d = pd.bdate_range("2026-08-03", periods=T)
    O = pd.DataFrame({"A": np.linspace(100, 120, T), "B": 50.0, "SPY": np.linspace(500, 510, T)}, d)
    return {"C": O.copy(), "O": O, "picks_log": []}


def test_us_forward_settlement_keeps_missing_seats_in_cash():
    from kosto.us import forward as F
    B = _bundle()
    O, d = B["O"], [str(x.date()) for x in B["O"].index]
    t = F.settle(B, [{"date": d[0], "h": "mid", "model": "M", "names": ["A", "ZZZ", "B"]}, {"date": d[70], "h": "mid", "model": "M", "names": ["A"]}, {"date": d[-1], "h": "mid", "model": "M", "names": ["A"]}])
    assert list(t["state"]) == ["到期", "持有中", "未進場"]
    k = (1 - F.COST) ** 2
    a, s = O["A"].iloc[21] / O["A"].iloc[1] * k - 1, O["SPY"].iloc[21] / O["SPY"].iloc[1] * k - 1
    assert t.at[0, "net"] == pytest.approx(.5 * a + (1 / 3) * 0 + (1 / 6) * (k - 1)) and t.at[0, "missing"] == 1         # 查不到的那席是 0，不是把比重分給別人
    assert t.at[0, "spy"] == pytest.approx(s) and t.at[1, "net"] == pytest.approx(O["A"].iloc[-1] / O["A"].iloc[71] * (1 - F.COST) - 1)


def test_us_summary_counts_only_non_overlapping_lists():
    from kosto.us import forward as F
    B = _bundle()
    d = [str(x.date()) for x in B["O"].index]
    q = {r["h"]: r for r in F.summary(F.settle(B, [{"date": x, "h": "mid", "model": "M", "names": ["A", "B"]} for x in d[:59]]))}["mid"]
    assert q["matured"] == 59 and q["independent"] == 3 and "不下判斷" in q["text"]
    assert F.summary(F.settle(B, []))[0]["text"] == "還沒有到期的名單"


def test_us_build_never_restarts_the_log_when_yesterday_is_unreadable(monkeypatch, tmp_path):
    import argparse
    import cli
    from kosto import vault as V
    from kosto.us import engine as UE
    monkeypatch.setattr(cli, "ART", tmp_path)
    monkeypatch.setenv("GITHUB_REPOSITORY", "someone/kosto-lab")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(V.time, "sleep", lambda *_: None)
    seen = {}

    def build(prev=None, log=None):
        seen["prev"] = prev
        n = {str(k): True for k in range(400)}
        return {"asof": "2026-12-24", "tickers": list(n), "universe": pd.Series(n), "fail": [], "picks": {}, "picks_log": (prev or {}).get("picks_log", []) + [{"date": "2026-12-24"}]}
    monkeypatch.setattr(UE, "build", build)
    monkeypatch.setattr(UE, "dumps", lambda B: b"x")
    err = {"e": RuntimeError("斷線")}

    def fetch(repo, tag, name, tok=None):
        if name == cli.US_LOG and err.get("bak"):
            return V.pack({"picks_log": [{"date": "2026-12-22"}, {"date": "2026-12-23"}]}, "2026-12-23", "US")
        raise err["e"]
    monkeypatch.setattr("kosto.remote.fetch_asset", fetch)
    a = argparse.Namespace(prev=None)
    with pytest.raises(SystemExit):
        cli.cmd_us_build(a, {})
    assert "prev" not in seen
    err["bak"] = True
    cli.cmd_us_build(a, {})                                                                                 # 資料包讀不到，但備份在 → 接得回來
    assert len(seen["prev"]["picks_log"]) == 2 and len(V.unpack((tmp_path / cli.US_LOG).read_bytes())[0]["picks_log"]) == 3
    err.update(bak=False, e=FileNotFoundError("沒有"))
    cli.cmd_us_build(a, {})                                                                                 # 真的第一次
    assert seen["prev"] is None
