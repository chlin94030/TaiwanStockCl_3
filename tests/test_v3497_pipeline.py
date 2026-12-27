"""v3.49.7 每日流程的產物：四帳（B0R、B1b、0050 全額與同曝險）、研究證據、新登錄的影子線（示範資料）。"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import evidence as EV
from kosto import replay as RP
from kosto import watch as W
from kosto.bundle import Bundle
from kosto.config import load_config
from kosto.research import Research

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def lab():
    p = ROOT / "artifacts" / "bundle.npz"
    if not p.exists():
        pytest.skip("沒有示範資料包")
    B, cfg = Bundle.load(p), load_config()
    with open(ROOT / "artifacts" / "results.pkl", "rb") as f:
        res = pickle.load(f)["res"]
    return B, cfg, res, Research(B, cfg, log=lambda *_: None)


def sealed_log(res, n=24, h="mid"):
    """把示範回測最近 n 份名單當成「已封存」的紀錄來走一遍流程（合成資料，只驗流程）。"""
    t = res["horizons"][h]["tranches"].tail(n)
    out = []
    for k, r in enumerate(t.itertuples()):
        x = {"date": str(pd.Timestamp(r.date).date()), "h": h, "days": 20, "sealed": True, "picks": list(r.picks), "w": RP.linear_weights(len(r.picks))}
        if k == 5:
            x.update(picks=[], w=None, state="空手")
        if k == 9:
            x["sealed"] = False
        out.append(x)
    return out


def test_four_books_run_b0r_b1b_and_matched_exposure(lab, tmp_path):
    B, cfg, res, R = lab
    log = sealed_log(res)
    r = {**res, "auto": {"picks_log": log}}
    bk = RP.four_books(B, r, folder=tmp_path, b1b={"log": log})
    x = bk["h"]["mid"]
    a = x["B0R"]
    assert x["states"] == {"ok": 22, "空手": 1, "來源故障": 1} and a["flat_lists"] == 1 and a["source_fail_lists"] == 1 and a["days"] > 90 and a["chain_ok"]
    assert x["B1b"]["B1b"]["net_pnl"] == a["net_pnl"]                                                   # 同一份名單、同一本帳規則 → 結果必須相同
    assert 0 < x["matched"]["avg_exposure"] <= 1 and np.isfinite(x["matched"]["twr"]) and a["mdd"] <= min(0, a["twr"]) + 1e-12
    assert r["auto"]["books_start"]["B0R:mid"] == log[0]["date"]
    again = RP.four_books(B, {**res, "auto": {"picks_log": log[8:], "books_start": r["auto"]["books_start"]}})
    assert again["h"]["mid"]["entries"] == 16 and again["h"]["short"]["state"] == "沒有封存名單"
    assert {p.name for p in tmp_path.iterdir()} == {"daily_mid.csv", "trace_mid.csv", "daily_mid_0050.csv", "decisions_mid.csv"}


def test_evidence_blocks_and_new_lines_are_complete(lab):
    B, cfg, res, R = lab
    ev = res["evidence"]
    assert not ev["errors"] and "不能當換模理由" in ev["status"] and ev["synthetic"]
    t = EV.tables(ev)
    assert {"簡單對照", "分數十等分", "門檻逐段驗證", "同池衰減", "同規模母池"} <= set(t) and any(k.startswith("M頭_被擋對替補_不擋") for k in t)
    d = ev["mhead"]["mid"]["today"]
    assert d["pool"] == d["after_mhead"] + d["only_mhead"] + d["only_liquidity"] + d["both"] and d["liquid"] == d["after_mhead"] + d["only_mhead"]
    p = ev["pools"]["mid"]["rows"]
    assert {r["pool"] for r in p} == {"ADV", "INST2Y", "KOSTO", "KOSTO 修正"} and {r["size"] for r in p} == {150, 300}
    a = ev["attribution"]["mid"]
    assert sum(r["median"] for r in a["rows"]) == pytest.approx(1, abs=.1) and a["dates"] > 150
    from kosto import tournament as T
    cp = res["horizons"]["mid"]["chosen_pool"]
    v = T.variant_of(R, "mid", T.base_params(cfg, "mid"))
    k = (cp["rule"], int(cp["size"]))
    W0, spec = R.schedule(*k, "mid", v)[0], R.spec("mid", v)
    for key in ("MH-N", "MH-D", "EQ4", "EQ4-C0", "EQ4-CR", "CAP55"):
        x = W.variant(R, key, "mid", *k, v, W0, spec)
        assert x is not None and len(x[0]) == len(W0), key
    n = W.variant(R, "MH-N", "mid", *k, v, W0, spec)[1]
    assert not n.block_dtop and n.demote_dtop == 0 and n.max_participation == spec.max_participation and spec.block_dtop
    w = W.variant(R, "EQ4", "mid", *k, v, W0, spec)[0][-1]
    F = list(B.factors)
    from kosto.r349 import FAMILIES
    s = {f: sum(float(w[F.index(q)]) for q in fs[1]) for f, fs in FAMILIES.items()}
    assert s == pytest.approx({"mom": .225, "rev": .225, "val": .225, "risk": .225, "chip": .10}, abs=1e-6)


def test_cap55_uses_only_past_cross_sections(lab):
    B, cfg, res, R = lab
    from kosto import tournament as T
    cp = res["horizons"]["mid"]["chosen_pool"]
    v = T.variant_of(R, "mid", T.base_params(cfg, "mid"))
    k = (cp["rule"], int(cp["size"]))
    view, W0 = R.view(*k), R.schedule(*k, "mid", v)[0]
    a = EV.cap_trend(R, view, W0)
    cut = R.retrain[len(R.retrain) // 2]
    from kosto.optimize import PoolView
    r = np.random.default_rng(0)
    fut = PoolView(view.members, [z if i < cut else r.permutation(z) for i, z in enumerate(view.Z)])
    b = EV.cap_trend(R, fut, W0)
    assert all(np.array_equal(x, y) for x, y in zip(a[:cut + 1], b[:cut + 1]) if x is not None)
    m = np.array([EV.source_of(f) in ("動能", "營收") for f in B.factors])
    i = R.S - 1
    c = lambda w: (lambda s: ((view.Z[i] - view.Z[i].mean(0)) * (s - s.mean())[:, None]).mean(0) * w)(view.Z[i] @ w)      # noqa: E731
    x, y = c(np.asarray(W0[i], float)), c(np.asarray(a[i], float))
    assert y[m].sum() / y.sum() < x[m].sum() / x.sum() and y[m].sum() / y.sum() < .70


def test_block_bootstrap_covers_and_respects_dependence():
    r = np.random.default_rng(1)
    hit = 0
    for k in range(200):
        e = r.normal(size=420)
        x = np.convolve(e, np.ones(4) / 2, "valid")[:400]                                                  # 重疊 4 期，真實平均 0
        lo, hi = EV.block_ci(x, 12, boot=400, seed=k)
        hit += lo <= 0 <= hi
    assert hit >= 160                                                                                      # 名目 90%，小樣本略低可接受；若不用區塊只會剩約 60%
    assert np.isnan(EV.block_ci(np.ones(5), 4)[0])


def test_front_page_helpers(lab):
    from kosto import frontpage as FP
    B, cfg, res, R = lab
    hb = res["horizons"]["mid"]
    cp = hb["chosen_pool"]
    x = FP.explain(B, hb["latest"], cp["rule"], int(cp["size"]), {hb["latest"]["picks"][0]["ticker"]})
    assert [r["rank"] for r in x] == list(range(1, len(x) + 1)) and x[0]["same"] and not x[1]["same"]
    v = R.view(cp["rule"], int(cp["size"]))
    k = list(v.members[-1]).index(list(B.tickers).index(x[0]["ticker"]))
    w = np.array([hb["latest"]["weights"].get(f, 0) for f in B.factors])
    full = FP.explain(B, hb["latest"], cp["rule"], int(cp["size"]), top=99)[0]
    assert sum(d["contrib"] for d in full["detail"]) == pytest.approx(float(v.Z[-1][k] @ w), abs=1e-5)       # 畫面上的貢獻加總＝模型分數
    assert {FP.source_of_factor(f) for f in ("k_calm", "k_hands", "c_short_ratio")} == {"margin"} and FP.source_of_factor("f_size") == "price" and FP.source_of_factor("f_rev_rel") == "revenue"
    c = FP.costs([{"ticker": "a", "w": .5, "adv": 1e9}, {"ticker": "b", "w": .5, "adv": None}], 100_000)
    assert c["unknown_n"] == 1 and c["rows"][1]["capacity"] == "容量未知" and c["rate"] > .006
    assert not FP.performance({}, "mid")["ok"] and "沒有匯入券商成交" in FP.performance({}, "mid")["text"]
    s = {"mode": "review", "why": "ok"}
    assert FP.gate(s, [{"frozen": "hold", "factor": "f"}])["mode"] == "observe" and FP.gate(s, [])["zh"] == "可研究" and FP.gate({"mode": "stop", "why": "x"}, [])["zh"] == "資料不足"
    from kosto.us import engine as UE
    u = FP.us_reference(UE.research())
    assert [(r["H"], r["dev"], r["val"], r["blind"], r["passed"]) for r in u] == [(5, -.46, -3.62, -1.59, False), (20, .06, -1.18, 1.28, False), (60, -1.0, -1.7, 10.74, False)]        # 與 RC14 第 15 頁逐格相同
    assert FP.etf_group({"name": "元大台灣50正2", "type": "槓桿反向"})[3].endswith("槓桿") and FP.etf_group({"name": "國泰20年美債", "type": "債券"})[1] == "債券"
    a = FP.approx_0050(B)
    assert len(a) <= 50 and sum(a.values()) == pytest.approx(1)
