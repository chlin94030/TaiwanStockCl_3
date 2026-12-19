"""v3.49 RC11：R2′ 影子模型與 RC11 工具（docs/v3.49_protocol.md）。舊測試全部保留（只改版本號），這裡只新增。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import r349 as R

ROOT = Path(__file__).resolve().parents[1]


def rbundle(S=200, N=60, seed=4, step=5, drop=(), chip_cov=1.0, strength=0.003):
    """小型研究資料包：R2′ 需要的 12 個因子、BLEND 名次、FWD（中線＝第 2 列）、產業別。"""
    from kosto.bundle import forward_returns
    rng = np.random.default_rng(seed)
    facs = [f for f in R.REQUIRED if f not in drop] + ["t_mom60"]
    D = S * step + 70
    sig = np.arange(0, S * step, step)
    X = rng.normal(size=(S, N))
    drift = np.zeros((D, N))
    for k, t in enumerate(sig):
        drift[t + 1:t + 1 + step] = strength * X[k]
    Rt = (drift + rng.normal(0, 0.015, (D, N))).astype(np.float32)
    OC = Rt.copy()
    H = {"short": 5, "mid": 20, "long": 60}
    FWD = np.stack([forward_returns(Rt, OC, sig, H[h]) for h in ("short", "mid", "long")])
    U = np.zeros((S, N, len(facs)), np.uint16)
    for i in range(S):
        for k, f in enumerate(facs):
            x = X[i] + rng.normal(0, 1.0, N) if f in ("t_mom120x20", "f_rev_yoy3", "f_ep") else rng.normal(size=N)
            r = pd.Series(x).rank().to_numpy()
            u = (1 + np.round((r - 1) * 65534 / (N - 1))).astype(np.uint16)
            if f.startswith("c_") and chip_cov < 1 and i == S - 1:
                u[: int(N * (1 - chip_cov))] = 0
            U[i, :, k] = u
    ranks = np.zeros((5, S, N), np.int16)
    ranks[4] = np.arange(1, N + 1)
    days = pd.bdate_range("2019-01-01", periods=D)
    sectors = [["半導體", "電腦", "金融", "航運"][j % 4] for j in range(N)]
    cfg = {"r349": dict(R.DEFAULTS)}
    a = {"U": U, "FWD": FWD, "R": Rt, "OC": OC, "TRADE": np.ones((S, N), bool), "RANKS": ranks}
    return SimpleNamespace(a=a, factors=facs, tickers=[f"{3000 + j}" for j in range(N)], sig_dates=days[sig], sig_pos=sig, days=days,
                           meta={"sectors": sectors, "names": [f"測{j}" for j in range(N)], "rules": ["ADV", "MCAP", "INST2Y", "KOSTO", "BLEND"],
                                 "config": cfg, "directions": [0] * len(facs), "horizons": [["mid", "long"]] * len(facs)})


# ------------------------------------------------------------------ 規格與隔離
def test_protocol_frozen_and_written():
    p = (ROOT / "docs/v3.49_protocol.md").read_text(encoding="utf-8")
    for k in ("RC11", "g＝0.5 × S ÷（S＋U）", "n ÷（n＋10）", "確認無成交", "連續分段", "3.621", "2.392", "−2pp", "失效即停"):
        assert k in p
    assert (ROOT / "docs/v349/README.md").is_file() and (ROOT / "docs/v349/上線方式.md").is_file()


def test_new_factors_never_reach_b0_or_composite():
    from kosto.config import load_config
    from kosto.factors import REGISTRY
    from kosto import composite as CP
    new = ("c_foreign20s", "c_trust20s", "t_lowbeta_rc11", "t_lowidio_rc11")
    inact = set(load_config()["research"]["inactive_factors"])
    for f in new:
        assert f in REGISTRY and REGISTRY[f].direction == 0 and f in inact
    B = rbundle(S=30, N=40)
    B.factors = list(B.factors)
    fi = CP.family_index(B, "mid")
    assert not any(B.factors[j] in new for idx in fi.values() for j in idx)      # 綜合分只用 direction=+1


def test_research_engine_excludes_inactive():
    src = (ROOT / "kosto/research.py").read_text(encoding="utf-8")
    assert "inactive_factors" in src                                               # 正式模型的候選池排除 inactive（既有機制）


# ------------------------------------------------------------------ 轉換
def test_eb_industry_weights_and_fallback():
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.8, 0.7, 0.6, 0.5, np.nan])
    sec = ["A"] * 4 + ["B"] * 4 + ["NA", "A"]
    m = np.ones(10, bool)
    out = R.eb_industry(x, sec, m, 10)
    univ = R.rowpct(x, m & np.isfinite(x))
    ind_a = R.rowpct(np.where(np.array(sec) == "A", x, np.nan), (np.array(sec) == "A") & np.isfinite(x))
    w = 4 / 14
    assert np.isclose(out[0], w * ind_a[0] + (1 - w) * univ[0])
    assert np.isclose(out[8], univ[8])                                             # 產業不明 → 全池
    assert np.isnan(out[9])


def test_chip_spline_no_boundary_cliff_and_missing_fill():
    n = 500
    mom = (np.arange(n) + 0.5) / n
    rng = np.random.default_rng(1)
    chip = mom + rng.normal(0, 0.05, n)
    valid = np.ones(n, bool)
    valid[::10] = False
    out, dg = R.chip_spline(chip, mom, valid)
    assert np.all(out[~valid] == 0.5)
    assert abs(dg["pearson"]) < 0.1 and not dg["flag"]
    # 動能稍微變動（0.001），分數變化很小（五分位法在組界會跳 0.99）
    out2, _ = R.chip_spline(chip, np.clip(mom + 0.001, 0, 1), valid)
    assert np.max(np.abs(out2 - out)[valid]) < 0.2


def _mini_panel(D=400, N=40, seed=2):
    from kosto.panel import Panel
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=D)
    tk = pd.Index([f"{1000 + j}" for j in range(N)])
    beta = np.linspace(0.3, 1.5, N)
    m = rng.normal(0, 0.011, D)
    true = beta[None, :] * m[:, None] + rng.normal(0, 0.02, (D, N))
    P = Panel(dates=dates, tickers=tk)
    P.bench = pd.Series(m, index=dates)
    close = 50 * np.exp(np.cumsum(true, 0))
    P.m["close"] = pd.DataFrame(close, index=dates, columns=tk)
    P.m["tradable"] = pd.DataFrame(True, index=dates, columns=tk)
    P.m["ret"] = pd.DataFrame(true, index=dates, columns=tk)
    return P, beta, true


def test_beta_switch_uses_confirmed_no_trade_not_zero_returns():
    from kosto.factors import Ctx, rc11_beta
    P, beta, true = _mini_panel()
    # 第 0 檔：每天有成交但報酬常為 0（價格取整）→ 不切換 Dimson
    r = P.m["ret"].copy()
    r.iloc[::3, 0] = 0.0
    P.m["ret"] = r
    # 第 1 檔：25% 的日子確認無成交 → 切換 Dimson
    tr = P.m["tradable"].copy()
    tr.iloc[::4, 1] = False
    P.m["tradable"] = tr
    # 第 2 檔：連續 6 日無成交 → 無效
    tr.iloc[200:206, 2] = False
    P.m["tradable"] = tr
    b = rc11_beta(Ctx(P))
    last = -1
    assert not bool(b["thin"].iloc[last, 0]) and bool(b["thin"].iloc[last, 1])
    assert np.isnan(b["vas"].iloc[last, 2]) and not bool(b["valid"].iloc[last, 2])
    v = b["vas"].iloc[last].dropna()
    raw = b["beta"].iloc[last].dropna()
    mu = raw.mean()
    assert ((v - mu).abs() <= (raw.reindex(v.index) - mu).abs() + 1e-9).all()     # 收縮一定往平均靠
    good = b["valid"].iloc[last].to_numpy()
    assert pd.Series(v.to_numpy()).rank().corr(pd.Series(beta[good]).rank()) > 0.8           # 不依賴 scipy


def test_blume_constant_shrink_changes_no_rank():
    x = np.random.default_rng(3).normal(1, 0.3, 200)
    assert (pd.Series(x).rank() == pd.Series(0.67 * x + 0.33).rank()).all()


# ------------------------------------------------------------------ 權重
def test_shrink_weights_scale_aware_and_caps():
    w1, g1 = R.shrink_weights([1, 0, 0, 0], [0.1] * 4)
    w2, g2 = R.shrink_weights([1e-4, 0, 0, 0], [0.1] * 4)
    assert not np.allclose(w1, w2) and g2 < 1e-3 and np.allclose(w2, 0.225, atol=1e-4)
    w3, g3 = R.shrink_weights([-1, -2, 0, -0.5], [0.1] * 4)
    assert g3 == 0 and np.allclose(w3, 0.225)
    rng = np.random.default_rng(0)
    for core in (0.9, 1.0):
        for _ in range(2000):
            w, _ = R.shrink_weights(rng.normal(0, 1, 4) * rng.choice([0.1, 1, 10]), np.abs(rng.normal(0.1, 0.05, 4)), core)
            assert abs(w.sum() - core) < 1e-9 and w.max() <= 0.35 + 1e-9 and w[0] + w[1] <= 0.55 + 1e-9 and (w >= 0).all()


def test_nw_se_matches_iid_when_lag0():
    x = np.random.default_rng(5).normal(size=400)
    assert np.isclose(R.nw_se(x, 0), x.std() / np.sqrt(len(x)), rtol=1e-9)


@pytest.fixture(scope="module")
def ran():
    B = rbundle()
    return B, R.run(B)


def test_run_produces_eight_rank_weighted_research_picks(ran):
    B, out = ran
    assert out["spec"] == R.SPEC and not out.get("halt")
    assert all(c["ok"] for c in out["contract"])
    w = np.array([x["w"] for x in out["picks"]])
    assert len(w) == 8 and np.isclose(w.sum(), 1) and np.isclose(w[0] / w[-1], 3.0)
    assert out["weights"]["state"] in ("ready", "all_nonpos") and out["weights"]["sections"] >= 104
    assert abs(sum(out["weights_used"].values()) - 1) < 1e-9
    assert out["forward"] is False                                                  # 2019～2023 的資料：不在前瞻期


def test_weights_no_lookahead():
    B = rbundle(S=200)
    i = len(B.sig_pos) - 1
    r = R.reestimation_rows(B)[-1]
    p = R.params(B)
    fams = {k: np.full((len(B.sig_pos), len(B.tickers)), np.nan) for k in R.FAMILIES}
    els = np.ones((len(B.sig_pos), len(B.tickers)), bool)
    for k_ in range(len(B.sig_pos)):
        fr, _ = R.family_row(B, k_, els[k_], p)
        for k in R.FAMILIES:
            fams[k][k_] = fr[k]
    w0 = R.estimate_weights(B, r, R.section_ic(B, fams, els, p), p)
    B.a["FWD"] = B.a["FWD"].copy()
    late = np.where(np.asarray(B.sig_pos) + 21 > B.sig_pos[r])[0]                # 報酬窗在估權日之後才結束的截面
    B.a["FWD"][1][late] *= -5
    w1 = R.estimate_weights(B, r, R.section_ic(B, fams, els, p), p)
    assert w0["weights"] == w1["weights"] and i >= r


def test_halts_fail_closed():
    out = R.run(rbundle(S=40, drop=("c_trust20s",)))
    assert "c_trust20s" in out["halt"] and "picks" not in out                     # 缺因子 → 停發，不改用其他權重
    out = R.run(rbundle(S=150, chip_cov=0.3))
    assert out.get("halt") and "籌碼" in out["halt"]
    out = R.run(rbundle(S=60))                                                     # 不到 36 個月、104 個截面
    assert out.get("halt") and "未就緒" in out["halt"]


def test_select_hold_rule_and_ties():
    s = np.array([90, 80, 80, 70, 60, 50, 40, 30, 20, 10, 5, 4.0, 3, 2, 1, 0.5, 0.4, 0.3])
    tk = [f"{1000 + j}" for j in range(len(s))]
    tk[1], tk[2] = "2002", "2001"
    p = R.select(s, tk, prev_hold=["1015"], n_pick=8, n_hold=16)
    assert [x["ticker"] for x in p][:3] == ["1000", "2001", "2002"]                # 同分依代碼
    assert any(x["ticker"] == "1015" and x["kept"] for x in p)                     # 名次 16 → 續抱
    p2 = R.select(s, tk, prev_hold=["1016"], n_pick=8, n_hold=16)
    assert not any(x["ticker"] == "1016" for x in p2)                              # 名次 17 → 不續抱


def test_log_only_appends_and_settle():
    B, out = rbundle(S=200), None
    out = R.run(B)
    lg = R.log_lists([{"date": "2000-01-01", "spec": R.SPEC, "halt": "x"}], out)
    lg2 = R.log_lists(lg, out)
    assert len(lg2) == len(lg) == 2 and lg2[0]["date"] == "2000-01-01"
    lg2[-1]["forward"] = True
    lg2[-1]["date"] = str(pd.DatetimeIndex(B.sig_dates)[-10].date())
    st = R.settle(B, lg2)
    assert st["n"] == 1 and np.isfinite(st["mean_net"])


# ------------------------------------------------------------------ 帳戶層壓力預算
def test_account_cap_rc11_cases():
    assert np.isclose(R.account_cap(0.20, 0.0)["cap"], 0.3741, atol=5e-5)
    a = R.account_cap(0.20, 0.15)
    assert np.isclose(a["cap"], 0.1033, atol=5e-5)
    stt = R.cap_status(0.16, a["cap"])
    assert stt["level"] == "over" and np.isclose(stt["gap"], 0.0567, atol=5e-5)    # 超限立即提示（不設容忍帶）
    assert R.account_cap(0.20, 0.21)["cap"] == 0.0 and R.account_cap(0.20, 0.21)["raw"] < 0
    assert np.isclose(R.account_cap(0.40, 0.0, others=[(0.20, 0.34)])["cap"], 0.5947, atol=5e-5)
    assert np.isclose(R.account_cap(0.20, 0.0, reserve=0.0)["cap"], 0.3837, atol=5e-5)
    assert R.cap_status(0.30, 0.3741)["level"] == "under" and R.cap_status(0.36, 0.3741)["level"] == "ok"


def test_unit_nav_drawdown_ignores_flows():
    assert np.isclose(R.unit_nav_drawdown([1.0, 1.2, 1.02]), 0.15)


def test_batch_cost_matches_rc10():
    assert np.isclose(R.batch_cost(1e6, 0.3837)["rate"], 0.00834, atol=2e-5)
    assert np.isclose(R.batch_cost(1e6, 0.1918)["rate"], 0.01167, atol=2e-5)
    assert np.isclose(R.batch_cost(1e6, 1.0)["rate"], 0.00679, atol=2e-5)


# ------------------------------------------------------------------ 警戒、歸因、檢定
def test_alarm_selfnormalized():
    x = np.full(245, -0.001) + np.random.default_rng(2).normal(0, 0.006, 245)
    out = R.alarm(x)
    assert [o["t"] for o in out] == list(range(20, 241, 20)) + [245]
    assert any(o["alarm"] for o in out)
    assert all(np.isclose(o["rel_wealth"], np.exp(o["cum_log"]) - 1) for o in out)


def test_attribution_example_minus_358():
    a = R.attribution_example()
    assert a["total"] == -358 and a["check"]
    assert [r["diff"] for r in a["rows"][1:]] == [0, -100, -150, -50, -50, -8]


def test_qs_t_and_holm_order():
    x = np.random.default_rng(8).normal(0.1, 1, 735)
    t = R.qs_t(x)
    assert np.isfinite(t) and t > 0
    h = R.holm({"H1": 5.0, "H2": 3.1, "H3": 2.6})
    assert h["H1"]["reject"] and not h["H2"]["reject"] and not h["H3"]["reject"]   # 第二關沒過就停，2.6 雖 > 2.527 也不拒絕
    h2 = R.holm({"H1": 5.0, "H2": 3.3, "H3": 1.0})
    assert h2["H1"]["gate"] == 3.621 and h2["H2"]["gate"] == 3.196 and h2["H2"]["reject"] and not h2["H3"]["reject"]


def test_calibrate_runs_small():
    c = R.calibrate(n=2000, chunk=1000)
    assert c["first"] > c["second"] > c["third"] > 1.5 and c["cells"] == 12


def test_crash_segments_and_gate():
    r = np.r_[np.full(20, 0.01), np.full(20, -0.01), np.full(40, 0.01), np.full(10, 0.001)]
    seg = R.crash_segments(r)
    assert len(seg) == 1 and seg[0]["depth"] < -0.15
    g = R.crash_gate(r * 0.5, r, seg)
    assert g["pass"] is True
    g2 = R.crash_gate(r * 1.5, r, seg)
    assert g2["pass"] is False and "不得換模" in g2["text"]
    assert np.isfinite(R.downside_beta(np.random.default_rng(1).normal(0, 1, 300), np.random.default_rng(2).normal(0, 1, 300)))


def test_regime_calendar_and_tick_size():
    assert [x["date"] for x in R.REGIME_CALENDAR] == ["2026-08-10", "2026-12-07", "2026-12-18", "2027-07-05"]
    assert R.tick_size(1200, "2027-07-04") == 5.0 and R.tick_size(1200, "2027-07-05") == 1.0
    assert R.tick_size(12, "2026-12-19") == 0.05 and R.tick_size(9.5, "2026-12-19") == 0.01
    assert len(R.regime_at("2026-12-19")) == 3


# ------------------------------------------------------------------ 接線
def test_wiring_research_cli_and_page():
    cli = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert "r349.run(B, res" in cli and "r349_log" in cli
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def lab_r349_tab" in app and "🧬 3.49 R2′" in app and 'url_path="r349"' not in app   # 不新增頁（維持 21 頁）
    import kosto.r349_page as PG
    assert hasattr(PG, "render")
