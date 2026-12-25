"""v3.49.1：同儕審查修正（R2′ 勘誤 E1、帳戶引擎、決策層 3.49.1、W 初篩、前瞻獨立批次）與實績驗效閉環。
舊測試全部保留（只改版本號與註冊表計數），這裡只新增。所有數字先由獨立腳本重算，再寫成測試。"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import compdecide as CD
from kosto import loop as LP
from kosto import r349 as R

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
from test_v349 import rbundle  # noqa: E402
from _v348_fixture import dbundle  # noqa: E402

MDD = {"mid": 0.417, "short": 0.417, "long": 0.417, "0050": 0.34}


# ================================================================== 同儕數字重算
def test_k4_stress_conflicts_with_every_L_up_to_40():
    k4 = {"0050": 0.5, "mid": 0.5}
    assert R.mix_stress(k4, MDD) == pytest.approx(0.473125)                         # 0.5×52.125% ＋ 0.5×42.5%
    assert R.required_L(k4, MDD) == pytest.approx(0.478125)
    for L in (0.10, 0.20, 0.30, 0.40):
        assert R.fit_mix_to_L(k4, L, MDD)["conflict"]
    f = R.fit_mix_to_L(k4, 0.40, MDD)
    assert f["mix"]["0050"] == pytest.approx(0.5) and f["mix"]["mid"] == pytest.approx(0.1825 / 0.52125)
    assert f["stress_after"] == pytest.approx(0.395) and f["mix"]["cash"] == pytest.approx(1 - 0.5 - 0.1825 / 0.52125)
    assert not R.fit_mix_to_L(k4, 0.50, MDD)["conflict"]
    g = R.fit_mix_to_L(k4, 0.20, MDD)                                                 # 0050 本身就超過預算 → 全部等比例
    assert g["scale_other"] < 1 and g["stress_after"] == pytest.approx(0.195)


def test_forced_sell_band_matches_peer():
    cap0 = R.account_cap(0.20)["cap"]
    rows = R.forced_sell_path(0.20, cap0)
    assert [round(r["sell"] * 100, 2) for r in rows] == [3.53, 7.35, 11.49, 15.99]
    assert [round(r["cap"] * 100, 2) for r in rows] == [31.45, 25.0, 18.01, 10.4]


def test_min_fee_effective_cost_matches_peer():
    rows = {r["batches"]: r for r in R.effective_cost(1_000_000)}
    assert rows[1]["hits"] == 0 and rows[1]["rate"] == pytest.approx(0.00671)
    assert rows[4]["hits"] == 2 and rows[4]["smallest"] == pytest.approx(15625) and round(rows[4]["rate"] * 100, 4) == 0.6786
    assert rows[12]["hits"] == 8 and round(rows[12]["rate"] * 100, 4) == 0.884
    assert round(R.capital_no_min_fee(4) / 1e4, 1) == 149.7 and round(R.capital_no_min_fee(12) / 1e4, 1) == 449.1


def test_t_quantiles_without_scipy():
    assert CD.t_ppf(0.995, 7) == pytest.approx(3.4995, abs=1e-3)
    assert CD.t_ppf(0.999, 7) == pytest.approx(4.7853, abs=1e-3)
    assert CD.t_ppf(0.975, 30) == pytest.approx(2.0423, abs=1e-3)
    assert 1 - CD.t_cdf(2.6, 7) == pytest.approx(0.0177, abs=2e-4)                   # 2.6 個標準誤在 t(7) 下單尾 1.77%
    assert CD.lcb_mult(8, CD.R3491) == pytest.approx(4.785, abs=1e-3) and CD.lcb_mult(8) == 2.6


def test_w_rule_is_near_coin_flip_under_zero_alpha():
    rng = np.random.default_rng(7)
    n, T, te = 4000, 120, 0.04
    base = rng.normal(0, 0.30 / np.sqrt(252), (n, T))
    sh = base + rng.normal(0, te / np.sqrt(252), (n, T))
    nb, ns = np.cumprod(1 + base, 1), np.cumprod(1 + sh, 1)
    mdd = lambda v: (v / np.maximum.accumulate(v, 1) - 1).min(1)                     # noqa: E731
    ok = (ns[:, -1] > nb[:, -1]) & (mdd(ns) >= mdd(nb) - 0.02)
    assert 0.40 < ok.mean() < 0.55                                                     # 單條報酬型規則約五成「通過」
    assert 1 - (1 - ok.mean()) ** 10 > 0.99                                            # 10 條報酬型至少一條通過


# ================================================================== R2′ 勘誤 E1
def test_spec_and_required_factors_e1():
    from kosto.config import load_config
    from kosto.factors import REGISTRY
    assert R.SPEC == "r2p-rc11-e1" and R.SPEC_BASE == "r2p-rc11"
    assert "f_bp_rc11" in R.REQUIRED and "f_bp" not in R.REQUIRED and R.VALUATION == ("f_ep", "f_bp_rc11")
    assert REGISTRY["f_bp_rc11"].direction == 0 and "f_bp_rc11" in load_config()["research"]["inactive_factors"]
    assert REGISTRY["f_bp"].direction == 1                                             # 正式模型的 f_bp 不變


def test_f_bp_rc11_negative_book_last_missing_stays_missing():
    from kosto.factors import REGISTRY
    pb = pd.DataFrame({"a": [2.0, 2.0], "b": [-1.5, -1.5], "c": [np.nan, np.nan], "d": [0.5, 0.5], "e": [0.0, 0.0]})
    ctx = SimpleNamespace(P={"pb": pb})
    x = REGISTRY["f_bp_rc11"].func(ctx)
    assert x["b"].iloc[0] == -1.0 and x["e"].iloc[0] == -1.0 and np.isnan(x["c"].iloc[0])
    assert x["d"].iloc[0] == pytest.approx(2.0) and x.iloc[0].rank()["b"] < x.iloc[0].rank()["a"]
    old = REGISTRY["f_bp"].func(ctx)
    assert np.isnan(old["b"].iloc[0])                                                  # 原 f_bp：負淨值＝缺值（B0 不變）


def test_tie_break_by_momentum_then_code():
    s = np.array([90.0, 80.0, 80.0, 70.0, 60.0, 50.0, 40.0, 30.0, 20.0])
    tk = ["1000", "2001", "2002", "1003", "1004", "1005", "1006", "1007", "1008"]
    mom = np.array([0.5, 0.2, 0.9, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    p = R.select(s, tk, n_pick=8, n_hold=16, mom=mom)
    assert [x["ticker"] for x in p][:3] == ["1000", "2002", "2001"]                   # 同分：動能高者在前
    p0 = R.select(s, tk, n_pick=8, n_hold=16)
    assert [x["ticker"] for x in p0][:3] == ["1000", "2001", "2002"]                  # 沒給動能：3.49.0 行為（依代碼）


def test_chip_spline_degrades_to_linear_in_small_pool():
    rng = np.random.default_rng(3)
    for n, mode in ((100, "linear"), (149, "linear"), (150, "spline"), (500, "spline"), (11, "none")):
        mom = rng.random(n)
        _, d = R.chip_spline(mom + rng.normal(0, 0.1, n), mom, np.ones(n, bool))
        assert d["mode"] == mode, (n, d)
    mom = rng.random(500)
    a, _ = R.chip_spline(mom ** 2, mom, np.ones(500, bool))
    b, _ = R.chip_spline(mom ** 2, mom, np.ones(500, bool), min_n=150)
    assert np.allclose(a, b)                                                           # 正常 500 檔：與 RC11 相同


def _cbundle(S=30, N=80, cov_last=1.0, cov_hist=1.0, sudden=0.0, boards=None, seed=1):
    B = rbundle(S=S, N=N, seed=seed)
    U = B.a["U"]
    F = list(B.factors)
    rng = np.random.default_rng(seed)
    for f in R.FAMILIES["chip"][1]:
        j = F.index(f)
        for i in range(S):
            c = cov_last if i == S - 1 else cov_hist
            if c < 1:
                U[i, rng.choice(N, int(N * (1 - c)), replace=False), j] = 0
    if sudden:
        j = F.index("f_ep")
        U[S - 1, : int(N * sudden), j] = 0
    if boards:
        B.meta["boards"] = boards
    return B


def _con(B):
    i = len(B.sig_pos) - 1
    return {c["name"]: c for c in R.contract(B, i, R.eligible_row(B, i))}


def test_contract_relative_drop_catches_half_outage():
    ok = _con(_cbundle(cov_hist=0.95, cov_last=0.95))
    assert ok["籌碼資料源"]["ok"]
    bad = _con(_cbundle(cov_hist=0.95, cov_last=0.60))                               # 仍 ≥ 50%，但比平常低 35pp
    assert not bad["籌碼資料源"]["ok"] and "驟降" in bad["籌碼資料源"]["text"]


def test_contract_sudden_missing():
    c = _con(_cbundle(sudden=0.05))
    assert not c["突發缺值"]["ok"] and "f_ep" in c["突發缺值"]["text"]
    assert _con(_cbundle())["突發缺值"]["ok"]


def test_contract_board_split():
    N = 80
    B = _cbundle(N=N, boards=["上市"] * 40 + ["上櫃"] * 40)
    j = list(B.factors).index("c_foreign20s")
    for f in R.FAMILIES["chip"][1]:                                                   # 上櫃的籌碼全斷（整體平均仍 50%）
        B.a["U"][-1, 40:, list(B.factors).index(f)] = 0
    c = _con(B)
    assert "上市上櫃分開" in c and not c["上市上櫃分開"]["ok"] and "上櫃" in c["上市上櫃分開"]["text"]
    assert j >= 0


def test_r2_run_e1_outputs_monthly_ic():
    out = R.run(rbundle())
    assert out["spec"] == "r2p-rc11-e1" and not out.get("halt")
    ic = out["ic_monthly"]
    assert 1 <= len(ic) <= 12 and all(set(x) >= {"date", "ic", "q51", "mom"} for x in ic)
    assert all(ic[k]["date"] < ic[k + 1]["date"] for k in range(len(ic) - 1))


# ================================================================== 決策層 3.49.1
def _dbundle(D=80, N=4, limit_days=(), seed=0):
    rng = np.random.default_rng(seed)
    R_ = rng.normal(0.001, 0.01, (D, N))
    OC = rng.normal(0.0, 0.005, (D, N))
    for d, j in limit_days:                                                           # 開盤跌停：gap = (1+R)/(1+OC) − 1 ≤ −9.5%
        OC[d, j] = 0.0
        R_[d, j] = -0.10
    return SimpleNamespace(a={"R": R_, "OC": OC}, sig_pos=np.array([5]), tickers=[f"{3000 + j}" for j in range(N)])


def test_deferred_exit_vs_penalty():
    H = 10
    t = 5
    B = _dbundle(limit_days=[(t + H + 1, 0), (t + H + 2, 0)])
    fwd = np.full((1, 4), 0.05)
    el = np.ones(4, bool)
    cr = np.full(4, np.inf)
    B.a["R"][t + 1, 0] = 0.0
    B.a["OC"][t + 1, 0] = 0.0
    a = CD.batch(B, 0, H, [0], el, fwd, cr, 0.0)                                       # 3.48：再扣 10%（乘法）
    assert a["net"] == pytest.approx(1.05 * 0.9 - 1)
    b = CD.batch(B, 0, H, [0], el, fwd, cr, 0.0, CD.R3491)                             # 3.49.1：順延 2 天到沒跌停的開盤
    dx = CD.deferred_exit(B.a["R"], B.a["OC"], 0, t + H + 1)
    assert dx[1] == 2 and dx[2] and b["net"] == pytest.approx(1.05 * dx[0] - 1) and b["deferred"] == 1


def test_r348_defaults_unchanged_and_policies_separate():
    assert CD.POLICY == "comp-decide-348" and CD.R348.policy == CD.POLICY and CD.R348.lcb == "z" and CD.R348.exit == "penalty"
    dec = {"short": {"H": 5, "T": 65, "calibrated": False, "pass": False,
                     "today": {"date": "2026-12-22", "picks": ["3001"], "raw_picks": ["3001"], "gated": False, "digest": "x",
                               "rows": [{"ticker": "3001", "pick": True, "price": 10.0, "ceiling": 10.3}]}}}
    a = CD.log_decisions([], dec)
    b = CD.log_decisions(a, dec, rules=CD.R3491)
    assert [x["policy"] for x in b] == ["comp-decide-348", "comp-decide-3491"] and "raw_picks" in b[1] and "raw_picks" not in b[0]
    assert CD.log_decisions(b, dec, rules=CD.R3491) == b                               # 同一天同一規則組只收第一次
    early = {"short": {**dec["short"], "today": {**dec["short"]["today"], "date": "2026-12-18"}}}
    assert CD.log_decisions([], early, rules=CD.R3491) == []                           # 3.49.1 前瞻自 12-21 起


def test_decide3491_runs_and_keeps_348_identical():
    B, _ = dbundle()
    a = CD.run(B)
    b = CD.run(B, rules=CD.R3491)
    assert a["policy"] == "comp-decide-348" and b["policy"] == "comp-decide-3491" and b["forward_from"] == "2026-12-21"
    for h in ("short", "mid", "long"):
        oa, ob = a[h], b[h]
        assert oa["today"]["digest"] == ob["today"]["digest"]                         # 排名與合格檢查完全相同
        assert "sym_gap" in ob and "sym_gap" not in oa and ob["lcb_mult"]["dev_n8"] > 4.7
        for ra, rb in zip(oa["table"], ob["table"]):
            if ra["n"] > 1 and ra["lower"] is not None:
                assert rb["lower"] <= ra["lower"] + 1e-12                              # t＋Bonferroni 只會更保守
    assert CD.run(B)["mid"]["table"] == a["mid"]["table"]                             # 3.48 預設不受影響


# ================================================================== W 初篩、W17、前瞻獨立批次
def test_w_lines_are_screen_only_and_w17_waits():
    from kosto import watch as W
    assert W.verdict("return", 120, 0.01, 0.0)[1].startswith("通過初篩") and "確認軌" in W.verdict("return", 120, 0.01, 0.0)[1]
    assert W.verdict("return", 120, -0.01, 0.0)[1].startswith("未通過初篩")
    w17 = next(x for x in W.ITEMS if x["key"] == "W17")
    assert w17["since"] == "2026-12-21" and w17.get("wait_since") and set(W.DIR0_ACTIVE) == {"t_vol_surge", "c_dealer5", "c_short_ratio", "f_size"}
    from kosto.factors import REGISTRY
    assert all(REGISTRY[f].direction == 0 for f in W.DIR0_ACTIVE)


def test_livecheck_first_day_does_not_crash():
    from kosto import livecheck as LC
    B = _lbundle()
    last = str(B.days[-1].date())
    B.a["BENCH"] = np.zeros(len(B.days))
    assert LC.list_stats(B, [{"date": last, "h": "mid", "days": 20, "picks": ["2330"]}]) == {}   # 3.42 起的邊界：只有今天一份


def test_forward_independent_batches():
    from kosto import forward as FW
    days = pd.bdate_range("2026-01-01", periods=120)
    B = SimpleNamespace(days=days)
    m = pd.DataFrame({"date": [str(d.date()) for d in days[:60]], "h": "mid", "days": 20, "excess": np.arange(60) / 1000.0})
    ind = FW.independent(B, m)
    assert len(ind["mid"]) == 3 and ind["mid"] == [0.0, 0.021, 0.042]                  # 每天一份、持有 20 天 → 60 份只有 3 份互不重疊


# ================================================================== 實績閉環
def _seal(asof="2026-12-21", now="2026-12-21 23:20", ok=True, tickers=("2330",)):
    res = {"protocol": {"last_date": asof}, "data_status": {"final": ok, "text": "ok" if ok else "融資券未到"},
           "horizons": {"mid": {"latest": {"picks": [{"ticker": t, "score": 1.0} for t in tickers]}}}}
    return LP.make_seal(res, {"data_dates": {"price": asof}, "built": "x"}, {}, "3.49.1", pd.Timestamp(now, tz=LP.TZ), commit="abc")


def test_seal_roles_and_hash_chain():
    ch, role = LP.append([], _seal(now="2026-12-21 18:00"))
    assert role == "preview" and ch == []
    ch, role = LP.append(ch, _seal(now="2026-12-21 23:13", ok=False))
    assert role == "failed"
    ch, role = LP.append(ch, _seal(now="2026-12-21 23:47"))
    assert role == "official"
    ch, role = LP.append(ch, _seal(now="2026-12-22 00:17", tickers=("2317",)))
    assert role == "audit" and ch[-1]["same_as_official"] is False                     # 重跑不取代，只記錄差異
    ch, role = LP.append(ch, _seal(asof="2026-12-22", now="2026-12-23 06:23", ok=False))
    assert role == "official_partial"
    v = LP.verify(ch)
    assert v["ok"] and v["official"] == 2 and v["n"] == 4
    bad = [dict(r) for r in ch]
    bad[1] = {**bad[1], "payload": {**bad[1]["payload"], "lines": {"B0-mid": {"tickers": ["9999"], "scores": [1.0]}}}}
    assert not LP.verify(bad)["ok"]                                                    # 改任何一筆都驗證不過
    mine = LP.load_jsonl(LP.export_jsonl(ch[:3]))
    assert LP.compare_copy(mine, ch)["ok"] and not LP.compare_copy(mine, bad)["ok"]


def test_five_timestamps_and_effective_date():
    s = _seal(asof="2026-12-24", now="2026-12-24 23:30")
    assert s["ts"]["period"] == "2026-12-24" and s["ts"]["effective"] == "2026-12-28"   # 12-25 行憲紀念日休市
    assert set(s["ts"]) == {"period", "effective", "sources", "fetched", "sealed"} and s["kind"] == "sealed_2300"


def test_stale_status_uses_trading_calendar():
    ch, _ = LP.append([], _seal(asof="2026-12-21", now="2026-12-21 23:30"))
    assert not LP.stale_status(ch, pd.Timestamp("2026-12-22 06:59", tz=LP.TZ))["stale"]
    st = LP.stale_status(ch, pd.Timestamp("2026-12-23 07:01", tz=LP.TZ))
    assert st["stale"] and st["expected"] == "2026-12-22"
    ch, _ = LP.append(ch, _seal(asof="2026-12-24", now="2026-12-24 23:30"))
    st = LP.stale_status(ch, pd.Timestamp("2026-12-26 10:00", tz=LP.TZ))              # 12-25 休市：期限仍是 12-24
    assert st["expected"] == "2026-12-24" and "2026-12-22" in st["missing"] and "2026-12-25" not in st["missing"]


def test_registry_append_only():
    rows = LP.load_registry()
    assert len(rows) >= 20 and any(r["variant_id"] == "R2p-rc11-e1" for r in rows)
    c = LP.registry_check(rows, None)
    assert c["ok"] and c["new"] == len(rows)
    more = rows + [{"variant_id": "X", "kind": "line"}]
    assert LP.registry_check(more, c["seen"])["ok"] and LP.registry_check(more, c["seen"])["new"] == 1
    edited = [dict(rows[0], status="retired")] + rows[1:]
    assert not LP.registry_check(edited, c["seen"])["ok"]


def _lbundle():
    days = pd.bdate_range("2026-11-02", periods=60)
    N = 3
    R_ = np.full((60, N), 0.01)
    OC = np.zeros((60, N))
    close = np.cumprod(1 + R_, axis=0) * 100
    sig = np.arange(0, 60, 5)
    return SimpleNamespace(a={"R": R_, "OC": OC, "CLOSE": close, "BENCH": np.zeros(60)}, days=days, tickers=["2330", "2317", "0050"],
                           sig_dates=days[sig], sig_pos=sig, meta={})


def test_paper_nav_next_open_and_cost():
    B = _lbundle()
    r = LP.paper_nav(B, [{"date": str(B.days[0].date()), "tickers": ["2330"]}], 5, 1, cost=0.0)
    assert r.index[0] == B.days[1] and r.iloc[0] == 0.0                                # 次日開盤買進：買進當天只賺開盤到收盤（0）
    assert np.allclose(r.iloc[1:5], 0.01) and r.iloc[5] == pytest.approx(0.01) and r.iloc[6:].abs().sum() == 0   # 第 H+1 日開盤賣出：賺到隔夜跳空
    r2 = LP.paper_nav(B, [{"date": str(B.days[0].date()), "tickers": ["2330"]}], 5, 4, cost=0.004)
    assert r2.iloc[0] == pytest.approx(-0.001)                                          # 一個子帳戶（1/4 資金）扣來回成本


def test_fills_and_drift():
    B = _lbundle()
    d = str(B.days[10].date())
    ref = float(B.a["CLOSE"][10, 0])                                                    # OC＝0 → 開盤＝收盤
    csv = f"日期,代號,買賣,股數,價格,手續費,委託股數\n{d},2330,買,100,{ref * 1.002:.6f},20,200\n{d},2317,賣,1000,{B.a['CLOSE'][10, 1] * 0.999:.6f},120,1000\n"
    f = LP.read_fills(csv.encode("utf-8"))
    assert list(f["side"]) == [1, -1] and list(f["route"]) == ["零股", "整股"] and f["ticker"].iloc[0] == "2330"
    dr = LP.drift(B, f)
    rows = dr["rows"].set_index("ticker")
    assert rows.loc["2330", "slip"] == pytest.approx(0.002, abs=1e-6) and rows.loc["2317", "slip"] == pytest.approx(0.001, abs=1e-6)
    assert rows.loc["2330", "unfilled"] == pytest.approx(0.5) and dr["proposals"] == []   # 不到 30 筆不提案
    with pytest.raises(ValueError):
        LP.read_fills("日期,代號,股數\n2026-12-21,2330,100\n".encode("utf-8"))
    many = "日期,代號,買賣,股數,價格\n" + "".join(f"{d},2330,買,100,{ref * 1.003:.6f}\n" for _ in range(30))
    dr2 = LP.drift(B, LP.read_fills(many.encode("utf-8")))
    assert dr2["proposals"] and dr2["proposals"][0]["level"] == "B" and "30.0bp" in dr2["proposals"][0]["text"]


def test_heartbeat_and_proposals():
    ch, _ = LP.append([], _seal(asof="2026-12-21", now="2026-12-21 23:30"))
    hb = LP.heartbeat(ch, {"r349": {"halt": "資料契約未通過：籌碼"}}, {"diff": []}, pd.Timestamp("2026-12-24 08:00", tz=LP.TZ))
    assert hb["light"] == "red" and any(x["name"] == "資料停滯" and x["level"] == "red" for x in hb["items"])
    assert any(x["name"] == "R2′ 資料契約" and x["level"] == "yellow" for x in hb["items"])
    hb2 = LP.heartbeat(ch, {"r349": {"ic_monthly": [{"ic": -0.02}, {"ic": -0.01}] * 6}}, {"diff": [-0.01] * 40},
                       pd.Timestamp("2026-12-22 08:00", tz=LP.TZ))
    assert LP.ic_light([{"ic": -0.02}, {"ic": -0.01}])["level"] == "gray"                    # v3.49.6 修訂：連兩月為負不再亮（沒有訊號時一年有 90.8% 會亮）
    lv = {x["name"]: x["level"] for x in hb2["items"]}
    assert lv["R2′ 月度 IC（快軌）"] == "yellow" and lv["R2′ 對 B0 落後警戒"] == "red"
    props = LP.proposals({"protocol": {"last_date": "2026-12-21"}, "watch": {"rows": [{"key": "W5", "h": "mid", "status": "pass"}]}},
                         hb2, [{"id": "C-W5-mid", "decision": "approve", "date": "2027-01-05"}])
    ids = {p["id"]: p for p in props}
    assert ids["C-W5-mid"]["signed"]["decision"] == "approve" and any(p["level"] == "C" and "alarm" in p["id"] for p in props)


def test_follow_rate():
    ch, _ = LP.append([], _seal(asof="2026-12-21", now="2026-12-21 23:30", tickers=("2330", "2317")))
    f = LP.read_fills("日期,代號,買賣,股數,價格\n2026-12-22,2330,買,100,1000\n2026-12-28,2317,買,100,100\n".encode("utf-8"))
    fr = LP.follow_rate(ch, f, "B0-mid")
    assert fr["n"] == 2 and fr["followed"] == 1                                         # 2317 超過 2 個交易日才買


def test_loop_constants_match_config():
    from kosto.config import load_config
    c = load_config()["loop"]
    assert (c["seal_hour"], c["stale_hour"], c["confirm_days"]) == (LP.SEAL_HOUR, LP.STALE_HOUR, LP.CONFIRM_DAYS)
    assert R.params()["l_choices"] == [0.10, 0.20, 0.30, 0.40, 0.50]


# ================================================================== 接線與文件
def test_wiring_and_docs():
    cli = (ROOT / "cli.py").read_text(encoding="utf-8")
    assert "loop.daily(B, res" in cli and "rules=compdecide.R3491" in cli and 'res["auto"]["seals"]' in cli
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for k in ("def lab_loop_tab", "實績閉環", '"loop": names_lab[7]', "def account_ctx", "def decide3491_block", "資料停滯"):
        assert k in app
    assert 'url_path="loop"' not in app                                                 # 不新增頁面（維持 21 頁）
    doc = (ROOT / "docs/v3.49.1_protocol.md").read_text(encoding="utf-8")
    for k in ("R-01", "R-12", "47.31%", "0.8840%", "r2p-rc11-e1", "comp-decide-3491", "official", "735", "不採用"):
        assert k in doc, k
    assert (ROOT / "config/signoff.yaml").is_file() and (ROOT / "docs/v3491/README.md").is_file()
