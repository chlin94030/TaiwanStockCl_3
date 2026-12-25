"""v3.49.7 修正基準 B1b：RC14 第 6、7 頁母池與籌碼反例；B0 陣列不受影響。"""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import b1b as B1
from kosto import universe as UN


def test_missing_margin_never_ranks_first():
    adv = np.array([[1e9] * 3])
    ones, elig = np.ones((1, 3)), np.ones((1, 3), bool)
    sh = 1e6
    raw = np.array([[np.nan, 100, 200]])
    b0 = UN.pool_ranks({"adv": adv, "mcap": adv, "inst2y": ones, "mratio": np.nan_to_num(raw * 1000 / sh), "roe": ones * .1, "elig": elig}, pd.DatetimeIndex(["2026-12-01"]))["KOSTO"][0]
    assert b0.tolist() == [1, 2, 3]                                                  # B0 的缺陷：缺報當成 0 張，排第一
    st = np.array([[B1.LOST, B1.OK, B1.OK]])
    r = B1.rank_monthly(B1.kosto_score(adv, ones, adv, raw * 1000 / sh, st, ones * .1, np.zeros((1, 3), np.int8), elig), elig, pd.DatetimeIndex(["2026-12-01"]))[0]
    assert r[0] == 2 or r[0] == 3
    assert B1.kosto_score(adv, ones, adv, raw * 1000 / sh, st, ones * .1, np.zeros((1, 3), np.int8), elig)[0, 0] <= B1.kosto_score(
        adv, ones, adv, np.array([[300, 100, 200]]) * 1000 / sh, st * 0, ones * .1, np.zeros((1, 3), np.int8), elig)[0].min() + 1e-12   # 缺報不比真的 300 張更好
    na = B1.kosto_score(adv, ones, adv, raw * 1000 / sh, np.array([[B1.NA, B1.OK, B1.OK]]), ones * .1, np.zeros((1, 3), np.int8), elig)[0]
    assert na[1] > na[0] > na[2]                                                       # 不適用＝中位，不獎不罰


def test_margin_and_roe_states():
    m = np.full((300, 3), np.nan)
    m[:, 0] = 5
    m[:280, 1] = 5
    s = B1.margin_state(m)
    assert s[-1].tolist() == [B1.OK, B1.LOST, B1.NA]
    v, st = B1.roe_state([10, np.nan, np.nan, 12, -3], [2, 1.5, np.nan, -1, 1])
    assert st.tolist() == [0, 1, 2, 3, 1] and v[0] == .2 and np.isnan(v[1:]).all()       # 虧損、未報、負淨值分開；沒有 −5%


def test_loss_is_below_every_profit_and_unreported_is_neutral():
    n = 6
    one, el = np.ones((1, n)), np.ones((1, n), bool)
    roe = np.array([[.3, .01, -.2, np.nan, np.nan, .1]])
    rs = np.array([[0, 0, 0, 1, 2, 0]], np.int8)
    s = B1.kosto_score(one, one, one, one, np.zeros((1, n), np.int8), roe, rs, el)[0]
    assert s[3] == s.min() and s[2] > s[3] and s[2] < s[4] < s[0]                       # 虧損排最後；未報給中位，不獎不罰


def test_k_hands_keeps_missing_and_aligns_share_units():
    D = 60
    inst, vol, mb = np.full((D, 4), 100.), np.full((D, 4), 10_000.), np.full((D, 4), 500.)
    mb[30, 0] = np.nan                                                                   # 只有第 50 天要往回看 20 天時缺一端
    inst[40:44, 1] = np.nan                                                              # 來源少 4 天（>2）→ 不足 18 日
    h = B1.hands(inst, vol, mb)
    assert np.isnan(h[50, 0]) and np.isfinite(h[51, 0]) and np.isnan(h[50, 1]) and np.isfinite(h[50, 2])
    F = np.ones((D, 4))
    F[45:, 2] = 1.1                                                                      # 配股 10%：張數同比例增加，不是散戶加碼
    mb[45:, 2] *= 1.1
    inst[45:, 2] *= 1.1
    vol[45:, 2] *= 1.1
    a = B1.hands(inst, vol, mb, F)
    assert a[55, 2] == pytest.approx(a[40, 2]) and B1.hands(inst, vol, mb)[55, 2] < a[55, 2]
    unk = np.zeros((D, 4), bool)
    unk[45, 3] = True
    u = B1.hands(inst, vol, mb, None, unk)
    assert np.isnan(u[45:, 3]).sum() == 15 and np.isfinite(u[44, 3])


@pytest.fixture(scope="module")
def lab(tmp_path_factory):
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = tmp_path_factory.mktemp("b1b")
    st = Store(d)
    write_demo(st, 60, 3)
    cfg = load_config()
    P = build_panel(st, start="2024-01-01")
    cfg["research"]["start"] = "2025-01-02"
    return P, cfg, build_bundle(P, cfg, log=lambda *_: None), st


def test_bundle_carries_corrected_inputs_without_touching_b0(lab):
    P, cfg, B, _ = lab
    assert B1.available(B) and B.a["B1_RANKS"].shape == (2, *B.a["RANKS"].shape[1:])
    before = {k: v.copy() for k, v in B.a.items()}
    X = B1.make(B)
    j = list(B.factors).index("k_hands")
    assert all(np.array_equal(before[k], B.a[k], equal_nan=before[k].dtype.kind == "f") for k in before)       # make() 不改 B0
    diff = [k for k in range(B.a["U"].shape[2]) if not np.array_equal(X.a["U"][:, :, k], B.a["U"][:, :, k])]
    assert set(diff) <= {j}
    rl = list(B.meta["rules"])
    assert all(np.array_equal(X.a["RANKS"][rl.index(r)], B.a["RANKS"][rl.index(r)]) for r in ("ADV", "MCAP", "BLEND"))
    m = B.meta["b1b"]
    assert m["eligible"] > 0 and len(m["missing_evidence"]) == 4 and {"margin", "roe", "delisted", "source_days_missing"} <= set(m)


def test_missing_source_day_is_missing_not_zero(lab, tmp_path):
    P, cfg, B, _ = lab
    gone = P.dates[-3]
    Q = SimpleNamespace(**P.__dict__)
    Q = type(P)(**{**{f: getattr(P, f) for f in P.__dataclass_fields__}, "src_days": {"institutional": P.dates[~P.dates.isin([gone, P.dates[-5], P.dates[-7]])], "margin": P.dates}})
    from kosto.factors import Ctx
    c = Ctx(Q)
    pos = np.array([len(P.dates) - 1])
    base = UN.pool_inputs(c, pos, cfg)
    fx = B1.panel_arrays(Q, base, P.dates[pos], pos, cfg)
    assert fx["meta"]["source_days_missing"] == 3 and not np.isfinite(fx["hands"]).any()                          # 20 日少 3 天 → 缺值
    ok = B1.panel_arrays(P, base, P.dates[pos], pos, cfg)
    assert np.isfinite(ok["hands"]).any()


def test_seal_follows_the_same_rules_as_b0():
    out = {"horizons": {"mid": {"days": 20, "latest": {"picks": [{"ticker": "1101", "w": 1.0}]}, "chosen_pool": {"rule": "KOSTO", "size": 150}}}}
    res = lambda d: {"protocol": {"last_date": d}, "data_status": {"final": True}}                                  # noqa: E731
    assert not B1.seal(None, out, res("2026-12-23"), now="2026-12-23 23:30").get("log")                             # 起算日之前不記
    a = B1.seal(None, out, res("2026-12-24"), now="2026-12-24 23:30")
    assert a["log"][0]["sealed"] and a["log"][0]["w"] == [1.0]
    out["horizons"]["mid"]["latest"]["picks"][0]["ticker"] = "9999"
    assert B1.seal(a, out, res("2026-12-24"), now="2026-12-24 23:50")["log"][0]["picks"] == ["1101"]                # 封存後不覆寫
