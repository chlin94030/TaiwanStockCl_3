"""v3.32 內部稽核：隨機進場（D+O）驗證的統計、資料檢查、前視修正（同業）、基準防護、整包截斷比對。"""
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import audit as A

ROOT = Path(__file__).resolve().parents[1]


def _navs(alpha=0.0004, n=1100, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2022-01-03", periods=n)
    b = rng.normal(0.0004, 0.01, n)
    s = b + alpha + rng.normal(0, 0.004, n)
    return pd.Series(np.cumprod(1 + s), idx), pd.Series(np.cumprod(1 + b), idx)


def test_window_excess_definition():
    idx = pd.bdate_range("2024-01-01", periods=6)
    nav = pd.Series([1.0, 1.1, 1.2, 1.3, 1.4, 1.5], idx)
    ben = pd.Series([1.0, 1.0, 1.1, 1.1, 1.2, 1.2], idx)
    ex = A.window_excess(nav, ben, 2)
    assert list(ex.index) == list(idx[:4]) and ex.iloc[0] == pytest.approx(0.2 - 0.1)
    assert ex.iloc[1] == pytest.approx(1.3 / 1.1 - 1 - 0.1)


def test_window_test_detects_alpha_and_none():
    s, b = _navs(0.0008)
    c = A.window_test(s, b, 60, years=3, n_boot=500)
    assert c["n"] > 600 and c["mean"] > 0.02 and c["win"] > 0.8 and c["t"] > 3 and c["p_boot"] < 0.01
    assert c["n_random"] == 200 and len(c["sample"]) == 200 and c["sample_dates"] == sorted(c["sample_dates"])
    assert A.verdict({**c, "q": 0.01})[0] == "sig"
    s0, b0 = _navs(-0.0006, seed=3)
    c0 = A.window_test(s0, b0, 20, years=3, n_boot=500)
    assert c0["mean"] < 0 and A.verdict(c0) == ("neg", "落後")
    assert A.verdict({"n": 0}) == ("na", "資料不足")
    weak = {"n": 100, "mean": 0.001, "win": 0.52, "t": 0.8, "p_boot": 0.3}
    assert A.verdict(weak)[0] == "pos"
    c1 = A.window_test(s, b, 60, years=3, n_boot=500)
    assert c1["sample"] == c["sample"]                                                     # 固定種子：可重現


def test_nw_and_bootstrap_and_bh():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0, 1.0, 2000)
    assert abs(A.nw_t(x, 0)) < 3 and A.nw_t(x[:5], 2) != A.nw_t(x[:5], 2)              # 太短 → NaN
    over = np.convolve(rng.normal(0.1, 1, 2060), np.ones(60) / 60, "valid")             # 重疊視窗：NW 比天真 t 小很多
    naive = over.mean() / (over.std(ddof=1) / np.sqrt(len(over)))
    assert A.nw_t(over, 59) < naive / 3
    p_pos = A.block_boot_p(rng.normal(0.002, 0.01, 750), 20, n_boot=800)
    p_neg = A.block_boot_p(rng.normal(-0.002, 0.01, 750), 20, n_boot=800)
    assert p_pos < 0.05 and p_neg > 0.95
    q = A.bh_q([0.01, 0.04, 0.03, np.nan, 0.5])
    assert q[0] == pytest.approx(0.04) and q[1] == pytest.approx(0.04 * 4 / 3, rel=1e-9) and np.isnan(q[3]) and q[4] == pytest.approx(0.5)


def test_matrix_and_summary():
    s, b = _navs(0.0008)
    s0, b0 = _navs(-0.0006, seed=3)
    df = A.matrix({"好": (s, b, "0050", "台股"), "差": (s0, b0, "0050", "台股")}, Os=(20, 60), n_boot=300)
    assert len(df) == 4 and set(df["code"]) <= {"sig", "pos", "neg"} and df["q"].notna().all()
    sm = A.summary(df)
    assert sm["好"]["sig"] == 2 and sm["差"]["neg"] == 2 and sm["好"]["bench"] == "0050"


def test_data_checks_flags():
    days = pd.bdate_range("2024-01-01", periods=300)
    bench = np.full(300, 0.001)
    bench[100] = 0.0
    B = SimpleNamespace(days=days, sig_pos=np.arange(0, 300, 5), sig_dates=days[::5],
                        a={"BENCH": bench, "OK": np.ones((300, 50), bool)},
                        meta={"data_quality": {"suspicious_returns": 3, "bench_bad_days": 1, "bench_bad_dates": ["2025-06-18"]},
                              "coverage": {"a": 0.9, "b": 0.2, "c": 0.1}, "config": {"research": {"inactive_factors": ["c"]}},
                              "world_keys": ["SOX"]})
    ck = {c["item"]: c for c in A.data_checks(B, today=days[-1] + pd.Timedelta(days=10))}
    assert ck["基準 0050 原始資料沒有不可能的單日漲跌（v3.32 防護）"]["status"] == "warn" and "2025-06-18" in ck["基準 0050 原始資料沒有不可能的單日漲跌（v3.32 防護）"]["detail"]
    assert ck["使用中的因子覆蓋率 ≥ 50%"]["detail"] == "b" and ck["研究資料是最新的（≤ 2 個交易日）"]["status"] in ("warn", "fail")
    assert ck["訊號日遞增且在交易日範圍內"]["status"] == "ok" and ck["基準 0050 單日報酬都在漲跌幅限制內"]["status"] == "ok"
    assert len(A.CODE_CHECKS) >= 8


def test_bench_guard(tmp_path):
    from kosto.panel import build_panel
    from kosto.store import Store
    st = Store(tmp_path)
    d = pd.bdate_range("2025-06-16", periods=4)
    rows = []
    for k, (cl, ch) in enumerate([(200, 0), (201, 1), (50.5, np.nan), (51, 0.5)]):         # 第 3 天：分割但漲跌價差缺（X）→ −75%
        rows.append([d[k], "0050", "TWSE", cl, cl, cl, cl, 1e6, 1e8, ch, "X" if np.isnan(ch) else ""])
        rows.append([d[k], "1101", "TWSE", 40, 40, 40, 40, 1e6, 1e8, 0.0, ""])
    st.append("price", pd.DataFrame(rows, columns=["date", "ticker", "board", "open", "high", "low", "close", "volume", "amount", "change", "event"]))
    P = build_panel(st)
    assert P.quality["bench_bad_days"] == 1 and P.quality["bench_bad_dates"] == [str(d[2].date())]
    assert P.bench.loc[d[2]] == 0.0 and P.bench.loc[d[1]] == pytest.approx(201 / 200 - 1, rel=1e-6)


def test_peer_rel_uses_listed_only():
    from kosto.factors import _peer_rel
    idx = pd.bdate_range("2024-01-01", periods=3)
    x = pd.DataFrame({t: [1.0, 1.0, 1.0] for t in "ABCDEF"}, index=idx)
    x["F"] = [100.0, 100.0, 100.0]
    listed = pd.DataFrame(True, index=idx, columns=x.columns)
    listed.loc[idx[0], "F"] = False                                                          # F 第一天還沒上市
    g = pd.Series("S", index=x.columns)
    out = _peer_rel(x, g, listed)
    assert np.isfinite(out.loc[idx[0], "A"]) and out.loc[idx[0], "A"] == 0.0 and np.isnan(out.loc[idx[0], "F"])
    assert out.loc[idx[1], "F"] == pytest.approx(99.0)
    listed2 = listed.copy()
    listed2.loc[idx[2], ["B", "C"]] = False
    out2 = _peer_rel(x, g, listed2)                                                          # 當天有值的只剩 4 檔 → 缺值
    assert out2.loc[idx[2]].isna().all()


def test_train_rows_only_matured():
    from kosto.research import Research
    obj = Research.__new__(Research)
    obj.B = SimpleNamespace(sig_pos=np.arange(0, 200, 5))
    obj.S = 40
    obj.cfg = {"horizons": {"mid": {"days": 20}}}
    rows = obj.train_rows(10, "mid")                                                         # 訊號 10＝第 50 天
    assert rows.max() == 5 and all(obj.B.sig_pos[r] + 21 <= 50 for r in rows)


def test_bundle_truncation_no_lookahead():
    """整個研究資料包：只用到某一天的資料重建，那天以前的排名、母池、階段、市場、遠期報酬都要一模一樣。"""
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp())
    st = Store(d)
    write_demo(st, 120, 5, start="2017-01-02", end="2022-12-30", world=True)
    cfg = load_config(overrides={"data": {"dir": str(d)}, "research": {"start": "2019-01-01"},
                                 "pools": {"sizes": [60, 100], "rules": ["ADV", "KOSTO"]}})
    Pf = build_panel(st)
    Bf = build_bundle(Pf, cfg, log=lambda *a: None)
    k_end = len(Pf.dates) - 1
    k_cut = int(len(Pf.dates) * 0.75)
    k_cut += (k_end - k_cut) % 5
    cut = Pf.dates[k_cut]
    Bt = build_bundle(build_panel(st, end=cut), cfg, log=lambda *a: None)
    sf, stt = pd.DatetimeIndex(Bf.sig_dates), pd.DatetimeIndex(Bt.sig_dates)
    common = [x for x in stt if x <= cut - pd.Timedelta(days=10) and x in set(sf)]
    assert len(common) > 80
    fi, ti = [sf.get_loc(x) for x in common], [stt.get_loc(x) for x in common]
    tf, tt = list(Bf.tickers), list(Bt.tickers)
    both = [x for x in tt if x in tf]
    cf, ct = [tf.index(x) for x in both], [tt.index(x) for x in both]
    assert Bf.meta["factors"] == Bt.meta["factors"]
    np.testing.assert_array_equal(Bf.a["U"][fi][:, cf], Bt.a["U"][ti][:, ct])
    np.testing.assert_array_equal(Bf.a["RANKS"][:, fi][:, :, cf], Bt.a["RANKS"][:, ti][:, :, ct])
    for k in ("STAGE", "DTOP", "WSUP", "CAP", "MCAP", "RSI14", "BIAS20"):
        np.testing.assert_array_equal(Bf.a[k][fi][:, cf], Bt.a[k][ti][:, ct], err_msg=k)
    np.testing.assert_array_equal(Bf.a["MKT"][fi], Bt.a["MKT"][ti])
    for k, (h, H) in enumerate(Bf.meta["horizon_days"].items()):
        mt = [n for n, x in enumerate(common) if x <= cut - pd.Timedelta(days=int(H * 1.6) + 10)]
        np.testing.assert_allclose(Bf.a["FWD"][k][[fi[n] for n in mt]][:, cf], Bt.a["FWD"][k][[ti[n] for n in mt]][:, ct], equal_nan=True)


def test_app_and_docs_v332():
    app = (ROOT / "app.py").read_text(encoding="utf-8")
    for s in ("def audit_section", "AU.matrix(", "AU.data_checks(", "AU.CODE_CHECKS", "def audit_series", "audit_hist(", "def us_audit_json"):
        assert s in app, s
    doc = (ROOT / "docs" / "v3.32_audit.md").read_text(encoding="utf-8")
    for s in ("前視", "D+O", "Newey", "自助法", "q 值", "0050", "SPY", "模型不變", "開發期"):
        assert s in doc, s
    assert '__version__ = "3.32.0"' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
