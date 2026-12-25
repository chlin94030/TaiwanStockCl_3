"""v3.49.9 第二次檢視：資料時點。所有新欄位與每一條線的權重，用「只到某一天的資料」重建，那天以前要逐位元相同；營收真正的法定期限。"""
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto.sources import official as O


@pytest.fixture(scope="module")
def pair():
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp())
    st = Store(d)
    write_demo(st, 140, 5, start="2018-01-02", end="2023-06-30", world=True, holders=True, fin=True)
    cfg = load_config(overrides={"data": {"dir": str(d)}, "research": {"start": "2020-01-01"}, "pools": {"sizes": [60, 100], "rules": ["ADV", "KOSTO", "INST2Y", "MCAP"]}})
    P = build_panel(st)
    k = int(len(P.dates) * .93)
    k += (len(P.dates) - 1 - k) % 5
    f = build_bundle(P, cfg, log=lambda *_: None)
    t = build_bundle(build_panel(st, end=P.dates[k]), cfg, log=lambda *_: None)
    return cfg, f, t


def _maps(f, t):
    sf, st_ = pd.DatetimeIndex(f.sig_dates), pd.DatetimeIndex(t.sig_dates)
    c = [x for x in st_ if x in set(sf)]
    tf, tt = list(f.tickers), list(t.tickers)
    b = [x for x in tt if x in tf]
    return c, [sf.get_loc(x) for x in c], [st_.get_loc(x) for x in c], [tf.index(x) for x in b], [tt.index(x) for x in b]


def test_every_new_array_is_unchanged_by_later_data(pair):
    _, f, t = pair
    c, i, j, a, b = _maps(f, t)
    assert len(c) > 100
    for k in ("B1C_U", "X1_U"):
        assert np.array_equal(f.a[k][i][:, a], t.a[k][j][:, b]), k
    for k in ("B1C_MST", "B1C_IST", "B1C_VST", "B1C_LOST", "X_AGE", "MCAP"):
        assert np.array_equal(f.a[k][i][:, a], t.a[k][j][:, b], equal_nan=f.a[k].dtype.kind == "f"), k
    assert np.array_equal(f.a["B1C_RANKS"][:, i][:, :, a], t.a["B1C_RANKS"][:, j][:, :, b])
    D = [x for x in pd.DatetimeIndex(t.days) if x in set(pd.DatetimeIndex(f.days))]
    p, q = [f.days.get_loc(x) for x in D], [t.days.get_loc(x) for x in D]
    for k in ("X_BUY", "X_SELL"):
        assert np.array_equal(f.a[k][p][:, a], t.a[k][q][:, b]), k
    for h, H in enumerate((5, 20, 60)):                                                                  # 標籤：到期（含延後）之後才可能改變
        m = [n for n, x in enumerate(c) if int(t.sig_pos[j[n]]) + H + 6 < len(t.days)]
        assert np.array_equal(f.a["B1C_FWD"][h][[i[n] for n in m]][:, a], t.a["B1C_FWD"][h][[j[n] for n in m]][:, b], equal_nan=True)


@pytest.mark.parametrize("key,h", [("B0", "mid"), ("B0", "long"), ("B1c", "mid"), ("EV8", "mid"), ("CAP55H", "mid"), ("EQ4", "mid"), ("EQ4-VI", "mid"), ("HLD", "mid"), ("S5", "short")])
def test_weights_of_every_line_do_not_look_ahead(pair, key, h):
    from kosto import b1c
    from kosto import tournament as T
    from kosto import watch as W
    from kosto.research import Research
    cfg, f, t = pair
    c, i, j, _, _ = _maps(f, t)

    def w(B):
        R = Research(b1c.make(B) if key == "B1c" else B, cfg, log=lambda *_: None)
        v = T.variant_of(R, h, T.base_params(cfg, h))
        x, _ = R.schedule("KOSTO", 100, h, v)
        if key in ("B0", "B1c"):
            return x
        z = W.variant(R, key, h, "KOSTO", 100, v, x, R.spec(h, v))
        assert z is not None, key
        return z[0]
    A, B = w(f), w(t)
    n = 0
    for p, q in zip(i, j):
        assert (A[p] is None) == (B[q] is None)
        if A[p] is not None:
            assert np.allclose(A[p], B[q], atol=1e-7)
            n += 1
    assert n > 20


# ---------------------------------------------------------------- 營收真正的期限
def test_revenue_deadlines_follow_the_announcements():
    assert O.revenue_available_date(202701) == pd.Timestamp("2027-02-15")                               # 2/10 還在春節；多數公司 2/15 才需要公布
    assert O.revenue_available_date(202401) == pd.Timestamp("2024-02-10")                               # 正式模型的歷史不改
    assert [O.revenue_due(m).day for m in (201901, 202001, 202401, 202701, 202612)] == [15, 15, 15, 15, 10]
    assert O.revenue_due(202701, True) == pd.Timestamp("2027-02-19")
    assert O.revenue_due(202512, True).day == 10 and O.revenue_due(202601, True).day == 15 and O.revenue_due(202606, True).day == 15


def test_exact_mode_delays_only_the_extended_months_and_insurers():
    from types import SimpleNamespace
    from kosto.panel import revenue_daily
    d = pd.bdate_range("2019-01-02", "2026-06-30")
    ym = [y * 100 + m for y in range(2018, 2027) for m in range(1, 13)]
    r = pd.DataFrame({"2330": np.arange(len(ym), dtype=float) + 1, "2881": np.arange(len(ym), dtype=float) + 1}, index=ym)
    P = SimpleNamespace(rev_m=r, dates=d, tickers=pd.Index(["2330", "2881"]))
    a = revenue_daily(P, lambda x: x)
    P.rev_exact = True
    b = revenue_daily(P, lambda x: x)
    x = pd.DatetimeIndex(d[(a["2330"] != b["2330"]).to_numpy() & a["2330"].notna().to_numpy()])
    long = x.to_series().groupby([x.year, x.month]).size()
    assert {k for k, n in long.items() if n > 2} == {(2019, 2), (2020, 2), (2024, 2)}                   # 展延的月份差好幾天，其餘月份只差期限當天
    assert x.day.min() >= 10 and long[~long.index.isin([(2019, 2), (2020, 2), (2024, 2)])].max() == 1
    y = pd.DatetimeIndex(d[((a["2881"] != b["2881"]) & (a["2330"] == b["2330"])).to_numpy()])
    assert len(y) and y.min() >= pd.Timestamp("2026-02-10") and set(y.day) <= {11, 12, 13, 14, 15, 16, 17}


def test_reports_wait_until_the_day_after_the_real_deadline():
    from kosto.extra import report_due
    from kosto.panel import day_after_deadline
    d = pd.bdate_range("2026-01-02", "2026-12-24")
    q = report_due(2026, 3)
    assert day_after_deadline(d, q["一般"]) == pd.Timestamp("2026-11-17")                                # 11/14 是週六 → 11/16 截止 → 11/17 才一定看得到
    assert day_after_deadline(d, q["金控"]) == pd.Timestamp("2026-12-01")
    assert day_after_deadline(d, report_due(2026, 2)["金融或KY"]) == pd.Timestamp("2026-09-01") and report_due(2026, 2)["一般"].day == 14
    assert day_after_deadline(d, pd.Timestamp("2027-01-10")) == pd.Timestamp("2027-01-12")                # 還沒到的期限也要能算


def test_every_corrected_factor_really_reaches_the_corrected_baseline(pair):
    """3.49.9 自查抓到的：算好了修正值，但組資料包時沒有收進去，「公布時點」那一步其實什麼都沒改。"""
    from kosto import b1c as C
    _, f, _ = pair
    n, F = list(f.meta["b1c_factors"]), list(f.factors)
    want = {x for x in (*C.CHIP_INST, *C.CHIP_MARGIN, *C.VALUE, *C.REVENUE, *C.FOREIGN) if x in F}
    assert want <= set(n)
    a, b = np.asarray(f.a["U"]), np.asarray(C.make(f, C.STEPS[:3]).a["U"])
    c = np.asarray(C.make(f, C.STEPS[:4]).a["U"])
    j = F.index("f_rev_rel")
    assert np.array_equal(a[:, :, j], b[:, :, j]) and not np.array_equal(b[:, :, j], c[:, :, j])
    d = pd.DatetimeIndex(f.sig_dates)[(b[:, :, j] != c[:, :, j]).mean(1) > .2]                                # 大多數股票一起變的日子＝申報期限附近
    assert len(d) and set(d.day) <= set(range(10, 19))
