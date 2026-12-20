"""3.47.0（next/verified-daily）：KOSTO_346_Claude.md 第 8 節 P0 工項的重現測試。

每個工項先寫能重現問題的測試，再改程式。測試名稱以工項編號開頭，方便對照交付表。
"""
from __future__ import annotations

import builtins
import importlib
import sys

import numpy as np
import pandas as pd
import pytest


# ------------------------------------------------------------------ P0-01 乾淨重建
@pytest.fixture
def no_scipy(monkeypatch):
    """乾淨環境只裝 requirements-test.txt，沒有 scipy。3.46 的嚴格測試在這種環境 2 項失敗、17 項錯誤。"""
    real = builtins.__import__

    def guard(name, *a, **k):
        if name == "scipy" or name.startswith("scipy."):
            raise ModuleNotFoundError("No module named 'scipy'（P0-01 乾淨環境）")
        return real(name, *a, **k)
    for k in [m for m in sys.modules if m == "scipy" or m.startswith("scipy.")]:
        monkeypatch.delitem(sys.modules, k)
    monkeypatch.setattr(builtins, "__import__", guard)
    yield


def test_p0_01_composite_runs_without_scipy(no_scipy):
    from tests.test_v344 import _cbundle
    from kosto import composite as CP
    CP._IC.clear()
    out = CP.run(_cbundle(), None, horizons=("mid",))
    assert "error" not in out["mid"], out["mid"].get("error")
    assert np.isfinite(out["mid"]["valid"]["mono"])


def test_p0_01_rank_correlation_matches_definition():
    from kosto.stats import rank_corr
    a = pd.Series([3.0, 1.0, 2.0, np.nan, 5.0])
    b = pd.Series([30.0, 10.0, 25.0, 7.0, 40.0])
    assert rank_corr(a, b) == pytest.approx(1.0)
    assert rank_corr(a, -b) == pytest.approx(-1.0)
    x = pd.Series([1.0, 2.0, 2.0, 4.0])
    y = pd.Series([1.0, 3.0, 2.0, 4.0])
    r = x.rank().corr(y.rank())                       # Spearman＝名次的 Pearson（同分取平均名次）
    assert rank_corr(x, y) == pytest.approx(r)
    assert np.isnan(rank_corr(pd.Series([1.0, 1.0, 1.0]), pd.Series([1.0, 2.0, 3.0])))
    assert np.isnan(rank_corr(pd.Series([1.0]), pd.Series([2.0])))


def test_p0_01_etf_and_us_validation_without_scipy(no_scipy):
    from tests.test_v344 import test_etf_score_latest_validate_and_look_through, test_us_composite_and_live
    test_etf_score_latest_validate_and_look_through()
    test_us_composite_and_live()


def test_p0_01_requirements_cover_imports():
    """執行期會 import 的第三方套件都要列在 requirements；不能靠測試機剛好裝了。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    req = (root / "requirements.txt").read_text(encoding="utf-8").lower()
    src = "\n".join(p.read_text(encoding="utf-8") for p in (root / "kosto").rglob("*.py"))
    for mod, pkg in (("scipy", "scipy"), ("sklearn", "scikit-learn"), ("statsmodels", "statsmodels")):
        if f"import {mod}" in src or f"from {mod}" in src:
            assert pkg in req, f"{mod} 被 import 但不在 requirements.txt"
    assert 'method="spearman"' not in src and "method='spearman'" not in src, "pandas spearman 需要 scipy，改用 kosto.stats.rank_corr"


# ------------------------------------------------------------------ P0-02 資料可用性（實測待現場，這裡驗隔離的路徑）
@pytest.mark.parametrize("now,phase", [("2026-03-06 15:30-05:00", "盤中"), ("2026-03-06 16:00-05:00", "盤後"),
                                       ("2026-03-09 15:59-04:00", "盤中"), ("2026-03-09 16:00-04:00", "盤後"),
                                       ("2026-11-27 12:59-05:00", "盤中"), ("2026-11-27 13:00-05:00", "盤後")])
def test_p0_02_us_dst_and_early_close_python_matches_mobile(now, phase):
    from kosto.sessions import clock
    assert clock("US", now)["phase"] == phase


def _probe_csv(scope, days, last_missing=False, gap=None):
    rows = []
    for t in ("A1", "A2", "A3"):
        for k, d in enumerate(days):
            if last_missing and t == "A2" and d == days[-1]:
                continue
            if gap is not None and d == gap:
                continue
            p = 100 + k * .1
            rows.append(dict(scope=scope, date=d.strftime("%Y-%m-%d"), ticker=t, name=t, board="TWSE", sector="x",
                             open=p, close=p, adj=p * (.98 if k < 60 else 1.0), amount=5e7))
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")


def test_p0_02_live_probe_flags_stale_gaps_and_actions():
    import verification.live_probe as LP
    from kosto.sessions import trading
    days = [d for d in pd.bdate_range("2026-05-01", "2026-12-15") if trading("TW", d)]
    good = LP.check("TW", "A1 A2 A3", now="2026-12-15 15:00+08:00", fetch=lambda s, c: (_probe_csv(s, days), []))
    assert good["ok"] and good["items"]["A1"]["fresh"] and good["items"]["A1"]["adj_changes"]
    stale = LP.check("TW", "A1 A2 A3", now="2026-12-16 15:00+08:00", fetch=lambda s, c: (_probe_csv(s, days), []))
    assert not stale["ok"] and any("應到" in x for x in stale["issues"])
    hole = LP.check("TW", "A1 A2 A3", now="2026-12-15 15:00+08:00", fetch=lambda s, c: (_probe_csv(s, days, gap=days[-30]), []))
    assert any("缺" in x for x in hole["issues"])
    part = LP.check("TW", "A1 A2 A3", now="2026-12-15 15:00+08:00", fetch=lambda s, c: (_probe_csv(s, days), ["A4"]))
    assert not part["ok"] and "A4" in part["failed"]
    down = LP.check("TW", "A1 A2 A3", now="2026-12-15 15:00+08:00", fetch=lambda s, c: (_ for _ in ()).throw(TimeoutError("x")))
    assert not down["ok"] and "TimeoutError" in down["issues"][0]


# ------------------------------------------------------------------ P0-03 時間與來源（逐欄可知時點、修訂、晚到、次日公告、臨時休市）
def _sessions(m="TW", start="2026-11-02", end="2026-12-15"):
    from kosto.sessions import trading
    return pd.DatetimeIndex([d for d in pd.bdate_range(start, end) if trading(m, d)])


def _ev(t, field, value, avail, period=None, rev=1):
    return dict(ticker=t, field=field, value=value, available_at=avail, period_end=period or avail[:10], revision=rev, source="test")


def test_p0_03_one_second_late_moves_to_next_session():
    from kosto.pit import as_known
    days = _sessions()
    ev = pd.DataFrame([_ev("2330", "flows", 1e8, "2026-12-01T13:30:01+08:00"),      # 收盤後 1 秒
                       _ev("2317", "flows", 2e8, "2026-12-01T13:30:00+08:00")])     # 收盤那一刻
    w = as_known(ev, days, "TW")["flows"]
    assert np.isnan(w.at[pd.Timestamp("2026-12-01"), "2330"]) and w.at[pd.Timestamp("2026-12-02"), "2330"] == 1e8
    assert w.at[pd.Timestamp("2026-12-01"), "2317"] == 2e8


def test_p0_03_revision_applies_only_from_its_publication():
    from kosto.pit import as_known
    days = _sessions()
    ev = pd.DataFrame([_ev("2330", "sales", .10, "2026-11-10T12:00:00+08:00", "2026-10-31", 1),
                       _ev("2330", "sales", .25, "2026-11-20T18:00:00+08:00", "2026-10-31", 2)])   # 修訂重發（收盤後）
    w = as_known(ev, days, "TW")["sales"]["2330"]
    assert w[pd.Timestamp("2026-11-10")] == .10 and w[pd.Timestamp("2026-11-20")] == .10    # 修訂當天收盤後才公布
    assert w[pd.Timestamp("2026-11-23")] == .25                                            # 下一個交易日起才用新值
    # 舊版本（revision 較小）晚到，不能蓋掉已公布的新版本；同一版本重複出現 → 拒絕整份（來源有問題）
    ev2 = pd.concat([ev, pd.DataFrame([_ev("2330", "sales", .05, "2026-11-25T09:00:00+08:00", "2026-10-31", 0)])])
    assert as_known(ev2, days, "TW")["sales"]["2330"][pd.Timestamp("2026-11-25")] == .25
    with pytest.raises(ValueError, match="重複"):
        as_known(pd.concat([ev, ev.iloc[[0]]]), days, "TW")


def test_p0_03_late_arrival_and_next_day_announcement():
    from kosto.pit import as_known
    days = _sessions()
    ev = pd.DataFrame([_ev("2330", "flows", 5e7, "2026-12-02T08:30:00+08:00", "2026-12-01"),      # 次日盤前才公布前一日法人
                       _ev("2317", "margin", .02, "2026-12-09T20:00:00+08:00", "2026-09-30")])      # 晚到很多天的季報
    k = as_known(ev, days, "TW")
    assert np.isnan(k["flows"].at[pd.Timestamp("2026-12-01"), "2330"]) and k["flows"].at[pd.Timestamp("2026-12-02"), "2330"] == 5e7
    m = k["margin"]["2317"]
    assert m[:pd.Timestamp("2026-12-09")].isna().all() and m[pd.Timestamp("2026-12-10")] == .02


def test_p0_03_expiry_period_and_timezone_rules():
    from kosto.pit import as_known
    days = _sessions(start="2026-06-01")
    ok = pd.DataFrame([_ev("2330", "pe", 18., "2026-06-02T12:00:00+08:00")])
    pe = as_known(ok, days, "TW")["pe"]["2330"]
    assert pe[pd.Timestamp("2026-06-02")] == 18. and np.isnan(pe[pd.Timestamp("2026-12-15")])   # 超過 120 天就過期
    for bad in (_ev("2330", "pe", 1., "2026-06-02T12:00:00"),                                  # 沒有時區
                _ev("2330", "pe", 1., "2026-06-02T12:00:00+08:00", "2026-06-05"),            # 期間結束晚於公布
                _ev("2330", "nope", 1., "2026-06-02T12:00:00+08:00")):                      # 不認得的欄位
        with pytest.raises(ValueError):
            as_known(pd.DataFrame([bad]), days, "TW")


def test_p0_03_feed_with_events_gets_new_policy_and_hash(tmp_path):
    from kosto import daily_data as dt, daily_model as dm
    from kosto.pit import attach
    demo = dt.demonstration("TW").subset("個股")
    cols = list(demo.c.columns[:8])
    rows = []
    for t in cols:
        v = pd.DataFrame({"date": demo.c.index.strftime("%Y-%m-%d"), "ticker": t, "open": (demo.o[t] * demo.raw[t] / demo.c[t]).values,
                          "close": demo.raw[t].values, "adj": demo.c[t].values, "amount": demo.amount[t].values, "sector": demo.info[t]["sector"]})
        rows.append(v.tail(300))
    p = tmp_path / "px.csv"
    pd.concat(rows).to_csv(p, index=False)
    f = dt.csv_feed(p, "TW")
    assert len(f.data_hash) == 64
    ev = []
    for t in cols:
        for d in f.c.index[-200:]:
            ds = d.strftime("%Y-%m-%d")
            for k in ("sales", "accel", "margin", "earnings", "pe", "pb"):
                ev.append(_ev(t, k, float(abs(hash((t, k))) % 97) / 10 + 1, ds + "T09:00:00+08:00"))
            ev.append(_ev(t, "flows", 1e6 * (1 + cols.index(t)), ds + "T15:00:00+08:00"))            # 收盤後 → 下一次訊號
    g = attach(f, pd.DataFrame(ev))
    assert g.pit and g.events_hash and set(g.extra) >= {"flows", "sales", "pe"}
    a, b = dm.run(f, 20, mode="price", now="2026-12-15 17:00+08:00"), dm.run(g, 20, mode="full", now="2026-12-15 17:00+08:00")
    assert b["pit"] == "per-column-v1" and b["key"] != a["key"] and b["data_hash"] == g.data_hash
    assert "pit" not in a                                                    # 舊的價量規則識別碼不變


def test_p0_03_single_known_at_cannot_enter_forward():
    from kosto import daily_data as dt, daily_model as dm
    f = dt.demonstration("TW").subset("個股")
    f.demo, f.pit = False, ""                                                     # 模擬「只有單一 known_at」的多因子 CSV
    s = dm.run(f, 20, now="2026-12-15 17:00+08:00")
    assert any("逐欄" in x for x in s["blocked"])                                  # 多因子但沒有逐欄時點 → 封鎖前瞻
    from kosto import daybook as db
    log = []
    db.finalize(f, s, log, now="2026-12-15 17:00+08:00")
    assert log and not log[-1]["eligible"]                                         # 有紀錄（可查），但不是合格前瞻


def test_p0_03_temporary_closure_blocks_day(monkeypatch):
    from kosto import sessions as S
    monkeypatch.setitem(S.TEMPORARY["TW"], "2026-09-29", "颱風停市（測試）")
    assert not S.trading("TW", pd.Timestamp("2026-09-29"))
    assert S.clock("TW", "2026-09-29 10:00+08:00")["phase"] == "休市"
    from kosto.daybook import day_end
    assert day_end("TW", "2026-09-26", 1) == "2026-09-30"


# ------------------------------------------------------------------ P0-06 前瞻獨立性（跨端邊界樣本）
def test_p0_06_scores_are_quantized_so_threshold_ties_agree():
    from kosto import daily_data as dt, daily_model as dm
    f = dt.demonstration("TW").subset("個股")
    x = dm.features(f, 20)
    s = x["score"].stack().dropna()
    assert ((s * 1e9).round() - s * 1e9).abs().max() < 1e-3


def test_p0_06_cross_end_edge_scenarios():
    """tie／nobody／cap／missing／exitzero／pit 六種邊界，桌面與行動兩端的名單、門檻、分數、批次統計完全一致。
    3.46 在一般亂數資料就會在門檻剛好 60 分時兩端不一致（59.99999999999999 vs 60.0），已修正。"""
    import shutil
    if not shutil.which("node"):
        pytest.skip("需要 Node.js 22 以上")
    import verification.compare_edges as CE
    CE.main()


def test_p0_03_closures_same_on_desktop_and_mobile():
    import json, re
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    cfg = json.loads((root / "config/daily/closures.json").read_text(encoding="utf-8"))
    js = (root / "mobile/src/constants.js").read_text(encoding="utf-8")
    m = re.search(r"CLOSURES=(\{.*?\});", js)
    assert m and json.loads(m.group(1)) == {k: cfg[k] for k in ("TW", "US")}


def test_release_version_and_offline_build_present():
    from pathlib import Path
    from kosto import __version__
    root = Path(__file__).resolve().parents[1]
    assert __version__ == "3.49.3"                    # 3.49／3.49.1／3.49.2／3.49.3：只改版本號（行動版與離線檔仍是 3.48，未改動）；其餘檢查不變
    html = (root / "KOSTO_348_Offline.html").read_text(encoding="utf-8")
    assert "3.48.0" in html and "/manifest.webmanifest" not in html
    assert not (root / "KOSTO_346_Offline.html").exists() and not (root / "KOSTO_347_Offline.html").exists()
