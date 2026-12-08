"""v3.36.1：驗證報告加上股災期間表現、驗收閘門明細、策略 vs 基準（含美股 ETF vs SPY）、因子連續兩季反向。"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import vreport as VR

ROOT = Path(__file__).resolve().parents[1]


def _nav(path, start="2024-01-01"):
    d = pd.bdate_range(start, periods=len(path))
    return pd.Series(np.asarray(path, float), index=d)


def _two_crashes():
    up = np.linspace(100, 120, 40)
    c1 = np.linspace(120, 96, 20)                 # −20%
    r1 = np.linspace(96, 125, 40)                 # 回到前高
    c2 = np.linspace(125, 95, 15)                 # −24%，還沒回到前高
    tail = np.linspace(95, 105, 20)
    return _nav(np.r_[up, c1[1:], r1[1:], c2[1:], tail[1:]])


def test_episodes_finds_both_crashes_and_open_one():
    ep = VR.episodes(_two_crashes(), -0.15)
    assert len(ep) == 2
    assert abs(ep[0]["dd"] + 0.20) < 1e-9 and ep[0]["recover"] is not None
    assert abs(ep[1]["dd"] + 0.24) < 1e-9 and ep[1]["recover"] is None
    assert VR.episodes(_nav(np.linspace(100, 90, 50)), -0.15) == []          # 只跌 10%


def test_crash_table_and_summary():
    b = _two_crashes()
    m = b ** 1.3 / b.iloc[0] ** 0.3                                              # 高貝他：跌得比較多
    ct = VR.crash_table({"0050": b, "中線模型": m, "短": m.iloc[200:]})
    assert set(ct["組合"]) == {"0050", "中線模型"}                                # 沒涵蓋高點的序列略過
    x = ct[ct["組合"] == "中線模型"]
    assert (x["高點→低點"].to_numpy() < x["0050 跌幅"].to_numpy() - 0.03).all()
    cs = VR.crash_summary(ct)
    assert cs["n"] == 2 and cs["worse"] == 2 and cs["worse_last3"] == 2 and cs["last_recovered"] is False
    assert VR.crash_summary(pd.DataFrame()) == {} and VR.crash_table({}).empty


def test_recent_ic_lag_and_reverse2():
    ic = np.zeros((80, 2))
    ic[:, 0] = -0.02                            # 一直反向
    ic[:67, 1], ic[67:, 1] = 0.02, -0.10        # 最近一季才轉負
    m, _ = VR.recent_ic(ic, 50)
    mp, _ = VR.recent_ic(ic, 50, lag=13)
    assert m[0] < 0 and mp[0] < 0 and mp[1] > 0
    ft = pd.DataFrame({"factor": ["a", "b"], "中文": ["甲", "乙"], "weight": [0.2, 0.2], "ic_all": [0.03, 0.03], "ic_dev": [0.03, 0.03],
                       "ic_holdout": [0.02, 0.02], "t_all": [2, 2]})
    df = VR.factor_health(ft, m, np.array([-1.0, -1.0]), mp).set_index("factor")
    assert bool(df.loc["a", "reverse2"]) and bool(df.loc["b", "reverse"]) and not bool(df.loc["b", "reverse2"])
    dx = VR.diagnostics({"factors": {"mid": VR.factor_health(ft, m, np.array([-1.0, -1.0]), mp)}})
    two = [d for d in dx if "連續兩季" in d["finding"]]
    one = [d for d in dx if "這一季才開始反向" in d["finding"]]
    assert two and two[0]["level"] == "mid" and "甲" in two[0]["finding"] and "乙" not in two[0]["finding"]
    assert one and one[0]["level"] == "info" and "乙" in one[0]["finding"]


def test_new_diagnostics_rules():
    b = _two_crashes()
    m = b ** 1.3 / b.iloc[0] ** 0.3
    ev = pd.DataFrame({"key": ["K2", "K4"], "zh": ["穩健", "核心衛星"], "cagr": [0.47, 0.40], "mdd": [-0.40, -0.336], "sharpe": [1.4, 1.4],
                       "calmar": [1.18, 1.21], "r1y": [0.58, 0.62], "pass_cagr": [True, True], "pass_mdd": [False, True], "pass_1y": [True, True],
                       "pass": [False, True]})
    inp = {"crashes": VR.crash_table({"0050": b, "中線模型": m}), "ev": ev, "pick": {"key": "K4", "zh": "核心衛星", "passed": True},
           "horizons": {"long": {"gates": "5/8", "gate_rows": [{"閘門": f"g{i}", "通過": i < 5} for i in range(8)]},
                        "mid": {"gates": "7/8", "gate_rows": [{"閘門": f"g{i}", "通過": i < 7} for i in range(8)]}},
           "audit": {"台股 ETF 最佳組合（前推樣本外）": {"sig": 0, "pos": 0, "neg": 5, "cells": 5, "kind": "台股 ETF", "bench": "0050"},
                     "美股 ETF・積極型": {"sig": 0, "pos": 5, "neg": 0, "cells": 5, "kind": "美股 ETF", "bench": "SPY"}},
           "checks": [{"item": "使用中的因子覆蓋率 ≥ 50%", "status": "warn", "detail": "c_short_ratio"}]}
    dx = VR.diagnostics(inp)
    areas = [d["area"] for d in dx]
    assert "股災表現" in areas and "驗收閘門（長線）" in areas and "驗收閘門（中線）" not in areas
    k2 = next(d for d in dx if d["area"] == "配置")
    assert "最大回撤" in k2["finding"] and "K4" in k2["finding"] and "年化" not in k2["finding"].split("門檻")[0]
    etf = [d for d in dx if d["area"] == "ETF"]
    assert len(etf) == 1 and "台股 ETF" in etf[0]["finding"]
    assert any(d["area"] == "資料檢查" and d["level"] == "info" for d in dx)
    g = next(d for d in dx if d["area"] == "驗收閘門（長線）")
    assert "g5" in g["finding"] and "g0" not in g["finding"]


def test_bench_windows_aligns_dates():
    s = _nav(np.linspace(100, 200, 800), "2022-01-03")
    bm = _nav(np.linspace(100, 150, 900), "2021-09-01")
    bw = VR.bench_windows({"美股 ETF・積極型": (s, bm, "SPY", "美股 ETF"), "壞的": (None, None, None, None)})
    assert len(bw) == 1 and bw.iloc[0]["基準"] == "SPY"
    r = bw.iloc[0]
    assert abs(r["all_策略"] - 1.0) < 1e-9 and r["all_基準"] < 0.5                 # 基準只取策略有的日期


def test_build_includes_new_sections():
    b = _two_crashes()
    m = b ** 1.3 / b.iloc[0] ** 0.3
    inp = {"version": "3.36.1", "data_last": "2026-12-08", "crashes": VR.crash_table({"0050": b, "中線模型": m}),
           "bench_windows": VR.bench_windows({"台股個股・中線": (m, b, "0050", "台股個股")}),
           "horizons": {"mid": {"pool": "x", "variant": "v", "gates": "7/8",
                                "gate_rows": [{"閘門": "盲測期超額 > 0", "數值": 0.05, "門檻": 0.0, "通過": True, "fmt": "pct"},
                                              {"閘門": "資訊比率 ≥ 門檻", "數值": 0.4, "門檻": 0.5, "通過": False, "fmt": "num"}]}}}
    z = zipfile.ZipFile(io.BytesIO(VR.build(inp)))
    h = z.read("validation_report.html").decode("utf-8")
    assert "股災（0050 從前高跌 15% 以上）" in h and "驗收閘門明細" in h and "各策略 vs 自己的基準" in h and "資訊比率 ≥ 門檻" in h
    xl = pd.read_excel(io.BytesIO(z.read("validation_report.xlsx")), sheet_name=None)
    assert {"股災表現", "驗收閘門", "策略vs基準"} <= set(xl) and len(xl["驗收閘門"]) == 2
    assert "gate_rows" not in xl["回測摘要"].columns
    js = json.loads(z.read("validation_summary.json"))
    assert js["crashes"]["summary"]["n"] == 2 and js["crashes"]["rows"] and js["strategy_vs_bench"]


def test_app_wiring_v3361():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'put("crashes", lambda: VR.crash_table(ck.get("series") or {}))' in src
    assert "VR.bench_windows(audit_series(BID))" in src and "lag=13" in src and '"gate_rows"' in src
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
