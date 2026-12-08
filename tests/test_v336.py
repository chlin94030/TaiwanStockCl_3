"""v3.36：驗證報告下載（給模型修正參考）— kosto/vreport.py 與 App 接線。"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import vreport as VR

ROOT = Path(__file__).resolve().parents[1]


def _ft():
    return pd.DataFrame({
        "factor": ["a", "b", "c", "d"], "中文": ["甲", "乙", "丙", "丁"],
        "weight": [0.30, -0.10, 0.0, 0.20],
        "ic_all": [0.05, -0.02, 0.01, 0.03], "ic_dev": [0.05, -0.02, 0.01, 0.03], "ic_holdout": [0.04, -0.01, 0.02, -0.01],
        "ic_1y": [0, 0, 0, 0], "t_all": [3, -1, 0.5, 2]})


def _inp(**kw):
    days = pd.bdate_range("2025-01-01", periods=300)
    fs = pd.DataFrame({"筆數": [40, 20], "已到期": [30, 14], "平均報酬": [0.01, 0.02], "0050同期": [0.015, 0.01],
                       "平均超額": [-0.005, 0.01], "勝過0050比例": [0.4, 0.6]}, index=pd.Index(["short", "mid"], name="h"))
    fe = pd.DataFrame({"date": days[-5:], "h": ["mid"] * 5, "picks": [["2330", "2317"]] * 5, "ret": [0.01, 0.02, np.nan, 0.0, -0.01],
                       "bench": [0.0, 0.01, np.nan, 0.01, 0.0], "matured": [True, True, False, True, True], "held_days": [20, 20, 0, 20, 20]})
    ic1, t1 = np.array([-0.03, -0.01, 0.06, 0.02]), np.array([-2.5, -0.5, 3.0, 1.0])
    inp = {"version": "3.36.0", "data_last": "2026-12-08", "built_at": "2026-12-08 20:00", "synthetic": False,
           "vstatus": {"lamp": "amber", "title": "驗證持續中，最近落後", "lines": ["a", "b"], "research": {"state": "ok", "last": "2026-12-08", "behind": 0},
                       "forward": {}, "recent": {}},
           "checks": [{"item": "研究資料是最新的", "status": "ok", "detail": "-"}, {"item": "價格沒有缺漏", "status": "fail", "detail": "缺 3 天"}],
           "fwd_summary": fs, "fwd_entries": fe,
           "wins": {"中線模型": {"1y": {"ret": 0.05, "mdd": -0.1}}, "0050": {"1y": {"ret": 0.30, "mdd": -0.08}},
                    "0050 去掉台積電（前 50 大市值加權近似）": {"1y": {"ret": 0.02, "mdd": -0.09}}},
           "ev": pd.DataFrame({"key": ["A", "B"], "zh": ["甲", "乙"], "cagr": [0.1, 0.12], "mdd": [-0.2, -0.25], "sharpe": [0.8, 0.9],
                               "calmar": [0.5, 0.48], "r1y": [0.05, 0.2], "pass": [False, True]}),
           "pick": {"key": "B", "passed": True},
           "roll": pd.Series(np.r_[np.full(240, 0.02), np.full(60, -0.03)], index=days),
           "factors": {"mid": VR.factor_health(_ft(), ic1, t1)},
           "watch": {"since": "2026-06-01", "need": 120, "rows": [{"key": "W1", "name": "低波", "h": "mid", "days": 80, "ret_var": 0.05, "ret_base": 0.03,
                                                                   "d_ret": 0.02, "d_mdd": 0.01, "status": "lead", "status_zh": "領先中"}]},
           "horizons": {"mid": {"pool": "all300", "variant": "base", "oos_cagr": 0.12, "hold_cagr": 0.1, "oos_mdd": -0.2, "gates": "5/6", "monitor": "–"}},
           "audit": {"中線": {"sig": 3, "pos": 10, "neg": 2, "cells": 12}},
           "rebound": {"verdict": ("wait", "樣本不足"), "drop_q": {"20": {"n": 40, "mean": 0.01}}}}
    inp.update(kw)
    return inp


# ------------------------------------------------------------------ 因子健康
def test_factor_health_flags():
    df = VR.factor_health(_ft(), np.array([-0.03, -0.01, 0.06, 0.02]), np.array([-2.5, -0.5, 3.0, 1.0]))
    f = df.set_index("factor")
    assert bool(f.loc["a", "reverse"]) and not bool(f.loc["d", "reverse"])           # 正權重、近一年 IC 負
    assert not bool(f.loc["b", "reverse"])                                            # 負權重、IC 也負 → 同向
    assert bool(f.loc["c", "unused_strong"]) and not bool(f.loc["a", "unused_strong"])
    assert bool(f.loc["d", "fading"])                                                 # 全期同向、盲測期反向
    assert list(df["factor"])[0] == "a"                                               # 依 |權重| 排序


def test_factor_health_tiny_ic_not_flagged_and_empty_ok():
    df = VR.factor_health(_ft(), np.array([-0.001, 0.0, 0.0, 0.01]), np.array([0, 0, 0, 0]))
    assert not df["reverse"].any()
    assert VR.factor_health(pd.DataFrame()).empty and VR.factor_health(None).empty


def test_recent_ic_uses_last_rows_and_skips_nan():
    ic = np.full((80, 2), np.nan)
    ic[:70, 0] = 0.10                     # 早期
    ic[70:75, 0] = [0.01, 0.02, 0.03, 0.02, 0.02]
    ic[:75, 1] = -0.02
    m, t = VR.recent_ic(ic, 5)
    assert abs(m[0] - 0.02) < 1e-9 and m[1] < 0 and np.isfinite(t[0])
    m0, t0 = VR.recent_ic(np.full((3, 2), np.nan))
    assert m0 is None and t0 is None


# ------------------------------------------------------------------ 修正參考規則
def test_diagnostics_rules():
    dx = VR.diagnostics(_inp())
    areas = [d["area"] for d in dx]
    assert dx[0]["level"] == "high" and dx[0]["area"] == "資料檢查" and "價格沒有缺漏" in dx[0]["finding"]
    assert "前瞻紀錄（短線）" in areas and "前瞻紀錄（中線）" not in areas            # 只有超額為負且到期 ≥12 才提示
    one = next(d for d in dx if d["area"] == "近一年表現")
    assert "連去掉台積電都輸" not in one["finding"] and "台積電大漲" in one["finding"]   # 模型 5% ≥ 去台積電 2%
    assert "滾動半年超額" in areas and "影子模型" in areas
    assert any(d["area"] == "因子（中線）" and "甲" in d["finding"] for d in dx)
    assert [d["level"] for d in dx] == sorted([d["level"] for d in dx], key={"high": 0, "mid": 1, "info": 2}.get)


def test_diagnostics_stopped_pipeline_and_quiet_case():
    dx = VR.diagnostics(_inp(vstatus={"research": {"state": "stopped", "last": "2026-10-23", "behind": 31}}))
    assert dx[0]["area"] == "資料管線" and dx[0]["level"] == "high"
    quiet = VR.diagnostics({"vstatus": {"research": {"state": "ok"}}})
    assert len(quiet) == 1 and quiet[0]["area"] == "整體"
    fb = VR.diagnostics({"pick": {"key": "A", "passed": False}})
    assert any(d["area"] == "組合" for d in fb)
    assert not any(d["area"] == "組合" for d in VR.diagnostics({"pick": {"key": "A"}}))   # 沒有 passed 欄位不誤報


# ------------------------------------------------------------------ ZIP 內容
def test_build_zip_contents_html_xlsx_json():
    z = zipfile.ZipFile(io.BytesIO(VR.build(_inp())))
    names = z.namelist()
    for n in ("README_先看這裡.txt", "validation_report.html", "validation_report.xlsx", "validation_summary.json", "data_asof.txt",
              "csv/修正參考.csv", "csv/前瞻摘要.csv", "csv/前瞻明細.csv", "csv/因子健康.csv", "csv/影子模型.csv", "csv/回測摘要.csv"):
        assert n in names, n
    assert all(i.flag_bits & 0x800 for i in z.infolist() if not i.filename.isascii())      # 中文檔名有 UTF-8 旗標
    h = z.read("validation_report.html").decode("utf-8")
    assert h.startswith("<!DOCTYPE html>") and "模型修正參考" in h and "最近 30 份名單" in h and "⚠️" in h and "示範模式" not in h
    js = json.loads(z.read("validation_summary.json"))
    assert js["version"] == "3.36.0" and js["diagnostics"] and js["factors"]["mid"]["unused_strong"] == ["c"]
    assert js["forward_summary"][0]["h"] == "short"
    xl = pd.read_excel(io.BytesIO(z.read("validation_report.xlsx")), sheet_name=None)
    assert {"摘要", "修正參考", "前瞻明細", "因子健康", "影子模型"} <= set(xl)
    assert xl["前瞻明細"]["picks"].iloc[0] == "2330 2317" and "excess" in xl["前瞻明細"]
    assert z.read("csv/修正參考.csv")[:3] == b"\xef\xbb\xbf"                                # Excel 開 CSV 不亂碼


def test_build_survives_empty_inputs_and_marks_demo():
    z = zipfile.ZipFile(io.BytesIO(VR.build({"version": "x", "data_last": "2026-01-01", "synthetic": True})))
    h = z.read("validation_report.html").decode("utf-8")
    assert "示範模式" in h and "前瞻紀錄剛開始累積" in h
    assert "示範模式" in z.read("README_先看這裡.txt").decode("utf-8")
    xl = pd.read_excel(io.BytesIO(z.read("validation_report.xlsx")), sheet_name=None)
    assert "（沒有資料）" in xl["前瞻明細"].to_string()


def test_html_escapes_text():
    h = VR.html_of(_inp(vstatus={"title": "<script>x</script>", "lines": []}), [])
    assert "<script>x" not in h and "&lt;script&gt;" in h


# ------------------------------------------------------------------ App 接線
def test_app_wiring():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "def validation_report_inputs" in src and "def validation_report_zip" in src and "def report_download" in src
    for where in ("validate", "health", "lab"):
        assert f'report_download, "{where}")' in src, where
    assert 'key=f"vr_btn_{where}"' in src and 'key=f"vr_dl_{where}"' in src
    assert "kosto_validation_" in src and "VR.build(validation_report_inputs())" in src


def test_version_and_docs():
    assert '__version__ = "3.36' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "v3.36_notes.md").exists()
