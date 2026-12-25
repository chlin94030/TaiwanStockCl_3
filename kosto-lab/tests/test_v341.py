"""v3.41：進場方式檢驗的可信度（漲停買不到、名單層級信賴區間、等待天數敏感度、前瞻）＋母池內的因子覆蓋率。"""
import io
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from kosto import entry as EN
from kosto import vreport as VR

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
import test_v339 as T39  # noqa: E402


def test_locked_limit_up_cannot_be_bought():
    A = {"O": np.array([[10.0], [11.0], [11.0], [10.8]]), "H": np.array([[10.0], [11.0], [11.0], [11.0]]),
         "L": np.array([[10.0], [11.0], [10.9], [10.6]]), "C": np.array([[10.0], [11.0], [11.0], [10.8]])}
    assert EN._locked(A, 0, 1)                                       # 最低 11.0 ≥ 10 × 1.095 → 整天鎖漲停
    assert not EN._locked(A, 0, 2) and not EN._locked(A, 0, 3) and not EN._locked(A, 0, 0)
    assert EN._open_buy(A, 0, 1, 3) == (2, 11.0)                     # 鎖漲停那天跳過，隔天開盤買
    assert EN._fill(A, 0, 1, 1, 12.0) is None                        # 鎖漲停那天限價再高也買不到


def test_simulate_marks_locked_and_ci_sens_forward():
    B = T39._bundle(jump=0.0)
    tr = T39._tranches(B)
    sim = EN.simulate(B, tr, "mid", 20)
    assert "locked" in sim.columns
    ci = EN.paired_ci(sim)
    assert set(ci["rule"]) >= {"A", "C", "D", "E"} and (ci["lo"] <= ci["diff"]).all() and (ci["diff"] <= ci["hi"]).all()
    assert ((ci["win_lists"] >= 0) & (ci["win_lists"] <= 1)).all()
    se = EN.sensitivity(B, tr, "mid", 20, waits=(3, 10))
    assert list(se["wait"]) == [3, 10] and (se["fill_C"].iloc[1] >= se["fill_C"].iloc[0])       # 等越久越容易買到
    out = EN.summary(SimpleNamespace(B=B), {"mid": (tr, "X", 100, None, 20)}, with_alts=False)
    d = out["mid"]
    assert isinstance(d["ci"], pd.DataFrame) and isinstance(d["sens"], pd.DataFrame) and d["forward"]["n_lists"] == 0
    assert out["version"] == 3                                           # v3.49.8 沒買到的錢改用做得到的算法


def test_paired_ci_detects_clear_difference():
    rows = []
    for i in range(40):
        for t in ("a", "b"):
            rows += [{"i": i, "ticker": t, "rule": "B", "ret_0050": 0.0}, {"i": i, "ticker": t, "rule": "A", "ret_0050": 0.01 + 0.001 * (i % 3)}]
    ci = EN.paired_ci(pd.DataFrame(rows)).set_index("rule")
    assert ci.loc["A", "lo"] > 0 and ci.loc["A", "win_lists"] == 1.0


def _cov_bundle():
    S, N = 60, 10
    fs = ["f_a", "c_b"]
    U = np.zeros((S, N, 2), np.uint16)
    U[:, :, 0] = 30000                                               # f_a 全有
    U[:, :5, 1] = 30000                                              # c_b 只有前 5 檔（上市）有
    RK = np.zeros((1, S, N), np.int16)
    RK[0, :, :] = np.arange(1, 11)
    return SimpleNamespace(a={"U": U, "RANKS": RK}, factors=fs,
                           meta={"rules": ["MCAP"], "boards": ["TWSE"] * 5 + ["TPEX"] * 5, "coverage": {"f_a": 1.0, "c_b": 0.4},
                                 "factor_zh": ["甲", "乙"]})


def test_pool_coverage_and_diagnostic():
    B = _cov_bundle()
    pc = VR.pool_coverage(B, {"mid": ("MCAP", 8)}, {"mid": {"f_a": 0.3, "c_b": -0.2}})
    r = pc.set_index("factor")
    assert r.loc["f_a", "pool"] == 1.0 and abs(r.loc["c_b", "pool"] - 5 / 8) < 1e-9
    assert r.loc["c_b", "上市"] == 1.0 and r.loc["c_b", "上櫃"] == 0.0 and r.loc["c_b", "中文"] == "乙"
    dx = VR.diagnostics({"coverage": pc})
    assert not any(d["area"].startswith("資料覆蓋率") for d in dx)  # 62.5% ≥ 60%
    pc2 = VR.pool_coverage(B, {"mid": ("MCAP", 10)}, {"mid": {"c_b": -0.2}})
    dx2 = VR.diagnostics({"coverage": pc2})
    assert any(d["area"] == "資料覆蓋率（母池內）" and "上櫃 0%" in d["finding"] for d in dx2)
    dx3 = VR.diagnostics({"coverage": pc, "checks": [{"item": "使用中的因子覆蓋率 ≥ 50%", "status": "warn", "detail": "c_b"}]})
    assert any("不影響目前的名單" in d["action"] for d in dx3)


def test_report_has_entry_and_coverage_sections():
    B = T39._bundle()
    tr = T39._tranches(B)
    ent = EN.summary(SimpleNamespace(B=B), {"mid": (tr, "X", 100, None, 20)}, with_alts=False)
    pc = VR.pool_coverage(_cov_bundle(), {"mid": ("MCAP", 8)}, {"mid": {"f_a": 0.3, "c_b": -0.2}})
    z = zipfile.ZipFile(io.BytesIO(VR.build({"version": "3.41.0", "data_last": "2026-12-10", "entry": {"mid": ent["mid"]}, "coverage": pc})))
    h = z.read("validation_report.html").decode("utf-8")
    assert "9. 進場方式檢驗" in h and "90% 區間" in h and "10. 有權重的因子在模型母池裡的覆蓋率" in h
    xl = pd.read_excel(io.BytesIO(z.read("validation_report.xlsx")), sheet_name=None)
    assert {"進場方式", "進場方式_區間", "因子覆蓋率"} <= set(xl)
    js = json.loads(z.read("validation_summary.json"))
    assert js["entry"]["mid"]["table"] and js["coverage_in_pool"]


def test_wiring_v341():
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert 'put("coverage", coverage)' in src and 'put("entry", lambda:' in src and "VR.pool_coverage(B, pools, wts)" in src
    assert "名單較好比例" in src and "等拉回的天數（只報告）" in src and "開盤就鎖漲停買不到的比例" in src
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
    assert (ROOT / "docs" / "v3.41_notes.md").exists()
