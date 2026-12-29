"""3.52.0 驗效報告（使用者 2026-12-24 匯出的那一份）：誤報改正、落後原因自動拆解、證據表放進 ZIP、上線以來的真實數字重算。"""
import io
import runpy
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kosto import audit as AU, vreport as VR

ROOT = Path(__file__).resolve().parents[1]


# ------------------------------------------------------------------ 0050 平盤不是缺資料
def bundle(bench, tx=None, start="2025-05-01"):
    days = pd.bdate_range(start, periods=len(bench))
    a = {"BENCH": np.asarray(bench, float), "OK": np.ones((len(bench), 40), bool), "R": np.zeros((len(bench), 40))}
    m = {}
    if tx is not None:
        a["Q_TAIEX"], m["q_days"] = np.asarray(tx, float), [str(d.date()) for d in days]
    return NS(days=days, sig_pos=np.arange(0, len(bench), 5), sig_dates=days[::5], a=a, meta=m, tickers=[str(i) for i in range(40)])


def row(b, **k):
    return next(x for x in AU.data_checks(b, today=b.days[-1], **k) if x["item"] == "基準 0050 每天都有報酬")


def test_scattered_flat_days_are_normal_but_a_run_of_three_is_not():
    """報告寫「0050 報酬為 0 的天數 3.3%」，那是一跳 0.05 元造成的平盤。真正要抓的是連續好幾天沒有變動。"""
    r = np.random.default_rng(1).normal(0, .01, 400)
    flat = r.copy()
    flat[::30] = 0.0                                                                           # 3.5%，每一天都分開
    assert (flat == 0).mean() > .03 and row(bundle(flat, start="2022-01-03"))["status"] == "ok"
    gone = r.copy()
    gone[200:203] = 0.0                                                                        # 只有 0.75%，舊規則會放過
    x = row(bundle(gone, start="2022-01-03"))
    assert (gone == 0).mean() < .03 and x["status"] == "warn" and "1 段" in x["detail"]


def test_the_known_split_halt_is_named_not_flagged():
    b = bundle(np.random.default_rng(2).normal(.001, .01, 200))
    k = [i for i, d in enumerate(b.days) if pd.Timestamp("2025-06-11") <= d <= pd.Timestamp("2025-06-17")]
    b.a["BENCH"][k] = 0.0
    x = row(b)
    assert len(k) == 5 and x["status"] == "ok" and "一拆四停止交易" in x["detail"]


def test_flat_0050_while_the_market_moves_is_missing_data():
    r = np.random.default_rng(3).normal(0, .004, 300)
    tx = 20000 * np.cumprod(1 + r)
    b = r.copy()
    for i in (50, 120, 200):
        b[i], tx[i:] = 0.0, tx[i:] * 1.03
    assert row(bundle(b, tx, "2022-01-03"))["status"] == "warn" and "3 天" in row(bundle(b, tx, "2022-01-03"))["detail"]


def test_coverage_only_counts_factors_the_model_really_uses():
    n = 40
    U = np.ones((25, n, 3))
    U[:, :, 2] = 0                                                                             # 沒有權重的因子全缺
    B = NS(factors=["a", "b", "c"], meta={"rules": ["ADV"]}, a={"RANKS": np.tile(np.arange(1, n + 1), (1, 25, 1)), "U": U})
    res = {"horizons": {"mid": {"chosen_pool": {"rule": "ADV", "size": 30}, "latest": {"weights": {"a": .5, "b": -.5, "c": 0.0}}}}}
    assert AU.used_coverage(B, res) == [("中線", "a", 1.0), ("中線", "b", 1.0)] and AU.used_coverage(B, None) == [] == AU.used_coverage(B, {})
    B.a["U"][:, :20, 1] = 0
    assert AU.used_coverage(B, res)[1][2] == pytest.approx(1 / 3, abs=.01)


# ------------------------------------------------------------------ 換股日倒退：已經恢復的不再列「優先處理」
def ev(newest="2026-12-18"):
    return {"type": "regress", "at": "2026-12-22T05:54:59+08:00", "run_signal_date": "2026-12-15", "newest_logged": newest}


def test_a_regress_that_has_recovered_becomes_a_note():
    B = NS(days=pd.DatetimeIndex(["2026-12-23", "2026-12-24"]), sig_dates=pd.DatetimeIndex(["2026-12-18", "2026-12-22"]))
    sc = VR.schedule_info(B, {}, [ev()])
    assert sc["events"][0]["resolved"] is True
    d = next(x for x in VR.diagnostics({"schedule": sc}) if x["area"] == "換股排程")
    assert d["level"] == "info" and "已經恢復" in d["action"]
    B.sig_dates = pd.DatetimeIndex(["2026-12-15"])                                                # 還沒恢復：照舊是最優先
    sc = VR.schedule_info(B, {}, [ev()])
    assert sc["events"][0]["resolved"] is False and next(x for x in VR.diagnostics({"schedule": sc}) if x["area"] == "換股排程")["level"] == "high"


def test_days_without_a_seal_are_reported():
    """12/24 的報告燈號全綠，看不出 12/16、12/17、12/21 沒有正式封存。"""
    d = next(x for x in VR.diagnostics({"loop": {"stale": {"missing": ["2026-12-16", "2026-12-17", "2026-12-21"]}}}) if x["area"] == "正式封存")
    assert d["level"] == "mid" and "12/16、12/17、12/21" in d["finding"] and "不能事後補" in d["action"]
    assert not [x for x in VR.diagnostics({"loop": {"stale": {"missing": []}}}) if x["area"] == "正式封存"]


# ------------------------------------------------------------------ 落後原因、證據表
LAG = pd.DataFrame([{"h": "short", "份數": 31, "一般股與 0050": -.004, "產業": -.001, "選股": .001, "沒買到": 0.0, "成本": -.003, "合計": -.007}])


def test_a_lagging_horizon_says_which_part_lost_the_money():
    fs = pd.DataFrame({"筆數": [34], "已到期": [31], "平均超額": [-.004], "完整可比": [31], "已到期平均超額": [-.004], "已到期勝率": [.45], "到期費後超額（名次權重）": [-.01]}, index=pd.Index(["short"], name="h"))
    d = next(x for x in VR.diagnostics({"fwd_summary": fs, "lagwhy": LAG}) if x["area"] == "前瞻紀錄（短線）")
    assert "影響最大的是「一般股與 0050」（-0.40）" in d["finding"] and "同產業裡挑股票這一塊是 +0.10" in d["finding"]
    assert "先分解落後來源" in next(x for x in VR.diagnostics({"fwd_summary": fs}) if x["area"] == "前瞻紀錄（短線）")["action"]       # 沒有拆解資料就照舊提示


def test_the_zip_carries_the_recomputable_evidence_and_the_new_sheets():
    z = zipfile.ZipFile(io.BytesIO(VR.build({"version": "3.52.0", "data_last": "2026-12-24", "built_at": "x", "lagwhy": LAG, "evidence": {"seal_audit.csv": pd.DataFrame({"a": [1]}), "basis.json": {"k": 1}, "note.txt": "ok"},
                                             "facet_proof": {"h": {"mid": {"pool": "INST2Y100", "facets": {"tech": {"hi": {"mean": .01, "t": 2.1, "n": 300}, "gap": {"mean": .02}}}, "count": [{"k": 3, "mean": .01, "t": 1.0, "n": 50}]}}, "rows": {"mid|tech": {"lo": -.01, "hi": .03, "p": .04, "holm": .9, "ok": False}}}})))
    names = set(z.namelist())
    assert {"evidence/seal_audit.csv", "evidence/basis.json", "evidence/note.txt", "csv/落後原因.csv", "csv/五個面向歷史.csv"} <= names
    assert "三面裡 3 面在前 30%" in z.read("csv/五個面向歷史.csv").decode("utf-8-sig") and "evidence/" in z.read("README_先看這裡.txt").decode("utf-8")
    assert VR.build({"version": "x"})                                                            # 舊的輸入（沒有這些欄）照樣能匯出


# ------------------------------------------------------------------ 使用者的真實名單
def test_real_lists_recomputed_without_the_app_code(capsys):
    """49 份到期名單由逐席報酬重算，和 App 寫的一致；四席延賣是第一次遇到的真實案例。"""
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(ROOT / "verification" / "real_1224.py"), run_name="__main__")
    assert e.value.code == 0
    t = pd.read_csv(ROOT / "docs" / "v3520" / "real" / "review_1224.csv", encoding="utf-8-sig")
    assert (t["一致"] != "否").all() and (t["一致"] == "是").sum() == 7 and t["項目"].str.startswith("延賣").sum() == 4
    capsys.readouterr()
