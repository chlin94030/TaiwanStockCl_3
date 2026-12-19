"""v3.34.1：12/08 22:27 線上 ValueError（NaT 不能格式化）回歸測試。"""
import pandas as pd
from kosto import freshness as F


def test_tpe_nat_is_none():
    assert F._tpe(None) is None and F._tpe("") is None and F._tpe(float("nan")) is None
    assert F._tpe("2026-12-08T13:00:00Z").hour == 21


def test_status_evening_without_run_time():
    now = pd.Timestamp("2026-12-08 22:27", tz="Asia/Taipei")
    for run in (None, {}, {"status": "completed", "conclusion": "success", "created": None},
                {"status": "completed", "conclusion": "cancelled", "created": ""}):
        lvl, txt, _ = F.status(now, pd.Timestamp("2026-12-07"), run, [run] if run else None)
        assert lvl in ("red", "amber") and "NaT" not in txt


def test_app_guard_present():
    from pathlib import Path
    src = Path("app.py").read_text(encoding="utf-8")
    assert "def _data_status()" in src and "更新狀態暫時無法判斷" in src
