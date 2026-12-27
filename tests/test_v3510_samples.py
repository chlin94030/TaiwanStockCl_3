"""v3.51.0：README 給使用者下載的示範 CSV，自己的匯入檢查一定要收。

7/10、10/23 兩個颱風假是後來才加進行事曆的，示範檔裡還留著那兩天，桌面版與離線版都會回「包含休市日」。
離線版的瀏覽器驗收早就會失敗，但那支要裝 Playwright 才能跑，沒有排進一般測試，所以一直沒人發現。"""
from pathlib import Path

import pandas as pd
import pytest

from kosto import daily_data as D

ROOT = Path(__file__).resolve().parents[1]
FILES = [("TW", "DEMO_TW.csv"), ("TW_ETF", "DEMO_TW_ETF.csv")]


@pytest.mark.parametrize("scope,name", FILES)
def test_the_sample_files_pass_our_own_import_rules(scope, name):
    f = ROOT / "docs" / "daily" / name
    x = D.csv_feed(f, scope)                                              # 不宣告 demo：和使用者自己上傳走同一條路
    assert x.demo and int(x.raw.notna().sum().min()) >= 121               # 檔案自己標示是合成；每檔至少 121 個收盤日


@pytest.mark.parametrize("scope,name", FILES)
def test_a_closed_day_is_still_refused(scope, name, tmp_path):
    v = pd.read_csv(ROOT / "docs" / "daily" / name, dtype=str)
    bad = pd.concat([v, v.tail(1).assign(date="2026-10-23")])             # 颱風停市那天
    bad.to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(ValueError, match="休市日"):
        D.csv_feed(tmp_path / "x.csv", scope)
