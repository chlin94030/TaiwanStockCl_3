# 改了哪些舊測試，為什麼

原則：舊測試完整保留，新測試另列（`tests/test_v3550_*.py`、`verification/apptest_3550.py`）。一項都沒有刪，也沒有用過濾警告取代修正。

| 測試 | 原本檢查 | 現在檢查 | 為什麼 |
|---|---|---|---|
| `test_v344`、`test_v3492`～`3496`、`test_release347`、`test_v3510_ui` | 版本 3.54.0 | 版本 3.55.0 | 版本號 |
| `test_v3498_catalog`、`test_v3510_govern` | 讀 `docs/v3540/` 的因子總表 | 讀 `docs/v3550/` 重新算過的同一份表；檢查內容一字未動 | 每版都重算 |
| `test_v3500_design`、`test_decision_round2`、`ui_width.py`、`upgrade_drill.py` | 22 頁 | 24 頁 | 多了「歷史驗效」「自動驗效」；`ui_width.py` 另外檢查輸入框字級 |
| `test_v3540_ledger` | 獨立慢帳用舊的成交規則 | 慢帳照新規則重寫（零股價差、賣出量上限、付得起才買），仍是另一份獨立實作 | 帳本改了，核對它的那一份也要照新規則 |
| `test_v3540_daily::test_registry…`、`::test_old_registry_rows…` | 登錄表最後 12 筆是 3.54.0 的 | 那 12 筆原樣還在，後面只多 6 筆 | 新登錄三條線與三筆說明 |
| `test_v3540_daily::test_full_rerun…` | 20 個交易日才重跑 | 5 個交易日重跑；另外檢查提案仍是 20 日 | RC21 要求兩道閘門分開 |
| `test_v3540_daily`（提案、熔斷） | 通過就寫 `PROPOSE` | 超過 5 個百分點要寫 `NEW_MODEL_REQUIRED`；熔斷用 100 期資料 | 5 個百分點改由程式判斷；窗口依期間調整 |
| `test_v3540_arena::test_every_new_signal…` | 五個財報因子可以整欄沒有值 | 七個；多了兩個季報意外 | 這兩個只在公布後 20 個交易日內有值 |
| `test_v3540_arena::test_no_trade_zone…` | 有門檻的換手 < 0.50 倍 | < 0.55 倍（實際 0.51） | 賣出有量的上限以後，沒有門檻的那一邊也換得比較慢 |
| `apptest_3540.py` | 9 條線 | 12 條線 | 新增三條登錄線 |
