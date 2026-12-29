# 改了哪些舊測試，為什麼

原則：舊測試完整保留，新測試另列（`tests/test_v3540_*.py`、`verification/apptest_3540.py`）。一項都沒有刪。
只有三種情況會動到舊測試：版本號、因子總表換到新的資料夾、頁數多一頁。和模型、帳、封存、資料有關的檢查內容沒有動。

| 測試 | 原本檢查 | 現在檢查 | 為什麼 |
|---|---|---|---|
| `test_v3492`～`3496`、`test_release347`、`test_v344`、`test_v3510_ui` | 版本 3.53.0 | 版本 3.54.0 | 版本號 |
| `test_v3498_catalog`、`test_v3510_govern` | 讀 `docs/v3530/` 的因子總表 | 讀 `docs/v3540/` 重新算過的同一份表；檢查內容一字未動 | 每版都重算 |
| `test_v3500_design`、`test_decision_round2::test_route_inventory` | 21 頁 | 22 頁 | 多了「重新競爭」 |
| `ui_width.py`、`upgrade_drill.py` 的頁面清單 | 21 頁 | 22 頁 | 同上，檢查更多 |

`tests/test_v344.py` 會檢查研究項目清單的最後一項是 `screens`：改的是程式（把 `rc20` 排在它前面），不是測試。
