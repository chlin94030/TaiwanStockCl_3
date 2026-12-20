# KOSTO 3.49.3 驗收（明亮雜誌風＋審查意見錯誤修正）

- **基準**：3.49.2（commit `5c13639`）
- **分支**：`next/3.49.3`
- **規格**：[`docs/v3.49.3_protocol.md`](../v3.49.3_protocol.md)（設計語言、修正對照、這版不做的項目）

**一句話**：電腦版換成明亮雜誌風，燈號與漲跌色分開，刊頭標出正式封存或收盤試算；另修 4 項審查意見與自查發現的錯誤。模型、名單、分數、帳本、行動版都不變。

## 畫面（示範資料，1440 寬）

| 畫面 | 檔案 |
| --- | --- |
| 首頁前後對照（左 3.49.2 深色、右 3.49.3） | [`shots/before_after_home.jpg`](shots/before_after_home.jpg) |
| 首頁 | [`shots/after_home.jpg`](shots/after_home.jpg) |
| 今日選股 | [`shots/after_picks.jpg`](shots/after_picks.jpg) |
| 綜合評分排名 | [`shots/after_score.jpg`](shots/after_score.jpg) |

示範資料停在 2026-10-23，所以「資料落後」「研究停了」是正常的。

## 這版做了什麼

| 項目 | 檔案 | 說明 |
| --- | --- | --- |
| 雜誌風版面層 | `kosto/ui.py` | 紙感底、襯線大標＋墨線欄目、報紙式刊頭、方正髮絲框卡片、引言式結論、編輯式表格、底線分頁、紙色圖表框；深淺色同一套規則 |
| 主題 | `.streamlit/config.toml`、`streamlit_config_COPY.txt` | 預設明亮（`base = "light"`、主色墨藍） |
| 圖表 | `kosto/charts.py` | 淺色紙底；系列色不用紅綠；標題襯線字 |
| 燈號 | `kosto/ui.py`、`kosto/loop_page.py`、`app.py` | 藍／琥珀／紫紅／灰；實績閉環燈名改為正常／留意／警示／未開始 |
| 時點來源徽章 | `app.py`（`seal_badge`） | 正式封存 mm/dd，或收盤試算・不進驗效 |
| 資料日 | `app.py` | 其餘 5 處換股日當資料日的標示改用資料日 |
| 成本口徑 | `config/default.yaml`、`kosto/vreport.py` | 寫明個股 0.671%、0050 約 0.371% 的差異 |

## 測試

| 項目 | 結果 |
| --- | --- |
| `python -W error -m pytest -W error -q tests verification` | 668 項全部通過（[`pytest.txt`](pytest.txt)） |
| 新測試 `tests/test_v3493.py` | 7 項：雜誌層在兩種模式都存在且在最後、深淺同結構、燈號不用漲跌色、主題設定、圖表色盤、時點徽章三種情況、換股日標示、成本註記與程式一致、版本 |
| 舊測試 | 全部保留；改了三處版本號（3.49.2 → 3.49.3） |
| 過程中抓到的回歸 | 驗證腳本會單獨執行 `dash_kpis`，第一版用到全域 `DARK` 而出錯；改成 CSS 變數後通過（儀表的 SVG 改用 `style` 上色才吃得到變數） |
| 行動版 `node scripts/tests.mjs` | 36 項通過（未改） |
| 跨端比對 | 24／18／12 組一致 |
| `verification/apptest_348.py`～`apptest_3492.py` | PASS |
| `verification/apptest_3493.py` | PASS：首頁帶雜誌層與刊頭、研究室全部分頁沒有例外、實績閉環顯示「未開始」 |

## 上線

同 3.49（[`docs/v349/上線方式.md`](../v349/上線方式.md)）。從 3.49.1 更新用 `kosto_update_v3.49.3_from_v3.49.1.zip`（含 3.49.2）；已裝 3.49.2 用 `kosto_update_v3.49.3_from_v3.49.2.zip`。Streamlit Cloud 會讀 repo 裡的 `.streamlit/config.toml`，更新後自動變成明亮版；不需要新的金鑰、workflow 不用改。

本文件為模型研究討論，不是投資建議。
