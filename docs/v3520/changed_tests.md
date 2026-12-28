# 改了哪些舊測試，為什麼

原則：舊測試完整保留，新測試另列（`tests/test_v3520_*.py`、`verification/apptest_3520.py`）。
只有三種情況會動到舊測試：版本號、因子總表換到新的資料夾，以及使用者這次明確要求拿掉的東西（照片、插圖、粗黑線、「靠／反證」）。和模型、帳、封存、資料有關的檢查一條都沒有改。

## 單元測試（13 個檔、24 行；一項都沒有刪）

| 測試 | 原本檢查 | 現在檢查 | 為什麼 |
|---|---|---|---|
| `test_v3493::test_magazine_layer_in_both_modes` | 段落上方是 2px 墨色粗線、墨色 `#16171b` | 1px 細線、墨色 `#101828` | 「不夠精緻」：粗黑線全部改細 |
| `test_v3493::test_streamlit_theme_is_light_magazine` | 主色 `#2743d3` | 主色 `#254aa5` | 強調色改深藍 |
| `test_v3499_design::test_every_page_has_an_opener_with_its_own_scene` | 每頁頁首有一張插圖 | 每頁頁首**沒有**插圖，頁名、一句話照舊 | 「插圖太大張」 |
| `test_v3500_photo::test_the_cover_industry_…` | 首頁封面用最占資金的產業照片 | 首頁不用照片；最集中的產業用一句話寫 | 同上。算「最占資金產業」的函式照舊測 |
| `test_v3500_photo::test_without_the_photo_folder_…` | 照片沒上傳時退回插圖 | 首頁與頁首本來就不用照片 | 同上 |
| `test_v3510_cap::test_matrix_and_plate_show_the_same_numbers` | 圖上有兩隻狗、寫「六道門」 | 沒有插圖、寫「六道關卡」；18 格與 5% 照舊 | 同上 |
| `test_v3500_photo` 的首頁封面版型一行 | 封面的字不壓在地形圖上 | 首頁與頁首不出現任何照片 | 同上 |
| `test_v3498_catalog`、`test_v3510_govern`（6 行） | 讀 `docs/v3510/` 的因子總表與元件表 | 讀 `docs/v3520/` 重新算過的同一份表；檢查內容一字未動 | 每版都重算因子總表 |
| `test_v3493`、`test_v3510_ui`、`test_release347`、`test_v344`、`test_v3492`、`test_v3494`、`test_v3495`、`test_v3496` | 版本 3.51.0 | 版本 3.52.0 | 版本號 |

## 冒煙測試

| 檔案 | 改了什麼 |
|---|---|
| `apptest_3500.py` | 查照片的 9 處改查同一個位置的新元件（一句結論、四格、名單總表、族群層），並加上「一張照片都沒有」。過期不給動作、KX、停用規則、0% 不給配置、全站動作用語：原文未動 |
| `apptest_3510.py` | 四格改讀頁首的四個數字；柵欄照片改讀六道關卡條（文字停在第幾關、實心幾格要一致，首頁和模型驗證要停在同一關）；「前三檔的反證」改成**每一檔**都要有四個面向、要注意的事、資料日、權重、成本、最差的一次、什麼情況算看錯。資金配置、ETF 兩張榜、行事曆：原文未動 |
| `apptest_3499.py` | 封面、蛋盒、前兩名的研究短評改查一句結論、四格、**每一檔**的理由；過期時今日選股的標題改成「MM/DD 的中線名單（回顧）」；個股頁由研究短評改查面向表。其餘檢查原文未動 |
| `browser_347.py` | 手機「加分最多／扣分最多」一行改查面向表 |

## 工具

`rollback.py` 的版本字樣改成自動讀；`factor_table.py`、`factor_dictionary.py`、`factor_refs.py`、`reproduce.py` 的輸出改到 `docs/v3520/`，`reproduce.py` 多兩步（真實名單重算、3.52.0 新測試）。
`tests/fixtures/fresh_check_3510.py` 是 3.51.0 的原檔，用來讓「漏封存」那條測試在舊版確實會失敗。

## 沒有刪的舊元件

`kosto/photo.py`、`kosto/road.py`、`briefs.cards/tug`、`plates.cover`、`static/art`、`static/road` 都還在，舊測試照跑，App 不再使用。退回 3.51.0 不需要重傳照片。
