# KOSTO 3.49.4 驗收（即時報價來源重整）

- **基準**：3.49.3（commit `8ca1233`）
- **分支**：`next/3.49.4`
- **規格與同儕問題**：[`docs/v3.49.4_protocol.md`](../v3.49.4_protocol.md)

**一句話**：證交所擋住即時報價時，不再拿 48 分鐘前的快取當現價。現在依序改用富果、Yahoo 奇摩、Yahoo 分時中最新的一筆，並標明來源與秒數；也修正了舊價蓋掉分時現價的錯誤。證交所限流不放寬，模型不變。

開發環境連不到證交所、Yahoo、富果，以下全部是模擬驗證。實機行為請用「系統狀態 → 即時報價來源」量測（協定第 8 節）。

## 測試

| 項目 | 結果 |
| --- | --- |
| `python -W error -m pytest -W error -q tests verification` | 682 項全部通過（[`pytest.txt`](pytest.txt)） |
| 新測試 `tests/test_v3494.py` | 14 項：錯誤分類（403／HTML 擋頁／逾時／格式）、證交所擋頁分類、Yahoo 奇摩寬鬆解析與 fail-closed、Yahoo 分時用來源時間、來源限流退避與延遲、`make_feeds` 順序與金鑰、**事件重演**（有新鮮備援／只有延遲分時）、1 檔探測、證交所新鮮與盤後不打備援、`merge_live` 不讓舊價蓋新價、`best_quote` 選較新來源、接線、版本 |
| 舊測試 | 全部保留；改了四處版本號（3.49.3 → 3.49.4）。3.29 的 QuoteHub 測試（限流、退避 20→40、頁首文字）不改照過 |
| 行動版 `node scripts/tests.mjs` | 36 項通過（未改） |
| 跨端比對 | 24／18／12 組一致 |
| `verification/apptest_348.py`～`apptest_3493.py` | PASS |
| `verification/apptest_3494.py` | PASS：系統狀態「即時報價來源」表列出證交所、Yahoo 奇摩、Yahoo 分時；首頁沒有例外 |

## 上線

同 3.49（[`docs/v349/上線方式.md`](../v349/上線方式.md)）。從 3.49.1 更新用 `kosto_update_v3.49.4_from_v3.49.1.zip`（含 3.49.2、3.49.3）。

* 建議在 Streamlit 的 Secrets 加 `FUGLE_API_KEY = "你的富果金鑰"`：授權的即時行情，不受證交所擋 IP 影響。
* 可選：`KOSTO_FEEDS = "fugle,yahoo_tw,yahoo"`（預設）用來調整或關閉來源。
* workflow 不用改。

本文件為模型研究討論，不是投資建議。
