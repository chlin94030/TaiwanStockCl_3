# KOSTO 3.49.5 驗收（依 RC12 同儕審查修正）

- **基準**：3.49.4（commit `43d8357`）
- **分支**：`next/3.49.5`
- **逐項回應**：[`docs/v3.49.5_protocol.md`](../v3.49.5_protocol.md)

**一句話**：本版把名單到損益的帳接上（事件式交易與費稅帳、重播工具），RC12 的個案、批次成本與帳戶上限逐位重算一致。盤中報價改為四個時刻共用一個判斷，並把故障量成每日指標。B0 與名單不變。

開發環境連不到證交所、Yahoo、富果與券商；以下都是單元測試、合成資料或 RC12 公開數字的驗證。真實資料的缺口見協定第 13 節。

## 測試

| 項目 | 結果 |
| --- | --- |
| `python -W error -m pytest -W error -q tests verification` | 704 項全部通過（[`pytest.txt`](pytest.txt)） |
| 新測試 `tests/test_v3495.py` | 22 項（清單見協定第 12 節） |
| 舊測試 | 全部保留。版本號 5 處（3.49.4 → 3.49.5）。另有 4 個 3.49.4 斷言依 RC12 裁決修訂：3 個單元測試、1 個冒煙測試（協定第 9 節） |
| 共用判斷向量 | [`verdict_vectors.json`](verdict_vectors.json)：10 例，由測試核對 |
| 行動版 `node scripts/tests.mjs` | 36 項通過（未改；行動版只用完整日線、沒有盤中報價） |
| 跨端比對 | 24／18／12 組一致 |
| `verification/apptest_348.py`～`apptest_3494.py` | PASS |
| `verification/apptest_3495.py` | PASS：系統狀態「即時報價來源」（Yahoo 預設不列）與「報價品質」四指標；模型驗證「前瞻樣本對帳與模型結構」（7.23 檔、41.20%）；今日選股四色說明 |

## 上線

同 3.49（[`docs/v349/上線方式.md`](../v349/上線方式.md)）。從 3.49.1 更新用 `kosto_update_v3.49.5_from_v3.49.1.zip`（含 3.49.2～3.49.4）。

* 建議在 Streamlit Secrets 設定 `FUGLE_API_KEY`。
* 想用 Yahoo 備援，須自行確認使用條款後設定 `KOSTO_FEEDS = "fugle,yahoo_tw,yahoo"`。
* workflow 不用改。

本文件為模型研究討論，不是投資建議。
