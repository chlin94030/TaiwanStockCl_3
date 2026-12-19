# KOSTO 3.48 開發交接（給下一位 AI 或開發者）

基準 3.47.0；分支 `next/3.48`。先讀 [`docs/v348/模型評析.md`](docs/v348/模型評析.md)、[`docs/v3.48_protocol.md`](docs/v3.48_protocol.md)、[`docs/v348/README.md`](docs/v348/README.md)。

## 結構

| 部分 | 檔案 | 注意 |
|---|---|---|
| 綜合分（v3.44，不改） | `kosto/composite.py` | 3.48 只加 `LAST`（同一程序內的計分記憶）與 `bundle_key`；輸出與舊測試不變 |
| 綜合分決策層 | `kosto/compdecide.py` | 策略識別碼 `comp-decide-348`；`run` → `res["decide"]`；`log_decisions` 只收每天第一次；`settle_log` 用同一套執行規則 |
| 每日決策（ChatGPT 3.45） | `kosto/daily_model.py`、`daily_data.py`、`decision.py`、`daybook.py`、`desk.py` | 計分、門檻、帳本 `daily-345.r1` 不變；rows 多了 `detail`、`confirm`，輸出多了 `wind` |
| 個股現行細節 | `kosto/details.py` ↔ `mobile/src/engine.js` 的 `detailsV1`／`confirmV1`／`poolWind` | 兩端逐行對應；Python 不用 `sum()`（3.12 改成補償加總），用 `_sum` 依序加 |
| 手機 | `mobile/src/*`；`node scripts/compose.mjs ../KOSTO_348_Offline.html` | 本機鍵前綴仍是 `kosto347:`；帳本 `mobile-346` 不變 |
| 桌面導覽 | `app.py` | 預設 KOSTO 導覽（21 頁，`verification/test_decision_round2.py` 要求不新增頁）；每日決策在 `page_picks` 頁內切換；`KOSTO_DESK_ONLY=1` 單獨開 |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
python verification/apptest_348.py
```

## 規矩

* 不改正式模型；綜合分要取代它走影子模型 W15／W16 前瞻 120 個交易日。
* 改決策層規則＝新識別碼、新前瞻；不能回頭改 `docs/v3.48_protocol.md`。
* 細節只顯示、不進分數；要讓細節進模型，先預先登錄、在真實資料驗證。
* `st.html` 會濾掉 SVG：含 SVG 的卡片用 `st.markdown(..., unsafe_allow_html=True)`（`desk.rich`）。

## 待做

* 真實資料：每日研究跑出 `res["decide"]` 後檢查三個期間的門檻、盲測、G1 是否採用。
* 手機實機：深淺色、主畫面圖示、VoiceOver。
* P1-01～P1-05、P2-02（3.47 交接留下的）仍未做。
