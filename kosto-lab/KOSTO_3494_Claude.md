# KOSTO 3.49.4 開發交接（給下一位 AI 或開發者）

基準 3.49.3（`8ca1233`）；分支 `next/3.49.4`。先讀 [`docs/v3.49.4_protocol.md`](docs/v3.49.4_protocol.md)（事件、根因、設計、未驗證項目、同儕問題），
結構與規矩沿用 [`KOSTO_3493_Claude.md`](KOSTO_3493_Claude.md)。

## 這版改了哪裡

| 部分 | 檔案 | 注意 |
|---|---|---|
| 備援來源 | `kosto/feeds.py`：`Feed`（限流、退避、健康、延遲）、`yahoo_tw_quotes`（實驗性）、`yahoo_chart_quotes`、`make_feeds` | 新來源一律回傳 `ticker/price/time/date`，成交時間型另帶 `qts`；**沒有時間戳就丟掉** |
| 選擇規則 | `kosto/quotehub.py`：`alts`、`alt_tick`、`_cands`、`get`（取有效年齡最小）、`best_age`、1 檔探測 | 證交所常數 `MAX_REQ/WINDOW/BACKOFF/BATCH` 有舊測試鎖住，不要放寬 |
| 錯誤分類 | `feeds.FeedError/classify/check_response`、`quotes.Quotes.get_batch` | 空回應仍是 `RuntimeError` 子類（舊測試） |
| 顯示 | `intraday.merge_live`（舊價不蓋新價）、`intraday._drop_stale`（best_quote 前） | 只有帶 `age` 的 QuoteHub 列才會被比較 |
| App | `quote_hub()` 接 `make_feeds(FUGLE_KEY, KOSTO_FEEDS)`；`live_quotes` 說明；`feeds_section`（系統狀態） | 已移除頁面自行呼叫富果的 `fugle_live` |

## 驗收

同 3.49.3，另加 `tests/test_v3494.py`。各來源的實機行為要在部署環境用「系統狀態 → 即時報價來源」量測（規格見協定第 8 節）。

## 待做

1. 依實機量測決定 Yahoo 奇摩是否留在預設（`KOSTO_FEEDS`），以及證交所每請求檔數是否從 80 降到 50（同儕問題 Q6）。
2. 若證交所在 Community Cloud 常態被擋：評估由使用者電腦提供報價，或改用授權行情。
3. 3.49.3 的待做照舊。
