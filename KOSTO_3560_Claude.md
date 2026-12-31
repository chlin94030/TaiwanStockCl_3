# KOSTO 3.56.0 開發交接（給下一位 AI 或開發者）

基準 3.55.0；分支 `next/3.56.0`。先看 [`docs/v3.56.0_notes.md`](docs/v3.56.0_notes.md)，再看 [`KOSTO_3550_Claude.md`](KOSTO_3550_Claude.md)。模型、權重、登錄線都沒有動。

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `scripts/fresh_check.py` | 守候：`wait()` 在每日流程的 init 裡守到公布；`handoff()` 做完請 GitHub 開下一輪；`tally()` 記同一樣東西連續幾輪沒補到 | 只能用標準函式庫（init 沒裝套件）。只在公開 repo 守。流程檔的 init 不可以加 `timeout-minutes` |
| `kosto/freshness.py` | `final_day()`（隔天 00:30 才要求今天的）、`stage()`（fresh／wait／late）、`steps()`（四個點） | `expected_data_day()` 仍是 18:00，只給燈號用；擋不擋排名一律看 `final_day()` |
| `kosto/remote.py asset_mark()` | 用下載轉址判斷是哪一份，不占 API 額度 | 資料包與結果檔兩個都要看 |
| `kosto/lens.py` | 名單一檔一列、總分環、四根柱、分數與風險圖、共同點、頁首三格、歷史對照圖 | 手機與桌面同一份 HTML，用 container query 換排法；圖要給窄版另一張 |
| `kosto/facets.py points()` | `s100`＝50＋模型分數×100 | 每一檔用同一把尺，不可以照缺幾項放大，名次會變 |

`app.py`：`data_wait()`＝整理中；`paused()` 在整理中與落後都是真（價位一律收起來），兩者的說明文字由 `pause_word()` 分開。`paused()` 判斷失敗時當作暫停。

還沒確認的：使用者 GitHub 上實際的執行紀錄。更新後第一個交易日先看 Actions，每日流程應該是一天四輪左右，每輪的 init 會寫在等什麼。
