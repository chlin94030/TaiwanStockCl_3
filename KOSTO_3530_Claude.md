# KOSTO 3.53.0 開發交接（給下一位 AI 或開發者）

基準 3.52.0（封存不要動）；分支 `next/3.53.0`。先讀 [`docs/v3.53.0_protocol.md`](docs/v3.53.0_protocol.md)，再看 [`KOSTO_3520_Claude.md`](KOSTO_3520_Claude.md)「容易踩到的地方」、[`KOSTO_3510_Claude.md`](KOSTO_3510_Claude.md)「名稱約定」與 [`KOSTO_3500_Claude.md`](KOSTO_3500_Claude.md)「不能動的事」，三節都仍然有效；只有「推薦」那一條被這一版取代（全站不准出現）。

## 一句話

B0 逐位元凍結。這一版把「為什麼」講準（先貢獻、後位置），把「能不能信」變成可以重算的檔案，把封存交給第三方記時間，放行規則只收緊。

## 新增的模組

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `kosto/weightbridge.py` | 每個係數由哪一層給；匯入格式檢查 `read()` | 四個欄位缺一個就拒收。5 日健康表不是正式短線 |
| `kosto/evidence4.py` | 重估頻率 A～D、逐項與整族移除、選池×打分、組合方法、產業分錯 | 參數寫死在協定第 4 節。C11 直接呼叫 `watch.variant("W2")`，不要自己再寫一份 |
| `kosto/receipts.py` | 外部收件時間、應封清單 | `upload_once` 永遠不准加覆蓋或刪除。`pack()` 的位元組順序不能改，改了舊的收件檔全部對不上 |
| `kosto/bridges.py`、`kosto/dossier.py` | 三個 0050、日曆、沒買到、729 種狀態、紙上委託、逐席帳、血緣 | 算不出來時整張寫「錯誤」並在日誌警告，不讓報告失敗 |
| `kosto/mint.py`、`kosto/mintcss.py` | 線刻、封存章、產業小印、面向圖示；「票面」樣式 | 新樣式寫在 `mintcss.py`；`.kq-*` 只有最外層是卡片，用 `:not(.kq-panel *)` 排除內層 |
| `verification/family_size.py`、`facet_calibration.py` | 三個期間合計誤放率、檢定方法校準 | 改門檻一定要重跑 |
| `verification/real_rc18.py`、`rc18_pack.py` | 真實數字對清；RC18 指定檔案的示範版 | 下一份報告照格式再加一支，不要覆寫 |

## 容易踩到的地方

- **貢獻和位置是兩件事。** 貢獻加總＝模型分數；位置用的指標比模型多。畫面一定先寫貢獻。
- 「哪幾面在前 30%」只列有係數的面向，名單、個股、比較都用 `app.main_facets()`，不要各算各的。
- 面向顏色（`--k*`）通過色盲檢查，任兩色 ΔE ≥ 13。要換色先跑檢查。文字不要用面向色。
- 封存章的雜湊優先用 `picks_log` 裡存的那一個；畫面名單和封存不同時不能寫「正式封存」。
- `capgate.total()` 才是三個期間合計，不要自己相加。核准只認 10%、25%、40%，其他算 5%。
- 每日研究要跑過完整的 `python cli.py demo` 才算驗過：這一版有兩個錯（少 import、影子線 0 天時 None 相減）只有全流程抓得到。
- 我們手上沒有使用者的資料包；A～D、四格、逐面歷史的真實結果只能由使用者的每日研究產生。文件裡不要先寫。

## 發版順序

和 3.52.0 相同，多跑 `verification/apptest_3530.py`、`verification/real_rc18.py`、`verification/rc18_pack.py`。`scripts/make_release.py v3.49.3` 一定最後做。

## 接下來最值得做的

1. 12/30 之後的第一份報告：`seal_manifest.csv` 那一天是「正式」、外部證明「成立」；`schedule_replay.csv` 的 B 和 D 差多少。
2. 「選股」那一塊、選池×打分四格的真實結果，決定下一條要登錄的影子線（最多一條）。
3. 三位非作者的 30 題（`docs/v3530/device_test.md`）；五天報價稽核；另一台電腦還原。
