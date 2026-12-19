# KOSTO Lab 3.47.0　發行驗收（分支 next/verified-daily）

2026-12-16 ｜ 基準：`KOSTO_Lab_v3.46.0_Complete.zip`（SHA-256 `ee93fed6117e8f0cbc5a2cf57b5d817fa5627ffc8c858283030bbc5f4bf29a57`）
依 `KOSTO_346_Claude.md` 第 8 節，從 P0-01 開始依序做。每個工項先寫能重現問題的測試，再改程式，最後兩端重跑。

**一句話：** 3.47 可以在手機與電腦上做「收盤後的研究排名、最多三檔或空手、封存與結算、持股重疊試算」，
計算與資料時點的檢查比 3.46 更嚴；**策略本身仍待實證**——沒有任何一組市場、分類、期間累積到 12 組不重疊的前瞻樣本。

**最重要的三項風險**
1. **仍待實證**：所有權重、門檻、成本都是研究假設；歷史重播只是同一份資料的時間切分，不能代替前瞻；最快也要 60～1,440 個交易日才可能有結論。
2. **資料來源未現場驗證**：登入後的 Yahoo 日線供應、限流與延遲、拆股配息調整，只在受控回應裡測過；真實可用率要在授權環境跑 `verification/live_probe.py`。
3. **手機本機紀錄不是稽核證據**：瀏覽器資料可被清除或修改，沒有跨裝置同步；請定期用「加密備份」，而且備份匯回的紀錄一律不計成績。

---

## 一、P0-01 乾淨重建（基準重現）

| 檢查 | 結果 | 證據 |
|---|---|---|
| `SHA256SUMS.txt` 328 項 | 全部相符，沒有多出或缺少的檔案 | `sha256sum -c`（本頁第五節指令） |
| 行動版重建 | `node scripts/compose.mjs` 產出的離線檔與附檔 **逐位元相同**；`worker/index.js` 雜湊相同 | `d4aa732e…`（3.46 離線檔） |
| 行動版測試 | 19 項通過（Node 22.23.5；3.46 用 24.24.0） | `mobile/scripts/tests.mjs` |
| 跨端 24 組 | 全部相符，輸出與 `docs/v346/comparison.txt` 相同 | `verification/compare_mobile.py` |
| 離線瀏覽器 | 5 種寬度通過 | `verification/browser_offline.py` |
| **Python 嚴格測試（乾淨環境）** | **535 通過、2 失敗、17 錯誤**（3.46 宣稱 554 通過） | 見下方 |

**找到的問題：** `requirements-test.txt` 沒有 scipy，但 `composite.py`、`etfscore.py`、`us/composite.py` 的
`Series.corr(method="spearman")` 需要 scipy。3.46 的 554 通過是在「剛好裝了 scipy」的環境跑出來的。
**這也表示正式的 GitHub Actions（requirements-pipeline.txt 也沒有 scipy）每天的「綜合分」其實都失敗、被略過。**

**修法：** 新增 `kosto/stats.py` 的 `rank_corr()`（Spearman＝名次的 Pearson，同分取平均名次），三處改用它；
與 pandas＋scipy 的結果在 2,000 組含缺值、同分、常數的隨機案例完全一致。沒有新增依賴。
重現測試：`tests/test_release347.py::test_p0_01_*`（在沒有 scipy 的環境先失敗、修正後通過）。

## 二、工項表

| 編號 | 修改檔案 | 使用者看得到的改變 | 測試 | 結果 | 待現場確認 |
|---|---|---|---|---|---|
| P0-01 | `kosto/stats.py`（新）、`composite.py`、`etfscore.py`、`us/composite.py` | 綜合分在沒有 scipy 的環境（含 GitHub Actions）能正常算出 | `test_p0_01_*`（4 項） | 通過 | 下一次 GitHub Actions 日結是否產出 `composite` |
| P0-02 | `mobile/src/engine.js`（`acceptBars`、`assemble`）、`service.js`、`ui.js`；`verification/live_probe.py`（新） | 更新失敗會寫出每檔原因（限流、逾時、商品或幣別不符、未到最新收盤、歷史不足、末日無成交）；任一檔失敗整批不替換；設定頁顯示來源、抓取時間、應到收盤、批次 | JS：`P0-02 *`（5 項）；Py：`test_p0_02_*`（7 項） | 通過 | **全部**：需在授權環境執行 `live_probe.py`，附去識別報告 |
| P0-03 | `kosto/pit.py`（新）、`daily_data.py`、`daily_model.py`、`sessions.py`、`config/daily/closures.json`（新）、`mobile/src/engine.js`、`constants.js`、`desk.py`、`daily.py` | CSV 可用逐欄 `<欄位>_available_at`（含時區），收盤後才公布的資料自動延到下一次訊號；只有單一 `known_at` 的多因子檔可以看排名但**不進前瞻**；原生台股資料包的法人、本益比、淨值比延後一日（新規則 `native-lag1`）；臨時休市（颱風）可設定；記錄原始檔 SHA-256 | Py：`test_p0_03_*`（8 項）；JS：`P0-03 *`（4 項）；跨端 `pit` 情境 | 通過 | 真實資料的公布時程（法人、本益比、月營收、財報修訂）需要逐欄來源證明 |
| P0-04 | `mobile/src/service.js`（`/api/whoami`）、`engine.js`、`ui.js` | 本機資料依登入帳號分開（伺服器算出的假名，不回傳帳號本身）；切換帳號看不到前一個帳號的持股與紀錄；「清除」會刪掉所有帳號空間與 3.46 舊資料 | JS：`P0-04 *`（2 項）；瀏覽器：A／B 帳號隔離、清除後不殘留 | 通過（模擬登入標頭） | **iPhone／iPad 實機**：初次登入、加入主畫面、圖示重啟、放大文字、離線再登入、檔案選取與匯出、VoiceOver |
| P0-05 | `mobile/src/engine.js`（`makeBackup`、`openBackup`、`mergePreview`、`applyMerge`）、`ui.js` | 設定頁「加密備份」（AES-GCM＋PBKDF2，31 萬次）與「從備份還原（先預覽）」；錯密碼、損壞、不同帳號一律拒絕；還原只新增、不覆寫；匯入的批次放在「匯入紀錄（不計成績）」；還原後自動核對正式紀錄未變；3.46 舊資料可一鍵匯入（只複製、不刪除） | JS：`P0-05 *`（2 項）；瀏覽器：備份→錯密碼→重匯不重複 | 通過 | 在 Safari 主畫面 App 下載／選取備份檔 |
| P0-06 | `verification/compare_edges.py`（新）、`daily_model.py`、`engine.js` | 分數取到小數第 9 位，剛好等於門檻或同分時手機與電腦判斷一致 | 跨端 6 種邊界 × 3 期間＝18 組；`test_p0_06_*`；JS `P0-06` | 通過 | — |
| P2-01（部分） | `ui.js`、`style.css` | 每檔卡片同時列「主要理由」（最大正貢獻）與「最強反證」（最大負貢獻） | 瀏覽器 9 種寬度／方向含 430、768、1024、橫向 844×390 | 通過 | VoiceOver、字體放大、鍵盤 |
| P1-01～P1-05、P2-02 | — | 未做 | — | — | 需要歷史成分股／下市資料、ETF 成分公布日、合法盤中來源與帳號排程，本次無法取得，留待下一版 |

**P0-06 找到的實際不一致：** 3.46 在一般亂數資料就會發生——某檔分數在桌面版算出 60.0、手機版算出 59.99999999999999，
門檻 60 時一端入選、另一端落選（分數是名次分數的加總，常剛好等於 60、65…）。修正後兩端一致；
邊界情境也確認「真的發生了」：同分依代碼排序、無人通過全空手、可評分但超過追價上限、中間缺價→未解、到期日無成交→待核、逐欄時點。

## 三、驗收數字（本版）

| 層 | 結果 | 指令 |
|---|---|---|
| Python 嚴格測試 | **576 通過、0 失敗、0 警告**（乾淨環境、無 scipy；3.46 原有測試全部保留，只把版本號斷言由 3.46.0 改成 3.47.0）→ `pytest.txt` | `python -W error -m pytest -W error -q tests verification` |
| 行動版 | 33 項通過（原 19＋新 14）→ `mobile.txt` | `cd mobile && node scripts/tests.mjs` |
| 跨端一般情境 | 24 組相符 → `comparison.txt` | `python verification/compare_mobile.py` |
| 跨端邊界情境 | 18 組相符，6 種現象都有發生 → `edges.txt` | `python verification/compare_edges.py` |
| 瀏覽器（Chromium 157，非 iOS） | 9 種寬度／方向、加密備份、帳號隔離通過；3.46 原有 5 寬度驗收也通過 → `browser.txt`、`browser_offline.txt`、`shots/` | `python verification/browser_347.py --shots docs/v347/shots` |
| 退版演練 | 3.46 程式可讀回 3.47 寫出的日結檔；行動版兩版前綴不同、匯入只複製 → `rollback.txt` | `python verification/rollback_drill.py --old <3.46 目錄>` |

### 警告清單

| 類別 | 狀態 |
|---|---|
| Python 執行警告（`-W error`） | 0 |
| 瀏覽器頁面錯誤（pageerror） | 0（9 種寬度） |
| 行動版、跨端 | 0 不一致 |
| 使用者會看到的提示（設計如此，不是錯誤） | 「示範資料・虛擬走勢」、「附加因子時點未逐欄證明，不進驗效」、更新失敗原因（限流／逾時／商品或幣別不符／未到最新收盤／歷史不足／末日無成交）、「這是不同帳號的備份」、「密碼錯誤或檔案損壞，未做任何變更」、發現 3.46 舊資料 |
| 已知但未修 | 手機紀錄可被瀏覽器清除（只能靠加密備份）；GitHub Actions 3.46 期間的綜合分缺漏無法補回（不回填） |

### 各自驗了什麼

| 來源 | 驗了什麼 | 沒驗什麼 |
|---|---|---|
| 真機 | 無（本環境沒有 iPhone／iPad） | 安裝、主畫面、Safari 儲存空間、VoiceOver、分割畫面 |
| 實際行情 | 無（本環境的對外連線擋住 Yahoo／證交所） | 供應商可用率、延遲、限流、拆股配息、停牌 |
| 模擬資料 | 計算、邊界、日曆、時點、備份加解密、帳號隔離、跨端一致、退版 | 任何績效 |

## 四、資料契約（3.47 新增）

**CSV 逐欄可知時點**（寬表，桌面與手機相同）：每個附加因子欄 `k` 可以配
`k_available_at`（必填，含時區，例如 `2026-12-15T15:00:00+08:00`）、`k_period_end`（選填，`YYYY-MM-DD`，不可晚於公布日）、
`k_revision`（選填整數，預設 1）。只要有一欄用了 `_available_at`，其他附加因子也都要有。
規則：某個值從「可知時點 ≤ 當天收盤」的第一個交易日起使用；同一期間有多個版本時，只從新版本公布之後才換新值；
較舊版本晚到不會蓋掉新版本；超過 120 天沒更新視為過期（缺值，不補零）；同一檔、同一欄、同一期間、同一版本重複整份拒絕。

**事件長表**（只限桌面 `python daily.py TW --file 日線.csv --events 事件.csv`）：
`ticker,field,value,available_at,period_end,revision,source`。

**臨時休市：** `config/daily/closures.json`（桌面）與手機「設定 → 臨時休市」。已封存紀錄的到期日不會自動改寫，受影響批次列為待核。

**手機本機紀錄新欄位：** 每筆封存多 `meta`：`app`（3.47.0）、`schema`（2）、`policy`、`pit`、`data_hash`（原始 CSV 的 SHA-256）、`source`、`asof`。

**規則識別碼：** 價量模式與「舊多因子」沿用 3.46 的識別碼（規則沒變，前瞻可延續）；
逐欄時點（`per-column-v1`）與原生資料包延後一日（`native-lag1`）是新規則，自動另起帳本，不繼承舊前瞻。
桌面版的識別碼含程式版本，升級 3.47 後是新帳本（與 3.46 相同的既有設計），舊帳本保留唯讀。

## 五、如何重跑

```bash
sha256sum -c SHA256SUMS.txt                                   # 先驗檔案
python3.12 -m venv .venv && . .venv/bin/activate
python -m pip install -r requirements-test.txt                # 不需要 scipy
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/compose.mjs ../KOSTO_347_Offline.html && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py
python verification/compare_edges.py
python -m playwright install chromium   # 或 KOSTO_CHROMIUM=/路徑/chromium
python verification/browser_347.py --shots docs/v347/shots
python verification/rollback_drill.py --old /路徑/3.46/kosto-lab
python verification/live_probe.py --out private/probe.json   # 只在有授權、可連外的電腦
```

## 六、退版

1. 停止新的封存與排程。保留失敗日誌與 3.47 的 `artifacts`。
2. 手機：重新部署 3.46 的 `worker/index.js`。3.46 讀 `kosto346:` 前綴，3.47 匯入時只複製、沒有刪除，所以舊紀錄還在；3.47 新封存的紀錄在 `kosto347:`，3.46 看不到（不會被覆寫）。
3. 桌面：切回 3.46 目錄。3.46 可讀 3.47 寫出的日結檔（演練已驗）；但 3.47 的新帳本識別碼不同，不要把它們當成 3.46 的前瞻。
4. 先驗 `SHA256SUMS.txt`，重播最後一個完整交易日，再允許新的封存。不要修改舊快照讓成績好看。

## 七、本版沒有做、也沒有宣稱的事

沒有接券商、沒有送單、沒有啟用付費服務、沒有自動排程、沒有跨裝置同步、沒有把示範或回填資料當前瞻；
沒有改變權重、門檻、成本與選股規則（除了分數取到小數第 9 位這個一致性修正）。
