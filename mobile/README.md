# KOSTO 每日決策 3.48.0

3.48：改用 KOSTO 主題（深藍金色、紅漲綠跌，可選深色／淺色）；主卡加趨勢 K 線（收盤、5 日線、40 日線、多空力道柱）與個股現行細節 details-v1（只顯示、不進分數，與桌面 `kosto/details.py` 跨端一致）；首頁加母池風度。計分、門檻、帳本識別碼不變。離線檔：`node scripts/compose.mjs ../KOSTO_348_Offline.html`。

使用私人服務網址，由 Safari 加入主畫面。日線為使用者手動查詢的公開收盤資料。CSV 在本機解析，操作與觀察紀錄僅存瀏覽器。無券商連線，不提供自動下單。

## 組成

- src/engine.js 實作日期、CSV、分數、門檻重播、前瞻結算與風險預算。
- src/ui.js 與 src/style.css 提供五個主頁。資料與持股分開，示範不入帳。
- src/service.js 只連固定行情端點，依賴受信任的網站登入驗證。請勿在外部環境原樣相信瀏覽器自帶的身分標頭。
- src/constants.js 來自桌面研究版的日曆與多因子參數。更新時兩端都要比對，規則變更需建立新策略識別。
- 編輯 src 後執行 `node scripts/compose.mjs`。驗收執行 `node scripts/tests.mjs`。本機預覽 `node scripts/preview.mjs`。攜出版可用 `node scripts/compose.mjs offline.html` 建置，無第三方套件。部署需另設登入驗證與供應商授權，不附原站環境設定。
- 即時報價、券商、背景排程、跨裝置同步均未在本行動版啟用。

## 3.47 補充

- `/api/whoami` 只回傳由登入身分算出的假名空間（`u`＋16 位十六進位），本機資料存在 `kosto347:<空間>:` 底下。自行部署時，身分標頭必須由可信的平台注入並剔除外來的同名標頭。
- `engine.js` 新增 `acceptBars`、`assemble`（P0-02）、`closeAt`、`pointInTime`（P0-03）、`spaceKey`、`legacyKeys`（P0-04）、`makeBackup`、`openBackup`、`mergePreview`、`applyMerge`（P0-05）。
- 測試：`node scripts/tests.mjs`（33 項，含 `scripts/tests347.mjs`）。建置離線檔：`node scripts/compose.mjs ../KOSTO_347_Offline.html`。
