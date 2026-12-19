KOSTO Lab 3.47.0 ｜ 開發交接（接續 KOSTO_346_Claude.md）

2026-12-16　繁體中文（臺灣）｜ 已交付 3.47.0 ｜ 分支 next/verified-daily ｜ 基準 3.46.0（SHA256SUMS 328 項相符）

0　給下一位開發者

先讀 KOSTO_346_Claude.md（產品目標、契約與限制仍然有效），再讀本檔與 docs/v347/README.md。
先驗 SHA256SUMS.txt，用只裝 requirements-test.txt 的 Python 3.12 乾淨環境跑完整測試（-W error 兩層），再跑行動版與兩組跨端比對。
3.46 的規則仍適用：不接券商、不送單、不公開使用者資料、不覆寫原始帳本、不自行啟用付費服務；
模擬資料、過期行情、回填或調參後的回測都不能當作即時可投資訊號。

1　第 8 節工項狀態

| 編號 | 狀態 | 還缺什麼 |
|---|---|---|
| P0-01 乾淨重建 | 完成。乾淨環境發現 scipy 依賴缺漏（綜合分在 GitHub Actions 一直失敗），已改用 kosto/stats.py | 下一次 GitHub Actions 日結確認 results.pkl 有 composite |
| P0-02 資料可用性 | 程式完成（逐檔驗收、失敗原因、整批不替換、live_probe.py） | 授權環境跑 verification/live_probe.py，附去識別報告；核對拆股、配息、停牌 |
| P0-03 時間與來源 | 程式完成（kosto/pit.py、逐欄 _available_at、修訂、晚到、過期、臨時休市、原始檔雜湊、native-lag1） | 真實資料每欄的公布時程證明（法人、本益比、月營收、財報修訂）；交易所臨時公告的取得方式 |
| P0-04 手機與隱私 | 程式完成（/api/whoami 假名空間、本機資料隔離、清除不殘留），Chromium 模擬登入標頭驗過 | iPhone／iPad 實機全流程（初次登入、主畫面、重啟、放大文字、離線再登入、檔案選取與匯出、VoiceOver）；重新部署 worker |
| P0-05 快照與備份 | 程式完成（AES-GCM 備份、先預覽、只新增不覆寫、匯入不計成績、還原後核對、3.46 舊資料只複製不刪除） | Safari 主畫面 App 的下載與檔案選取實測 |
| P0-06 前瞻獨立性 | 完成（compare_edges.py 18 組；修正門檻剛好等於分數時兩端不一致） | — |
| P1-01～P1-05 | 未開始 | 需歷史上市下市與成分資料、ETF 成分公布日、合法盤中來源、私人排程環境 |
| P2-01 | 部分（主要理由／最強反證、9 種寬度方向無橫捲） | VoiceOver、字體放大、鍵盤；平板左右分欄 |
| P2-02 | 未開始 | 個人決策與成交紀錄（本機、可刪除），與研究成績分三欄 |

2　新的檔案定位

| 檔案 | 責任 |
|---|---|
| kosto/stats.py | 不依賴 scipy 的等級相關 |
| kosto/pit.py | 逐欄可知時點：normalize、as_known、attach、from_wide、digest_events |
| config/daily/closures.json | 臨時休市（桌面）；行動版 constants.js 的 CLOSURES 要與它相同（有測試） |
| verification/live_probe.py | 授權環境的資料可用性實測（去識別輸出） |
| verification/compare_edges.py | 跨端邊界情境（tie、nobody、cap、missing、exitzero、pit） |
| verification/browser_347.py | 離線檔 9 種寬度、加密備份、預覽伺服器上的帳號隔離 |
| verification/rollback_drill.py | 退版演練：舊版讀新版日結檔 |
| verification/research_cards.py | 研究卡（每個市場 × 分類 × 期間 × 模式一張） |
| mobile/scripts/tests347.mjs | 行動版 P0 測試（由 tests.mjs 呼叫） |
| docs/v347/ | 驗收、使用指南、示範研究卡、測試輸出、截圖 |

3　要小心的設計決定

• 分數一律取到小數第 9 位（桌面 round(9)、行動 Math.round(x*1e9)/1e9）。改動任何一端的計分都要重跑 compare_mobile 與 compare_edges。
• 多因子沒有逐欄時點（pit 空字串）會被標「附加因子時點未逐欄證明」而不能進前瞻；合成示範資料標 synthetic-by-construction（永遠是示範，不能發布）。
• 原生台股資料包的 flows、pe、pb 延後一個交易日（native-lag1），因此 3.47 的原生多因子是新帳本。
• 行動版鍵：kosto347:<空間>:<鍵>；空間＝u＋16 位假名（登入）、local（離線檔）、guest（未登入）。離線時沿用上次登入的空間並標示。
• 備份匯回的紀錄放 imp:<帳本>，forward() 只算 log:<帳本>。
