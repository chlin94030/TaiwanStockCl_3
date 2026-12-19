# KOSTO Lab 3.46.0　發行驗收

2026-12-16 ｜ 前版 `KOSTO_Lab_v3.45.0_Daily.zip` 原始 SHA-256 為 `1dd101782c58161ec0462aa75d8351642992f3c6ac0e85fa79e24fc55645dcc3`。前版完整說明留在 `docs/daily`。以下為本版結果。

| 驗收層 | 結果及限度 | 可查紀錄 |
|---|---|---|
| 重現舊版 | 545 項通過，127 則警告。警告按出現次數計，含重複路徑 | [總數](baseline.txt) · [逐筆](warning_cases.jsonl) · [彙整](warning_counts.csv) |
| 本版 Python | 554 項通過，0 則警告，242.29 秒。原有測試加 9 項邊界案例，兩層 -W error | [原始測試輸出](pytest.txt) · [變更差異](desktop_changes.diff) |
| 行動核心 | 19 項通過，包含市場與期限、假日、集中度、CSV、封存到期、manifest 及模擬行情服務 | [輸出](mobile.txt) |
| 跨平台 | 4 類 × 3 期間 × 2 模式共 24 組。每組最多 8 檔、800 日合成資料。計分與統計絕對容許差 1e-8，名單及門檻完全相同 | [輸出](comparison.txt) |
| 離線 HTML | 無網路 Chromium 158。360×800、390×844、820×1180、1180×820、1400×960 五種視窗。各自切換五頁、檢查無水平溢出、讀入教學 CSV、搜尋及檢查示範不能封存 | [輸出](offline_check.txt) · [手機](phone.png) · [平板](tablet.png) · [排名](rank.png) |
| 網頁發布 | 私人部署回報成功，未登入瀏覽器會進入登入頁，交付的 worker 與發布來源輸出相同 | [操作指南](../../KOSTO_346_iPhone_iPad.pdf) |

## 127 則的實際影響及修法

| 次數 | 原因 | 風險與處理方式 |
|---:|---|---|
| 70 | `kostolany.py` 的 pandas 隱性型別轉換 | 主要為升級相容性。市況廣度明確使用數值型態，均線未成熟的股票不列入當日有效分母。 |
| 38 | `research.py` 27、`watch.py` 5、`composite.py` 6，空集合取平均 | 空值代表證據不足。統一以有限值求平均，無資料保留缺值。挑選前五因子前先排除缺值。監看僅採回報已成熟的樣本。 |
| 9 | NumPy 樣本標準差自由度不足 | 以每一欄的有效筆數計算樣本變異數。新診斷工具少於 3 筆或沒有變化時不輸出資訊比率與 t 值。舊研究的族群增權至少要 12 筆有效觀測。 |
| 8 | `factors.py` 同業動能分母無效 | 在可用同業家數符合條件時才除，避免由無同業、全缺失產生數值假象。 |
| 1 | `sources/official.py` 的 UTC 時間舊介面 | 改用含 Asia/Taipei 時區的日期。 |
| 1 | anyio 外掛匯入 pytest 的棄用別名 | 以 `requirements-test.txt` 固定相容的 pytest 9.0.3。未修改第三方套件。升級需重跑。 |

其中數值警告 55 次，警訊為研究統計可能失真，不能直接推斷有 55 次錯誤建議。大部分來自歷史研究路徑。嚴格測試另發現測試檔未關閉的讀取操作，已改用 Path 讀檔。沒有以整批忽略警告、刪除失敗測試、將缺值填零或調低選股標準取得通過。改版版本字串同步更新。詳細程式請查上方 diff。

## 如何重跑

Linux 測試環境為 Python 3.12.16，NumPy 2.3.5、pandas 2.3.3、Streamlit 1.52.2、pytest 9.0.3、anyio 4.14.2，行動端建置使用 Node.js 24.24.0。從 kosto-lab 根目錄啟用獨立 Python 3.12 環境後執行。安裝端與實際版本可能不同，請另存套件清單。GitHub Actions 的配置已更新，本次未在遠端執行。

```bash
python -m pip install -r requirements-test.txt
python -W error -m pytest -W error -q tests verification
cd mobile
node scripts/compose.mjs ../KOSTO_346_Offline.html
node scripts/tests.mjs
cd ..
python verification/compare_mobile.py
```

選擇性瀏覽器檢查可使用開發用 Playwright，安裝後以 `python -m playwright install chromium` 準備瀏覽器，或使用環境變數 `KOSTO_CHROMIUM` 指向現成 Chromium，執行 `python verification/browser_offline.py`。行動版終端使用者不需要這些工具。

尚未驗證使用者帳號登入後的即時資料供應、iOS 或 iPadOS 實機安裝、兩種桌面系統啟動器、正式排程、真實前瞻報酬及券商成交。合成測試證明指定路徑可重現。任何一項結果都不能用作策略的績效證明。

