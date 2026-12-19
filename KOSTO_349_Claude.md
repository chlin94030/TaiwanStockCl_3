# KOSTO 3.49 開發交接（給下一位 AI 或開發者）

基準 3.48.0；分支 `next/3.49`。先讀 [`docs/v3.49_protocol.md`](docs/v3.49_protocol.md)（RC11，凍結）、[`docs/v349/README.md`](docs/v349/README.md)。

## 結構

| 部分 | 檔案 | 注意 |
|---|---|---|
| R2′ 專用因子 | `kosto/factors.py` 末段 | direction 0＋`inactive_factors`；改這四個因子＝改 R2′ 定義，要新規格識別碼 |
| R2′ 影子模型與工具 | `kosto/r349.py` | `SPEC = "r2p-rc11"`；`run(B, res, log, prev_log)` → `res["r349"]`；`log_lists` 只新增；`settle` 只描述 |
| 畫面 | `kosto/r349_page.py`；`app.py` 的 `lab_r349_tab` | 研究室第 7 個分頁；**不得新增頁面**（`verification/test_decision_round2.py` 要求 21 頁） |
| 設定 | `config/default.yaml` 的 `r349` | 常數凍結；`crit` 是試算值，P1 校準後才可覆寫 |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
python verification/apptest_348.py && python verification/apptest_349.py
```

## 規矩

* 不改正式模型 B0、綜合分（v3.44）、決策層（comp-decide-348）、行動版帳本。
* R2′ 規格已凍結：只修 P0 測試抓到的錯誤；新點子進 3.50 佇列（RC11 第 6.3 節）。
* 資料契約任一項沒過 → 停發，不改用其他權重；缺值不補 0。
* 臨界值由程式計算（`r349.calibrate`），不要手寫新數字。
* 不用 scipy（3.47 起的依賴原則）；Spearman 用 rank 後 Pearson。

## 待做（依序）

1. **P0 第二部分**：五個時間戳與 `snapshot_kind`；23:10／23:20／23:30 重試事件；事件式帳本（RC6 主鍵）與整股零股分帳；費率表版本化（`min_fee_odd_lot` 使用者設定、預設 20）；`research_registry.jsonl`（只能追加）；負淨值欄位（讓 f_bp 照規格排最後）；Job 1／Job 2 拆分。
2. **11 條登錄線**：B1a、B1b（D0 四步重播）、R1、R3、R2′-15、D1、D2、W21、W21s，各自獨立紙上帳；歸因副本（R2 逐項加入 5 條、R2′ 逐項移除 5 條）。
3. **P1**：四步重播體檢表；各線對 B1b 的長期追蹤誤差與 κ；`r349.calibrate(n=1_000_000)` 在 GitHub 手動執行並覆寫 `crit`；警戒線以開發期日差區塊重抽量測誤報率；急跌段閘門與下行 β 報表。
4. **P2**：行動版四分頁與第一屏三件事（RC11 第 10 節）。
