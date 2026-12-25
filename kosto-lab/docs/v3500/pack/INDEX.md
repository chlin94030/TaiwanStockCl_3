# 交付檔案索引（RC16 第 10 節）

路徑相對於 `docs/v3500/`。「合成」只證明流程與格式；「空表」表示沒有真實資料，不拿合成數字填。

| 檔案 | 資料 | 內容 |
|---|---|---|
| `pack/manifest.json` | 真實＋公開＋合成 | 每個真實檔的雜湊與資料日、合成資料的範圍、所有來源的用途與授權狀態 |
| `pack/coverage.csv` | 真實（2026-12-15） | 每個因子有值的比例，18 列，取自使用者的驗證報告 |
| `pack/cohorts.csv` | 合成 | 每一份名單何時封存、每一席是誰、權重多少；真實的在 docs/v3498/real/lists.csv 與 seats.csv |
| `pack/labels.csv` | 合成 | 最近 20 個換股日，每一種標籤狀態有幾檔、最晚哪一天才知道結果（延賣不會提早進訓練） |
| `pack/eligibility.csv` | 合成 | 每個換股日的母池大小與缺件閘門擋掉的比例 |
| `pack/weights_daily.csv` | 合成 | B0 與八條對照線最近 20 個換股日：六族的名目權重、實際影響力、集中度、和 B0 的重疊（App 可下載完整 60 日） |
| `real/influence_est.csv` | 真實（推估） | 同一件事用真實單因子資料推估，三種相關假設給範圍 |
| `pack/ablation.csv` | 合成 | 每個候選因子扣掉現有訊號後還剩多少（多控制變數的偏等級相關） |
| `pack/ledger.csv` | 空表 | 真實成交 0 筆：只留欄位，狀態＝等待證據 |
| `pack/fills.csv` | 空表 | 真實成交 0 筆：只留欄位，狀態＝等待證據 |
| `pack/benchmark.csv` | 空表 | 真實成交 0 筆：只留欄位，狀態＝等待證據 |
| `pack/reconcile.csv` | 空表 | 真實成交 0 筆：只留欄位，狀態＝等待證據 |
| `../../config/research_registry.jsonl` | 真實 | 所有登錄過的線、更正與停用（只增不改） |
| `pack/calibration.csv` | 合成 | 綜合分決策層的五格門檻：期數、費後、保守估計、壓力成本；沒有通過就寫未校準 |
| `interval_stress.csv` | 模擬（答案已知） | 區間涵蓋率：重疊、持續性、波動群聚，舊算法與新算法 |
| `pack/restore_log.txt` | 合成 | 打包、核對、模擬遺失、補回、拒絕損壞檔 |
| `factors/factor_registry.csv` | 真實 | 427 項的字典：公式版本、來源、角色、方向、可用時間、缺值處理、程式位置、起訖 |
| `factors/aliases.csv` | 真實 | 同義異名與同名異式 |
| `factors/formula_diff.md` | 真實 | 總表與程式定義的差異與處理 |
| `factors/workorders.csv` | 真實 | F01–F20、X01–X12 與另一份審查的候選：已有／同義／公式不同／缺資料／新提案 |
| `red_on_3499.txt` | 真實 | test_before：新測試放回 3.49.9 的失敗 |
| `pytest.txt` | 真實 | test_after：這一版完整測試 |
| `screens/` | 合成資料的畫面 | 電腦、平板、手機、深色；不是真機照片 |
| `decision.md` | — | 保留或退回的理由、風險、未達標清單 |
| `scorecard.csv` | — | 各項新分數與證據 |
| `../v3.50.0_protocol.md` | — | changes：逐項更正 |
