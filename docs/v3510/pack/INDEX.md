# 交付檔案索引（RC16 第 10 節、RC17 第 9 節）

路徑相對於 `docs/v3510/`。「合成」只證明流程與格式；「空表」表示沒有真實資料，不拿合成數字填。

| 檔案 | 資料 | 內容 |
|---|---|---|
| `pack/manifest.json` | 真實＋公開＋合成 | 每個真實檔的雜湊與資料日、合成資料的範圍、所有來源的用途與授權狀態 |
| `pack/coverage.csv` | 真實（2026-12-15） | 每個因子有值的比例，取自使用者的驗證報告 |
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
| `../v3500/interval_stress.csv` | 模擬（答案已知） | 區間涵蓋率：重疊、持續性、波動群聚，舊算法與新算法 |
| `pack/seal_audit.csv` | 合成 | 01 每一筆封存：資料日、實際時間、截止、能不能當證據、為什麼 |
| `pack/seat_windows.csv` | 合成 | 02 每一席：進場、預定出場、真正出場、延後幾天、同一段的 0050 |
| `pack/cash_reconcile.csv` | 空表 | 03 每一塊錢的去向：買進、沒買到、原本就是現金；示範資料還沒有到期的名單 |
| `pack/cap_matrix.csv` | 合成 | 04 證據上限、同意的試行、此刻可新增、擋住的原因 |
| `pack/formal_counts.csv` | 合成 | 02 名單份數：到期、可比、不重疊、能當放行依據 |
| `pack/start_shift.csv` | 空表 | RC17 4.2 起點位移與拿掉一份（只當敏感度）；示範資料還沒有到期的名單 |
| `pack/basis_contract.json` | 真實 | 06 每一個比較欄位怎麼算、用在哪個函式 |
| `pack/gate_log.jsonl` | 真實 | 08 每一條登錄線的資格檢查結果與原因 |
| `pack/issue_log.csv` | 空表 | RC17 4.2 哪幾天沒有名單、為什麼；示範資料還沒有到期的名單 |
| `pack/effective_weights.csv` | 合成 | 07 每一個不是 0 的係數一列：期間、模型層、母池、有值檔數、缺值怎麼處理 |
| `pack/ablation_real.csv` | 合成 | 11 逐項移除：相對強度、營收疊加、KOSTO 母池四項、集保四個級距。檔名照工單，數字是示範資料，真實的要等部署 |
| `pack/event_windows.csv` | 合成 | 11 費半大漲大跌後的三段報酬。檔名照工單，數字是示範資料，真實的要等部署 |
| `cases.csv` | 人工反例 | 01～09 每個反例在 3.50.0 與 3.51.0 的結果；verification/rc17_cases.py 可以重放 |
| `us_universe_bridge.csv` | 公開（2004–2026） | 05 美股第五、六輪鎖名前後對照 |
| `family_bridge.csv` | 真實 | 07 每條線的分族，改正前後 |
| `score_components.csv` | 真實 | 09 430 項的五欄證據分：實得、滿分、原因 |
| `decision_size.csv` | 模擬（答案已知） | 10 放行與停用規則的誤放率：五次檢查、60／150／300 份、自相關、厚尾、缺日 |
| `real/lists_review.csv` | 真實（2026-12-18） | RC17 第 4 節的 20 個數字重算對照 |
| `real/seal_audit_real.csv` | 真實（2026-12-18） | 使用者那 99 份名單都沒有封存時間，一份都不能當放行依據 |
| `device_test.md` | 空表 | 12 真機任務的題目與規則；紀錄表 device_test_form.csv 還是空的 |
| `pack/restore_log.txt` | 合成 | 打包、核對、模擬遺失、補回、拒絕損壞檔 |
| `factors/factor_registry.csv` | 真實 | 430 項的字典：公式版本、來源、角色、方向、可用時間、缺值處理、程式位置、起訖 |
| `factors/aliases.csv` | 真實 | 同義異名與同名異式 |
| `factors/formula_diff.md` | 真實 | 總表與程式定義的差異與處理 |
| `factors/workorders.csv` | 真實 | F01–F20、X01–X12 與另一份審查的候選：已有／同義／公式不同／缺資料／新提案 |
| `red_on_3.50.0.txt` | 真實 | test_before：新測試放回 3.50.0 的失敗 |
| `pytest.txt` | 真實 | test_after：這一版完整測試 |
| `screens/` | 合成資料的畫面 | 電腦、平板、手機、深色；不是真機照片 |
| `decision.md` | — | 保留或退回的理由、風險、未達標清單 |
| `scorecard.csv` | — | 兩份審查與自評、各項缺什麼 |
| `../v3.51.0_protocol.md` | — | changes：逐項的失敗案例、修正、負例、正例、回復 |
