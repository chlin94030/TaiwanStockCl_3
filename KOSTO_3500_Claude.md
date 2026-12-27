# KOSTO 3.50.0 開發交接（給下一位 AI 或開發者）

基準 3.49.9（標籤 `v3.49.9`）；分支 `next/3.50.0`。流程與資料格式請先看 [`KOSTO_3499_Claude.md`](KOSTO_3499_Claude.md)。這一版的規格在 [`docs/v3.50.0_protocol.md`](docs/v3.50.0_protocol.md)，版面在 [`docs/v3.50.0_notes.md`](docs/v3.50.0_notes.md)。

## 不能動的事

- **B0 逐位元凍結。** `optimize.ic_matrix`、`FWD`、`config/default.yaml`（含 `growth_hyp` 的 0.93）都不能改；要新算法就另開函式給 B1c 與研究表用。驗證：`verification/b0_equivalence.py`。
- 模型想改，先在 `config/research_registry.jsonl` 登錄（只增不改），起算日至少隔一個交易日，再寫程式。
- 不接券商、不送單、不公開使用者資料、不自行啟用付費服務。被拒絕的網站不繞道。
- 不得為了通過而改測試的預期值；真的要改舊測試，寫進協定第 10 節。

## 新增的模組

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `kosto/lines350.py` | Q-EQ、Q16、OPT-EHO、KX 的權重；跨市場上限、重生協議 | 權重寫死；改數字＝新代號 |
| `kosto/influence.py` | 每條線六族的名目權重與實際影響力 | 不是 `exposure.py`（那是風控閘門） |
| `kosto/sectorlog.py` | 官方產業分類逐日紀錄 | 同一天不改寫；`check()` 逐日核對雜湊 |
| `kosto/gauges.py` | 資料品質、模型信心、異地備份、還原演練 | 兩個指標不可以合成一分 |
| `kosto/leash.py` | 字標、小圖、每頁一個大數字 | 小圖全站同一把尺（−40%～+80%） |
| `kosto/briefs.py` | 名單重點、並排比較、名單對照 | 一定要有反證與「待證」 |
| `kosto/photo.py`、`scripts/studio/` | 照片與選圖；Blender 場景程式 | App 不需要 Blender；沒有照片會退回向量插圖 |

## 改過、容易踩到的地方

- `evidence.py`：`paired()` 回傳 `firm`；不到 150 期或不重疊不到 12 份，文字只能寫方向。
- `b1c.py`：`FWD_KNOWN` 記每檔哪一天才知道；`gate()` 每個因子只計一次、剛好兩成不擋。
- `etfscore.py`：對外比較用 `vs_peer`、`vs_0050`（兩邊都扣成本）；`strict_*` 只扣策略那一邊，是舊口徑。（3.51.0 更正：這一行以前寫反，RC17 與第二份審查指出；程式與畫面沒有錯。）
- `ta.adjust_factor`／`adj_close`：還原價格只有這一個入口。多日報酬不可以用 `Q_C`。
- `plates.family_of`：`t_max`、`t_limit` 要先判斷，不然會被 `t_ma` 吃掉。
- `app.py`：`paused()` 是唯一的過期判斷，`model_cap()` 是唯一的部位上限；任何新的價位、打法、建議、比例都要先問這兩個。開盤報一律從 `morning_now()` 拿，不要直接用 `morning_raw()`。
- `sessions.py`：判斷「有沒有開盤、上一個、下一個交易日」用 `is_open`、`last_open`、`next_open`、`opens_between`；不要自己數平日（`BDay`、`weekday() < 5`）。`ZONES`、`HUB`、`TABBAR` 三處要一致（有測試）。
- `desk.py`：畫面名稱用 `zh()` 改，內部鍵不動；過期判斷用 `stale()`。
- `cli.py`：新的選用研究要加進 `EXTRA_KEYS`，否則同一天重跑會消失。

## 手機離線版

計分規則 3.48.0，介面 3.50.0。改 `mobile/src` 後執行 `cd mobile && node scripts/tests.mjs && node scripts/compose.mjs ../KOSTO_348_Offline.html`；測試會檢查離線檔和原始碼一致。

## 要新增一個產業照片

1. `sectors.py` 加一個 `@scene("底色")`；`shoot.py <資料夾> s_名稱 --pct 30 --spp 14` 看小圖，再 `--spp 20`。
2. `pack.py <PNG 資料夾> static/art`。
3. `photo.py` 的 `ALT` 寫替代文字，`SECTOR` 或 `GROUP` 指過去。漏任何一步，`tests/test_v3500_photo.py` 會失敗。不畫商標、文字、真人。

## 接下來最值得做的

1. 使用者更新後的第一份真實報告：核對近一年 IC 更正、B1c.r3 差異、各線實際影響力、七個新候選的增量。
2. 五個完整交易日的報價稽核（`KOSTO_MONITOR=1` → `verification/five_days.py`）。
3. 2027 年第 1 季財報起保存原始版資產負債與現金流。
4. RC16 的 K1（逐項拿掉母池構件）與 ETF 資產成長榜／現金流榜，都還沒做。

3.51.0 起請看 [`KOSTO_3510_Claude.md`](KOSTO_3510_Claude.md)。
