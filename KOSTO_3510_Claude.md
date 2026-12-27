# KOSTO 3.51.0 開發交接（給下一位 AI 或開發者）

基準 3.50.0（標籤 `v3.50.0`，不要動它的封存）；分支 `next/3.51.0`。先讀 [`docs/v3.51.0_protocol.md`](docs/v3.51.0_protocol.md)，再看 [`KOSTO_3500_Claude.md`](KOSTO_3500_Claude.md) 的「不能動的事」，那一節仍然有效。

## 一句話

B0 逐位元凍結；能不能新增部位只有一個答案（`kosto/capgate.py`）；能不能當證據也只有一個答案（`kosto/sealtime.py`）。任何新功能都從這兩個函式拿，不要自己再算一次。

## 新增的模組

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `kosto/sealtime.py` | 封存資格：資料定版、23:00 以後、下一個交易日 08:30 以前 | `proof()` 會重算雜湊；舊紀錄沒有時間＝不能當證據，不要補 |
| `kosto/capgate.py` | 六關、證據上限、同意的試行、此刻可新增 | App 從 `cap_state()` 拿；`steps` 的順序就是畫面上六道柵欄的順序 |
| `kosto/proofs.py` | 每天寫進驗證報告的 `evidence/`：封存、逐席時鐘、現金、上限、登錄、缺日 | 只讀不改 |
| `kosto/families.py` | 因子 → 族的唯一對照、同一件事的群組 | 不認得的因子會報錯，先加對照再加因子 |
| `kosto/gatekeeper.py` | 登錄、每日計算、匯出共用的資格檢查 | 例外綁定權重指紋，改一個數字就失效 |
| `kosto/weightbook.py` | 每一個不是 0 的係數一列 | `missing()` 應該永遠是空的 |
| `kosto/evidence3.py` | 逐項移除、事件三段報酬 | 研究用，不能當換模理由；失敗會寫原因，不會少一列 |
| `kosto/us/locked.py` | 美股先鎖名單再接未來價格 | 新的美股研究都要走這裡 |
| `kosto/etfboards.py` | 資產成長榜、現金流榜 | 沒有的欄位寫未知 |
| `kosto/road.py`、`static/road/` | 六道柵欄的七張停格 | 圖片由狀態決定；資料夾不在時退回向量版 |
| `kosto/release.py`、`scripts/install.py` | 更新有沒有傳完整、一個 zip 安裝 | 發版最後一步要重做清單，見下面 |

## 名稱約定，寫錯會很慘

- 股票與影子線：`excess_net_net` 兩邊都扣成本，判斷輸贏只用它；`excess_net_gross` 只扣個股，只留著對照。
- ETF（`etfscore.py`）：`vs_peer`、`vs_0050` 兩邊都扣成本，畫面用這兩個；`strict_peer`、`strict_0050` 只扣策略那一邊，是舊口徑。
- 權重有四種：研究估計、最終係數、分數變異貢獻、實際部位。文件與欄位名都要寫是哪一種。
- `weight_source`：「封存」才是正式績效；「重建」要標出來。

## 容易踩到的地方

- 名單封存、影子線、側錄（R2′、B1b、B1c）都用 `sealtime`；新的紀錄用 `sealtime.mark_new()` 蓋時間。
- `verdicts.pilot_cap()` 是 3.50.0 的舊規則，留著重現舊報告，畫面不要用。
- 新的畫面有「可以買多少」時，先問 `cap_state()`；是 0 就先寫原因，再給數字，而且要叫試算。
- 模型驗證頁要傳 `_gates=cap_state()`；少傳一次就會和首頁停在不同的關卡（這一版真的發生過）。
- 手機的第一屏有預算：首頁與選股頁 844 像素高的畫面要看得到第一檔的反證。加東西到刊頭之前，先跑 `verification/ui_width.py` 並看截圖。
- 圖上有字的 SVG，一律用 `both=True`（`plates.py`、`briefs.race`）：同一張圖畫桌面、窄格兩份，CSS 看格子多寬換（`.pn`、`.pw`）。整張縮小的話，手機上的字只剩 5～8 px。`ui_width.py` 現在會量圖上的字實際多大，小於 10 px 就算不過。
- 行事曆加颱風假以後，要重跑 `tests/test_v3510_samples.py`：給使用者下載的示範 CSV 裡如果有那一天，自己的匯入檢查會拒收。
- 瀏覽器驗收（`browser_offline.py`、`ui_width.py`、`e2e_quotes.py`）要裝 Playwright，不在 pytest 裡；發版前一定要手動跑，這一版就是這樣才抓到一個放了好幾版的錯。
- `static/art/` 的照片清單有舊測試鎖住，新的圖另開資料夾。

## 發版順序

1. 測試：`pytest -W error`、`verification/apptest_3510.py` 與以前各版的冒煙測試、`verification/b0_equivalence.py`、`verification/rc17_cases.py`、`verification/rollback.py`。
2. `cd mobile && node scripts/tests.mjs && node scripts/compose.mjs ../KOSTO_348_Offline.html`。
3. `python scripts/make_release.py v3.49.3`（最後才做，會記下每個執行檔的雜湊），再算 `SHA256SUMS.txt`。
4. 主要更新檔是一個 `kosto_update_v….zip`：路徑以 `kosto-lab/` 開頭、含 `kosto/release.json`、小於 25 MB。流程檔改了要同步 `*_workflow_COPY.txt`。

## 接下來最值得做的

1. 使用者更新後的第一份真實報告：核對 `seal_audit`、`cap_matrix`、`effective_weights`、`ablation_real`、`event_windows`。
2. 五個完整交易日的報價稽核（`KOSTO_MONITOR=1` → `verification/five_days.py`）。
3. 三位非作者的 30 次任務（`docs/v3510/device_test.md`）。
4. 2027 年第 1 季財報起保存原始版季報與現金流；現金流相關因子在那之前都不要給權重。
