# KOSTO Lab 3.48.0　截長補短驗收

2026-12-16 ｜ 基準：3.47.0（分支 next/verified-daily）｜ 分支 next/3.48
評析在先：[`模型評析.md`](模型評析.md)；規則在看到結果之前寫好：[`docs/v3.48_protocol.md`](../v3.48_protocol.md)。

**一句話：** 3.48 可以在電腦上看全市場綜合分的「今日決策」（最多 3 檔或空手、有成交檢查），
在手機與電腦的每日決策看每一檔的現行細節；**所有規則都仍待實證**，本環境只驗證程式照規則運作。

**最重要的三項風險**
1. **仍待實證**：決策層、門檻、風度閘門都還沒有在真實全市場資料上跑過；長線（60 日）一年最多 4 個不重疊批次，盲測一定樣本不足。
2. **合格濾網可能把強勢股擋掉**：追價上限與 60 日線條件來自 ChatGPT 的研究假設，強勢上漲股常「超出追價上限」；這會讓名單偏向整理中的股票，好壞要看真實資料。
3. **細節不是訊號**：均線、風度、停損參考只顯示、不進分數，也沒有驗證過；停損參考只是價位線，驗效仍固定持有期出場。

## 一、做了什麼

| 項目 | 修改檔案 | 使用者看得到的改變 | 測試 | 結果 |
|---|---|---|---|---|
| A 綜合分決策層 `comp-decide-348` | `kosto/compdecide.py`（新）、`kosto/composite.py`（只加記憶，不改結果）、`cli.py` | 「選股 → 綜合評分排名」最上方「🎯 今日決策」：最多 3 檔或「今天可以空手」；每檔用原本的技術面卡片＋綜合分、主要理由／最強反證、追價上限、停損參考；「高分但這次不選（原因）」；不重疊批次的驗證表、與族等權和 v3.44 規則比較、風度閘門狀態、前瞻紀錄 | `tests/test_v348.py` A 段 10 項 | 通過 |
| B 個股現行細節 `details-v1` | `kosto/details.py`（新）、`kosto/daily_model.py`、`mobile/src/engine.js` | 每日決策（手機、離線檔、電腦）每檔：均線、均線排列、個股風度、多空力道、RSI、60 日位置、量比、距 20 日高、連續紅 K、線型、停損參考；入選者「多重確認」；母池風度 | `verification/compare_details.py`（12 組）、`test_v348.py` B 段、`mobile/scripts/tests348.mjs` | 通過，兩端數值差 < 1e-6、文字相同 |
| C 呈現 | `app.py`、`kosto/desk.py`、`kosto/ui.py`、`mobile/src/ui.js`、`style.css`、`index.html`、`icon.*` | 電腦預設回到 KOSTO 導覽與樣式；每日決策改在「今日選股」頁內切換並套用原主題（`KOSTO_DESK_ONLY=1` 可單獨開）；手機深藍金色、紅漲綠跌、趨勢 K 線、外觀可選 | `verification/apptest_348.py`、瀏覽器 9 種寬度 | 通過 |

**與預先登錄不同的地方（只有呈現）：** 登錄寫「每日決策成為『選股』下的一頁」。實作時發現 3.45 的驗收測試
`verification/test_decision_round2.py::test_route_inventory` 要求頁面數維持 21（不擴大原本範圍），
所以改成在「今日選股」頁內切換，不新增頁面。模型規則沒有任何偏離。

**舊測試只改版本號：** `tests/test_v344.py::test_version`、`tests/test_release347.py::test_release_version_and_offline_build_present`
（3.48.0、離線檔改名 `KOSTO_348_Offline.html`）、`mobile/scripts/tests347.mjs` 的 `meta.app`。其餘全部原樣保留。
另修正一處我自己造成的回歸：新卡片圓角 14px 違反 3.30 的扁平版面測試，改回 12px。

## 二、驗收數字

| 層 | 結果 | 證據 |
|---|---|---|
| Python 嚴格測試（`-W error`，乾淨環境無 scipy） | **589 通過、0 失敗、0 警告**（3.47 的 576 項＋新 13 項） | `python -W error -m pytest -W error -q tests verification` |
| 行動版 | 36 項通過（3.47 的 33 項＋新 3 項） | `mobile.txt` |
| 跨端一般情境 | 24 組相符（計分不變） | `comparison.txt` |
| 跨端邊界情境 | 18 組相符 | `edges.txt` |
| 跨端個股細節 | 12 組相符（四市場示範＋8 組隨機：除權息、爆量長紅／長黑、連續紅 K、穿越月線、價格不動），所有標籤都出現過 | `details.txt` |
| 桌面頁面（AppTest，示範資料） | 「今日選股 → 每日決策」、「綜合評分排名」沒有例外，必要內容都在 | `apptest.txt` |
| 瀏覽器（Chromium，非 iOS） | 9 種寬度／方向、加密備份、帳號隔離；3.46 原有 5 寬度驗收 | `browser.txt`、`browser_offline.txt`、`shots/` |
| 退版 | 3.46 讀得回 3.48 寫出的日結檔 | `rollback.txt` |

### 各自驗了什麼

| 來源 | 驗了什麼 | 沒驗什麼 |
|---|---|---|
| 真機 | 無（本環境沒有 iPhone／iPad） | Safari 主畫面、深淺色切換、VoiceOver |
| 實際行情 | 無（對外連線擋住證交所、櫃買、Yahoo） | 真實全市場的決策層成績、風度閘門是否採用 |
| 模擬資料 | 決策層每條規則（合格、3 檔、空手、跳空不成交、跌停出場、不重疊、門檻選法、閘門、前瞻只收第一次）、細節公式、兩端一致、版面 | 任何績效 |

## 三、決策層怎麼讀

* **今日決策**：合格且綜合分 ≥ 門檻的前 3 檔；沒有就空手。狀態徽章說明門檻是否校準、盲測是否通過。
* **高分但這次不選**：列出排除原因（超出追價上限、跌破 60 日線、20 日波動過高、當日漲跌過大、股價低於 10 元、低於門檻、合格但非前三）。
* **驗證表**：開發期五種門檻的有選股批次、空手批次、費後報酬與超額、保守估計、雙倍成本、成交率、回撤；盲測與族等權、v3.44 規則、風度閘門比較。
* **v3.44 規則的數字會偏高**：它沒有排除開盤漲停買不到，也沒有合格濾網；保留只為對照。

## 四、如何重跑

```bash
sha256sum -c SHA256SUMS.txt
python3.12 -m venv .venv && . .venv/bin/activate && python -m pip install -r requirements-test.txt
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/compose.mjs ../KOSTO_348_Offline.html && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
python verification/apptest_348.py docs/v348
python verification/browser_347.py --shots docs/v348/shots      # 3.48 離線檔
python verification/rollback_drill.py --old /路徑/3.46/kosto-lab
```

## 五、退版

1. 電腦：切回 3.47 目錄即可；3.48 的決策層紀錄在 `results.pkl` 的 `auto.decide_log`，舊版不讀、不受影響。
2. 手機：重新部署 3.47 或 3.46 的 `mobile/worker/index.js`。3.48 的本機鍵前綴仍是 `kosto347:`，資料互通；計分與帳本識別碼沒變，前瞻紀錄延續。
3. 外觀偏好存在 `kosto347:theme`，舊版會忽略。

## 六、本版沒有做、也沒有宣稱的事

沒有接券商、沒有送單、沒有自動排程、沒有改正式模型（今日選股）、沒有改每日決策的計分與帳本；
決策層與細節都沒有在真實資料上驗證，**仍待實證**。不保證任何報酬。
