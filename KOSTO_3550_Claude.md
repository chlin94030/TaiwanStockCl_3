# KOSTO 3.55.0 開發交接（給下一位 AI 或開發者）

基準 3.54.0（封存不要動）；分支 `next/3.55.0`。先讀 [`docs/v3.55.0_protocol.md`](docs/v3.55.0_protocol.md)，再看 [`KOSTO_3540_Claude.md`](KOSTO_3540_Claude.md) 與更早的交接檔。

## 一句話

B0 逐位元凍結。這一版把「等部署後才知道」改成「部署前先用真實報告驗，部署後每天自己驗」：RC21 六項缺陷全修、歷史逐日盲走、看門狗、結果回復、長歷史回補。

## 新增的模組

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `kosto/rc21_walk.py` | 每個歷史決策日的名單、七種持有天數、隨機籃、抽日 | 五個起點用 `research.signal_phase`；不要再用「拿掉最後幾天」當平移 |
| `kosto/rc21_stats.py` | 區塊重抽、不重疊、分層、校準、Holm | 校準要高分的機率較高，只看 Brier 不夠 |
| `kosto/rc21_report.py` | 彙整、八道關卡、`rc21_evidence.zip` | 合成資料永遠不會是「過關」；門檻寫死，不要調 |
| `kosto/rc21.py` | 重播、敏感度、截斷檢查、滾動樣本外 | 每次都做兩個日期的截斷重建，一格不同就不能當證據 |
| `kosto/rc21_forward.py` | 前瞻組合帳 | 和歷史走同一個逐單引擎；改 `rc20_ledger.py` 要一起過逐日比對的測試 |
| `kosto/rc21_legacy.py` | 24 條真實淨值的歷史驗效 | 來源在 `docs/v3550/real/`；App 讀 `kosto/data/real_history.json` |
| `kosto/autopilot.py`、`autopilot.py` | 判斷現在該做什麼、漏跑補跑、漂移、審查、回復 | `plan()` 不看時鐘以外的東西，方便測；自動動作只准往回退 |
| `kosto/longhist.py` | 2013 年起回補，`data_long` 與 Release `kosto-history` | 不能碰 `data/`；先試抓再補 |
| `kosto/tradedays.py` | 不看行情檔的獨立交易日曆 | 2019 年以前是規則，不是逐日核對 |
| `kosto/proof_view.py`、`atlas.py` | 兩個新頁的圖與 3.55 樣式 | 手機與桌面是兩張不同的 SVG（`two`）；深色只改 `VARS` |
| `kosto/history_page.py`、`autopilot_page.py` | 「歷史驗效」「自動驗效」 | 沒有真實盲走以前，逐日盲走那一頁寫明等資料 |
| `verification/rc21_real.py` | 不匯入 kosto 的重算 | 改 `rc21_legacy.py` 的口徑時，這支要獨立改一次 |
| `verification/rc21_weights.py` | 每條線的權重與真實單因子證據 | 權重直接讀程式 |

## 容易踩到的地方

- 正式資料包的 `CLOSE`、`CAP`、`STAGE`、`U` 是「第幾個訊號日」，`R`、`OC` 是「第幾個交易日」，`Q_*` 是最近 500 個交易日。測試用的假資料如果兩個長度一樣，抓不到拿錯；`_ref_open` 就這樣錯了五個版本。
- GitHub 不准流程改流程檔。`autopilot.yml` 要使用者貼一次；`autopilot_workflow_COPY.txt` 必須和它一字不差（有測試）。
- 私人 repo 的免費分鐘有限：回補長歷史不自動開始。
- 兩個工作會同時寫狀態檔：一律走 `autopilot.merge()`，不要整份覆寫。
- 換一次登錄規格（`SPEC_ID`）會強迫整套重跑。舊的九條線保留原規格代號，不要改。
- 24 條真實淨值是看過同一段歷史改出來的。它們是回顧式，不能寫成樣本外。

## 發版順序

和 3.54.0 相同，多跑 `verification/apptest_3550.py`、`verification/rc21_real.py`、`verification/rc21_weights.py`、`docs/v3550/review_rc21/verification/probes21.py`。`scripts/make_release.py v3.49.3` 一定最後做。

## 接下來最值得做的

1. 使用者部署後的第一份真實 `rc21_evidence.zip`：先看 `leak_check.json`，再看八道關卡與 1,000 組隨機籃，不管好壞照寫。
2. `source_probe.json` 寫了各來源最早到哪一年；補完長歷史後看三個完整外層年度。
3. 真實結果如果指向某一種權重，凍結成新代號、從零累積；一次最多一條。
4. 60 筆真實成交校準成本。
