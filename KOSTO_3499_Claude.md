# KOSTO 3.49.9 開發交接（給下一位 AI 或開發者）

基準 3.49.8（標籤 `v3.49.8`）；分支 `next/3.49.9`。先讀 [`docs/v3.49.9_protocol.md`](docs/v3.49.9_protocol.md)，第 2 節是 22 處更正、第 6 節是版面規矩。

## 新增與改寫的模組

| 部分 | 檔案 | 注意 |
|---|---|---|
| 照名單操作 | `kosto/livecheck.py`：`tranche_nav` | 對外只講 `net`（兩邊都扣成本、名次權重）；批次內不再平衡 |
| 區間 | `kosto/evidence.py`：`block_ci(…, overlap=True)` | 相鄰名單持有期重疊時一定要給 `overlap=True`，block 填重疊份數；不要再自己寫自助法 |
| 停用與試行 | `kosto/verdicts.py`、`verification/rule_power.py` | 改門檻後要重跑 `rule_power.py`，否則測試會失敗 |
| 前瞻紀錄保全 | `kosto/vault.py`；`cli.py`：`load_prev`、`save_results`、`publish_vault` | 任何會累積的檔案都要分清「沒有」和「讀不到」；用 `bring`／`carry` |
| 公布時點 | `sources/official.py`：`revenue_due`、`EXTENDED_*`；`panel.day_after_deadline`；`extra.report_due` | 新的展延公告：未來的月份放 `EXTENDED_FUTURE`（B0 會用到），過去的放 `EXTENDED_PAST`（只有 B1c） |
| 修正基準 | `kosto/b1c.py`：`REVENUE`、`FOREIGN` | 新增修正因子時，`bundle.py` 的 `names` 要一起加；有測試擋 |
| 因子前一成 | `kosto/evidence2.py`：`tops` | 只列出來，不改權重 |
| 美股 | `kosto/us/forward.py`、`scripts/us_round5.py`、`kosto/data/us_round5.json` | 結算規矩和台股相同；第五輪要重跑需下載約 245 MB |
| 版面 | `kosto/mag.py`（規矩寫在檔頭）、`kosto/plates.py`（插圖與圖版）、`kosto/openers.py`（每頁標題與前言）、`static/archivo.woff2` | 新頁面要在 `openers.PAGES` 加一筆並畫一個場景，否則測試失敗；顏色用 CSS 變數（`--up`、`--dn` 只給漲跌，`--ok`、`--warn`、`--bad` 給燈號），深色主題才會對；不放表情符號、圓角方框 |
| 研究短評 | `kosto/note.py`；`app.py`：`_note_card`、`stock_note`、`note_section` | 只能寫資料包裡有的數字；沒有就不寫。不給目標價 |
| 因子總表 | `kosto/catalog.py`：`_HIST`、`history_to_id` | 每次登錄新版本，要讓它對到總表的一項；有測試擋 |
| 演練 | `verification/upgrade_drill.py`、`verification/ui_width.py` | 改頁面或結果欄位後都要跑 |

## 每次改動前後要跑

```bash
python -W error -m pytest -W error tests verification
python verification/reproduce.py
git worktree add /tmp/base v3.49.8 && python verification/b0_equivalence.py /tmp/base
python verification/apptest_3499.py
python verification/upgrade_drill.py --old <舊版 artifacts>
python verification/factor_table.py
```

## 還沒做到

真實成交、五個完整實際交易日、中線第 2 份不重疊名單、現金流量表入庫、歷年產業改類、實體手機測試、不是作者的人試用版面。動能假說在美股沒有重現，等 W21、EV8、EQ4 的前瞻結果。
