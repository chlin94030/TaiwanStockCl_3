# KOSTO 3.49.2 開發交接（給下一位 AI 或開發者）

基準 3.49.1（`d003a3d`）；分支 `next/3.49.2`。先讀 [`docs/v3.49.2_protocol.md`](docs/v3.49.2_protocol.md)（真實驗證報告判讀、修正、W18～W20 登錄），
再讀 [`KOSTO_3491_Claude.md`](KOSTO_3491_Claude.md)（結構與規矩沿用）。

## 這版改了哪裡

| 部分 | 檔案 | 注意 |
|---|---|---|
| 資料日 vs 換股日 | `app.py` 的 `data_day()`；`kosto/vstatus.py` 的 `status(..., signal_date=)` | **「資料是否落後」一律用 `B.days[-1]`**；`B.sig_dates[-1]` 只代表名單日（每 5 個交易日一次，可早 0～4 天）。新程式不要再用 `sig_dates[-1]` 判斷新鮮度 |
| 快取鍵 | `app.py` 的 `vkey()` | 回傳 Variant 全部欄位；`Variant(*vkey(v)) == v` 有測試。Variant 新增欄位時不用改 vkey |
| 前瞻紀錄 | `kosto/tournament.py` 的 `log_picks(st, res, now=)` | 名單日倒退 → 不寫入、記 `st["signal_events"]`；23:00 後且 `data_status.final` → `sealed`，之後同日不覆蓋。`cli.py` 必須先算 `data_status` 再呼叫 `log_picks` |
| 換股排程紀錄 | `cli.py` 的 `data_status()["schedule"]`、`res["data_status"]["signal_regress"]` | 每日研究紀錄印出資料日／名單日／第一個換股日／換股日數 |
| 實績閉環 | `kosto/loop.py`：`make_seal` 的 `data_asof`＝`meta["days"][-1]`、另記 `signal_date`；`heartbeat` 加「換股日倒退」（紅）與「換股排程」 | 倒退時契約不算通過 |
| 驗證報告 | `kosto/vreport.py`：`schedule_info`、`r349_brief`、`loop_brief`；第 11、12 節；新表「換股排程」「R2′影子線」「實績閉環」 | 診斷「換股排程」為最高優先 |
| 影子線 | `kosto/watch.py`：W18（`hyp_blend = growth_blend = anchor = 0`）、`HALVE = {"W19": "t_high252", "W20": "t_lowidio"}` | 只能初篩；`config/research_registry.jsonl` 已追加（只能追加） |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
python verification/apptest_348.py && python verification/apptest_349.py && python verification/apptest_3491.py
```

## 規矩（沿用，另加兩條）

* 不改正式模型 B0、綜合分、`comp-decide-348`、R2′、行動版帳本。
* **前瞻紀錄只能追加或同日（封存前）更新**；任何會改到過去日期紀錄的程式都要先寫協定。
* **報告上的數字先查來源**：3.49.1 以前的「因子健康」權重是錯的，引用時要註明版本。

## 待做（依序）

1. 使用者端：對照 GitHub Actions 紀錄，查 12-18 之後名單日回到 12-15 的原因（資料起點或歷史長度是否變動）。若是起點滾動造成，換股格子應改以固定日曆錨定（要寫協定，會改變 B0 的換股日，屬 B0 變更）。
2. P1 重播時把「三個期間名單重疊」與「2021 貢獻集中」納入組合層檢查（不另設 W 線）。
3. 3.49.1 的待做清單不變（事件式帳本、κ 校準、行動版四分頁等）。
