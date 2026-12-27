# KOSTO 3.49.5 開發交接（給下一位 AI 或開發者）

基準 3.49.4（`43d8357`）；分支 `next/3.49.5`。先讀 [`docs/v3.49.5_protocol.md`](docs/v3.49.5_protocol.md)（RC12 逐項回應），
再讀 3.49.4／3.49.3／3.49.2／3.49.1 的交接文件。

## 這版新增

| 部分 | 檔案 | 注意 |
|---|---|---|
| 交易與費稅帳 | `kosto/ledger.py`：`CostModel`、`ratio_return`、`batch_cost`、`fit_order_size`、`Ledger`、`daily_prices`、`replay` | 手續費整數無條件捨去、整股／零股各自低消；外部資金用時間加權；重播只交易差量 |
| 重播工具 | `scripts/replay_b1b.py` | 預設只用封存名單；`--all` 的結果只能標為重播 |
| 報價判斷 | `kosto/quoteverdict.py`（`stamps`、`verdict`、`same_event_conflict`）；`intraday._apply_verdict` | **所有顯示與操作都走這一個判斷**；門檻改動要同步更新 `docs/v3495/verdict_vectors.json` |
| 來源 | `feeds.make_feeds` 預設只有富果；`Retry-After`；`QuoteHub._pick`（比成交時間）、`request(focus=True)`、`observe` | 證交所常數（2 個／6 秒、80 檔、退避 20→…）有舊測試鎖住 |
| 監測 | `kosto/quote_guard.py`：`grid`、`Monitor`、`metrics`、`grid_gaps`、`replay_thresholds` | 錯誤亮燈用獨立規則複算 |
| 結構與對帳 | `kosto/structure.py`；`forward.formal_counts`；`r349.weight_diag`；`loop.pool_members`（封進雜湊鏈） | 只做診斷 |
| 探索線 | `watch.W21`、`W22`；登錄表追加 | 每次只改一處 |
| App | `research_stale`、`evidence_legend`、`monitor_section`、`structure_section` | 不新增頁面 |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
for v in 348 349 3491 3492 3493 3494 3495; do python verification/apptest_$v.py; done
```

## 待做（需要真實資料）

見協定第 13 節：第一批封存名單到期後的四本帳（約 2027-01-22 之後）、券商逐日對帳、盤中 5 個交易日實測、歷史下市股母池、QS 正式校準。
