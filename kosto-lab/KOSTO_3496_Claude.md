# KOSTO 3.49.6 開發交接（給下一位 AI 或開發者）

基準 3.49.5（`126e8f4`）；分支 `next/3.49.6`。先讀 [`docs/v3.49.6_protocol.md`](docs/v3.49.6_protocol.md)，第 1 節是上一版的 18 處錯誤。

## 模組

| 部分 | 檔案 | 注意 |
|---|---|---|
| 交易帳 | `kosto/books.py`：`Books`、`Fees`、`State`、`reconcile` | 金額是整數分；狀態只能由事件重算；改規則前先看 `test_accounting_identity_over_1500_random_histories` 與 `test_identity_check_has_teeth` |
| 重播 | `kosto/replay.py`：`Market`、`Policy`、`replay`、`bench_replay`、`compare`、`stress`、`four_books` | `test_replay_plan_never_uses_future_prices` 守住無前視；不要把 B0R 叫做 B1b |
| 成本試算 | `kosto/ledger.py` | 只剩公式，不是帳 |
| 報價規則 | `kosto/quoteverdict.py`（`verdict`、`TradeTracker`、`divergence`） | 門檻改動要同步 `docs/v3496/verdict_vectors.json` 與 `verification/independent_audit.py`（兩邊各寫一份是刻意的） |
| 提示出口 | `intraday.gate`、`app.prompt`、`app.log_lit`、`ui.expiring` | 任何買進提示都要走這裡；`test_all_buy_prompts_go_through_one_gate` |
| 紀錄 | `kosto/rawlog.py`、`kosto/quote_guard.py` | `KOSTO_MONITOR=1` 才開；只存本機 |
| 來源 | `kosto/netsafe.py`：`source_ok`、`guard`；`config/sources.json` | 新增對外連線一定要先登記並加 `guard` |
| 帳戶 | `kosto/account.py` | 設定值尚未用真實資料驗證 |
| 治理 | `kosto/governance.py`、`kosto/watch.py` | 每條消融線只動一層；登錄表只能追加 |
| 契約 | `kosto/contract.py` | 停發規則在 `r349.contract`，已預先登錄，不改 |
| 決策檔 | `kosto/decisionfile.py`、`verification/verify_decision.py` | 每日研究寫到 `artifacts/decisions/`，並收進 report.zip |
| 時間戳 | `kosto/anchor.py` | 預設不連線；要使用者設 `KOSTO_TSA_URL` |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
for v in 348 349 3491 3492 3493 3494 3495 3496; do python verification/apptest_$v.py; done
git worktree add /tmp/base 126e8f4 && python verification/b0_equivalence.py /tmp/base
python3 verification/e2e_quotes.py --python <裝有 streamlit 的 python> --faketime <libfaketime.so.1>
gcc -O3 -march=native -ffast-math -fopenmp verification/qs/qs_calibrate.c -o qs -lm && ./qs cal 1000000 20261222
```

## 待做（需要真實資料或使用者決定）

連續五個交易日的真實報價紀錄；第一批封存中線名單 2027-01-22 到期後的四帳日結；去識別化券商對帳單；B1b（歷年股票池、產業與資料可得時點）；時間戳機構的選擇；Yahoo 是否繼續用於每日研究。
