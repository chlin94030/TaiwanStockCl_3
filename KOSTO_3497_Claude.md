# KOSTO 3.49.7 開發交接（給下一位 AI 或開發者）

基準 3.49.6（`94f8590`）；分支 `next/3.49.7`。先讀 [`docs/v3.49.7_protocol.md`](docs/v3.49.7_protocol.md)，第 1 節是 20 處更正。

## 新增與改寫的模組

| 部分 | 檔案 | 注意 |
|---|---|---|
| 同期 0050 | `kosto/benchwin.py` | 任何「逐份名單對 0050」都要用 `window()`，不要再自己連乘 `BENCH`；`test_a_stock_identical_to_the_index_has_zero_excess_everywhere` 守住 |
| 重播 | `kosto/replay.py`：`check_entry`、`sealed_entries`、`Policy.odd_*`、`matched_bench`、`four_books(b1b=)` | 名單只能依代號配對；不合格就拒收，不代為修補；`books_start` 存在 `auto` 裡 |
| 帳戶與風控 | `kosto/account.py`：`plan`、`life_room`、`Governor`、`feed` | `Governor` 的狀態要用 `state_dict()` 存、`from_dict()` 讀；`seat_min=None` 由費率推 |
| 合併曝險 | `kosto/exposure.py` | ETF 成分不明要算進最壞情況，不能當 0 |
| 修正基準 | `kosto/b1b.py`；資料包 `B1_*` 陣列 | `make()` 不可寫到 B0 的陣列；正式換模仍要走確認池 |
| 研究證據 | `kosto/evidence.py`、`kosto/evidence_page.py` | 參數寫死在檔頭；結果一律是歷史歸因 |
| 首次版本 | `kosto/firstseen.py`；`Store._append` 先呼叫 | 資料在 `data/raw/_first/`，跟著 misc 封裝；舊資料 `backfill=True` |
| 契約 | `kosto/contract.py`：`freeze`、`against_frozen`、`outages`、`load_releases` | R2′ 的停發規則已登錄，不可改；解除寫在 `config/contract_release.jsonl` |
| 跨市場 | `xmarket.label_mask`、`xmarket.new_us_session`、`uslink.universe_at`、`shock.lock_events` | 新的估計都要有「改未來不能改過去」的測試 |
| 消息 | `news.clock_of`、`news.material_status` | 空表不代表沒有公告 |
| 成交閉環 | `kosto/broker.py` | 不存檔、不上傳；含個資欄位拒收 |
| 首頁 | `app.today_status`、`why_section`、`risk_section`；`kosto/frontpage.py` | 美股沒有通過驗證就不列名單 |

## 每次改動前後要跑

```bash
python -W error -m pytest -W error tests verification
python verification/reproduce.py
git worktree add /tmp/base 94f8590 && python verification/b0_equivalence.py /tmp/base
python verification/apptest_3497.py
```

## 還沒做到

真實資料上的 B1b 與證據表、五個完整實際交易日、券商成交、歷年產業分類與初版財報。逐項條件見協定第 9 節。
