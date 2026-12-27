# KOSTO 3.49.8 開發交接（給下一位 AI 或開發者）

基準 3.49.7（標籤 `v3.49.7`）；分支 `next/3.49.8`。先讀 [`docs/v3.49.8_protocol.md`](docs/v3.49.8_protocol.md)，第 1 節是 20 處更正。

## 新增與改寫的模組

| 部分 | 檔案 | 注意 |
|---|---|---|
| 逐席記帳 | `kosto/seatbook.py` | 名單報酬只能從這裡算；缺席留現金、權重不重分配；`comparable` 為真才進正式統計 |
| 資料狀態 | `kosto/states.py` | 沒資料、真的是 0、不能融資、停牌、來源缺檔要分開；不要再用 `fillna(0)` |
| 修正基準 | `kosto/b1c.py`；資料包 `B1C_*`、`X_BUY`、`X_SELL` | `make()` 回傳新的資料包，不可寫到 B0 的陣列；`STEPS` 順序固定 |
| 研究候選 | `kosto/extra.py`；資料包 `X1_U`、`X_AGE` | 覆蓋不到六成不產生；集保公布後再延 3 天 |
| 證據第二組 | `kosto/evidence2.py` | 斜率、分攤、增量、籌碼、母池配對、短線標籤；一律是歷史歸因 |
| 影子線封存 | `kosto/shadow.py` | 23:00 後且資料定版才算正式；已封存不可改；比較只用封存 |
| 停用與試行 | `kosto/verdicts.py` | 門檻寫死；沒有證據＝0；`trials()` 從登錄表＋歷史表算次數 |
| 因子總表 | `kosto/catalog.py`、`verification/factor_table.py` | 新增因子、訊號、影子線都要登記，否則 `test_v3498_catalog.py` 會失敗 |
| 盤前封存 | `kosto/gapcast.py`；`cli.py morning`；`morning.yml` | 同一天只認第一份合格的；`study()` 是開盤後能不能賺 |
| 對帳 | `kosto/broker.py`：`sealed_plan`、`sealed_check` | 沒有正式封存就拒絕，不用回算代替；不存檔、不上傳 |
| 頁面 | `kosto/govern_page.py` | 只讀每日研究存好的結果 |

## 每次改動前後要跑

```bash
python -W error -m pytest -W error tests verification
python verification/reproduce.py
git worktree add /tmp/base v3.49.7 && python verification/b0_equivalence.py /tmp/base
python verification/apptest_3498.py
python verification/factor_table.py          # 改了因子或設定之後重新產生總表
```

## 還沒做到

真實成交、五個完整實際交易日、中線第 2 份不重疊名單、資產負債表與現金流量表入庫、歷年產業改類。逐項條件見協定第 8 節。
