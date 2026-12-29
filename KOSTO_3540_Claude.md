# KOSTO 3.54.0 開發交接（給下一位 AI 或開發者）

基準 3.53.0（封存不要動）；分支 `next/3.54.0`。先讀 [`docs/v3.54.0_protocol.md`](docs/v3.54.0_protocol.md)，再看 [`KOSTO_3530_Claude.md`](KOSTO_3530_Claude.md)、[`KOSTO_3520_Claude.md`](KOSTO_3520_Claude.md) 與 [`KOSTO_3510_Claude.md`](KOSTO_3510_Claude.md)「名稱約定」。

## 一句話

B0 逐位元凍結。這一版蓋了一個場地：全部因子歸零、同一本扣成本的帳、同時對三個對照、整個家族一起校正；每天封存九條線，等真實資料說話。

## 新增的模組

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `kosto/signals20.py` | 35 個新訊號、九個主題、九個大盤指標、缺資料清單 | 新因子一定要加進 `SPEC`、`kosto/families.py`；用今天的產業分類的要列進 `HINDSIGHT` |
| `kosto/rc20_ledger.py` | 逐單帳本 | 買不到留現金，不要換下一名。壓力成本用比例逐日扣，才會在任何窗口都單調 |
| `kosto/rc20_weights.py` | 權重怎麼來；`DEV` 是真實資料定的固定權重 | 改 `DEV` 等於改登錄線，不可以；要換就開新代號 |
| `kosto/rc20_replay.py` | 場地 Arena | `X_postopen` 要 08:25 才看得到，只有 RC20 的 X 設計能用 |
| `kosto/rc20_validate.py` | 內層、外層、家族檢定、PBO | `screen()` 要和 `docs/v3540/review_rc20/rc20.py` 逐欄相同 |
| `kosto/rc20.py` | 整場競賽與各種診斷 | `seen=True` 的參賽者（FIX.DEV）不進外層、不當冠軍 |
| `kosto/rc20_daily.py` | 每天的九條線、預警、提案 | 整套重跑的條件在 `due()`；改 `SPEC_ID` 會強迫重跑 |
| `kosto/breaker.py` | 黃橙紅三級 | 只作用在規格線，不碰現行模型 |
| `kosto/rc20_events.py`、`rc20_snapshot.py`、`rc20_out.py` | 事件與共識介面、涵蓋表、輸出與重算包 | 共識放 `data/import/consensus.csv`，程式蓋首次看到的時間 |
| `kosto/pricetag.py` | 每一檔的成本與晃動 | 公式和帳本同一個；不要另外寫一份 |
| `kosto/arena_page.py`、`arena_view.py` | 「重新競爭」頁 | 圖都是手寫 SVG／HTML，顏色用既有變數 |
| `verification/real_rc20.py` | 真實因子表推估 | 下一份報告進來：換 `SRC`，另存新檔，不要覆寫舊的；兩個窗口都要報 |
| `verification/rc20_recompute.py` | 不匯入 kosto 的重算 | 改帳本規則時，這支要獨立改一次，不要從 `rc20_ledger.py` 抄 |

## 容易踩到的地方

- 合成資料的成績不是績效。畫面與檔案都標「合成」；文件不引用。
- 使用者要求加強籌碼、KOSTO、台美連動。做法是讓它們和別人公平競爭，不是直接加權重；真實資料目前不支持。
- 只看一個窗口會騙人：DEV 在留出期長線 +11.4，往前挪三個月變 0。
- 標籤要「已結清，再隔 5 個交易日」才能用；`Arena.known()` 是唯一的入口。
- 每日研究有沒有真的跑到新的一塊，只有跑完整的 `python cli.py demo` 才知道。版本號沒變時，第二次會跳過。
- `config/research_registry.jsonl` 發版以後只能新增；`tests/test_v3540_daily.py` 核對最後幾列。

## 發版順序

和 3.53.0 相同，多跑 `verification/apptest_3540.py`、`verification/real_rc20.py`、`verification/rc20_recompute.py`。`scripts/make_release.py v3.49.3` 一定最後做。

## 接下來最值得做的

1. 使用者第一次每日研究之後：看 `evidence/rc20/outer.csv`、`leaderboard.csv`、`contribution.csv`、`placebo.csv`，寫真實結果，不管好壞。
2. 真實結果如果指向某一種權重，凍結成新代號，從零累積；一次最多一條。
3. 共識資料來源；60 筆真實成交校準成本；五天報價稽核。
