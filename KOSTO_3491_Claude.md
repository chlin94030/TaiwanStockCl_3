# KOSTO 3.49.1 開發交接（給下一位 AI 或開發者）

基準 3.49.0；分支 `next/3.49.1`。先讀 [`docs/v3.49.1_protocol.md`](docs/v3.49.1_protocol.md)（同儕審查回覆、勘誤 E1、實績閉環）、
[`docs/v3491/README.md`](docs/v3491/README.md)（驗收），再讀 RC11（`docs/v3.49_protocol.md`）。

## 結構

| 部分 | 檔案 | 注意 |
|---|---|---|
| R2′ 勘誤 E1 | `kosto/r349.py`（`SPEC = "r2p-rc11-e1"`）、`kosto/factors.py` 末段 `f_bp_rc11` | 正常 500 檔母池下與 RC11 相同；改任何一項＝改 R2′ 定義，要新規格識別碼與新起算日 |
| 帳戶引擎 | `r349.mix_stress / required_L / fit_mix_to_L / forced_sell_path / effective_cost` | 推薦組合（K4…）與 L 用同一套公式；中線、0050 用設定檔的歷史回撤 |
| 決策層 3.49.1 | `kosto/compdecide.py` 的 `Rules`、`R348`（預設，不變）、`R3491` | 舊測試要求 `CD.run(B)` 仍是 3.48；3.49.1 以 `rules=CD.R3491` 呼叫 |
| W 初篩 | `kosto/watch.py`（`verdict` 文字、`W17`、`wait_since`） | W 線只能初篩，不能單獨換模 |
| 前瞻獨立批次 | `kosto/forward.py` 的 `independent`、`kosto/vstatus.py` | — |
| 實績閉環 | `kosto/loop.py`、`kosto/loop_page.py`；`cli.py` 的 `loop.daily` | 只記錄、只提示；鏈存在 `res["auto"]["seals"]` |
| 登錄表與簽核 | `config/research_registry.jsonl`（只能追加）、`config/signoff.yaml` | 改寫既有一行 → 燈號轉紅 |
| 畫面 | `app.py`：研究室第 8 分頁「🔁 實績閉環」（`?tab=loop`）、`account_ctx`、`decide3491_block`、頂端停滯提示、「我有 X 元」的 L 調整 | **不得新增頁面**（維持 21 頁） |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
python verification/apptest_348.py && python verification/apptest_349.py && python verification/apptest_3491.py
```

## 規矩（沿用 3.49）

* 不改正式模型 B0、綜合分、`comp-decide-348`、行動版帳本。
* R2′ 只修測試抓到的錯誤；新點子進 3.50 挑戰槽。
* 閉環只提示：不自動換模、不自動改成本參數；B／C／D 級都要在 `config/signoff.yaml` 簽核。
* 實帳 CSV 只在 App 內處理，不寫檔、不上傳。
* 不用 scipy（t 分位數用 `compdecide.t_ppf`）。

## 待做（依序）

1. P0 收尾：事件式帳本與整股零股分帳、費率表版本化、11 條登錄線與歸因副本、Job 拆分、長線版 R2′（另訂起算日）。
2. P1：B0 → B1a → B1b 四步重播（含最低手續費、負淨值欄位、存活者稽核）；臨界值每格 100 萬次；κ 校準；歷史變體補登與 DSR／PBO。
3. P2：行動版四分頁與停滯橫幅。
