# KOSTO 3.58.0 開發交接（給下一位 AI 或開發者）

基準 3.57.0；分支 `next/3.58.0`。先看 [`docs/v3.58.0_notes.md`](docs/v3.58.0_notes.md)、[`docs/v3.58.0_protocol.md`](docs/v3.58.0_protocol.md)、[`docs/v3580/corrections_all.csv`](docs/v3580/corrections_all.csv)，再看 [`KOSTO_3570_Claude.md`](KOSTO_3570_Claude.md)。B0 逐位元不變；新增一條登錄線 `R23-M`；上限仍是 0%。

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `verification/real_store.py` → `real_lab.py` → `real_pack.py` | 用公開的官方逐日資料重建母池、跑每一條線、整理成 App 讀的 `kosto/data/real358.json` | 原始資料註明僅供研究，不放進專案。順序與指令在各檔開頭；bundle 一次要 4.6 GB，不要同時跑 |
| `kosto/rc21_walk.py Fwd` | 每一席六種狀態；0050 對齊每一席真正的出場日 | 賣不掉＝NaN，不是 0；不同檔數（K）各算一份 |
| `kosto/rc21_stats.py` | 同分平均名次、區塊不縮、依實際出場算不重疊 | 有效區塊不到 5 個只回平均，用之前先看 `lo` 在不在 |
| `kosto/rc20_weights.py R23、SHAPE23` | R23-M：12 檔、扣掉 0050 以後相關 0.5 以上最多 2 檔 | 規格指紋含檔數與相關上限，改了要用新代號 |
| `kosto/autopilot.py track_ok、hindsight_in` | 升級六關：同一條路徑、四處指紋、不准用今天的產業分類 | 只能更嚴，不能放寬 |
| `kosto/duty.py` | 應跑台帳；看門狗每小時記一次 | 完成時間＝第一次看到的時間；開盤後才補的封存算漏 |
| `kosto/whole.py` | 三份名單合成一個帳戶 | 上限寫死在 `LIMIT`；目前只在畫面擋，逐單引擎還沒有整戶上限 |
| `kosto/today.py` | 首頁第一張卡 | 文字只講狀態，不用股票當標題；全部讀 `cap_state()` |
| `kosto/pulse.py focus、slots` | 族群進退場、三個固定位置 | 只用當天以前的名次 |
| `kosto/place.py four` | 我的股票：四格 | 上下游是人工整理的一般關係，畫面一定要寫 |
| `kosto/us/etfview.py`、`scripts/us_round8.py` | 美股 ETF 第一屏 | 規則 0／7 通過，只放歷史比較 |
| `kosto/real_view.py` | 歷史驗效 → 真實歷史重跑 | 數字都從 `real358.json` 來，測試會和 `docs/v3580/*.csv` 對 |

不要做的事：打開 2016～2018 第二次去挑新的權重（已經看過了，下一次只能拿來描述）；把 X-M、X-L 登錄進去；用設計段的成績說某條線「有效」。
