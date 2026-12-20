# KOSTO 3.49.3 開發交接（給下一位 AI 或開發者）

基準 3.49.2（`5c13639`）；分支 `next/3.49.3`。先讀 [`docs/v3.49.3_protocol.md`](docs/v3.49.3_protocol.md)（設計語言與修正），
再讀 [`KOSTO_3492_Claude.md`](KOSTO_3492_Claude.md)、[`KOSTO_3491_Claude.md`](KOSTO_3491_Claude.md)（結構與規矩沿用）。

## 這版改了哪裡

| 部分 | 檔案 | 注意 |
|---|---|---|
| 雜誌風版面層 | `kosto/ui.py` 的 `CSS_BODY` 最後一段「v3.49.3 明亮雜誌風」 | **必須留在最後**（測試檢查），才蓋得過 v3.31～v3.35 各層；顏色只用 CSS 變數 |
| 色盤 | `kosto/ui.py` 的 `PALETTE`（兩套都新增 `ink/ok/warn/bad/off`） | 淺色與深色的 CSS 結構必須相同（`ui.css(False).count("{") == ui.css(True).count("{")`） |
| 燈號色 | `ui.light`、`ui.status_color`（CSS 變數）、`ui.status_hex`（SVG／Plotly 用色碼）、`loop_page.LIGHT` | 新程式的燈號一律用這兩個函式；**不要再用 `#16a35f`／`#f0464b` 表示狀態**（那是漲跌色） |
| 主題 | `.streamlit/config.toml`、`streamlit_config_COPY.txt`：`base = "light"` | `app._is_dark()` 讀這個設定決定色盤 |
| 圖表 | `kosto/charts.py`：`THEME[False]` 紙色、模板色盤不含紅綠 | 各圖仍各自設背景與格線 |
| 時點來源徽章 | `app.seal_badge()`，接在刊頭「研究資料日」後 | 讀 `RES["loop"]` 的 `role` 與 `seal.kind` |
| 資料日 | `app.py`：`RDAY` 預設、`data_dates` 預設、產業鏈地圖與事件後至今的「資料到」 | 一律 `data_day(B)` |
| 成本口徑 | `config/default.yaml` 註記、`kosto/vreport.py` README | 程式不變 |

## 驗收

```bash
python -W error -m pytest -W error -q tests verification
cd mobile && node scripts/tests.mjs && cd ..
python verification/compare_mobile.py && python verification/compare_edges.py && python verification/compare_details.py
for v in 348 349 3491 3492 3493; do python verification/apptest_$v.py; done
```

截圖：用示範資料啟動（`st.session_state["demo"]=True`）後以 Playwright 1440 寬拍整頁；`docs/v3493/shots/` 有首頁、今日選股、綜合評分與首頁前後對照。

## 規矩（沿用，另加一條）

* 不改正式模型 B0、綜合分、`comp-decide-348`、R2′、行動版帳本；前瞻紀錄只能追加或封存前同日更新。
* **外觀只動 CSS 與顏色函式**，不改任何計算或文字判斷；新增元件請沿用 `kq-` 類別與 CSS 變數，深淺色要同一套規則。

## 待做

1. 使用者端：對照 GitHub Actions 紀錄，查 12-18 之後名單日回到 12-15 的原因（見 3.49.2）。
2. 行動版若也要雜誌風：另開一版，改完需重新部署行動版網址並重跑跨端比對。
3. 審查意見中的研究工作（P1 四步重播、事件式帳本與 tick 日曆、零股執行模型、Job 拆分、κ 校準、長線版 R2′、差異條、晨間摘要圖）不變。
