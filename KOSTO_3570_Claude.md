# KOSTO 3.57.0 開發交接（給下一位 AI 或開發者）

基準 3.56.0；分支 `next/3.57.0`。先看 [`docs/v3.57.0_notes.md`](docs/v3.57.0_notes.md) 和 [`docs/v3.57.0_protocol.md`](docs/v3.57.0_protocol.md)，再看 [`KOSTO_3560_Claude.md`](KOSTO_3560_Claude.md)。B0 逐位元不變；新增六條登錄線 `R22-*`、美股第七輪（36 組 0 通過）。

| 檔案 | 做什麼 | 注意 |
|---|---|---|
| `kosto/keys.py` | 全站的減字規矩：灰色說明超過 46 字自動收成一行；`strip()` 頁首三個重點；`install()` 在 app 啟動時套一次 | 一定要整段看得到的說明，class 加 `keep`。AppTest 找長 `st.caption` 要改看 `at.markdown` |
| `kosto/keys.py chapters`、`app.py more_group` | 一個分頁第一段攤開，後面每一段收成題目：`with KY.chapters("名稱", open=1):` | 認 `ui.section` 的標題；標題包在別的 `with` 或 fragment 裡就不收。新分頁超過兩段就要用。改完跑 `verification/text_budget.py … --tabs` |
| `kosto/priceview.py` | 價位參考：八檔共用一把尺 | 刻度是離現價幾 %；資料過期時 `_picks_body(review=True)` 不給任何價位 |
| `kosto/read.py` | 有刻度的 60 日圖、差的分數扣在哪、分數尺、三份名單對照 | 走勢圖一定要有價格、%、日期；漲跌用紅綠，其他不用 |
| `kosto/scorebook.py` | 以前同樣分數的股票後來怎樣；由 `rc20_daily.lists_today` 寫進 `RES["rc20"]["today"]["book"]` | 用當時的權重算分，不回頭用今天的權重 |
| `kosto/rc20_weights.py R22`、`rc20_daily.py LINES`、`rc21_walk.fresh(max_sector)` | 六條新線與同產業最多 2 檔 | 分組用 `chain.cap_group`，不是官方產業別（來源把上市電子股都寫成「電子工業」） |
| `kosto/us/leaders.py`、`leadview.py`、`data/us_pools.json` | 美股三個指數的龍頭 | 指數成分改了要改 `us_pools.json`；研究結果在 `data/us_round7.json`，用 `scripts/us_round7.py` 重跑 |
| `kosto/slides.py`、`show.py`、`clip.py`、`data/font/` | 開盤報的簡報、播放器、短影片 | 影片只在 `cli.py morning` 畫，放進 `morning.json` 的 `video`；`market_only=True` 不放個股。字型是 Noto 子集，缺字會改用另一套 |
| `kosto/pulse.py`、`hotview.py` | 哪一群現在最熱 | 熱度只用當天以前的資料；`after()` 用今天的成員回算，偏樂觀 |
| `kosto/place.py`、`learn.py` | 我的股票在哪一格、白話說明 | `learn.CELL` 要和 `supply.SUBGROUPS` 一一對應（有測試） |
| `kosto/glyphs.py`、`screenview.py` | 每種策略的示意圖、線型散布圖、綜合分卡片、價位階梯、跌深反彈 | 新增線型要在 `glyphs.body()` 補圖（有測試） |
| `kosto/ask.py` | 「資料怎麼說」 | 答案由因子表的 t 值推，方向會跟著資料翻；不要寫死。`PAST` 是以前加進 8 檔名單的結果，數字照抄協定（有測試），和 t 值相反時一定要寫出來 |

產業鏈頁的網址參數：`?s=代號` 定位、`?g=族群` 全景圖、`?f=族群` 與 `?tab=cyber` 特別分析。線型頁 `?k=線型`。

看產業鏈畫面用的示範資料：`KOSTO_DEMO_CHAIN=1 python cli.py demo --stocks 420`（代號換成產業鏈裡有的公司，數字仍然全部是合成的；沒設就和以前逐位元相同）。

還沒確認的：R22 在真實台股上的成績（要等使用者的第一次每日研究）；GitHub 上畫短影片的時間（本機約 30 秒）。
