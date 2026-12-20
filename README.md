> **3.49.3**：電腦版換成明亮雜誌風（紙感底、襯線大標、報紙式刊頭、編輯式表格、底線分頁）；燈號改用藍／琥珀／紫紅，與紅漲綠跌分開；刊頭加「正式封存／收盤試算」徽章；修正其餘把換股日當資料日的標示並寫明成本口徑。模型與行動版不變。規格見 [docs/v3.49.3_protocol.md](docs/v3.49.3_protocol.md)，驗收與截圖見 [docs/v3493/README.md](docs/v3493/README.md)。仍待實證。

> **3.49.2**：依真實驗證報告（資料至 2026-12-18）修正——燈號改用資料日（換股日落後 0～4 天屬正常）、換股日倒退時不覆蓋已公布的前瞻名單、App 與驗證報告的因子權重改為正式模型真正的權重；預先登錄 W18～W20 影子線（初篩）。正式模型不變。規格見 [docs/v3.49.2_protocol.md](docs/v3.49.2_protocol.md)，驗收見 [docs/v3492/README.md](docs/v3492/README.md)。仍待實證。

> **3.49.1**：依同儕審查修正（R-01～R-12）並加入「實績驗效閉環」——每天 23:00 後正式封存＋雜湊鏈、資料停滯提示、前瞻成績榜（獨立批次）、實帳匯入與落差、四級受控調整提案與簽核；推薦組合與帳戶壓力預算改用同一套規則；W 系列降為初篩；R2′ 勘誤 E1 於前瞻起算（12/21）前修正。正式模型不變。規格與查核見 [docs/v3.49.1_protocol.md](docs/v3.49.1_protocol.md)，驗收見 [docs/v3491/README.md](docs/v3491/README.md)。仍待實證。

> **3.49.0**：RC11 規格凍結後的第一個施工版——R2′ 模型以「研究副本」每天並行計算、只記錄不推薦，研究室新增帳戶壓力預算、實帳落差歸因與制度日曆。正式模型與行動版不變。驗收見 [docs/v349/README.md](docs/v349/README.md)，上線見 [docs/v349/上線方式.md](docs/v349/上線方式.md)。仍待實證。

> **3.48.0**：評析 ChatGPT 每日決策後截長補短——綜合分加上「最多 3 檔或空手」的決策層與成交檢查，手機與電腦都有個股現行細節，畫面回到 KOSTO 原樣式。評析見 [docs/v348/模型評析.md](docs/v348/模型評析.md)，驗收見 [docs/v348/README.md](docs/v348/README.md)，使用方式見 [docs/v348/使用指南.md](docs/v348/使用指南.md)。仍待實證。

> **3.47.0（next/verified-daily）**：P0 工項（乾淨重建、資料可用性、逐欄時點、帳號隔離、加密備份、跨端邊界）完成程式與測試，真機與實際來源待現場確認。驗收見 [docs/v347/README.md](docs/v347/README.md)，使用方式見 [docs/v347/使用指南.md](docs/v347/使用指南.md)。

# KOSTO Lab 3.46.0 ｜ 每日決策輔助

[開啟私人行動版](https://kosto-daily-tw-346.workspace-980996.chatgpt.site)　·　[圖文安裝指南](KOSTO_346_iPhone_iPad.pdf)　·　[Claude 開發交接](KOSTO_346_Claude.md)　·　[本版驗收](docs/v346/README.md)

一般使用者在 Safari 登入，加入主畫面後點「更新資料」。自選池提供完整日線的價量研究，附加因子需自行匯入。無 Python 需求。預設示範使用虛擬資料。電腦可直接打開 `KOSTO_346_Offline.html` 在本機試用示範和 CSV。詳見 `mobile/README.md`。

這次從 3.45.0 升級。Python 嚴格測試 554 項通過，另有 19 項行動檢查與 24 組跨端合成比對。前版警告明細見 `docs/v346/warning_counts.csv`。舊帳本請獨立備份，版本識別不同，請勿移植成新策略實績。手機、桌面與離線檔帳本各自獨立。

## 桌面研究版

每日研究版從 3.44.0 的研究程式演進。先用同一份收盤資料排列研究優先順序，再依持股、集中度、成本和資料狀態判斷能否新增模擬部位。每天可以做出「持股優先處理」「值得看」「等資料」「本次不新增」的判斷。

**尚未實證能穩定勝過基準。** 自選日線只涵蓋選取的標的。盤中是候選報價檢查，正式排名使用完整日線。程式沒有券商下單功能。

![手機畫面，為教學資料](docs/daily/mobile.png)

## 桌面研究版第一次使用

解壓至新資料夾，保留舊版及資料備份。建議使用 Python 3.12，首次安裝需連網。Windows 開啟 `start_windows.bat`，macOS 開啟 `start_mac.command`。第一次下載套件可能較久。工作視窗須保持開啟。本機網址為 [127.0.0.1:8501](http://127.0.0.1:8501)。

若無法直接開啟，請在含 `app.py` 的目錄執行下列指令。

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
$env:KOSTO_LOCAL_DESK = "1"
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --global.developmentMode false
```

**macOS 或 Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
KOSTO_LOCAL_DESK=1 .venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --global.developmentMode false
```

僅在自己的電腦啟用 `KOSTO_LOCAL_DESK=1`。多人共用的伺服器請勿啟用，避免訪客寫入同一個檔案。手機可透過另行部署、有存取控管的 Streamlit 服務使用。本機啟動預設只綁定電腦本身。

## 每天的使用順序

| 時點 | 到哪裡 | 怎麼判斷 |
|---|---|---|
| 收盤資料齊備後 | 資料來源與更新 → 市場 | 先核對交易日、收盤日期、資料來源、失敗代碼與目前模型。市場、期間及 ETF 類別分開看 |
| 決定優先順序前 | 組合 | 套用資金、實際持股與風險上限。公告未查清或財報風險高，可自行暫停個別公司 |
| 快速檢視 | 今日 | 優先看持股警示，再看至多三檔及第 1 名可能被排除的原因。有兩次合格封存後看入選、退出與分數差異 |
| 核對個別標的 | 找標的 → 查看依據與限制 | 分辨正負貢獻、缺因子、短期乖離、60 日線及追價觀察上限。分數是相對位置 |
| 下次開盤以前 | 資料來源與更新 → 封存今日並結算到期名單 | 本機模式保存原始研究名單，不含持股和人工暫停。每日同一規則首次合格版本才計入，補登歷史不算前瞻 |
| 盤中 | 啟用每 45 秒查詢 → 市場 | 台股檢查成交時間、雙邊報價、鎖價與價差。美股公開分鐘線僅供觀察。輪詢頻率不代表資料保證新鮮 |
| 每週檢查 | 驗效 | 查到期缺資料、持有期互不重疊的選股批次、費後超額、成本加倍及對照組。沒有足夠證據時維持模擬新增零股 |

首次可點「開啟離線教學」。退出時點「重讀日結資料與清除暫存」。示範亦提供 [個股 CSV](docs/daily/DEMO_TW.csv) 和 [ETF CSV](docs/daily/DEMO_TW_ETF.csv)，內含 `synthetic=1`，不採計為正式紀錄。程式無法自動證明任意匯入檔的真實性。

## 選一種資料與日結方式

| 方式 | 操作 | 保存位置 |
|---|---|---|
| 本機自訂 | 每個市場分別自選代碼或上傳 CSV，按「封存今日並結算到期名單」。每次重新下載要核對名單與年數 | `artifacts/desk-市場.json.gz`，ETF 市場名另加 `_ETF` |
| 本機預設池 | 執行 `update_windows.bat` 或 `update_mac.command`。只下載內建預設池。更新後重讀，若有多份檔案請選對日結檔 | `artifacts/watch-TW.json.gz` 及 `watch-US.json.gz` |
| 整合原版建庫 | 使用自己信任的本機資料包及 `daily.py` 或已附的 GitHub Actions 程序 | `artifacts/daily-TW.json.gz` 及 `daily-US.json.gz` |
| 互動試看 | 只看自選日線、CSV、原始建庫檔，未按封存 | 只在本次連線使用，不累積前瞻 |

自選預設下載 5 年，可選 10 或 18 年。取決於上市時間及來源，下載範圍不等於實際歷史長度。台股上櫃請用 `.TWO`。每日選用相同的市場、資料來源、清單、期間、歷史長度與成本，才有可比的紀錄。使用操作介面與命令列時，請勿輪流寫入不同的帳本後合併績效。

## 帳戶部位怎麼填

以下只示範格式，數字均為假設。選定單一幣別，將完整資產換算成市值百分比，數字不用百分號。

```text
2330,6,半導體
TSM,2,半導體
0050,15,基金,ETF
```

若某檔虛擬 ETF 有兩筆持股，成分輸入格式如下。要試算新增 ETF 時，須填該檔完整可核對的持股。現金、衍生品或殘餘比例無法辨識時，維持研究模式，勿捏造補至 100%。

```text
ETF01,AAA,40,資訊科技
ETF01,BBB,60,金融
```

「重大事件暫停新增」輸入 `2330,待核對重大公告`。暫停只影響這次連線的個人情境，未自動抓取公告或評估消息真偽。請自行更新。帳戶及事件依台、美幣別情境分開，跨市場持股需在各情境納入並統一產業名稱。模型不會同步交易帳戶。

「匯出決策與來源紀錄」可下載完整判斷明細或排名。JSON 含推算股數、持股警示及可能的個人註記，請留在私人空間。帳本不保存個人部位。定期備份 `artifacts`，切勿把私人檔案提交至公開倉庫。

## 自動更新與驗效

以下假設已在本機虛擬環境。常態使用可透過工作排程器或 cron 設定，工作目錄指定專案根目錄，直指該環境的 Python。台北時間可試設台股 18:30、美股週二至週六 07:30，若原始資料仍未齊，請在下次開盤前重跑。排程依當地曆及供應商到檔情況調整。此版本未替使用者安裝排程。

```bash
python daily.py TW --from-watch
python daily.py US --from-watch
python daily.py TW --file private/tw_daily.csv
python daily.py US --file private/us_etf.csv --etf
```

自選預設池可另加 `--years 10` 或 `--years 18`，建議獨立保存。`--bp` 可設定來回總成本基點，`--price-only` 是純價量對照。`--dest` 指定其他日結檔供離線研究，主畫面只自動讀取約定檔名。CSV 命令列預設存 `artifacts/import-市場.json.gz`。

原計畫的 `.github/workflows/pipeline.yml` 與 `us.yml` 已接上日結，取得舊檔、結算、驗證後更新 `kosto-research` 的日報。需要自行部署至有適當權限的受控儲存庫並確認資料使用權限。若要啟用雲端，先核對觸發條件，部分流程會在推送或排程時執行並發布至該儲存庫的 Release。請勿將持股、私人名單、憑證或受限資料發布。本次沒有執行這些 GitHub 發布工作。舊版建庫操作可查 [封存說明](docs/daily/README_v344.md)，舊版策略績效不可套用到此頁。

## 深入閱讀

- [計分、驗效、資料格式與限制](docs/daily/METHOD.md)
- [3.45 歷史測試與已知限制](docs/daily/QA.md)
- [桌面畫面](docs/daily/desktop.png) 和 [個股說明](docs/daily/detail.png)
- [權重設定](config/daily/priors.json) 與 [舊因子研究分工表](docs/daily/factor_actions.csv)

從「資料來源與更新」可開啟舊版研究工具。需要回到新版時，按「返回每日決策」。
