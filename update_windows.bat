@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist ".venv\kosto_ok" (
  echo 請先執行 start_windows.bat 完成第一次安裝。
  pause
  exit /b 1
)
echo 更新預設觀察池的台股、美股與同類 ETF 日線。自訂名單請在 App 內另行封存。
set "rc=0"
".venv\Scripts\python.exe" daily.py TW --from-watch
if errorlevel 1 set "rc=1"
".venv\Scripts\python.exe" daily.py US --from-watch
if errorlevel 1 set "rc=1"
if "%rc%" == "1" (
  echo 部分市場更新失敗。請查閱錯誤訊息並在 App 檢查資料日期。
) else (
  echo 已寫入日結。請於 App 選擇「重讀日結資料與清除暫存」，查看資料日期及限制。
)
if /i not "%~1"=="--quiet" pause
exit /b %rc%
