#!/bin/bash
cd "$(dirname "$0")" || exit 1
if [ ! -x ".venv/bin/python" ] || [ ! -f ".venv/kosto_ok" ]; then
  echo "請先執行 start_mac.command 完成第一次安裝。"
  read -r -p "按 Enter 結束"; exit 1
fi
echo "更新預設觀察池的台股、美股與同類 ETF 日線。自訂名單請在 App 內另行封存。"
rc=0
.venv/bin/python daily.py TW --from-watch || rc=1
.venv/bin/python daily.py US --from-watch || rc=1
if [ "$rc" -ne 0 ]; then
  echo "部分市場更新失敗。請查閱上方錯誤訊息並在 App 檢查資料日期。"
else
  echo "已寫入日結。請於 App 選擇「重讀日結資料與清除暫存」，查看資料日期及限制。"
fi
if [ -t 0 ]; then read -r -p "按 Enter 結束"; fi
exit $rc
