這個資料夾的照片全部由 scripts/studio/ 的程式用 Blender（Cycles）自己算繪，沒有使用圖庫、商標、真人或任何公司的產品外觀，可隨本專案自由使用。

s_*.webp  產業靜物（跟著每日名單的族群走）
p_*.webp  每一頁的開版
x_*.webp  去背的木頭玩偶與天氣道具（疊在走勢圖上）
index.json  每張照片的字色、左緣漸層，和玩偶的身體位置

要重算：另開一個環境 pip install bpy，執行 scripts/studio/shoot.py，再用 scripts/studio/pack.py 轉檔。App 執行時不需要 bpy。
