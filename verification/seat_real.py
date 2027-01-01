"""名單裡分數高的那幾檔，後來有沒有比較好？用使用者 12/24 驗效報告的真實逐席紀錄算，不匯入本專案。
分數本身沒有留在那份報告裡，留下的是席次：第 1 席＝當天總分最高。換成滿分 100 只是同一個數字換起點，席次完全一樣，所以這裡看席次就夠。
注意：名單每天一份，抱 5 或 20 天，份數彼此重疊；大多是重建的名單（不是事前封存），只能描述，不能當放行證據。
用法：python -I verification/seat_real.py [輸出.csv]"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
s = pd.read_csv(R / "docs" / "v3520" / "real" / "seats_1224.csv", encoding="utf-8-sig", dtype={"ticker": str})
m = s[s["matured"].astype(bool) & s["comparable"].astype(bool) & s["excess"].notna()]
rows = []
for h, zh, gap in (("short", "短線 5 日", 5), ("mid", "中線 20 日", 20)):
    g = m[m["h"] == h]
    p = g.pivot(index="date", columns="seat", values="excess").sort_index()
    for k in p:
        rows.append({"期間": zh, "看什麼": f"第 {k} 席", "名單份數": int(p[k].notna().sum()), "平均比 0050 多（%）": round(100 * p[k].mean(), 2), "贏 0050 的比例（%）": round(100 * (p[k] > 0).mean(), 1)})
    d = p[[1, 2, 3, 4]].mean(axis=1) - p[[5, 6, 7, 8]].mean(axis=1)
    ic = [-np.corrcoef(np.arange(1, 9), r.rank())[0, 1] for _, r in p.dropna().iterrows()]
    n = 1 + (len(p) - 1) // (gap + 1)                                                                    # 出場那天也算重疊，和 App 同口徑
    rows += [{"期間": zh, "看什麼": "前四席減後四席", "名單份數": len(p), "平均比 0050 多（%）": round(100 * d.mean(), 2), "贏 0050 的比例（%）": round(100 * (d > 0).mean(), 1)},
             {"期間": zh, "看什麼": f"名次相關（1＝分數越高後來越好；不重疊只有 {n} 份）", "名單份數": len(ic), "平均比 0050 多（%）": round(float(np.mean(ic)), 3), "贏 0050 的比例（%）": round(100 * float(np.mean(np.array(ic) > 0)), 1)}]
t = pd.DataFrame(rows)
if len(sys.argv) > 1:
    t.to_csv(sys.argv[1], index=False, encoding="utf-8-sig")
print(t.to_string(index=False))
