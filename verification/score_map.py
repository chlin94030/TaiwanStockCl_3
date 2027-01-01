"""滿分 100 是怎麼換的、整個母池落在哪裡。只用標準函式庫，不匯入本專案。
決策檔裡每一檔有逐因子的相對名次 z（−0.5～+0.5，0＝同池中間）與模型權重 w。原始分數 = Σ w×z；畫面上的分數 = 50 + 100 × 原始分數 ÷ max(1, Σ|w|)。負權重＝那一項越低越好。
同一把尺、只換起點，名次不可能變；這支程式把整個母池重排一次確認。
用法：python -I verification/score_map.py [決策檔.json.gz] [輸出.csv]（預設用隨附的示範決策檔；使用者自己的決策檔在 GitHub Release）"""
import csv
import gzip
import json
import sys
from pathlib import Path

R = Path(__file__).resolve().parents[1]
d = json.load(gzip.open(sys.argv[1] if len(sys.argv) > 1 else R / "docs" / "v3560" / "decision_demo.json.gz"))
q = lambda v, p: sorted(v)[min(len(v) - 1, int(p * len(v)))]                                            # noqa: E731
out = []
for h, x in d["horizons"].items():
    if "halt" in x:
        continue
    w = x["weights"]
    raw = {r["t"]: sum(a * b for a, b in zip(w, r["z"])) for r in x["rows"]}
    c = max(1.0, sum(abs(a) for a in w))
    new = {t: 50 + 100 * v / c for t, v in raw.items()}
    same = sorted(raw, key=lambda t: (-raw[t], t)) == sorted(new, key=lambda t: (-new[t], t))
    top = [round(new[t]) for t in x["picks"]]
    out.append({"期間": {"short": "短線", "mid": "中線", "long": "長線"}[h], "資料": "合成" if d["synthetic"] else "真實", "名單日": x["signal_date"], "母池檔數": len(new), "權重絕對值合計": round(sum(abs(a) for a in w), 4), "最低": round(min(new.values()), 1),
                "第 10 百分位": round(q(new.values(), .1), 1), "中位": round(q(new.values(), .5), 1), "第 90 百分位": round(q(new.values(), .9), 1), "最高": round(max(new.values()), 1), "入選八檔": "、".join(map(str, top)), "名次有沒有變": "沒有" if same else "有"})
if len(sys.argv) > 2:
    with open(sys.argv[2], "w", encoding="utf-8-sig", newline="") as f:
        g = csv.DictWriter(f, list(out[0]))
        g.writeheader()
        g.writerows(out)
for r in out:
    print("｜".join(f"{k} {v}" for k, v in r.items()))
print("例：原始 0.37 → 87，0.36 → 86（使用者 12/30 截圖的長榮、萬海）")
