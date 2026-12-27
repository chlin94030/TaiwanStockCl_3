#!/usr/bin/env python3
"""v3.51.0（RC17 工單 05）：美股第五、六輪「訊號日鎖名」前後對照 → docs/v3510/us_universe_bridge.csv。

    python verification/us_bridge.py          # 只讀已存的結果（kosto/data/us_round5.json、us_round6.json 與 3.50.0 的原始檔），不重抓資料
重新計算要先跑 scripts/us_round5.py、scripts/us_round6.py --cache <資料夾>。"""
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CMP = {"RS120": "t_rs120", "MOM120x20": "t_mom120x20", "HIGH252": "t_high252", "LOWIDIO": "t_lowidio"}


def rows() -> list[dict]:
    out = []
    for k in (5, 6):
        new = json.loads((ROOT / "kosto" / "data" / f"us_round{k}.json").read_text(encoding="utf-8"))
        old = {(r["factor"], r["H"]): r for r in json.loads((ROOT / "docs" / "v3510" / "real" / f"us_round{k}_v3.50.0.json").read_text(encoding="utf-8"))["factors"]}
        for r in new["factors"]:
            a, b = r["全期"], old[(r["factor"], r["H"])]["全期"]
            tie = a["swap"] - a["miss"]
            out.append({"輪": k, "因子": r["factor"], "台股代號": r.get("tw") or CMP[r["factor"]], "持有天數": r["H"], "訊號日數": a["dates"], "平均母池": a["pool"], "平均前一成": a["front"],
                        "進場缺開盤價（席）": a["miss"], "出場用最後收盤（席）": a["last"], "資金覆蓋": a["cover"], "舊算法換進來的席位": a["swap"], "其中來自同分全收": max(tie, 0),
                        "前一成減母池_3.50.0": b["top"], "前一成減母池_鎖名後": a["top"], "差": round(a["top"] - b["top"], 5), "90%下": a["lo"], "90%上": a["hi"], "缺席位最壞": a["worst"], "缺席位最好": a["best"],
                        "費後減SPY_美元": a["net_usd"], "美元下": a["net_usd_lo"], "美元上": a["net_usd_hi"], "費後減SPY_台幣": a["net_twd"], "台幣下": a["net_twd_lo"], "台幣上": a["net_twd_hi"],
                        "支持_3.50.0": old[(r["factor"], r["H"])]["support"], "支持_鎖名後": r["support"], "代理測試的差異": r.get("proxy", "公式相同；報酬扣 30% 股息稅")})
    return out


if __name__ == "__main__":
    t = pd.DataFrame(rows())
    t.to_csv(ROOT / "docs" / "v3510" / "us_universe_bridge.csv", index=False, encoding="utf-8-sig")
    print(len(t), "列；鎖名前後最大差", f"{t['差'].abs().max():.3%}", "；支持變化", int((t["支持_3.50.0"] != t["支持_鎖名後"]).sum()), "；費後贏 SPY 且下緣大於 0 的", int((t["美元下"] > 0).sum()))
