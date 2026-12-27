#!/usr/bin/env python3
"""v3.50.0：把真實驗證報告「因子健康」貼錯列的三欄（ic_1y、t_1y、ic_prev）對回正確的因子。
    python verification/realign_health.py [另一天的「因子健康.csv」]  → docs/v3500/real/factor_health.csv、realign_proof.json
給第二份報告時，另外比對兩份的近一年 IC（隔 5 個交易日，本來就該幾乎一樣）。v3.51.0 起 12/08 的原表也隨附（docs/v3510/real/factor_health_1208_as_exported.csv，只有因子彙總數字），不給參數就用它，任何人都能重做這個比對。
錯在哪裡：research.factor_table() 回傳前依（族、權重）排序，vreport.factor_health() 卻把「資料包因子順序」的陣列直接貼上去（3.36.1～3.49.9）。
為什麼能還原：排序規則是已知而且穩定的（同權重維持原順序），報告裡也有族與權重 → 先重建排序後的位置，第 p 列貼到的就是資料包第 p 個因子的值。
怎麼確認還原正確：留出期包含近一年，兩者的因子間相關應該很高；原表只有 0.04、−0.01、0.09，還原後 0.99、0.95、0.72。"""
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto import catalog as C  # noqa: E402
from kosto import kostolany  # noqa: E402,F401
from kosto.factors import REGISTRY  # noqa: E402

SRC, OUT = ROOT / "docs" / "v3498" / "real" / "factor_health.csv", ROOT / "docs" / "v3500" / "real"
COLS = ("ic_1y", "t_1y", "ic_prev")
CFG = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
OVERLAP = {"short": 1, "mid": 4, "long": 12}                                                              # 持有天數 ÷ 換股間隔；報告裡的 t_1y 三個期間都用 4 折算，這裡一併改正


def realign(g: pd.DataFrame) -> pd.DataFrame:
    g = g.reset_index(drop=True)
    have = set(g["factor"])
    F = [k for k in REGISTRY if k in have]                                                                 # 資料包的因子順序＝登錄順序
    assert len(F) == len(g)
    ft = pd.DataFrame({"factor": F}).merge(g, on="factor", how="left")
    ft["family"] = ft["factor"].map(lambda k: REGISTRY[k].family)
    ft = ft.sort_values(["family", "weight"], ascending=[True, False])                                     # 和 factor_table 相同
    out = g.copy()
    for c in COLS:
        out[c] = out["factor"].map(dict(zip(F, ft[c].to_numpy())))
    return out


def across(f: pd.DataFrame, other: str) -> dict:
    """兩份不同日期的報告：近一年 IC 的因子間相關，還原前後各一組。"""
    g = pd.read_csv(other, encoding="utf-8-sig")
    if "h" not in g:
        g["h"] = g["期間"].map({"短線": "short", "中線": "mid", "長線": "long"})
    g["ic_prev"] = g.get("ic_prev", float("nan"))
    out = {}
    for h, x in f.groupby("h", sort=False):
        y = g[g["h"] == h]
        for k, a, b in (("原表", x, y), ("還原", realign(x), realign(y))):
            m = pd.concat([a.set_index("factor")["ic_1y"], b.set_index("factor")["ic_1y"]], axis=1, join="inner")
            out.setdefault(h, {"共同因子": len(m)})[k] = {"線性相關": round(float(m.corr().iloc[0, 1]), 3), "名次相關": round(float(m.rank().corr().iloc[0, 1]), 3)}
    return out


def main(other: str | None = None) -> dict:
    f = pd.read_csv(SRC, encoding="utf-8-sig")
    good, proof = [], {}
    for h, g in f.groupby("h", sort=False):
        x = realign(g)
        x["t_1y"] = (x["t_1y"].astype(float) * (4 / OVERLAP[h]) ** .5).round(5)
        good.append(x)
        c = lambda t, a, b: round(float(t[a].rank().corr(t[b].rank())), 3)                                  # noqa: E731
        src = CFG["horizons"][h]["model"].get("label_horizon") or h                                          # 正式短線用中線的標籤與權重；報告的權重欄是另一個模型
        W = C.effective_weights(f[f["h"] == src].set_index("factor")["weight"].astype(float).to_dict(), h, CFG)     # 精簡層＋15% 疊加＋固定假說＝正式權重
        rev = lambda t: {k: v for k, v in t.set_index("factor")["ic_1y"].round(4).items() if W.get(k, 0) * v < 0}                                              # noqa: E731,B023
        proof[h] = {"factors": len(x), "corr_1y_holdout": {"原表": c(g.reset_index(drop=True), "ic_1y", "ic_holdout"), "還原": c(x, "ic_1y", "ic_holdout")},
                    "corr_prev_all": {"原表": c(g.reset_index(drop=True), "ic_prev", "ic_all"), "還原": c(x, "ic_prev", "ic_all")}, "正式權重不是 0、近一年方向相反": {"原表": rev(g), "還原": rev(x)}}
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(good).to_csv(OUT / "factor_health.csv", index=False, encoding="utf-8-sig")
    old = json.loads((OUT / "realign_proof.json").read_text(encoding="utf-8")) if (OUT / "realign_proof.json").is_file() else {}
    x = across(f, other) if other else old.get("兩份報告（12/08、12/15）近一年 IC 的相關")
    if x:
        proof["兩份報告（12/08、12/15）近一年 IC 的相關"] = x
    (OUT / "realign_proof.json").write_text(json.dumps(proof, ensure_ascii=False, indent=1), encoding="utf-8")
    return proof


if __name__ == "__main__":
    second = ROOT / "docs" / "v3510" / "real" / "factor_health_1208_as_exported.csv"
    print(json.dumps(main(sys.argv[1] if len(sys.argv) > 1 else str(second) if second.is_file() else None), ensure_ascii=False, indent=1))
