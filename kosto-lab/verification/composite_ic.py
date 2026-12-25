#!/usr/bin/env python3
"""v3.50.0：用真實的單因子 IC（docs/v3500/real/factor_health.csv，已對回正確的因子）推估「整體分數」和之後報酬的等級相關。
    python verification/composite_ic.py  → docs/v3500/real/composite_ic.csv
整體分數的 IC ＝ Σ wᵢ·ICᵢ ÷ √(w'Cw)。C＝因子分數之間的相關，報告裡沒有，所以用三種假設各算一次、只看範圍。
這是整個母池的排序能力，不是前 8 名的報酬，也不是回測；因子集合是看過這些數字才選的。
同樣的三種假設也用來推估「動能實際左右名次的比例」→ docs/v3500/real/influence_est.csv；真正的數字由每日研究的 kosto/influence.py 算。"""
import csv
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto import catalog as C  # noqa: E402
from kosto import composite  # noqa: E402
from kosto import kostolany  # noqa: E402,F401
from kosto import lines350 as L  # noqa: E402
from kosto import watch  # noqa: E402
from kosto.factors import REGISTRY  # noqa: E402
from kosto.r349 import FAMILIES  # noqa: E402

SRC, OUT = ROOT / "docs" / "v3500" / "real" / "factor_health.csv", ROOT / "docs" / "v3500" / "real" / "composite_ic.csv"
OUT2 = ROOT / "docs" / "v3500" / "real" / "influence_est.csv"
CASES = {"同族 0.6、跨族 0": (.6, .0), "同族 0.6、跨族 0.15": (.6, .15), "同族 0.8、跨族 0": (.8, .0)}
PERIOD = {"ic_dev": "開發期", "ic_holdout": "歷史留出", "ic_1y": "近一年"}


def family(f: str) -> str:
    if f.startswith("f_rev"):
        return "營收"
    if f in ("f_ep", "f_bp", "f_dy", "f_garp", "f_roe", "f_eps_yoy", "f_bp_rc11"):
        return "估值"
    if f in ("t_lowidio", "t_lowidio_rc11", "t_lowvol", "t_max20", "t_limitup20", "t_skew60", "k_paid"):
        return "穩健"
    return "規模" if f == "f_size" else "動能" if f.startswith("t_") else "籌碼"


def equal_all(h: str, have) -> dict:
    """W16 全因子等權：綜合分的族（短線 6、中線 8、長線 7 族）各一份、族內平均；和 kosto/composite.py 的 pool_weights("C2") 同一套規則。"""
    fam: dict = {}
    for k, f in REGISTRY.items():
        z = composite.family_of(k)
        if z and f.direction == 1 and h in f.horizons and k in have:
            fam.setdefault(z, []).append(k)
    return {f: 1 / len(fam) / len(v) for v in fam.values() for f in v}


def blocks(nm: str, fs: list) -> np.ndarray:
    """誰和誰算「同族」。W16 用綜合分自己的分族（它的動能族裡沒有短線反轉那幾個）。"""
    return np.array([composite.family_of(f) if nm == "W16" else family(f) for f in fs])


def lines(h: str, health: pd.DataFrame, cfg: dict) -> dict:
    by = {k: g.set_index("factor")["weight"].to_dict() for k, g in health.groupby("h")}
    b0 = {k: v for k, v in C.effective_weights(by[cfg["horizons"][h]["model"].get("label_horizon") or h], h, cfg).items() if abs(v) > 1e-9}
    eq4: dict = {}
    for k, (_, fs) in FAMILIES.items():
        for f in fs:
            eq4[f] = eq4.get(f, 0) + (.10 if k == "chip" else .225) / len(fs)
    opt = L.weights("OPT-EHO", h)
    return {"B0": b0, "EQ4": eq4, "EV8": {f: .25 / len(fs) for fs in watch.EV8.values() for f in fs}, "Q-EQ": L.weights("Q-EQ", h), "Q16": L.weights("Q16", h), "OPT-EHO": opt,
            "KX": {f: (1 - L.KX_MIX) * b0.get(f, 0) + L.KX_MIX * opt.get(f, 0) for f in {**b0, **opt}}, "W16": equal_all(h, set(health.loc[health["h"] == h, "factor"]))}


def influence() -> list[dict]:
    """每條線、每一族：權重寫的比例，和三種相關假設下的實際影響力（族分數對總分變異的貢獻）。"""
    x = pd.read_csv(SRC, encoding="utf-8-sig")
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    rows = []
    for h in ("short", "mid", "long"):
        for nm, w in lines(h, x, cfg).items():
            if nm == "W16":                                                                                  # 54 個因子橫跨另一套分族，放不進這張六族的表
                continue
            fs = list(w)
            v, fam = np.array([w[f] for f in fs]), np.array([family(f) for f in fs])
            v = v / np.abs(v).sum()
            act = {}
            for cn, (a, b) in CASES.items():
                M = np.where(fam[:, None] == fam[None], a, b)
                np.fill_diagonal(M, 1.0)
                c = v * (M @ v) / float(v @ M @ v)
                act[cn] = {k: float(c[fam == k].sum()) for k in dict.fromkeys(fam)}
            for k in ("動能", "營收", "估值", "穩健", "籌碼", "規模"):
                q = [a.get(k, 0.0) for a in act.values()]
                rows.append({"期間": {"short": "短線", "mid": "中線", "long": "長線"}[h], "版本": nm, "族": k, "權重寫的": round(float(np.abs(v[fam == k]).sum()), 4), "實際影響力_低": round(min(q), 4), "實際影響力_高": round(max(q), 4)})
    with OUT2.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


def main() -> list[dict]:
    x = pd.read_csv(SRC, encoding="utf-8-sig")
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    rows = []
    for h in ("short", "mid", "long"):
        s = x[x["h"] == h].set_index("factor")
        for nm, w in lines(h, x, cfg).items():
            fs = [f for f in w if f in s.index]
            v = np.array([w[f] for f in fs])
            fam = blocks(nm, fs)
            row = {"期間": {"short": "短線", "mid": "中線", "long": "長線"}[h], "版本": nm, "沒有真實 IC 的權重": round(1 - float(np.abs(v).sum() / sum(abs(z) for z in w.values())), 3)}
            for cn, (a, b) in CASES.items():
                M = np.where(fam[:, None] == fam[None], a, b)
                np.fill_diagonal(M, 1.0)
                sd = float(np.sqrt(v @ M @ v))
                row |= {f"{z}｜{cn}": round(float(v @ s.loc[fs, c].to_numpy(float)) / sd, 4) for c, z in PERIOD.items()}
            rows.append(row)
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in influence():
        if r["族"] == "動能" and r["版本"] in ("B0", "OPT-EHO", "KX", "Q-EQ"):
            print("動能", r["期間"], f"{r['版本']:8s}", f"權重 {r['權重寫的']:.0%}　實際 {r['實際影響力_低']:.0%}～{r['實際影響力_高']:.0%}")
    for r in main():
        print(r["期間"], f"{r['版本']:8s}", " ｜ ".join(f"{z} " + "～".join(f"{v:.3f}" for v in (min(q), max(q))) for z in PERIOD.values() for q in [[r[k] for k in r if k.startswith(z)]]))
