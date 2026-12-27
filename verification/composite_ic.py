#!/usr/bin/env python3
"""v3.50.0：用真實的單因子 IC（docs/v3500/real/factor_health.csv，已對回正確的因子）推估「整體分數」和之後報酬的等級相關。
    python verification/composite_ic.py  → docs/v3510/real/composite_ic.csv、influence_est.csv、family_bridge.csv
v3.51.0（RC17 5.3、第二份審查 NEW-P2-09）：① 分族改用唯一對照表 kosto/families.py（五族，和每日歸因相同）；
② 沒有真實 IC 的因子以前從分子分母一起消失，等於假設它和其他因子一樣有用；現在權重留在分母，缺的 IC 先當 0，另列各假設 ±0.05 的範圍；
③ 三個期間共用同一組「假設的相關」，所以四族等權的線三期數字會一樣，欄位寫明，不是算錯。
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
from kosto.families import ORDER, of as family  # noqa: E402
from kosto.r349 import FAMILIES  # noqa: E402

SRC, OUT = ROOT / "docs" / "v3500" / "real" / "factor_health.csv", ROOT / "docs" / "v3510" / "real" / "composite_ic.csv"
OUT2, OUT3 = ROOT / "docs" / "v3510" / "real" / "influence_est.csv", ROOT / "docs" / "v3510" / "family_bridge.csv"
CASES = {"同族 0.6、跨族 0": (.6, .0), "同族 0.6、跨族 0.15": (.6, .15), "同族 0.8、跨族 0": (.8, .0)}
PERIOD = {"ic_dev": "開發期", "ic_holdout": "歷史留出", "ic_1y": "近一年"}


MISS = (-.05, 0.0, .05)                                              # 沒有真實 IC 的因子：先當 0，再各假設 ±0.05 看範圍；這是假設，不是信賴區間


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
            for k in ORDER:
                q = [a.get(k, 0.0) for a in act.values()]
                rows.append({"期間": {"short": "短線", "mid": "中線", "long": "長線"}[h], "版本": nm, "族": k, "權重寫的": round(float(np.abs(v[fam == k]).sum()), 4), "實際影響力_低": round(min(q), 4), "實際影響力_高": round(max(q), 4), "相關是假設的": "是，三期共用三種假設；真實值由每日研究 kosto/influence.py 算"})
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
            fs = list(w)                                                                                     # v3.51.0 全部留在分母
            lack = [f for f in fs if f not in s.index]
            v = np.array([w[f] for f in fs])
            fam = np.array([composite.family_of(f) if nm == "W16" else family(f) for f in fs])
            row = {"期間": {"short": "短線", "mid": "中線", "long": "長線"}[h], "版本": nm, "沒有真實 IC 的權重": round(float(sum(abs(w[f]) for f in lack) / sum(abs(z) for z in w.values())), 3), "沒有真實 IC 的因子": "、".join(lack), "相關是假設的": "是，三期共用"}
            for cn, (a, b) in CASES.items():
                M = np.where(fam[:, None] == fam[None], a, b)
                np.fill_diagonal(M, 1.0)
                sd = float(np.sqrt(v @ M @ v))
                for c, z in PERIOD.items():
                    ic = lambda m, c=c: np.array([float(s.loc[f, c]) if f in s.index else np.sign(w[f]) * m for f in fs])         # noqa: E731,B023
                    row[f"{z}｜{cn}"] = round(float(v @ ic(0.0)) / sd, 4)
                    if lack:
                        row[f"{z}｜{cn}｜缺項 −0.05"], row[f"{z}｜{cn}｜缺項 +0.05"] = (round(float(v @ ic(m)) / sd, 4) for m in (MISS[0], MISS[2]))
                        g = np.array([f in s.index for f in fs])                                             # 3.50.0 的算法：缺項從分子分母一起拿掉；同一套分族，留著對照
                        row[f"{z}｜{cn}｜缺項拿掉（舊）"] = round(float(v[g] @ ic(0.0)[g]) / float(np.sqrt(v[g] @ M[np.ix_(g, g)] @ v[g])), 4)
            rows.append(row)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with OUT.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)
    (ROOT / "kosto" / "data" / "composite_ic.csv").write_bytes(OUT.read_bytes())                         # App 讀這一份（跟著程式走，不必上傳 docs）
    return rows


OLD_FAMS = (("動能", ("t_mom", "t_rs", "t_high", "t_ma", "t_ind_mom", "g_seg", "t_macd", "t_kd", "t_rev", "t_above", "t_rsi", "t_bb", "t_vol_surge")), ("營收", ("f_rev",)),
            ("估值獲利", ("f_ep", "f_bp", "f_dy", "f_roe", "f_eps", "f_pe", "f_garp", "f_margin")), ("籌碼", ("c_", "k_")), ("規模與波動", ("f_size", "t_low", "t_max", "t_limit")))


def old_family(f: str) -> str:
    """3.50.0 每日歸因的分法：字首比對，認不得的一律算籌碼。只給對照表用。"""
    if f.startswith(("t_max", "t_limit")):
        return "規模與波動"
    return next((nm for nm, ps in OLD_FAMS if any(f.startswith(p) for p in ps)), "籌碼")


def bridge() -> list[dict]:
    """family_bridge.csv：每條寫死的線、每個因子，3.50.0 記成哪一族、現在是哪一族、權重多少。"""
    x = pd.read_csv(SRC, encoding="utf-8-sig")
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    rows = []
    for h in ("short", "mid", "long"):
        for nm, w in lines(h, x, cfg).items():
            if nm == "W16":
                continue
            t = sum(abs(v) for v in w.values())
            for f, v in sorted(w.items(), key=lambda q: -abs(q[1])):
                rows.append({"期間": {"short": "短線", "mid": "中線", "long": "長線"}[h], "版本": nm, "因子": f, "權重": round(v / t, 6), "3.50.0 歸因記成": old_family(f), "3.51.0": family(f), "有沒有改": "改" if old_family(f) != family(f) else ""})
    with OUT3.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    return rows


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    for r in influence():
        if r["族"] == "動能" and r["版本"] in ("B0", "OPT-EHO", "KX", "Q-EQ"):
            print("動能", r["期間"], f"{r['版本']:8s}", f"權重 {r['權重寫的']:.0%}　實際 {r['實際影響力_低']:.0%}～{r['實際影響力_高']:.0%}")
    t = pd.DataFrame(bridge())
    for k in ("Q16", "Q-EQ"):
        g = t[(t["版本"] == k)]
        print(k, {c: g.groupby(["期間", c])["權重"].sum().unstack(fill_value=0).round(4).to_dict("index") for c in ("3.50.0 歸因記成", "3.51.0")})
    for r in main():
        print(r["期間"], f"{r['版本']:8s}", " ｜ ".join(f"{z} " + "～".join(f"{v:.3f}" for v in (min(q), max(q))) for z in PERIOD.values() for q in [[r[k] for k in r if k.startswith(z) and "缺項" not in k]]), "缺", r["沒有真實 IC 的權重"])
