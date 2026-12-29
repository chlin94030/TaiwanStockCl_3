#!/usr/bin/env python3
"""v3.54.0：用使用者 2026-12-24 匯出的真實因子健康表（73 個登錄因子、三個期間）先推估各組權重的排序能力 → docs/v3540/real/。
    python verification/real_rc20.py
這是手上唯一可以立刻用的真實資料。能回答：只看開發期挑出來的權重，放到最後 12 個月有沒有比較好。
不能回答：扣成本以後賺多少、回撤多少、進出與水位有沒有用。那些要逐檔逐日的資料，由每日研究的「重新競爭」產生。

整體 IC＝Σwᵢ·ICᵢ÷√(|w|'M|w|)。M＝因子之間的相關，報告沒有，用三種假設各算一次、列範圍（同 verification/composite_ic.py）。
分母用權重的絕對值：有負權重時，把相關當成互相抵消會讓數字虛胖，這裡一律不給這個好處（偏低）。
最後 12 個月＝留出期（標籤已結清的換股日：短線約 48、中線 45、長線 37 個；開發期的標籤都在它開始前結清）。「近一年」是另一個窗口：最近 50 個已結清的換股日，長線會往前多吃三個月，和開發期重疊，只當穩健性。
誤差＝各因子近一年 IC 的標準誤（IC÷t），按留出期的檔期數放大，用同一個 M 合成；「比現行多」的誤差用兩組權重相減後的向量算，同一段時間、同一批股票。沒有真實 IC 的因子（集保、擁擠、35 個新訊號）權重留在分母、IC 當 0，另寫占多少。
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "verification"))
import composite_ic as CI  # noqa: E402
from kosto import catalog as C  # noqa: E402
from kosto import lines350 as L  # noqa: E402
from kosto import rc20_weights as W  # noqa: E402
from kosto.factors import REGISTRY  # noqa: E402
from kosto.families import SAME, of as family  # noqa: E402
from kosto.signals20 import HINDSIGHT, THEME_ZH, THEMES, theme_of  # noqa: E402

SRC, OUT = ROOT / "docs" / "v3520" / "real" / "factor_health.csv", ROOT / "docs" / "v3540" / "real"
TWIN = (("f_bp", "f_bp_rc11"), ("c_foreign20", "c_foreign20s"), ("c_trust20", "c_trust20s"), ("f_rev_yoy", "f_rev_yoy3"))      # 同一件事的兩種分母或處理，只留一個
N_HOLD = {"short": 48, "mid": 45, "long": 37}                                                      # 留出期裡標籤已結清的換股日數；近一年口徑固定 50 個
ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def corr(fs: list, a: float, b: float) -> np.ndarray:
    fam = np.array([family(f) for f in fs])
    M = np.where(fam[:, None] == fam[None], a, b)
    np.fill_diagonal(M, 1.0)
    return M


def composite(w: dict, s: pd.DataFrame, h: str = "mid") -> dict:
    """一組權重 → 開發期、歷史留出、近一年的整體 IC（三種相關假設的最低與最高）與留出期的標準誤。"""
    fs = [f for f, v in w.items() if abs(v) > 1e-12]
    v = np.array([w[f] for f in fs])
    lack = [f for f in fs if f not in s.index]
    g = lambda c: np.array([float(s.at[f, c]) if f in s.index else 0.0 for f in fs])                                   # noqa: E731
    se = np.nan_to_num(np.abs(g("ic_1y") / np.where(g("t_1y") == 0, np.nan, g("t_1y"))))
    out = {"因子數": len(fs), "沒有真實 IC 的權重": float(sum(abs(w[f]) for f in lack) / np.abs(v).sum()), "用今天的分類回算（有前視）": float(sum(abs(w[f]) for f in fs if f in HINDSIGHT) / np.abs(v).sum())}
    r = {c: [] for c in ("ic_dev", "ic_holdout", "ic_1y", "se")}
    for a, b in CI.CASES.values():
        M = corr(fs, a, b)
        sd = float(np.sqrt(np.abs(v) @ M @ np.abs(v)))
        for c in ("ic_dev", "ic_holdout", "ic_1y"):
            r[c].append(float(v @ g(c)) / sd)
        r["se"].append(float(np.sqrt((v * se) @ M @ (v * se))) / sd)
    for c, z in (("ic_dev", "開發期"), ("ic_holdout", "最後 12 個月")):
        out[f"{z}_低"], out[f"{z}_高"] = min(r[c]), max(r[c])
    return out | {"最後 12 個月_標準誤": max(r["se"]) * float(np.sqrt(50 / N_HOLD[h])), "近一年窗口": float(np.mean(r["ic_1y"]))}


def versus(w: dict, b: dict, s: pd.DataFrame, h: str) -> dict:
    """w 的整體 IC 減 b 的整體 IC：最後 12 個月、三種相關假設裡最保守的那個 t。"""
    fs = [f for f in dict.fromkeys([*w, *b]) if f in s.index]
    q = []
    for a_, b_ in CI.CASES.values():
        M = corr(fs, a_, b_)
        u = np.zeros(len(fs))
        for m, sg in ((w, 1), (b, -1)):
            v = np.array([m.get(f, 0.0) for f in fs])
            full = [f for f in m if abs(m[f]) > 1e-12]                                                # 分母要含沒有真實 IC 的因子
            z = np.abs([m[f] for f in full])
            u += sg * v / float(np.sqrt(z @ corr(full, a_, b_) @ z))
        se = np.nan_to_num(np.abs(s.loc[fs, "ic_1y"].to_numpy(float) / np.where(s.loc[fs, "t_1y"].to_numpy(float) == 0, np.nan, s.loc[fs, "t_1y"].to_numpy(float))))
        d, e = float(u @ s.loc[fs, "ic_holdout"].to_numpy(float)), float(np.sqrt((u * se) @ M @ (u * se)) * np.sqrt(50 / N_HOLD[h]))
        q.append((d / e if e > 0 else 0.0, d, e, float(u @ s.loc[fs, "ic_dev"].to_numpy(float)), float(u @ s.loc[fs, "ic_1y"].to_numpy(float))))
    t, d, e, dv, y1 = min(q, key=lambda x: abs(x[0]))
    return {"比現行多_開發期": dv, "比現行多": d, "比現行多_標準誤": e, "t": t, "比現行多_近一年窗口": y1}


def mid(x: dict, z: str) -> float:
    return (x[f"{z}_低"] + x[f"{z}_高"]) / 2


def dev_weights(h: str, s: pd.DataFrame) -> dict:
    """只用開發期（最後 12 個月以前）的真實 IC 與 t 值，照「全部因子重選」同一套規則挑；用今天的分類回算的因子不准參加，同一個概念的兩種寫法只留一個，跨市場沒有重現的合計 15% 以內。四捨五入到 0.1%。"""
    fs = [f for f in s.index if f not in C.LOOKAHEAD and f not in HINDSIGHT]
    q = s.loc[fs]
    M = corr(fs, .6, .15)
    for g in [*SAME.values(), *TWIN]:
        j = [i for i, f in enumerate(fs) if f in g]
        for a in j:
            for b in j:
                M[a, b] = 1.0
    w = W.league(q["ic_dev"].to_numpy(float), q["t_dev"].to_numpy(float), M, np.array([theme_of(f) for f in fs]), np.array([REGISTRY[f].direction for f in fs], float))
    cx = np.array([f in L.same_things() for f in fs])                                                # 既有治理規則：跨市場沒有重現的因子合計不超過 15%，超過的縮回去、分給其他的
    if np.abs(w[cx]).sum() > L.CROSS_CAP - .002:
        w = np.where(cx, w * (L.CROSS_CAP - .002) / np.abs(w[cx]).sum(), w * (1 - L.CROSS_CAP + .002) / np.abs(w[~cx]).sum())
    v = np.round(w, 3)
    v[int(np.argmax(np.abs(v)))] += np.sign(v[int(np.argmax(np.abs(v)))]) * (1 - np.abs(v).sum())
    return {f: round(float(x), 3) for f, x in sorted(zip(fs, v), key=lambda z: -abs(z[1])) if abs(x) > 1e-9}


def sets(h: str, d: pd.DataFrame, s: pd.DataFrame, cfg: dict) -> dict:
    """參賽的權重。只用開發期就能決定的寫「開發期挑」。"""
    out = {"B0（現行）": CI.lines(h, d, cfg)["B0"]}
    if abs(s["weight"].abs().sum() - 1) < .02:                                                     # 3.49.2 起報告的權重就是最後真正的權重
        out["B0（現行）"] = {f: float(v) for f, v in s["weight"].items() if abs(v) > 1e-9}
    grid = {k: v["coeff"] for k, v in W.designs(h, "CK")}
    out["十因子核心"], out["核心＋籌碼半額＋KOSTO半額"] = grid[W.ZERO], grid["C1K1X0N0"]
    best = max(grid, key=lambda k: mid(composite(grid[k], s), "開發期"))
    out[f"RC20 九組裡開發期最好的（{best}）"] = grid[best]
    out["六組等權"] = W.flat(W.SIX)
    fs = list(s.index)
    prior = np.array([REGISTRY[f].direction for f in fs], float)
    th = np.array([theme_of(f) for f in fs])
    M = corr(fs, .6, .15)
    a = W.league(s["ic_dev"].to_numpy(float), s["t_dev"].to_numpy(float), M, th, prior)
    out["全部因子重選（開發期挑，照登錄方向）"] = {f: float(v) for f, v in zip(fs, a) if abs(v) > 1e-12}
    b = W.free(s["ic_dev"].to_numpy(float), s["t_dev"].to_numpy(float), M)
    out["全部因子重選（開發期挑，不預設方向）"] = {f: float(v) for f, v in zip(fs, b) if abs(v) > 1e-12}
    b2 = W.free(np.where([f in HINDSIGHT for f in fs], 0, s["ic_dev"]).astype(float), np.where([f in HINDSIGHT for f in fs], 0, s["t_dev"]).astype(float), M)
    out["同上，但不准用有前視的分類因子"] = {f: float(v) for f, v in zip(fs, b2) if abs(v) > 1e-12}
    out["同樣開發期挑，再排除前視與重複（寫死，R20-DEV）"] = dev_weights(h, s)
    out["全部因子等權（照登錄方向）"] = {f: 1.0 for f, p in zip(fs, prior) if p == 1}
    return out


def main() -> dict:
    d = pd.read_csv(SRC, encoding="utf-8-sig")
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    OUT.mkdir(parents=True, exist_ok=True)
    A, T, D, wt = [], [], [], []
    for h in W.HZ:
        s = d[d["h"] == h].set_index("factor")
        q = sets(h, d, s, cfg)
        for nm, w in q.items():
            A.append({"期間": ZH[h], "權重": nm, **composite(w, s, h), **({} if nm.startswith("B0") else versus(w, q["B0（現行）"], s, h))})
            z = sum(abs(v) for v in w.values())
            wt += [{"期間": ZH[h], "權重": nm, "因子": f, "名稱": REGISTRY[f].zh if f in REGISTRY else f, "主題": THEME_ZH[theme_of(f)], "比例": v / z, "開發期 IC": s.at[f, "ic_dev"] if f in s.index else None, "最後 12 個月 IC": s.at[f, "ic_holdout"] if f in s.index else None, "近一年窗口 IC": s.at[f, "ic_1y"] if f in s.index else None} for f, v in w.items()]
        for k, v in W.designs(h, "CK"):
            D.append({"期間": ZH[h], "設計": k, "籌碼": v["mix"]["C"], "KOSTO": v["mix"]["K"], **composite(v["coeff"], s, h)})
        for t in THEMES:                                                                        # 每個主題單獨看：照登錄方向等權
            fs = [f for f in s.index if theme_of(f) == t and REGISTRY[f].direction == 1]
            if fs:
                x = composite({f: 1.0 for f in fs}, s, h)
                T.append({"期間": ZH[h], "主題": THEME_ZH[t], **x, "兩段同號": bool(np.sign(mid(x, "開發期")) == np.sign(mid(x, "最後 12 個月"))), "開發期｜t｜≥2 的因子": int((s.loc[fs, "t_dev"].abs() >= 2).sum()),
                          "開發期顯著而且最後 12 個月同號": int(((s.loc[fs, "t_dev"].abs() >= 2) & (np.sign(s.loc[fs, "ic_dev"]) == np.sign(s.loc[fs, "ic_holdout"]))).sum())})
    r = {n: pd.DataFrame(x).round(5) for n, x in (("weight_sets", A), ("themes", T), ("designs_ck", D), ("weights", wt))}
    TW = [{"期間": ZH[h], "模型": nm, "主題": t, "占比": sum(abs(v) for f, v in w.items() if theme_of(f) == t) / sum(map(abs, w.values()))} for h in W.HZ for s in [d[d["h"] == h].set_index("factor")] for q in [sets(h, d, s, cfg)]
          for nm, w in (("現行模型", q["B0（現行）"]), ("開發期重選", dev_weights(h, s))) for t in THEMES]
    r["theme_weights"] = pd.DataFrame(TW).round(4)
    # 開發期的排名，到最後 12 個月還剩多少
    P = []
    for h in W.HZ:
        s = d[d["h"] == h]
        P.append({"期間": ZH[h], "因子數": len(s), "開發期 IC 和最後 12 個月 IC 的等級相關": s["ic_dev"].rank().corr(s["ic_holdout"].rank()), "開發期前十名的平均 IC": s.nlargest(10, "ic_dev")["ic_dev"].mean(), "同一批到最後 12 個月": s.nlargest(10, "ic_dev")["ic_holdout"].mean(), "開發期前十名裡，最後 12 個月變號的": int((s.nlargest(10, "ic_dev")["ic_holdout"] < 0).sum())})
    r["persistence"] = pd.DataFrame(P).round(4)
    for n, x in r.items():
        x.to_csv(OUT / f"rc20_{n}.csv", index=False, encoding="utf-8-sig")
    for n in ("weight_sets", "themes", "theme_weights"):                                                           # App 讀這三份（跟著程式走，不必上傳 docs）
        r[n].to_csv(ROOT / "kosto" / "data" / f"rc20_real_{n}.csv", index=False, encoding="utf-8-sig")
    return r


if __name__ == "__main__":
    q = main()
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.unicode.east_asian_width", True)
    print(q["weight_sets"].to_string(index=False))
    print(q["themes"].to_string(index=False))
    print(q["persistence"].to_string(index=False))
