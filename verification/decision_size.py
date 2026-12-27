#!/usr/bin/env python3
"""v3.51.0（RC17 7.1、工單 10）：把「放行、停用」兩條決策規則當成一個整體，看真正沒有用的模型會被誤放多少次。

    python verification/decision_size.py            # 約 3 分鐘 → docs/v3510/decision_size.csv、kosto/data/decision_size.json

作法
  1. 情境先寫死：相鄰名單自相關 0、0.3（設計範圍）與 0.6（壓力）；常態與厚尾（t，自由度 4）；一成五的日子缺名單；最多看五個檢查點（反覆看也算進去）。
  2. 用第一批亂數，找出讓最壞的情境、五次檢查合計誤放不超過 5% 的門檻；同時規定名單的自相關估計值太高（kosto.capgate.PHI_MAX）就只准觀察。
  3. 用另一批沒有參與調整的亂數驗收，附二項誤差。
  4. 每一格先抽 200 條和 kosto.capgate.evidence()、kosto.verdicts.kill() 逐條核對，不一致就失敗。
同時列出舊規則（後驗機率 80% 就給 10%、單次 90% 下緣大於 0）在同一批路徑的誤放率，並列出真的有用的模型要等多久。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

DAYS, NEED, LOOKS, YR = {"short": 5, "mid": 20, "long": 60}, {"short": 52, "mid": 12, "long": 12}, {"short": 5, "mid": 5, "long": 2}, 245
DESIGN, STRESS, ALPHA = (0.0, .3), (.6,), .05                        # 門檻對三種自相關都要守住 5%；0.6 另外標成壓力情境
SD = .06                                                             # 單份名單費後超額的標準差；只影響 kill() 的 −5% 門檻，不影響 t 值


def paths(phi: float, tail: int, miss: float, R: int, n: int, seed: int) -> np.ndarray:
    """R 條路徑、每條 n 份「有名單的」觀察值；平均 0、標準差 1。缺日＝那一天沒有名單，往後找下一份。"""
    r = np.random.default_rng(seed)
    m = int(math.ceil(n / (1 - miss))) + (25 if miss else 0)
    e = r.standard_t(tail, size=(R, m)).astype(np.float32) / math.sqrt(tail / (tail - 2)) if tail else r.standard_normal((R, m), dtype=np.float32)
    if phi:
        q = math.sqrt(1 - phi ** 2)
        for t in range(1, m):
            e[:, t] = phi * e[:, t - 1] + q * e[:, t]
    if miss:
        keep = r.random((R, m)) >= miss
        e = np.take_along_axis(e, np.argsort(~keep, axis=1, kind="stable")[:, :n], 1)
    return e[:, :n]


def looks(x: np.ndarray, need: int, k: int) -> dict:
    """每個檢查點的 t 值、修正後的一階自相關、平均與標準差。"""
    x = x.astype(np.float64)
    T, P, M, S = [], [], [], []
    for c in range(1, k + 1):
        y = x[:, : need * c]
        n = y.shape[1]
        m, s = y.mean(1), y.std(1, ddof=1)
        d = y - m[:, None]
        rho = (d[:, 1:] * d[:, :-1]).sum(1) / (d ** 2).sum(1)
        T.append(m / (s / math.sqrt(n)))
        P.append(rho + (1 + 3 * rho) / n)
        M.append(m)
        S.append(s)
    return {k_: np.column_stack(v) for k_, v in (("t", T), ("phi", P), ("m", M), ("s", S))}


def se(p: float, R: int) -> float:
    return math.sqrt(max(p * (1 - p), 1e-12) / R)


def main(argv=None) -> int:
    from kosto import capgate as G
    from kosto import verdicts as V
    ap = argparse.ArgumentParser()
    ap.add_argument("--R", type=int, default=60000)
    ap.add_argument("--check", action="store_true", help="只用隨附的門檻驗收，不重新找門檻、不寫檔")
    a = ap.parse_args(argv)
    grid = [(p, t, m) for p in (*DESIGN, *STRESS) for t in (0, 4) for m in (0.0, .15)]
    out = {"alpha": ALPHA, "design_phi": list(DESIGN), "stress_phi": list(STRESS), "phi_max": G.PHI_MAX, "looks": LOOKS, "need": NEED, "R": a.R, "crit": {}, "rows": []}
    for h in ("short", "mid", "long"):
        nd, k = NEED[h], LOOKS[h]
        if a.check:
            crit = G.size_table()["crit"][h]
        else:
            q = [np.quantile(np.where(L["phi"] <= G.PHI_MAX, L["t"], -9).max(1), 1 - ALPHA) for i, (p, t, m) in enumerate(grid) for L in [looks(paths(p, t, m, a.R, nd * k, 1000 + i), nd, k)]]
            crit = math.ceil(max(q) * 20) / 20                                # 往上取到 0.05，留一點餘裕
        out["crit"][h] = crit
        for i, (p, t, m) in enumerate(grid):
            X = paths(p, t, m, a.R, nd * k, 900001 + i)                       # 驗收用的另一批亂數
            L = looks(X, nd, k)
            new = (L["t"] > crit) & (L["phi"] <= G.PHI_MAX)
            naive = L["t"] > 1.6449 * V.t_ratio(nd - 1)
            sd2, per = L["s"] ** 2, YR / DAYS[h]
            n = nd * np.arange(1, k + 1)
            tau2, se2 = (V.PRIOR_IR ** 2 * sd2 / per), sd2 / n
            post = L["m"] * tau2 / (tau2 + se2) / np.sqrt(tau2 * se2 / (tau2 + se2)) >= .8416212
            step = V.CHECK_EVERY[h]                                            # 停用線有自己的檢查間隔（長線每 4 份）
            K, kn = looks(X, step, nd * k // step), step * np.arange(1, nd * k // step + 1)
            hi = K["m"] + np.array([1.6449 * V.t_ratio(q - 1) for q in kn]) * K["s"] / np.sqrt(kn)
            half = np.column_stack([(X[:, : q // 2].mean(1) < 0) & (X[:, q // 2: q].mean(1) < 0) for q in kn])
            stop = (hi < 0) & (K["m"] * SD * per < V.FLOOR_YR) & half
            for j in np.random.default_rng(7).choice(a.R, 200, replace=False):       # 和正式函式逐條核對
                x = X[j].astype(float) * SD
                e = G.evidence(x, h, crit=crit)
                assert (e["cap"] > 0) == bool(new[j, -1]), (h, p, t, m, j)
                assert (V.kill(h, x, DAYS[h])["state"] == "退回基準") == bool(stop[j].any()), (h, p, t, m, j, "kill")
            f = lambda z: float(z.any(1).mean())                               # noqa: E731
            r = {"期間": h, "自相關": p, "尾巴": "厚尾 t4" if t else "常態", "缺日": m, "設計範圍": p in DESIGN, "檢查點": k, "每次份數": nd, "門檻": crit,
                 "新規則：一次誤放": float(new[:, 0].mean()), "新規則：全部檢查點誤放": f(new), "二項誤差": se(f(new), a.R), "舊：單次 90% 下緣": float(naive[:, 0].mean()), "舊：全部檢查點": f(naive),
                 "舊：後驗 80% 給 10%（一次）": float(post[:, 0].mean()), "舊：後驗（全部檢查點）": f(post), "停用線誤停（全部檢查點）": f(stop), "合格": f(new) <= ALPHA + 2 * se(ALPHA, a.R)}
            out["rows"].append(r)
            print(h, p, r["尾巴"], m, f"新 {r['新規則：全部檢查點誤放']:.3f}｜舊下緣 {r['舊：全部檢查點']:.3f}｜舊後驗 {r['舊：後驗（全部檢查點）']:.3f}｜誤停 {r['停用線誤停（全部檢查點）']:.3f}", flush=True)
        out.setdefault("power", {})[h] = [{"ir": ir, **{f"{c}": float(((L["t"][:, :c] > crit) & (L["phi"][:, :c] <= G.PHI_MAX)).any(1).mean()) for c in range(1, k + 1)}}
                                          for ir in (0.5, 1.0, 1.5, 2.0) for L in [looks(paths(0.0, 0, 0.0, a.R, nd * k, 7000 + int(ir * 10)) + ir / math.sqrt(YR / DAYS[h]), nd, k)]]
    long_rows = []                                                             # RC17 工單 10：樣本長到 60、150、300 份、只看一次時，同一條規則還守不守得住（門檻沿用中線的，不另外找）
    for n in (60, 150, 300):
        for i, (p, t, m) in enumerate(grid):
            X = paths(p, t, m, a.R, n, 500001 + 10 * n + i)
            L = looks(X, n, 1)
            tt, ph, crit = L["t"][:, 0], L["phi"][:, 0], out["crit"]["mid"]
            sd2, per = L["s"][:, 0] ** 2, YR / DAYS["mid"]
            tau2, se2 = V.PRIOR_IR ** 2 * sd2 / per, sd2 / n
            v = {"new": float(((tt > crit) & (ph <= G.PHI_MAX)).mean()), "low": float((tt > 1.6449 * V.t_ratio(n - 1)).mean()), "post": float((L["m"][:, 0] * tau2 / (tau2 + se2) / np.sqrt(tau2 * se2 / (tau2 + se2)) >= .8416212).mean())}
            q = {k_: "" for k_ in out["rows"][0]} | {"期間": f"長樣本 {n} 份（中線門檻）", "自相關": p, "尾巴": "厚尾 t4" if t else "常態", "缺日": m, "設計範圍": p in DESIGN, "檢查點": 1, "每次份數": n, "門檻": crit,
                                                 "新規則：一次誤放": v["new"], "新規則：全部檢查點誤放": v["new"], "二項誤差": se(v["new"], a.R), "舊：單次 90% 下緣": v["low"], "舊：後驗 80% 給 10%（一次）": v["post"], "合格": v["new"] <= ALPHA + 2 * se(ALPHA, a.R)}
            long_rows.append(q)
            print(n, p, q["尾巴"], m, f"新 {v['new']:.3f}｜舊下緣 {v['low']:.3f}｜舊後驗 {v['post']:.3f}", flush=True)
    bad = [r for r in [*out["rows"], *long_rows] if r["合格"] is False]
    if not a.check:
        d = ROOT / "docs" / "v3510"
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "decision_size.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(out["rows"][0]))
            w.writeheader()
            w.writerows({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()} for r in [*out["rows"], *long_rows])
        (ROOT / "kosto" / "data" / "decision_size.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("門檻", out["crit"], "｜沒過的情境", len(bad))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
