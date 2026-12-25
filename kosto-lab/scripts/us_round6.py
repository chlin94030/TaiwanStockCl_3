"""v3.50.0 美股第六輪（docs/v3.50.0_protocol.md 第 5 節；先寫定再跑）：五個零成本價量候選放到標普 500（2004～2026、含下市、當時成分股）。

    python scripts/us_round6.py --cache /某個資料夾      # 資料與第五輪共用快取；計算約 8 分鐘 → kosto/data/us_round6.json
前一成減母池平均（隔天開盤買、H 天後開盤賣、扣股息稅）＋扣掉中期動能、相對強度、低波動、成交額之後的偏等級相關。只供研究，不影響名單。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from us_round5 import REP, after_tax, panel, ranks  # noqa: E402

from kosto.evidence import block_ci  # noqa: E402
from kosto.us import model as M  # noqa: E402

CAND = {"SMOOTH": "n_smooth", "OVERNIGHT": "n_overnight", "INTRADAY": "n_intraday", "ILLIQ": "n_illiq", "VOLCV": "n_turncv"}


def features(C: pd.DataFrame, O: pd.DataFrame, V: pd.DataFrame, RAW: pd.DataFrame) -> tuple[dict, list]:
    r = C.pct_change(fill_method=None)
    r = r.where(r.abs() < .6)
    up = np.sign(r).where(r.notna())
    on = np.log(O / C.shift(1)).where(lambda x: x.abs() < .5)
    dy = np.log(C / O).where(lambda x: x.abs() < .5)
    dv = (RAW * V).where(V > 0)
    f = {"SMOOTH": up.shift(20).rolling(100, min_periods=80).mean(), "OVERNIGHT": -on.rolling(20, min_periods=18).mean(), "INTRADAY": dy.rolling(20, min_periods=18).mean(),
         "ILLIQ": np.log((r.abs() / dv).rolling(60, min_periods=50).mean().where(lambda x: x > 0)), "VOLCV": -(V.where(V > 0).rolling(60, min_periods=50).std() / V.where(V > 0).rolling(60, min_periods=50).mean())}
    ctl = [C.shift(20) / C.shift(120) - 1, C / C.shift(120) - 1, -r.rolling(60, min_periods=50).std(), np.log(dv.rolling(20, min_periods=15).mean())]
    return f, ctl


def study(F: dict, ctl: list, U: pd.DataFrame, O: np.ndarray, C: np.ndarray, start: int) -> list[dict]:
    T, u = len(U), U.to_numpy(bool)
    px, last = np.where(np.isfinite(O), O, np.nan), pd.DataFrame(C).ffill().to_numpy()
    ct = [c.to_numpy(float) for c in ctl]
    rows = []
    for H in (5, 20, 60):
        sig = np.arange(start, T - H - 1, 5)
        out = {f: (np.full(len(sig), np.nan), np.full(len(sig), np.nan), np.full(len(sig), np.nan)) for f in F}
        for q, s in enumerate(sig):
            e, x = px[s + 1], px[s + 1 + H]
            y0 = np.where(np.isfinite(x), x, last[s + 1 + H]) / e - 1
            base = u[s] & np.isfinite(y0)
            for c in ct:
                base &= np.isfinite(c[s])
            for f, X in F.items():
                a0 = X[s]
                m = base & np.isfinite(a0)
                if m.sum() < 100:
                    continue
                a, y = a0[m], y0[m]
                k = int(round(m.sum() * .1))
                n = m.sum()
                ra, ry = ranks(a) / n, ranks(y) / n
                A = np.column_stack([np.ones(n)] + [ranks(c[s][m]) / n for c in ct])
                res = lambda v: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]                          # noqa: E731,B023
                out[f][0][q] = y[a >= np.sort(a)[-k]].mean() - y.mean()
                out[f][1][q] = np.corrcoef(ra, ry)[0, 1]
                out[f][2][q] = np.corrcoef(ranks(res(ra)), ranks(res(ry)))[0, 1]
        d, blk = U.index[sig], max(1, H // 5)
        for f, (top, ic, par) in out.items():
            r = {"factor": f, "tw": CAND[f], "H": H}
            for p, (a, z) in REP.items():
                w = (d >= a) & ((d <= z) if z else True)
                t, c, g = (v[w][np.isfinite(v[w])] for v in (top, ic, par))
                lo, hi = block_ci(t, blk, overlap=True)
                plo, phi = block_ci(g, blk, overlap=True)
                r[p] = {"dates": len(t), "top": round(float(t.mean()), 5), "lo": round(lo, 5), "hi": round(hi, 5), "ic": round(float(c.mean()), 4), "partial": round(float(g.mean()), 4), "p_lo": round(plo, 4), "p_hi": round(phi, 4)}
            r["support"] = all(r[p]["top"] > 0 for p in list(REP)[:3]) and r["全期"]["lo"] > 0
            r["partial_support"] = all(r[p]["partial"] > 0 for p in list(REP)[:3]) and r["全期"]["p_lo"] > 0
            rows.append(r)
            print(f, H, r["全期"], r["support"], r["partial_support"], flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args(argv)
    C, RAW, OP, V, mem, NT, _ = panel(Path(a.cache))
    N = pd.DataFrame(after_tax(C.to_numpy(float), RAW.to_numpy(float)), C.index, C.columns)
    O = OP * (N / RAW)
    OA = OP * (C / RAW)                                                                               # 訊號用含息還原價；報酬用扣稅後
    cols = [c for c in C.columns if c != "SPY"]
    C, N, O, OA, V, RAW, mem, NT = (x.reindex(columns=cols) for x in (C, N, O, OA, V, RAW, mem, NT))          # 早期下市股沒有未還原的開盤價與成交量 → 缺值，算不出可成交報酬，和第五輪一樣不計
    U = M.sp_universe(C, RAW * V, mem, top=None, no_trade=NT)
    F, ctl = features(C, OA, V, RAW)
    rows = study({k: v.to_numpy(float) for k, v in F.items()}, ctl, U, O.to_numpy(float), N.to_numpy(float), int(np.searchsorted(C.index, pd.Timestamp("2004-01-02"))))
    out = {"built": pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d"), "asof": str(C.index[-1].date()), "controls": "中期動能、相對強度、低波動、成交額", "factors": rows, "tests": len(rows), "supported": sum(r["support"] for r in rows), "partial_supported": sum(r["partial_support"] for r in rows)}
    f = Path(__file__).resolve().parents[1] / "kosto" / "data" / "us_round6.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("支持", out["supported"], "／", out["tests"], "；偏相關支持", out["partial_supported"], "→", f)


if __name__ == "__main__":
    main()
