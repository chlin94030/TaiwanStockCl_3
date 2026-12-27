"""v3.50.0 美股第六輪（docs/v3.50.0_protocol.md 第 5 節；先寫定再跑）：五個零成本價量候選放到標普 500（2004～2026、含下市、當時成分股）。

    python scripts/us_round6.py --cache /某個資料夾      # 資料與第五輪共用快取；計算約 8 分鐘 → kosto/data/us_round6.json
前一成減母池平均（隔天開盤買、H 天後開盤賣、扣股息稅）＋扣掉中期動能、相對強度、低波動、成交額之後的偏等級相關。只供研究，不影響名單。
v3.51.0（RC17 P0-D）：前一成改在訊號日就鎖定，缺未來價格的不遞補；另加費後對 SPY（美元、台幣）、資金覆蓋與保守上下界。判斷規則不變。
這五個在美股都是「代理測試」（PROXY）：公式盡量照台股，但資料不同，跨國沒有重現不等於台股沒有作用。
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
from us_round5 import COST, REP, after_tax, panel, ranks  # noqa: E402

from kosto.evidence import block_ci  # noqa: E402
from kosto.us import locked as LK  # noqa: E402
from kosto.us import model as M  # noqa: E402

CAND = {"SMOOTH": "n_smooth", "OVERNIGHT": "n_overnight", "INTRADAY": "n_intraday", "ILLIQ": "n_illiq", "VOLCV": "n_turncv"}
PROXY = {"SMOOTH": "公式相同；美股沒有漲跌停，單日超過 60% 當壞資料剔除", "OVERNIGHT": "公式與遮罩相同（隔夜報酬超過 50% 剔除）", "INTRADAY": "公式與遮罩相同（日內報酬超過 50% 剔除）", "ILLIQ": "公式相同；成交額是美元",
         "VOLCV": "台股用「成交股數 ÷ 發行股數」，美股這份資料沒有每日發行股數，改用成交股數；增資、回購或分割較多時兩者會不同"}


def features(C: pd.DataFrame, O: pd.DataFrame, V: pd.DataFrame, RAW: pd.DataFrame) -> tuple[dict, list]:
    r = C.pct_change(fill_method=None)
    r = r.where(r.abs() < .6)
    up = np.sign(r).where(r.notna())
    on = np.log1p((O / C.shift(1) - 1).where(lambda x: x.abs() < .5))                                 # v3.51.0 極值遮罩和台股 kosto/extra.py 一樣：看簡單報酬，不是對數
    dy = np.log1p((C / O - 1).where(lambda x: x.abs() < .5))
    dv = (RAW * V).where(V > 0)
    f = {"SMOOTH": up.shift(20).rolling(100, min_periods=80).mean(), "OVERNIGHT": -on.rolling(20, min_periods=18).mean(), "INTRADAY": dy.rolling(20, min_periods=18).mean(),
         "ILLIQ": np.log((r.abs() / dv).rolling(60, min_periods=50).mean().where(lambda x: x > 0)), "VOLCV": -(V.where(V > 0).rolling(60, min_periods=50).std() / V.where(V > 0).rolling(60, min_periods=50).mean())}
    ctl = [C.shift(20) / C.shift(120) - 1, C / C.shift(120) - 1, -r.rolling(60, min_periods=50).std(), np.log(dv.rolling(20, min_periods=15).mean())]
    return f, ctl


def study(F: dict, ctl: list, U: pd.DataFrame, O: np.ndarray, C: np.ndarray, start: int, spy_open: np.ndarray | None = None, fx: np.ndarray | None = None) -> list[dict]:
    T, u = len(U), U.to_numpy(bool)
    px, last = np.where(np.isfinite(O), O, np.nan), pd.DataFrame(C).ffill().to_numpy()
    ct = [c.to_numpy(float) for c in ctl]
    rows = []
    for H in (5, 20, 60):
        sig = np.arange(start, T - H - 1, 5)
        out = {f: ([], np.full(len(sig), np.nan), np.full(len(sig), np.nan)) for f in F}
        for q, s in enumerate(sig):
            e, x = s + 1, s + 1 + H
            y0, st = LK.outcomes(px, last, e, x)
            base = u[s].copy()
            for c in ct:
                base &= np.isfinite(c[s])                                                             # 控制變數也是訊號日就知道的
            for f, X in F.items():
                pool, front = LK.lock(X[s], base)
                if len(pool) < LK.MIN_N:
                    out[f][0].append(None)
                    continue
                r = LK.spread(y0, st, pool, front)
                r["old"], was = LK.old_way(X[s], base, y0, st)
                r["swap"] = len(was - set(front.tolist()))
                if spy_open is not None:
                    r["net_usd"], r["net_twd"] = LK.net_vs_spy(r["gross"], 2 * COST, spy_open, fx, e, x)
                out[f][0].append(r)
                m = pool[st[pool] != 1]                                                               # 排序相關只能看知道結果的；名次先在整個母池排好
                n = len(pool)
                rk = lambda v, m=m, pool=pool: pd.Series(ranks(v[pool]), index=pool).reindex(m).to_numpy()              # noqa: E731
                ra, ry = rk(X[s]) / n, ranks(y0[m]) / len(m)
                A = np.column_stack([np.ones(len(m))] + [rk(c[s]) / n for c in ct])
                res = lambda v, A=A: v - A @ np.linalg.lstsq(A, v, rcond=None)[0]                     # noqa: E731
                out[f][1][q] = np.corrcoef(ra, ry)[0, 1]
                out[f][2][q] = np.corrcoef(ranks(res(ra)), ranks(res(ry)))[0, 1]
        d, od, blk = U.index[sig], U.index[np.minimum(sig + 1 + H, T - 1)], max(1, H // 5)
        for f, (R, ic, par) in out.items():
            r = {"factor": f, "tw": CAND[f], "proxy": PROXY[f], "H": H, **LK.summary(d, od, R, REP, blk, block_ci, {"ic": ic, "partial": par})}
            for p in REP:
                if "partial_lo" in r[p]:
                    r[p]["p_lo"], r[p]["p_hi"] = r[p].pop("partial_lo"), r[p].pop("partial_hi")
            r["support"] = all(r[p]["top"] > 0 for p in list(REP)[:3]) and r["全期"]["lo"] > 0
            r["partial_support"] = all(r[p].get("partial", -1) > 0 for p in list(REP)[:3]) and r["全期"].get("p_lo", -1) > 0
            rows.append(r)
            print(f, H, r["全期"], r["support"], r["partial_support"], flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    a = ap.parse_args(argv)
    C, RAW, OP, V, mem, NT, fx = panel(Path(a.cache))
    N = pd.DataFrame(after_tax(C.to_numpy(float), RAW.to_numpy(float)), C.index, C.columns)
    O = OP * (N / RAW)
    OA = OP * (C / RAW)                                                                               # 訊號用含息還原價；報酬用扣稅後
    spy_o = O["SPY"].to_numpy(float)
    cols = [c for c in C.columns if c != "SPY"]
    C, N, O, OA, V, RAW, mem, NT = (x.reindex(columns=cols) for x in (C, N, O, OA, V, RAW, mem, NT))          # 早期下市股沒有未還原的開盤價與成交量 → 缺值，算不出可成交報酬，和第五輪一樣不計
    U = M.sp_universe(C, RAW * V, mem, top=None, no_trade=NT)
    F, ctl = features(C, OA, V, RAW)
    rows = study({k: v.to_numpy(float) for k, v in F.items()}, ctl, U, O.to_numpy(float), N.to_numpy(float), int(np.searchsorted(C.index, pd.Timestamp("2004-01-02"))), spy_o, fx.to_numpy(float))
    out = {"built": pd.Timestamp.now(tz="Asia/Taipei").strftime("%Y-%m-%d"), "asof": str(C.index[-1].date()), "controls": "中期動能、相對強度、低波動、成交額", "locked": "訊號日鎖定母池、人數與同分規則；缺進場價＝現金、不遞補；出場缺價用最後收盤；依真正退出日分段", "proxy": PROXY, "factors": rows, "tests": len(rows), "supported": sum(r["support"] for r in rows), "partial_supported": sum(r["partial_support"] for r in rows)}
    f = Path(__file__).resolve().parents[1] / "kosto" / "data" / "us_round6.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("支持", out["supported"], "／", out["tests"], "；偏相關支持", out["partial_supported"], "→", f)


if __name__ == "__main__":
    main()
