"""3.47 P0-06 前瞻獨立性：跨端（Python 桌面 ↔ 行動 JS）邊界樣本比對。不連網、不寫任何日誌。

情境（每個情境都先確認「真的發生了」，再比兩端結果）：
  tie        兩檔價量完全相同 → 同分，依代碼排序破同分
  nobody     全部日波動 > 5.5% → 無人通過，空手（empty）與未解（unknown）要分開
  cap        最後一天高分股大漲到追價上限之上 → 可評分但不可買
  missing    一檔中間缺價 → 缺值保留空值，該批次結算為未解，不虛構成交
  exitzero   到期日成交額為 0 → 待核（unknown），不能當成已成交
  pit        逐欄可知時點（收盤後公布的法人延到下一次訊號）→ 兩端分數一致
比對：名單、門檻、每檔分數（1e-8）、開發段五個門檻與後段的 n／unknown／empty／net／mean／stress／fill／maxdd／lower。
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto.daily_data import csv_feed          # noqa: E402
from kosto.daily_model import run              # noqa: E402
from kosto.sessions import trading             # noqa: E402

MOBILE = ROOT / "mobile/src"
DAYS = [d for d in pd.bdate_range("2024-12-02", "2026-12-15") if trading("TW", d, strict=False)][-420:]   # 2025 年不在交易曆內：只放平日
KEYS = ("n", "unknown", "empty", "net", "mean", "stress", "fill", "maxdd", "lower")


def base(n=6, seed=7, vol=.012, drift=None):
    rng = np.random.default_rng(seed)
    out = {}
    for j in range(n):
        mu = (drift[j] if drift else .0009 - j * .0003)
        r = rng.normal(mu, vol, len(DAYS))
        p = 50 * np.exp(np.cumsum(r))
        o = p * (1 + rng.normal(0, .003, len(DAYS)))
        out[f"T{j + 1}"] = pd.DataFrame({"open": o, "close": p, "adj": p, "amount": 6e7 + 1e7 * j}, index=DAYS)
    return out


def frame(series, extra=None):
    rows = []
    for t, v in series.items():
        x = v.copy()
        x["date"] = x.index.strftime("%Y-%m-%d")
        x["ticker"] = t
        x["sector"] = "電子" if t in ("T1", "T2", "T3") else "金融"
        rows.append(x)
    df = pd.concat(rows, ignore_index=True)
    if extra is not None:
        df = df.merge(extra, on=["date", "ticker"], how="left")
    return df


def scenario(name):
    s = base()
    note = {}
    if name == "tie":
        s["T2"] = s["T1"].copy()
    elif name == "nobody":
        s = base(vol=.08)
    elif name == "cap":
        s = base(drift=[.003, .0005, 0, -.0005, -.001, -.0015])
        v = s["T1"]
        v.iloc[-1, v.columns.get_loc("close")] *= 1.06
        v.iloc[-1, v.columns.get_loc("adj")] *= 1.06
    elif name == "missing":
        s["T3"] = s["T3"].drop(DAYS[331:334])
    elif name == "exitzero":
        for t in s:
            s[t].iloc[::37, s[t].columns.get_loc("amount")] = 0.0
    elif name == "pit":
        rng = np.random.default_rng(11)
        ex = []
        for t in s:
            for d in DAYS:
                ds = d.strftime("%Y-%m-%d")
                row = {"date": ds, "ticker": t}
                for k in ("sales", "accel", "margin", "earnings", "pe", "pb"):
                    row[k] = round(float(rng.normal(1 if k not in ("pe", "pb") else 15, .3)), 6)
                    row[k + "_available_at"] = ds + "T09:00:00+08:00"
                row["flows"] = round(float(rng.normal(0, 1e6)), 2)
                row["flows_available_at"] = ds + "T15:00:00+08:00"          # 收盤後 → 下一次訊號
                ex.append(row)
        return frame(s, pd.DataFrame(ex)), note
    return frame(s), note


RUNNER = """
import {readFileSync} from 'node:fs';
const s=process.argv[2];
const f=parseCSV(readFileSync(process.argv[3],"utf8"),s);
console.log(JSON.stringify(terms(s).map(h=>{
 const x=calculate(f,f.items[0].group,h);
 return {h,leaders:x.plan.picks,rows:x.rows.map(r=>[r.t,r.score,r.limits]),T:x.T,blind:x.blind,table:x.table}
})))"""


def close(a, b):
    return (a is None and b is None) or (a is not None and b is not None and np.isclose(a, b, atol=1e-8, rtol=0))


def main():
    n = 0
    seen = {}
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        runner = tmp / "edge.mjs"
        runner.write_text((MOBILE / "constants.js").read_text() + "\n" + (MOBILE / "engine.js").read_text() + RUNNER)
        for name in ("tie", "nobody", "cap", "missing", "exitzero", "pit"):
            df, _ = scenario(name)
            path = tmp / f"{name}.csv"
            df.to_csv(path, index=False)
            py_feed = csv_feed(path, "TW")
            js = json.loads(subprocess.check_output(["node", str(runner), "TW", str(path)]))
            for item in js:
                p = run(py_feed, item["h"], now="2026-12-15 17:00+08:00")
                assert item["T"] == p["threshold"], (name, item["h"], "T")
                assert item["leaders"] == p["leaders"], (name, item["h"], item["leaders"], p["leaders"])
                assert [t for t, *_ in item["rows"]] == [r["ticker"] for r in p["rows"]], (name, item["h"])
                for (_, v, _lim), r in zip(item["rows"], p["rows"]):
                    assert close(v, r["score"]), (name, item["h"], v, r["score"])
                for j, q in zip([item["blind"]] + item["table"], [p["history"]["test"]] + p["history"]["table"]):
                    for k in KEYS:
                        assert close(j[k], q[k]), (name, item["h"], k, j[k], q[k])
                # 情境真的有發生（兩端已一致，任選一端檢查）
                rows = {r["ticker"]: r for r in p["rows"]}
                if name == "tie":
                    seen["tie"] = seen.get("tie") or (rows["T1"]["score"] is not None and rows["T1"]["score"] == rows["T2"]["score"]
                                                      and [r["ticker"] for r in p["rows"]].index("T1") < [r["ticker"] for r in p["rows"]].index("T2"))
                if name == "nobody":
                    tb = p["history"]["table"] + [p["history"]["test"]]
                    seen["nobody"] = seen.get("nobody") or (not p["leaders"] and any(x["empty"] > 0 for x in tb) and all(x["n"] == 0 for x in tb))
                if name == "cap":
                    seen["cap"] = seen.get("cap") or (rows["T1"]["score"] is not None and "超出追價上限" in rows["T1"]["issues"]
                                                      and "T1" not in p["leaders"])
                if name in ("missing", "exitzero"):
                    tb = p["history"]["table"] + [p["history"]["test"]]
                    seen[name] = seen.get(name) or any(x["unknown"] > 0 for x in tb)
                if name == "pit":
                    seen["pit"] = py_feed.pit == "per-column-v1" and p["model"] == "多因子"
                n += 1
                print(name, item["h"], "OK", flush=True)
    missing = [k for k in ("tie", "nobody", "cap", "missing", "exitzero", "pit") if not seen.get(k)]
    assert not missing, f"情境沒有真的發生：{missing}"
    print("Matched edge scenarios", n, "· all phenomena observed:", ", ".join(sorted(seen)))


if __name__ == "__main__":
    main()
