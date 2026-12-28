"""退版演練：這一版寫的前瞻紀錄，退回上一版以後讀不讀得到、會不會少資料、封存鏈驗不驗得過；再升回來一次。

    python verification/rollback.py --old <上一版資料夾>

兩版各在自己的程序裡跑，中間只靠一個 JSON 檔傳紀錄，和實際退版時讀同一份狀態檔一樣。全部是合成名單，不連外、不碰使用者資料。"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def res(d: str, picks=("A", "B")) -> dict:
    ps = [{"ticker": t, "w": w, "score": 0.0} for t, w in zip(picks, (.6, .4))]
    return {"protocol": {"last_date": d}, "data_status": {"final": True}, "meta": {"built": "x"}, "horizons": {"short": {"days": 5, "latest": {"picks": ps, "exposure": 1.0}}}}


def step(st: dict, d: str, now: str) -> dict:
    from kosto import loop as LP, shadow as SH, tournament as T
    r = res(d)
    st["t"] = T.log_picks(st.get("t") or {}, r, now=now)
    st["s"] = SH.seal(st.get("s"), {"date": d, "rows": {"KX": {"since": "2026-12-28", "short": {"picks": ["A", "B"], "w": [.6, .4], "days": 5}}}}, r, now=now)
    st["c"], role = LP.append(st.get("c"), LP.make_seal(r, {"days": [d], "built": "x"}, {}, "x", now=now), now=now)
    st.setdefault("roles", []).append(role)
    return st


def look(st: dict) -> dict:
    """這一版讀這份紀錄：每天的名單、正式與否、封存鏈、拿去算報酬。"""
    import numpy as np
    import pandas as pd
    from types import SimpleNamespace as NS

    from kosto import forward as F, loop as LP
    D = 16
    days = pd.bdate_range("2026-12-28", periods=D)
    b = NS(days=days, tickers=["A", "B"], meta={"etf_tickers": ["0050"], "etf_days": days},
           a={"R": np.full((D, 2), .01), "OC": np.zeros((D, 2)), "X_SELL": np.ones((D, 2), bool), "BENCH": np.zeros(D), "ETF_OPEN": np.full((D, 1), 100.0), "ETF_CLOSE": np.full((D, 1), 100.0)})
    lg = st["t"]["picks_log"]
    v = LP.verify(st["c"])
    e = F.entry_returns(b, [x for x in lg if x.get("sealed")])
    return {"名單": {x["date"]: ["正式" if x.get("sealed") else "不算", x["picks"], x.get("w")] for x in lg}, "影子": {x["date"]: "正式" if x.get("sealed") else "不算" for x in st["s"]["KX"]["short"]},
            "封存鏈": bool(v["ok"]), "鏈長": len(st["c"]), "算得出報酬": int(len(e))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--old", type=Path)
    ap.add_argument("--stage", help=argparse.SUPPRESS)
    ap.add_argument("--file", type=Path, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.stage:
        root, days = a.stage.split("|")
        sys.path.insert(0, root)
        st = json.loads(a.file.read_text(encoding="utf-8")) if a.file.exists() else {}
        for x in filter(None, days.split(",")):
            st = step(st, *x.split("@"))
        a.file.write_text(json.dumps(st, ensure_ascii=False, default=str), encoding="utf-8")
        print(json.dumps(look(st), ensure_ascii=False))
        return 0
    f = Path(tempfile.mkdtemp(prefix="kosto_rollback_")) / "state.json"
    ver = lambda r: re.search(r'__version__ = "([^"]+)"', (r / "kosto" / "__init__.py").read_text(encoding="utf-8"))[1]      # noqa: E731
    old, new = ver(a.old), ver(ROOT)

    def go(root: Path, days: str) -> dict:
        p = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--stage", f"{root}|{days}", "--file", str(f)], capture_output=True, text=True, cwd=str(root))
        if p.returncode:
            raise SystemExit(p.stderr[-1500:])
        return json.loads(p.stdout.strip().splitlines()[-1])

    # 新版寫三天：兩天準時、一天隔天上午才寫
    n1 = go(ROOT, "2026-12-28@2026-12-28T23:10,2026-12-29@2026-12-29T23:10,2026-12-30@2026-12-31T10:00")
    o1 = go(a.old, "")                                                                                      # 退版：只讀
    o2 = go(a.old, "2026-12-31@2026-12-31T23:10")                                                           # 退版後再寫一天
    n2 = go(ROOT, "")                                                                                       # 升回來：只讀
    ck = {"退版後，三天的名單、比重、正式與否都一樣": o1["名單"] == n1["名單"] and o1["影子"] == n1["影子"],
          "補寫的那一天，退版後也不會變成正式": o1["名單"]["2026-12-30"][0] == "不算" and o1["影子"]["2026-12-30"] == "不算",
          f"封存鏈在 {old} 驗得過": o1["封存鏈"] and o1["鏈長"] == n1["鏈長"],
          f"{old} 算得出報酬": o1["算得出報酬"] == n1["算得出報酬"] == 2,
          f"{old} 接著寫一天，舊的一筆都沒少": {k: v for k, v in o2["名單"].items() if k in n1["名單"]} == n1["名單"] and len(o2["名單"]) == 4 and o2["封存鏈"],
          f"升回 {new}，四天都在、封存鏈驗得過": n2["名單"] == o2["名單"] and n2["封存鏈"] and n2["鏈長"] == o2["鏈長"]}
    for k, v in ck.items():
        print("通過" if v else "失敗", k)
    return 0 if all(ck.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
