"""把五個起點的逐日盲走（verification/real_lab.py walk）彙整成正式的八關報告，和部署後 GitHub 產生的 rc21.json 同一個格式、同一支程式。

    python verification/real_walk.py leak <實驗資料夾>      防偷看：把原始資料截到兩個過去的日子重建，逐格比（很吃記憶體，單獨跑）
    python verification/real_walk.py pack <實驗資料夾>      彙整 → kosto/data/rc21_real.json、docs/v3580/walk/（只有彙整後的表，沒有逐檔行情）"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "verification")]
import real_lab as RL  # noqa: E402
from kosto import rc21, rc21_report as R  # noqa: E402
from kosto.bundle import Bundle  # noqa: E402
from kosto.store import Store  # noqa: E402

RES = {"horizons": {h: {"chosen_pool": {"rule": r, "size": s}} for h, (r, s) in RL.POOL.items()}}


def leak(root: Path) -> None:
    B, c = Bundle.load(root / "b0.npz"), RL.cfg_of(root, "b", 0)
    s = pd.DatetimeIndex(B.sig_dates)
    pick = sorted(np.random.default_rng([20261230, len(s)]).choice(np.arange(len(s) // 3, len(s) - 13), 2, replace=False))      # 和正式流程同一種抽法
    out = rc21.leak(Store(root / "data"), c, B, [s[i] for i in pick], print, res=RES)
    (ROOT / "docs" / "v3580").mkdir(parents=True, exist_ok=True)
    (ROOT / "docs" / "v3580" / "leak.json").write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), encoding="utf-8")


def pack(root: Path) -> None:
    P = [pickle.load(open(root / f"walk_b{k}.pkl", "rb")) for k in range(5)]
    out = R.summarise(P, P[0]["H"], P[0]["days"], P[0]["br"], False, 5000, print)
    f = ROOT / "docs" / "v3580" / "leak.json"
    cuts = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else []
    R.finalise(out, cuts)
    A = RL.arena(root, "b", 0)
    out |= {"leak": cuts, "blocked": [] if cuts else [{"what": "截斷未來重建", "why": "沒有跑"}], "run_id": "real-358", "spec": "RC23-358-1", "asof": str(pd.Timestamp(A.B.sig_dates[-1]).date()), "seconds": 0, "grade": "真實歷史重播（回顧式：規則是看過這段歷史以後才寫的）",
            "where": "交付前在開發環境用公開的官方歷史先跑；你的 GitHub 跑完以後會換成你自己的"}
    out["sensitivity"] = rc21.sensitivity(A, print).round(6).to_dict("records")
    (ROOT / "kosto" / "data" / "rc21_real.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), default=str), encoding="utf-8")
    d = ROOT / "docs" / "v3580" / "walk"
    d.mkdir(parents=True, exist_ok=True)
    rows, yr, stt = [], [], []
    for h, z in out["h"].items():
        H = str(z["H"])
        for k, m in z["models"].items():
            q, a, v = m["by"][H], m.get("account") or {}, m["verdict"]
            g = lambda n: {n: (q.get(n) or {}).get("mean"), f"{n}_lo": (q.get(n) or {}).get("lo"), f"{n}_hi": (q.get(n) or {}).get("hi")}      # noqa: E731,B023
            rows.append({"h": h, "model": k, "name": m["name"], "lists": q["lists"], "spaced": q["spaced"].get("n"), **g("vs_b"), **g("vs_b_rank"), **g("vs_b_hold"), **g("vs_cm"), **g("ic"), "p_vs_b": (m.get("p_adj") or {}).get("vs_b"), "p_vs_cm": (m.get("p_adj") or {}).get("vs_cm"), "cagr": (a.get("cagr") or [None] * 2)[1] if isinstance(a.get("cagr"), list) else a.get("cagr"),
                         "cagr_0050": a.get("cagr_0050"), "mdd": a.get("mdd"), "mdd_0050": a.get("mdd_0050"), "wins": a.get("wins"), "passed": v["passed"], "of": v["of"], "ok": v["ok"], "failed": "、".join(t["name"] for t in v.get("tests", v.get("gates", [])) if not t["ok"])})
            yr += [{"h": h, "model": k, "year": y, **(x if isinstance(x, dict) else {"v": x})} for y, x in (m.get("year") or {}).items()]
            stt += [{"h": h, "model": k, **(x if isinstance(x, dict) else {"v": x})} for x in (m.get("state") or [])] if isinstance(m.get("state"), list) else [{"h": h, "model": k, "state": s, **x} for s, x in (m.get("state") or {}).items()]
    pd.DataFrame(rows).round(6).to_csv(d / "gates.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(yr).round(6).to_csv(d / "by_year.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(stt).round(6).to_csv(d / "by_state.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(out["sensitivity"]).to_csv(d / "sensitivity.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 250, "display.max_columns", 40, "display.max_rows", 99)
    print(pd.DataFrame(rows)[["h", "name", "lists", "spaced", "vs_b", "vs_b_lo", "vs_cm", "vs_cm_lo", "ic", "p_vs_b", "p_vs_cm", "cagr", "mdd", "wins", "passed", "failed"]].round(4).to_string())
    print((ROOT / "kosto" / "data" / "rc21_real.json").stat().st_size)


if __name__ == "__main__":
    {"leak": leak, "pack": pack}[sys.argv[1]](Path(sys.argv[2]))
