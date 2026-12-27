#!/usr/bin/env python3
"""獨立重算當時決策檔：只用 Python 標準函式庫，不匯入 kosto。
    python verification/verify_decision.py artifacts/decisions/decision_2026-12-23.json.gz
檢查：檔案雜湊、每檔分數＝Σ 權重×因子輸入、名次、被擋的不得入選、前 K 名＋續抱規則能重現最終名單、邊界（第 8／16／20 名）是否同分。"""
import gzip
import hashlib
import json
import sys


def check(d):
    out = {"asof": d["asof"], "hash_ok": True, "horizons": {}}
    b = {k: v for k, v in d.items() if k != "sha256"}
    out["hash_ok"] = hashlib.sha256(json.dumps(b, ensure_ascii=False, sort_keys=True).encode()).hexdigest() == d["sha256"]
    ok = out["hash_ok"]
    for h, x in d["horizons"].items():
        if "halt" in x:
            out["horizons"][h] = {"halt": x["halt"]}
            continue
        w, K = x["weights"], x["top_k"]
        sc = [(sum(a * b for a, b in zip(w, r["z"])), k, r) for k, r in enumerate(x["rows"])]
        free = sorted((s for s in sc if not s[2]["why"]), key=lambda s: (-round(s[0], 6), s[1]))
        rank = {r["t"]: i + 1 for i, (_, _, r) in enumerate(free)}
        diff = [r["t"] for s, _, r in sc if r["rank"] is not None and abs(rank.get(r["t"], 10 ** 6) - r["rank"]) > 0]
        by = {r["t"]: s for s, _, r in sc}
        near = [t for t in diff if any(abs(by[t] - s) < 2e-6 and r["t"] != t for s, _, r in sc)]              # 同分附近的名次互換
        buf = [r["t"] for _, _, r in free[: x["hold_rank"]]]
        keep = sorted((t for t in x["prev"] if t in buf), key=lambda t: -by[t])[:K]
        want = keep + [r["t"] for _, _, r in free if r["t"] not in keep][: K - len(keep)]
        blocked = [t for t in x["picks"] if t not in rank]
        good = sorted(want) == sorted(x["picks"]) and not blocked and len(diff) == len(near)
        ok &= good
        out["horizons"][h] = {"ok": good, "n": len(sc), "rank_mismatch": len(diff), "of_which_ties": len(near), "blocked_but_picked": blocked, "rebuilt": want, "picks": x["picks"],
                              "ties_at_8_16_20": [k for k, v in x["score_gap_at"].items() if v is not None and v < 1e-6]}
    out["ok"] = bool(ok)
    return out


if __name__ == "__main__":
    with gzip.open(sys.argv[1], "rb") as f:
        r = check(json.loads(f.read()))
    print(json.dumps(r, ensure_ascii=False, indent=1))
    sys.exit(0 if r["ok"] else 1)
