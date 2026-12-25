"""v3.49.6 當時決策檔（RC13 第 14 頁第 2 項）：每次研究為每個期間存一份「當時看到什麼、怎麼算、選了誰、為什麼沒選」，
任何人只用 Python 標準函式庫就能重算（verification/verify_decision.py，不匯入本專案）。

內容：母池成員與逐檔因子輸入（有權重的因子）、四層權重拆解、分數、名次、被擋原因、續抱、最終名單與資金比重、五時戳、資料契約結果、版本證明。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np
import pandas as pd

SCHEMA = "kosto-decision-2"      # v3.49.7：分差分「全池／合格池」、列最後入選與被擠出者、名單順序與資金比重納入核對
ROOT = Path(__file__).resolve().parents[1]


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else ""


def version_proof(cfg: dict) -> dict:
    from . import __version__
    from .loop import config_hash
    return {"version": __version__, "commit": os.getenv("GITHUB_SHA", ""), "config_hash": config_hash(cfg or {}), "config_file": _sha(ROOT / "config" / "default.yaml"),
            "registry": _sha(ROOT / "config" / "research_registry.jsonl"), "closures": _sha(ROOT / "config" / "daily" / "closures.json"),
            "sha256sums": _sha(ROOT / "SHA256SUMS.txt"), "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__}


def one(R, h: str, rule: str, size: int, v, picks: list, tranches=None) -> dict:
    """一個期間的決策。R＝research.Research；picks＝當次產出的名單（代號）。"""
    B, spec, i = R.B, R.spec(h, v), R.S - 1
    fit = R.final_fit(rule, size, h, v)
    view = R.view(rule, size)
    idx = view.members[i]
    w = np.asarray(fit.weights, float) if fit.weights is not None else np.zeros(len(B.factors))
    use = [k for k in range(len(B.factors)) if abs(w[k]) > 1e-9]
    tb = R.rank_table(h, rule, size, v).set_index("ticker")
    rows = []
    for k, j in enumerate(idx.tolist()):
        t = str(B.tickers[j])
        r = tb.loc[t] if t in tb.index else None
        rows.append({"t": t, "z": [round(float(view.Z[i][k][f]), 7) for f in use], "why": "" if r is None else str(r["why"] or ""),
                     "rank": None if r is None or not np.isfinite(r["rank"]) else int(r["rank"])})
    nt = max(1, spec.H // spec.step)
    prev = []
    if tranches is not None and len(tranches) > nt:
        pr = tranches[tranches["i"] == i - nt]
        prev = [str(t) for t in pr.iloc[0]["picks"]] if len(pr) else []
    sc = (view.Z[i] @ w) if len(idx) else np.zeros(0)
    okm = np.array([not r["why"] for r in rows], bool)

    def gaps(x):
        x = np.sort(x)[::-1]
        return {str(n): (float(x[n - 1] - x[n]) if len(x) > n else None) for n in (8, 16, 20)}
    edge = edge_of(rows, sc, [str(t) for t in picks], int(spec.top_k))
    hist = R.schedule(rule, size, h, v)[1]
    return {"h": h, "signal_date": str(pd.Timestamp(B.sig_dates[i]).date()), "pool": {"rule": rule, "size": int(size), "n": len(rows)}, "variant": v.name,
            "factors": [str(B.factors[k]) for k in use], "weights": [round(float(w[k]), 9) for k in use], "top_k": int(spec.top_k),
            "hold_rank": max(int(spec.top_k), int(round(spec.top_k * spec.hysteresis))), "prev": prev, "rows": rows, "picks": [str(t) for t in picks],
            "score_gap_at": gaps(sc[okm]) if len(rows) else {}, "score_gap_full_pool": gaps(sc), "n_eligible": int(okm.sum()), "edge": edge, "weighting": spec.weighting,
            "blocked": {k: sum(k in r["why"] for r in rows) for k in ("M頭", "成交量太小", "RSI", "乖離")}, "retrain": (hist[-1]["from"] if hist else None), "n_train": int(fit.n_rows)}


def edge_of(rows: list, score, picks: list, k: int) -> dict:
    """邊界上的人：最後入選、合格池中第一個沒入選（被續抱擠出或名次不夠）、原始分數前 k 名卻被排除條件擋下的。"""
    sc = {r["t"]: float(x) for r, x in zip(rows, score)}
    free = [r["t"] for r in sorted((r for r in rows if not r["why"]), key=lambda r: -sc[r["t"]])]
    top = [r["t"] for r in sorted(rows, key=lambda r: -sc[r["t"]])][:k]
    why = {r["t"]: r["why"] for r in rows}
    last = min((t for t in picks if t in sc), key=lambda t: sc[t], default=None)
    out = [t for t in free if t not in picks]
    return {"last_in": None if last is None else {"t": last, "score": round(sc[last], 7), "rank": free.index(last) + 1 if last in free else None},
            "first_out": None if not out else {"t": out[0], "score": round(sc[out[0]], 7), "rank": free.index(out[0]) + 1},
            "squeezed_by_hold": [t for t in free[:k] if t not in picks], "blocked_top": [{"t": t, "why": why[t]} for t in top if why[t]]}


def variant_of(hb: dict):
    """由結果檔還原當次採用的模型設定（與 app.default_choice 相同的欄位）。"""
    from .research import Variant
    c = hb["chosen"]
    return Variant(c["variant"], c["mode"], c["lam"], c["exposure"], c["gates"], k=int(c.get("k", 5)), tmin=float(c.get("tmin", 1.0)), kK=int(c.get("kK", 0)),
                   lamK=float(c.get("lamK", 0.0)), weighting=c.get("weighting"), anchor=float(c.get("anchor", 0.0)), growth_blend=float(c.get("growth_blend", 0.0)),
                   hyp_blend=float(c.get("hyp_blend", 0.0)), hypothesis=c.get("hypothesis"), label_h=c.get("label_h"))


def build(R, res: dict, cfg: dict, seal: dict | None = None) -> dict:
    hs = {}
    for h, hb in (res.get("horizons") or {}).items():
        cp, lt = hb.get("chosen_pool") or {}, hb.get("latest") or {}
        if not cp.get("rule") or not hb.get("chosen"):
            hs[h] = {"halt": "沒有可用的母池或模型設定"}
            continue
        hs[h] = one(R, h, cp["rule"], int(cp["size"]), variant_of(hb), [p["ticker"] for p in lt.get("picks") or []], hb.get("tranches"))
        hs[h]["kept"] = [str(p["ticker"]) for p in lt.get("picks") or [] if p.get("kept")]
        ps = lt.get("picks") or []
        if ps and all(p.get("w") is not None for p in ps):
            hs[h].update(w=[round(float(p["w"]), 9) for p in ps], w_source="當次結果")
        elif hs[h]["weighting"] == "rank":              # 3.49.6 以前的結果檔沒有存比重：依同一條規則補上並標明來源，不假裝是當時存的
            from .replay import linear_weights
            hs[h].update(w=[round(x, 9) for x in linear_weights(len(ps))], w_source="依名次規則推得（結果檔沒有存）")
        else:
            hs[h].update(w=[], w_source="缺")
    body = {"schema": SCHEMA, "asof": str(pd.Timestamp(R.B.days[-1]).date()), "ts": (seal or {}).get("ts"), "contract": (seal or {}).get("contract"),
            "seal_payload": (seal or {}).get("payload_sha256"), "proof": version_proof(cfg), "synthetic": bool(R.B.meta.get("synthetic")), "horizons": hs}
    body["sha256"] = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return body


def save(body: dict, folder) -> Path:
    p = Path(folder) / f"decision_{body['asof']}.json.gz"
    p.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(p, "wb", mtime=0) as f:
        f.write(json.dumps(body, ensure_ascii=False, sort_keys=True).encode())
    return p
