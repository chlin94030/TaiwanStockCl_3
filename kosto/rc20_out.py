"""v3.54.0 重新競爭的輸出：每張表一個 CSV、逐單與逐日淨值、缺資料清單、試驗紀錄、給別人獨立重算的資料包。"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import rc20_weights as W
from .signals20 import BLOCKED, THEME_ZH


def tables(out: dict) -> dict[str, pd.DataFrame]:
    """{檔名: 表}。每一列都有資料來源（合成／真實）、期間、起訖。"""
    src = "合成" if out.get("synthetic") else "真實（歷史重播，看過）"
    T: dict = {}

    def add(nm, rows, h, **kw):
        if rows:
            T.setdefault(nm, []).extend({"資料": src, "期間": h, "資料日": out["asof"], **kw, **{k: (json.dumps(v, ensure_ascii=False, default=float) if isinstance(v, (dict, list)) else v) for k, v in r.items()}} for r in rows)
    for h, z in (out.get("h") or {}).items():
        add("leaderboard", z["rows"], h, 起=z["start"], 迄=z["end"], 母池=z["pool"])
        for nm, n in z["nested"].items():
            add("outer", [{k: v for k, v in w.items()} for w in n["windows"]], h, 作法=nm, 完整外窗=n["whole_windows"])
        add("contribution", (z.get("contrib") or {}).get("rows"), h)
        add("interaction_grid", (z.get("grid") or {}).get("rows"), h)
        add("interaction_terms", (z.get("cross") or {}).get("rows"), h)
        add("ablation", (z.get("ablation") or {}).get("rows"), h)
        add("layers", (z.get("layers") or {}).get("rows"), h)
        add("stress", (z.get("stress") or {}).get("rows"), h)
        add("capacity", (z.get("capacity") or {}).get("rows"), h)
        add("defense", (z.get("defense") or {}).get("rows"), h)
        add("states", (z.get("states") or {}).get("rows"), h)
        if z.get("placebo"):
            add("placebo", [z["placebo"]], h)
        if z.get("swap"):
            add("swap", [z["swap"]], h)
        if z.get("luck"):
            add("luck", [{**{k: v for k, v in z["luck"].items() if k != "rank"}, **{f"rank_{k}": v for k, v in z["luck"]["rank"].items()}}], h)
        for k, w in z["weights"].items():
            add("weights", [{"模型": k, "因子": f, "權重": v} for f, v in (w.get("factors") or {}).items()], h)
            add("theme_weights", [{"模型": k, "主題": THEME_ZH.get(t, t), "占比": v} for t, v in (w.get("themes") or {}).items()], h)
        add("design_status", [z["blocked_designs"]], h)
    for x in (out.get("sleeves") or {}).values():
        add("sleeves", x["rows"], "三個期間合計", 內部互抵比例=x["crossing"], 每年省=x["saving_yr"])
    add("phases", out.get("phases"), "各期間")
    r = {k: pd.DataFrame(v) for k, v in T.items()}
    if "outer" in r:                                                       # 折的定義單獨一張：哪幾年選、哪一年驗、隔幾天
        r["folds"] = r["outer"][["資料", "期間", "資料日", "作法", "inner", "outer", "whole", "n"]].assign(標籤要已結清="是", 再隔幾個交易日=5, 換股日間隔=5)
    r["blocked"] = pd.DataFrame(out.get("blocked") or BLOCKED)
    return r


def fingerprint(B) -> dict:
    """這次用的資料：每個陣列的雜湊（前 16 碼）與整體指紋。"""
    d = {}
    for k in ("R", "OC", "BENCH", "X_BUY", "X_SELL", "U", "B1C_U", "X1_U", "N20_U", "N20_MACRO", "RANKS", "B1C_RANKS", "WORLD", "CLOSE", "CAP", "VOL60"):
        if k in B.a:
            d[k] = hashlib.sha256(np.ascontiguousarray(B.a[k]).tobytes()).hexdigest()[:16]
    return {"arrays": d, "all": hashlib.sha256(json.dumps(d, sort_keys=True).encode()).hexdigest()}


def run_id(B) -> str:
    """同一次整套重跑的共同識別：資料指紋＋資料日＋規格。重算包和證據包要一樣才能比（RC21）。"""
    from .rc20 import SPEC_ID
    return hashlib.sha256(f"{fingerprint(B)['all']}|{B.sig_dates[-1].date()}|{SPEC_ID}".encode()).hexdigest()[:24]


def trial_rows(out: dict, fp: dict) -> list[dict]:
    """每個期間試了哪些，一個都不能少（包括沒過的、跑不了的）。"""
    r = []
    for h, z in out["h"].items():
        r += [{"run": out["asof"], "spec": out["spec"], "synthetic": out["synthetic"], "h": h, "id": x["id"], "log_yr": x["log_yr"], "lower": x.get("lower"), "inner_ok": x.get("inner_ok"), "why": x.get("why"), "data": fp["all"][:16]} for x in z["rows"]]
        ran = {x["id"][5:] for x in z["rows"] if x["id"].startswith("RC20.") and not x["id"].endswith("+R")} | {W.ZERO}
        r += [{"run": out["asof"], "spec": out["spec"], "synthetic": out["synthetic"], "h": h, "id": f"RC20.{k}", "state": "BLOCKED_DATA", "why": z["blocked_designs"]["why"], "data": fp["all"][:16]} for k in dict(W.designs(h)) if k not in ran]
        r += [{"run": out["asof"], "spec": out["spec"], "h": h, "id": f"{nm}：{len((z.get(nm) or {}).get('rows') or [])} 組診斷", "state": "diagnostic"} for nm in ("contrib", "ablation", "cross", "layers")]
    return r


def save(out: dict, B, art: Path, raw: dict | None = None) -> list[str]:
    """寫進 artifacts/evidence/rc20/。raw＝{"nav": {期間: DataFrame}, "orders": {期間: DataFrame}}（只寫檔，不放進 App 的結果檔）。"""
    d = Path(art) / "evidence" / "rc20"
    d.mkdir(parents=True, exist_ok=True)
    fs = []
    for nm, t in tables(out).items():
        t.to_csv(d / f"{nm}.csv", index=False, encoding="utf-8-sig")
        fs.append(nm)
    fp = fingerprint(B)
    p = d / "trial_registry.jsonl"
    old = p.read_text(encoding="utf-8") if p.is_file() else ""
    new = "".join(json.dumps(x, ensure_ascii=False, default=float) + "\n" for x in trial_rows(out, fp))
    if new not in old:
        p.write_text(old + new, encoding="utf-8")
    (d / "blocked.json").write_text(json.dumps(out.get("blocked") or BLOCKED, ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "missing_sources.json").write_text(json.dumps([{"id": b["id"], "缺": b["lack"], "怎麼補": b["collect"], "夠用的條件": b["need"], "影響": THEME_ZH.get(b["theme"], b["theme"])} for b in (out.get("blocked") or BLOCKED)], ensure_ascii=False, indent=1), encoding="utf-8")
    (d / "fingerprint.json").write_text(json.dumps({"run_id": run_id(B), "spec": out["spec"], "asof": out["asof"], "built": out.get("built"), "synthetic": out["synthetic"], "cost": out["cost"], "capital": out["capital"], **fp}, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, x in (raw or {}).items():
        for h, t in x.items():
            t.to_csv(d / f"{k}_{h}.csv", index=False, encoding="utf-8-sig")
            fs.append(f"{k}_{h}")
    return fs


def bundle(art: Path) -> Path:
    """這一次整套重跑的全部證據檔打成一包，和 rc20_pack.npz 成對公開；別人才有東西可以比。"""
    import zipfile
    p = Path(art) / "rc20_evidence.zip"
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((Path(art) / "evidence" / "rc20").glob("*")):
            if f.is_file():
                z.write(f, f.name)
    return p


def pack(A, path: Path, B=None) -> dict:
    """獨立重算包：行情（含息日報酬、開盤到收盤、能不能買賣）、0050、母池成員、需要的因子百分位。verification/rc20_recompute.py 只讀這個檔，不讀本專案的程式。"""
    from .rc20 import enabled
    grid = {}
    for h in A.pool:                                                      # v3.55.0（RC21）：這一次真的跑得了的設計全部放進去，不只 CK
        en = enabled(A, h)
        grid[h] = {k: v["coeff"] for k, v in W.designs(h, en)} | {"DEV": W.DEV[h]}
        if set(W.SUB) <= set(A.ix):
            grid[h] |= {f"S:{k}": v["coeff"] for k, v in W.designs(h, en.replace("N", "") + "N", sub=True) if k[7] != "0"}
    need = sorted(({f for h in grid for w in grid[h].values() for f in w} & set(A.ix)) - {"X_postopen"})
    ms = {h: A.members(*A.pool[h]) for h in A.pool}
    use = np.unique(np.concatenate([np.concatenate(m) for m in ms.values()]))
    back = np.full(A.M.R.shape[1], -1)
    back[use] = np.arange(len(use))
    M = A.M
    a = {"R": M.R[:, use].astype(np.float32), "OC": M.OC[:, use].astype(np.float32), "GAP": M.GAP[:, use].astype(np.float32), "buy": np.packbits(M.buy[:, use]), "sell": np.packbits(M.sell[:, use]), "px": M.px[:, use].astype(np.float32), "adv": M.adv[:, use].astype(np.float32), "vol": M.vol[:, use].astype(np.float32),
         "br": M.br, "boc": M.boc, "bgap": M.bgap, "pos": M.pos, "dtop": np.packbits(A._dtop[:, use]), "days": np.array([str(x.date()) for x in M.days]), "tickers": np.array([str(M.tickers[j]) for j in use])}
    cols = np.concatenate([np.asarray(b, np.uint16)[:, use] for b in A.blocks], axis=2)
    a["U"] = cols[:, :, [A.ix[f] for f in need]]
    for h, x in A.xs.items():
        if x is not None and h in ms:
            a[f"X_{h}"] = np.asarray(x, np.float32)[:, use]
    for h, m in ms.items():
        a[f"mem_{h}"], a[f"len_{h}"] = back[np.concatenate(m)].astype(np.int16), np.array([len(x) for x in m], np.int32)
    meta = {"factors": need, "start": int(A.start), "step": A.step, "K": A.K, "H": A.H, "capital": A.capital, "max_participation": float(A.cfg["research"]["max_participation"]), "pool": {h: f"{r}{s}" for h, (r, s) in A.pool.items()}, "residual": {h: A.cfg["horizons"][h].get("residual", "cash") for h in A.pool},
            "hold": {"short": 2.5, "mid": 2.0, "long": 2.5}, "cost": {k: getattr(A.cost, k) for k in A.cost.__dataclass_fields__}, "designs": {h: grid[h] for h in A.pool}, "synthetic": bool(A.B.meta.get("synthetic")), "run_id": run_id(A.B if B is None else B), "note": "只供個人研究與審查重算；行情資料請勿公開轉傳"}
    a["meta"] = np.array(json.dumps(meta, ensure_ascii=False))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **a)
    return {"stocks": len(use), "mb": round(Path(path).stat().st_size / 1e6, 1), "factors": len(need)}
