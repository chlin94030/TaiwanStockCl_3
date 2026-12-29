"""v3.54.0 有時間證據的事件（RC20 5.2 的 N 與第三條路）。沒有公告前就存在的共識，就不能算「意外」：這裡只給介面、公式、阻斷，不拿別的數字冒充。

盈餘意外 N   u＝(實際 EPS − 公告前最後一份共識 EPS) ÷ 公告前股價；用過去三年同市場同業已公布的 u 的中位數與 MAD 標準化（至少 40 件），截在 ±3、除以 6，每 5 個交易日減半，只用 20 個交易日。
共識的來源   data/import/consensus.csv：ticker, yq, eps, as_of, source。程式第一次看到的時間另外記；as_of 只是參考，能不能用看「第一次看到」是不是早於公告。
事件登錄     同一份原件的翻譯、轉載、更正共用 event_id；一個事件影響三十家供應商，檢定時還是一個事件。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

NEED, LIVE, HALF = 40, 20, 5
FIELDS = ("event_id", "issuer", "event_type", "published_at", "received_at", "version", "canonical_url", "affected_id", "link_asof", "evidence", "sign", "confidence")
BLOCK = "BLOCKED_DATA"


def standardise(u: float, past: np.ndarray, age: int) -> float:
    """zN。樣本不足、MAD 為 0、超過 20 個交易日 → nan（不是 0）。"""
    x = np.asarray(past, float)
    x = x[np.isfinite(x)]
    if not np.isfinite(u) or len(x) < NEED or age < 0 or age >= LIVE:
        return float("nan")
    m = float(np.median(x))
    mad = float(np.median(np.abs(x - m)))
    if mad <= 0:
        return float("nan")
    return float(np.clip((u - m) / (1.4826 * mad), -3, 3) / 6 * 2 ** (-age / HALF))


def ingest_consensus(path: Path | str, store: Path | str, now=None) -> dict:
    """把使用者放的共識檔併進只增不改的紀錄，蓋上第一次看到的時間。內容變了＝新的一版。"""
    p, s = Path(path), Path(store)
    if not p.is_file():
        return {"state": BLOCK, "why": "沒有共識檔（data/import/consensus.csv）", "new": 0}
    f = pd.read_csv(p, dtype={"ticker": str})
    miss = [c for c in ("ticker", "yq", "eps", "as_of", "source") if c not in f]
    if miss:
        return {"state": BLOCK, "why": f"共識檔缺欄位：{'、'.join(miss)}", "new": 0}
    t = (pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Taipei")).isoformat(timespec="seconds")
    old = [json.loads(x) for x in s.read_text(encoding="utf-8").splitlines() if x.strip()] if s.is_file() else []
    seen, add = {x["sig"] for x in old}, []
    for r in f.dropna(subset=["ticker", "yq", "eps"]).to_dict("records"):
        b = {"ticker": str(r["ticker"]), "yq": int(r["yq"]), "eps": float(r["eps"]), "as_of": str(r["as_of"]), "source": str(r["source"])}
        g = hashlib.sha256(json.dumps(b, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if g not in seen:
            seen.add(g)
            add.append({**b, "first_seen": t, "sig": g})
    if add:
        s.parent.mkdir(parents=True, exist_ok=True)
        with open(s, "a", encoding="utf-8") as h:
            h.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in add)
    return {"state": "OK", "why": "", "new": len(add), "rows": len(old) + len(add)}


def consensus_before(rows: list, ticker: str, yq: int, published_at) -> dict | None:
    """公告前最後一份、而且程式在公告前就已經看到的共識。"""
    t = pd.Timestamp(published_at)
    t = t.tz_localize("Asia/Taipei") if t.tzinfo is None else t
    c = [x for x in rows if x["ticker"] == str(ticker) and int(x["yq"]) == int(yq) and pd.Timestamp(x["first_seen"]) < t]
    return max(c, key=lambda x: x["first_seen"]) if c else None


def surprises(actual: list, rows: list, price: dict, sector: dict) -> pd.DataFrame:
    """actual＝[{ticker, yq, eps, published_at}]。每一筆只用它公告以前就公布過的同業事件標準化。算不出來的留下原因。"""
    out = []
    for a in sorted(actual, key=lambda x: str(x["published_at"])):
        c = consensus_before(rows, a["ticker"], a["yq"], a["published_at"])
        p = price.get((a["ticker"], a["yq"]))
        u = (float(a["eps"]) - c["eps"]) / p if c and p and p > 0 else np.nan
        t = pd.Timestamp(a["published_at"])
        past = [x["u"] for x in out if x["sector"] == sector.get(a["ticker"]) and pd.Timestamp(x["published_at"]) < t and pd.Timestamp(x["published_at"]) >= t - pd.DateOffset(years=3) and np.isfinite(x["u"])]
        z = standardise(u, np.array(past), 0)
        out.append({**a, "sector": sector.get(a["ticker"]), "u": u, "peers": len(past), "z": z, "why": "" if np.isfinite(z) else "公告前沒有共識" if c is None else f"同業已公布的只有 {len(past)} 件，不到 {NEED} 件" if len(past) < NEED else "同業差異為 0"})
    return pd.DataFrame(out)


def event_row(issuer: str, kind: str, url: str, published_at, received_at, affected: str, link_asof, evidence: str, sign, confidence, version: int = 1) -> dict:
    """登錄一筆跨公司事件。關係要在事件以前就揭露過；方向或占比不明 → sign＝None，只觀察。"""
    if pd.Timestamp(link_asof) >= pd.Timestamp(published_at):
        raise ValueError("供應鏈關係的揭露日要早於事件")
    i = hashlib.sha256(f"{issuer}|{kind}|{url}".encode()).hexdigest()[:20]
    return dict(zip(FIELDS, (i, issuer, kind, str(published_at), str(received_at), int(version), url, affected, str(link_asof), evidence, sign, confidence)))


def clusters(rows: list) -> int:
    """獨立事件數：同一個 event_id 不管影響幾家都只算一次。"""
    return len({r["event_id"] for r in rows})
