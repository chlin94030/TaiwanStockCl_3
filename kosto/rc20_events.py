"""v3.55.0 有時間證據的事件（RC20 5.2 的 N；RC21 P0-3、P0-4、第 5.1 節）。沒有公告前就存在的共識，就不能算「意外」；替代品另外命名，不冒充。

三條分開的線
  N_earnings  真共識：u＝(首次公告 EPS − 公告前最後一份合法共識) ÷ 公告前股價；用過去三年同產業已公布的 u 的中位數與 MAD 標準化（至少 40 件），截在 ±3、除以 6，每 5 個交易日減半，只用 20 個交易日
  e_season    季節替代：去年同季 EPS 當預期，同一套標準化（kosto/signals20.py）；不是市場共識
  n_rev       營收替代：實際年增率 − 公告前最近六份年增率的中位數（kosto/signals20.py）；不是市場共識
共識的來源   data/import/consensus.csv。最少要 ticker, yq, eps, as_of, source；買來的歷史快照再加 vendor_available_at, revision_id, certified_snapshot, eps_basis, currency …（EXTRA）
什麼時候能用
  當時就收到的  max(預估日, 供應商上架, 我們第一次收到) < 首次公告
  買來的歷史    供應商有當時版本的證明（certified_snapshot＝1），而且 max(預估日, 供應商上架) < 首次公告。first_seen 照實記今天，不回填
  選哪一份      合法的裡面，照 預估日 → 供應商上架 → 修訂序號 取最後一份。以前只看收件先後，晚收到的舊預估會蓋掉新的（RC21 重現）
  不能用的      留下原因：預估日晚於公告、公告後才收到、沒有歷史證明、口徑不同
只有日期沒有時刻的，當成那天最後一秒。不知道公告時刻的，只收季末以前的共識。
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
NEED_COLS = ("ticker", "yq", "eps", "as_of", "source")
EXTRA = ("security_id", "market", "fiscal_period_end", "period_type", "eps_basis", "currency", "split_basis", "vendor_available_at", "revision_id", "analyst_count", "source_version", "certified_snapshot")
TZ = "Asia/Taipei"


def when(x):
    """時間 → UTC。只有日期＝那天最後一秒（保守）；看不懂＝None。"""
    if x is None or (isinstance(x, float) and np.isnan(x)) or str(x).strip() in ("", "nan", "None", "NaT"):
        return None
    try:
        t = pd.Timestamp(str(x))
    except ValueError:
        return None
    if len(str(x).strip()) <= 10:
        t = t + pd.Timedelta(hours=23, minutes=59, seconds=59)
    return (t.tz_localize(TZ) if t.tzinfo is None else t).tz_convert("UTC")


def quarter_end(yq: int) -> pd.Timestamp:
    y, q = divmod(int(yq), 10)
    return pd.Timestamp(year=y, month=3 * q, day=1) + pd.offsets.MonthEnd(0)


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
    miss = [c for c in NEED_COLS if c not in f]
    if miss:
        return {"state": BLOCK, "why": f"共識檔缺欄位：{'、'.join(miss)}", "new": 0}
    t = (pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Taipei")).isoformat(timespec="seconds")
    old = [json.loads(x) for x in s.read_text(encoding="utf-8").splitlines() if x.strip()] if s.is_file() else []
    seen, add = {x["sig"] for x in old}, []
    for r in f.dropna(subset=["ticker", "yq", "eps"]).to_dict("records"):
        b = {"ticker": str(r["ticker"]), "yq": int(r["yq"]), "eps": float(r["eps"]), "as_of": str(r["as_of"]), "source": str(r["source"])}
        b |= {k: (int(r[k]) if k in ("certified_snapshot", "analyst_count") else str(r[k])) for k in EXTRA if k in r and pd.notna(r[k]) and str(r[k]) != ""}
        g = hashlib.sha256(json.dumps(b, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        if g not in seen:
            seen.add(g)
            add.append({**b, "first_seen": t, "sig": g})
    if add:
        s.parent.mkdir(parents=True, exist_ok=True)
        with open(s, "a", encoding="utf-8") as h:
            h.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in add)
    return {"state": "OK", "why": "", "new": len(add), "rows": len(old) + len(add)}


def judge(x: dict, published, basis: str | None = None, currency: str | None = None) -> tuple[str, str]:
    """這一份共識對這次公告能不能用：("live"／"archive"／"", 原因)。published＝首次公告的 UTC 時間。"""
    est, ven, seen = when(x.get("as_of")), when(x.get("vendor_available_at")), when(x.get("first_seen"))
    if est is None:
        return "", "沒有預估日期"
    if est >= published:
        return "", "預估日期不早於公告"
    if ven is not None and ven >= published:
        return "", "供應商公告後才上架"
    if basis and x.get("eps_basis") and str(x["eps_basis"]) != str(basis):
        return "", "每股盈餘口徑不同（基本／稀釋）"
    if currency and x.get("currency") and str(x["currency"]) != str(currency):
        return "", "幣別不同"
    if seen is not None and seen < published:
        return "live", ""
    if int(x.get("certified_snapshot") or 0) == 1 and ven is not None:
        return "archive", ""
    return "", "公告後才收到，而且沒有供應商的當時版本證明"


def order(x: dict) -> tuple:
    z = pd.Timestamp("1900-01-01", tz="UTC")
    r = str(x.get("revision_id") or "")
    return when(x.get("as_of")) or z, when(x.get("vendor_available_at")) or z, int(r) if r.isdigit() else 0, when(x.get("first_seen")) or z


def consensus_before(rows: list, ticker: str, yq: int, published_at, basis: str | None = None, currency: str | None = None, rejected: list | None = None) -> dict | None:
    """公告前最後一份合法的共識。rejected 有給就把不能用的和原因放進去。"""
    t = when(published_at)
    good = []
    for x in rows:
        if x["ticker"] != str(ticker) or int(x["yq"]) != int(yq):
            continue
        m, why = judge(x, t, basis, currency)
        if m:
            good.append({**x, "mode": m})
        elif rejected is not None:
            rejected.append({"sig": x.get("sig"), "eps": x.get("eps"), "as_of": x.get("as_of"), "first_seen": x.get("first_seen"), "why": why})
    return max(good, key=order) if good else None


def surprises(actual: list, rows: list, price: dict, sector: dict) -> pd.DataFrame:
    """actual＝[{ticker, yq, eps, published_at, （eps_basis, currency）}]。每一筆只用它公告以前就公布過的同業事件標準化。算不出來的留下原因；沒有事件、有事件沒覆蓋、樣本不夠分開寫。"""
    out, by = [], {}
    for x in rows:
        by.setdefault((x["ticker"], int(x["yq"])), []).append(x)
    for a in sorted(actual, key=lambda x: when(x["published_at"])):
        rej: list = []
        c = consensus_before(by.get((str(a["ticker"]), int(a["yq"])), []), a["ticker"], a["yq"], a["published_at"], a.get("eps_basis"), a.get("currency"), rej)
        p = price.get((a["ticker"], a["yq"]))
        u = (float(a["eps"]) - c["eps"]) / p if c and p and p > 0 else np.nan
        t = when(a["published_at"])
        past = [x["u"] for x in out if x["sector"] == sector.get(a["ticker"]) and t - pd.Timedelta(days=1096) <= when(x["published_at"]) < t and np.isfinite(x["u"])]
        z = standardise(u, np.array(past), 0)
        out.append({**a, "sector": sector.get(a["ticker"]), "consensus": c["eps"] if c else np.nan, "mode": c["mode"] if c else "", "u": u, "peers": len(past), "z": z, "rejected": len(rej),
                    "why": "" if np.isfinite(z) else ("公告前沒有合法的共識" + (f"（{rej[0]['why']}）" if rej else "")) if c is None else "沒有公告前股價" if not np.isfinite(u) else f"同業已公布的只有 {len(past)} 件，不到 {NEED} 件" if len(past) < NEED else "同業差異為 0"})
    return pd.DataFrame(out)


def matrix(t: pd.DataFrame, dates, tickers: list, q) -> np.ndarray:
    """事件表 → [換股日, 檔] 的分數。公告後第一個交易日開始算 0 天，每 5 天減半，滿 20 天沒有。q＝換股日在 dates 裡的位置。"""
    q, d = np.asarray(q, int), pd.DatetimeIndex(dates)
    out = np.full((len(q), len(tickers)), np.nan)
    if t is None or not len(t):
        return out
    ix = {str(x): j for j, x in enumerate(tickers)}
    for r in t[np.isfinite(t["z"].astype(float))].itertuples():
        j = ix.get(str(r.ticker))
        if j is None:
            continue
        p = when(r.published_at).tz_convert(TZ)
        a = int(np.searchsorted(d, pd.Timestamp(p.date()), side="left" if p.hour * 60 + p.minute <= 13 * 60 + 30 else "right"))       # 收盤前公告＝當天收盤後的名單看得到；收盤後公告＝下一個交易日
        k = np.flatnonzero((q >= a) & (q < a + LIVE))
        out[k, j] = float(r.z) * 2.0 ** (-(q[k] - a) / HALF)
    return out


def earnings_factor(P, q, rows: list, actual: pd.DataFrame | None = None) -> tuple[np.ndarray | None, dict]:
    """N_earnings 的矩陣與說明；沒有合法共識就回傳 None（模組維持 BLOCKED_DATA，不擋別的）。
    actual＝有公告時刻的實際 EPS（ticker, yq, eps, published_at）。沒有的話用季報，但公告時刻未知，只收季末以前的共識，分數從申報期限後才開始。"""
    if not rows:
        return None, {"state": BLOCK, "why": "沒有共識紀錄"}
    from .extra import company_kind, report_due
    from .panel import day_after_deadline
    ev, need = [], {(x["ticker"], int(x["yq"])) for x in rows}
    have = set()
    if actual is not None and len(actual):
        for r in actual.to_dict("records"):
            k = (str(r["ticker"]), int(r["yq"]))
            if k in need and when(r.get("published_at")) is not None:
                ev.append({"ticker": k[0], "yq": k[1], "eps": float(r["eps"]), "published_at": str(r["published_at"]), "eps_basis": r.get("eps_basis"), "currency": r.get("currency")})
                have.add(k)
    fin = getattr(P, "fin", None)
    late = {}
    if fin is not None and len(fin) and "eps" in fin:
        from .signals20 import _single
        w = _single(fin.drop_duplicates(["yq", "ticker"], keep="last").pivot(index="yq", columns="ticker", values="eps").sort_index().astype(float))
        kind = dict(zip((str(x) for x in P.tickers), company_kind(P)))
        for tk, yq in sorted(need - have):
            if yq in w.index and tk in w.columns and np.isfinite(w.at[yq, tk]) and tk in kind:
                ev.append({"ticker": tk, "yq": yq, "eps": float(w.at[yq, tk]), "published_at": str(quarter_end(yq).date())})
                late[(tk, yq)] = day_after_deadline(P.dates, report_due(*divmod(yq, 10))[kind[tk]])
    if not ev:
        return None, {"state": BLOCK, "why": "有共識，但對不到任何一筆實際 EPS"}
    d, px = pd.DatetimeIndex(P.dates), P["close"].astype(float).ffill()
    pos = {str(x): j for j, x in enumerate(P.tickers)}
    a = px.to_numpy()
    price = {}
    for e in ev:
        i = int(np.searchsorted(d, pd.Timestamp(when(e["published_at"]).tz_convert(TZ).date()))) - 1
        if e["ticker"] in pos and i >= 0:
            price[(e["ticker"], e["yq"])] = a[min(i, len(d) - 1), pos[e["ticker"]]]
    sec = dict(zip((str(x) for x in P.tickers), (str(x) for x in P.info.reindex(P.tickers)["sector"]) if getattr(P, "info", None) is not None and "sector" in P.info else ["NA"] * len(P.tickers)))
    t = surprises(ev, rows, price, sec)
    v = t.copy()
    for i, r in t.iterrows():                                                   # 沒有公告時刻的：分數等到申報期限後第一個交易日才開始
        if (r["ticker"], r["yq"]) in late:
            v.at[i, "published_at"] = str((late[(r["ticker"], r["yq"])] - pd.Timedelta(days=1)).date()) + "T18:00:00+08:00"
    m = matrix(v, d, list(P.tickers), q)
    n = int(np.isfinite(t["z"]).sum())
    info = {"state": "OK" if n else BLOCK, "events": len(t), "scored": n, "with_time": len(have), "why": "" if n else "沒有一筆事件湊得到 40 個同業", "reasons": t.loc[~np.isfinite(t["z"]), "why"].value_counts().head(5).to_dict()}
    return (m if n else None), info


def event_row(issuer: str, kind: str, url: str, published_at, received_at, affected: str, link_asof, evidence: str, sign, confidence, version: int = 1) -> dict:
    """登錄一筆跨公司事件。關係要在事件以前就揭露過；方向或占比不明 → sign＝None，只觀察。"""
    if pd.Timestamp(link_asof) >= pd.Timestamp(published_at):
        raise ValueError("供應鏈關係的揭露日要早於事件")
    i = hashlib.sha256(f"{issuer}|{kind}|{url}".encode()).hexdigest()[:20]
    return dict(zip(FIELDS, (i, issuer, kind, str(published_at), str(received_at), int(version), url, affected, str(link_asof), evidence, sign, confidence)))


def clusters(rows: list) -> int:
    """獨立事件數：同一個 event_id 不管影響幾家都只算一次。"""
    return len({r["event_id"] for r in rows})
