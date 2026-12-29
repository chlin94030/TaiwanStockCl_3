"""v3.49.7 首次看到的版本（RC14 第 6、7、10、12 頁）：公告、首次收件、可用、決策、最早成交五個時間分開存；修訂另列一版，不覆寫。

兩個用途
1. 資料表（月營收、季財報、集保、產業分類）：Store 每次寫入前先過這裡。新的鍵或內容改變才新增一列（附收到時間與版次）；
   3.49.7 第一次執行時已經在庫裡的舊資料標 backfill＝True（收到時間不明），不能拿來證明「當時看得到」。
2. 重大訊息：以公司＋公告時間＋主旨為識別碼去重，附五個時間；內容改變＝新版本。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd

from . import sessions as SS

TZ = "Asia/Taipei"
TRACK = {"revenue": ("revenue",), "fin": ("revenue", "gross", "op", "net", "eps"), "holders": ("big400", "big1000", "retail50", "holders"), "info": ("sector", "name"), "bs": ("assets", "liab", "equity", "cfo", "cfi")}
SEAL_HOUR = 23


def _now(now=None) -> pd.Timestamp:
    t = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    return (t.tz_localize(TZ) if t.tzinfo is None else t.tz_convert(TZ)).floor("s")


def _sig(f: pd.DataFrame, cols: list) -> pd.Series:
    """內容指紋：數值取 6 位有效數字，避免浮點尾差被當成修訂。"""
    x = pd.DataFrame(index=f.index)
    for c in cols:
        x[c] = f[c].map(lambda v: "" if pd.isna(v) else (f"{float(v):.6g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)))
    return x.astype(str).agg("|".join, axis=1) if len(x) else pd.Series(dtype=str)


class FirstSeen:
    def __init__(self, raw: Path | str):
        self.dir = Path(raw) / "_first"

    def path(self, ds: str) -> Path:
        return self.dir / f"{ds}.parquet"

    def read(self, ds: str) -> pd.DataFrame:
        p = self.path(ds)
        return pd.read_parquet(p) if p.is_file() else pd.DataFrame()

    def ingest(self, ds: str, frame: pd.DataFrame, keys: list, old: pd.DataFrame | None = None, now=None) -> dict:
        """frame＝這次收到的資料；old＝庫裡原有的（只在第一次啟用時用來登記舊資料）。回傳新增與修訂筆數。"""
        cols = [c for c in TRACK.get(ds, ()) if c in frame]
        if not cols or frame.empty:
            return {"new": 0, "revised": 0}
        h = self.read(ds)
        t = _now(now).isoformat()
        if h.empty and old is not None and len(old):
            b = old[[c for c in [*keys, *cols] if c in old]].drop_duplicates(keys, keep="last").copy()
            b["sig"], b["first_seen"], b["version"], b["backfill"] = _sig(b, [c for c in cols if c in b]), "", 0, True
            h = b
        f = frame[[*keys, *cols]].drop_duplicates(keys, keep="last").copy()
        f["ticker"] = f["ticker"].astype(str)
        f["sig"] = _sig(f, cols)
        if h.empty:
            add = f.assign(first_seen=t, version=1, backfill=False)
            new, rev = len(add), 0
        else:
            last = h.sort_values("version", kind="stable").drop_duplicates(keys, keep="last")[[*keys, "sig", "version"]].rename(columns={"sig": "sig0", "version": "v0"})
            m = f.merge(last, on=keys, how="left")
            fresh, chg = m["v0"].isna(), m["v0"].notna() & (m["sig"] != m["sig0"])
            new, rev = int(fresh.sum()), int(chg.sum())
            add = m[fresh | chg].copy()
            add["version"] = add["v0"].fillna(0).astype(int) + 1
            add = add.drop(columns=["sig0", "v0"]).assign(first_seen=t, backfill=False)
        if len(add) or not self.path(ds).is_file():
            out = pd.concat([x for x in (h, add) if len(x)], ignore_index=True) if len(h) or len(add) else add
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = self.path(ds).with_suffix(".tmp")
            out.to_parquet(tmp, index=False)
            tmp.replace(self.path(ds))
        return {"new": new, "revised": rev}

    def asof(self, ds: str, keys: list, when, allow_backfill: bool = False) -> pd.DataFrame:
        """when 當時已經收到的最新版本。收到時間不明的舊資料預設不給（allow_backfill=True 時附 backfill 欄）。"""
        h = self.read(ds)
        if h.empty:
            return h
        w = _now(when)
        seen = pd.to_datetime(h["first_seen"].where(h["first_seen"] != "", None), utc=True)
        ok = (seen <= w.tz_convert("UTC")).fillna(False) | (h["backfill"] & allow_backfill)
        return h[ok].sort_values("version", kind="stable").drop_duplicates(keys, keep="last").reset_index(drop=True)

    def summary(self) -> dict:
        out = {}
        for ds in TRACK:
            h = self.read(ds)
            if h.empty:
                continue
            live = h[~h["backfill"].astype(bool)]
            out[ds] = {"rows": int(len(h)), "timed": int(len(live)), "revised": int((live["version"] > 1).sum()), "backfill": int(h["backfill"].sum()), "since": str(live["first_seen"].min())[:19] if len(live) else None}
        return out


# ---------------------------------------------------------------- 事件的五個時間
def _open(d) -> pd.Timestamp:
    return pd.Timestamp(d).tz_localize(TZ) + pd.Timedelta(minutes=SS.hours("TW", d)[0])


def _close(d) -> pd.Timestamp:
    return pd.Timestamp(d).tz_localize(TZ) + pd.Timedelta(minutes=SS.hours("TW", d)[1])


def next_open(t: pd.Timestamp) -> pd.Timestamp:
    d = t.date()
    for k in range(30):
        x = d + pd.Timedelta(days=k)
        if SS.trading("TW", x) and _open(x) > t:
            return _open(x)
    raise ValueError("30 天內找不到交易日（行事曆沒有涵蓋）")


def times(announced: str | None, received) -> dict:
    """公告、首次收件、可用（兩者較晚）、決策（可用之後第一次 23:00 封存）、最早成交（盤中＝可用後一分鐘；否則下一個開盤）。公告時間不明 → 用收件時間，並標明。
    v3.49.8（RC15 第 11 頁）：earliest_trade 是「市場最早能反應的時間」，不是模型能用的時間。23:11 才收到的公告，隔天 09:00 市場就反應了，但模型要到隔天 23:00 才封存、再隔一個交易日 09:00 才能執行 → 另存 model_trade。
    path＝這則消息只能進哪一條路徑：正式日榜（23:00 前收到）、盤前（收盤後到 08:30 前收到，只作風險提示）、盤中。"""
    r = _now(received)
    a = _now(announced) if announced else None
    use = max(a, r) if a is not None else r
    seal = use.normalize() + pd.Timedelta(hours=SEAL_HOUR)
    seal = seal if seal >= use else seal + pd.Timedelta(days=1)
    d = use.date()
    live = SS.trading("TW", d) and _open(d) <= use < _close(d) - pd.Timedelta(minutes=1)
    trade = (use + pd.Timedelta(minutes=1)).ceil("min") if live else next_open(use)
    iso = lambda x: x.isoformat() if x is not None else ""                                          # noqa: E731
    return {"announced": iso(a), "received": iso(r), "usable": iso(use), "decision": iso(seal), "earliest_trade": iso(trade), "announced_known": a is not None, "model_trade": iso(next_open(seal)),
            "path": "盤中" if live else ("正式日榜" if use.normalize() + pd.Timedelta(hours=SEAL_HOUR) >= use and use.hour >= 13 else "盤前")}


FIX = ("更正", "補充", "修正", "澄清", "撤銷", "取消")


def parent_of(r: dict, seen: dict) -> str | None:
    """更正、補充類公告 → 找同一家公司 30 天內主旨最像的原公告；找不到就不硬連。"""
    import difflib
    t = str(r.get("title") or "")
    if not any(w in t for w in FIX):
        return None
    core = t
    for w in (*FIX, "公告", "本公司", "代子公司", "先前", "內容", "："):
        core = core.replace(w, "")
    best, score = None, 0.5
    for i, x in seen.items():
        if x["ticker"] != str(r.get("ticker")) or i == event_id(r):
            continue
        try:
            gap = (pd.Timestamp(r.get("date")) - pd.Timestamp(x["date"])).days
        except ValueError:
            continue
        if not 0 <= gap <= 30:
            continue
        o = x["title"]
        for w in (*FIX, "公告", "本公司", "代子公司", "先前", "內容", "："):
            o = o.replace(w, "")
        s = difflib.SequenceMatcher(None, core, o).ratio()
        if s > score:
            best, score = i, s
    return best


def event_id(r: dict) -> str:
    """公司＋日期＋時間＋主旨前 80 字；同一則公告重抓不會變成兩件事。"""
    return hashlib.sha256("|".join(str(r.get(k) or "").strip()[:80] for k in ("ticker", "date", "clock", "title")).encode()).hexdigest()[:20]


def record_events(path, rows: list[dict], state: str, now=None, sources: list | None = None) -> dict:
    """重大訊息追加到 JSONL。v3.49.8：每次執行都寫一列來源紀錄（心跳），包括「成功、但沒有新公告」；之後才分得出當天是沒有公告、沒有收到、還是根本沒有執行。
    更正、補充類公告用 parent 連回原公告，原公告不改寫。過期檔案裡的舊公告不記成新收件。"""
    p = Path(path)
    seen = {}
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                x = json.loads(line)
                if x.get("kind") == "event":
                    seen[x["id"]] = x
    t, add, rev = _now(now), [], 0
    for r in rows:
        if r.get("stale") is True and event_id(r) not in seen:
            continue
        i, body = event_id(r), {k: str(r.get(k) or "") for k in ("ticker", "name", "title", "detail", "date", "clock")}
        h = hashlib.sha256(json.dumps(body, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
        o = seen.get(i)
        if o and o["hash"] == h:
            continue
        v = (o["version"] + 1) if o else 1
        rev += bool(o)
        pa = parent_of(r, seen)
        x = {"kind": "event", "id": i, "version": v, "hash": h, **body, **times(r.get("at") or None, t), **({"parent": pa} if pa else {})}
        seen[i] = x
        add.append(x)
    n_ev = len(add)
    add.append({"kind": "source", "state": state, "received": t.isoformat(), "listed": len(rows), "new": n_ev - rev, "revised": rev,
                **({"sources": [{k: s.get(k) for k in ("name", "ok", "n", "error", "file_date")} for s in sources]} if sources else {})})
    if add:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a", encoding="utf-8") as f:
            f.write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in add))
    return {"new": len([x for x in add if x["kind"] == "event"]) - rev, "revised": rev, "state": state}
