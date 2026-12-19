"""3.47 P0-03 逐欄可知時點（point-in-time）。

每一筆附加因子都要說清楚「什麼時候可以知道」。決策在收盤時做，所以某個值只能從
「可知時點 ≤ 當天收盤」的那個交易日起使用；收盤後才公布（例如三大法人約 15:00）就延到下一次訊號。
同一期間有多個版本（修訂重發）時，只從新版本公布之後才換用新值；晚到的舊版本不能蓋掉已公布的新版本。
超過 120 天沒有更新的值視為過期（缺值，不補零）。
事件格式（長表）：ticker, field, value, available_at（含時區）, period_end（選填，預設＝公布日）, revision（選填，預設 1）, source（選填）
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace

import numpy as np
import pandas as pd

from .sessions import hours, local

FIELDS = ("flows", "sales", "accel", "earnings", "margin", "pe", "pb", "quality", "tracking", "spread")
MAX_AGE = pd.Timedelta(days=120)
POLICY = "per-column-v1"
TZ_RE = re.compile(r"(?:Z|[+-]\d\d:\d\d)$")


def _closes(sessions: pd.DatetimeIndex, m: str) -> pd.Series:
    z = local(m).tz
    return pd.Series([pd.Timestamp(d).tz_localize(z) + pd.Timedelta(minutes=hours(m, d)[1]) for d in sessions], index=sessions)


def normalize(events: pd.DataFrame, m: str) -> pd.DataFrame:
    need = {"ticker", "field", "value", "available_at"}
    if not need <= set(events):
        raise ValueError("事件缺少欄位：" + ", ".join(sorted(need - set(events))))
    e = events.copy()
    e["ticker"] = e["ticker"].astype(str).str.strip().str.upper()
    e["field"] = e["field"].astype(str).str.strip()
    bad = set(e["field"]) - set(FIELDS)
    if bad:
        raise ValueError("不認得的欄位：" + ", ".join(sorted(bad)))
    av = e["available_at"].astype(str)
    if not av.str.contains(TZ_RE).all():
        raise ValueError("available_at 必須含時區（例如 2026-12-15T15:00:00+08:00）")
    e["available_at"] = pd.to_datetime(av, utc=True, format="mixed", errors="raise").dt.tz_convert(local(m).tz)
    pe = e["period_end"] if "period_end" in e else pd.Series("", index=e.index)
    pe = pe.astype(str).where(pe.astype(str).str.len() > 0, e["available_at"].dt.strftime("%Y-%m-%d"))
    e["period_end"] = pd.to_datetime(pe, format="%Y-%m-%d", errors="raise")
    if (e["period_end"] > e["available_at"].dt.tz_localize(None).dt.normalize()).any():
        raise ValueError("period_end 不能晚於公布日（資料期間尚未結束就公布，時點可疑）")
    e["revision"] = pd.to_numeric(e["revision"], errors="raise").astype(int) if "revision" in e else 1
    e["value"] = pd.to_numeric(e["value"], errors="raise").astype(float)
    if not np.isfinite(e["value"]).all():
        raise ValueError("事件值需為有限數字")
    if e.duplicated(["ticker", "field", "period_end", "revision"]).any():
        raise ValueError("同一檔、同一欄、同一期間、同一版本重複")
    return e


def as_known(events: pd.DataFrame, sessions, m: str, tickers=None) -> dict:
    """{field: DataFrame[交易日 × 代碼]}：每個交易日收盤時已經可以知道的最新值（依期間、再依版本）。"""
    e = normalize(events, m)
    sessions = pd.DatetimeIndex(sessions)
    closes = _closes(sessions, m)
    cols = sorted(set(e["ticker"]) if tickers is None else tickers)
    out = {}
    for field, g in e.groupby("field"):
        w = pd.DataFrame(np.nan, index=sessions, columns=cols)
        for t, h in g.groupby("ticker"):
            if t not in w.columns:
                continue
            h = h.sort_values("available_at", kind="stable")
            av = h["available_at"].tolist()
            key = list(zip(h["period_end"], h["revision"]))
            vals, k, best, best_at = h["value"].tolist(), 0, None, None
            col = np.full(len(sessions), np.nan)
            for i, c in enumerate(closes):
                while k < len(av) and av[k] <= c:
                    if best is None or key[k] >= best[0]:
                        best, best_at = (key[k], vals[k]), av[k]
                    k += 1
                if best is not None and c - best_at <= MAX_AGE:
                    col[i] = best[1]
            w[t] = col
        out[field] = w
    return out


def digest_events(events: pd.DataFrame) -> str:
    cols = [c for c in ("ticker", "field", "value", "available_at", "period_end", "revision", "source") if c in events]
    blob = events[cols].astype(str).sort_values(cols).to_csv(index=False).encode()
    return hashlib.sha256(blob).hexdigest()


def attach(feed, events: pd.DataFrame):
    """把逐欄時點的事件併進日線 Feed：附加因子全部改用 as_known 的結果，標記 pit（新的規則識別碼）。"""
    k = as_known(events, feed.c.index, feed.market, list(feed.c.columns))
    extra = {f: v.reindex(index=feed.c.index, columns=feed.c.columns) for f, v in k.items()}
    return replace(feed, extra=extra, pit=POLICY, events_hash=digest_events(events))


def from_wide(v: pd.DataFrame, cols: list, m: str) -> pd.DataFrame:
    """CSV 寬表的逐欄時點：<欄位>_available_at（必填）、<欄位>_period_end、<欄位>_revision（選填）→ 事件長表。"""
    rows = []
    for k in cols:
        a = f"{k}_available_at"
        if a not in v:
            raise ValueError(f"使用逐欄時點時，每個附加因子都要有 {a}")
        use = v[k].astype(str).ne("")
        if (v.loc[use, a].astype(str).eq("")).any():
            raise ValueError(f"{k} 有值但沒有 {a}")
        part = pd.DataFrame({"ticker": v.loc[use, "ticker"], "field": k, "value": v.loc[use, k], "available_at": v.loc[use, a]})
        part["period_end"] = v.loc[use, f"{k}_period_end"].astype(str) if f"{k}_period_end" in v else ""
        part["revision"] = v.loc[use, f"{k}_revision"] if f"{k}_revision" in v else 1
        rows.append(part)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["ticker", "field", "value", "available_at"])
