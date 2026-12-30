"""v3.53.0 封存的外部收件時間與應封清單（RC18 第 6.1 節、工單 01）。

封存時間以前只有我們自己的程式寫的那一個。現在每一筆正式封存另外上傳成一個獨立的檔（seal_YYYYMMDD.json），放進 GitHub Release：
· 上傳時不准覆蓋。同一天兩個排程同時跑，只有第一個放得進去；之後鏈上的內容要和那個檔的 SHA-256 相同，不同就是競態或被改過；
· GitHub 伺服器自己記 created_at 與 digest，我們改不了。刪掉重傳，時間只會變晚，不會變早。
提交時間（git author／committer date）可以自己指定，所以不拿來當證據。

manifest() 把「應該封存的每一個交易日」各列一列，恰好一個結果：正式、不完整、逾時、失敗、沒有執行、功能還沒裝。"""
from __future__ import annotations

import hashlib
import json

import pandas as pd

LAUNCH_BY = "07:50"                                                      # 最晚啟動；整個流程約 26～40 分鐘
FEATURE_FROM = "2026-12-20"                                              # 3.49.1 裝上封存功能的那一天；之前的交易日不算「漏」
SLOTS = ("23:17", "23:47", "00:17", "00:47", "01:17", "03:17", "05:17", "06:23")
RECEIPT_FROM = "2026-12-29"
STATES = ("正式", "不完整", "逾時", "失敗", "沒有執行", "功能還沒裝", "等候中")


def asset_name(day: str) -> str:
    return f"seal_{str(day).replace('-', '')}.json"


def pack(row: dict) -> bytes:
    """封存鏈的一筆 → 固定順序、固定分隔的 JSON；同一筆永遠得到同一組位元組。"""
    return (json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str) + "\n").encode("utf-8")


def due(chain: list | None, have: list | None) -> dict | None:
    """最近一筆正式封存，如果還沒有收件檔就回傳它。"""
    off = [r for r in chain or [] if r.get("role") in ("official", "official_partial") and str(r.get("data_asof")) >= RECEIPT_FROM]
    if not off:
        return None
    r = max(off, key=lambda x: str(x["data_asof"]))
    return None if asset_name(r["data_asof"]) in {str(x.get("name")) for x in have or []} else r


def lines_name(day: str) -> str:
    return f"lines_{str(day).replace('-', '')}.json"


def lines_row(lines: dict | None, day: str) -> dict | None:
    """登錄線那一天的封存彙整：每一組的雜湊（名單、權重、真正配置都在裡面）、應有幾組、缺哪幾組。"""
    from .rc20_daily import LINES, expected, since
    rows = {}
    for k in LINES:
        for h, log in ((lines or {}).get(k) or {}).items():
            e = next((x for x in reversed(log if isinstance(log, list) else []) if x.get("date") == day and x.get("sealed")), None)
            if e:
                rows[f"{k}|{h}"] = {"hash": e.get("hash"), "at": e.get("at"), "picks": len(e.get("picks") or [])}
    want = [x for x in expected() if since(x.split("|")[0]) <= day]
    miss = [x for x in want if x not in rows]
    if not rows:
        return None
    return {"kind": "lines", "date": day, "expected": len(want), "have": len(rows), "missing": miss, "complete": not miss, "rows": rows}


def parse(assets: list | None) -> list[dict]:
    """GitHub API 的 release assets → [{name, day, at, digest, size}]；看不懂的略過。"""
    out = []
    for x in assets or []:
        n = str((x or {}).get("name") or "")
        if n.startswith("seal_") and n.endswith(".json") and n[5:13].isdigit() and x.get("created_at"):
            out.append({"name": n, "day": f"{n[5:9]}-{n[9:11]}-{n[11:13]}", "at": str(x["created_at"]), "digest": str(x.get("digest") or "").removeprefix("sha256:"), "size": int(x.get("size") or 0)})
    return sorted(out, key=lambda r: r["day"])


def check(chain: list | None, receipts: list | None) -> dict[str, dict]:
    """{日期: {ok, at, why}}：收件檔的雜湊和鏈上那一筆相同，而且伺服器收件時間早於可成交截止，才算外部證明成立。"""
    from .loop import official_map
    from .sealtime import _tz, window
    out, got = {}, {r["day"]: r for r in receipts or []}
    for d, r in official_map(chain).items():
        x = got.get(d)
        if x is None:
            out[d] = {"ok": False, "at": None, "why": "沒有外部收件檔" if d >= RECEIPT_FROM else "3.53.0 以前沒有外部收件"}
            continue
        t, h = _tz(x["at"]), hashlib.sha256(pack(r)).hexdigest()
        if x["digest"] and x["digest"] != h:
            out[d] = {"ok": False, "at": x["at"], "why": "收件檔和封存鏈的內容不同（兩次執行撞在一起，或被改過）"}
        elif not x["digest"]:
            out[d] = {"ok": False, "at": x["at"], "why": "GitHub 沒有給雜湊，不能比對"}
        elif t >= window(d)["cut"]:
            out[d] = {"ok": False, "at": x["at"], "why": f"伺服器 {t:%m/%d %H:%M} 才收到，已過截止"}
        else:
            out[d] = {"ok": True, "at": x["at"], "why": ""}
    return out


def manifest(chain: list | None, receipts: list | None = None, picks_log: list | None = None, now=None) -> pd.DataFrame:
    """應封清單：封存功能裝好以後的每一個交易日恰好一列。"""
    from .loop import expected_date, trading_days
    from .sealtime import _tz, window
    cols = ["資料日", "應封", "結果", "原因", "名單日", "最晚啟動", "截止", "排程", "開始執行", "寫入時間", "執行編號", "伺服器收件", "外部證明", "內容雜湊", "版本"]
    if not chain:
        return pd.DataFrame(columns=cols)
    t, rows, ck = _tz(now), [], check(chain, receipts)
    first = min(str(r["data_asof"]) for r in chain)
    end = max(expected_date(now), max(str(r["data_asof"]) for r in chain))
    by: dict[str, list] = {}
    for r in chain:
        by.setdefault(str(r["data_asof"]), []).append(r)
    order = {"official": 0, "official_partial": 1, "failed": 2, "late": 3}
    zh = {"official": "正式", "official_partial": "不完整", "failed": "失敗", "late": "逾時"}
    for d in sorted({*trading_days(first, end), *by}):                       # 日曆以外卻有封存的日子也列出來，不藏
        w = window(d)
        g = sorted((r for r in by.get(d, []) if r["role"] in order), key=lambda r: order[r["role"]])
        r = g[0] if g else None
        p = (r or {}).get("payload") or {}
        ts, c = p.get("ts") or {}, p.get("contract") or {}
        if r:
            st = zh[r["role"]]
            why = {"正式": "", "不完整": str(c.get("text") or "資料沒定版，隔天 06:00 以後以不完整身分封存"), "失敗": "換股日倒退，不能當正式封存" if c.get("signal_regress") else str(c.get("text") or "資料還沒定版"), "逾時": "過了截止才算出來"}[st]
        elif t < w["cut"]:
            st, why = "等候中", "還沒到截止"
        elif d < FEATURE_FROM:
            st, why = "功能還沒裝", f"封存功能 {FEATURE_FROM} 才裝上"
        else:
            st, why = "沒有執行", "23:00 到截止之間沒有任何一次執行完成"
        x = ck.get(d) or {}
        rows.append({"資料日": d, "應封": d >= FEATURE_FROM, "結果": st, "原因": why, "名單日": p.get("signal_date", ""), "最晚啟動": f"{w['cut']:%Y-%m-%d} {LAUNCH_BY}", "截止": w["cut"].isoformat(timespec="minutes"), "排程": "、".join(SLOTS),
                     "開始執行": (p.get("run") or {}).get("started", ""), "寫入時間": ts.get("sealed", ""), "執行編號": (p.get("run") or {}).get("id", ""), "伺服器收件": x.get("at") or "", "外部證明": "成立" if x.get("ok") else (x.get("why") or ""), "內容雜湊": str((r or {}).get("payload_sha256", ""))[:16], "版本": p.get("model_version", "")})
    return pd.DataFrame(rows, columns=cols)


def tally(m: pd.DataFrame) -> dict:
    """應封幾天、各種結果幾天、外部證明幾天。"""
    d = m[m["應封"]] if len(m) else m
    return {"due": int(len(d)), "by": {k: int((d["結果"] == k).sum()) for k in STATES if len(d) and (d["結果"] == k).any()}, "proved": int((d["外部證明"] == "成立").sum()) if len(d) else 0}
