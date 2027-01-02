"""v3.58.0 應跑台帳（RC23-24）：每個交易日該完成的事、什麼時候第一次看到它完成、漏了沒有。

看門狗以前只知道「現在缺什麼」，補好以後就看不出那天漏過。這裡把每一天、每一項留一列，只增不改：
  準時  截止以前看到完成　　補做  截止以後才看到完成（不會改寫成準時）　　漏  一直沒有看到　　等  還沒到截止
完成時間是「看門狗第一次看到它好了」的時間，每小時看一次，所以最多晚記一小時。封存只認開盤前截止，截止後的補算一律算漏。
另外累計每天用掉幾分鐘的 GitHub 機器，超過上限就先停掉可以延後的工作。"""
from __future__ import annotations

import pandas as pd

ITEMS = {  # 代號：(名稱, 截止＝名單日之後第幾個交易日, 幾點幾分)
    "data": ("每日行情", 1, 8, 30), "lines": ("登錄線名單", 1, 8, 30), "seal": ("正式封存", 1, 8, 30), "morning": ("盤前日報", 1, 8, 50), "settle": ("每日結算", 1, 12, 0)}
KEEP, CAP_MIN = 70, 300                                               # 留幾個交易日；一天最多幾分鐘（GitHub 免費額度每月 2,000 分鐘只限私人儲存庫，公開的不限；這是防跑不停的保險）
ZH = {"ok": "準時", "late": "補做", "miss": "漏", "wait": "等"}


def due(day: str, item: str) -> pd.Timestamp:
    from .loop import next_trading
    _, plus, h, m = ITEMS[item]
    d = next_trading(day) if plus else day
    return pd.Timestamp(f"{d} {h:02d}:{m:02d}", tz="Asia/Taipei")


def note(st: dict, checks: list[dict], day: str, now: pd.Timestamp) -> dict:
    """每次看門狗醒來記一次。day＝最近一個該有資料的交易日。已經寫下的完成時間不會再改。"""
    book = {k: {i: dict(v) for i, v in x.items()} for k, x in (st.get("duty") or {}).items()}
    row = book.setdefault(day, {})
    by = {c["id"]: c for c in checks}
    for i in ITEMS:
        c = by.get(i)
        if c is None:                                                        # 這一項今天還沒開始檢查（例如清晨以前的盤前日報）
            continue
        x = row.setdefault(i, {"done": None, "why": ""})
        if x["done"]:
            continue
        if c["ok"] and not (i == "seal" and now >= due(day, i)):
            x |= {"done": now.isoformat(), "why": ""}
        elif not c["ok"]:
            x["why"] = str(c["text"])[:120]
    return {**st, "duty": {k: book[k] for k in sorted(book)[-KEEP:]}}


def state(x: dict | None, day: str, item: str, now: pd.Timestamp) -> str:
    d = due(day, item)
    if x and x.get("done"):
        return "ok" if pd.Timestamp(x["done"]) <= d else "late"
    return "wait" if now < d else "miss"


def table(st: dict, now: pd.Timestamp, n: int = 20) -> dict:
    """畫面與驗收用：{days, rows: [{item, name, cells, ok, late, miss}], minutes: [(日, 分)]}。"""
    book = st.get("duty") or {}
    days = sorted(book)[-n:]
    rows = []
    for i, (zh, *_x) in ITEMS.items():
        c = [state(book[d].get(i), d, i, now) for d in days]
        rows.append({"item": i, "name": zh, "cells": c, "why": [(book[d].get(i) or {}).get("why", "") for d in days], **{k: c.count(k) for k in ("ok", "late", "miss")}})
    return {"days": days, "rows": rows, "minutes": [(d, minutes(st, d)) for d in days]}


def minutes(st: dict, day: str) -> float:
    """那天（台北日期）自動驗效自己用掉幾分鐘；每日研究與日報的時間在各自的流程紀錄，不在這裡。"""
    return round(sum(float(r.get("seconds") or 0) for r in st.get("runs") or [] if str(r.get("begin") or "")[:10] == day) / 60, 1)


def over(st: dict, now: pd.Timestamp) -> bool:
    """今天已經用超過上限：重的工作（重播、長歷史、補價）延到明天；封存、結算、看門狗照做。"""
    return minutes(st, str(now.date())) >= CAP_MIN


def html(t: dict) -> str:
    if not t.get("days"):
        return "<p class='nt'>第一次回報後開始記；每個交易日一格。</p>"
    li = "".join(f"<li><b>{r['name']}</b><i>{''.join(f'<s class={chr(39)}{c}{chr(39)} title={chr(39)}{d[5:]} {ZH[c]}{chr(39)}></s>' for d, c in zip(t['days'], r['cells']))}</i><em>{r['ok']} 準時" + (f"、{r['late']} 補做" if r["late"] else "") + (f"、{r['miss']} 漏" if r["miss"] else "") + "</em></li>" for r in t["rows"])
    return f"<ul class='du'>{li}</ul><p class='nt'><span class='du-k'><s class='ok'></s>準時<s class='late'></s>補做<s class='miss'></s>漏<s class='wait'></s>還沒到</span>　{t['days'][0][5:].replace('-', '/')}～{t['days'][-1][5:].replace('-', '/')}；補做的不會改記成準時。</p>"


CSS = """
.stMarkdown ul.du { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .du li { display:grid; grid-template-columns:84px minmax(0,1fr) 150px; gap:0 14px; align-items:center; margin:0 !important; padding:6px 0 !important; border-top:1px solid var(--line2); font-size:13px !important; } .du li:first-child { border-top:0; } .du b { font-weight:600; color:var(--strong); } .du i { display:flex; gap:3px; } .du i s { flex:1 1 0; max-width:18px; height:18px; } .du s, .du-k s { display:inline-block; border-radius:4px; background:var(--track); text-decoration:none; } .du s.ok, .du-k s.ok { background:var(--b); } .du s.late, .du-k s.late { background:var(--warn); } .du s.miss, .du-k s.miss { background:var(--panel); box-shadow:inset 0 0 0 2px var(--warn); } .du em { font-style:normal; font-size:12.5px; color:var(--muted); text-align:right; } .du-k { white-space:nowrap; } .du-k s { width:11px; height:11px; margin:0 4px 0 10px; vertical-align:-1px; } .du-k s:first-child { margin-left:0; } @media (max-width:560px) { .du li { grid-template-columns:74px minmax(0,1fr); } .du em { grid-column:2; text-align:left; } .du i { gap:2px; } }
"""
