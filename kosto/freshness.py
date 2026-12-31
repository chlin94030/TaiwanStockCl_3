"""資料新鮮度燈號。v3.28：每個交易日 15:13 起每 30 分鐘檢查一次（收盤 → 法人 → 21:07 起融資券），有新資料就更新、名單算完先發布；
GitHub 排程常延遲或被略過，所以不再只靠一兩個固定時間（見 scripts/fresh_check.py、docs/v3.28_notes.md）。"""
from __future__ import annotations

import pandas as pd

from . import sessions as SS

TZ = "Asia/Taipei"
RUNNING = ("queued", "in_progress", "waiting", "requested", "pending")
EVENT = {"schedule": "排程", "push": "上傳程式", "workflow_dispatch": "手動／自動續跑"}


FIRST = 15 * 60 + 13          # v3.28 第一次檢查（收盤行情 14:30 後公布）
EXPECT = 18 * 60              # 18:00 之後「今天」的研究就應該出來
RED_AT = 20 * 60 + 30         # 20:30 還沒有 → 紅燈＋立即更新


def run_minutes(r: dict | None) -> float | None:
    t0, t1 = _tpe((r or {}).get("created")), _tpe((r or {}).get("updated"))
    return (t1 - t0).total_seconds() / 60 if t0 is not None and t1 is not None else None


def is_check(r: dict | None) -> bool:
    """v3.28 排程檢查後直接結束的執行（成功、不到 4 分鐘）：不是真正的更新。"""
    m = run_minutes(r)
    return bool(r) and r.get("conclusion") == "success" and r.get("status") not in RUNNING and m is not None and m < 4


def pick_run(history: list | None) -> dict | None:
    """燈號要看的那一次：正在執行（含排隊）優先，否則最近一次「真正的」執行（略過只檢查的那幾次）。"""
    h = list(history or [])
    for r in h:
        if r.get("status") in RUNNING:
            return r
    for r in h:
        if not is_check(r):
            return r
    return h[0] if h else None


def expected_data_day(now: pd.Timestamp, cutoff: int = EXPECT) -> pd.Timestamp:
    """現在這個時間點，每日研究「應該」已經涵蓋到哪一個交易日：18:00 後＝今天（v3.28：15:13 起每 30 分鐘檢查），之前＝前一個交易日。
    v3.50.0：國定假日與臨時休市也要跳過。以前只跳過週末，連假後第一個交易日開盤前會誤判「資料過期」。"""
    d = pd.Timestamp(now.date())
    if now.hour * 60 + now.minute < cutoff:
        d -= pd.Timedelta(days=1)
    return SS.last_open(d)


FINAL = 30                     # v3.56.0 每天 23:00 以後才定版；隔天 00:30 還沒有，才算落後
MARKS = (("price", "收盤價", 14 * 60 + 45), ("institutional", "三大法人", 16 * 60), ("margin", "融資融券", 21 * 60), ("seal", "定版封存", 23 * 60))


def final_day(now: pd.Timestamp) -> pd.Timestamp:
    """v3.56.0 現在「最晚」該有哪一天的定版資料：當天 23:00 以後才定版，所以要到隔天 00:30 才要求今天的。
    以前 18:00 一到就把前一天的定版名單整個收起來，寫「今日排名暫停」；其實那時今天的融資券還沒公布，昨天那份就是最新的定版。"""
    n = pd.Timestamp(now)
    return expected_data_day((n.tz_localize(None) if n.tzinfo else n) - pd.Timedelta(minutes=FINAL), 24 * 60)


def stage(now: pd.Timestamp, last) -> str:
    """fresh＝最新；wait＝今天已收盤、資料整理中（手上是前一天的定版）；late＝真的落後，要停下來。"""
    n, d = pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now), pd.Timestamp(last).normalize()
    if d < final_day(n):
        return "late"
    today = n.normalize() if n.hour * 60 + n.minute >= FINAL else n.normalize() - pd.Timedelta(days=1)
    return "wait" if SS.is_open(today) and _prev_open(today) <= d < today and (n - today).total_seconds() >= (13 * 60 + 30) * 60 else "fresh"


def steps(now: pd.Timestamp, last, dates: dict | None = None, sealed: str = "") -> list[dict]:
    """今天這一輪資料走到哪裡：收盤價 → 三大法人 → 融資融券 → 定版封存。done＝App 手上已經有；due＝平常公布的時間（分鐘）。沒開盤的日子看上一個交易日。"""
    n = pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now)
    day = SS.last_open(n.normalize() if n.hour * 60 + n.minute >= 13 * 60 + 30 else n.normalize() - pd.Timedelta(days=1))
    day = max(day, pd.Timestamp(last).normalize())             # 手上的資料比日曆算的還新：以手上的為準，兩處日期才會一致
    h = {**{k: str(v)[:10] for k, v in (dates or {}).items() if v}, "price": str(pd.Timestamp(last).date()), "seal": str(sealed or "")[:10]}
    out = []
    for k, zh, m in MARKS:
        at = day + pd.Timedelta(minutes=m)
        ok = h.get(k, "") >= str(day.date())
        out.append({"id": k, "zh": zh, "day": day, "at": f"{m // 60:02d}:{m % 60:02d}", "done": ok, "state": "ok" if ok else "run" if n >= at else "next"})
    return out


def _prev_open(d: pd.Timestamp) -> pd.Timestamp:
    return SS.last_open(d - pd.Timedelta(days=1))


def _tpe(x) -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(x)
        if pd.isna(t):                    # v3.34.1：None／空字串會變成 NaT，NaT 不能格式化（12/08 22:27 線上 ValueError）
            return None
        t = t.tz_localize("UTC") if t.tzinfo is None else t
        return t.tz_convert(TZ)
    except Exception:  # noqa: BLE001
        return None


def run_desc(run: dict | None) -> str:
    """「最近一次執行 11/02 21:52（排程）成功」之類的說明（放在燈號的滑鼠提示）。"""
    if not run:
        return ""
    t = _tpe(run.get("created"))
    res = {"success": "成功", "failure": "失敗", "cancelled": "已取消", "skipped": "略過"}.get(run.get("conclusion") or "",
                                                                                    "執行中" if run.get("status") in RUNNING else "")
    return f"最近一次執行 {t:%m/%d %H:%M}（{EVENT.get(run.get('event'), run.get('event') or '')}）{res}" if t is not None else ""


def run_rows(history: list | None) -> list[dict]:
    """v2.5 最近幾次自動更新：開始時間、觸發方式、結果、耗時、連結（讓使用者自己判斷是失敗、取消還是被延遲）。"""
    out = []
    for r in history or []:
        t0, t1 = _tpe(r.get("created")), _tpe(r.get("updated"))
        running = r.get("status") in RUNNING
        res = "執行中" if running else {"success": "成功", "failure": "失敗", "cancelled": "已取消", "skipped": "略過"}.get(
            r.get("conclusion") or "", r.get("conclusion") or "")
        mins = int((t1 - t0).total_seconds() // 60) if (t0 is not None and t1 is not None and not running) else None
        out.append({"start": f"{t0:%m/%d %H:%M}" if t0 is not None else "", "event": EVENT.get(r.get("event"), r.get("event") or ""),
                    "result": res, "minutes": mins, "url": r.get("url", "")})
    return out


def fail_streak(history: list | None) -> int:
    """最近連續失敗的次數（略過執行中的那一次）。"""
    n = 0
    for r in history or []:
        if r.get("status") in RUNNING:
            continue
        if r.get("conclusion") == "failure":
            n += 1
        elif r.get("conclusion") in ("success",):
            break
    return n


def status(now: pd.Timestamp, last: pd.Timestamp, run: dict | None, history: list | None = None) -> tuple[str, str, str]:
    """(燈號, 文字, 連結)。綠＝已完成（已是最新）；黃＝執行中（保留上一版）／延遲／可能休市；紅＝失敗或今晚的自動更新沒有啟動。
    run＝GitHub Actions 最近一次執行 {status, conclusion, created, event, url}（本機模式為 None）；
    history＝最近幾次執行（新到舊，v2.5：用來說明「資料落後幾天、前面失敗幾次」）。"""
    last = pd.Timestamp(last)
    if history:
        run = pick_run(history) or run
    elif run is not None and is_check(run):
        run = None
    url = (run or {}).get("url", "")
    exp = expected_data_day(now)
    behind = SS.opens_between(last, exp)
    lag = f"｜研究資料只到 {last:%m/%d}（應到 {exp:%m/%d}）" if behind else ""
    nf = fail_streak(history)
    fails = f"｜之前連續 {nf} 次更新失敗" if nf else ""
    if run and run.get("status") in RUNNING:
        t = _tpe(run.get("created"))
        why = EVENT.get(run.get("event"), "")
        start = f"{why}觸發，{t:%H:%M} 開始，" if t is not None else ""
        # v3.14（同儕評審 4.2）：執行中一律黃燈＝「執行中（保留上一版）」；上一版名單照常可用，不再因先前失敗顯示紅燈
        return "amber", f"每日更新執行中，上一版名單照常可用（{start}名單約 30～60 分鐘先出）{lag}{fails}", url
    if run and run.get("conclusion") == "failure":
        return "red", f"最近一次更新失敗（點此看原因）{lag}{fails if nf > 1 else ''}", url
    hm = now.hour * 60 + now.minute
    if last >= exp:
        if SS.is_open(now) and 13 * 60 + 30 <= hm < EXPECT and last < pd.Timestamp(now.date()):
            return "green", "已是最新｜今日收盤後 15:13 起更新（每 30 分鐘檢查）", url
        return "green", "已是最新", url
    t = _tpe((run or {}).get("created"))
    due = (exp + pd.Timedelta(minutes=FIRST)).tz_localize(TZ)              # 15:13 第一次檢查之後
    late_today = (pd.Timestamp(now.date()) == exp and EXPECT <= hm and last >= _prev_open(exp))
    if late_today and not (run and t is not None and t >= due and run.get("conclusion") == "success"):
        cancelled = bool(run and t is not None and t >= due and run.get("conclusion") == "cancelled")
        seen = f"（最近一次真正執行：{t:%m/%d %H:%M}）" if t is not None else ""
        if hm >= RED_AT:                     # v3.28：20:30 還沒有就明講並給「立即更新」
            return "red", ("今天收盤後的自動更新" + ("被取消" if cancelled else "GitHub 還沒觸發或還沒完成") + seen
                           + "；每 30 分鐘會再試，也可以按「立即更新」"), url
        return "amber", "今天收盤後的更新還沒完成（GitHub 排程延遲）" + seen + "；每 30 分鐘會再試", url
    if run and t is not None and t >= due:
        if run.get("conclusion") == "success":            # 之後已成功跑過但沒有新資料 → 多半是休市（或資料源延遲）
            return "amber", f"已更新，沒有 {exp:%m/%d} 的資料（休市？）", url
        return "amber", f"{exp:%m/%d} 的更新被取消，30 分鐘後會再試", url
    if run is not None:
        return "red", f"{exp:%m/%d} 的自動更新沒有啟動（GitHub 排程延遲），可按「立即更新」", url
    if behind <= 1:
        return "amber", f"資料到 {last:%m/%d}（中間若為臨時休市屬正常）", url
    return "red", f"資料落後：應更新到 {exp:%m/%d}", url


def should_dispatch(now: pd.Timestamp, last, history: list | None, margin_late: bool = False, unsealed: str = "") -> tuple[bool, str]:
    """v3.28 App 自動補跑：交易日 15:40～01:30，資料該更新卻沒有更新、沒有任何執行中的更新、最近 40 分鐘也沒有人啟動過 → 請 GitHub 開始。
    v3.52.0：unsealed＝現在在封存時段、而那一天還沒有正式封存（kosto.sealtime.seal_need）→ 時段外也補跑，趕在開盤前。"""
    hm = now.hour * 60 + now.minute
    day = pd.Timestamp(now.date()) if hm >= 90 else pd.Timestamp(now.date()) - pd.Timedelta(days=1)
    if not unsealed and (not SS.is_open(day) or not (hm >= 15 * 60 + 40 or hm < 90)):
        return False, "不在自動補跑時段"
    h = list(history or [])
    if any(r.get("status") in RUNNING for r in h):
        return False, "已有更新在執行"
    t0 = _tpe(h[0].get("created")) if h else None
    if t0 is not None and (now - t0).total_seconds() < 40 * 60:
        return False, "40 分鐘內已有執行"
    if unsealed:
        return True, f"{unsealed[5:].replace('-', '/')} 的名單還沒有正式封存"
    stale = pd.Timestamp(last) < day
    if stale or (margin_late and (hm >= 21 * 60 + 45 or hm < 90)):
        return True, ("今天的研究資料還沒更新" if stale else "融資券還沒補上")
    return False, "資料已是最新"


def margin_note(now: pd.Timestamp, price_day, margin_day, running: bool = False) -> str:
    """v3.26 收盤資料已更新、融資券（證交所約 21:00～21:30 公布）還沒有時的說明：依時間講清楚「什麼時候會補上、為什麼還沒有」。"""
    try:
        p, m = pd.Timestamp(price_day), pd.Timestamp(margin_day)
    except Exception:  # noqa: BLE001
        return ""
    if pd.isna(p) or pd.isna(m) or m >= p:
        return ""
    hm = now.hour * 60 + now.minute
    today = pd.Timestamp(now.date()) == p.normalize()
    if running:
        return "｜融資券補上中（更新執行中，名單算完會先發布）"
    if today and hm < 21 * 60 + 30:
        return "｜融資券約 21:00～21:30 公布，21:07 起每 20 分鐘檢查，公布後約 30～40 分鐘補上"
    if today and hm < 23 * 60 + 30:
        return "｜融資券還沒補上（證交所延遲公布或 GitHub 排程延遲；每 20～30 分鐘會再試，也可按「立即更新」）"
    return f"｜融資券只到 {m:%m/%d}、待補（備援排程會再試，也可按「立即更新」）"


STATE_ZH = {"green": "已完成", "amber": "執行中或延遲", "red": "失敗"}


def state_label(level: str, text: str) -> str:
    """v3.14 五種更新狀態（同儕評審 4.2）：已完成／執行中（保留上一版）／部分完成／延遲／失敗。"""
    if "執行中" in text:
        return "執行中（保留上一版）"
    if level == "green":
        return "部分完成" if "融資" in text and ("補上" in text or "待補" in text) else "已完成"
    if level == "red":
        return "失敗" if "失敗" in text else "延遲"
    return "延遲" if any(k in text for k in ("尚未", "落後", "沒有完成", "取消", "排隊")) else "已完成（可能休市）"


# ---------------------------------------------------------------------------------------------- v3.28 每次更新的時間明細
def _cron_vals(field: str, lo: int, hi: int) -> list[int]:
    out = set()
    for part in str(field).split(","):
        step = 1
        if "/" in part:
            part, st_ = part.split("/", 1)
            step = int(st_)
        if part in ("*", ""):
            a, b = lo, hi
        elif "-" in part:
            a, b = (int(x) for x in part.split("-", 1))
        else:
            a = b = int(part)
        out.update(range(a, b + 1, step))
    return sorted(out)


def last_fire(cron: str, at: pd.Timestamp) -> pd.Timestamp | None:
    """排程（UTC 的 cron 字串）在 at 之前最近一次應該觸發的時間（UTC）。"""
    try:
        f = str(cron).split()
        mins, hours = _cron_vals(f[0], 0, 59), _cron_vals(f[1], 0, 23)
    except (ValueError, IndexError):
        return None
    at = pd.Timestamp(at).tz_convert("UTC") if pd.Timestamp(at).tzinfo else pd.Timestamp(at).tz_localize("UTC")
    for back in (0, 1, 2, 3):
        d = (at - pd.Timedelta(days=back)).normalize()
        for h in reversed(hours):
            for m in reversed(mins):
                t = d + pd.Timedelta(hours=h, minutes=m)
                if t <= at:
                    return t
    return None


def run_timing(jobs: dict | None, started: str | None, schedule: str | None, event: str | None, res_timing: dict | None = None,
               now: pd.Timestamp | None = None) -> dict:
    """一次自動更新的時間明細（寫進 status.json，App 顯示）：排程應觸發 → 實際開始（GitHub 延遲）→ 資料下載 → 名單先發布 → 選用研究。"""
    now = now if now is not None else pd.Timestamp.now(tz="UTC")
    out = {"event": event or "", "schedule": schedule or "", "recorded": str(_tpe(now))[:16] if _tpe(now) is not None else ""}
    t0 = _tpe(started)
    if t0 is not None:
        out["started"] = f"{t0:%m/%d %H:%M}"
        if schedule:
            fire = last_fire(schedule, t0)
            if fire is not None:
                out["due"] = f"{_tpe(fire):%H:%M}"
                out["delay_min"] = round((t0 - _tpe(fire)).total_seconds() / 60, 1)
    js = (jobs or {}).get("jobs") or []
    data = [j for j in js if str(j.get("name", "")).startswith("data")]
    s_ = [_tpe(j.get("started_at")) for j in data if j.get("started_at")]
    e_ = [_tpe(j.get("completed_at")) for j in data if j.get("completed_at")]
    if s_ and e_:
        out["data_min"] = round((max(e_) - min(s_)).total_seconds() / 60, 1)
        slow = max(data, key=lambda j: (_tpe(j.get("completed_at")) or _tpe(j.get("started_at"))) - _tpe(j.get("started_at"))
                   if j.get("started_at") and j.get("completed_at") else pd.Timedelta(0))
        out["data_slowest"] = str(slow.get("name", ""))
    if s_ and t0 is not None and (min(s_) - t0).total_seconds() > 600:       # v3.56.0 先守到公布才開始抓：守的時間不算進更新時間
        out["waited_min"], out["started"] = round((min(s_) - t0).total_seconds() / 60), f"{min(s_):%m/%d %H:%M}"
    fin = next((j for j in js if str(j.get("name", "")).startswith("finish")), None)
    if fin and fin.get("started_at"):
        out["finish_start"] = f"{_tpe(fin['started_at']):%H:%M}"
    rt = res_timing or {}
    for k in ("core_min", "extras_min"):
        if rt.get(k) is not None:
            out[k] = rt[k]
    if rt.get("published_core"):
        out["published"] = str(rt["published_core"])[11:16]
    if t0 is not None:
        out["total_min"] = round((now - t0).total_seconds() / 60 - out.get("waited_min", 0), 1)
    return out


def timing_text(lr: dict | None) -> str:
    """「12/03 17:43 開始（排程 17:13，GitHub 延遲 30 分）；資料 22 分（最慢 data (misc)）；名單 18 分、19:05 發布；選用研究 55 分；共 95 分」。"""
    if not lr or not lr.get("started"):
        return ""
    parts = [f"{lr['started']} 開始" + (f"（排程 {lr['due']}，GitHub 延遲 {lr['delay_min']:.0f} 分）" if lr.get("due") and lr.get("delay_min") is not None else
                                        f"（{EVENT.get(lr.get('event'), lr.get('event') or '')}）")]
    if lr.get("data_min") is not None:
        parts.append(f"資料 {lr['data_min']:.0f} 分" + (f"（最慢 {lr['data_slowest']}）" if lr.get("data_slowest") else ""))
    if lr.get("core_min") is not None:
        parts.append(f"名單 {lr['core_min']:.0f} 分" + (f"、{lr['published']} 發布" if lr.get("published") else ""))
    if lr.get("extras_min") is not None:
        parts.append(f"選用研究 {lr['extras_min']:.0f} 分")
    if lr.get("total_min") is not None:
        parts.append(f"共 {lr['total_min']:.0f} 分")
    return "；".join(parts)
