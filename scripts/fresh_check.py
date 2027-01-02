"""排程檢查用（v3.28：每個交易日 15:13 起每 20～30 分鐘一次）：現在有沒有「新資料還沒更新」？只用 Python 標準函式庫。

依時間該有的資料（台北）：收盤行情 14:45 後＝今天；三大法人 16:00 後＝今天；融資融券 21:00 後＝今天（之前＝前一個交易日）。
status/status.json（每次自動流程結束時寫入）中 research.last_date、latest.institutional、latest.margin 都已到位 → skip=true。
另一次更新正在執行（busy > 0）→ skip=true（不重複啟動；那一次跑完後下一個檢查會再判斷）。
任何讀不到、格式不對的情況一律 skip=false（寧可多跑一次）。
v3.52.0 兩個更正（查驗效報告的封存缺口時找到的；報告缺的那三天另有原因，見 docs/v3.52.0_protocol.md 第 3 節）：
* 用「資料日」判斷新舊，不用「換股日」。換股日每 5 個交易日才前進一次，以前在非換股日永遠算成落後，每一個時段都重跑。
* 23:00 以後、下一個交易日開盤以前，當天還沒有正式封存就要再跑一次。以前資料到齊就一路略過，換股日的名單會只剩收盤預覽，不能當前瞻證據。
v3.56.0 守候（不靠 GitHub 準時觸發）：
* 以前每一段（收盤價、法人、融資券、23:00 封存）都要等 GitHub 再觸發一次。GitHub 的定時觸發常延遲好幾個小時、整段略過，
  使用者 12/24 的紀錄裡，12/21 收盤後第一次更新是隔天 05:54。
* 現在只要中午以後觸發到一次，這支程式就在 init 裡守著：每 4 分鐘看證交所公布了沒有，公布了才開始抓；做完由 cli.py progress 接著請 GitHub 開下一輪
  （workflow_dispatch 不走定時排程，不會被略過），一路守到當天 23:00 以後正式封存。不用改流程檔。
* 只在公開 repo 守（不計分鐘數）。私人 repo、讀不到 GitHub API、不是交易日：照舊，看一眼就結束。
* 同一樣東西連續四輪都沒補到就停手，交給下一次定時觸發與看門狗，不會空轉。
用法：python3 scripts/fresh_check.py status/status.json [busy]   → 寫 skip=true/false 到 $GITHUB_OUTPUT 並印出原因。
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys

TPE = dt.timezone(dt.timedelta(hours=8))


def expected_day(now: dt.datetime, after: int = 21 * 60) -> dt.date:
    d = now.date() if now.hour * 60 + now.minute >= after else now.date() - dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def twse_holidays(year: int) -> set:
    """證交所休市日（抓不到就當作沒有假日；只影響「要不要多跑一次」）。"""
    try:
        import urllib.request
        url = f"https://www.twse.com.tw/rwd/zh/holidaySchedule/holidaySchedule?date={year}0101&response=json"
        with urllib.request.urlopen(url, timeout=15) as r:
            js = json.loads(r.read().decode("utf-8"))
        out = set()
        for row in js.get("data") or []:
            if "交易日" in str(row[1] if len(row) > 1 else ""):     # 「開始交易日」「最後交易日」是有交易的日子
                continue
            d = str(row[0]).replace("/", "-")
            if d[:3].isdigit() and len(d.split("-")[0]) == 3:            # 民國年
                y, m, dd = d.split("-")[:3]
                d = f"{int(y) + 1911}-{int(m):02d}-{int(dd):02d}"
            out.add(d[:10])
        return out
    except Exception:  # noqa: BLE001
        return set()


def local_holidays(year: int) -> set:
    """v3.50.0 程式裡自帶的交易日曆（kosto/sessions.py 的 CLOSED、config/daily/closures.json 的臨時休市）。證交所抓不到時也不會在國定假日整天重跑。
    只讀字面值，不匯入 pandas。"""
    import ast
    from pathlib import Path
    root, out = Path(__file__).resolve().parents[1], set()
    try:
        for n in ast.parse((root / "kosto" / "sessions.py").read_text(encoding="utf-8")).body:
            if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CLOSED":
                out |= {f"{year}-{x[:2]}-{x[2:]}" for x in ast.literal_eval(n.value)["TW"].get(year, "").split()}
    except Exception:  # noqa: BLE001
        pass
    try:
        out |= set(json.loads((root / "config" / "daily" / "closures.json").read_text(encoding="utf-8")).get("TW") or {})
    except Exception:  # noqa: BLE001
        pass
    return out


def _back_off_holiday(d: dt.date, hol: set) -> dt.date:
    while d.weekday() >= 5 or d.isoformat() in hol:
        d -= dt.timedelta(days=1)
    return d


PX_READY, INST_READY, MARGIN_READY = 14 * 60 + 45, 16 * 60, 21 * 60
SEAL_FROM, SEAL_CUT = 23, (7, 50)                                # 資料日 23:00 起才算定版；下一個交易日 08:30 截止，留 40 分鐘讓這次執行算完名單


def seal_day(now: dt.datetime, hol: set) -> str | None:
    """現在是哪一個交易日的正式封存時段（該日 23:00～下一個交易日 07:50）；不在時段裡＝None。"""
    d = _back_off_holiday(now.date() if now.hour >= SEAL_FROM else now.date() - dt.timedelta(days=1), hol)
    nx = d + dt.timedelta(days=1)
    while nx.weekday() >= 5 or nx.isoformat() in hol:
        nx += dt.timedelta(days=1)
    a = dt.datetime(d.year, d.month, d.day, SEAL_FROM, tzinfo=now.tzinfo)
    return d.isoformat() if a <= now < dt.datetime(nx.year, nx.month, nx.day, *SEAL_CUT, tzinfo=now.tzinfo) else None


def decide(status: dict, now: dt.datetime, hol: set | None = None, busy: int = 0) -> tuple[bool, str]:
    """收盤價 14:45、法人 16:00、融資券 21:00 後應有今天；都已更新（或另一次更新正在跑）→ 這次排程不用跑。"""
    hol = hol or set()
    if busy:
        return True, f"另一次更新正在執行或排隊（{busy} 個）→ 這次不重複啟動，跑完後下一個檢查會再判斷"
    exp_px = _back_off_holiday(expected_day(now, PX_READY), hol).isoformat()
    exp_in = _back_off_holiday(expected_day(now, INST_READY), hol).isoformat()
    exp_mg = _back_off_holiday(expected_day(now, MARGIN_READY), hol).isoformat()
    rs = status.get("research") or {}
    last = str(rs.get("data_date") or rs.get("last_date") or "")[:10]            # data_date＝資料日（3.52.0 起）；舊狀態檔只有換股日
    lat = status.get("latest") or {}
    margin = str(lat.get("margin") or "")[:10]
    inst = str(lat.get("institutional") or "")[:10]
    if not last:
        return False, "狀態檔沒有研究日期 → 執行"
    if last < exp_px:
        return False, f"研究資料到 {last}，應到 {exp_px} → 執行"
    if inst and inst < min(last, exp_in):
        return False, f"研究資料到 {last}，但三大法人只到 {inst}（應到 {min(last, exp_in)}）→ 執行"
    if not margin or margin < exp_mg:
        return False, f"研究資料到 {last}，融資融券只到 {margin or '–'}（應到 {exp_mg}）→ 執行"
    need, seal = seal_day(now, hol), status.get("seal")
    if need and isinstance(seal, dict) and str(seal.get("official") or "") < need:     # 舊狀態檔沒有 seal 這一欄：照舊
        return False, f"資料齊了，但 {need} 還沒有正式封存（23:00 以後、開盤以前寫下的才算前瞻證據）→ 執行"
    return True, f"研究資料已到 {last}（融資融券到 {margin}）→ 這次排程不需要執行"


# ------------------------------------------------------------------ v3.56.0 守候
NOON, POLL, WAIT_MAX, YIELD, TRIES = 12 * 60, 240, 150 * 60, 300, 4       # 中午起守；4 分鐘看一次；一輪最多守 2 小時 30 分就換手；讓前一輪 5 分鐘收尾
NEAR = {"price": 60, "institutional": 60, "margin": 60, "seal": 110}      # v3.58.0（RC23-08）：離公布超過這麼多分鐘就不占著機器，先結束；之後由下一次定時觸發或自動驗效接手。封存放寬，因為融資券通常 21 點多就到，要接得上 23:00
GRACE = {"price": 60, "institutional": 60, "margin": 100}                 # 證交所一直說「還沒有」時，最晚等到平常公布時間後幾分鐘就直接試一次（小檔可能比大檔晚更新）
STEPS = (("price", "收盤價", PX_READY), ("institutional", "三大法人", INST_READY), ("margin", "融資融券", MARGIN_READY), ("seal", "正式封存", SEAL_FROM * 60))


def work_day(now: dt.datetime, hol: set) -> dt.date | None:
    """現在在忙哪一個交易日：中午以後＝今天（要有開盤）；凌晨到 07:50＝上一個交易日；其他時間沒有事做。"""
    hm = now.hour * 60 + now.minute
    if hm >= NOON:
        d = now.date()
        return d if _back_off_holiday(d, hol) == d else None
    if hm < SEAL_CUT[0] * 60 + SEAL_CUT[1]:
        y = now.date() - dt.timedelta(days=1)
        return y if _back_off_holiday(y, hol) == y else None
    return None


def have(status: dict) -> dict:
    rs, lat, seal = status.get("research") or {}, status.get("latest") or {}, status.get("seal")
    return {"price": str(rs.get("data_date") or rs.get("last_date") or "")[:10], "institutional": str(lat.get("institutional") or "")[:10], "margin": str(lat.get("margin") or "")[:10],
            "seal": str(seal.get("official") or "")[:10] if isinstance(seal, dict) else None}


def pending(status: dict, now: dt.datetime, hol: set | None = None) -> tuple[str, str, dt.date, dt.datetime] | None:
    """還缺的第一樣：（代號, 白話, 哪一個交易日, 最早什麼時候會有）。都到齊了、或現在沒有事做＝None。"""
    d = work_day(now, hol or set())
    if d is None:
        return None
    h = have(status)
    for k, zh, m in STEPS:
        if h[k] is not None and h[k] < d.isoformat():
            return k, zh, d, dt.datetime(d.year, d.month, d.day, m // 60, m % 60, tzinfo=now.tzinfo)
    return None


def published(kind: str, d: dt.date, get=None) -> bool | None:
    """證交所公布了沒有（各挑一個很小的檔）。True／False；連不上、格式看不懂＝None，不猜。"""
    ymd, roc = d.strftime("%Y%m%d"), f"{d.year - 1911}/{d.month:02d}/{d.day:02d}"
    u = {"price": f"https://www.twse.com.tw/rwd/zh/afterTrading/FMTQIK?date={ymd}&response=json",
         "institutional": f"https://www.twse.com.tw/rwd/zh/fund/BFI82U?dayDate={ymd}&type=day&response=json",
         "margin": f"https://www.twse.com.tw/rwd/zh/marginTrading/MI_MARGN?date={ymd}&selectType=MS&response=json"}.get(kind)
    if u is None:
        return True
    try:
        js = (get or _twse)(u)
        if not isinstance(js, dict):
            return None
        if kind == "price":
            return any(str(x[0]).strip() == roc for x in js.get("data") or [])
        if str(js.get("stat") or "").upper() != "OK":
            return False
        rows = js.get("data") or [x for t in js.get("tables") or [] for x in t.get("data") or []]
        return bool(rows)
    except Exception:  # noqa: BLE001
        return None


def _twse(url: str):
    import urllib.request
    q = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "application/json"})
    with urllib.request.urlopen(q, timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def _api(path: str, body: dict | None = None):
    """GitHub API（標準函式庫）。讀不到回 None。"""
    import urllib.request
    tok, repo = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN"), os.getenv("GITHUB_REPOSITORY")
    if not tok or not repo:
        return None
    q = urllib.request.Request(f"{os.getenv('GITHUB_API_URL') or 'https://api.github.com'}/repos/{repo}{path}", data=None if body is None else json.dumps(body).encode(),
                               headers={"Authorization": f"Bearer {tok}", "Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28", "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=20) as r:
            t = r.read().decode("utf-8")
            return json.loads(t) if t.strip() else {}
    except Exception:  # noqa: BLE001
        return None


def may_wait(api=_api) -> bool:
    """可不可以守：在 GitHub 上、而且是公開 repo（私人的要算分鐘數）。問不到就當作不行。"""
    x = api("") if os.getenv("GITHUB_ACTIONS") == "true" else None
    return isinstance(x, dict) and x.get("private") is False


def older(api=_api) -> int | None:
    """比這一次更早啟動、還沒結束的每日流程有幾個。超過 15 小時還沒結束的是卡住的，不算（一輪最多守 5 小時、抓 6 小時、算 3 小時）。"""
    me, x = int(os.getenv("GITHUB_RUN_ID") or 0), api("/actions/workflows/pipeline.yml/runs?per_page=30")
    cut = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=15)).strftime("%Y-%m-%dT%H:%M:%SZ")
    return None if not isinstance(x, dict) else sum(1 for r in x.get("workflow_runs") or [] if r.get("status") != "completed" and int(r.get("id") or 0) < me and str(r.get("created_at") or "9") >= cut)


def next_round(api=_api) -> bool:
    """請 GitHub 開下一輪（先檢查、再決定要不要跑）。"""
    return api("/actions/workflows/pipeline.yml/dispatches", {"ref": os.getenv("GITHUB_REF_NAME") or "main", "inputs": {"mode": "auto", "check": "true"}}) is not None


def tally(status: dict, before: dict | None, now: dt.datetime, hol: set | None = None) -> dict | None:
    """這一輪做完以後記一筆：同一樣東西時間到了還是缺，連續第幾輪。寫進 status.json 的 relay。"""
    p = pending(status, now, hol)
    if p is None or now < p[3]:
        return None
    key, old = f"{p[2]}|{p[0]}", before or {}
    return {"key": key, "n": int(old.get("n") or 0) + 1 if old.get("key") == key else 1, "at": now.isoformat(timespec="seconds")}


def wait(load, now, sleep, event: str = "schedule", hol: set | None = None, ask=published, busy=older, hand=next_round, log=print) -> tuple[bool, str]:
    """守到下一樣東西公布為止。回傳（skip, 原因）。load()＝重讀狀態檔；now()、sleep(秒) 可以換掉，方便測試。"""
    t0, said = now(), ""
    while True:
        t, st = now(), load()
        n = busy()
        if n:
            if event == "schedule" or (t - t0).total_seconds() >= YIELD:
                return True, "另一次更新已經在跑或在守 → 這次結束，由它接下去"
            sleep(20)
            continue
        p = pending(st, t, hol)
        if p is None:
            return True, "這個交易日的資料與封存都到齊了 → 不需要執行"
        k, zh, d, at = p
        rl = st.get("relay") or {}
        tried = int(rl.get("n") or 0) if rl.get("key") == f"{d}|{k}" else 0
        if tried >= TRIES:
            return decide(st, t, hol) if event == "schedule" else (True, f"{d:%m/%d} 的{zh}連續 {tried} 輪都沒補到 → 先停手，等下一次定時觸發")
        if tried:
            at = max(at, dt.datetime.fromisoformat(rl["at"]) + dt.timedelta(minutes=15 * tried))
        if (at - t).total_seconds() > 60 * NEAR.get(k, 60):
            return True, f"{d:%m/%d} 的{zh}最早 {at:%H:%M} 才會有，離現在超過 {NEAR.get(k, 60)} 分鐘 → 先結束，不占機器"
        if t >= at:
            q = ask(k, d)
            if q or t >= at + dt.timedelta(minutes=20 if q is None else GRACE.get(k, 0)):       # 連不上就看時間：過了平常公布的時間 20 分鐘才試
                return False, f"{d:%m/%d} 的{zh}" + ("時間到了" if k == "seal" else "已經公布" if q else "應該公布了（證交所連不上或小檔還沒更新，直接試）") + " → 執行"
        if (t - t0).total_seconds() + POLL > WAIT_MAX:
            return True, "守滿 2 小時 30 分 → " + ("換下一輪接著守" if hand() else "換手失敗，等下一次定時觸發")
        s = f"在等 {d:%m/%d} 的{zh}（最早 {at:%H:%M}）"
        if s != said:
            log(f"{t:%H:%M} {s}")
            said = s
        sleep(max(30, min(POLL, (at - t).total_seconds() if at > t else POLL)))


def reload(path: str) -> dict:
    """抓 GitHub 上最新的狀態檔（別的執行可能剛寫過）；抓不到就用手上的。"""
    import subprocess
    try:
        ref = os.getenv("GITHUB_REF_NAME") or "HEAD"
        subprocess.run(["git", "fetch", "-q", "--depth=1", "origin", ref], check=True, capture_output=True, timeout=60)
        subprocess.run(["git", "checkout", "-q", "FETCH_HEAD", "--", path], check=True, capture_output=True, timeout=60)
    except Exception:  # noqa: BLE001
        pass
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def handoff(status: dict, now: dt.datetime, hol: set | None = None, api=_api) -> str:
    """每日流程最後一步呼叫：還有東西要等，就請 GitHub 開下一輪去守。回傳做了什麼（空字串＝沒有事）。"""
    p = pending(status, now, hol)
    if p is None or int((status.get("relay") or {}).get("n") or 0) >= TRIES or (p[3] - now).total_seconds() > 60 * NEAR.get(p[0], 60) or not may_wait(api):
        return ""
    return f"還缺 {p[2]:%m/%d} 的{p[1]}（最早 {p[3]:%H:%M}）→ " + ("已請 GitHub 開下一輪去守" if next_round(api) else "下一輪沒開成，等定時觸發")


def main(path: str, busy: int = 0) -> None:
    try:
        import time
        clock = lambda: dt.datetime.now(TPE)                                          # noqa: E731
        with open(path, encoding="utf-8") as f:
            st = json.load(f)
        t = clock()
        hol = twse_holidays(t.year) | local_holidays(t.year) | local_holidays(t.year - 1)
        if work_day(t, hol) and may_wait() and older() is not None:
            skip, why = wait(lambda: reload(path), clock, time.sleep, os.getenv("GITHUB_EVENT_NAME") or "schedule", hol, log=lambda x: print(x, flush=True))
        else:
            skip, why = decide(st, t, hol, busy)
    except Exception as e:  # noqa: BLE001
        skip, why = False, f"讀不到狀態檔（{e}）→ 執行"
    print(why)
    out = os.getenv("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write(f"skip={'true' if skip else 'false'}\n")
    summ = os.getenv("GITHUB_STEP_SUMMARY")
    if summ:
        with open(summ, "a", encoding="utf-8") as f:
            f.write(why + "\n")


if __name__ == "__main__":
    try:
        nb = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    except ValueError:
        nb = 0
    main(sys.argv[1] if len(sys.argv) > 1 else "status/status.json", nb)
