"""v3.35 系統與資料來源穩定度（docs/v3.35_notes.md）。

1. get_json：每個外部資料源都走這裡 → 逾時、重試一次（退避）、Yahoo 主機自動切換（query1 ↔ query2）。
2. 斷路器：同一個主機連續失敗 3 次 → 2 分鐘內先不打它（直接用備援或上一筆），避免整頁卡住等逾時。
3. 上一筆好資料（last good）：抓不到時回傳上一筆成功的資料，畫面標「延遲 N 分鐘」，而不是整塊空白。
4. 健康紀錄：每個資料源最近一次成功／失敗、耗時、錯誤 → 「系統狀態」頁與頁尾。
5. guard：頁面與區塊的保護殼——任何一塊出錯只影響那一塊（顯示一行說明），不會讓整個 App 變成紅色錯誤頁。
"""
from __future__ import annotations

import os
import threading
import time
import traceback

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
YAHOO_HOSTS = [h for h in (os.getenv("KOSTO_YAHOO_HOST"),) if h] or [
    "https://query1.finance.yahoo.com/v8/finance/chart/", "https://query2.finance.yahoo.com/v8/finance/chart/"]
FAIL_OPEN, OPEN_SEC = 3, 120          # 連續失敗 3 次 → 斷路 2 分鐘
_lock = threading.Lock()
_breaker: dict[str, dict] = {}        # 主機 → {"fail": 連續失敗次數, "until": 斷路到幾點（epoch）}
_health: dict[str, dict] = {}         # 資料源 → {"ok", "ms", "err", "t", "ok_t", "n_ok", "n_fail"}
_last: dict[str, tuple[float, object]] = {}   # 鍵 → (時間, 資料)
_session = requests.Session()

SOURCES = {"yahoo": "Yahoo Finance（美股、期貨、國際指數、台股備援）", "twse": "證交所 MIS（台股即時）", "github": "GitHub（每日研究資料、自動更新）",
           "news": "新聞 RSS", "taifex": "期交所 MIS（台指期日盤／夜盤）", "page": "App 頁面區塊"}


class SourceDisabled(requests.RequestException):
    """來源未經使用者確認授權，沒有送出請求（v3.49.6）。繼承 RequestException：既有的「抓不到就略過」路徑可直接處理。"""


CONSENT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "status", "source_consent.json")


def source_ok(src: str = "yahoo") -> bool:
    """這個來源現在能不能自動連線。全 App 唯一的判斷點（來源授權清冊 config/sources.json）。
    順序：環境變數／Secrets KOSTO_YAHOO 明確指定 → 每日研究管線（KOSTO_CONTEXT=pipeline，沿用使用者原本啟用的流程）→ 使用者在本機按過同意 → 否。"""
    if src != "yahoo":
        return True
    v = str(os.environ.get("KOSTO_YAHOO") or "").strip().lower()
    if v:
        return v in ("1", "true", "on", "yes")
    if os.environ.get("KOSTO_YAHOO_HOST"):                    # 只供測試：指向本機模擬伺服器
        return True
    if os.environ.get("KOSTO_CONTEXT") == "pipeline":
        return True
    try:
        import json
        with open(CONSENT, encoding="utf-8") as f:
            return bool((json.load(f).get("yahoo") or {}).get("ok"))
    except (OSError, ValueError, AttributeError):
        return False


def set_consent(src: str, ok: bool, now: str = "") -> None:
    """記下使用者的選擇（只存本機；雲端請改用 Secrets）。"""
    import json
    try:
        with open(CONSENT, encoding="utf-8") as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    d[src] = {"ok": bool(ok), "at": now}
    os.makedirs(os.path.dirname(CONSENT), exist_ok=True)
    with open(CONSENT, "w", encoding="utf-8") as f:
        json.dump(d, f, ensure_ascii=False, indent=1)


def guard(src: str = "yahoo") -> None:
    """每個對外連線前呼叫；沒有授權就丟 SourceDisabled，不送出任何請求。"""
    if not source_ok(src):
        raise SourceDisabled(f"來源 {src} 未啟用（系統狀態 → 資料來源授權）")


def _host(url: str) -> str:
    try:
        return url.split("/")[2]
    except IndexError:
        return url


def breaker_open(url: str, now: float | None = None) -> bool:
    b = _breaker.get(_host(url))
    return bool(b and b.get("until", 0) > (now or time.time()))


def _mark(url: str, ok: bool, now: float | None = None):
    h, now = _host(url), now or time.time()
    with _lock:
        b = _breaker.setdefault(h, {"fail": 0, "until": 0})
        if ok:
            b.update(fail=0, until=0)
        else:
            b["fail"] += 1
            if b["fail"] >= FAIL_OPEN:
                b["until"] = now + OPEN_SEC


def record(source: str, ok: bool, ms: float = 0.0, err: str = "", now: float | None = None):
    now = now or time.time()
    with _lock:
        h = _health.setdefault(source, {"ok": None, "ms": 0.0, "err": "", "t": 0.0, "ok_t": 0.0, "n_ok": 0, "n_fail": 0})
        h.update(ok=ok, ms=round(ms), t=now)
        if ok:
            h["ok_t"], h["n_ok"], h["err"] = now, h["n_ok"] + 1, ""
        else:
            h["n_fail"] += 1
            h["err"] = (err or "")[:160]


def health(now: float | None = None) -> list[dict]:
    """[{source, zh, state(ok/warn/bad/idle), ms, err, age_min, ok_age_min, n_ok, n_fail}]"""
    now = now or time.time()
    out = []
    for k, zh in SOURCES.items():
        h = _health.get(k)
        if not h:
            out.append({"source": k, "zh": zh, "state": "idle", "ms": None, "err": "", "age_min": None, "ok_age_min": None, "n_ok": 0, "n_fail": 0})
            continue
        ok_age = (now - h["ok_t"]) / 60 if h["ok_t"] else None
        st = "ok" if h["ok"] else ("warn" if ok_age is not None and ok_age < 30 else "bad")
        out.append({"source": k, "zh": zh, "state": st, "ms": h["ms"], "err": h["err"], "age_min": (now - h["t"]) / 60,
                    "ok_age_min": ok_age, "n_ok": h["n_ok"], "n_fail": h["n_fail"]})
    return out


def remember(key: str, value, now: float | None = None):
    if value is not None:
        with _lock:
            _last[key] = (now or time.time(), value)


def recall(key: str, max_age: float = 6 * 3600, now: float | None = None):
    """(資料, 幾秒前) 或 (None, None)。"""
    v = _last.get(key)
    if not v:
        return None, None
    age = (now or time.time()) - v[0]
    return (v[1], age) if age <= max_age else (None, None)


def get_json(url: str, params: dict | None = None, timeout: float = 5, tries: int = 2, source: str = "yahoo",
             hosts: list[str] | None = None, session=None, sleep=time.sleep):
    """依序試每個主機（跳過斷路中的），每個主機最多 tries 次；全部失敗才丟出最後一個錯誤。
    hosts：同一個路徑的備援主機前綴（例如 YAHOO_HOSTS）；url 會接在主機前綴後面。"""
    s = session or _session
    bases = hosts or [""]
    order = [b for b in bases if not breaker_open(b + url)] or bases          # 全部都斷路時仍試一次，避免永遠不恢復
    last_err = None
    for base in order:
        full = base + url
        for k in range(max(1, tries)):
            t0 = time.time()
            try:
                r = s.get(full, params=params, headers=UA, timeout=timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise requests.HTTPError(f"HTTP {r.status_code}")
                r.raise_for_status()
                data = r.json()
                _mark(full, True)
                record(source, True, (time.time() - t0) * 1000)
                return data
            except Exception as e:  # noqa: BLE001
                last_err = e
                _mark(full, False)
                record(source, False, (time.time() - t0) * 1000, f"{type(e).__name__}: {e}")
                if k + 1 < tries:
                    sleep(0.4 * (k + 1))
    raise last_err or RuntimeError("no host")


def yahoo_chart(sym: str, params: dict, timeout: float = 5, session=None) -> dict:
    """Yahoo chart API（主機自動切換）。沒有啟用來源時不送出請求。"""
    guard("yahoo")
    return get_json(requests.utils.quote(sym, safe=""), params=params, timeout=timeout, hosts=YAHOO_HOSTS, session=session)


def is_control(e: BaseException) -> bool:
    """Streamlit 的換頁／重跑／停止是用例外實作的，保護殼必須放行。"""
    return any(c.__name__ in ("RerunException", "StopException", "ScriptControlException", "SwitchPageException")
               for c in type(e).__mro__)


def short_trace(e: BaseException, n: int = 3) -> str:
    tb = traceback.extract_tb(e.__traceback__)[-n:]
    return " ← ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(tb)) + f"｜{type(e).__name__}"
