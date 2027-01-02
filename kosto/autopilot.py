"""v3.55.0 自動驗效（RC21 第 6 節）：App 沒開也照跑。每天的名單由每日流程算，這裡負責「對答案、盯進度、漏了就補、壞了就退、該審就審」。

  盤中      每 30 分鐘記一次已封存名單的暫估漲跌（只是暫估，不進統計、不改名單）
  每日      資料定版後，把 40 組封存名單在 1／3／5／10／20／40／60 日各對一次答案（kosto/rc21_forward.py），算漂移，留最後一份好的結果
  每 5 日   完整歷史盲走重播（kosto/rc21.py）；每日流程裡的整套競賽也是每 5 個交易日一次
  每 20 日  權重提案（每日流程裡，只提案不換）＋長歷史（2013 年起）滾動樣本外
  每季      升降級審查：新模型要六關全過才能「建議」升級，仍要使用者同意；現行模型觸到紅線會自動降回登錄的 B0
  隨時      看門狗：每一項該有的東西沒有就自動補跑（一天最多三次），補不起來才通知（GitHub Issue，好了自動關）

所有決定都是純函式（plan、check、review…），時間與狀態從外面傳進來，所以每一種漏跑都能測。每次執行都記一筆：為什麼跑、第幾次、輸入指紋、開始與結束、成功或失敗。"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .loop import is_trading, next_trading, trading_days

TZ = "Asia/Taipei"
EVERY = {"replay": 5, "long": 20}
MAX_TRY, KEEP_RUNS = 3, 400
FILES = ("autopilot.json", "forward.json", "intraday.json", "rc21.json", "rc21_long.json", "watchlist.json")
JOB_ZH = {"track": "盤中追蹤", "settle": "每日結算", "replay": "歷史盲走重播", "backfill": "長歷史回補", "long": "長歷史滾動驗證", "review": "每季升降級審查", "watch": "看門狗"}


def clean(x):
    """NaN、無限大、numpy 型別都變成合法 JSON。"""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.isoformat()
    return x


def dump(x, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = path.with_suffix(path.suffix + ".part")
    t.write_text(json.dumps(clean(x), ensure_ascii=False, allow_nan=False), encoding="utf-8")
    t.replace(path)
    return path


def read(path: Path) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def now_tw() -> pd.Timestamp:
    return pd.Timestamp.now(tz=TZ)


def last_trading(now: pd.Timestamp, after: tuple = (14, 45)) -> str:
    """現在應該已經有收盤資料的最近一個交易日。"""
    d = now.normalize().tz_localize(None)
    if not is_trading(d) or (now.hour, now.minute) < after:
        d -= pd.Timedelta(days=1)
    while not is_trading(d):
        d -= pd.Timedelta(days=1)
    return str(d.date())


def gone(since: str | None, day: str) -> int:
    """since 以後（不含）到 day（含）有幾個交易日；沒做過＝很大。"""
    if not since:
        return 10 ** 6
    return sum(d > since for d in trading_days(since, day))


# ------------------------------------------------------------------ 該做什麼
def plan(st: dict, status: dict, now: pd.Timestamp, force: str | None = None, private: bool = False) -> dict:
    """{工作: 原因}；沒有列出來的就是現在不用做。status＝repo 裡的 status/status.json（每日流程寫的）。
    private＝私人 repo：每月免費分鐘數有限，長歷史回補（約 600 分鐘）不自己開始，免得把每日更新的額度用完；手動選 backfill 才跑。"""
    if force and force != "auto":
        return {force: "手動指定"} if force in JOB_ZH else {}
    g, out = st.get("gates") or {}, {}
    data = str((status.get("research") or {}).get("data_date") or "")[:10]
    hm, today = (now.hour, now.minute), now.normalize().tz_localize(None)
    if is_trading(today) and (9, 5) <= hm <= (13, 45):
        last, fs = g.get("track"), fuse(st, str(today.date()))
        probed = bool(((st.get("quotes") or {}).get(str(today.date())) or {}).get("n"))
        if (not last or (now - pd.Timestamp(last)).total_seconds() >= 600) and not (fs["off"] and (probed or hm < (10, 0))):
            out["track"] = "報價停用中，今天試一次" if fs["off"] else "盤中"
    if data and data > str(g.get("settle") or ""):
        out["settle"] = f"新的資料日 {data}"
    elif data and str((status.get("seal") or {}).get("official") or "") > str(g.get("settle_seal") or ""):
        out["settle"] = "有新的正式封存"
    quiet = hm >= (23, 30) or hm < (6, 0) or not is_trading(today)                               # 重的工作不跟每日更新搶
    from .duty import over
    if data and quiet and not over(st, now):                                                      # v3.58.0 今天已經用滿分鐘上限：重的工作延到明天
        n = gone(g.get("replay"), data)
        if n >= EVERY["replay"]:
            out["replay"] = "第一次" if n >= 10 ** 6 else f"距離上次 {n} 個交易日"
        lg = st.get("long") or {}
        if not lg.get("complete") and (not private or lg.get("asked")):
            out["backfill"] = f"長歷史完成 {float(lg.get('percent') or 0):.0%}"
        elif lg.get("complete") and gone(g.get("long"), data) >= EVERY["long"]:
            out["long"] = "第一次" if not g.get("long") else f"距離上次 {gone(g.get('long'), data)} 個交易日"
        q = str(pd.Period(data, "Q"))
        if q != str(g.get("review") or "") and g.get("settle"):
            out["review"] = f"{q} 第一次"
    return out


# ------------------------------------------------------------------ 盤中報價的熔斷（RC23-07／22）
FRESH_SEC, FUSE_DAYS, FUSE_RATE = 120, 3, .5                            # 成交時間在 2 分鐘內才算新鮮；連續三個交易日可用率不到一半就停


def fresh_rate(q: pd.DataFrame, now: pd.Timestamp) -> tuple[int, int]:
    """（可用幾檔, 共幾檔）。可用＝有價格、有成交時間、而且是 FRESH_SEC 秒內的；看不懂時間的不算可用，不猜。"""
    if q is None or not len(q):
        return 0, 0
    ok = 0
    for r in q.itertuples():
        try:
            t = pd.Timestamp(f"{now.date()} {getattr(r, 'time', '') or ''}", tz=TZ)
            ok += bool(np.isfinite(r.price)) and 0 <= (now - t).total_seconds() <= FRESH_SEC and str(getattr(r, "date", now.date()))[:10].replace("-", "") == f"{now:%Y%m%d}"
        except (ValueError, TypeError):
            pass
    return int(ok), int(len(q))


def note_quotes(st: dict, now: pd.Timestamp, ok: int, n: int) -> dict:
    """把這一次的可用檔數記進當天；只留最近 20 個交易日。"""
    d, q = str(now.date()), {k: dict(v) for k, v in (st.get("quotes") or {}).items()}
    x = q.setdefault(d, {"ok": 0, "n": 0})
    x["ok"], x["n"] = x["ok"] + int(ok), x["n"] + int(n)
    return {**st, "quotes": {k: q[k] for k in sorted(q)[-20:]}}


def fuse(st: dict, day: str) -> dict:
    """盤中報價能不能用。最近 FUSE_DAYS 個有紀錄的交易日（不含今天）可用率都不到 FUSE_RATE → 停：盤中不再每半小時抓，一天只試一次；
    哪天試到可用率回到一半以上，隔天自動恢復。沒有紀錄＝未知，不寫成正常。"""
    q = {k: v for k, v in (st.get("quotes") or {}).items() if k < day and v.get("n")}
    r = [(k, q[k]["ok"] / q[k]["n"]) for k in sorted(q)]
    last = r[-FUSE_DAYS:]
    off = len(last) == FUSE_DAYS and all(v < FUSE_RATE for _, v in last)
    return {"off": off, "state": "停用" if off else "未知" if not r else "使用中", "days": last, "why": f"連續 {FUSE_DAYS} 個交易日可用率不到 {FUSE_RATE:.0%}（" + "、".join(f"{v:.0%}" for _, v in last) + "），盤中只看收盤價" if off else ""}


# ------------------------------------------------------------------ 看門狗
def check(st: dict, status: dict, now: pd.Timestamp, assets: dict | None = None) -> list[dict]:
    """每一項該有的東西在不在。assets＝{檔名: GitHub 更新時間}（盤前日報這類只看時間）。fix＝漏了要補跑哪一個流程。"""
    out = []
    add = lambda k, zh, ok, text, fix="", level="warn": out.append({"id": k, "name": zh, "ok": bool(ok), "text": text, "fix": fix, "level": level})      # noqa: E731
    rs, day = status.get("research") or {}, last_trading(now, (23, 59) if is_trading(now.normalize().tz_localize(None)) else (0, 0))
    data = str(rs.get("data_date") or "")[:10]
    add("data", "每日行情", data >= day, f"資料到 {data or '—'}，應到 {day}", "pipeline.yml", "bad")
    seal = str((status.get("seal") or {}).get("official") or "")
    cut = pd.Timestamp(f"{next_trading(day)} 08:30", tz=TZ)
    late = now >= cut
    add("seal", "正式封存", seal >= day, f"最近一份 {seal or '—'}，應有 {day}" + ("；已過開盤前截止，補算只能標成回補" if late and seal < day else ""), "" if late else "pipeline.yml", "bad")
    f = status.get("fast") or {}
    add("lines", "登錄線名單", f.get("ok") and str(f.get("date") or "")[:10] >= min(day, data or day), f"{f.get('have', 0)}／{f.get('expected') or '—'} 組" + (f"；缺 {'、'.join(f.get('missing') or [])}" if f.get("missing") else "") + (f"；{f['why']}" if f.get("why") else ""), "" if late else "pipeline.yml")
    m = pd.Timestamp((assets or {}).get("morning.json")) if (assets or {}).get("morning.json") else None
    if is_trading(now.normalize().tz_localize(None)) and now.hour >= 7:
        ok = m is not None and m.tz_convert(TZ).date() == now.date()
        add("morning", "盤前日報", ok, f"最近一次 {m.tz_convert(TZ):%m/%d %H:%M}" if m is not None else "還沒有產生過", "morning.yml")
    g = st.get("gates") or {}
    if data:
        n = gone(g.get("settle"), data)
        add("settle", "每日結算", n <= 1, "還沒跑過" if n >= 10 ** 6 else f"落後 {n} 個交易日", "autopilot.yml:settle")
        n = gone(g.get("replay"), data)
        add("replay", "歷史盲走重播", n <= EVERY["replay"] + 3, "還沒跑過" if n >= 10 ** 6 else f"距離上次 {n} 個交易日（每 {EVERY['replay']} 個一次）", "autopilot.yml:replay")
    bad = [r for r in (st.get("runs") or [])[-12:] if r.get("status") == "failed"]
    add("runs", "最近執行", len(bad) < 3, f"最近 12 次有 {len(bad)} 次失敗" + (f"：{bad[-1].get('why', '')[:80]}" if bad else ""), "")
    d = st.get("drift") or {}
    add("drift", "模型漂移", d.get("level", 0) < 3, d.get("text") or "還沒有算過", "", "model")
    return out


def react(st: dict, checks: list[dict], now: pd.Timestamp, busy: set | None = None) -> tuple[dict, list[str], dict]:
    """看門狗的結果 → 要自動補跑哪些流程（同一個流程一天最多 MAX_TRY 次、兩次至少隔 40 分鐘）、哪些事件要通知或關閉。
    回傳（新的狀態, 要啟動的流程, {open: [...], close: [...]}）。補得起來就不吵人。"""
    st = {**st, "incidents": {k: dict(v) for k, v in (st.get("incidents") or {}).items()}, "tries": dict(st.get("tries") or {})}
    today, go, op, cl = str(now.date()), [], [], []
    for c in checks:
        x = st["incidents"].get(c["id"])
        if c["ok"]:
            if x and not x.get("closed"):
                x["closed"] = now.isoformat()
                if x.get("told"):
                    cl.append(c["id"])
            continue
        if x is None or x.get("closed"):
            x = st["incidents"][c["id"]] = {"opened": now.isoformat(), "closed": None, "told": False}
        x |= {"text": c["text"], "name": c["name"], "level": c["level"]}
        t = st["tries"].get(c["fix"]) or {} if c["fix"] else {}
        n = int(t.get("n", 0)) if t.get("day") == today else 0
        wait = t.get("at") and (now - pd.Timestamp(t["at"])).total_seconds() < 2400
        if c["fix"] and n < MAX_TRY and not wait and c["fix"] not in go and c["fix"].split(":")[0] not in (busy or set()):
            go.append(c["fix"])
            st["tries"][c["fix"]] = {"day": today, "n": n + 1, "at": now.isoformat()}
        if (not c["fix"] or n >= MAX_TRY) and not x["told"]:
            x["told"] = True
            op.append(c["id"])
    return st, go, {"open": op, "close": cl}


def issue_text(st: dict) -> tuple[str, str] | None:
    """需要人看的事件合成一張 GitHub Issue（一張就好，不洗版）。沒有要通知的回 None。"""
    x = {k: v for k, v in (st.get("incidents") or {}).items() if v.get("told") and not v.get("closed")}
    if not x:
        return None
    body = "\n".join(f"- **{v['name']}**：{v['text']}（{pd.Timestamp(v['opened']):%m/%d %H:%M} 起，自動補跑 {MAX_TRY} 次沒有成功）" if v.get("level") != "model" else f"- **{v['name']}**：{v['text']}" for v in x.values())
    return "KOSTO 自動驗效：需要看一下", body + "\n\n補好以後這張會自動關閉。名單與原始紀錄都沒有被覆寫。"


def record(st: dict, job: str, why: str, status: str, begin, end, key: str = "", note: str = "") -> dict:
    """每次執行一筆：同一份輸入重跑，attempt 加一。"""
    rs = list(st.get("runs") or [])
    n = 1 + sum(1 for r in rs if r["job"] == job and r.get("key") == key and key)
    rs.append({"job": job, "why": why or note, "status": status, "begin": pd.Timestamp(begin).isoformat(), "end": pd.Timestamp(end).isoformat(), "seconds": round((pd.Timestamp(end) - pd.Timestamp(begin)).total_seconds()), "key": key, "attempt": n, "note": note[:300]})
    return {**st, "runs": rs[-KEEP_RUNS:]}


def merge(mine: dict, theirs: dict) -> dict:
    """兩個工作同時寫狀態（重的工作跑完、輕的工作剛好也在存）：紀錄取聯集、閘門取比較新的，誰都不會蓋掉誰。"""
    if not theirs:
        return mine
    out = {**theirs, **mine}
    rs = {(r["job"], r["begin"]): r for r in [*(theirs.get("runs") or []), *(mine.get("runs") or [])]}
    out["runs"] = sorted(rs.values(), key=lambda r: r["begin"])[-KEEP_RUNS:]
    a, b = theirs.get("gates") or {}, mine.get("gates") or {}
    out["gates"] = {k: max(str(a.get(k) or ""), str(b.get(k) or "")) for k in {*a, *b}}
    la, lb = theirs.get("long") or {}, mine.get("long") or {}
    out["long"] = la if str(la.get("at") or "") > str(lb.get("at") or "") else lb
    du = {d: {i: dict(v) for i, v in x.items()} for d, x in (theirs.get("duty") or {}).items()}                                # 應跑台帳：同一格取比較早的完成時間
    for d, x in (mine.get("duty") or {}).items():
        for i, v in x.items():
            o = du.setdefault(d, {}).get(i)
            du[d][i] = dict(v) if not o or not o.get("done") or (v.get("done") and str(v["done"]) < str(o["done"])) else o
    if du:
        out["duty"] = {k: du[k] for k in sorted(du)}
    qs = {r["day"]: r for r in [*(theirs.get("reviews") or []), *(mine.get("reviews") or [])]}
    out["reviews"] = [qs[k] for k in sorted(qs)][-12:]
    return out


def key_of(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16]


# ------------------------------------------------------------------ 漂移
def drift(B, res: dict, look: int = 13, hist: int = 156) -> dict:
    """三種漂移：資料（覆蓋率掉了多少）、預測力（最近 13 期 Rank IC 離自己的歷史多遠）、名單（換手突然變多）。
    等級：0 正常、1 留意、2 警告、3 要處理。只用已結清的標籤。"""
    from .rc20 import ZH_H
    U = np.asarray(B.a["U"])
    el = np.asarray(B.a["TRADE"], bool)
    S = U.shape[0]
    rows, worst, zh = [], 0, dict(zip(B.factors, (getattr(B, "meta", None) or {}).get("factor_zh") or []))
    F = np.asarray(B.a["FWD"], float)
    for q, h in enumerate(("short", "mid", "long")):
        w = ((res["horizons"].get(h) or {}).get("latest") or {}).get("weights") or {}
        w = w if isinstance(w, dict) else dict(zip(B.factors, w))
        top = sorted((f for f in w if f in B.factors and abs(float(w[f])) > 1e-6), key=lambda f: -abs(float(w[f])))[:12]
        for f in top:
            j = B.factors.index(f)
            c = np.array([(U[i, el[i], j] > 0).mean() if el[i].any() else np.nan for i in range(max(0, S - 60), S)])
            drop = float(np.nanmedian(c[:-1]) - c[-1]) if len(c) > 5 else 0.0
            ic = np.full(S, np.nan)
            for i in range(max(0, S - hist - look), S):
                y = F[q, i]
                m = el[i] & (U[i, :, j] > 0) & np.isfinite(y)
                if m.sum() >= 40:
                    a = U[i, m, j].astype(float)
                    b = np.argsort(np.argsort(y[m], kind="stable"), kind="stable")
                    if a.std() > 0:
                        ic[i] = np.corrcoef(a, b)[0, 1] * np.sign(float(w[f]))
            v = ic[np.isfinite(ic)]
            step = max(1, {"short": 5, "mid": 20, "long": 60}[h] // 5)
            z = None
            if len(v) >= look + 52:
                a, b = v[:-look], v[-look:]
                z = float((b.mean() - a.mean()) / (a.std(ddof=1) * np.sqrt(step / look) + 1e-9))                 # 標籤重疊 step 期，有效期數只有 look/step
            lv = 3 if drop > .3 else 2 if drop > .15 or (z is not None and z < -2.6) else 1 if drop > .05 or (z is not None and z < -1.8) else 0
            rows.append({"h": h, "factor": f, "name": str(zh.get(f, f)), "weight": float(w[f]), "coverage": float(c[-1]), "drop": drop, "ic_now": float(v[-look:].mean()) if len(v) >= look else None, "ic_past": float(v[:-look].mean()) if len(v) > look else None, "z": z, "level": lv})
            worst = max(worst, lv)
    al = ((res.get("rc20") or {}).get("alerts") or {})
    if al.get("red"):
        worst = 3
    bad = sorted((r for r in rows if r["level"] >= 1), key=lambda r: -r["level"])
    txt = "；".join([*(al.get("red") or []), *(f"{ZH_H[r['h']]} {r['name']} " + (f"覆蓋率掉 {r['drop']:.0%}" if r["drop"] > .15 or r["z"] is None or r["z"] >= -1.8 else f"預測力{'變差' if r['level'] >= 2 else '比以前低'}（差 {r['z']:+.1f} 個標準差）".replace("-", "−")) for r in bad[:4])]) or "權重最大的因子覆蓋率與預測力都在自己的歷史範圍內"
    return {"level": worst, "text": txt, "rows": rows, "asof": str(B.sig_dates[-1].date())}


# ------------------------------------------------------------------ 每季審查與回復
def track_ok(z: dict, ent: str, want: str | None) -> dict:
    """長歷史的「一條路徑」夠不夠當證據。三個條件要在同一條路徑上成立，不能這條選中、那條年份夠就拼起來（RC23-03）。"""
    w = (z.get("windows") or [])[-1:]
    if not w or w[0].get("selected") != ent:
        return {"ok": False, "why": "最後一個外層年度沒有選中它"}
    if not z.get("enough"):
        return {"ok": False, "why": f"選中它的那條路徑只有 {z.get('separate_years', 0)} 個完整外層年度，要三個"}
    if not want or z.get("spec") != want:
        return {"ok": False, "why": "選中它、年份也夠，但跑的規格和登錄的對不上或沒有紀錄"}
    return {"ok": True, "why": ""}


def hindsight_in(k: str, h: str) -> list[str]:
    """這條線用了哪些「拿今天的產業分類回算過去」的因子。現行模型固定有 15% 的 f_rev_rel，從它衍生的線也算。"""
    from .rc20_daily import LINES, fixed_weights
    from .signals20 import HINDSIGHT
    w = (fixed_weights(k) or {}).get(h)
    return sorted(f for f in w if f in HINDSIGHT) if w else ["f_rev_rel"] if LINES[k][0].startswith("B0R") else []


def review(fwd: dict, walk: dict | None, long_: dict | None, auto: dict, day: str) -> dict:
    """新模型要「歷史盲走、長歷史滾動、前瞻份數、前瞻優勢、下檔、執行」六關全過，才會出現「建議升級」；建議不等於替換，仍要使用者同意。
    資料不夠的關卡一律算沒過，寫清楚還差多少。"""
    need = {"short": 52, "mid": 12, "long": 12}
    rows = []
    fwd, walk, long_ = fwd or {}, walk or {}, long_ or {}
    F = {(r["line"], r["h"], r["H"]): r for r in fwd.get("rows") or []}
    H = {"short": 5, "mid": 20, "long": 60}
    from .rc20_daily import LINES, line_spec, registered_spec
    from .loop import load_registry
    rg = load_registry()
    real = lambda d: d.get("synthetic") is False                                                          # noqa: E731  合成旗標缺了也算沒過，不猜
    for k, (ent, hz, nm, _p, _w) in LINES.items():
        if k == "R21-B0R":                                                                          # 對照組自己不會升級
            continue
        want = registered_spec(k, rg)
        for h in hz:
            a = ((walk.get("h") or {}).get(h) or {}).get("models", {}).get(ent) or {}
            v = a.get("verdict") or {}
            r = F.get((k, h, H[h])) or {}
            q = (fwd.get("accounts") or {}).get(f"{k}|{h}") or {}
            ref = (fwd.get("accounts") or {}).get(f"R21-B0R|{h}") or {}
            n = int(r.get("spaced_spec") or 0)
            ci = r.get("ci") or {}
            nest = (((long_.get("nested") or {}).get("h") or {}).get(h) or {}).get("nested") or {}
            tr = [track_ok(z, ent, want) for z in nest.values()]                                       # 同一條路徑要同時：滿三個完整外層年、最後一年選中它、規格相同
            ok_l = real(long_.get("nested") or {}) and any(x["ok"] for x in tr)
            why_l = "同一條路徑選中、滿三個完整年度、規格相同" if ok_l else "合成資料或沒有標明" if tr and any(x["ok"] for x in tr) else max((x["why"] for x in tr), key=len, default="還沒有滿三個完整年度，或沒有被選中")
            specs = {"登錄表": want, "程式": line_spec(k), "歷史盲走": a.get("spec"), "前瞻封存": want if r.get("spec_ok") and not r.get("spec_bad") else None}
            lost = [x for x, y in specs.items() if not want or y != want]
            late = hindsight_in(k, h)                                                                  # v3.58.0：權重裡有用今天產業分類回算的因子，歷史成績不能當升級的證據（RC23-A 第 09 項、RC23-16）
            t = [("歷史盲走八關", bool(v.get("ok")) and real(walk) and not late, f"{v.get('passed', 0)}／{v.get('of', 8)}" + (f"；用到今天的產業分類（{'、'.join(late)}），歷史不算證據" if late else "" if real(walk) or not v.get("ok") else "，但資料來源沒有標明是真實行情")), ("長歷史滾動樣本外", ok_l, why_l),
                 ("前瞻份數", n >= need[h] and real(fwd), f"不重疊 {n}／{need[h]} 份（規格相同的封存）"), ("前瞻贏 0050", (ci.get("lo") or -1) > 0, f"90% 下限 {100 * ci['lo']:+.2f}%" if ci.get("lo") is not None else "還不能算"),
                 ("下檔不比現行差", bool(q and ref) and q["mdd"] >= ref["mdd"] - .05, f"最大回撤 {q['mdd']:.0%}／現行 {ref['mdd']:.0%}" if q and ref else "還沒有前瞻帳"),
                 ("規格沒改過", not lost, f"四處指紋相同（{want[:8]}）" if not lost else "對不上或沒有紀錄：" + "、".join(lost))]
            p = sum(x[1] for x in t)
            ended = int(r.get("spaced") or 0) >= need[h] and (ci.get("hi") or 1) < 0
            rows.append({"line": k, "name": nm, "h": h, "passed": p, "of": len(t), "tests": [{"name": a_, "ok": bool(b_), "text": c_} for a_, b_, c_ in t], "action": "建議升級（要使用者同意）" if p == len(t) else "停止新封存" if ended else "繼續觀察"})
    ch = (auto or {}).get("champions") or {}
    return {"day": day, "quarter": str(pd.Period(day, "Q")), "rows": rows, "promote": [f"{r['line']}|{r['h']}" for r in rows if r["action"].startswith("建議升級")], "stop": [f"{r['line']}|{r['h']}" for r in rows if r["action"] == "停止新封存"], "active": "B0" if not ch else "、".join(ch)}


def sane(res: dict, prev_good: dict | None) -> list[str]:
    """這份研究結果能不能當「最後一份好的」。有任何一項不對就不收，並且可以退回上一份。"""
    bad = []
    hs = res.get("horizons") or {}
    for h in ("short", "mid", "long"):
        p = ((hs.get(h) or {}).get("latest") or {}).get("picks") or []
        if not p:
            bad.append(f"{h} 沒有名單")
        elif len({x["ticker"] for x in p}) != len(p):
            bad.append(f"{h} 名單有重複")
    d = str((res.get("data_status") or {}).get("price") or (res.get("protocol") or {}).get("last_date") or "")[:10]
    if not d:
        bad.append("沒有資料日")
    if prev_good and d and d < str(prev_good.get("data") or ""):
        bad.append(f"資料日倒退（{d}，之前 {prev_good['data']}）")
    if (res.get("vault") or {}).get("kept"):
        bad.append("前瞻紀錄曾經變短（已接回）")
    n = len(((res.get("auto") or {}).get("seals")) or [])
    if prev_good and n < int(prev_good.get("seals") or 0):
        bad.append(f"封存鏈變短（{n}，之前 {prev_good['seals']}）")
    return bad


def control(st: dict, auto: dict, dr: dict) -> dict:
    """自動降級：設定檔以外、曾經自動晉級的模型觸到紅線，就退回登錄的 B0（下一次每日研究讀 control.json）。只會往回退，不會自動換上新模型。"""
    c = dict(st.get("control") or {})
    if (auto or {}).get("champions") and dr.get("level", 0) >= 3:
        c = {"hold_champions": True, "since": c.get("since") or str(now_tw().date()), "why": dr.get("text", "")[:200]}
    return c


# ------------------------------------------------------------------ 盤中
def watchlist(B, auto: dict) -> dict:
    """盤中追蹤要的東西：每條線最近一份封存名單、權重、從進場到最近收盤的暫估漲跌、最近一次真實收盤價與市場別。"""
    from .rc21_forward import Tape, official
    Z = Tape(B)
    bd = dict(zip(map(str, B.tickers), B.meta.get("boards") or []))
    out, need = {}, set()
    logs = {**official(auto), **(auto.get("lines") or {})}
    for k, hs in logs.items():
        for h, log in hs.items() if isinstance(hs, dict) else ():
            e = next((x for x in reversed(log) if x.get("sealed") and x.get("picks")), None) if isinstance(log, list) else None
            t = Z.at(e["date"]) if e else None
            if t is None:
                continue
            m = []
            for tk in e["picks"]:
                j = Z.ix.get(str(tk))
                m.append(None if j is None or t + 1 >= Z.D or not Z.M.buy[t + 1, j] else float(Z.C[Z.D - 1, j] / Z.O[t + 1, j] - 1))
            out[f"{k}|{h}"] = {"date": str(e["date"]), "picks": [str(x) for x in e["picks"]], "w": e.get("w"), "mark": m, "entered": bool(t + 1 < Z.D), "b": float(Z.bc[Z.D - 1] / Z.bo[t + 1] - 1) if t + 1 < Z.D else None}
            need |= set(map(str, e["picks"]))
    return {"asof": str(Z.M.days[-1].date()), "lists": out, "boards": {t: bd.get(t, "") for t in sorted(need)}}


def track(w: dict, q: pd.DataFrame, now: pd.Timestamp, old: dict | None = None) -> dict:
    """盤中暫估：報價 ÷ 昨收，接在昨天為止的漲跌後面；今天才要進場的用今天開盤價起算。只留當天的時間序列。"""
    px = {str(r.ticker): r for r in q.itertuples()} if len(q) else {}
    day = str(now.date())
    rows = {}
    z = px.get("0050")
    zc = float(z.price / z.prev - 1) if z is not None and np.isfinite(z.price) and np.isfinite(z.prev) and z.prev > 0 else None
    zo = float(z.price / z.open - 1) if z is not None and np.isfinite(z.price) and np.isfinite(z.open) and z.open > 0 else None
    for k, x in (w.get("lists") or {}).items():
        v, n = 0.0, 0
        ws = x.get("w") or [1 / len(x["picks"])] * len(x["picks"])
        for t, a, m in zip(x["picks"], ws, x["mark"]):
            r = px.get(t)
            if r is None or not np.isfinite(r.price):
                continue
            base = r.prev if x["entered"] else r.open
            if x["entered"] and m is None or not np.isfinite(base) or base <= 0:
                continue
            v += a * ((1 + (m or 0.0)) * float(r.price) / float(base) - 1)
            n += 1
        b = None if zc is None else (1 + x["b"]) * (1 + zc) - 1 if x["entered"] and x.get("b") is not None else zo
        rows[k] = {"date": x["date"], "ret": v if n else None, "b": b, "quoted": n, "of": len(x["picks"])}
    ser = list((old or {}).get("series") or []) if (old or {}).get("day") == day else []
    main = {h: rows.get(f"B0|{h}", {}).get("ret") for h in ("short", "mid", "long")}
    ser.append({"t": f"{now:%H:%M}", **main, "b": zc})
    return {"day": day, "at": now.isoformat(), "provisional": True, "note": "盤中暫估：沒扣成本、不進統計、不改名單", "rows": rows, "series": ser[-40:], "quotes": len(px)}
