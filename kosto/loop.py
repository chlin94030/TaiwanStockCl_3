"""v3.49.1 實績驗效閉環（docs/v3.49.1_protocol.md 第 4 節；回應同儕審查 R-01、R-03、R-09、R-11 與第四節藍圖）。

目的：讓真實世界的資料（收盤、成交、費用、制度）持續回到系統，同時杜絕「看結果調參」與假陽性。
四件事，全部只記錄、只提示，不改任何模型、不下單：

1. 不可覆寫的正式封存（seal）：台北 23:00 之後第一次「資料已定版」的每日研究＝當天正式封存；
   之後的重跑只記成稽核（audit），不取代；整條封存串成雜湊鏈（每筆記下前一筆的雜湊，改動任何一筆就驗證不過）。
   五個時間戳：所屬交易日、生效（下一個交易日開盤）、各資料來源日期、資料包建立、封存時間。
2. 停滯偵測：用台股交易日曆（含 config/daily/closures.json 臨時休市），隔天 07:00 還沒有正式封存＝停滯（紅燈）。
3. 前瞻成績榜：每條線只用「上線後」的紀錄；名單重疊時另列不重疊的獨立批次；影子執行帳以每日淨值計算（次日開盤進場）。
4. 燈號與提案：綠／黃／紅；提案分 A（自動停發）、B（成本與執行參數，需簽核）、C（開新影子線，自核准日重新起算）、
   D（正式部位漸進調整，需確認軌通過與簽核）。簽核方式：在 config/signoff.yaml 新增一筆並 commit（git 會留下誰、何時）。

實帳（券商成交明細）只在 App 內處理，不上傳 GitHub。
"""
from __future__ import annotations

import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from .snapshot import _h, config_hash

SPEC = "loop-3491"
TZ = "Asia/Taipei"
SEAL_HOUR = 23              # 台北 23:00 之後的執行才可能成為正式封存
LAST_RUN_HOUR = 6           # 隔天 06:00 之後仍不完整 → 以「不完整」身分封存（排程最後一次 06:23）
STALE_HOUR = 7              # 隔天 07:00 還沒有正式封存 → 停滯
ROOT = Path(__file__).resolve().parents[1]
LEVELS = {
    "A": ("即時工程防護", "資料契約失敗、突發缺值、資料停滯", "自動停發當期研究名單、顯示停滯提示", "全自動", "不改模型定義，不重置"),
    "B": ("季頻現實校準", "實帳滑價、最低手續費、稅費、制度日曆異動", "更新前瞻成本試算與執行路由（舊假設保留供對照）", "人工簽核",
          "加註版本斷點，不回改已封存紀錄"),
    "C": ("半年挑戰槽", "初篩通過、因子 IC 連續轉負、動能過度集中或急跌落後", "開立新版本影子線", "事前登錄至研究登錄表",
          "自核准當日起算全新前瞻樣本"),
    "D": ("正式部位調整", "確認軌固定節點通過四張榜", "漸進配比 100:0 → 80:20 → 50:50，先算換倉成本回本門檻", "人工簽核並鎖版",
          "保留原 B0 作為持續對照"),
}
D_STEPS = ((1.0, 0.0), (0.8, 0.2), (0.5, 0.5))
CONFIRM_DAYS = 735


# ================================================================== 交易日曆
def is_trading(day) -> bool:
    from .sessions import trading
    d = pd.Timestamp(day)
    try:
        return bool(trading("TW", d, strict=False))
    except Exception:  # noqa: BLE001
        return d.weekday() < 5


def next_trading(day) -> str:
    d = pd.Timestamp(day) + pd.Timedelta(days=1)
    for _ in range(15):
        if is_trading(d):
            return str(d.date())
        d += pd.Timedelta(days=1)
    return str(d.date())


def trading_days(start, end) -> list[str]:
    if not start or not end or str(start) > str(end):
        return []
    return [str(d.date()) for d in pd.date_range(start, end, freq="D") if is_trading(d)]


def expected_date(now=None) -> str:
    """現在應該已有正式封存的最近交易日：交易日 D 的封存期限是 D+1 日 07:00（台北）。"""
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    if now.tzinfo is None:
        now = now.tz_localize(TZ)
    d = (now - pd.Timedelta(hours=STALE_HOUR)).normalize() - pd.Timedelta(days=1)
    for _ in range(20):
        if is_trading(d):
            return str(d.date())
        d -= pd.Timedelta(days=1)
    return str(d.date())


def kind_of(asof: str, now) -> str:
    """sealed_2300：所屬交易日 23:00 之後、下一個交易日 08:30 以前的執行；之前是收盤預覽（close_preview）；
    過了 08:30 已經可以成交，叫 after_cutoff，只供回顧（v3.51.0，RC17 P0-A）。"""
    from .sealtime import qualify
    return {"sealed": "sealed_2300", "preview": "close_preview", "late": "after_cutoff"}[qualify(asof, True, now)["state"]]


# ================================================================== 封存
def lines_of(res: dict) -> dict:
    """當天每條線的名單（正式 B0、R2′ 研究副本、兩個決策層規則組）。停發的線記下原因。"""
    out = {}
    for h, hb in (res.get("horizons") or {}).items():
        ps = (hb.get("latest") or {}).get("picks") or []
        out[f"B0-{h}"] = {"tickers": [str(p.get("ticker")) for p in ps], "scores": [round(float(p.get("score") or 0), 6) for p in ps]}
    r2 = res.get("r349") or {}
    if r2:
        out["R2p"] = ({"halt": str(r2["halt"])[:200]} if r2.get("halt") else
                      {"tickers": [x["ticker"] for x in r2.get("picks") or []], "w": [round(float(x["w"]), 6) for x in r2.get("picks") or []],
                       "batch": r2.get("batch"), "spec": r2.get("spec")})
    for key, name in (("decide", "D348"), ("decide3491", "D3491")):
        d = res.get(key) or {}
        for h in ("short", "mid", "long"):
            t = (d.get(h) or {}).get("today")
            if t:
                out[f"{name}-{h}"] = {"tickers": list(t.get("picks") or []), "gated": bool(t.get("gated")), "digest": t.get("digest")}
    return out


def pool_members(B, res: dict) -> dict:
    """v3.49.5（RC12 §9.2-6「從現在開始逐日保全母池」）：最新換股日各期間實際使用的母池成員（排序後代號），封進雜湊鏈，
    之後下市、停牌、轉板也能還原當天的可選範圍。"""
    out = {}
    try:
        rules = list(B.meta.get("rules") or [])
        RK = np.asarray(B.a["RANKS"])
        for h, hb in (res.get("horizons") or {}).items():
            cp = hb.get("chosen_pool") or {}
            if cp.get("rule") in rules and cp.get("size"):
                r = RK[rules.index(cp["rule"])][-1]
                mem = sorted(str(B.tickers[j]) for j in np.where((r > 0) & (r <= int(cp["size"])))[0])
                out[h] = {"rule": cp["rule"], "size": int(cp["size"]), "n": len(mem), "members": "|".join(mem)}
    except Exception:  # noqa: BLE001
        return {}
    return out


def make_seal(res: dict, meta: dict, cfg: dict, version: str, now=None, commit: str | None = None, pools: dict | None = None) -> dict:
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    if now.tzinfo is None:
        now = now.tz_localize(TZ)
    signal = str((res.get("protocol") or {}).get("last_date") or (meta.get("sig_dates") or [""])[-1])
    asof = str((meta.get("days") or [signal])[-1])           # v3.49.2：封存以資料日為準（換股日每 5 日一次，可能比資料日早）
    ds = res.get("data_status") or {}
    r2 = res.get("r349") or {}
    bad = [c["name"] for c in (r2.get("contract") or []) if not c.get("ok")]
    from .r349 import regime_at
    body = {"schema": 1, "spec": SPEC, "data_asof": asof, "kind": kind_of(asof, now), "model_version": version,
            "config_hash": config_hash(cfg or {}), "commit": (commit if commit is not None else os.getenv("GITHUB_SHA", ""))[:12],
            "ts": {"period": asof, "effective": next_trading(asof), "sources": dict(meta.get("data_dates") or {}),
                   "fetched": meta.get("built"), "sealed": now.isoformat(timespec="seconds")},
            **({"run": {"id": os.getenv("GITHUB_RUN_ID", ""), "started": os.getenv("KOSTO_RUN_STARTED", "")}} if os.getenv("GITHUB_RUN_ID") else {}),                      # v3.53.0 對得回 GitHub 的那一次執行、幾點開始跑
            "signal_date": signal,
            "contract": {"ok": bool(ds.get("final", ds.get("complete", False))) and not ds.get("signal_regress"),
                         "text": str(ds.get("text", ""))[:200], "late": dict(ds.get("late") or {}), "r349_failed": bad,
                         "signal_regress": ds.get("signal_regress")},
            "regime": [r["date"] for r in regime_at(asof)] if asof else [],
            "lines": lines_of(res)}
    if pools:
        body["pools"] = pools                                     # v3.49.5 逐日保全母池（納入 payload 雜湊）
    body["lines_sha256"] = _h(body["lines"])
    body["payload_sha256"] = _h(body)
    return body


def append(chain: list | None, seal: dict, now=None) -> tuple[list, str]:
    """把封存接上雜湊鏈（只新增、不覆寫）。回傳（新鏈, 身分）。
    身分：official＝當天第一筆 23:00 後且資料已定版；audit＝當天已有正式封存後的重跑（只記錄，不取代）；
    official_partial＝隔天 06:00 後仍不完整，以不完整身分封存；failed＝23:00 後但資料未定版（等下一次）；preview＝23:00 前（不進鏈）；
    late＝過了下一次可以成交的截止才算出來：留一筆紀錄，不當成正式封存，也不補那一天的缺口（v3.51.0）。"""
    chain = list(chain or [])
    if seal["kind"] == "close_preview":
        return chain, "preview"
    now = pd.Timestamp(now) if now is not None else pd.Timestamp(seal["ts"]["sealed"])
    if now.tzinfo is None:
        now = now.tz_localize(TZ)
    asof = seal["data_asof"]
    has_official = any(r["data_asof"] == asof and r["role"] in ("official", "official_partial") for r in chain)
    if has_official:
        role = "audit"
    elif seal["kind"] == "after_cutoff":
        if any(r["data_asof"] == asof and r["role"] == "late" for r in chain):
            return chain, "late"                                              # 同一天只留一筆
        role = "late"
    elif seal["contract"]["ok"]:
        role = "official"
    elif now >= pd.Timestamp(asof, tz=TZ) + pd.Timedelta(days=1, hours=LAST_RUN_HOUR):
        role = "official_partial"
    else:
        role = "failed"
    row = {"seq": (chain[-1]["seq"] + 1) if chain else 1, "role": role, "data_asof": asof, "payload": seal,
           "payload_sha256": seal["payload_sha256"], "prev": chain[-1]["link"] if chain else "0" * 64}
    if role == "audit":
        off = next(r for r in chain if r["data_asof"] == asof and r["role"] in ("official", "official_partial"))
        row["same_as_official"] = off["payload"]["lines_sha256"] == seal["lines_sha256"]
    row["link"] = _h({k: v for k, v in row.items() if k != "link"})
    chain.append(row)
    return chain, role


def verify(chain: list | None) -> dict:
    """逐筆檢查：prev＝前一筆 link、link＝整筆雜湊、payload 雜湊與內容相符、同一天最多一筆正式封存。"""
    chain = chain or []
    seen = set()
    for k, r in enumerate(chain):
        if k and r.get("prev") != chain[k - 1].get("link"):
            return {"ok": False, "bad": k, "why": "鏈結斷開（前一筆雜湊不符）"}
        if _h({a: b for a, b in r.items() if a != "link"}) != r.get("link"):
            return {"ok": False, "bad": k, "why": "整筆內容與雜湊不符（可能被改動）"}
        p = r.get("payload") or {}
        if _h({a: b for a, b in p.items() if a != "payload_sha256"}) != r.get("payload_sha256"):
            return {"ok": False, "bad": k, "why": "封存內容與雜湊不符"}
        if _h(p.get("lines")) != p.get("lines_sha256"):
            return {"ok": False, "bad": k, "why": "名單與雜湊不符"}
        if r.get("role") in ("official", "official_partial"):
            if r["data_asof"] in seen:
                return {"ok": False, "bad": k, "why": "同一天出現兩筆正式封存"}
            seen.add(r["data_asof"])
    return {"ok": True, "bad": None, "why": "", "n": len(chain), "official": len(seen)}


def official_map(chain: list | None) -> dict:
    return {r["data_asof"]: r for r in (chain or []) if r.get("role") in ("official", "official_partial")}


def stale_status(chain: list | None, now=None) -> dict:
    """停滯：應有封存的最近交易日（隔天 07:00 為期限）還沒有正式封存。列出鏈開始以後缺漏的交易日。"""
    off = official_map(chain)
    exp = expected_date(now)
    first = min(off) if off else None
    last = max(off) if off else None
    missing = [d for d in trading_days(first, exp) if d not in off] if first else []
    return {"expected": exp, "last_official": last, "first": first, "stale": bool(first) and (last or "") < exp,
            "missing": missing[-20:], "n_missing": len(missing)}


def export_jsonl(chain: list | None) -> bytes:
    """封存鏈下載（每行一筆 JSON）。使用者自行保存一份，日後可比對雜湊，確認紀錄沒有被改動。"""
    return ("\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True, default=str) for r in (chain or [])) + "\n").encode("utf-8")


def load_jsonl(data: bytes) -> list:
    rows = []
    for ln in io.StringIO(data.decode("utf-8")):
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def compare_copy(mine: list, live: list) -> dict:
    """使用者保存的封存鏈與目前線上的鏈比較：使用者那份的每一筆都必須原封不動地出現在線上（只能往後新增）。"""
    rows = {_h(r) for r in live or []}
    changed = [r.get("seq") for r in mine or [] if _h(r) not in rows]
    v = verify(live)
    return {"ok": not changed and v["ok"], "changed": changed[:20], "mine": len(mine or []), "live": len(live or []), "live_ok": v["ok"]}


# ================================================================== 影子執行帳（每日淨值）
def _gap(R: np.ndarray, OC: np.ndarray) -> np.ndarray:
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.isfinite(OC), (1 + R) / (1 + OC) - 1, 0.0)


def paper_nav(B, entries: list, H: int, slots: int, cost: float = 0.00671, since: str | None = None) -> pd.Series:
    """一條線的紙上每日報酬：每筆紀錄＝一個子帳戶（資金 1/slots），次一交易日開盤買進、持有 H 日、第 H+1 日開盤賣出；
    子帳戶在買進日扣一次來回成本。沒有啟用的子帳戶視為現金（報酬 0）。只用已發生的報酬（未到期的算到最新收盤）。"""
    if not entries or any(k not in B.a for k in ("R", "OC")):
        return pd.Series(dtype=float)
    R, OC = np.asarray(B.a["R"], float), np.asarray(B.a["OC"], float)
    G = _gap(R, OC)
    days = pd.DatetimeIndex(B.days)
    tix = {str(t): j for j, t in enumerate(B.tickers)}
    D = len(days)
    tot = np.zeros(D)
    first = None
    for e in entries:
        if since and str(e["date"]) < str(since):
            continue
        t = int(days.searchsorted(pd.Timestamp(e["date"])))
        if t >= D or str(days[t].date()) != str(e["date"]):
            continue
        js = [tix[str(x)] for x in e.get("tickers") or [] if str(x) in tix]
        if not js:
            continue
        w = np.asarray(e.get("w") or [1.0] * len(js), float)[:len(js)]
        w = w / w.sum()
        for k in range(t + 1, min(t + H + 2, D)):
            if k == t + 1:
                r = np.nan_to_num(OC[k, js])
            elif k <= t + H:
                r = np.nan_to_num(R[k, js])
            else:
                r = np.nan_to_num(G[k, js])
            tot[k] += float((w * r).sum()) / slots
        if t + 1 < D:
            tot[t + 1] -= cost / slots
            first = t + 1 if first is None else min(first, t + 1)
    if first is None:
        return pd.Series(dtype=float)
    return pd.Series(tot[first:], index=days[first:])


def entries_r2(log: list | None, spec_prefix: str = "r2p-rc11") -> list:
    return [{"date": e["date"], "tickers": [x["ticker"] for x in e.get("picks") or []], "w": [x["w"] for x in e.get("picks") or []]}
            for e in log or [] if e.get("forward") and not e.get("halt") and str(e.get("spec", "")).startswith(spec_prefix)]


def entries_b0(B, picks_log: list | None, h: str = "mid") -> list:
    """B0 每天都記名單；影子執行帳只取訊號日（每 5 個交易日一批，與正式模型的換股節奏相同），名次權重 1.5→0.5。"""
    sig = {str(d.date()) for d in pd.DatetimeIndex(B.sig_dates)}
    out = []
    for e in picks_log or []:
        if e.get("h") != h or e["date"] not in sig or not e.get("picks"):
            continue
        n = len(e["picks"])
        w = np.linspace(1.5, 0.5, n) if n > 1 else np.ones(1)
        out.append({"date": e["date"], "tickers": list(e["picks"]), "w": (w / w.sum()).tolist()})
    return out


def nav_stats(r: pd.Series) -> dict:
    if r is None or len(r) == 0:
        return {"days": 0, "ret": None, "mdd": None, "first": None}
    nav = np.cumprod(1 + r.to_numpy(float))
    return {"days": int(len(r)), "ret": float(nav[-1] - 1), "mdd": float(np.min(nav / np.maximum.accumulate(nav) - 1)),
            "first": str(r.index[0].date())}


def bench_series(B, index) -> pd.Series:
    if "BENCH" not in B.a or index is None or len(index) == 0:
        return pd.Series(dtype=float)
    b = pd.Series(np.asarray(B.a["BENCH"], float), index=pd.DatetimeIndex(B.days))
    return b.reindex(index).fillna(0.0)


# ================================================================== 成績榜、燈號、提案
def scoreboard(B, res: dict, auto: dict) -> dict:
    """全體成績榜（只用上線後的紀錄）：B0 三期間、R2′、決策層兩個規則組、W 線初篩狀態；並附含息 0050 同期。"""
    from . import forward as FW
    from . import r349 as R2
    rows = []
    lg = auto.get("picks_log") or []
    sm = FW.summary(B, lg) if lg else pd.DataFrame()
    for h in ("short", "mid", "long"):
        if h in sm.index:
            x = sm.loc[h]
            rows.append({"line": f"B0 {h}", "role": "正式", "since": auto.get("live_since"), "records": int(x["筆數"]),
                         "independent": int(x.get("不重疊已到期份數") or 0) if pd.notna(x.get("不重疊已到期份數")) else 0,
                         "mean_excess": _f(x.get("不重疊費後超額（兩邊都扣成本）")), "all_excess": _f(x.get("到期費後超額（兩邊都扣成本）")), "note": "對同期 0050；已到期、扣成本、名次權重"})
    p = R2.params(B)
    since = str(p.get("forward_from"))
    r2 = paper_nav(B, entries_r2(auto.get("r349_log")), 20, 4, since=since)
    b0 = paper_nav(B, entries_b0(B, lg, "mid"), 20, 4, since=since)
    st2, st0 = nav_stats(r2), nav_stats(b0)
    bb = nav_stats(bench_series(B, r2.index if len(r2) else b0.index))
    fs = (res.get("r349") or {}).get("forward_stats") or {}
    rows.append({"line": "R2′ 研究副本", "role": "確認軌", "since": since, "records": int(fs.get("n") or 0), "independent": int(fs.get("n") or 0) // 4,
                 "mean_excess": None, "all_excess": _f(fs.get("mean_net")), "nav": st2, "note": "每批扣一次來回成本；影子執行帳見淨值"})
    rows.append({"line": "B0 中線（影子執行帳）", "role": "對照", "since": since, "records": 0, "independent": 0, "mean_excess": None,
                 "all_excess": None, "nav": st0, "note": "只取訊號日、4 批輪動，與 R2′ 同一套算法"})
    for key, name in (("decide", "決策層 3.48"), ("decide3491", "決策層 3.49.1")):
        fw = (res.get(key) or {}).get("forward") or {}
        for h in ("short", "mid", "long"):
            o = fw.get(h) or {}
            if o:
                rows.append({"line": f"{name} {h}", "role": "研究", "since": (res.get(key) or {}).get("forward_from"),
                             "records": int(o.get("records") or 0), "independent": int(o.get("n") or 0), "mean_excess": _f(o.get("mean")),
                             "all_excess": None, "note": f"空手 {o.get('empty', 0)} 批"})
    w = res.get("watch") or {}
    screen = [{"key": r.get("key"), "h": r.get("h"), "status": r.get("status"), "d_ret": _f(r.get("d_ret")), "days": r.get("days")}
              for r in w.get("rows") or []]
    return {"rows": rows, "screen": screen, "bench": bb, "r2_nav": st2, "b0_nav": st0,
            "diff": _logdiff(r2, b0)}


def _f(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _logdiff(a: pd.Series, b: pd.Series) -> list:
    if a is None or b is None or not len(a) or not len(b):
        return []
    idx = a.index.intersection(b.index)
    return (np.log1p(a.reindex(idx).to_numpy(float)) - np.log1p(b.reindex(idx).to_numpy(float))).tolist()


def ic_light(ic_monthly: list | None) -> dict:
    """快軌：R2′ 總分的每月（不重疊）IC。v3.49.6 改規則：最近 12 個月有 10 個以上 < 0 才亮黃燈（governance.ic_alarm）；
    原本的「連 2 個月 < 0」在完全沒有訊號時一年有 90.8% 會亮（RC13 第 13 頁）。只觸發檢視，不改權重。"""
    from .governance import ic_alarm
    v = [x for x in ic_monthly or [] if x.get("ic") is not None]
    a = ic_alarm([x["ic"] for x in v])
    last = f"最新 {v[-1]['ic']:+.3f}" if v else ""
    return {"level": "yellow" if a["on"] else ("green" if a["state"] == "正常" else "gray"), "n": len(v), "last": [x["ic"] for x in v[-2:]],
            "text": (f"R2′ 總分最近 12 個不重疊月有 {a['neg']} 個月 IC < 0：人工檢視（不改權重）" if a["on"] else
                     f"R2′ 月度 IC {len(v)} 個，{last}；滿 12 個月才判定" if a["state"] == "樣本不足" and v else
                     f"R2′ 最近 12 個月有 {a['neg']} 個月 IC < 0（10 個以上才亮燈），{last}" if v else "還沒有可用的月度 IC")}


def heartbeat(chain: list | None, res: dict, board: dict | None, now=None, kappa: float = 1.0, alarm_c: float = 2.392) -> dict:
    """燈號：紅＝資料停滯、封存鏈驗證不過、R2′ 對 B0 落後警戒；黃＝R2′ 資料契約停發、IC 連續轉負、當天只有不完整封存；綠＝其他。
    κ 未經 P1 校準前以 1 試算（誤報率會偏高或偏低：κ 低估 20% 時一年誤報約 8%，見文件）。"""
    from .r349 import alarm as _alarm
    items = []
    vf = verify(chain)
    stl = stale_status(chain, now)
    gone = stl["missing"][-20:] if not stl["stale"] else stl["missing"][:-1][-20:]                          # v3.52.0 缺了哪幾天要寫出來：以前只寫「完整」，看不出少了三天
    items.append(("封存鏈", "red" if not vf["ok"] else "yellow" if gone else "green",
                  vf["why"] or f"{vf.get('n', 0)} 筆、正式封存 {vf.get('official', 0)} 天，雜湊鏈完整" + (f"；缺 {'、'.join(d[5:].replace('-', '/') for d in gone[-6:])}，這幾天的名單不能當正式證據，也不能補" if gone else "")))
    if stl["stale"]:
        items.append(("資料停滯", "red", f"{stl['expected']} 應有正式封存，最後一筆是 {stl['last_official']}"))
    elif not stl["first"]:
        items.append(("資料停滯", "gray", "封存鏈尚未開始（第一次 23:00 後的每日研究完成後開始）"))
    else:
        items.append(("資料停滯", "green", f"最新正式封存 {stl['last_official']}"))
    off = official_map(chain)
    if stl["last_official"] and off[stl["last_official"]]["role"] == "official_partial":
        items.append(("資料完整度", "yellow", "最新封存是「不完整」身分：" + off[stl["last_official"]]["payload"]["contract"]["text"]))
    sr = (res.get("data_status") or {}).get("signal_regress")
    if sr:
        items.append(("換股日倒退", "red", f"這次的名單日 {sr.get('run_signal_date')} 早於已公布的 {sr.get('newest_logged')}：未寫入前瞻紀錄；請檢查資料日期與訊號排程"))
    sch = (res.get("data_status") or {}).get("schedule") or {}
    if sch and not sr:
        items.append(("換股排程", "green", f"資料日 {sch.get('data')}、名單（換股）日 {sch.get('signal')}；每 5 個交易日換股一次"))
    r2 = res.get("r349") or {}
    if r2.get("halt"):
        items.append(("R2′ 資料契約", "yellow", "今天停發：" + str(r2["halt"])[:120]))
    elif r2:
        items.append(("R2′ 資料契約", "green", "全部通過"))
    icl = ic_light(r2.get("ic_monthly"))
    items.append(("R2′ 月度 IC（快軌）", icl["level"], icl["text"]))
    diff = (board or {}).get("diff") or []
    if len(diff) >= 20:
        a = _alarm(diff, kappa=kappa, c=alarm_c)
        hit = [x for x in a if x.get("alarm")]
        items.append(("R2′ 對 B0 落後警戒", "red" if hit else "green",
                      (f"第 {hit[0]['t']} 日觸發（Z＝{hit[0]['z']:.2f}）：人工健檢，不自動換模" if hit else f"已檢查 {len(a)} 次，未觸發")
                      + "；κ 未校準（暫用 1）"))
    else:
        items.append(("R2′ 對 B0 落後警戒", "gray", f"前瞻日差 {len(diff)} 天，滿 20 天才檢查"))
    order = {"red": 3, "yellow": 2, "green": 1, "gray": 0}
    top = max((order[c] for _, c, _ in items), default=0)
    light = {3: "red", 2: "yellow"}.get(top, "green")
    return {"light": light, "items": [{"name": a, "level": b, "text": c} for a, b, c in items], "stale": stl, "verify": vf}


def proposals(res: dict, hb: dict, signoff: list | None = None) -> list:
    """依今天的證據產生調整提案（不會自動執行）；已在 config/signoff.yaml 簽核的標示出來。"""
    out = []
    asof = str((res.get("protocol") or {}).get("last_date", ""))
    for it in hb.get("items") or []:
        if it["name"] in ("資料停滯", "封存鏈", "換股日倒退") and it["level"] == "red":
            out.append({"id": f"A-{asof}-{it['name']}", "level": "A", "text": it["name"] + "：" + it["text"], "action": "停發新增研究名單、顯示提示"})
        if it["name"] == "R2′ 月度 IC（快軌）" and it["level"] == "yellow":
            out.append({"id": f"C-{asof}-ic", "level": "C", "text": it["text"], "action": "列入 3.50 挑戰槽檢視（因子失效？），不改 R2′"})
        if it["name"] == "R2′ 對 B0 落後警戒" and it["level"] == "red":
            out.append({"id": f"C-{asof}-alarm", "level": "C", "text": it["text"], "action": "人工健檢：資料、執行、制度；不自動停用或改權重"})
    for r in (res.get("watch") or {}).get("rows") or []:
        if r.get("status") == "pass":
            out.append({"id": f"C-{r.get('key')}-{r.get('h')}", "level": "C", "text": f"{r.get('key')} {r.get('h')} 通過初篩",
                        "action": "可登錄為確認軌候選（自核准日重新起算 735 日）；不能直接換模"})
    for h, o in ((res.get("decide3491") or {}).get("forward") or {}).items():
        if isinstance(o, dict) and o.get("g1_stop"):
            out.append({"id": f"A-{asof}-g1-{h}", "level": "A", "text": f"決策層 3.49.1 {h}：G1 風度閘門前瞻效果為負",
                        "action": "已自動停用 G1（只會變保守）"})
    signed = {str(x.get("id")): x for x in signoff or [] if isinstance(x, dict)}
    for p in out:
        if p["id"] in signed:
            p["signed"] = signed[p["id"]]
    return out


def load_signoff(path: Path | None = None) -> list:
    p = path or (ROOT / "config" / "signoff.yaml")
    try:
        import yaml
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        return list(data.get("signoff") or [])
    except Exception:  # noqa: BLE001
        return []


# ================================================================== 研究登錄表（只能追加）
def load_registry(path: Path | None = None) -> list:
    p = path or (ROOT / "config" / "research_registry.jsonl")
    rows = []
    try:
        for ln in p.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if ln and not ln.startswith("#"):
                rows.append(json.loads(ln))
    except Exception:  # noqa: BLE001
        return []
    return rows


def registry_check(rows: list, seen: list | None) -> dict:
    """只能追加：上一次看到的每一筆（雜湊）都必須原樣出現在同一個位置。
    v3.51.0（RC17 5.3）：每一條線還要過資格檢查（kosto/gatekeeper.py）；超過上限、例外規格被改、同代號改規格 → blocked，整張表不算過。"""
    from .gatekeeper import review
    hs = [_h(r) for r in rows]
    prev = list(seen or [])
    changed = [k for k, x in enumerate(prev) if k >= len(hs) or hs[k] != x]
    n_lines = sum(1 for r in rows if r.get("counts_toward_N", True) and r.get("kind") != "note")
    blocked = [x for x in review(rows) if x["state"] == "blocked"]
    return {"ok": not changed and not blocked, "changed": changed[:20], "blocked": blocked, "n": len(rows), "N": n_lines, "seen": hs if not changed else prev,
            "new": max(0, len(hs) - len(prev))}


# ================================================================== 實帳（App 內處理，不上傳）
FILL_COLS = {"日期": "date", "成交日期": "date", "date": "date", "代號": "ticker", "股票代號": "ticker", "ticker": "ticker",
             "買賣": "side", "side": "side", "股數": "qty", "成交股數": "qty", "qty": "qty", "價格": "price", "成交價": "price",
             "price": "price", "手續費": "fee", "fee": "fee", "交易稅": "tax", "證交稅": "tax", "tax": "tax",
             "委託股數": "order_qty", "order_qty": "order_qty", "類別": "route", "route": "route"}


def read_fills(data: bytes) -> pd.DataFrame:
    """券商成交明細 CSV → 標準欄位（date, ticker, side=+1 買／−1 賣, qty, price, fee, tax, order_qty, route）。代號保留前導零。"""
    df = pd.read_csv(io.BytesIO(data), dtype=str, encoding="utf-8-sig")
    df = df.rename(columns={c: FILL_COLS.get(str(c).strip(), str(c).strip()) for c in df.columns})
    need = {"date", "ticker", "side", "qty", "price"}
    if not need <= set(df.columns):
        raise ValueError("缺少欄位：" + "、".join(sorted(need - set(df.columns))) + "（需要 日期、代號、買賣、股數、價格）")
    out = pd.DataFrame({"date": pd.to_datetime(df["date"]).dt.strftime("%Y-%m-%d"), "ticker": df["ticker"].str.strip()})
    s = df["side"].astype(str).str.strip().str.upper()
    out["side"] = np.where(s.isin(["買", "買進", "B", "BUY", "1"]), 1, np.where(s.isin(["賣", "賣出", "S", "SELL", "-1"]), -1, 0))
    if (out["side"] == 0).any():
        raise ValueError("買賣欄只能是 買／賣（或 B／S）")
    for c in ("qty", "price", "fee", "tax", "order_qty"):
        out[c] = pd.to_numeric(df[c].astype(str).str.replace(",", ""), errors="coerce") if c in df else np.nan
    out["route"] = df["route"].astype(str) if "route" in df else np.where(out["qty"] % 1000 == 0, "整股", "零股")
    if (out["qty"] <= 0).any() or (out["price"] <= 0).any():
        raise ValueError("股數與價格必須大於 0")
    return out


def _ref_open(B, day: str, ticker: str):
    """成交當天的開盤價（未還原，和券商成交明細同一把尺）。
    3.55：看盤資料包（Q_O，近 500 個交易日逐日）優先；更早的日子只有訊號日存了收盤價，用當天開收比反推；兩者都沒有就回 None。
    3.49.1–3.54.0 拿「第幾個交易日」去查「第幾個訊號日」的收盤價：正式資料包每 5 天才有一列訊號日，查到的是別天的價格。"""
    tix = {str(x): j for j, x in enumerate(B.tickers)}
    j = tix.get(str(ticker))
    if j is None:
        return None
    qd = [str(pd.Timestamp(x).date()) for x in B.meta.get("q_days") or []]
    if "Q_O" in B.a and day in qd:
        o = float(np.asarray(B.a["Q_O"])[qd.index(day), j])
        if np.isfinite(o) and o > 0:
            return o
    if "CLOSE" not in B.a or "OC" not in B.a:
        return None
    days = pd.DatetimeIndex(B.days)
    t = int(days.searchsorted(pd.Timestamp(day)))
    if t >= len(days) or str(days[t].date()) != day:
        return None
    C = np.asarray(B.a["CLOSE"])
    if len(C) == len(days):
        row = t
    else:
        sig = np.asarray(B.a["sig_pos"] if "sig_pos" in B.a else pd.DatetimeIndex(days).searchsorted(pd.DatetimeIndex(B.sig_dates)))
        hit = np.flatnonzero(sig == t)
        if not len(hit) or len(sig) != len(C):
            return None
        row = int(hit[0])
    c, oc = float(C[row, j]), float(np.asarray(B.a["OC"])[t, j])
    return c / (1 + oc) if np.isfinite(c) and np.isfinite(oc) and c > 0 else None


def drift(B, fills: pd.DataFrame, fee_rate: float = 0.001425 * 0.6, min_fee: float = 20, assumed_slip: float = 0.001) -> dict:
    """每筆成交對照「當天開盤價」（回測與影子帳的成交假設）：滑價（買進付更多、賣出收更少為正）、手續費是否觸及低消。
    分組：整股／零股 × 成交金額。每組 ≥ 30 筆且中位滑價與假設差 > 5bp → 產生 B 級成本提案（不會自動改參數）。"""
    rows = []
    for _, x in fills.iterrows():
        ref = _ref_open(B, x["date"], x["ticker"])
        amt = float(x["qty"]) * float(x["price"])
        slip = (float(x["side"]) * (float(x["price"]) / ref - 1)) if ref else np.nan
        fee_th = max(min_fee, amt * fee_rate)
        rows.append({**x.to_dict(), "amount": amt, "ref_open": ref, "slip": slip, "fee_model": fee_th,
                     "fee_gap": (float(x["fee"]) - fee_th) if np.isfinite(x.get("fee", np.nan)) else np.nan,
                     "unfilled": (float(x["order_qty"]) - float(x["qty"])) / float(x["order_qty"])
                     if np.isfinite(x.get("order_qty", np.nan)) and x.get("order_qty", 0) > 0 else np.nan,
                     "size": "< 1 萬" if amt < 1e4 else ("1～5 萬" if amt < 5e4 else ("5～20 萬" if amt < 2e5 else "≥ 20 萬"))})
    df = pd.DataFrame(rows)
    groups, props = [], []
    if not df.empty:
        for (route, size), g in df.groupby(["route", "size"]):
            s = g["slip"].dropna()
            med = float(s.median()) if len(s) else np.nan
            item = {"route": route, "size": size, "n": int(len(g)), "n_ref": int(len(s)), "median_bp": med * 1e4 if np.isfinite(med) else None,
                    "p90_bp": float(s.quantile(0.9)) * 1e4 if len(s) else None, "fee_hit": float((g["amount"] * fee_rate < min_fee).mean()),
                    "unfilled": float(g["unfilled"].mean()) if g["unfilled"].notna().any() else None}
            groups.append(item)
            if len(s) >= 30 and np.isfinite(med) and abs(med - assumed_slip) > 0.0005:
                props.append({"id": f"B-cost-{route}-{size}", "level": "B",
                              "text": f"{route}、{size}：實測中位滑價 {med * 1e4:.1f}bp（{len(s)} 筆），假設 {assumed_slip * 1e4:.0f}bp",
                              "action": f"下一版前瞻成本試算改為 {med * 1e4:.1f}bp（待簽核；不回改歷史回測）"})
    return {"rows": df, "groups": groups, "proposals": props}


def follow_rate(chain: list | None, fills: pd.DataFrame, line: str = "B0-mid", window: int = 2) -> dict:
    """使用者選擇：正式封存的建議名單中，封存後 window 個交易日內實際買進的比例（落差歸因的第一步）。"""
    off = official_map(chain)
    if fills is None or fills.empty or not off:
        return {"n": 0}
    buys = fills[fills["side"] > 0]
    hit = tot = 0
    for d, r in off.items():
        lst = ((r.get("payload") or {}).get("lines") or {}).get(line) or {}
        tk = lst.get("tickers") or []
        if not tk:
            continue
        end = d
        for _ in range(window):
            end = next_trading(end)
        got = set(buys[(buys["date"] > d) & (buys["date"] <= end)]["ticker"])
        hit += len(set(tk) & got)
        tot += len(tk)
    return {"n": tot, "followed": hit, "rate": hit / tot if tot else None}


# ================================================================== 每日研究呼叫
def daily(B, res: dict, prev: dict, cfg: dict, version: str, now=None, log=None) -> dict:
    """cli.py research 呼叫：封存、驗證、成績榜、燈號、提案、登錄表檢查。回傳 res["loop"]；鏈與登錄表雜湊另回存 auto。"""
    say = log or (lambda *_: None)
    seal = make_seal(res, getattr(B, "meta", {}) or {}, cfg, version, now, pools=pool_members(B, res))
    chain, role = append(prev.get("seals"), seal, now)
    board = scoreboard(B, res, res.get("auto") or {})
    hb = heartbeat(chain, res, board, now)
    reg = registry_check(load_registry(), prev.get("registry_seen"))
    if not reg["ok"]:
        hb["items"].append({"name": "研究登錄表", "level": "red", "text": (f"第 {reg['changed']} 筆被改寫（只能追加）" if reg["changed"] else "") + "；".join(x["why"] for x in reg["blocked"][:3])})
        hb["light"] = "red"
    sign = load_signoff()
    props = proposals(res, hb, sign)
    say(f"實績閉環：封存身分 {role}；燈號 {hb['light']}；研究登錄表 {reg['n']} 筆（計入 N 的 {reg['N']} 條）")
    return {"spec": SPEC, "role": role, "seal": {k: seal[k] for k in ("data_asof", "kind", "ts", "contract", "regime", "lines_sha256")},
            "heartbeat": hb, "board": board, "proposals": props, "registry": {k: reg[k] for k in ("ok", "changed", "blocked", "n", "N", "new")},
            "signoff": sign, "levels": LEVELS, "d_steps": D_STEPS, "_chain": chain, "_registry_seen": reg["seen"]}
