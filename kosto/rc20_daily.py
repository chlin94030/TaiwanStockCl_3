"""v3.54.0 重新競爭的日常：每天封存哪幾條、什麼時候整套重跑、重跑以後能改什麼、什麼時候要喊停。

每天    固定的九條線算出當天名單，和 B0 用同一套規則封存（kosto.shadow：23:00 以後、開盤前、不覆寫、雜湊鏈＋GitHub 收件時間）。
每 20 個交易日  全部參賽者整套重跑一次（第一次更新、規格改變也會跑）；其他日子沿用上一次的結果，畫面寫明是哪一天算的。
提案    只產生「要不要換」的提案，寫進只增不改的紀錄；不自動換模型、不改 B0、不改部位上限。一次最多動 5 個百分點，超過就當成新模型重新登錄。
失效預警  黃橙紅三級（kosto.breaker）；資料不足就寫資料不足。
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd

from . import rc20
from . import rc20_ledger as L
from . import rc20_weights as W
from .breaker import ZH as LEVEL_ZH, factor_state, sleeve_state
from .signals20 import THEME_ZH, THEMES

EVERY = 20                                                            # 幾個交易日整套重跑一次
LINES = {  # 代號：(參賽者, 期間, 名稱, 上一代, 說明)。權重寫死的附在登錄表；會重估的寫規則，不能直接升級
    "R20-CORE": ("CORE", W.HZ, "十因子核心", "B0", "審查者 RC19 的十個因子，負號照原表；籌碼、KOSTO、美股都是 0。其他線的對照"),
    "R20-CK": ("RC20.C1K1X0N0", W.HZ, "核心＋籌碼＋KOSTO（半額）", "R20-CORE", "RC20 第 2 節指定的主要問題：中線加籌碼 5%、KOSTO 3% 有沒有用"),
    "R20-C": ("RC20.C1K0X0N0", ("mid",), "核心＋籌碼（半額）", "R20-CORE", "拆開看籌碼"),
    "R20-K": ("RC20.C0K1X0N0", ("mid",), "核心＋KOSTO（半額）", "R20-CORE", "拆開看 KOSTO"),
    "R20-NINE": ("FIX.EW9", W.HZ, "九個主題等權", "B0", "籌碼、KOSTO、台美、消息、供應鏈、基本面、成長、量價、低波動各九分之一；不看任何歷史結果"),
    "R20-DEV": ("FIX.DEV", W.HZ, "開發期重選（寫死）", "B0", "使用者 2026-12-24 報告的真實單因子資料，只用 2025-12-24 以前那一段，照「全部因子重選」的規則挑出來再凍結；和「全部因子重選」比，差別是權重不會再變，所以可以升級"),
    "R20-OPEN": ("OPEN.LEAGUE", W.HZ, "全部因子重選（照登錄方向）", "B0", "每季用已結清的淨報酬重選；規則寫死、權重會變，所以只能觀察，要升級得先凍結成新代號"),
    "R20-FREE": ("OPEN.FREE", W.HZ, "全部因子重選（不預設方向）", "R20-OPEN", "同上，不預設方向，用相關矩陣去重複"),
    "R20-MS": ("SPEC.ORTHO", W.HZ, "多週期規格（正交化＋收縮）", "B0", "另一份規格書的先驗、上下限、單期 5%、不交易區"),
}
SINCE = rc20.SINCE


def catalog_rows() -> list[tuple]:
    """因子總表用：(代號, 名稱, 說明, 期間)。"""
    return [(k, v[2], v[4], v[1]) for k, v in LINES.items()]


def fixed_weights(key: str) -> dict | None:
    """寫死權重的線：{期間: {因子: 權重}}；會重估的線回傳 None。"""
    ent, hz = LINES[key][0], LINES[key][1]
    if ent == "FIX.EW9":
        return {h: {f: round(v, 9) for f, v in W.flat(W.nine(h)).items()} for h in hz}
    if ent == "FIX.DEV":
        return {h: dict(W.DEV[h]) for h in hz}
    if ent == "CORE" or ent.startswith("RC20."):
        k = W.ZERO if ent == "CORE" else ent[5:]
        return {h: {f: round(v, 9) for f, v in dict(W.designs(h))[k]["coeff"].items()} for h in hz}
    return None


def registry_rows(day: str = "2026-12-29") -> list[dict]:
    """要登錄的九條線。程式和登錄表要一致（tests/test_v3540_daily.py 核對）。"""
    out = []
    for k, (ent, hz, nm, par, why) in LINES.items():
        w = fixed_weights(k)
        out.append({"variant_id": k, "parent_id": par, "kind": "line", "role": "探索", "preregistered_at": day, "forward_start_date": SINCE, "status": "active", "counts_toward_N": True, "h": hz[-1] if len(hz) == 1 else "all", "spec": rc20.SPEC_ID, "entrant": ent,
                    **({"weights": w} if w else {"rule": "每 13 個換股日重估；只用已結清再隔 5 個交易日的淨報酬標籤；公式見 kosto/rc20_weights.py"}), "doc": f"docs/v3.54.0_protocol.md 第 7 節：{nm}。{why}"})
    return out


def allowed(log=lambda *_: None) -> set:
    from .gatekeeper import allowed as ok
    from .loop import load_registry
    can, bad = ok(load_registry(), list(LINES))
    for x in bad:
        log(f"重新競爭的線 {x['id']} 擋下：{x['why']}")
    return can


def due(prev: dict | None, B) -> str | None:
    """要不要整套重跑；要的話回傳原因。"""
    if not prev or not prev.get("h"):
        return "第一次"
    if prev.get("spec") != rc20.SPEC_ID:
        return "規格改變"
    if bool(prev.get("synthetic")) != bool(B.meta.get("synthetic")):
        return "資料來源改變"
    d = pd.DatetimeIndex(B.days)
    n = int((d > pd.Timestamp(prev["asof"])).sum())
    return f"距離上次 {n} 個交易日" if n >= EVERY else None


def lists_today(A, log=lambda *_: None) -> dict:
    """九條線今天的名單（放進影子線封存）；每一席的權重＝名次加權。"""
    from .replay import linear_weights
    can, out, extra = allowed(log), {}, {}
    for h in A.pool:
        need = {v[0] for k, v in LINES.items() if k in can and h in v[1]}
        E = rc20.entrants(A, h, light=True)
        mem = A.Z(h)[0]
        for k, (ent, hz, *_r) in LINES.items():
            if ent not in need or h not in hz or ent not in E or k not in can:
                continue
            pl, pk = A.plan(h, E[ent]["scores"], mem, **(E[ent].get("kw") or {}))
            t = [A.M.tickers[j] for j in (pk[-1] or [])]
            out.setdefault(k, {"since": SINCE})[h] = {"picks": t, "w": [round(float(x), 9) for x in linear_weights(len(t))], "days": A.H[h]}
        extra[h] = {k: rc20._weights_now(A, E[k]) for k in E}
        pl, _ = A.plan(h, E["B0R"]["scores"], mem, **E["B0R"]["kw"])
        x = A.play(h, pl)
        extra[h]["_alarm"] = alarms(A, h, x)
    return {"rows": out, "now": extra}


def alarms(A, h: str, b0: dict) -> dict:
    """現行模型這個期間的紅燈，以及九個主題各自的黃橙燈。"""
    from .rc20_replay import EMBARGO
    T, mem = A.themes(h), A.Z(h)[0]
    y0, S = A.IC(h)[2], A.S
    ic, sl = np.full((S, len(THEMES)), np.nan), np.full((S, len(THEMES)), np.nan)
    to, last = np.full((S, len(THEMES)), np.nan), [None] * len(THEMES)
    for i in range(max(0, S - 80), S):
        y = y0[i, mem[i]]
        ok = np.isfinite(y)
        for k in range(len(THEMES)):
            s = T[i][:, k]
            if len(s) >= 30:
                top = set(mem[i][np.argsort(-s, kind="stable")[: max(5, len(s) // 10)]].tolist())
                if last[k]:
                    to[i, k] = 1 - len(top & last[k]) / len(top)
                last[k] = top
            if ok.sum() >= 30 and s[ok].std() > 0:
                r = np.argsort(np.argsort(y[ok], kind="stable"), kind="stable")
                ic[i, k] = np.corrcoef(s[ok], r)[0, 1]
                sl[i, k] = np.polyfit(s[ok], y[ok], 1)[0]
    rows = []
    for k, t in enumerate(THEMES):
        v = ic[:, k][np.isfinite(ic[:, k])]
        lv = factor_state(ic[:, k], np.nanmean(to[-13:, k]) if np.isfinite(to[-13:, k]).any() else np.nan, sl[:, k], h, A.H[h] / A.step)
        rows.append({"theme": t, "name": THEME_ZH[t], "level": lv, "text": LEVEL_ZH[lv], "ic12": float(v[-12:].mean()) if len(v) >= 12 else None, "n": int(len(v))})
    s = sleeve_state(b0["nav"])
    return {"sleeve": {**s, "text": LEVEL_ZH[s["level"]]}, "themes": rows, "lag": f"最後一個能用的標籤離現在 {A.H[h] + EMBARGO} 個交易日"}


def propose(out: dict, old: list | None) -> list:
    """每次整套重跑都留一筆提案（包含「不換」）。只增不改。"""
    log = list(old or [])
    if any(x["asof"] == out["asof"] and x["spec"] == out["spec"] for x in log):
        return log
    rows = {}
    for h, z in out["h"].items():
        v, r = out["verdict"][h], {x["id"]: x for x in z["rows"]}
        ld = r.get(v["lead"], {})
        ok = v["action"] != "KEEP_CONTROL"
        rows[h] = {"action": "登錄成固定權重的新線，再從零累積前瞻" if ok else "KEEP_CONTROL", "lead": v["lead"], "vs_b0r": ld.get("b0r_diff"), "lo": ld.get("b0r_lo"), "hi": ld.get("b0r_hi"), "why": ld.get("why"), "whole_windows": z["nested"]["嚴格：至少三年訓練"]["whole_windows"], "pbo": z["pbo"].get("pbo"), "tried": z["tried"]}
    body = {"asof": out["asof"], "spec": out["spec"], "synthetic": out["synthetic"], "h": rows, "limit": "單次最多移動 5 個百分點；超過＝新模型，重新登錄、從零累積"}
    prev = log[-1]["sha"] if log else ""
    body["prev"] = prev
    body["sha"] = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, default=float).encode()).hexdigest()
    return [*log, body]


def proposals_ok(log: list | None) -> bool:
    last = ""
    for x in log or []:
        b = {k: v for k, v in x.items() if k != "sha"}
        if x.get("prev") != last or hashlib.sha256(json.dumps(b, sort_keys=True, ensure_ascii=False, default=float).encode()).hexdigest() != x["sha"]:
            return False
        last = x["sha"]
    return True


def weight_step(now: dict, new: dict) -> float:
    """兩組權重差多少：0.5 × Σ|Δw|（百分點）。"""
    s = lambda w: {f: 100 * v / (sum(map(abs, w.values())) or 1) for f, v in w.items()}                              # noqa: E731
    a, b = s(now), s(new)
    return .5 * sum(abs(a.get(f, 0) - b.get(f, 0)) for f in set(a) | set(b))


def run(B, cfg: dict, res: dict, prev: dict | None, log=lambda *_: None, budget_min: float = 40.0, force: bool = False, art=None, phases: list | None = None) -> dict:
    """每日研究呼叫。回傳要放進 res["rc20"] 的內容；名單併進 res["watch"]["lists"]，由原本的影子線流程封存。"""
    from .rc20_replay import Arena
    old = (prev or {}).get("rc20") or {}
    why = "指定重跑" if force else due(old, B)
    if why and budget_min >= 6:
        log(f"重新競爭整套重跑（{why}）…")
        out = rc20.run_all(B, cfg, res, log, budget_min, art=art)
        if phases:
            out["phases"] = rc20.phase_summary(phases, out)
        out["ran"] = {"asof": out["asof"], "why": why, "seconds": out["seconds"]}
    else:
        out = dict(old)
        if why:
            log(f"重新競爭要重跑（{why}），但時間不夠；沿用 {old.get('asof') or '—'} 的結果")
    A = Arena(B, cfg, res, log)
    t = lists_today(A, log)
    out["coverage"] = B.meta.get("coverage20") or []
    out["today"] = {"asof": str(B.sig_dates[-1].date()), **t}
    ls = (res.get("watch") or {}).get("lists")
    if ls is not None and ls.get("date") == str((res.get("protocol") or {}).get("last_date", "")):
        ls["rows"] |= t["rows"]
    au = res.setdefault("auto", {})
    if why and out.get("h"):
        au["rc20_proposals"] = propose(out, au.get("rc20_proposals") or ((prev or {}).get("auto") or {}).get("rc20_proposals"))
    elif au.get("rc20_proposals") is None:
        au["rc20_proposals"] = ((prev or {}).get("auto") or {}).get("rc20_proposals") or []
    red = [f"{rc20.ZH_H[h]}{x['_alarm']['sleeve']['text']}（{x['_alarm']['sleeve']['why']}）" for h, x in t["now"].items() if x["_alarm"]["sleeve"]["level"] == 3]
    amber = [f"{rc20.ZH_H[h]}・{r['name']}{r['text']}" for h, x in t["now"].items() for r in x["_alarm"]["themes"] if r["level"] in (1, 2)]
    out["alerts"] = {"red": red, "amber": amber}
    log(f"重新競爭：{len(t['rows'])} 條線算出今天的名單" + (f"；紅燈 {'、'.join(red)}" if red else "") + (f"；黃橙燈 {len(amber)} 項" if amber else ""))
    return out


__all__ = ["LINES", "run", "registry_rows", "due", "propose", "proposals_ok", "weight_step", "L"]
