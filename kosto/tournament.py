"""v1.9 冠軍／挑戰者自動晉級：每天用五種換股日比較「目前模型（冠軍）」與預先宣告的鄰近設定（挑戰者），
挑戰者連續領先夠久才自動換上，之後再以新冠軍為中心繼續找下一步 → 模型會隨資料慢慢自動優化，又不會追著雜訊跑。

規則（寫在設定檔 research.auto_promote，可關閉）：
  * 候選＝冠軍在 GRID 每個維度往上／往下一格（精簡因子數 k、價格假說比例、成長假說比例、續抱倍數、持股檔數）。
  * 分數只用開發期（歷史留出期不參與）：五種換股日平均的年化超額報酬與資訊比率；再看 2019-20 未用期間不可明顯退步。
  * 每日合格：超額 ≥ 冠軍 + min_gain、資訊比率不低於冠軍、2019-20 超額不低於冠軍 − 5pp。
  * v2.4 風險護欄：開發期最大回撤不可比冠軍深超過 auto_max_mdd_worse（預設 2 個百分點，與 v1.9「平衡型」門檻一致）。
    理由：v1.4→v1.7→v1.9 每一步都「多一點報酬、深一點回撤」，長線開發期最大回撤由 −39% 累積到 −45%，
    已超過「最大回撤比 0050 多不超過 10pp」的驗收閘門；自動晉級不能再單向往高風險方向走。
  * 同一個挑戰者連續 streak 個交易日都是第一名才換上；兩次換上至少間隔 cooldown 個交易日。
  * v3.15 三級晉級（第二、三份評審）：連續領先 streak 天只代表「在同一份開發資料上比較好」，所以先進「前瞻觀察」；
    標記日之後的新資料上，挑戰者累積報酬不低於冠軍、且滿 research.auto_forward_days（60）個交易日才換上，落後就退回。
    research.auto_forward_days: 0 ＝回到舊規則（直接換上）；research.auto_reset: true ＝一鍵回到設定檔模型。
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd

GRID = {"k": [3, 5, 8], "hyp_blend": [0.3, 0.5, 0.7], "growth_blend": [0.0, 0.3, 0.5],
        "hysteresis": [2.0, 2.5, 3.0], "top_k": [6, 8, 10]}
LABEL = {"k": "精簡因子數", "hyp_blend": "價格領先假說比例", "growth_blend": "成長動能假說比例", "hysteresis": "續抱倍數",
         "top_k": "持股檔數"}


def base_params(cfg: dict, h: str) -> dict:
    hc = cfg["horizons"][h]
    m = hc.get("model") or {}
    return {"k": int(m.get("k", 5)), "hyp_blend": float(m.get("hyp_blend", 0.0)), "growth_blend": float(m.get("growth_blend", 0.0)),
            "hysteresis": float(hc.get("hysteresis", 2.0)), "top_k": int(hc.get("top_k", cfg["research"]["top_k"]))}


def key(p: dict) -> str:
    return "|".join(f"{k}={p[k]:g}" for k in GRID)


def describe(p: dict, ref: dict | None = None) -> str:
    if ref is None:
        return "、".join(f"{LABEL[k]} {p[k]:g}" for k in GRID)
    diff = [f"{LABEL[k]} {ref[k]:g}→{p[k]:g}" for k in GRID if abs(p[k] - ref[k]) > 1e-9]
    return "、".join(diff) or "與冠軍相同"


def apply(cfg: dict, champions: dict | None) -> dict:
    """把冠軍設定套到設定檔副本（每日研究與 App 都用這個「有效設定」）。"""
    out = copy.deepcopy(cfg)
    for h, p in (champions or {}).items():
        if h not in out["horizons"]:
            continue
        hc = out["horizons"][h]
        m = dict(hc.get("model") or {})
        m.update({"k": int(p["k"]), "hyp_blend": float(p["hyp_blend"]), "growth_blend": float(p["growth_blend"])})
        hc["model"] = m
        hc["hysteresis"] = float(p["hysteresis"])
        hc["top_k"] = int(p["top_k"])
    return out


def challengers(p: dict) -> list[dict]:
    out = []
    for d, vals in GRID.items():
        cur = p[d]
        k = int(np.argmin([abs(v - cur) for v in vals]))
        for j in (k - 1, k + 1):
            if 0 <= j < len(vals) and abs(vals[j] - cur) > 1e-9:
                out.append(dict(p, **{d: vals[j]}))
    return out


def variant_of(R, h: str, p: dict):
    exp = (R.cfg["horizons"][h].get("model") or {}).get("exposure", "none")
    v = R.model_variant(h, k=p["k"], hyp_blend=p["hyp_blend"], growth_blend=p["growth_blend"], exposure=exp)
    v.hysteresis = float(p["hysteresis"])
    v.top_k = int(p["top_k"])
    return v


def forward_since(nav: pd.Series, since) -> tuple[float, int]:
    """僅計標記收盤後完整可得的報酬。"""
    if nav is None or not len(nav) or not since:
        return np.nan, 0
    k = int(nav.index.searchsorted(pd.Timestamp(since)))
    if k >= len(nav):
        return np.nan, 0
    base = nav.iloc[k]
    return float(nav.iloc[-1] / base - 1), int(len(nav) - k - 1)


def evaluate(R, res: dict, cfg_eff: dict, phase: int, presample: bool = False, observe: dict | None = None) -> list[dict]:
    """在一個研究資料包（一種換股日）上評估每個期間的冠軍與挑戰者（母池用當天每日研究選定的母池）。
    observe＝前瞻觀察中的挑戰者 {h: {"key", "since"}}：冠軍與該挑戰者另外記下標記日之後的累積報酬（v3.15）。"""
    rows = []
    for h, hb in res["horizons"].items():
        rule, size = hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"])
        champ = base_params(cfg_eff, h)
        ob = (observe or {}).get(h) or {}
        for p in [champ] + challengers(champ):
            v = variant_of(R, h, p)
            track = bool(ob) and key(p) in (ob.get("key"), key(champ))
            e = R.evaluate(rule, size, h, v, keep=track)
            fwd = (np.nan, 0)
            if track:
                r_ = e.pop("_res", None)
                e.pop("_hist", None)
                e.pop("_W", None)
                fwd = forward_since(getattr(r_, "nav", None), ob.get("since"))
            row = {"phase": phase, "h": h, "key": key(p), "params": p, "champion": key(p) == key(champ),
                   "dev_excess": e.get("dev_excess_cagr"), "dev_ir": e.get("dev_info_ratio"), "dev_cagr": e.get("dev_cagr"),
                   "dev_mdd": e.get("dev_mdd"), "hold_cagr": e.get("hold_cagr"), "fwd_ret": fwd[0], "fwd_days": fwd[1]}
            if presample:
                try:
                    ps = R.presample(h, rule, size, v)
                    row["pre_excess"] = ps.get("excess_cagr")
                except Exception:  # noqa: BLE001
                    row["pre_excess"] = np.nan
            rows.append(row)
    return rows


def update(prev: dict | None, rows: list[dict], res: dict, cfg: dict, cfg_eff: dict) -> dict:
    """依今天的比較結果更新冠軍狀態；回傳新的 auto 狀態（存進 results.pkl，隔天讀回）。"""
    st = copy.deepcopy(prev or {})
    st.setdefault("champions", {})
    st.setdefault("leader", {})
    st.setdefault("last_switch", {})
    st.setdefault("log", [])
    rcfg = cfg["research"]
    on = bool(rcfg.get("auto_promote", False))
    min_gain = float(rcfg.get("auto_min_gain", 0.02))
    need = int(rcfg.get("auto_streak", 10))
    cool = int(rcfg.get("auto_cooldown", 20))
    mdd_tol = rcfg.get("auto_max_mdd_worse", 0.02)               # None＝不檢查回撤（v1.9 原規則）
    fwd_need = int(rcfg.get("auto_forward_days", 0) or 0)          # v3.15 前瞻觀察天數（0＝直接換上）
    st.setdefault("observe", {})
    today = res["protocol"]["last_date"]
    same_day = (prev or {}).get("updated") == today          # 同一資料日重跑（備援排程、上傳程式觸發）→ 連續天數不重複累加
    t = pd.DataFrame(rows)
    table = {}
    for h in res["horizons"]:
        champ = base_params(cfg_eff, h)
        st["champions"].setdefault(h, champ)
        if t.empty or h not in set(t["h"]):
            continue
        tt = t[t["h"] == h]
        if "dev_mdd" not in tt:
            tt = tt.assign(dev_mdd=np.nan)
        g = tt.groupby("key").agg(dev_excess=("dev_excess", "mean"), dev_ir=("dev_ir", "mean"), dev_mdd=("dev_mdd", "mean"),
                                  hold_cagr=("hold_cagr", "mean"), n=("phase", "nunique"))
        if "pre_excess" in t:
            g = g.join(t[(t["h"] == h) & t["pre_excess"].notna()].groupby("key")["pre_excess"].mean())
        g["params"] = [next(r["params"] for r in rows if r["h"] == h and r["key"] == k_) for k_ in g.index]
        ck = key(champ)
        if ck not in g.index:
            continue
        c = g.loc[ck]
        g["d_excess"] = g["dev_excess"] - c["dev_excess"]
        g["d_ir"] = g["dev_ir"] - c["dev_ir"]
        g["d_mdd"] = g["dev_mdd"] - c["dev_mdd"]                    # 負＝回撤比冠軍深
        if mdd_tol is not None and np.isfinite(c.get("dev_mdd", np.nan)):
            risk_ok = g["d_mdd"].isna() | (g["d_mdd"] >= -float(mdd_tol))
        else:
            risk_ok = pd.Series(True, index=g.index)
        g["risk_ok"] = risk_ok
        if "pre_excess" in g and np.isfinite(c.get("pre_excess", np.nan)):
            pre_ok = g["pre_excess"].isna() | (g["pre_excess"] >= c["pre_excess"] - 0.05)
        else:
            pre_ok = pd.Series(True, index=g.index)
        g["qualified"] = (g.index != ck) & (g["d_excess"] >= min_gain) & (g["d_ir"] >= 0) & pre_ok & risk_ok & (g["n"] >= 3)
        # 報酬夠好但回撤太深而被擋下的候選（給報告與 App 顯示）
        blocked = g[(g.index != ck) & (g["d_excess"] >= min_gain) & (g["d_ir"] >= 0) & pre_ok & ~risk_ok & (g["n"] >= 3)]
        st.setdefault("risk_blocked", {})[h] = [{"key": k_, "params": blocked.loc[k_, "params"], "d_excess": float(blocked.loc[k_, "d_excess"]),
                                               "d_mdd": float(blocked.loc[k_, "d_mdd"])} for k_ in blocked.index]
        q = g[g["qualified"]].sort_values("d_excess", ascending=False)
        ld = st["leader"].get(h) or {}
        if len(q):
            lk = q.index[0]
            if ld.get("key") == lk:
                streak = int(ld.get("streak", 0)) + (0 if same_day else 1)
            else:
                streak = 1
            st["leader"][h] = {"key": lk, "params": q.iloc[0]["params"], "streak": streak, "d_excess": float(q.iloc[0]["d_excess"]),
                               "since": ld.get("since") if ld.get("key") == lk else today}
        else:
            st["leader"][h] = {}
        last = st["last_switch"].get(h)
        days_since = int(np.busday_count(pd.Timestamp(last).date(), pd.Timestamp(today).date())) if last else 10 ** 6
        ld = st["leader"].get(h) or {}
        if on and fwd_need>0 and ld and ld["streak"] >= need and days_since >= cool and not st["observe"].get(h):
            ob = st["observe"].get(h) or {}
            if ob.get("key") != ld["key"]:
                st["observe"][h] = {"key": ld["key"], "params": ld["params"], "since": today, "d_excess": ld["d_excess"],
                                    "fwd_diff": None, "fwd_days": 0}
                st["log"].append({"date": today, "h": h, "event": "observe", "from": champ, "to": ld["params"],
                                  "d_excess": ld["d_excess"], "text": "進入前瞻觀察：" + describe(ld["params"], champ)})
            st["leader"][h] = {}
        ob = st["observe"].get(h)
        if ob and "fwd_ret" in tt:
            fw = tt[tt["key"].isin([ob["key"], ck]) & tt["fwd_ret"].notna()]
            gk = fw.groupby("key").agg(fwd_ret=("fwd_ret", "mean"), fwd_days=("fwd_days", "max")) if len(fw) else None
            if gk is not None and ob["key"] in gk.index and ck in gk.index:
                ob["fwd_diff"] = float(gk.loc[ob["key"], "fwd_ret"] - gk.loc[ck, "fwd_ret"])
                ob["fwd_days"] = int(gk.loc[ob["key"], "fwd_days"])
                if on and fwd_need>0 and ob["fwd_days"] >= fwd_need:
                    if (ob["key"] in q.index and days_since >= cool and ob["fwd_diff"] > 0
                        and len(fw) == 10 and set(fw["phase"]) == set(range(5))
                        and not fw.duplicated(["key", "phase"]).any()
                        and fw["fwd_days"].nunique() == 1 and np.isfinite(fw["fwd_ret"]).all()
                        and np.isfinite(g.loc[[ob["key"],ck], "dev_mdd"]).all()
                        and (fw.pivot(index="phase",columns="key",values="fwd_ret")[ob["key"]] >
                             fw.pivot(index="phase",columns="key",values="fwd_ret")[ck]).sum() >= 4):
                        st["log"].append({"date": today, "h": h, "event": "promote", "from": champ, "to": ob["params"],
                                          "d_excess": ob["d_excess"], "text": f"前瞻 {ob['fwd_days']} 天領先 {ob['fwd_diff']:+.1%} → 換上："
                                          + describe(ob["params"], champ)})
                        st["champions"][h] = ob["params"]
                        st["last_switch"][h] = today
                    else:
                        st["log"].append({"date": today, "h": h, "event": "drop", "from": champ, "to": ob["params"],
                                          "d_excess": ob["d_excess"], "text": f"前瞻 {ob['fwd_days']} 天落後 {ob['fwd_diff']:+.1%} → 不換："
                                          + describe(ob["params"], champ)})
                    st["observe"].pop(h, None)
        table[h] = g.drop(columns=["params"]).assign(desc=[describe(p_, champ) for p_ in g["params"]]).reset_index()
    st["table"] = table
    st["enabled"] = on
    st["rule"] = {"min_gain": min_gain, "streak": need, "cooldown": cool, "max_mdd_worse": mdd_tol, "forward_days": fwd_need}
    st["updated"] = today
    return st


def log_picks(st: dict, res: dict, keep: int = 2500, now=None) -> dict:
    """前瞻紀錄：保存每天實際公布的名單（日期、期間、名單）；同一天多次執行以最後一次（完整資料）為準。
    v3.49.2（真實驗證報告發現）：
      * 名單日期比紀錄裡最新的日期還早（換股日倒退，例如 12-18 之後又跑出 12-15）→ 不寫入、不覆蓋，只記一筆事件；
        3.49.1 以前會把 12-15 當天公布過的名單換成事後重算的版本。
      * 台北 23:00 之後、資料已定版的那一次記為 sealed；之後同一天重跑不再覆蓋（與實績閉環的正式封存同一規則）。
    v3.51.0（RC17 P0-A）：還要早於下一次可以成交的截止（下一個交易日 08:30），否則只供回顧、之後也不會變成正式；開盤前已經有的預覽不會被事後的版本換掉。"""
    from . import sealtime as ST
    d = res["protocol"]["last_date"]
    hs = set(res["horizons"])
    old = list(st.get("picks_log", []))
    newest = max((x["date"] for x in old), default=None)
    ds = res.get("data_status") or {}
    q = ST.qualify(d, bool(ds.get("final")), now)
    now = q["at"]
    if newest and str(d) < str(newest):
        ev = list(st.get("signal_events", []))
        ev.append({"type": "regress", "run_signal_date": str(d), "newest_logged": str(newest), "at": now.isoformat(timespec="seconds")})
        st["signal_events"] = ev[-50:]
        st.setdefault("live_since", old[0]["date"] if old else d)
        return st
    sealed = {(x["date"], x["h"]) for x in old if x.get("sealed")}
    if q["state"] == "late":                                                                                # 已經可以成交了：開盤前寫過的留著，不拿事後的版本換掉
        sealed |= {(x["date"], x["h"]) for x in old if x["date"] == d and not x.get("late")}
    log = [x for x in old if not (x["date"] == d and x["h"] in hs and (x["date"], x["h"]) not in sealed)]   # 同一天重跑（初版→完整版）以最後一次為準
    for h, hb in res["horizons"].items():
        if (d, h) in sealed:
            continue
        ps = hb["latest"]["picks"]
        e = {"date": d, "h": h, "days": int(hb["days"]), "picks": [p["ticker"] for p in ps]}
        if ps and all(p.get("w") is not None for p in ps):
            e["w"] = [round(float(p["w"]), 9) for p in ps]      # v3.49.7：連資金比重一起封存
        if not ps:
            e["state"] = "空手"                                  # 有跑、沒有合格標的＝合法空手；和「沒有產生」「來源故障」分開
        if q["ok"]:
            e |= ST.stamp(e, q, res.get("meta"))
        elif q["state"] == "late":
            e |= {"late": q["why"], "at": q["at"].isoformat(timespec="seconds")}
        log.append(e)
    st["picks_log"] = log[-keep * 3:]
    st.setdefault("live_since", log[0]["date"] if log else d)
    return st


def pool_state(prev: dict | None, res: dict) -> dict:
    """v2.4 每個期間目前使用的母池與起始日（research.run_all 依此決定是否沿用）。"""
    out = dict(prev or {})
    d = res["protocol"]["last_date"]
    for h, hb in res["horizons"].items():
        cp = hb["chosen_pool"]
        old = out.get(h) or {}
        same = old.get("rule") == cp["rule"] and int(old.get("size", -1)) == int(cp["size"])
        out[h] = {"rule": cp["rule"], "size": int(cp["size"]), "since": old.get("since", d) if same else d}
    return out
