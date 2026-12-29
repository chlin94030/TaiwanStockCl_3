#!/usr/bin/env python3
"""v3.53.0：RC18 要求對清的真實數字，全部由使用者 2026-12-24 匯出的驗效報告重算（docs/v3520/real、docs/v3530/real 的原檔沒有改任何一格）。
    python verification/real_rc18.py
產出 docs/v3530/real/：
  seat_recon.csv     816、392、336 三個席數各是什麼範圍；20 席沒買到、4 席延賣各在哪一份名單
  calendar.csv       34 個名單日、39 個帳戶日、43 個影子觀察日逐日對照
  benchmarks.csv     三個「同期 0050」為什麼不一樣（未四捨五入的數字相減）
  event_1123.csv     11/23 那一份六檔買不到：保留、整份剔除、假設買到
  friction.csv       每份名單再多 5、10、20 基點的摩擦
  weight_bridge.csv  12/24 正式權重逐層拆開；shadow_registry.csv 全部影子線
不碰模型、不改任何歷史。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
R0, OUT = ROOT / "docs" / "v3520" / "real", ROOT / "docs" / "v3530" / "real"
COST, ETF = .00671, .00371
ZH = {"short": "短線", "mid": "中線", "long": "長線"}
WHY = {"2026-12-21": "換股日倒退：那次算出來的名單日是 12/15，比已公布的 12/18 早，沒有寫入（schedule_1224.csv 有兩筆 regress 事件）", "2026-12-23": "不是換股日（上一次是 12/22，每 5 個交易日一次）", "2026-12-24": "不是換股日（上一次是 12/22，每 5 個交易日一次）"}


def main() -> int:
    from kosto import weightbridge as W
    from kosto.config import load_config
    from kosto.gatekeeper import review
    from kosto.loop import load_registry, trading_days
    rd = lambda p, **k: pd.read_csv(p, encoding="utf-8-sig", **k)                                          # noqa: E731
    L, S = rd(R0 / "lists_1224.csv"), rd(R0 / "seats_1224.csv", dtype={"ticker": str})
    V, X = rd(OUT / "live_1224.csv"), rd(OUT / "shadow_1224.csv")
    bad = []

    def save(nm, rows):
        t = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        t.to_csv(OUT / nm, index=False, encoding="utf-8-sig")
        return t
    # 1. 席數
    m = S["matured"].astype(bool)
    n = lambda q: int(len(q))                                                                              # noqa: E731
    rows = [{"範圍": "全部名單 × 8 席", "短線": n(S[S.h == "short"]), "中線": n(S[S.h == "mid"]), "長線": n(S[S.h == "long"]), "合計": n(S), "說明": "34 個名單日 × 3 個期間 × 8 席＝816"},
            {"範圍": "已到期名單的席位", "短線": n(S[m & (S.h == "short")]), "中線": n(S[m & (S.h == "mid")]), "長線": n(S[m & (S.h == "long")]), "合計": n(S[m]), "說明": "49 份到期名單 × 8 席＝392（短線 31 份、中線 18 份）"},
            {"範圍": "上一版文件寫的 336 席", "短線": 224, "中線": 112, "長線": 0, "合計": 336, "說明": "2026-12-15 那份報告：短線 28 份、中線 14 份到期，42 × 8＝336；和 392 差的 56 席＝之後新到期的 7 份 × 8"}]
    for st in ("未成交", "等待賣出"):
        for lab, q in (("已到期名單", m), ("還沒到期的名單", ~m)):
            z = S[q & (S.state == st)]
            rows.append({"範圍": f"{st}：{lab}", "短線": n(z[z.h == "short"]), "中線": n(z[z.h == "mid"]), "長線": n(z[z.h == "long"]), "合計": n(z), "說明": "、".join(f"{d}（{ZH[h]}）{len(g)} 席" for (d, h), g in z.groupby(["date", "h"]))})
    dl = L[L["delayed"] > 0]
    rows.append({"範圍": "延後賣出（已結清）", "短線": int(dl[dl.h == "short"]["delayed"].sum()), "中線": int(dl[dl.h == "mid"]["delayed"].sum()), "長線": int(dl[dl.h == "long"]["delayed"].sum()), "合計": int(dl["delayed"].sum()), "說明": "、".join(f"{r.date}（{ZH[r.h]}）{int(r.delayed)} 席" for r in dl.itertuples())})
    t = save("seat_recon.csv", rows)
    bad += [] if (t["合計"].iloc[0], t["合計"].iloc[1]) == (816, 392) else ["席數對不上"]
    # 2. 日曆
    have = {h: set(L[L.h == h]["date"].astype(str)) for h in ZH}
    v = V.set_index("期間")
    a0, a1, s0, s1 = v["nav_start"].iloc[0], v["nav_end"].iloc[0], X["first"].min(), X["last"].max()
    d0 = min(min(have["mid"]), s0)
    cal = []
    prev = pd.Timestamp("2026-12-24")
    for d in trading_days(d0, prev):
        ls = [ZH[h] for h in ZH if d in have[h]]
        mt = L[(L["date"].astype(str) == d)]
        cal.append({"交易日": d, "有名單": "、".join(ls), "帳戶計入": a0 <= d <= a1, "影子線計入": s0 <= d <= s1, "這天的名單後來到期": int(mt["matured"].astype(bool).sum()), "沒買到席數": int(mt["unfilled"].sum()),
                    "說明": "" if ls else "還沒開始存名單" if d < min(have["mid"]) else WHY.get(d, "沒有名單紀錄，當時也沒有記原因；只能查那幾天的 Actions 紀錄，不回補")})
    c = save("calendar.csv", cal)
    cnt = {"名單日": int((c["有名單"] != "").sum()), "帳戶日": int(c["帳戶計入"].sum()), "影子日": int(c["影子線計入"].sum())}
    bad += [] if cnt == {"名單日": 34, "帳戶日": 39, "影子日": 43} else [f"日曆對不上 {cnt}"]
    # 3. 三個 0050
    rows = []
    for zh, r in v.iterrows():
        rows.append({"期間": zh, "起": r["nav_start"], "迄": r["nav_end"], "帳戶日數": int(r["nav_days"]), "帳戶費後": r["nav_ret_net"], "配對0050費後": r["nav_bench_net"], "差（未四捨五入）": r["nav_ret_net"] - r["nav_bench_net"], "App 寫的差": r["nav_excess_net"], "同起訖一次買進0050的最大回撤": r["nav_b_mdd"], "已到期名單": int(r["matured"]), "名單同窗0050平均": r["m_bench"], "名單費後差平均": r["m_net"]})
        bad += [] if abs(rows[-1]["差（未四捨五入）"] - r["nav_excess_net"]) < 1e-9 else [f"{zh} 帳戶差"]
    save("benchmarks.csv", rows)
    # 4. 11/23 事件
    k = L["comparable"].astype(bool)
    rows = []
    for h in ("short", "mid"):
        g = L[k & (L.h == h)]
        ev = g[g["date"].astype(str) == "2026-11-23"]
        q = S[(S.h == h) & (S["date"].astype(str) == "2026-11-23")]
        rows.append({"期間": ZH[h], "到期份數": n(g), "11/23 沒買到": int((q.state == "未成交").sum()), "11/23 那一份的費後差": float(ev["excess_net_net"].iloc[0]) if len(ev) else None, "保留真實沒買到（現在的算法）": float(g["excess_net_net"].mean()), "整份剔除": float(g[g["date"].astype(str) != "2026-11-23"]["excess_net_net"].mean()),
                     "可證實的部分成交": "沒有：公開資料沒有逐筆成交序，不能證明漲停時排得到", "假設漲停價買到": "這份報告沒有逐日股價，要等 3.53.0 的 unfilled.csv 用資料包算"})
    save("event_1123.csv", rows)
    # 5. 摩擦
    save("friction.csv", [{"期間": ZH[h], "現在": float(L[k & (L.h == h)]["excess_net_net"].mean()), **{f"再多 {b} 基點": float(L[k & (L.h == h)]["excess_net_net"].mean()) - b / 1e4 for b in (5, 10, 20)}} for h in ("short", "mid")])
    # 6. 權重橋
    cfg = load_config()
    H = rd(R0 / "factor_health_1224.csv")
    out = []
    for zh, h in (("短線", "short"), ("中線", "mid"), ("長線", "long")):
        x = H[H["期間"] == zh]
        f = dict(zip(x.factor, x.weight))
        if not any(abs(z) > 0 for z in f.values()):
            continue
        if h == "short":
            continue                                                       # 健康表的短線是 5 日標籤，不是正式短線（正式短線沿用中線係數）；這就是 weightbridge.read 要拒收的那一種
        t = W.bridge(cfg, h, f, list(x.factor), dict(zip(x.factor, x.prior_dir)))
        bad += W.check(cfg, h, t)
        out.append(t.assign(**{**W.meta({"protocol": {"last_date": "2026-12-24"}}, h, cfg), **{a: round(b, 4) for a, b in W.concentration(f).items()}}))
    save("weight_bridge.csv", pd.concat(out, ignore_index=True))
    # 7. 全部影子線
    g = {}
    for x in review(load_registry()):
        if x["state"] != "note":
            g.setdefault(x["id"], x)
    save("shadow_registry.csv", X.assign(鍵=[f"{r.key}｜{r.h}｜{r.first}" for r in X.itertuples()], 登錄狀態=[(g.get(r.key) or {}).get("state", "登錄表沒有") for r in X.itertuples()], 可升級=[bool((g.get(r.key) or {}).get("promotable")) for r in X.itertuples()],
                                     比0050=X["ret_var"] - X["ret_0050"], 證據="回看：每天用當時資料重算，沒有逐日封存；不能當放行依據").drop(columns=["why"]))
    print("真實資料 8 組對帳：" + ("全部一致" if not bad else "；".join(bad)) + f"｜{cnt}｜影子線 {len(X)} 列、{X['key'].nunique()} 條")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
