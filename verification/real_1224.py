#!/usr/bin/env python3
"""v3.52.0：用使用者 2026-12-24 匯出的驗效報告重算上線以來的成績（docs/v3520/real/，原檔照抄，沒有改任何一格）。
    python verification/real_1224.py
不讀 App 的程式，只用逐席的報酬、權重與兩個成本假設重算，看 App 寫的數字對不對；再把「輸在哪裡」拆成選股前後與成本。
名單互相重疊，份數不能當獨立樣本；這裡只描述已經發生的事，不拿來改權重。"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "docs" / "v3520" / "real"
COST, ETF = .00671, .00371                                             # 個股與 0050 的來回成本（專案假設）
ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def main() -> int:
    L, S = pd.read_csv(D / "lists_1224.csv", encoding="utf-8-sig"), pd.read_csv(D / "seats_1224.csv", encoding="utf-8-sig", dtype={"ticker": str})
    out, bad = [], 0

    def put(h, k, v, unit="個百分點", app=None, tol=1e-6):
        nonlocal bad
        ok = app is None or abs(v - app) <= tol
        bad += not ok
        out.append({"期間": ZH.get(h, h), "項目": k, "重算": round(float(v), 4), "App 寫的": "" if app is None else round(float(app), 4), "單位": unit, "一致": "" if app is None else "是" if ok else "否"})
    ok = L[L["comparable"].astype(bool)]
    # 1. 逐席 → 名單：每一份的費後超額都從席次重算一次（沒買到的席位放現金、不收成本）
    e = []
    for r in ok.itertuples():
        q = S[(S["date"] == r.date) & (S["h"] == r.h)]
        w, xs = q["weight"].to_numpy(float), np.where(q["state"] == "未成交", -(q["bench"] - ETF), q["ret"] - COST - (q["bench"] - ETF)).astype(float)
        e.append({"date": r.date, "h": r.h, "x": float((w * xs).sum() / w.sum()), "gross": float((w * np.where(q["state"] == "未成交", -q["bench"], q["ret"] - q["bench"])).sum() / w.sum()), "app": r.excess_net_net, "eq": float(xs.mean()), "app_eq": r.xnn_eq})
    e = pd.DataFrame(e)
    put("", f"逐份費後超額：{len(e)} 份裡最大的差", 1e4 * float((e["x"] - e["app"]).abs().max()), "基點", 0.0, .5)
    for h in ("short", "mid"):
        x = e[e["h"] == h].sort_values("date").reset_index(drop=True)
        v = 100 * x["x"].to_numpy()
        put(h, f"到期 {len(x)} 份，扣成本贏 0050 平均", v.mean(), app=100 * float(ok[ok["h"] == h]["excess_net_net"].mean()), tol=.01)
        put(h, "同上，席位一樣重", 100 * float(x["eq"].mean()), app=100 * float(ok[ok["h"] == h]["xnn_eq"].mean()), tol=.01)
        put(h, "扣成本以前", 100 * float(x["gross"].mean()))
        put(h, "成本吃掉", 100 * float((x["x"] - x["gross"]).mean()))
        put(h, "贏 0050 的份數", 100 * float((x["x"] > 0).mean()), "%")
        loo = (v.sum() - v) / (len(v) - 1)
        put(h, "每次拿掉一份：最低", loo.min())
        put(h, "每次拿掉一份：最高", loo.max())
        # 不重疊：下一份的名單日要等上一份真的全部賣掉（延賣就往後推），和 App 同一條規則
        out_day = {d: max(g["exit"].dropna().astype(str)) for d, g in S[(S["h"] == h) & S["date"].isin(x["date"])].groupby("date")}
        sm = pd.read_csv(D / "summary_1224.csv", encoding="utf-8-sig").set_index("期間").loc[h]
        for k in range(min(6, len(v)) if h == "short" else 1):
            pick, free = [], ""
            for i in range(k, len(v)):
                if str(x["date"][i]) >= free:
                    pick.append(i)
                    free = out_day[x["date"][i]]
            put(h, f"不重疊，從第 {k + 1} 份開始（{len(pick)} 份）", v[pick].mean(), app=100 * float(sm["不重疊費後超額（兩邊都扣成本）"]) if k == 0 else None, tol=.01)
        a, b = v[: len(v) // 2], v[len(v) // 2:]
        put(h, f"前半 {len(a)} 份", a.mean())
        put(h, f"後半 {len(b)} 份", b.mean())
        q = S[(S["h"] == h) & S["date"].isin(x["date"])]
        put(h, "最占資金的三檔合計", 100 * float((q.groupby("ticker")["weight"].sum() / q["date"].nunique()).nlargest(3).sum()), "%")
    # 2. 延賣：這一席的 0050 走到它真正賣掉那天；如果像 3.50.0 停在預定日，會差多少
    late = S[S["exit"].notna() & (S["exit"].astype(str) != S["plan"].astype(str))]
    for r in late.itertuples():
        same = S[(S["date"] == r.date) & (S["h"] == r.h) & (S["exit"].astype(str) == str(r.plan))]
        put(r.h, f"延賣：{r.date} 名單的 {r.ticker}，預定 {r.plan}、賣掉 {r.exit}；0050 停在預定日會把這一席的超額改變", 100 * float(r.bench - same["bench"].iloc[0]))
    # 3. 沒買到：資金留現金，跌的時候看起來像贏 0050，不是選股
    miss = S[S["state"] == "未成交"]
    put("", "沒買到的席位", len(miss), f"席（共 {len(S)} 席；{miss['date'].nunique()} 個名單日）")
    for h in ("short", "mid"):
        z = []
        for r in ok[ok["h"] == h].itertuples():
            q = S[(S["date"] == r.date) & (S["h"] == h)]
            u = q[q["state"] == "未成交"]
            z.append(-float((u["weight"] * (u["bench"] - ETF)).sum() / q["weight"].sum()))
        put(h, "其中沒買到、放現金帶來的部分", 100 * float(np.mean(z)))
    t = pd.DataFrame(out)
    t.to_csv(D / "review_1224.csv", index=False, encoding="utf-8-sig")
    print(t.to_string(index=False))
    print(f"和 App 對帳 {int((t['一致'] != '').sum())} 項，{int((t['一致'] == '是').sum())} 項一致")
    return int(bad > 0)


if __name__ == "__main__":
    sys.exit(main())
