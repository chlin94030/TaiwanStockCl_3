"""3.55.0 每條登錄線的權重與真實單因子證據 → docs/v3550/real/各線權重與證據.csv。
權重直接讀程式（不是抄表）；IC 來自使用者 2026-12-24 的真實單因子資料（開發期＝2025-12-24 以前，另外 12 個月拿來驗），由 verification/real_rc20.py 產生。
會重估的線（OPEN、FREE、MS）沒有固定權重：每 13 個換股日用已結清的報酬重算，真實資料上的權重在部署後的 rc20_evidence.zip。"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R))
ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def main() -> int:
    from kosto import rc20_daily as D
    old = pd.read_csv(R / "docs/v3540/real/rc20_weights.csv", encoding="utf-8-sig")
    ic = old.drop_duplicates(["期間", "因子"]).set_index(["期間", "因子"])[["名稱", "主題", "開發期 IC", "最後 12 個月 IC", "近一年窗口 IC"]]
    from kosto.signals20 import SPEC, THEME_ZH
    cat = pd.read_csv(R / "docs/v3550/factors/catalog.csv", encoding="utf-8-sig").set_index("id")["名稱"].to_dict()
    who = lambda k: (SPEC[k][1], THEME_ZH[SPEC[k][0]]) if k in SPEC else (cat.get(k, k), {"n_surp_calm": "消息與事件", "v_ep_ind": "基本面與估值"}.get(k, ""))
    rows = []
    for line, v in D.LINES.items():
        fx = D.fixed_weights(line)
        for h in v[1]:
            if fx:
                w = fx[h]
            else:
                rows.append({"期間": ZH[h], "代號": line, "名稱": v[2], "因子": "（規則寫死，權重每季重估）", "證據": "部署後 rc20_evidence.zip" if line not in ("R21-B0R", "R21-DN") else "同現行模型，見 B0（現行）"})
                continue
            for k, x in sorted(w.items(), key=lambda z: -abs(z[1])):
                e = ic.loc[(ZH[h], k)] if (ZH[h], k) in ic.index else None
                real = e is not None and pd.notna(e["開發期 IC"])
                nm = who(k)[0] if e is None or e["名稱"] == k else e["名稱"]
                rows.append({"期間": ZH[h], "代號": line, "名稱": v[2], "因子": k, "因子名稱": nm, "主題": e["主題"] if e is not None else who(k)[1], "權重 %": round(100 * x, 2),
                             "開發期 IC": e["開發期 IC"] if e is not None else None, "最後 12 個月 IC": e["最後 12 個月 IC"] if e is not None else None, "近一年窗口 IC": e["近一年窗口 IC"] if e is not None else None,
                             "證據": "使用者 2026-12-24 真實單因子資料" if real else "沒有真實單因子資料，等部署後盲走"})
    b = old[old["權重"] == "B0（現行）"]
    rows += [{"期間": r["期間"], "代號": "B0", "名稱": "現行模型（主模型，不動）", "因子": r["因子"], "因子名稱": r["名稱"], "主題": r["主題"], "權重 %": round(100 * r["比例"], 2), "開發期 IC": r["開發期 IC"], "最後 12 個月 IC": r["最後 12 個月 IC"],
              "近一年窗口 IC": r["近一年窗口 IC"], "證據": "使用者 2026-12-24 真實單因子資料"} for _, r in b.iterrows()]
    d = pd.DataFrame(rows)
    out = R / "docs/v3550/real/各線權重與證據.csv"
    d.to_csv(out, index=False, encoding="utf-8-sig")
    g = d.dropna(subset=["權重 %"]).copy()
    g["有真實 IC"] = g["開發期 IC"].notna()
    chk = g.groupby(["代號", "期間"]).apply(lambda x: pd.Series({"權重絕對值合計": x["權重 %"].abs().sum(), "有真實單因子資料的比例": x.loc[x["有真實 IC"], "權重 %"].abs().sum() / x["權重 %"].abs().sum()}), include_groups=False)
    print(chk.round(3).to_string())
    return int(not (chk["權重絕對值合計"].between(99, 101)).all())


if __name__ == "__main__":
    raise SystemExit(main())
