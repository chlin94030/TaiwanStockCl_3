"""把真實歷史實驗的輸出整理成 App 讀的一個檔（kosto/data/real358.json）和幾張彙整表（docs/v3580/）。只有彙整後的數字，沒有原始行情。

    python verification/real_pack.py <實驗資料夾>      要先跑完 real_lab.py 的 lines、mix、round、unseen 與 real_questions.py"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D, ZH = ROOT / "docs" / "v3580", {"short": "短線", "mid": "中線", "long": "長線"}
PICK = [("lines", "B0R", "現行模型", ""), ("lines", "B0R.C2", "現行，同產業最多 2 檔", ""), ("lines", "FIX.R23M", "R23-M 營收＋品質", "12 檔分散，這一版新登錄"), ("lines", "FIX.R22S", "R22-S 便宜有成長", ""), ("lines", "FIX.R22SM", "R22-SM 追強勢", ""),
        ("lines", "FIX.R22M", "R22-M 營收＋新高", ""), ("lines", "FIX.R22L", "R22-L 營收＋趨勢", ""), ("lines", "FIX.R22LP", "R22-LP 等拉回", ""), ("lines", "CORE", "十因子核心", ""), ("lines", "FIX.DEV", "R20-DEV 開發期重選", ""), ("lines", "FIX.EW9", "九主題等權", ""), ("lines", "SPEC.ORTHO", "多週期規格", ""),
        ("round", "中・品質四項　12 檔散", "X-M 趨勢較重", "超過因子上限，不登錄"), ("round", "長・便宜　12 檔散", "X-L 趨勢較重", "超過因子上限，不登錄")]
UN = {"R20-CORE": "十因子核心", "R20-DEV": "R20-DEV 開發期重選", "R20-NINE": "九主題等權", "R22-S": "R22-S 便宜有成長", "R22-SM": "R22-SM 追強勢", "R22-M": "R22-M 營收＋新高", "R22-L": "R22-L 營收＋趨勢", "R22-LP": "R22-LP 等拉回", "R23-M": "R23-M 營收＋品質", "X-M": "X-M 趨勢較重", "X-L": "X-L 趨勢較重", "B0R": "現行模型"}


def design(T: dict) -> dict:
    out = {}
    for h in ZH:
        b = T["lines"][(T["lines"]["期間"] == h) & (T["lines"]["線"] == "0050")].iloc[0]
        rs = []
        for f, k, nm, tag in PICK:
            x = T[f][(T[f]["期間"] == h) & (T[f]["線"] == k)]
            if len(x):
                x = x.iloc[0]
                rs.append({"name": nm, "tag": tag, "v": round(100 * x["對0050每年"], 1), "lo": round(100 * x["對0050下"], 1), "hi": round(100 * x["對0050上"], 1), "cagr": round(100 * x["年化"], 1), "mdd": round(100 * x["最大回撤"], 0), "cost": round(100 * x["成本每年"], 1), "on": k == "B0R"})
        rs.sort(key=lambda r: -r["v"])
        sure = [r for r in rs if r["lo"] > 0]
        ti = {"short": "短線：賺得多的範圍都跨過 0，每年成本 12～32 點", "mid": "中線：加品質、選 12 檔，報酬差不多，跌得淺", "long": "長線：營收＋趨勢兩段歷史都贏，跌得比 0050 淺"}[h]
        out[h] = {"title": ti, "unit": "點／年", "rows": rs, "note": f"2021-01～2026-12，五個起點平均，扣掉全部成本。同期 0050 年化 {100 * b['年化']:.1f}%、最深跌 {100 * b['最大回撤']:.0f}%。這段歷史看過很多次，只能提候選。" + ("" if sure else "沒有一條的範圍整段大於 0。")}
    return {"h": out}


def unseen(t: pd.DataFrame) -> dict:
    out = {}
    for h in ZH:
        rs = []
        for _, x in t[t["期間"] == h].iterrows():
            if x["線"] not in UN:
                continue
            rs.append({"name": UN[x["線"]], "tag": "通過" if x["通過"] else "2017-07 起" if x["線"] == "B0R" else "", "v": round(100 * x["每份超額"], 2), "lo": round(100 * x["下"], 2), "hi": round(100 * x["上"], 2), "cagr": round(100 * x["年化"], 1), "mdd": round(100 * x["最大回撤"], 0), "on": x["線"] == "B0R"})
        rs.sort(key=lambda r: -r["v"])
        ti = {"short": "短線：六條全部輸，選股有用但不夠付成本", "mid": "中線：多半是正的，但沒有一條站得住", "long": "長線：七條都正，R20-DEV 是唯一通過的"}[h]
        out[h] = {"title": ti, "unit": "%（每份名單）", "d": 2, "rows": rs, "note": "2016-01～2018-12，從來沒有用來挑因子；名單先凍結、提交，再打開一次。同期 0050 年化 12.3%、最深跌 16%。通過要同時滿足五個條件，25 組一起校正；通過也不升級。"}
    return {"h": out}


def asks(T: dict) -> list[dict]:
    """design_*.csv 有的直接讀；其餘（跌日、進場、航運、費半）來自 verification/real_questions.py 的輸出。"""
    L = T["lines"]
    g = lambda h, k, c="對0050每年": round(100 * float(L[(L["期間"] == h) & (L["線"] == k)].iloc[0][c]), 1)      # noqa: E731
    sm = g("short", "FIX.R22SM")
    return [
        {"q": "短線要不要追漲勢？", "a": f"不要：追強勢每年輸 {abs(sm):.0f} 點", "unit": " 點", "d": 0, "bars": [["追強勢（R22-SM）", sm], ["便宜有成長（R22-S）", g("short", "FIX.R22S")], ["現行模型", g("short", "B0R")]], "note": "比 0050，每年。短線每年成本 14～32 點，是輸的主因；2016–18 也一樣輸。"},
        {"q": "強勢股比較不受大盤影響？", "a": "沒有：和同樣會動的股票跌得一樣多", "unit": "%", "d": 2, "bars": [["0050", -2.03], ["前 60 日最強兩成", -1.74], ["同樣 β 的股票", -1.68]], "note": "0050 跌超過 1% 的日子。強勢股少跌，是因為 β 比較低；之後 20 天每份少 0.2%。資安股也一樣，扣掉 β 以後接近 0。"},
        {"q": "長線該等突破或回測？", "a": "不用等：等到的比直接買少賺", "unit": "%", "d": 1, "bars": [["直接買", 3.6], ["等突破", 0.5], ["等回測", -1.2], ["同樣延後幾天", -0.3]], "note": "長線名單 60 天比 0050。等回測少 4.8%[2.6, 7.3]，還輸給什麼都不看、只是晚幾天買。"},
        {"q": "航運為什麼一直進名單？", "a": "2021 年大賺，其他年都輸", "unit": "%", "d": 1, "bars": [["短線，航運減其他", 1.5], ["中線，航運減其他", 6.9]], "note": "同一天名單裡相減；範圍 −1.0～4.1、−4～18，都跨過 0。六年平均只占 6%，現在占一半以上是極端值。"},
        {"q": "台股不看營收和 EPS？", "a": "看營收，不太看 EPS", "unit": " 點", "d": 1, "bars": [["拿掉營收（中線）", g("mid", "－營收", "對現行每年")], ["加重營收變化", g("mid", "＋營收變化", "對現行每年")], ["加重獲利品質", g("mid", "＋獲利品質", "對現行每年")], ["加重 EPS", g("mid", "＋EPS", "對現行每年")]], "note": "現行模型改 20% 權重以後，每年比原本多或少。公布後的 EPS 已經反映在股價；營收的驚喜還沒有。"},
        {"q": "買進日：開盤買還是收盤買？", "a": "費半大漲隔天，收盤買比較便宜", "unit": "%", "d": 2, "bars": [["2021–26，費半漲 2% 以上", -0.75], ["2016–18，費半漲 2% 以上", -0.79], ["2016–18，平常日", -0.37]], "note": "名單裡的電子股，進場那天開盤到收盤。沒看過的段只有 27 天，方向一樣；先用前瞻記錄，還沒改下單規則。"},
        {"q": "費半大漲，隔天追電子股？", "a": "開盤就反映完，追進去會虧", "unit": "%", "d": 2, "bars": [["隔天跳空", 1.68], ["開盤到收盤", -0.55]], "note": "費半前晚漲超過 2% 的 349 天，成交最大的 60 檔半導體。相關：跳空 0.75，開盤到收盤 −0.14。"}]


def year_grid(y: pd.DataFrame) -> dict:
    """畫面用：每個期間留 0050、現行模型、分工線三列，逐年報酬（%）。"""
    keep = {"短線": ("現行模型", "R22-S 便宜有成長"), "中線": ("現行模型", "R23-M 營收＋品質"), "長線": ("現行模型", "R22-L 營收＋趨勢")}
    yr = [c for c in y.columns if c.isdigit()]
    out = {}
    for h, zh in ZH.items():
        t = y[y["期間"] == zh].set_index("線")
        out[h] = {"years": yr, "rows": [{"name": k, "v": [round(100 * float(t.at[k, c])) for c in yr], "cagr": round(100 * float(t.at[k, "年化"])), "mdd": round(100 * float(t.at[k, "最大回撤"]))} for k in ("0050", *keep[zh])]}
    return out


def years(root: Path) -> pd.DataFrame:
    """逐年：每條線五個起點（含擾動）平均的年報酬，和 0050；另外算 0050 加研究線各半（每季調回）。"""
    P = {f: [pickle.load(open(root / f"{f}_b{k}.pkl", "rb")) for k in range(5)] for f in ("lines", "round", "r15")}
    rows = []
    for h in ZH:
        S: dict = {"0050": [pd.Series(p["h"][h]["bench"], index=pd.DatetimeIndex(p["h"][h]["days"])) for p in P["lines"]]}
        for f, k, nm, _ in PICK:
            if k in P[f][0]["h"][h]["lines"]:
                S[nm] = [pd.Series(v.astype(float), index=pd.DatetimeIndex(p["h"][h]["days"])) for p in P[f] for v in p["h"][h]["lines"][k]["nav"]]       # 五個起點 × 擾動，和設計段那張表同一批
        half = {}
        for nm, xs in S.items():
            if nm == "0050":
                continue
            o = []
            for x, b in zip(xs, np.repeat(np.arange(5), len(xs) // 5)):
                b = S["0050"][b]
                b = b.reindex(x.index).ffill()
                rx, rb = x.pct_change().fillna(0).to_numpy(), b.pct_change().fillna(0).to_numpy()
                v, a, c = np.ones(len(x)), .5, .5
                q = x.index.to_period("Q")
                for t in range(1, len(x)):
                    a, c = a * (1 + rx[t]), c * (1 + rb[t])
                    v[t] = a + c
                    if q[t] != q[t - 1]:
                        a = c = v[t] / 2
                o.append(pd.Series(v, index=x.index))
            half[f"{nm}＋0050 各半"] = o
        for nm, xs in {**S, **half}.items():
            y = pd.concat([x.resample("YE").last().pct_change().where(lambda z: z.notna(), x.resample("YE").last() / x.iloc[0] - 1) for x in xs], axis=1).mean(axis=1)
            rows.append({"期間": ZH[h], "線": nm, **{str(t.year): round(float(v), 4) for t, v in y.items()}, "年化": round(float(np.mean([(x.iloc[-1] / x.iloc[0]) ** (245 / len(x)) - 1 for x in xs])), 4), "最大回撤": round(float(np.mean([(1 - x / x.cummax()).max() for x in xs])), 4),
                         "最差一年": round(float(y.min()), 4), "贏 0050 的年數": None})
        b = next(r for r in rows if r["期間"] == ZH[h] and r["線"] == "0050")
        for r in rows:
            if r["期間"] == ZH[h]:
                r["贏 0050 的年數"] = sum(r[k] > b[k] for k in r if k.isdigit())
    return pd.DataFrame(rows)


def main(root: Path) -> None:
    T = {f: pd.read_csv(D / f"design_{f}.csv", encoding="utf-8-sig") for f in ("lines", "mix", "round", "r15")}
    u = pd.read_csv(D / "unseen_2016_2018.csv", encoding="utf-8-sig")
    n = sum(len(t[~t["線"].isin(["0050", "FIX.R23M"])]) for t in T.values())        # R23-M 就是候選「中・趨勢合計 15%　12 檔散」把權重取整數，登錄後重跑一次，不重複算
    y = years(root)
    y.to_csv(D / "by_year.csv", index=False, encoding="utf-8-sig")
    R = {"spec": "REAL-358", "head": {"title": "真實歷史重跑過了：沒有一條可以取代現行模型", "sub": "官方逐日資料、含下市股票、扣掉全部成本；不是實績。",
                                      "facts": [[f"{n} 組", "線 × 期間，全部公開"], ["5 個起點", "每天都當過第一天"], ["737 天", "沒看過的 2016–2018，名單凍結後才打開"], [f"{int(u['通過'].sum())}／{len(u)}", "沒看過的段通過"]]},
         "design": design(T), "unseen": unseen(u), "years": year_grid(y), "asks": asks(T)}
    (ROOT / "kosto" / "data" / "real358.json").write_text(json.dumps(R, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 120)
    print(y.to_string())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
