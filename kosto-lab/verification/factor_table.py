#!/usr/bin/env python3
"""完整因子總表 → docs/v3500/factors/（catalog.csv、FACTORS.md）。
    python verification/factor_table.py [validation_report.xlsx]
有給驗證報告就先把「因子健康」存成 docs/v3500/real/factor_health.csv（只有各因子的彙總 IC 與權重，沒有個人資料），之後都從這個檔讀。3.49.9 以前匯出的報告會被擋下（近一年欄位貼錯列）。"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto import catalog as C  # noqa: E402
from kosto import kostolany  # noqa: E402,F401
from kosto.factors import REGISTRY  # noqa: E402

HEALTH = ROOT / "docs" / "v3500" / "real" / "factor_health.csv"      # v3.50.0：近一年、一季前已對回正確的因子（verification/realign_health.py）；原始檔在 docs/v3498/real/
OUT = ROOT / "docs" / "v3500" / "factors"
R5 = ROOT / "kosto" / "data" / "us_round5.json"
SAME = {"t_rs120": "RS120", "t_mom120x20": "MOM120x20", "t_high252": "HIGH252", "t_lowidio": "LOWIDIO"}      # 台股因子 → 美股同定義的因子
HZ = {"短線": "short", "中線": "mid", "長線": "long"}


def main(book=None):
    if book:
        d = pd.read_excel(book, sheet_name="因子健康")
        d["h"] = d["期間"].map(HZ)
        bad = [h for h, g in d.groupby("h") if not g["ic_1y"].rank().corr(g["ic_holdout"].rank()) >= .5]
        if bad:                                                             # 留出期包含近一年，正常報告的相關是 0.7 以上；3.49.9 以前匯出的只有 0 上下
            raise SystemExit(f"近一年 IC 和留出期對不起來（{'、'.join(bad)}）：這是 3.49.9 以前匯出的報告，欄位貼錯列。先用 verification/realign_health.py 還原，不要直接匯入")
        d[["h", "factor", "coverage", "ic_all", "icir_all", "t_all", "ic_dev", "t_dev", "ic_holdout", "ic_1y", "t_1y", "ic_prev", "weight"]].round(5).to_csv(HEALTH, index=False, encoding="utf-8-sig")
    f = pd.read_csv(HEALTH, encoding="utf-8-sig")
    cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
    by = {h: g.set_index("factor") for h, g in f.groupby("h")}
    # 報告的權重欄只有「精簡層＋15% 疊加」（3.49.1 以前的 App），而且短線那一欄用的是 5 日標籤的另一個模型；正式短線是 label_horizon: mid、同一個母池 → 精簡層和中線相同（v3.20 S1 已驗證）
    src = {h: (cfg["horizons"][h]["model"].get("label_horizon") or h) for h in by}
    W = {h: C.effective_weights(by[src[h]]["weight"].to_dict(), h, cfg) for h in by}
    H = {h: g.to_dict("index") for h, g in by.items()}
    mid = H["mid"]
    rows = C.rows(W)
    for r in rows:
        k = r["id"]
        if k in REGISTRY:
            s = mid.get(k)
            g, why = C.grade(k, s, REGISTRY[k].direction)
            r.update({"方向": {1: "+", 0: "資料定"}[REGISTRY[k].direction], **{f"權重_{z}": round(W[h].get(k, 0.0), 4) for z, h in HZ.items()}, "IC_全期": (s or {}).get("ic_all"), "t_全期": (s or {}).get("t_all"), "IC_開發期": (s or {}).get("ic_dev"), "t_開發期": (s or {}).get("t_dev"),
                      "IC_歷史留出": (s or {}).get("ic_holdout"), "IC_近一年": (s or {}).get("ic_1y"), "證據分": g, "扣分原因": why, "證據分二版": C.grade2(k, s, REGISTRY[k].direction)[0], "二版待證": C.grade2(k, s, REGISTRY[k].direction)[1], **{f"證據分_{z}": C.grade(k, H[h].get(k), REGISTRY[k].direction)[0] for z, h in HZ.items() if h != "mid"},
                      **{f"t_{z}": (H[h].get(k) or {}).get("t_all") for z, h in HZ.items() if h != "mid"}})
    if R5.is_file():                                                       # v3.49.9 跨市場檢查：同一個定義搬到標普 500（2004–2026，含下市），20 日前一成減母池
        u = {r["factor"]: r for r in json.loads(R5.read_text(encoding="utf-8"))["factors"] if r["H"] == 20}
        for r in rows:
            x = u.get(SAME.get(r["id"]))
            if x:
                a = x["全期"]
                r["跨市場檢查"] = f"標普 500 前一成減母池 {a['top']:+.2%}（90% 區間 {a['lo']:+.2%}～{a['hi']:+.2%}）、排序相關 {a['ic']:+.3f}：{'支持' if x['support'] else '沒有重現'}"
    old = ROOT / "docs" / "v3498" / "factors" / "catalog.csv"
    known = set(pd.read_csv(old, encoding="utf-8-sig")["id"]) if old.is_file() else {r["id"] for r in rows}
    prev = ROOT / "docs" / "v3499" / "factors" / "catalog.csv"
    known2 = set(pd.read_csv(prev, encoding="utf-8-sig")["id"]) if prev.is_file() else known
    his = [json.loads(x) for x in (ROOT / "config" / "history_variants.jsonl").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    links = Counter(C.history_to_id(h["version"], h["id"]) for h in his)
    assert set(links) <= {r["id"] for r in rows}, "有登錄過的版本對不到總表"
    for r in rows:
        r["歷次登錄版本數"] = links.get(r["id"], 0)
        r["首次列入"] = "3.49.8" if r["id"] in known else "3.49.9" if r["id"] in known2 else "3.50.0"
    t = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    t.to_csv(OUT / "catalog.csv", index=False, encoding="utf-8-sig")
    e = lambda x: "" if x is None or x != x else str(x).replace("|", "／").replace("\n", " ")                              # noqa: E731
    n3 = lambda x: "" if x is None or x != x else f"{x:+.3f}"                                                              # noqa: E731
    pc = lambda x: "—" if not x or abs(x) < 5e-5 else f"{x:.1%}"                                                           # noqa: E731
    L = ["# KOSTO 3.50.0 完整因子總表", "", f"共 {len(t)} 項：登錄因子 {len(REGISTRY)} 個、研究候選 {sum(t['分類'].str.startswith('研究候選'))} 個，其餘是合成分數、組合規則、市場狀態、連動、事件、名單、顯示指標，以及提過但沒有做的項目。機器可讀版：`docs/v3500/factors/catalog.csv`；資料字典 `factor_registry.csv`、別名 `aliases.csv`、公式更正 `formula_diff.md`、工單 `workorders.csv` 在同一個資料夾。",
         "", f"3.49.9 逐一核對過 {len(his)} 個登錄過的版本（第三節）、程式裡每個會算分或顯示的清單、使用者附件與歷次同儕文件的名詞。3.50.0 新增 {int((t['首次列入'] == '3.50.0').sum())} 項（表中標 ＊），沒有刪掉任何一項。",
         "", "3.50.0 更正三件事：① 證據分的「開發期」只用開發期自己的 t 值（以前用全期 t，短中長線各有 6、10、18 個因子的分數因此不同）；② 用今天的官方產業別回算歷史的兩個因子（`f_rev_rel`、`t_mom_secrel`）列入前視清單；③ 「盲測」改叫「歷史留出」——那段資料已經被看過很多次，不能再叫盲測。",
         "", "看短線權重要注意：驗證報告「因子健康」的短線那一欄，是用 5 日標籤估的另一個精簡模型；正式短線的精簡層沿用中線標籤（`label_horizon: mid`）。本表的權重欄已照正式模型算。",
         "", "狀態：" + "、".join(f"{k} {v}" for k, v in Counter(t["狀態"]).most_common()) + "。", "", "| 狀態 | 意思 |", "|---|---|"] + [f"| {k} | {v} |" for k, v in C.STATUS.items()]
    L += ["", "## 一、登錄因子（73 個，每天都算）", "", "真實歷史數字來自使用者 App 2026-12-15 的驗證報告：中線、20 日標籤、各期橫斷面等級相關（IC）平均；全期 2021 年起。最後權重＝精簡層 × 29.75%＋固定假說＋15% 疊加，負號代表數值越小越好；短線的分數和中線是同一組。短線（5 日）與長線（60 日）自己標籤的 t 值與證據分在 `catalog.csv`。",
          "", "證據分是滿分 10 的規則計分：" + C.GRADE + "。它衡量「這個因子站不站得住」，不是預期報酬。", "", "二版是 RC16 第 9.1 節建議的計分（定義與資料 2、可用與覆蓋 1、樣本外穩定 2、條件增量與摩擦 2、正式前瞻 3），沒有證據的部分一律給 0、標待證；現在最高 5 分左右，因為增量、摩擦與前瞻都還沒有真實證據。", ""]
    reg = t[t["id"].isin(REGISTRY)]
    for g, x in reg.groupby("分類", sort=False):
        L += [f"### {g}（{len(x)}）", "", "| 因子 | 定義 | 可用時間 | 方向 | 權重 短／中／長 | IC 全期（t） | IC 開發期（t） | 歷史留出 | 近一年 | 狀態 | 證據分 | 二版 | 處理 |", "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in x.sort_values("證據分", ascending=False, kind="stable").to_dict("records"):
            L.append(f"| `{r['id']}`<br>{e(r['名稱'])} | {e(r['定義'])} | {e(r['可用時間'])} | {r['方向']} | {pc(r['權重_短線'])}／{pc(r['權重_中線'])}／{pc(r['權重_長線'])} | " + (f"{n3(r['IC_全期'])}（{r['t_全期']:+.1f}）" if r["IC_全期"] == r["IC_全期"] else "無") +
                     f" | " + (f"{n3(r['IC_開發期'])}（{r['t_開發期']:+.1f}）" if r["IC_開發期"] == r["IC_開發期"] else "無") + f" | {n3(r['IC_歷史留出'])} | {n3(r['IC_近一年'])} | {r['狀態']} | {'—' if r['證據分'] != r['證據分'] else int(r['證據分'])}（{e(r['扣分原因'])}） | {'—' if r['證據分二版'] != r['證據分二版'] else r['證據分二版']} | {e(r['處理與理由'])}{('；' + e(r.get('跨市場檢查'))) if e(r.get('跨市場檢查')) else ''} |")
        L.append("")
    L += ["## 二、其他項目", ""]
    for g, x in t[~t["id"].isin(REGISTRY)].groupby("分類", sort=False):
        L += [f"### {g}（{len(x)}）", "", "| 項目 | 定義 | 可用時間 | 狀態 | 用在哪裡 | 處理與理由 | 出處 |", "|---|---|---|---|---|---|---|"]
        L += [f"| {'＊' if r['首次列入'] == '3.50.0' else ''}`{r['id']}` {e(r['名稱'])} | {e(r['定義'])} | {e(r['可用時間'])} | {r['狀態']} | {e(r['用在哪裡'])} | {e(r['處理與理由'])} | {e(r['出處'])} |" for r in x.to_dict("records")]
        L.append("")
    L += [f"## 三、登錄過的 {len(his)} 個版本，各自對到哪一項", "", "數字是中線年化超額的差（個百分點，開發期）；空白＝不是用這個口徑評的，見協定。這張表用來確認沒有漏列：新版本如果對不到總表，測試會失敗。", "", "| 版本 | 協定 | 登錄代號（結果） | 總表項目 |", "|---|---|---|---|"]
    g = {}
    for h in his:
        g.setdefault((h["version"], h["doc"], C.history_to_id(h["version"], h["id"])), []).append(h)
    for (v, d, k), hs in g.items():
        def one(h):
            x = h.get("mid_dev_pp")
            return f"{h['id']} {e(h['zh'])}（" + (f"{x:+.2f}，" if isinstance(x, (int, float)) else "") + f"{h['verdict']}）"
        txt = f"{hs[0]['id']}～{hs[-1]['id']}，共 {len(hs)} 組（{hs[0]['verdict']}）" if len(hs) > 20 else "、".join(one(h) for h in hs)
        L.append(f"| {v} | {d.split('/')[-1]} | {txt.replace('|', '／')} | `{k}` |")
    L.append("")
    (OUT / "FACTORS.md").write_text("\n".join(L), encoding="utf-8")
    return t


if __name__ == "__main__":
    t = main(*sys.argv[1:2])
    r = t[t["證據分"].notna()]
    print(len(t), "項；證據分分布", dict(sorted(Counter(r["證據分"].astype(int)).items())))
    print(r.sort_values("證據分", ascending=False)[["id", "名稱", "證據分", "權重_中線", "扣分原因"]].head(25).to_string(index=False))
    for z in HZ:
        w, g = r[f"權重_{z}"].abs(), r["證據分" if z == "中線" else f"證據分_{z}"]
        print(z, "權重合計", round(float(w.sum()), 4), "加權證據分", round(float((w * g.fillna(0)).sum() / w.sum()), 2))
