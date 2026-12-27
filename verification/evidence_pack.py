#!/usr/bin/env python3
"""RC16 第 10 節與 RC17 第 9 節「交付前最少要有的檔案」：能產生的都產生，每個檔寫明是真實、公開、合成，還是沒有資料的空表。
    python verification/evidence_pack.py [真實驗證報告.xlsx]     # 需要 artifacts/（python cli.py demo --stocks 300 --seed 7）
輸出 docs/v3510/pack/ 與 INDEX.md（3.50.0 的那一份原封不動）。沒有資料的表只留欄位與狀態，不用合成數字填。"""
from __future__ import annotations

import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "docs" / "v3510" / "pack"
SYN = "合成"
STATE = {0: "已成熟", 1: "進場買不到", 2: "到現在賣不掉", 3: "還沒到期"}


def put(name: str, df: pd.DataFrame) -> None:
    df.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def main() -> list[dict]:
    from kosto import influence as X
    from kosto import gauges as GA
    from kosto import sectorlog as SL
    from kosto import vault as VT
    from kosto import __version__
    from kosto.bundle import Bundle
    OUT.mkdir(parents=True, exist_ok=True)
    d = pickle.loads((ROOT / "artifacts" / "results.pkl").read_bytes())
    res, B = d["res"], Bundle.load(ROOT / "artifacts" / "bundle.npz")
    assert B.meta.get("synthetic"), "這支程式只處理示範資料，不能拿真實資料的結果覆蓋"
    auto = res["auto"]
    idx: list[dict] = []
    add = lambda f, kind, what: idx.append({"檔案": f, "資料": kind, "內容": what})                         # noqa: E731

    # ---------------------------------------------------------------- 來源、日期、涵蓋
    src = json.loads((ROOT / "config" / "sources.json").read_text(encoding="utf-8"))["sources"]
    real = {}
    for p in ("docs/v3500/real/factor_health.csv", "docs/v3500/real/composite_ic.csv", "docs/v3500/real/influence_est.csv", "docs/v3500/real/cost_drag.json", "docs/v3500/real/realign_proof.json",
              "docs/v3498/real/lists.csv", "docs/v3498/real/seats.csv", "kosto/data/us_round5.json", "kosto/data/us_round6.json"):
        if (ROOT / p).is_file():
            real[p] = hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    man = {"version": __version__, "real_files": real, "real_asof": {"台股驗證報告": "2026-12-15", "台股前瞻名單": "2026-12-18", "美股": "2026-12-22"},
           "synthetic": {"stocks": len(B.tickers), "days": len(B.days), "from": str(B.days[0])[:10], "to": str(B.days[-1])[:10], "note": "python cli.py demo --stocks 300 --seed 7；數字沒有投資意義，只證明流程"},
           "sources": [{k: r.get(k) for k in ("zh", "use", "default", "basis", "status")} for r in src], "sector_log": SL.summary(auto.get("sector_log"))}
    (OUT / "manifest.json").write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    add("pack/manifest.json", "真實＋公開＋合成", "每個真實檔的雜湊與資料日、合成資料的範圍、所有來源的用途與授權狀態")
    if len(sys.argv) > 1:
        c = pd.read_excel(sys.argv[1], sheet_name="因子覆蓋率")
        put("coverage.csv", c)
        add("pack/coverage.csv", "真實（2026-12-15）", f"每個因子有值的比例，{len(c)} 列，取自使用者的驗證報告")
    elif (ROOT / "docs" / "v3500" / "pack" / "coverage.csv").is_file():
        (OUT / "coverage.csv").write_bytes((ROOT / "docs" / "v3500" / "pack" / "coverage.csv").read_bytes())
        add("pack/coverage.csv", "真實（2026-12-15）", "每個因子有值的比例，取自使用者的驗證報告")

    # ---------------------------------------------------------------- 名單、標籤、資格
    rows = []
    for x in auto.get("picks_log") or []:
        for k, (t, w) in enumerate(zip(x["picks"], x["w"]), 1):
            rows.append({"資料": SYN, "封存日": x["date"], "期間": x["h"], "正式封存": x.get("sealed", False), "名次": k, "代號": t, "權重": round(w, 6)})
    put("cohorts.csv", pd.DataFrame(rows))
    add("pack/cohorts.csv", "合成", "每一份名單何時封存、每一席是誰、權重多少；真實的在 docs/v3498/real/lists.csv 與 seats.csv")
    st, kn, tk = np.asarray(B.a["B1C_STATE"]), np.asarray(B.a["B1C_KNOWN"]), np.asarray(B.tickers)
    hs = list(B.meta.get("horizon_keys") or ("short", "mid", "long"))
    rows = []
    for hi, h in enumerate(hs[: st.shape[0]]):
        for i in range(max(0, st.shape[1] - 20), st.shape[1]):
            pool = np.flatnonzero(np.asarray(B.a["TRADE"][i], bool))
            for s in range(4):
                g = pool[st[hi, i, pool] == s]
                k = kn[hi, i, g]
                k = k[k >= 0]
                rows.append({"資料": SYN, "期間": h, "換股日": str(B.sig_dates[i])[:10], "狀態": STATE[s], "檔數": len(g), "最晚哪一天才知道": str(B.days[int(k.max())])[:10] if len(k) else ""})
    put("labels.csv", pd.DataFrame(rows))
    add("pack/labels.csv", "合成", "最近 20 個換股日，每一種標籤狀態有幾檔、最晚哪一天才知道結果（延賣不會提早進訓練）")
    rows = [{"資料": SYN, "期間": h, "線": k, "換股日": r["date"], "母池檔數": r["pool"]} for h, ls in res["influence"]["h"].items() for k, p in ls.items() if k in ("B0", "KX") for r in p["daily"][-20:]]
    gate = {h: (x.get("gate_bias") or {}) for h, x in (res.get("b1c") or {}).get("h", {}).items()}
    put("eligibility.csv", pd.DataFrame([{**r, "缺件閘門平均擋掉": gate.get(r["期間"], {}).get("rate", "")} for r in rows]))
    add("pack/eligibility.csv", "合成", "每個換股日的母池大小與缺件閘門擋掉的比例")

    # ---------------------------------------------------------------- 權重、影響力、消融
    f = pd.DataFrame(X.rows(res["influence"]))
    f.insert(0, "資料", SYN)
    put("weights_daily.csv", f[f["換股日"] >= sorted(f["換股日"].unique())[-20]])
    add("pack/weights_daily.csv", "合成", "B0 與八條對照線最近 20 個換股日：六族的名目權重、實際影響力、集中度、和 B0 的重疊（App 可下載完整 60 日）")
    add("real/influence_est.csv", "真實（推估）", "同一件事用真實單因子資料推估，三種相關假設給範圍")
    inc = (res.get("evidence2") or {}).get("increments") or {}
    if inc.get("rows"):
        a = pd.DataFrame(inc["rows"])
        a.insert(0, "資料", SYN)
        put("ablation.csv", a)
        add("pack/ablation.csv", "合成", "每個候選因子扣掉現有訊號後還剩多少（多控制變數的偏等級相關）")

    # ---------------------------------------------------------------- 帳、成交、基準、對帳：沒有真實成交就留空表
    empty = {"ledger.csv": ["日期", "帳別", "代號", "動作", "股數", "成交價", "手續費", "交易稅", "現金", "庫存市值"], "fills.csv": ["委託日", "決策編號", "代號", "委託股數", "成交股數", "成交價", "成交時間", "未成交原因"],
             "benchmark.csv": ["日期", "0050 還原收盤", "0050 開盤", "本次用途"], "reconcile.csv": ["決策編號", "代號", "名單權重", "應買股數", "實買股數", "滑價（基點）", "原因"]}
    for k, cols in empty.items():
        put(k, pd.DataFrame(columns=cols))
        add(f"pack/{k}", "空表", "真實成交 0 筆：只留欄位，狀態＝等待證據")

    # ---------------------------------------------------------------- 試驗登錄、門檻、區間
    add("../../config/research_registry.jsonl", "真實", "所有登錄過的線、更正與停用（只增不改）")
    rows = [{"資料": SYN, "期間": h, "採用": o.get("T"), "已校準": bool(o.get("calibrated")), **{k: r.get(k) for k in ("T", "n", "empty", "mean", "net", "win", "stress", "lower", "maxdd", "fill", "ok")}} for h, o in (res.get("decide") or {}).items()
            if isinstance(o, dict) and isinstance(o.get("table"), list) for r in o["table"]]
    put("calibration.csv", pd.DataFrame(rows))
    add("pack/calibration.csv", "合成", "綜合分決策層的五格門檻：期數、費後、保守估計、壓力成本；沒有通過就寫未校準")
    add("../v3500/interval_stress.csv", "模擬（答案已知）", "區間涵蓋率：重疊、持續性、波動群聚，舊算法與新算法")

    # ---------------------------------------------------------------- RC17 第 9 節：每張工單的驗收物。這些檔部署後每天都在驗證報告的 evidence/ 裡；這裡放示範資料跑出來的樣子
    zh = {"seal_audit.csv": "01 每一筆封存：資料日、實際時間、截止、能不能當證據、為什麼", "seat_windows.csv": "02 每一席：進場、預定出場、真正出場、延後幾天、同一段的 0050", "cash_reconcile.csv": "03 每一塊錢的去向：買進、沒買到、原本就是現金",
          "cap_matrix.csv": "04 證據上限、同意的試行、此刻可新增、擋住的原因", "basis_contract.json": "06 每一個比較欄位怎麼算、用在哪個函式", "effective_weights.csv": "07 每一個不是 0 的係數一列：期間、模型層、母池、有值檔數、缺值怎麼處理", "gate_log.jsonl": "08 每一條登錄線的資格檢查結果與原因",
          "formal_counts.csv": "02 名單份數：到期、可比、不重疊、能當放行依據", "start_shift.csv": "RC17 4.2 起點位移與拿掉一份（只當敏感度）", "issue_log.csv": "RC17 4.2 哪幾天沒有名單、為什麼"}
    for k, v in (res.get("proofs") or {}).items():
        if isinstance(v, pd.DataFrame):
            v = v.copy()
            if len(v):
                v.insert(0, "資料", SYN)
            put(k, v)
        else:
            (OUT / k).write_text(v if isinstance(v, str) else json.dumps(v, ensure_ascii=False, indent=1), encoding="utf-8")
        add(f"pack/{k}", "空表" if isinstance(v, pd.DataFrame) and not len(v) else "真實" if k in ("basis_contract.json", "gate_log.jsonl") else "合成", zh.get(k, k) + ("；示範資料還沒有到期的名單" if isinstance(v, pd.DataFrame) and not len(v) else ""))
    from kosto.evidence3 import tables as t3
    for k, t in t3(res["evidence3"]).items():
        put(f"{k}.csv", t)
        add(f"pack/{k}.csv", "合成", "11 " + ("逐項移除：相對強度、營收疊加、KOSTO 母池四項、集保四個級距" if k == "ablation_real" else "費半大漲大跌後的三段報酬") + "。檔名照工單，數字是示範資料，真實的要等部署")
    for f_, k, w in (("cases.csv", "人工反例", "01～09 每個反例在 3.50.0 與 3.51.0 的結果；verification/rc17_cases.py 可以重放"), ("us_universe_bridge.csv", "公開（2004–2026）", "05 美股第五、六輪鎖名前後對照"), ("family_bridge.csv", "真實", "07 每條線的分族，改正前後"),
                     ("score_components.csv", "真實", "09 430 項的五欄證據分：實得、滿分、原因"), ("decision_size.csv", "模擬（答案已知）", "10 放行與停用規則的誤放率：五次檢查、60／150／300 份、自相關、厚尾、缺日"),
                     ("real/lists_review.csv", "真實（2026-12-18）", "RC17 第 4 節的 20 個數字重算對照"), ("real/seal_audit_real.csv", "真實（2026-12-18）", "使用者那 99 份名單都沒有封存時間，一份都不能當放行依據"), ("device_test.md", "空表", "12 真機任務的題目與規則；紀錄表 device_test_form.csv 還是空的")):
        add(f_, k, w)

    # ---------------------------------------------------------------- 還原演練
    log, raw = [], VT.pack(auto, str(res["protocol"]["last_date"]), __version__)
    log.append(f"1 打包：{len(raw):,} bytes，SHA-256 {hashlib.sha256(raw).hexdigest()}")
    log.append("2 異地紀錄行：" + GA.offsite_line(raw, "2026-12-25", "演練").split('"where"')[0] + "…")
    old, head = VT.unpack(raw)
    log.append(f"3 打開並核對雜湊：通過，{sum(VT.counts(old).values())} 筆，資料到 {head['asof']}")
    lost = {k: v for k, v in old.items() if k not in ("seals", "picks_log")}
    log.append("4 模擬遺失封存鏈與正式名單：" + GA.verify_backup(raw, lost)["text"])
    back, fixed = VT.merge(lost, old)
    same = json.dumps(back, sort_keys=True, default=str) == json.dumps(old, sort_keys=True, default=str)
    log.append(f"5 用備份補回：{'、'.join(fixed)}；和原本逐字相同：{'是' if same else '否'}")
    try:
        VT.unpack(raw[:-30])
        log.append("6 截斷的備份：竟然打得開（不應該）")
    except Exception as e:  # noqa: BLE001
        log.append(f"6 截斷的備份：拒絕（{type(e).__name__}）")
    assert same
    (OUT / "restore_log.txt").write_text("還原演練（合成資料；每個月在 App 的「系統狀態 → 前瞻紀錄保全 → 還原演練」做同樣的檢查）\n" + "\n".join(log) + "\n", encoding="utf-8")
    add("pack/restore_log.txt", "合成", "打包、核對、模擬遺失、補回、拒絕損壞檔")

    for f_, k, w in (("factors/factor_registry.csv", "真實", "430 項的字典：公式版本、來源、角色、方向、可用時間、缺值處理、程式位置、起訖"), ("factors/aliases.csv", "真實", "同義異名與同名異式"),
                     ("factors/formula_diff.md", "真實", "總表與程式定義的差異與處理"), ("factors/workorders.csv", "真實", "F01–F20、X01–X12 與另一份審查的候選：已有／同義／公式不同／缺資料／新提案"),
                     ("red_on_3.50.0.txt", "真實", "test_before：新測試放回 3.50.0 的失敗"), ("pytest.txt", "真實", "test_after：這一版完整測試"), ("screens/", "合成資料的畫面", "電腦、平板、手機、深色；不是真機照片"),
                     ("decision.md", "—", "保留或退回的理由、風險、未達標清單"), ("scorecard.csv", "—", "兩份審查與自評、各項缺什麼"), ("../v3.51.0_protocol.md", "—", "changes：逐項的失敗案例、修正、負例、正例、回復")):
        add(f_, k, w)
    md = ["# 交付檔案索引（RC16 第 10 節、RC17 第 9 節）", "", "路徑相對於 `docs/v3510/`。「合成」只證明流程與格式；「空表」表示沒有真實資料，不拿合成數字填。", "", "| 檔案 | 資料 | 內容 |", "|---|---|---|"]
    md += [f"| `{r['檔案']}` | {r['資料']} | {r['內容']} |" for r in idx]
    (OUT / "INDEX.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    return idx


if __name__ == "__main__":
    r = main()
    print(len(r), "個檔")
    for x in r:
        print(" ", x["檔案"], x["資料"])
