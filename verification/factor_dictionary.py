#!/usr/bin/env python3
"""v3.50.0（RC16 T07、T08）因子資料字典、別名表、公式差異、研究工單 → docs/v3530/factors/。
    python verification/factor_dictionary.py
同名不同式分開列、同式異名留別名；工單先分「已有／同義／公式不同／缺資料／新提案」，不把議題直接變成自動加權項。"""
from __future__ import annotations

import csv
import inspect
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kosto import b1c, catalog as C, extra  # noqa: E402
from kosto import kostolany  # noqa: E402,F401
from kosto.factors import REGISTRY  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_refs as RF  # noqa: E402

OUT = ROOT / "docs" / "v3530" / "factors"
# v3.51.0（RC17 8.2 之三）：code_ref 逐項對到模組、函式與行號（以前 427 列有 334 列寫「見總表」）；另加函式、權重來源、公式指紋、多重角色（一個因子可以同時是正式排序與解釋；「未採用」不等於從來沒出現在研究線）
MORE = ("module", "function", "weight_source", "formula_fingerprint", "used_for_ranking", "used_for_research", "used_for_risk", "used_for_explain")
COLS = ("factor_id", "formula_version", "source_id", "role", "market", "horizon", "direction", "lag_policy", "denominator", "missing_policy", "parent_ids", "code_ref", "owner", "effective_from", "effective_to")
SRC = {C.CLOSE: "tw_price", C.INST: "tw_institutional", C.MARGIN: "tw_margin", C.REV: "tw_revenue", C.VAL: "tw_valuation", C.US: "us_index"}
DENOM = {"c_foreign5": "20 日均量 × 5", "c_foreign20": "20 日均量 × 20", "c_foreign20s": "發行股數", "c_trust20s": "發行股數", "c_inst60": "發行股數", "c_trust60": "發行股數", "c_inst2y": "平均市值", "c_short_ratio": "融資餘額", "k_paid": "發行股數", "k_hands": "20 日成交量",
         "c_margin_chg20": "20 日成交量", "f_ep": "股價", "f_bp": "股價", "f_dy": "股價", "f_roe": "淨值", "f_rev_yoy": "去年同月營收", "f_rev_yoy3": "去年同期 3 個月營收", "f_rev_surprise": "前 12 月年增率標準差", "f_garp": "百分位", "n_illiq": "成交額", "n_turncv": "平均週轉率", "q_core": "淨利（兩季合計）"}
PARENTS = {"f_garp": "f_rev_yoy3;f_ep", "f_rev_rel": "f_rev_yoy3", "f_rev_accel": "f_rev_yoy3", "t_mom_secrel": "t_mom120x20", "g_us_lead": "g_us_beta", "h_conc": "h_big1000_4w;h_big400_4w;h_retail_4w;h_holders_4w", "h_conc_res": "h_conc;t_mom20;t_mom120x20;c_inst60;f_size", "x_crowd": "c_trust60;t_mom20;t_mom120x20",
           "v_ep_ind": "f_ep", "v_bp_ind": "f_bp_rc11", "v_dy_ind": "f_dy", "f_dy_rel": "f_dy", "f_bp_rc11": "f_bp", "t_lowidio_rc11": "t_lowidio", "k_hands": "c_foreign20;c_trust20;c_margin_chg20", "n_accel_ind": "f_rev_accel", "n_surp_calm": "f_rev_surprise;t_max20", "f_margin_chg": "f_ep;f_rev_yoy3", "f_eps_rev": "f_ep", "f_eps_yoy": "f_ep", "f_roe": "f_ep;f_bp"}
# (別名, 正式代號, 關係, 說明)
ALIAS = [
    ("RS120", "t_rs120", "同式", "美股第五輪的名稱"), ("MOM120x20", "t_mom120x20", "同式", "美股第五輪的名稱"), ("HIGH252", "t_high252", "同式", "美股第五輪的名稱"), ("LOWIDIO", "t_lowidio", "同概念、基準不同", "美股對 SPY 迴歸，台股對等權大盤"),
    ("t_lowidio_rc11", "t_lowidio", "公式不同", "rc11 對含息 0050；原版對等權大盤"), ("f_bp_rc11", "f_bp", "公式不同", "rc11 負淨值排最後；原版記缺值"), ("t_lowbeta_rc11", "—", "獨立", "舊總表沒有同名項"),
    ("動能（6–1 月）", "t_mom120x20", "同式", "報告用語"), ("相對強度", "t_rs120", "同式", "橫斷面排名下等同「減 0050」"), ("營收動能", "f_rev_accel", "同式", "畫面用語"), ("同業營收", "f_rev_rel", "同式", "畫面用語「營收相對同業」"),
    ("產業及跨市", "t_ind_mom", "名稱更正", "每日決策頁舊名；實際只算同業 60 日動能，3.50.0 改叫「同業動能」"), ("本業占獲利比重", "q_core", "名稱更正", "3.50.0 改叫「本業獲利接近度（兩季）」"),
    ("R3", "R3（價格假說 50% → 35%）", "同名異義", "RC1～RC3 的權重方案；和 v3.12 組合候選 R3 不同"), ("v3.12 R3", "sector_cap", "同名異義", "同產業最多 2 檔的組合候選"),
    ("R-Max（RC4）", "RMax", "同名異義", "營收 40%、中期動能 20%、年高 15%、低特異波動 15%、益本比 10%；10 席"), ("R-Max（3.49-Final）", "RMax", "同名異義", "同業營收與加速 40%、動能 35%、低特異波動 10%…；總表 RMax 寫的是這一版"), ("W21（3.49-Final 規格）", "RMax", "同名異義", "RC11 的 R-Max 十檔線；和現行影子線 W21（單獨移除價格假說）無關"),
    ("W22", "ABL-O", "作廢換號", "W22 同時改了兩件事，第一筆觀測前作廢，改成 ABL-O；3.49-Final 規格另有一條同名 W22"), ("nvda_beta 的「輝達扣費半」", "nvda_beta", "定義更正", "程式一直是輝達 − β × 那斯達克；文件誤寫成費半"),
    ("M01～M10（美股）", "U_m0m4", "同名異義", "28 個美股驅動的模型編號，和審查提案 M01～M10 無關"), ("F1～F4（v3.10）", "res_mom15 等", "同名異義", "v3.10 的歷史候選，和 RC16 工單 F01～F20 無關"),
    ("daily-345.r1", "—", "另一套引擎", "每日決策頁：取前 3、次日開盤買、第 H 日收盤賣；和 B0（前 8、延賣、續抱）的分數與績效不能放在同一欄"),
]
DIFF = [
    ("f_rev_rel / t_mom_secrel", "用今天的官方產業別回算歷史", "3.50.0 列入前視清單，資料時點 0 分；前瞻不受影響（當天就是用當天的分類）"), ("v_ep_ind / v_bp_ind / v_dy_ind", "總表寫「不足 5 檔退回全市場」；程式是減中位數、不足 5 檔記缺值", "改總表，程式不動；第 4、5、6 檔的邊界有測試"),
    ("q_core", "總表寫「營業利益 ÷ 稅前淨利」；程式是 1−｜兩季營業利益 ÷ 兩季淨利 − 1｜", "改名、改總表；程式補上「兩季必須連續」"), ("h_conc", "三項就能算，沒有說明", "總表寫明；資料包另記每檔有幾項（conc_parts）"), ("nvda_news / nvda_beta", "總表寫扣費半；程式扣那斯達克", "改總表；快取鍵補上回看天數、視窗、門檻、資料版本"),
    ("E_inc", "總表寫只算配息型；程式讓市值型、台股配息、主動式、債券都試", "改總表"), ("growth_hyp", "原始合計 0.93", "設定檔保留（B0 逐位元凍結），歸一值 1.000 由 lines350.growth_norm 給"), ("n_smooth（M04）", "審查文件：−sign(R)×(跌%−漲%)，下跌股連續小跌會得高分", "改成有方向的連續性：上漲天數比例 − 下跌天數比例"),
    ("factor_health.csv 的短線權重", "是 5 日標籤的另一個稀疏模型，不是正式短線", "正式短線 label_horizon: mid → 稀疏層用中線那一欄；總表的權重欄已照這樣算，另加說明"),
]
# (工單, 題目, 分類, 對到現有哪一項, 現況與缺什麼)
JOBS = [
    ("F01", "毛利／資產、營業獲利品質", "缺資料", "q_gp_assets", "沒有資產負債表歷史；q_gm_yoy、q_om_yoy 是三率變化，公式不同"), ("F02", "現金流品質、低應計", "缺資料", "q_cfo_assets、q_accruals", "資料庫沒有現金流量表；三項只取一個主項"), ("F03", "真實 EPS、ROE、ROIC、三率", "公式不同", "f_eps_yoy、f_roe（反推）、q_gm_yoy、q_om_yoy", "反推值不能當初版季報；初版 2026-12-24 起逐日保存"),
    ("F04", "營收季節性、月增與意外", "已有", "f_rev_surprise、f_rev_accel、n_surp_calm", "1、2 月合併敏感度還沒做"), ("F05", "真正公告後漂移", "缺資料", "consensus", "沒有共識預期；季節性預期版本要等初版季報"), ("F06", "市場與產業殘差動能", "公式不同", "res_mom15、t_mom_secrel", "res_mom15 測過 +1.8、前瞻觀察；扣產業 β 的版本缺逐日產業"),
    ("F07", "融資壓力、法人移轉、集保集中", "已有", "k_hands、k_paid（B1c）、h_conc_res", "B1c 已處理公司行動與停止融資；借券缺"), ("F08", "成交品質與價格衝擊", "新提案", "n_illiq、n_turncv", "3.50.0 新增；只看增量，另外 60 筆滑價紀錄要等實際成交"), ("F09", "FCF 殖利率、EV/EBIT、PEG", "缺資料", "f_garp（近似）", "沒有現金流與有息負債"),
    ("F10", "資產成長、存貨與應收", "缺資料", "—", "沒有資產負債表"), ("F11", "淨發股、回購、股利保障", "缺資料", "—", "庫藏股與增資公告沒有入庫"), ("F12", "償債與財務韌性", "缺資料", "—", "沒有資產負債表"), ("F13", "預期修正、分歧與指引", "缺資料", "f_eps_rev（反推，不能替代）", "要付費資料；不自行啟用"),
    ("F14", "法人與主力分解", "公式不同", "c_foreign20、c_trust20、c_dealer5", "自營商自行／避險沒分；分點沒有授權資料"), ("F15", "產業廣度與領先落後", "公式不同", "g_seg_breadth5、g_seg_lag5、t_ind_mom", "都有前視；逐日產業 2026-12-24 起累積"), ("F16", "風險調整趨勢", "已有", "t_rmom240、n_smooth、trend_eff（每日決策）", "ADX、回復時間未做，先看和低波動重疊多少"),
    ("F17", "ETF 可交易品質", "公式不同", "E_risk、E_prem", "追蹤差缺指數含息序列"), ("F18", "宏觀和衍生品", "已有", "panic、us_risk_off、vix_fall、night_futures", "只當情境，不進全體同加的常數；期貨未平倉缺歷史"), ("F19", "催化與負面事件", "公式不同", "disposal、earnings_call、news_*", "沒有新穎度與更正紀錄，只提醒"),
    ("F20", "程式化型態與盤中", "已有", "s_*（32）、is_*（28）", "全部只顯示；分鐘歷史從 2026-12-24 起累積才能重播"),
    ("X01", "營收成長 × 有序回檔", "已有", "rebound_accumulation、跌深績優名單", "歷史先驗在 V28；每日研究的跌深績優名單前瞻中"), ("X02", "投信 × 突破", "已有", "flow_breakout_pair（研究先驗）", "只有先驗，沒有獨立前瞻線"), ("X03", "RSI 回升 × 量價承接", "已有", "rebound_accumulation_pair（研究先驗）", "同上"),
    ("X04", "營收意外 × 營益率 × 現金流", "缺資料", "—", "缺現金流"), ("X05", "殘差動能 × 族群廣度 × 不過熱", "缺資料", "—", "缺逐日產業"), ("X06", "集保集中 × 法人持續 × 融資不增", "公式不同", "HLD（只用集保殘差）", "集保週資料累積中"), ("X07", "逆風韌性 × 去槓桿 × 止穩", "公式不同", "k_resilience、W6、deleverage", "三者沒有合成"),
    ("X08", "真實盈餘驚喜 × 開盤未反映", "缺資料", "—", "缺首版公告時間"), ("X09", "美股特有衝擊 × 曝險 × 開盤落差", "已有", "O2、O4、O5、W8～W10", "開盤後檢驗扣成本後沒有通過"), ("X10", "品質 × 合理價 × 資本紀律", "缺資料", "巴菲特名單（近似）", "缺資產負債表"), ("X11", "低殘差波動 × 穩定趨勢", "公式不同", "Q16、n_smooth", "沒有交互項；先看主效果"), ("X12", "ETF 動能 × 追蹤品質 × 低摩擦", "公式不同", "etfscore", "缺追蹤差"),
    ("M01", "董監持股與質押", "缺資料", "—", "公開資訊觀測站逐月資料還沒有入庫；只能從現在起存快照"), ("M02", "可轉債稀釋與套利壓力", "缺資料", "—", "同上"), ("M03", "總股東殖利率", "缺資料", "f_dy（只有現金股利）", "缺庫藏股與增資"), ("M04", "資訊離散度動能", "新提案", "n_smooth", "3.50.0 新增；方向問題已改正"), ("M05", "隔夜與日內拆解", "新提案", "n_overnight、n_intraday", "3.50.0 新增"),
    ("M06", "非流動性與換手變異", "新提案", "n_illiq、n_turncv", "3.50.0 新增；和 F08 是同一件事"), ("M07", "同業調整後營收加速", "新提案", "n_accel_ind", "3.50.0 新增；產業分類有前視"), ("M08", "非彩券營收驚喜", "新提案", "n_surp_calm", "3.50.0 新增；控制兩個單項"), ("M09", "資產負債防禦與簡化 F-Score", "缺資料", "—", "缺資產負債表"), ("M10", "官股券商逆勢買超", "缺資料", "—", "分點資料沒有授權；不能用非官方網站代替"),
]


def code_ref(k: str) -> str:
    f = REGISTRY[k].func
    p = Path(inspect.getsourcefile(f)).resolve().relative_to(ROOT)
    return f"{p}:{inspect.getsourcelines(f)[1]}"


def locate(ref: str) -> tuple[str, str, int, str]:
    """「模組:函式」→（檔案, 函式, 行號, 內容指紋）；找不到就失敗，不留空白。指紋＝函式語法樹的 SHA-256 前 12 碼，改註解或排版不會變，改公式會變。"""
    import ast
    import hashlib
    m, f = ref.split(":")
    p = ROOT / "app.py" if m == "app" else ROOT / "kosto" / f"{m}.py"
    body, n = ast.parse(p.read_text(encoding="utf-8")).body, None
    for q in f.split("."):
        n = next((x for x in body if (isinstance(x, (ast.FunctionDef, ast.ClassDef)) and x.name == q) or (isinstance(x, ast.Assign) and getattr(x.targets[0], "id", "") == q)), None)
        if n is None:
            raise SystemExit(f"{ref} 找不到：函式改名了，請更新 verification/factor_refs.py")
        body = getattr(n, "body", [])
    return str(p.relative_to(ROOT)), f, n.lineno, hashlib.sha256(ast.dump(n).encode()).hexdigest()[:12]


def used(k: str, state: str) -> dict:
    """多重角色。正式排序＝B0 任何一個期間有權重，或本來就是正式規則；研究＝任何一條寫死的影子線用到；解釋＝畫面會拿它說明。"""
    import yaml

    from kosto import lines350 as L
    from kosto import watch
    from kosto.r349 import FAMILIES
    global _CACHE
    if not _CACHE:
        import factor_table as T
        cfg = yaml.safe_load((ROOT / "config" / "default.yaml").read_text(encoding="utf-8"))
        w = T.weights(cfg)
        _CACHE["b0"] = {f for h in w.values() for f, v in h.items() if abs(v) > 1e-9}
        _CACHE["sh"] = {f for q in ("Q-EQ", "Q16", "OPT-EHO") for h in ("short", "mid", "long") for f in L.weights(q, h)} | {f for fs in watch.EV8.values() for f in fs} | {f for _, fs in FAMILIES.values() for f in fs}
    y = lambda x: "是" if x else ""                                                                       # noqa: E731
    return {"used_for_ranking": y(k in _CACHE["b0"] or state == "正式"), "used_for_research": y(k in _CACHE["sh"] or state in ("影子", "研究", "候選池")), "used_for_risk": y(state == "風控"), "used_for_explain": y(state in ("顯示", "部件") or k in REGISTRY)}


_CACHE: dict = {}
LINES = {"Q_EQ": "Q-EQ", "Q16": "Q16", "OPT_EHO": "OPT-EHO", "KX_mix": "KX"}


def more(r: dict, state: dict) -> dict:
    """補上模組、函式、行號、公式指紋、權重來源、上游因子、多重角色。"""
    from kosto import lines350 as L
    k, x = r["factor_id"], state[r["factor_id"]]
    out = {c: "" for c in MORE}
    if k in REGISTRY:
        f = REGISTRY[k].func
        ref = f"{Path(inspect.getsourcefile(f)).stem}:{f.__name__}"
    elif k in extra.NAMES:
        ref = "extra:" + ("cheap" if k in extra.NEW_350 else "quarterly" if k.startswith("q_") else "panel_arrays")
    else:
        ref = RF.lookup(k, x["狀態"], x["出處"])
        if not ref:
            raise SystemExit(f"{k} 沒有對到程式：請補 verification/factor_refs.py")
    if ":" in ref and not ref.startswith(("沒有", "試過")):
        out["module"], out["function"], n, out["formula_fingerprint"] = locate(ref)
        r["code_ref"] = f"{out['module']}:{n}"
    else:
        r["code_ref"] = ref
    if k in LINES:
        q = LINES[k]
        out["weight_source"], out["formula_fingerprint"] = f"kosto/lines350.py 寫死（{L.SINCE} 起前瞻）", L.fingerprint(q)[:12]
        r["parent_ids"] = "B0;OPT_EHO" if q == "KX" else ";".join(sorted({f for h in ("short", "mid", "long") for f in L.weights(q, h)}))
    elif k in REGISTRY:
        out["weight_source"] = "資料估計（每 6 個月）＋固定假說；見 effective_weights.csv" if used(k, x["狀態"])["used_for_ranking"] else "沒有權重"
    return {**r, **out, **used(k, x["狀態"])}


def registry_rows() -> list[dict]:
    out, state = [], {r["id"]: r for r in C.rows()}
    lag = {"tw_institutional": "T 日收盤後公布，T+1 開盤成交", "tw_margin": "T 日約 21:00 公布，T+1 開盤成交", "tw_revenue": "法定期限之後的交易日才用", "us_index": "T−1 夜（美國收盤在台股開盤之前）"}
    ver = lambda k: "rc11" if k.endswith("_rc11") else "b1c.r3" if k in C.FIXED else "v1"                                             # noqa: E731
    for k, f in REGISTRY.items():
        s = SRC.get(C.DEF[k][1], "mixed")
        miss = ("B0：全母池百分位的中位數（0）；" + (C.FIXED[k] if k in C.FIXED else "B1c 同 B0，估權重時略過缺值")).replace("；B1c：", "；B1c ")
        out.append({"factor_id": k, "formula_version": ver(k), "source_id": s, "role": state[k]["狀態"], "market": "TW", "horizon": "/".join(f.horizons), "direction": {1: "+", 0: "資料定", -1: "−"}[f.direction], "lag_policy": lag.get(s, "T 日收盤後可得，T+1 開盤成交"), "denominator": DENOM.get(k, "—"),
                    "missing_policy": miss, "parent_ids": PARENTS.get(k, ""), "code_ref": code_ref(k), "owner": "模型", "effective_from": "3.49.8" if k.endswith("_rc11") else "3.44 以前", "effective_to": ""})
    for k in extra.NAMES:
        fn = extra.cheap if k in extra.NEW_350 else extra.quarterly if k.startswith("q_") else extra.panel_arrays
        s = "tw_holders" if k.startswith("h_") else "tw_quarterly" if k.startswith("q_") else "tw_revenue" if k in ("n_accel_ind", "n_surp_calm") else "tw_valuation" if k.startswith("v_") else "tw_institutional" if k == "x_crowd" else "tw_price"
        out.append({"factor_id": k, "formula_version": "v2" if k == "q_core" else "v1", "source_id": s, "role": state[k]["狀態"], "market": "TW", "horizon": "mid", "direction": "+", "lag_policy": state[k]["可用時間"], "denominator": DENOM.get(k, "—"), "missing_policy": "缺值不補；當天覆蓋不到六成整期不產生",
                    "parent_ids": PARENTS.get(k, ""), "code_ref": f"kosto/extra.py:{inspect.getsourcelines(fn)[1]}", "owner": "研究", "effective_from": "3.50.0" if k in extra.NEW_350 else "3.49.8", "effective_to": ""})
    done = {r["factor_id"] for r in out}
    for r in state.values():
        if r["id"] in done:
            continue
        us = r["分類"].startswith("美股個股") or r["id"].startswith("US_")
        out.append({"factor_id": r["id"], "formula_version": "v1", "source_id": SRC.get(r["可用時間"], "見總表"), "role": r["狀態"], "market": "US" if us else "ETF" if r["id"].startswith("E_") else "TW", "horizon": "見總表", "direction": "—", "lag_policy": r["可用時間"], "denominator": "—", "missing_policy": "見總表", "parent_ids": PARENTS.get(r["id"], ""),
                    "code_ref": "", "owner": {"顯示": "畫面", "風控": "風控"}.get(r["狀態"], "研究"), "effective_from": "見總表「首次列入」", "effective_to": ""})
    return [more(r, state) for r in out]


def write(name: str, cols, rows) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(cols)
        w.writerows(rows)


def main() -> dict:
    reg = registry_rows()
    write("factor_registry.csv", (*COLS, *MORE), [[r[c] for c in (*COLS, *MORE)] for r in reg])
    write("aliases.csv", ("別名", "正式代號", "關係", "說明"), ALIAS)
    write("workorders.csv", ("工單", "題目", "分類", "對到現有哪一項", "現況與缺什麼"), JOBS)
    src = sorted({(f, "＋".join(z for b, z in b1c.SRC_ZH.items() if m & b)) for f, m in b1c.SOURCES.items()})
    L = ["# 公式差異與更正", "", "同一個名字在不同文件或程式裡意思不同的，全部列在這裡；別名另見 aliases.csv。", "", "| 項目 | 原來的差異 | 3.50.0 的處理 |", "|---|---|---|"] + [f"| {a} | {b} | {c} |" for a, b, c in DIFF]
    L += ["", "## 缺件閘門：因子 → 來源", "", "任何一個來源缺件、而且那一檔因此沒有值，就把這個因子的權重計入缺件，**一個因子只計一次**；合計超過兩成不新買，剛好兩成不擋。", "", "| 因子 | 來源 |", "|---|---|"] + [f"| `{f}` | {z} |" for f, z in src]
    L += ["", "月營收的四種狀態：" + "；".join(f"{b1c.REV_ZH[k]}＝{b1c.ACTION[k]}" for k in b1c.REV_ZH) + "。", ""]
    (OUT / "formula_diff.md").write_text("\n".join(L), encoding="utf-8")
    from collections import Counter
    return {"registry": len(reg), "code_ref": dict(Counter("程式" if r["module"] else "協定" if "協定" in r["code_ref"] else "沒有程式" for r in reg)), "aliases": len(ALIAS), "jobs": dict(Counter(j[2] for j in JOBS))}


if __name__ == "__main__":
    print(main())
