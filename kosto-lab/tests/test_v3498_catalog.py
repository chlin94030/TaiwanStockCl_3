"""v3.49.8 完整因子總表：登錄因子、研究候選、影子線、線型、盤中訊號、美股驅動都要列到；數字對得回來。"""
import csv
import json
from collections import Counter
from pathlib import Path

import yaml

from kosto import catalog as C
from kosto import extra, isignal, screens, uslink, watch
from kosto.factors import REGISTRY
from kosto.us.model import FACTOR_ZH

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config/default.yaml").read_text(encoding="utf-8"))


def _csv(p):
    with open(ROOT / p, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def test_every_factor_signal_and_line_is_listed_once():
    from kosto import kostolany  # noqa: F401
    r = C.rows()
    ids = Counter(x["id"] for x in r)
    assert max(ids.values()) == 1 and len(r) >= 330
    need = set(REGISTRY) | set(extra.NAMES) | {k for k, v in screens.SCREENS.items() if v[2] != "策略"} | {f"is_{k}" for k in isignal.LABELS} | {f"drv_{k}" for k, _ in uslink.HEAVY + uslink.INDEXES + uslink.ETFS} | {f"US_{k}" for k in FACTOR_ZH}
    assert not need - set(ids)
    assert set(C.DEF) == set(REGISTRY)
    text = json.dumps(r, ensure_ascii=False)
    missing = [it["key"] for it in watch.ITEMS if it["key"] not in text and it["key"] not in ("W3", "MH-N", "MH-D", "TILT0", "TILT5", "S5", "EQ4-C0", "ABL-G", "ABL-O")]
    assert not missing, missing
    assert all(x["定義"] and x["可用時間"] and x["狀態"] in C.STATUS and x["處理與理由"] and x["出處"] for x in r)


def test_attachment_and_review_proposals_are_present():
    ids = {x["id"] for x in C.rows()}
    assert {"kite_w1", "kite_w2", "kite_o2", "kite_b", "weekly_rebound", "tool_labels", "PRICE_ALPHA_8", "growth_hyp", "q_gp_assets", "q_cfo_assets", "q_accruals", "consensus", "branch", "sec_lending", "RMax", "ridge_gam", "cvar_opt", "no_trade_zone"} <= ids


def test_history_candidates_are_all_covered_by_a_catalog_group():
    his = [json.loads(x) for x in (ROOT / "config/history_variants.jsonl").read_text(encoding="utf-8").splitlines() if x and not x.startswith("#")]
    reg = {x["id"].split("(")[0] for x in his if "(" in x["id"]}
    assert all(k in REGISTRY for k in reg)                                                           # 用因子代號登錄的都還在
    ids = {x["id"] for x in C.rows()}
    bad = [(x["version"], x["id"]) for x in his if C.history_to_id(x["version"], x["id"]) not in ids]
    assert len(his) >= 315 and not bad                                                                # 3.49.9：每一個登錄過的版本都要對得到總表（以前只檢查因子代號，漏了三十幾項）


def test_every_scoring_or_display_list_in_the_code_is_in_the_catalog():
    """3.49.9 重新核對：程式裡會算分、會顯示給人看的清單，一項都不能少。"""
    from kosto import daily_model, market
    from kosto.composite import FAMILIES
    from kosto.watch import ITEMS
    r = C.rows()
    ids, blob = {x["id"] for x in r}, " ".join(str(v) for x in r for v in x.values())
    assert {f"stab_{k}" for k, _, _ in market.CHECKS} <= ids
    fam = {k for h, w in daily_model.PRIOR.items() if h.startswith(("台", "美")) for k in w}
    assert fam <= {x["名稱"] for x in r if x["分類"] == "每日決策（手機同步）"} and FAMILIES
    miss = [w["key"] for w in ITEMS if w["key"] not in blob]
    assert not miss


def test_effective_weights_sum_to_one_and_match_layers():
    f = _csv("docs/v3498/real/factor_health.csv")
    for h in ("short", "mid", "long"):
        w = C.effective_weights({r["factor"]: float(r["weight"] or 0) for r in f if r["h"] == h}, h, CFG)
        assert abs(sum(abs(v) for v in w.values()) - 1) < 2e-3
        assert abs(w["f_rev_rel"] - .15) < 1e-12
    assert abs(w["t_rs120"] - (.425 * .6 + .1275 * .45)) < 1e-9                                       # 長線：假說＋趨勢錨


def test_grade_is_a_rule_and_cannot_reach_nine_without_forward():
    best = {"ic_dev": .05, "t_all": 4, "ic_holdout": .04, "ic_1y": .03, "coverage": .6}
    assert C.grade("t_high252", best, 1) == (8, "只缺前瞻")
    assert C.grade("t_ind_mom", best, 1)[0] == 5 and C.grade("k_paid", best, 1)[0] == 7
    assert C.grade("t_high252", {**best, "ic_1y": -.01}, 1)[0] == 7
    assert C.grade("t_high252", {**best, "ic_dev": -.05}, 1)[0] == 4                                  # 方向錯：盲測再好也不給分
    assert C.grade("x", None, 1)[0] is None


def test_ev8_members_follow_the_rule():
    f = {r["factor"]: {k: float(v) for k, v in r.items() if k not in ("h", "factor") and v} for r in _csv("docs/v3498/real/factor_health.csv") if r["h"] == "mid"}
    top = {k for k, s in f.items() if (REGISTRY[k].direction == 1 or k.endswith("_rc11")) and C.grade(k, s, 1)[0] == 8}
    assert top == {x for fs in watch.EV8.values() for x in fs}


def test_published_table_matches_code():
    t = _csv("docs/v3500/factors/catalog.csv")
    assert {r["id"] for r in t} == {x["id"] for x in C.rows()}
    md = (ROOT / "docs/v3500/factors/FACTORS.md").read_text(encoding="utf-8")
    assert all(f"`{r['id']}`" in md for r in t)
