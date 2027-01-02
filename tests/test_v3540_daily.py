"""3.54.0 第六組：每天封存、預警、提案、事件、成本標籤、輸出。人工資料。"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import breaker as BK, gatekeeper, pricetag as PT, rc20, rc20_daily as D, rc20_events as EV, rc20_ledger as L, rc20_out as RO, rc20_weights as W
from kosto.loop import load_registry
from kosto.sources.official import BS_COLS, CF_COLS, parse_mops_table

ROOT = Path(__file__).parents[1]


# ------------------------------------------------------------------ 登錄
def test_registry_and_code_say_the_same_thing():
    reg = {r["variant_id"]: r for r in load_registry()}
    for r in D.registry_rows():
        assert reg[r["variant_id"]] == r
    assert D.allowed() == set(D.LINES)
    st = {x["id"]: x for x in gatekeeper.review(load_registry()) if x["id"] in D.LINES}
    assert {k for k, x in st.items() if x["promotable"]} == {"R20-CORE", "R20-CK", "R20-C", "R20-K", "R20-NINE", "R20-DEV", "R21-CKS", "R22-S", "R22-SM", "R22-M", "R22-L", "R22-LP", "R23-M"}        # 權重寫死、過得了上限的才有資格談升級（v3.57.0 分工線也是寫死的）
    assert all(st[k]["state"] == "unverified" for k in ("R20-OPEN", "R20-FREE", "R20-MS"))
    assert all(reg[k]["forward_start_date"] == D.since(k) and reg[k]["preregistered_at"] < reg[k]["forward_start_date"] for k in D.LINES)


def test_old_registry_rows_were_only_appended_to():
    rows = [x for x in (ROOT / "config" / "research_registry.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [json.loads(x)["variant_id"] for x in rows if not x.startswith("#")]
    i = ids.index("R20-CORE")
    assert ids[i: i + 12] == [*D.NINE, "W2.fix", "W4.fix", "RC20.grid"]                             # v3.55.0 之後只往後加
    assert set(ids[i + 12:]) == {"R21-B0R", "R21-CKS", "R21-DN", "RC21.fix", "RC21.grid", "RC21.walk", "R22-S", "R22-SM", "R22-M", "R22-L", "R22-LP", "R22-B2", "US-R7", "R23-M", "RC23.design", "RC23.unseen"}      # v3.57.0 往後加六條分工線


# ------------------------------------------------------------------ 什麼時候重跑、提案
class FakeB:
    meta = {"synthetic": False}
    days = pd.bdate_range("2026-12-01", periods=40)


def test_full_rerun_only_when_it_should():
    assert D.due({}, FakeB) == "第一次"
    p = {"h": {1: 1}, "spec": rc20.SPEC_ID, "asof": "2026-12-30", "synthetic": False}
    n = int((FakeB.days > pd.Timestamp("2026-12-30")).sum())
    assert n >= D.EVERY == 5 and D.due({**p, "asof": "2027-01-20"}, FakeB) is None and "交易日" in D.due({**p, "asof": "2026-12-05"}, FakeB)      # v3.55.0（RC21）重播從 20 日改成 5 日
    g = {"gates": {"propose": "2026-12-30", "replay": "2027-01-20"}}
    assert D.gate(g, FakeB, "propose", D.PROPOSE) is (n >= 20) and D.due({**p, **g}, FakeB) is None          # 提案仍是每 20 個交易日，兩道閘門分開
    assert D.due({**p, "spec": "old"}, FakeB) == "規格改變" and D.due({**p, "synthetic": True}, FakeB) == "資料來源改變"


def fake_out(asof="2026-12-30", ok=False):
    row = {"id": "OPEN.X", "b0r_diff": .03, "b0r_lo": -.01, "b0r_hi": .07, "why": "回撤比 B0R 深"}
    return {"asof": asof, "spec": rc20.SPEC_ID, "synthetic": False, "h": {"mid": {"rows": [row], "nested": {"嚴格：至少三年訓練": {"whole_windows": 1}}, "pbo": {"pbo": .4}, "tried": 50}}, "verdict": {"mid": {"action": "可以進入前瞻封存比較" if ok else "KEEP_CONTROL", "lead": "OPEN.X"}}}


def test_proposals_are_append_only_and_tampering_shows():
    a = D.propose(fake_out(), [])
    b = D.propose(fake_out("2027-01-28"), a)
    assert len(b) == 2 and b[0] == a[0] and D.propose(fake_out(), a) == a and D.proposals_ok(b)
    assert b[1]["h"]["mid"]["action"] == "KEEP_CONTROL" and D.propose(fake_out(ok=True), [])[0]["h"]["mid"]["action"] == "NEW_MODEL_REQUIRED"
    c = json.loads(json.dumps(b))
    c[0]["h"]["mid"]["vs_b0r"] = .5
    assert not D.proposals_ok(c) and not D.proposals_ok(b[1:])


def test_one_step_of_change_is_measured_the_way_the_rule_says():
    a = dict(W.designs("mid"))[W.ZERO]["coeff"]
    b = dict(W.designs("mid"))["C1K1X0N0"]["coeff"]
    assert D.weight_step(a, b) == pytest.approx(8.0) and D.weight_step(a, a) == 0                                      # 核心 → 主要問題要動 8 個百分點，超過單次 5：算新模型


# ------------------------------------------------------------------ 預警
def test_breaker_levels_and_not_enough_data():
    r = np.random.default_rng(0)
    good, bad = r.normal(.04, .02, 100), r.normal(-.05, .02, 100)
    assert BK.factor_state(good, .3, np.full(40, .02), "mid") == 0 and BK.factor_state(good[:20], .3, np.full(20, .02), "mid") is None
    assert BK.factor_state(bad, .8, np.full(40, -.001), "mid") == 2
    mix = np.r_[r.normal(.05, .02, 28), r.normal(-.004, .05, 12) - .01]
    assert BK.factor_state(mix, .9, np.full(40, .0005), "short") in (1, 2)
    up = np.cumprod(1 + r.normal(.001, .004, 400))
    assert BK.sleeve_state(up)["level"] == 0 and BK.sleeve_state(up[:100])["level"] is None
    crash = np.r_[up, up[-1] * np.cumprod(np.full(10, .97))]
    assert BK.sleeve_state(crash)["level"] == 3
    sf = np.r_[r.normal(.001, .0005, 40), np.full(5, .01)]
    assert "執行落差" in BK.sleeve_state(up, sf)["why"]
    assert BK.released(1, [.03] * 4) and not BK.released(1, [.03, .01, .03, .03]) and not BK.released(3, [1] * 50)


# ------------------------------------------------------------------ 事件
def test_surprise_formula_and_every_reason_to_refuse():
    x = np.linspace(-1, 1, 41)
    m = 1.4826 * .5
    assert EV.standardise(1.0, x, 0) == pytest.approx(1 / m / 6) and EV.standardise(1.0, x, 5) == pytest.approx(1 / m / 12)
    assert EV.standardise(99, x, 0) == pytest.approx(.5)
    for bad in ((1.0, x[:39], 0), (1.0, np.ones(50), 0), (1.0, x, 20), (np.nan, x, 0)):
        assert np.isnan(EV.standardise(*bad))


def test_consensus_counts_only_if_we_saw_it_before_the_announcement(tmp_path):
    f, s = tmp_path / "c.csv", tmp_path / "log.jsonl"
    assert EV.ingest_consensus(f, s)["state"] == "BLOCKED_DATA"
    f.write_text("ticker,yq,eps,as_of,source\n2330,20264,20.0,2026-12-01,me\n", encoding="utf-8")
    assert EV.ingest_consensus(f, s, "2027-01-05T09:00:00+08:00")["new"] == 1 and EV.ingest_consensus(f, s, "2027-01-06T09:00:00+08:00")["new"] == 0
    f.write_text("ticker,yq,eps,as_of,source\n2330,20264,22.0,2026-12-01,me\n", encoding="utf-8")                    # 事後補一個「據說是 12/1」的數字
    EV.ingest_consensus(f, s, "2027-01-20T09:00:00+08:00")
    rows = [json.loads(x) for x in s.read_text(encoding="utf-8").splitlines()]
    c = EV.consensus_before(rows, "2330", 20264, "2027-01-15T14:00:00+08:00")
    assert len(rows) == 2 and c["eps"] == 20.0 and EV.consensus_before(rows, "2330", 20264, "2027-01-04T14:00:00+08:00") is None
    f.write_text("ticker,eps\n1,2\n", encoding="utf-8")
    assert "缺欄位" in EV.ingest_consensus(f, s)["why"]


def test_an_event_is_one_event_no_matter_how_many_suppliers():
    a = [EV.event_row("NVDA", "財測", "https://sec.example/1", "2027-02-25", "2027-02-25", t, "2026-11-10", "年報客戶占比", 1, .8) for t in ("2330", "2382", "3017")]
    assert EV.clusters(a) == 1
    with pytest.raises(ValueError):
        EV.event_row("NVDA", "財測", "u", "2027-02-25", "2027-02-25", "2330", "2027-02-26", "事後才整理的關係", 1, .8)


# ------------------------------------------------------------------ 新的財報來源（用同版型的假網頁）
def test_balance_and_cash_flow_tables_are_read_by_name():
    h = "<table><tr><th>公司代號</th><th>公司名稱</th><th>流動資產</th><th>資產總額</th><th>非流動負債</th><th>負債總額</th><th>權益總額</th></tr><tr><td>1101</td><td>甲</td><td>1,000</td><td>5,000</td><td>500</td><td>2,000</td><td>3,000</td></tr></table>"
    f = parse_mops_table(h, 2026, 3, BS_COLS)
    assert f.iloc[0].to_dict() == {"ticker": "1101", "yq": 20263, "ca": 1e6, "assets": 5e6, "ncl": 5e5, "liab": 2e6, "equity": 3e6}
    g = parse_mops_table(h.replace("流動資產", "營業活動之淨現金流入（流出）").replace("資產總額", "投資活動之淨現金流入（流出）"), 2026, 3, CF_COLS)
    assert g.iloc[0]["cfo"] == 1e6 and g.iloc[0]["cfi"] == 5e6 and parse_mops_table("<p>改版了</p>", 2026, 3, BS_COLS).empty


# ------------------------------------------------------------------ 成本標籤
def test_price_tag_matches_the_ledger_costs():
    c = PT.cost_of(200.0, 1e8, .02, 31250.0)
    assert c["fee"] == 2 * 26 and c["tax"] == pytest.approx(93.75) and c["spread"] == pytest.approx(2 * 31250 * .5 * .5 / 200) and c["impact"] == pytest.approx(2 * 31250 * .02 * (31250 / 1e8) ** .5)
    assert PT.cost_of(200.0, 1e8, .02, 5000.0)["fee"] == 40                                                            # 小額單吃低消
    r = np.random.default_rng(0).normal(0, .02, 500)
    s = PT.swing(r, 20)
    assert s["bad"] < s["q25"] < s["q75"] and PT.swing(r[:50], 20) == {} and "二十次裡最差" in PT.line({"cost": c, "swing": s}) and PT.line(None) == ""


# ------------------------------------------------------------------ 輸出
def test_every_trial_is_written_down_including_the_ones_that_could_not_run(tmp_path):
    z = {"rows": [{"id": k, "log_yr": .1} for k in ("B0R", "0050", "CORE", *(f"RC20.{k}" for k in dict(W.designs("mid", "CKX")) if k != W.ZERO))], "blocked_designs": {"why": "BLOCKED_DATA"}}
    t = RO.trial_rows({"asof": "2026-12-30", "spec": "s", "synthetic": False, "h": {"mid": z}}, {"all": "x" * 64})
    grid = [r for r in t if r["id"].startswith("RC20.")]
    assert len(grid) == 80 and sum(r.get("state") == "BLOCKED_DATA" for r in grid) == 54


def test_independent_recompute_script_does_not_import_the_project():
    s = (ROOT / "verification" / "rc20_recompute.py").read_text(encoding="utf-8")
    assert "import kosto" not in s and "from kosto" not in s and L.MODES[0] == "base"


# ------------------------------------------------------------------ 給別人重算的兩個檔要成對
def test_evidence_survives_the_days_without_a_full_rerun(tmp_path, monkeypatch):
    """整套重跑那天：證據檔打成一包、和重算包一起公開。沒有重跑的日子：報告裡的表格要能從存下來的結果還原。"""
    import inspect
    import zipfile

    import cli
    d = tmp_path / "evidence" / "rc20"
    d.mkdir(parents=True)
    (d / "nav_mid.csv").write_text("日期,B0R\n2026-12-30,1.0\n", encoding="utf-8")
    p = RO.bundle(tmp_path)
    assert zipfile.ZipFile(p).namelist() == ["nav_mid.csv"]
    s = inspect.getsource(cli)
    assert 'publish_file(ART / "rc20_pack.npz")' in s and 'publish_file(ART / "rc20_evidence.zip")' in s
    r = (ROOT / "kosto" / "report.py").read_text(encoding="utf-8")
    assert "from .rc20_out import tables as t20" in r and 'if f"{nm}.csv" not in have' in r
