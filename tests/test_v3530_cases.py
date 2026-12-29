"""3.53.0：RC18 第 10.2 節的反例（T01～T12）。每一個都是合成例，只證明規則會不會做對，不是真實驗收。
標 [舊入口] 的只用 3.52.0 就有的函式，可以放回舊版跑（結果在 docs/v3530/cases.csv）。"""
import hashlib
import itertools
import json
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kosto import capgate as G, forward as F, seatbook as S, sealtime as ST
from tests.test_v3510_clock import lst, world

TZ = "Asia/Taipei"
DAY = "2026-12-29"                                                       # 週二換股日；下一個交易日 12/30 09:00 開盤


def seal_row(day, role="official", at="23:31", **p):
    x = {"data_asof": day, "signal_date": day, "ts": {"sealed": f"{day}T{at}:00+08:00"}, "contract": {"ok": role == "official", "text": ""}, "lines": {}, "model_version": "3.53.0", **p}
    return {"seq": 1, "role": role, "data_asof": day, "payload": x, "payload_sha256": "0" * 64, "prev": "0" * 64, "link": "1" * 64}


# ---------------------------------------------------------------- T01 排程
@pytest.mark.parametrize("now,sealed,want", [("2026-12-29 23:17", False, DAY), ("2026-12-30 06:23", False, DAY), ("2026-12-29 23:47", True, ""), ("2026-12-30 07:49", False, DAY), ("2026-12-30 08:05", False, "")])
def test_t01_late_night_runs_go_only_when_the_day_is_not_sealed(now, sealed, want):                        # [舊入口]
    """換股日 23:17、隔日 06:23 資料齊了但沒封 → 執行；已經封了 → 略過；08:05 才啟動來不及，不啟動。"""
    assert ST.seal_need([seal_row(DAY)] if sealed else [], pd.Timestamp(now, tz=TZ)) == want


def test_t01_launch_limit_and_write_limit_are_two_different_clocks():
    from kosto import receipts as RC
    w = ST.window(DAY)
    assert f"{w['cut']:%H:%M}" == "08:30" and RC.LAUNCH_BY == "07:50"
    assert ST.seal_need([], w["cut"] - pd.Timedelta(minutes=40, seconds=1)) == DAY and ST.seal_need([], w["cut"] - pd.Timedelta(minutes=40)) == ""


# ---------------------------------------------------------------- T02 競態與截止
@pytest.mark.parametrize("sec,state", [(-1, "sealed"), (0, "late"), (1, "late")])
def test_t02_one_second_around_the_deadline(sec, state):                                                  # [舊入口]
    assert ST.qualify(DAY, True, ST.window(DAY)["cut"] + pd.Timedelta(seconds=sec))["state"] == state


def test_t02_the_second_run_cannot_replace_the_receipt():
    """兩個執行同時跑：第一個的收件檔留著；第二個的鏈內容不同，核對會寫出來，不會悄悄算成立。"""
    from kosto import receipts as RC
    a, b = seal_row(DAY), seal_row(DAY, at="23:55")
    got = RC.parse([{"name": RC.asset_name(DAY), "created_at": "2026-12-29T15:32:00Z", "digest": "sha256:" + hashlib.sha256(RC.pack(a)).hexdigest(), "size": 1}])
    assert RC.check([a], got)[DAY]["ok"] and not RC.check([b], got)[DAY]["ok"] and "不同" in RC.check([b], got)[DAY]["why"]
    assert RC.due([a], [{"name": RC.asset_name(DAY)}]) is None and RC.due([a], [])["data_asof"] == DAY


def test_t02_a_late_or_unreadable_receipt_is_not_proof():
    from kosto import receipts as RC
    a = seal_row(DAY)
    h = "sha256:" + hashlib.sha256(RC.pack(a)).hexdigest()
    late = RC.parse([{"name": RC.asset_name(DAY), "created_at": "2026-12-30T00:30:00Z", "digest": h}])                     # 台北 08:30:00，剛好截止
    none = RC.parse([{"name": RC.asset_name(DAY), "created_at": "2026-12-29T15:32:00Z", "digest": None}])
    assert not RC.check([a], late)[DAY]["ok"] and not RC.check([a], none)[DAY]["ok"] and not RC.check([a], [])[DAY]["ok"]


def test_t02_upload_once_never_deletes_or_overwrites(monkeypatch):
    from kosto import remote as R
    calls = []

    class Q:
        def __init__(self, code, j=None):
            self.status_code, self._j = code, j or {}

        def json(self):
            return self._j

        def raise_for_status(self):
            assert self.status_code < 400
    monkeypatch.setattr(R.requests, "get", lambda *a, **k: Q(200, {"id": 1, "upload_url": "https://u/x{?name}"}))
    monkeypatch.setattr(R.requests, "delete", lambda *a, **k: calls.append("delete"))
    codes = iter([201, 422])
    monkeypatch.setattr(R.requests, "post", lambda *a, **k: Q(next(codes)))
    assert [R.upload_once("r", "t", "seal_20261229.json", b"x", "k") for _ in range(2)] == ["ok", "exists"] and not calls


def test_t02_every_due_day_has_exactly_one_result():
    from kosto import receipts as RC
    ch = [seal_row("2026-12-18"), seal_row("2026-12-22"), seal_row("2026-12-23", "failed"), seal_row("2026-12-23", "official", "01:20"), seal_row("2026-12-24", "failed")]
    m = RC.manifest(ch, now=pd.Timestamp("2026-12-28 12:00", tz=TZ))
    r = dict(zip(m["資料日"], m["結果"]))
    assert m["資料日"].is_unique and r == {"2026-12-18": "正式", "2026-12-21": "沒有執行", "2026-12-22": "正式", "2026-12-23": "正式", "2026-12-24": "失敗"}
    assert m.set_index("資料日").loc["2026-12-21", "原因"] and RC.tally(m)["due"] == 4                    # 12/18 在功能裝好之前，不算應封


# ---------------------------------------------------------------- T03 未來資料
def test_t03_later_revisions_do_not_touch_earlier_weights_and_ranks():
    """某一天以後的營收全部改掉、股價全部改掉：那一天以前的因子、名次、權重要逐位元相同。"""
    import tempfile
    from pathlib import Path

    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.research import Research
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp())
    st = Store(d)
    write_demo(st, 100, 5, start="2018-01-02", end="2022-12-30", world=True)
    cfg = load_config(overrides={"data": {"dir": str(d)}, "research": {"start": "2019-06-01"}, "pools": {"sizes": [60], "rules": ["ADV", "MCAP"]}})
    a = build_bundle(build_panel(st), cfg, log=lambda *_: None)
    cut = pd.Timestamp(a.sig_dates[int(len(a.sig_dates) * .8)])
    P = build_panel(st)
    late = np.asarray(P.dates > cut)
    rnd = np.random.default_rng(1)
    for k, x in P.m.items():                                                                                 # 價、量、法人、融資、估值：每一個欄位截止以後全部亂改
        y = x.copy().astype(float)
        y.loc[late] = y.loc[late] * rnd.uniform(.5, 1.5, (int(late.sum()), y.shape[1]))
        P.m[k] = y.astype(x.dtypes.iloc[0]) if x.dtypes.iloc[0].kind == "f" else x
    if P.rev_m is not None:
        ym = cut.year * 100 + cut.month                                                                      # 截止當月以後才公布的營收全部改成三倍
        r = P.rev_m.astype(float).copy()
        r.loc[r.index.to_numpy() >= ym] *= 3
        P.rev_m = r
    b = build_bundle(P, cfg, log=lambda *_: None)
    n = int((pd.DatetimeIndex(a.sig_dates) <= cut).sum())
    assert n > 50 and not np.array_equal(a.a["U"][n:], b.a["U"][n:])                                           # 後面真的被改掉
    assert np.array_equal(a.a["U"][:n], b.a["U"][:n], equal_nan=True) and np.array_equal(a.a["RANKS"][:, :n], b.a["RANKS"][:, :n])
    ra, rb = Research(a, cfg), Research(b, cfg)
    ia, ib = ra.ic("ADV", 60, "mid"), rb.ic("ADV", 60, "mid")
    done = int((np.asarray(a.sig_pos) + 21 < int(a.sig_pos[n - 1])).sum())                                   # 標籤也在截止以前結清的那些
    assert np.array_equal(ia[:done], ib[:done], equal_nan=True)


# ---------------------------------------------------------------- T04 延賣
def test_t04_delay_costs_only_the_cost_difference_and_locks_the_money():                                   # [舊入口]
    b = world()
    e = F.entry_returns(b, [lst(b, 0)]).iloc[0]
    assert 100 * (e["net_w"] - e["bench_net"]) == pytest.approx(-0.30, abs=1e-6)                             # 不是 +4.70
    g = F.entry_returns(b, [lst(b, 0), lst(b, 6)])
    assert len(F.independent(b, g, "net_w")["short"]) == 1                                                   # 第 6～11 天的錢不能再用


# ---------------------------------------------------------------- T05 權重
@pytest.mark.parametrize("w,want", [((.9, .1), 8.0), ((.1, .9), -8.0)])
def test_t05_sealed_weights_decide_the_sign(w, want):                                                     # [舊入口]
    b = world(late=False, n=2)
    b.a["R"][3] = (.10, -.10)
    s = S.score_list(b, lst(b, 0, ("A", "B"), w))
    assert 100 * s["w"][0] == pytest.approx(want, abs=1e-6) and np.sign(s["w"][1]) == np.sign(want)


# ---------------------------------------------------------------- T06 未成交
@pytest.mark.parametrize("move", [.30, -.30])
def test_t06_an_unfilled_seat_stays_cash_and_is_never_swapped(move):                                      # [舊入口]
    """第一名鎖漲停買不到，名單外的 C 大漲或大跌：成績都不能受 C 影響，第一名的錢留現金。"""
    b = world(late=False, n=3)
    b.a["R"][3] = (0, .10, move)
    b.a["X_BUY"] = np.ones((len(b.days), 3), bool)
    b.a["X_BUY"][1, 0] = False
    s = S.score_list(b, lst(b, 0, ("A", "B"), (.6, .4)))
    assert [q["state"] for q in s["seats"]] == ["未成交", "可評價"] and s["unfilled"] == 1 and s["w"][0] == pytest.approx(.04, abs=1e-9)


def test_t06_a_missing_quote_is_unknown_not_unfilled():                                                   # [舊入口]
    b = world(late=False, n=1)
    s = S.score_list(b, lst(b, 0, ("A", "Z"), (.5, .5)))
    assert [q["state"] for q in s["seats"]] == ["可評價", "缺行情"] and not s["comparable"]


# ---------------------------------------------------------------- T07 匯入
def _sheet(**k):
    from kosto import weightbridge as W
    from kosto.config import load_config
    from kosto.factors import REGISTRY
    cfg = load_config()
    fx = W.fixed(cfg, "mid", list(REGISTRY))
    f = {}
    for q in fx.values():
        for a, v in q.items():
            f[a] = f.get(a, 0) + v
    f["k_paid"] = 1 - sum(map(abs, f.values()))
    t = W.bridge(cfg, "mid", f)
    return W, cfg, f, t.assign(**{**W.meta({"protocol": {"last_date": "2026-12-24"}}, "mid", cfg), **k})


def test_t07_final_weights_can_be_read_twice_without_adding_the_overlay_again():
    W, cfg, f, t = _sheet()
    a = W.read(t, "mid")
    again = W.bridge(cfg, "mid", a).assign(**W.meta({"protocol": {"last_date": "2026-12-24"}}, "mid", cfg))
    b = W.read(again, "mid")
    assert a == pytest.approx(f) and b == pytest.approx(a) and W.check(cfg, "mid", t) == []


@pytest.mark.parametrize("bad,say", [("health", "缺少欄位"), ("old", "格式版本"), ("stage", "階段"), ("h", "沒有 short"), ("twice", "出現兩次"), ("sum", "不是 1")])
def test_t07_anything_ambiguous_is_refused(bad, say):
    W, _, _, t = _sheet()
    h = "short" if bad == "h" else "mid"
    x = {"health": pd.DataFrame([{"期間": "mid", "因子": "t_rs120", "weight": .2}]), "old": t.assign(schema_version=1), "stage": t.assign(weight_stage="pre_overlay"), "h": t, "twice": pd.concat([t, t]), "sum": t.assign(最後係數=t["最後係數"] * 2)}[bad]
    with pytest.raises(ValueError, match=say):
        W.read(x, h)


# ---------------------------------------------------------------- T08 權限
def test_t08_only_one_of_729_states_opens_the_gate():
    from kosto.dossier import gate_matrix
    m = gate_matrix()
    assert len(m) == 729 and m["符合規則"].all() and (m["可新增"] > 0).sum() == 1 and m["可新增"].max() == G.PILOT
    assert not m.duplicated(subset=[zh for _, zh in __import__("kosto.dossier", fromlist=["GATES"]).GATES]).any()


def test_t08_equal_to_the_threshold_does_not_pass_and_equal_autocorrelation_does():
    """t 剛好等於門檻 → 不過；修正後自相關剛好 0.30 → 這個子條件可以過；大一點點就不過。"""
    x = np.array([.02, .01] * 6)
    k, m, s = 12, x.mean(), x.std(ddof=1)
    t = m / (s / np.sqrt(k))
    assert G.evidence(x, "mid", crit=float(np.nextafter(t, 0)))["cap"] == G.PILOT
    e = G.evidence(x, "mid", crit=float(t))
    assert e["cap"] == 0 or e["low"] > 0                                                                  # 浮點誤差以 low 為準：low ≤ 0 一定不過
    d = x - m
    rho = float((d[1:] * d[:-1]).sum() / (d ** 2).sum())
    assert G.evidence(x, "mid", crit=.1)["phi"] == pytest.approx(rho + (1 + 3 * rho) / k)
    src = __import__("inspect").getsource(G.evidence)
    assert "if phi > PHI_MAX" in src and "if low <= 0" in src


def test_t08_withdrawn_authorisation_closes_the_gate():
    from kosto.dossier import _case
    ev, kill, ctx = _case(("通過",) * 6)
    sign = [{"id": "a", "kind": "authorise", "h": "mid", "cap": .05, "stress_room": .05, "tradable": .05, "date": "2027-01-01", "until": "2027-06-30", "decision": "approve"}]
    on = G.gate("mid", ev, kill, {**ctx, "account": G.account(sign, "mid", "2027-01-04")})
    off = G.gate("mid", ev, kill, {**ctx, "account": G.account([{**sign[0], "decision": "revoke"}], "mid", "2027-01-04")})
    gone = G.gate("mid", ev, kill, {**ctx, "account": G.account(sign, "mid", "2027-07-01")})
    assert (on["addable"], off["addable"], gone["addable"]) == (.05, 0, 0)


def test_t08_three_horizons_together_stay_at_five_percent_until_the_family_threshold():
    ev = lambda fam: {"cap": .05, "n": 12, "need": 12, "used": 12, "why": "", "family": fam}              # noqa: E731
    acc = {"authorised": .05, "stress_room": .05, "tradable": .05}
    mk = lambda fam: {h: G.gate(h, ev(fam), {"state": "正常"}, {"stale": False, "final": True, "account": acc, "fills": {"n": 5, "reconciled": True}, "today": "2027-01-04"}) for h in G.H}      # noqa: E731
    assert G.total(mk(False)) == pytest.approx(.05) and G.total(mk(True)) == pytest.approx(.15)
    f = G.family_table()
    assert all(f["crit"][h] > G.crit(h) for h in G.H) and f["worst_sum"]["new"] <= .05 < f["worst_sum"]["old"]


def test_t08_a_seven_percent_approval_is_not_interpolated():
    sign = [{"id": "w", "kind": "expand", "h": "mid", "cap": .07, "stress_room": .5, "tradable": .5, "date": "2027-01-01", "until": "2027-06-30", "decision": "approve"}]
    ctx = {"stale": False, "final": True, "signoff": sign, "today": "2027-01-04", "account": {"authorised": .5, "stress_room": .5, "tradable": .5}, "fills": {"n": 60, "reconciled": True}, "robust": {str(i): True for i in range(6)}}
    ev = {"cap": .05, "n": 24, "need": 12, "used": 24, "why": "", "family": True}
    assert G.gate("mid", ev, {"state": "正常"}, ctx)["addable"] == .05
    assert G.gate("mid", ev, {"state": "正常"}, {**ctx, "signoff": [{**sign[0], "cap": .10}]})["addable"] == .10
    assert G.gate("mid", {**ev, "family": False}, {"state": "正常"}, {**ctx, "signoff": [{**sign[0], "cap": .10}]})["addable"] == .05


# ---------------------------------------------------------------- T09 候選限制
def test_t09_renaming_does_not_bypass_the_limits():                                                       # [舊入口]
    from kosto.gatekeeper import check, review
    from kosto.loop import load_registry
    reg = [r for r in load_registry() if r.get("kind") == "line"]
    w = {"mid": {"t_high252": 1.0}}
    x = check({"variant_id": "NEW-NAME", "kind": "line", "counts_toward_N": True, "preregistered_at": "2027-01-01", "forward_start_date": "2027-01-01", "weights": w})
    assert not x["promotable"]                                                                            # 照展開後的成員檢查，不是看名字
    twice = review([reg[0], {**reg[0], "doc": "改過的規格"}])
    assert twice[-1]["state"] == "blocked" and "新代號" in twice[-1]["why"]
    dead = check({"variant_id": "B9", "rebirth_of": "B0", "kind": "line", "counts_toward_N": True, "preregistered_at": "2027-02-01"}, {"B0": {"at": "2027-01-04", "lists": {"mid": 0}}})
    assert dead["state"] == "blocked"


# ---------------------------------------------------------------- T10 說明層
def test_t10_the_explanation_layer_cannot_change_the_model():
    """選股、權重、回測的程式不准引用說明層；說明層的貢獻加總就是模型分數。"""
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "kosto"
    for f in ("research", "backtest", "optimize", "bundle", "factors", "universe", "shadow", "watch", "tournament", "seatbook", "forward", "capgate"):
        src = (root / f"{f}.py").read_text(encoding="utf-8")
        assert not any(w in src for w in ("import facets", "import deck", "import mint", "from .facets", "from .deck")), f


def test_t10_contribution_and_position_are_reported_apart():
    from kosto import facets as FA
    det = [{"factor": "t_rs120", "contrib": .12}, {"factor": "t_high252", "contrib": .05}, {"factor": "f_rev_rel", "contrib": -.06}, {"factor": "f_size", "contrib": .01}, {"factor": "t_lowidio", "contrib": -.02}]
    p = FA.points(det)
    assert p["total"] == pytest.approx(100 * sum(d["contrib"] for d in det)) and p["fund"] == pytest.approx(-6) and p["chip"] == 0 and p["size"] == pytest.approx(1)
    assert "扣分" in FA.conflict("fund", 92, p["fund"]) and FA.conflict("tech", 92, p["tech"]) == "" and "有加分" in FA.conflict("tech", 12, p["tech"])


# ---------------------------------------------------------------- T12 對帳
def test_t12_five_parts_and_the_direct_number_agree_to_a_billionth():
    from kosto.dossier import seat_ledger
    b = world(late=True, n=4)
    r = np.random.default_rng(3)
    b.a["R"][:] = r.normal(0, .02, b.a["R"].shape)
    b.a["X_BUY"] = np.ones((len(b.days), 4), bool)
    b.a["X_BUY"][1, 1] = False
    b.meta |= {"sectors": ["甲", "甲", "乙", "乙"], "rules": ["ADV"]}
    b.sig_dates, b.sig_pos = b.days, np.arange(len(b.days))
    b.a["RANKS"] = np.tile(np.arange(1, 5), (1, len(b.days), 1))
    b.a["TRADE"] = np.ones((len(b.days), 4), bool)
    t = seat_ledger(b, [lst(b, 0, ("A", "B", "C"), (.5, .3, .2))], {"horizons": {"short": {"chosen_pool": {"rule": "ADV", "size": 4}}}})
    assert len(t) == 3 and t["對帳差"].abs().max() < 1e-9 and (t["狀態"] == "未成交").sum() == 1


def test_t12_the_three_benchmarks_are_explained_by_the_window():
    """帳戶日曆、已到期名單、整份持有 0050 三種比較，差別只來自開批與出場時間。"""
    from kosto.bridges import buy_hold, nav_bridge
    b = world(late=False)
    b.a["R"][:, 0] = np.random.default_rng(5).normal(0, .01, len(b.days))
    b.a["BENCH"][3] = .04
    b.a["ETF_OPEN"][4:] = b.a["ETF_CLOSE"][4:] = 104
    b.a["ETF_CLOSE"][3] = 104
    t = nav_bridge(b, [lst(b, 0), lst(b, 5)]).set_index("期間").loc["short"]
    assert t["配對0050費後"] - t["固定0050費後"] == pytest.approx(t["配對減固定"], abs=1e-12)
    assert t["帳戶費後"] - t["配對0050費後"] == pytest.approx(t["帳戶差"], abs=1e-12)
    assert buy_hold(b, b.days[1], b.days[-1])["gross"] == pytest.approx(.04, abs=1e-9)


def test_the_market_part_splits_into_tsmc_and_the_rest():
    """「一般股與 0050」＝台積電一檔＋其他成分股；相加等於原來那一塊。台積電大漲而別人不動時，差別全部算在台積電那一塊。"""
    from kosto import lagwhy as LW
    b = world(late=False, n=4)
    b.tickers = ["2330", "A", "B", "C"]
    b.a["R"][3, 0], b.a["BENCH"][3] = .10, .05
    b.a["ETF_OPEN"][4:] = b.a["ETF_CLOSE"][4:] = 105
    b.a["ETF_CLOSE"][3] = 105
    b.meta |= {"sectors": ["甲", "乙", "乙", "乙"], "rules": ["ADV"]}
    b.sig_dates, b.sig_pos = b.days, np.arange(len(b.days))
    n = len(b.days)
    b.a["RANKS"], b.a["TRADE"], b.a["MCAP"] = np.tile(np.array([[0, 1, 2, 3]]), (1, n, 1)), np.ones((n, 4), bool), np.tile([50., 25., 15., 10.], (n, 1))
    log, pools = [lst(b, 0, ("A", "B"), (.5, .5))], {"short": ("ADV", 3)}
    t, p = LW.heavy(b, log, pools).iloc[0], LW.table(b, log, pools).iloc[0]
    assert t["台積電占比"] == pytest.approx(.5) and t["合計"] == pytest.approx(p["一般股與 0050"], abs=1e-12)
    assert t["台積電一檔"] == pytest.approx(-.05, abs=1e-9) and t["其他成分股"] == pytest.approx(0, abs=1e-9)


def test_the_dossier_lists_every_file_the_review_asked_for():
    from kosto import dossier as D
    b = world(late=False)
    b.sig_dates, b.sig_pos = b.days, np.arange(len(b.days))
    out = D.files(b, {"auto": {"picks_log": [lst(b, 0)]}, "horizons": {}}, {h: G.gate(h, G.evidence([], h), None, {}) for h in G.H})
    assert set(out) == {"seal_manifest.csv", "seal_audit.json", "pit_lineage.csv", "orders.csv", "seat_ledger.csv", "nav_bridge.csv", "benchmark_split.csv", "calendar.csv", "unfilled.csv", "gate_matrix.csv", "decision_log.jsonl", "factor_evidence.csv", "shadow_registry.csv", "gate_power.csv", "protocol.json"}
    assert not [k for k, v in out.items() if isinstance(v, pd.DataFrame) and "錯誤" in v]
    log = [json.loads(x) for x in out["decision_log.jsonl"].splitlines()]
    assert len(log) == 3 and all(x["addable"] == 0 and x["new_orders"] == 0 and len(x["steps"]) == 6 for x in log)
    p = out["pit_lineage.csv"].set_index("因子")
    assert len(p) == 73 and "有前視" in p.loc["f_rev_rel", "時點狀態"] and p.loc["t_rs120", "時點狀態"] == "成立"


def test_a_line_that_has_not_started_does_not_break_the_registry():
    """KX、Q-EQ 剛登錄時沒有任何一天的數字：整張表不能因此算不出來。"""
    from kosto.dossier import shadow_registry
    from kosto.loop import load_registry
    r = {"key": "KX", "name": "x", "h": "mid", "pool": "P", "days": 0, "first": None, "last": None, "ret_var": None, "ret_base": None, "ret_0050": None, "d_ret": None, "d_mdd": None, "status_zh": "還沒開始"}
    t = shadow_registry({"watch": {"rows": [r, {**r, "key": "W2", "days": 5, "first": "2026-12-01", "last": "2026-12-07", "ret_var": .02, "ret_base": .01, "ret_0050": .005}]}}, load_registry())
    assert t["鍵"].is_unique and "還沒開始" in t["鍵"][0] and pd.isna(t["比0050"][0]) and t["比0050"][1] == pytest.approx(.015)


def test_gate_power_reports_the_family_rate_not_only_one_horizon():
    from kosto.dossier import gate_power
    t = gate_power()
    one, fam = t[(t["範圍"] == "中線") & (t["自相關"] == .3)].iloc[0], t[(t["範圍"] == "三個期間至少一個誤放") & (t["自相關"] == .3)].iloc[0]
    assert one["全部檢查點誤放"] < .05 < fam["全部檢查點誤放"] <= fam["全部95%上"] and one["單次95%下"] < one["單次誤放"] < one["單次95%上"]
    assert list(itertools.islice(t["範圍"], 3)) == ["短線", "中線", "長線"] and NS


# ------------------------------------------------------------------ 首屏的句子和成績表同一種口徑
def test_the_headline_and_the_table_use_the_same_cost_basis():
    import inspect
    from pathlib import Path

    from kosto import livecheck as LC
    d = pd.bdate_range("2026-12-01", periods=6)
    nv = LC.nav_stats(pd.DataFrame({"strat": [-.004] * 6, "bench": [.002] * 6, "net": [-.005] * 6, "equal": [0.0] * 6}, index=d))
    m, b = LC.net_pair(nv)
    assert m == pytest.approx(.995 ** 6 - 1) and b == pytest.approx(1.002 ** 6 * (1 - LC.BUY_0050) - 1)          # 兩邊都扣成本
    assert m - b == pytest.approx(nv["excess_net"], abs=1e-12) and abs((m - nv["bench"]) - (m - b)) > .001         # 3.52.0 的表格拿沒扣成本的 0050 比，差了 0.14 點
    assert LC.net_pair({"ret": .01, "bench": .02}) == (.01, .02) and LC.net_pair({}) is None and LC.net_pair(None) is None
    src = (Path(LC.__file__).parents[1] / "app.py").read_text(encoding="utf-8")
    for f in ("def record_line", "def tile_live"):
        body = src.split(f, 1)[1].split("\ndef ", 1)[0]
        assert "LC.net_pair" in body and '.get("bench")' not in body
    assert "扣買進成本" in inspect.getsource(LC.verdict) and np.isfinite(b)


def test_the_review_pack_hash_check_separates_removed_from_changed(tmp_path, monkeypatch):
    """精簡審查包：說明裡列出來、真的不在的檔不算不符；被改過的、沒列出來卻不見的，一定要抓到。"""
    import importlib.util
    from pathlib import Path
    sp = importlib.util.spec_from_file_location("rep", Path(__file__).parents[1] / "verification" / "reproduce.py")
    R = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(R)
    monkeypatch.setattr(R, "ROOT", tmp_path)
    H = lambda b: hashlib.sha256(b).hexdigest()      # noqa: E731
    (tmp_path / "a.py").write_bytes(b"a")
    (tmp_path / "SHA256SUMS.txt").write_text(f"{H(b'a')}  a.py\n{H(b'x')}  old.png\n", encoding="utf-8")
    assert not R.sums()[0] and "old.png" in R.sums()[1]                                    # 沒有說明就是不見了
    (tmp_path / "審查包說明.md").write_text("# 說明\n\n拿掉的檔：\n\n- old.png\n- a.py\n", encoding="utf-8")
    ok, note = R.sums()
    assert ok and "1 個檔案相符，0 個不符；1 個" in note
    (tmp_path / "a.py").write_bytes(b"b")                                                  # 列在說明裡也不能拿來遮住被改過的檔
    assert not R.sums()[0]
