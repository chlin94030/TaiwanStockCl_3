"""v3.49.6 帳戶風控、治理、消融、資料契約、決策檔、外部時間戳、首頁文字。審查報告的表格逐格重算；其餘只用合成資料。"""
import gzip
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from kosto import account as AC
from kosto import anchor as AN
from kosto import contract as CT
from kosto import frontpage as FP
from kosto import governance as GV
from kosto import loop as LP
from kosto import r349
from kosto import sessions as SS
from kosto import watch as W
from kosto.bundle import Bundle
from kosto.config import load_config
from kosto.research import Research

ROOT = Path(__file__).resolve().parents[1]
MIX, ST = {"mid": .5, "0050": .5}, {"mid": .52125, "0050": .425}


def _load(name):
    sp = importlib.util.spec_from_file_location(name, ROOT / "verification" / f"{name}.py")
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def test_version():
    from kosto import __version__
    assert __version__ == "3.50.0"


# ================================================================ 帳戶
def test_drawdown_lock_table_every_row():
    want = {0: (20.61, 58.78, 51_519, 6_440, .62, 1.12), .05: (16.16, 67.68, 40_395, 5_049, .79, 1.29), .10: (11.21, 77.57, 28_035, 3_504, 1.14, 1.64),
            .15: (5.69, 88.62, 14_220, 1_778, 2.25, 2.75), .18: (2.05, 95.90, 5_123, 640, 6.25, 6.75), .19: (.78, 98.45, 1_941, 243, 16.49, 16.99)}
    for d, (w, c, b, s, f, t) in want.items():
        p = AC.plan(1e6, MIX, ST, AC.Rules(), d)["if_stock"]                 # v3.49.7：plan 的實際權重已併入 0050，這張表是「硬要買 8 席」的對照
        got = (p["weights"]["mid"] * 100, p["cash"] * 100, p["batch"], p["seat_avg"], p["fee_only"] * 100, p["round_trip"] * 100)
        assert got[2:4] == pytest.approx((b, s), abs=.51) and (got[0], got[1], got[4], got[5]) == pytest.approx((w, c, f, t), abs=.0051)
    assert round(AC.lock_drawdown(.20) * 100, 2) == 19.60
    assert [AC.breakeven_stock_return(x, .206076618, .206076618) * 100 for x in (.08, .12, .15)] == pytest.approx([26.5, 41.9, 53.5], abs=.1)


def test_full_precision_never_exceeds_budget_but_rounded_does():
    k = .195 / (.52125 + .425)
    assert f"{k:.9f}" == "0.206076618"
    assert k * .94625 + .005 <= .20 + 1e-15 and round(k, 4) * .94625 + .005 > .20
    r = np.random.default_rng(0)
    for _ in range(2000):
        L, d = r.uniform(.05, .5), r.uniform(0, .3)
        m = {"mid": r.uniform(.01, 1), "0050": r.uniform(0, 1)}
        q = AC.scale(m, ST, L, d)
        nav = (1 - d) * (1 - q["stress"] - (.005 if q["k"] > 0 else 0))
        assert q["stress"] >= 0 and (q["k"] == 0 or nav >= 1 - L - 1e-9)                     # 壓力真的發生，帳戶回撤仍不超過 L


def test_breaker_merges_small_accounts_and_counts_pending():
    a = AC.plan(1e6, MIX, ST)
    assert a["seats"] == 0 and "併入 0050" in a["action"]                                    # 100 萬、低消 20 元：一開始就不划算
    need = AC.min_capital(MIX, ST)
    assert 3.6e6 < need < 3.7e6
    assert AC.plan(need * 1.0001, MIX, ST)["seats"] == 4 and AC.plan(need * .999, MIX, ST)["seats"] == 0
    assert AC.plan(8e6, MIX, ST)["action"] == "照常"
    one = AC.Rules(seat_min=1 / .000855)
    assert AC.plan(1e6, MIX, ST, one, cm=AC.CostModel(min_fee_board=1, min_fee_odd=1))["seats"] == 8     # 低消 1 元的券商：100 萬可以照常
    b = AC.plan(8e6, MIX, ST, locked=1.6e6)
    assert b["overcommitted"] or b["seats"] < 8                                              # 賣不掉的部位先占額度


def test_governor_escapes_cash_lock_but_total_loss_is_bounded():
    g = AC.Governor()
    nav, out = 1.0, []
    for i in range(400):
        nav *= .985 if i < 16 else 1.0
        out.append(g.step(i, nav, uptrend=i > 100))
    st = [x["state"] for x in out]
    assert "LOCK" in st and st[-1] == "RUN" and out[-1]["exposure"] == pytest.approx((1 - .65 / nav - .005) / .195)      # v3.49.7：重設後仍受終身餘裕限制
    k = st.index("LOCK")
    assert st[k:k + 60] == ["LOCK"] * 60 and [e["event"] for e in g.log] == ["鎖定", "重設風險高點"]
    g, nav = AC.Governor(), 1.0
    for i in range(3000):                                                                     # 一路跌：每輪都重設，但累計 35% 就停用
        nav *= 1 - .01 * g.step(i, nav, True)["exposure"]
    assert g.state == "STOP" and .65 < nav < .70 and g.step(9999, nav * 2, True)["exposure"] == 0
    assert sum(e["event"] == "鎖定" for e in g.log) >= 2


def test_split_eval_separates_stock_picking_from_exposure():
    r = np.random.default_rng(4)
    b = r.normal(.0004, .01, 1000)
    s = b + .0003
    w = np.where(np.arange(1000) % 2, .2, .4)
    e = AC.split_eval(s, b, w, np.zeros(1000))
    assert e["select_log"] == pytest.approx(np.log1p(s).sum() - np.log1p(b).sum())
    assert abs(e["overlay_log"]) < .03 and e["actual_mdd"] > e["bench_mdd"]                   # 回撤變淺是因為部位小，不是擇時有用


# ================================================================ 治理
def test_power_table_and_ic_alarm_numbers():
    P = {(27, 120): (2.90, 4.15, 5.35), (27, 735): (2.90, 1.68, 2.16), (1, 735): (1.64, .95, 1.44), (50, 735): (3.09, 1.78, 2.27), (100, 735): (3.29, 1.90, 2.39)}
    for (n, t), (z, a, b) in P.items():
        x = GV.power_row(n, t)
        assert (x["z"], x["min_ir"], x["ir80"]) == pytest.approx((z, a, b), abs=.0061)
    assert GV.two_in_a_row_rate() == 3719 / 4096
    assert GV.binom_tail(12, 10) == pytest.approx(79 / 4096) and GV.scan_rate(sims=40_000) < .10
    assert GV.scan_rate(p=.8, sims=40_000) > .8
    assert GV.ic_alarm([-.01] * 11)["state"] == "樣本不足" and GV.ic_alarm([.1] * 3 + [-.01] * 9)["on"] is False and GV.ic_alarm([.1] * 2 + [-.01] * 10)["on"]
    assert LP.ic_light([{"ic": -.1}, {"ic": -.1}])["level"] == "gray" and LP.ic_light([{"ic": -.1}] * 12)["level"] == "yellow"
    assert GV.CONFIRM_K == 3 and 30 < GV.years_needed(.5) < 40


def test_nominal_weights_and_factorial_identity():
    cfg = load_config()
    n = GV.nominal
    r = lambda d: [round(v * 100, 2) for v in d.values()]                                     # noqa: E731
    assert r(n(cfg, "mid")) == [29.75, 12.75, 42.5, 15.0] and r(n(cfg, "mid", ("P",))) == [59.5, 25.5, 0, 15.0]
    assert r(n(cfg, "mid", ("O",))) == [35, 15, 50, 0] and r(n(cfg, "mid", ("X", "P"))) == [85, 0, 0, 15]      # W18 保留疊加：85／15，不是 100／0
    rng = np.random.default_rng(1)
    v = {frozenset(k): rng.normal() for k in ("", "X", "P", "O", "XP", "XO", "PO", "XPO")}
    f = GV.factorial(lambda s: v[s])
    assert sum(f["shapley"].values()) == pytest.approx(f["total"])
    add = GV.factorial(lambda s: .1 * ("X" in s) + .2 * ("P" in s) - .3 * ("O" in s))
    assert add["shapley"] == pytest.approx(add["remove_one"]) and add["shapley"] == pytest.approx(add["add_one"])


@pytest.fixture(scope="module")
def lab():
    p = ROOT / "artifacts" / "bundle.npz"
    if not p.exists():
        pytest.skip("沒有示範資料包")
    import pickle
    B, cfg = Bundle.load(p), load_config()
    with open(ROOT / "artifacts" / "results.pkl", "rb") as f:
        res = pickle.load(f)["res"]
    return B, cfg, res, Research(B, cfg, log=lambda *_: None)


def test_ablation_lines_change_exactly_one_layer(lab):
    from kosto import tournament as T
    B, cfg, res, R = lab
    for h in ("short", "mid", "long"):
        v = T.variant_of(R, h, T.base_params(cfg, h))
        cp = res["horizons"][h]["chosen_pool"]
        a = (cp["rule"], int(cp["size"]))
        W0, _ = R.schedule(*a, h, v)
        S = R.schedule(*a, h, __import__("dataclasses").replace(v, growth_blend=0., anchor=0., hyp_blend=0., overlay=False))[0][-1].astype(float)
        nm, F = GV.nominal(cfg, h), list(B.factors)

        def fixed(d):
            x = np.zeros(len(F))
            for f, k in d.items():
                if f in F:
                    x[F.index(f)] = k * (B.meta["directions"][F.index(f)] or 1)
            return x / np.abs(x).sum()
        r = cfg["research"]
        X = fixed(r["growth_hypothesis"] if v.growth_blend else r["momentum_anchor"])
        P = fixed(r["score_hypotheses"][v.hypothesis])
        O_ = fixed(r["overlay"])
        assert np.allclose(W0[-1], nm["S"] * S / np.abs(S).sum() + nm["X"] * X + nm["P"] * P + nm["O"] * O_, atol=2e-6)      # B0＝四層名目權重的精確組合
        for key, rm in GV.CELLS.items():
            W1 = W.variant(R, key, h, *a, v, W0, None)[0][-1]
            q = GV.nominal(cfg, h, rm)
            assert np.allclose(W1, q["S"] * S / np.abs(S).sum() + q["X"] * X + q["P"] * P + q["O"] * O_, atol=2e-6), (h, key)
    assert "W22" not in {i["key"] for i in W.ITEMS} and {"ABL-O", "ABL-G", "W21"} <= {i["key"] for i in W.ITEMS}
    ids = [r["variant_id"] for r in LP.load_registry()]
    assert ids.index("W22") < ids.index("W22-superseded") < ids.index("ABL-O") < ids.index("ABL-G") and len(ids) == len(set(ids))


def test_decision_file_is_recomputable_without_the_package(lab, tmp_path):
    from kosto import decisionfile as D
    B, cfg, res, R = lab
    p = D.save(D.build(R, res, cfg, {"ts": {"sealed": "2026-12-22T23:10:00+08:00"}}), tmp_path)
    V = _load("verify_decision")
    d = json.loads(gzip.open(p).read())
    r = V.check(d)
    assert r["ok"] and all(x["ok"] and x["rank_mismatch"] == 0 for x in r["horizons"].values())
    d["horizons"]["mid"]["rows"][0]["z"][0] += .5
    assert not V.check(d)["hash_ok"]
    d = json.loads(gzip.open(p).read())
    d["horizons"]["mid"]["picks"][0] = "9999"
    assert not V.check(d)["ok"]
    assert "from kosto" not in (ROOT / "verification" / "verify_decision.py").read_text(encoding="utf-8")


def test_ties_at_rank_boundaries_are_deterministic():
    tk = [f"{1000 + i}" for i in range(24)]
    s = np.linspace(1, 0, 24)
    for a, b in ((7, 8), (15, 16), (19, 20)):
        x = s.copy()
        x[b] = x[a]
        p = r349.select(x, tk, None, 8, 16)
        q = r349.select(x[::-1].copy(), tk[::-1], None, 8, 16)                                # 輸入順序顛倒，名單不變
        assert [r["ticker"] for r in p] == [r["ticker"] for r in q]
        assert [r["ticker"] for r in r349.select(x.astype(np.float32), tk, None, 8, 16)] == [r["ticker"] for r in p]


# ================================================================ 資料契約
def test_contract_examples_from_rc13():
    base = {f"A{i}" for i in range(10)}
    hist = [.02] * 60
    same = CT.judge(base, base | {"B1", "B2", "B3"}, 500, hist)
    assert (round(same["rate"], 4), round(same["delta"], 4), len(same["new"])) == (.026, .006, 3) and not same["halt"]      # 10→13 檔：2.6%、多 0.6 點
    swap = CT.judge(base, {f"C{i}" for i in range(10)}, 500, hist)
    assert swap["rate"] == .02 and round(swap["sudden"], 4) == .0204 and swap["halt"]                                          # 檔數沒變，但換了 10 檔：停發
    slow = list(np.linspace(.02, .12, 250))
    s = CT.judge(set(), {f"D{i}" for i in range(60)}, 500, slow, sudden=1.0)
    assert not s["halt"] and any("慢慢變差" in x for x in s["watch"])                                                          # 停發規則看不到的慢性惡化
    lo, hi = CT.wilson(5, 100)
    assert (round(lo, 3), round(hi, 3)) == (.022, .112)
    r = np.random.default_rng(0)
    m = np.quantile(r.standard_normal((20_000, 60)), .99, axis=1)
    assert abs(m.mean() - 2.095) < .01 and abs(m.std() - .348) < .01                                                           # p99 只用 60 點估：偏低且不穩


def test_contract_watch_runs_on_bundle(lab):
    B = lab[0]
    if any(f not in B.factors for f in r349.REQUIRED):
        pytest.skip("示範包缺因子")
    w = CT.watch(B, len(B.sig_dates) - 1)
    assert len(w) == len(r349.REQUIRED) and all(0 <= x["rate"] <= 1 for x in w)


def test_typhoon_closures_shift_every_calendar():
    for d in ("2026-07-10", "2026-10-23"):
        assert not SS.trading("TW", pd.Timestamp(d).date()) and SS.clock("TW", f"{d} 10:00")["phase"] == "休市"
    assert SS.clock("TW", "2026-10-26 10:00")["asof"] == "2026-10-22"


# ================================================================ 外部時間戳（本機自建時間戳機構走完整流程）
@pytest.mark.skipif(not shutil.which("openssl"), reason="需要 openssl")
def test_rfc3161_round_trip_with_local_tsa(tmp_path, monkeypatch):
    run = lambda *a: subprocess.run(["openssl", *a], cwd=tmp_path, check=True, capture_output=True)                        # noqa: E731
    (tmp_path / "ext").write_text("extendedKeyUsage=critical,timeStamping\nkeyUsage=critical,digitalSignature\n")
    run("req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", "ca.key", "-out", "ca.pem", "-days", "30", "-subj", "/CN=test-ca")
    run("req", "-newkey", "rsa:2048", "-nodes", "-keyout", "tsa.key", "-out", "tsa.csr", "-subj", "/CN=test-tsa")
    run("x509", "-req", "-in", "tsa.csr", "-CA", "ca.pem", "-CAkey", "ca.key", "-CAcreateserial", "-out", "tsa.pem", "-days", "30", "-extfile", "ext")
    (tmp_path / "serial").write_text("01")
    (tmp_path / "tsa.cnf").write_text("[tsa]\ndefault_tsa=t\n[t]\nserial=serial\nsigner_cert=tsa.pem\ncerts=ca.pem\nsigner_key=tsa.key\nsigner_digest=sha256\ndefault_policy=1.2.3.4\ndigests=sha256\naccuracy=secs:1\n")

    class S:
        def post(self, url, data, headers, timeout):
            assert len(data) < 200                                                                                                 # 只送雜湊，沒有內容
            (tmp_path / "q").write_bytes(data)
            run("ts", "-reply", "-config", "tsa.cnf", "-queryfile", "q", "-out", "r")

            class R:
                content = (tmp_path / "r").read_bytes()

                def raise_for_status(self):
                    return None
            return R()
    rt = AN.root("2026-12-22", {"decision": "a" * 64, "seal": "b" * 64})
    monkeypatch.delenv("KOSTO_TSA_URL", raising=False)
    assert AN.stamp(rt, tmp_path / "d0", session=S())["state"] == "未錨定"                                                     # 預設不連線
    x = AN.stamp(rt, tmp_path / "d", url="http://tsa.test", session=S())
    assert x["state"] == "已錨定" and x["at"]
    ok = lambda h: AN.verify(h, tmp_path / "d" / x["file"], tmp_path / "ca.pem", tmp_path / "tsa.pem")                      # noqa: E731
    assert ok(rt["root"]) and not ok(AN.root("2026-12-22", {"decision": "c" * 64, "seal": "b" * 64})["root"])


# ================================================================ QS 正式校準
def test_qs_formal_calibration_supports_frozen_critical_values():
    d = ROOT / "verification" / "qs"
    cal, ver, frz = (json.loads((d / f"{n}.json").read_text()) for n in ("calibration", "verification", "verification_frozen"))
    c = r349.DEFAULTS["crit"]
    assert cal["n_per_cell"] == ver["n_per_cell"] == frz["n_per_cell"] == 1_000_000 and len({cal["seed"], ver["seed"], frz["seed"]}) == 3 and len(cal["cells"]) == 12
    assert all(a <= b for a, b in zip(cal["crit"], (c["first"], c["second"], c["third"])))      # 凍結值不低於校準值 → 不改
    assert all(a <= b for a, b in zip(frz["max_reject"], (1 / 60, 1 / 40, 1 / 20)))


# ================================================================ 首頁
def test_front_page_status_and_record():
    s = FP.status("2026-12-18", "2026-12-21", "盤中")
    assert s["mode"] == "stop" and "12/18" in s["why"]
    assert FP.status("2026-12-21", "2026-12-21", "盤中", True, "", False, "最新報價是 90 秒前")["mode"] == "observe"
    assert FP.status("2026-12-21", "2026-12-21", "盤中", True, "", True)["mode"] == "review"
    e = pd.DataFrame([dict(h="short", ret=r, bench=b, matured=True) for r, b in ((.01, .02), (-.01, -.03), (.02, .01))] + [dict(h="mid", ret=.5, bench=0, matured=False)])
    r = FP.record(e)
    assert (r[0]["win_abs"], r[0]["win_rel"], r[0]["rel_but_loss"], r[1]["n"]) == (2, 2, 1, 0) and "還沒有到期" in FP.record_text(r[1])
    assert FP.same_config(load_config()) and not FP.same_config(load_config(), "mid", "long")
    o = FP.same_signal([{"date": "d", "h": "short", "picks": list("ABCD")}, {"date": "d", "h": "mid", "picks": list("ABCX")}])
    assert o["mean"] == .75


def test_docs_disclose_corrections():
    t = (ROOT / "docs" / "v3.49.6_protocol.md").read_text(encoding="utf-8")
    for s in ("不論有沒有人看", "39,975", "W22", "twstock", "前視", "4 天", "+11.11", "lastPrice"):
        assert s in t, s
