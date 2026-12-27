"""3.51.0 時鐘與帳（RC17 P0-A、P0-B、P0-E）：封存有截止時間；每一席和自己同一段時間的 0050 比；績效用封存當時的權重；判斷輸贏一律兩邊都扣成本。
前半只用 3.50.0 就有的入口，放回舊版會失敗（紀錄在 docs/v3510/red_on_3.50.0.txt）。"""
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kosto import forward as F, livecheck as LC, shadow as SH, tournament as T

D = 16


def world(late: bool = True, n=1):
    """D 天、n 檔。late＝第 6～10 天賣不掉，第 11 天才賣得掉，那一天股票與 0050 都漲 5%。"""
    days = pd.bdate_range("2026-01-05", periods=D)
    b = NS(days=days, tickers=list("ABCDEFGH"[:n]), meta={"etf_tickers": ["0050"], "etf_days": days},
           a={"R": np.zeros((D, n)), "OC": np.zeros((D, n)), "X_SELL": np.ones((D, n), bool), "BENCH": np.zeros(D), "ETF_OPEN": np.full((D, 1), 100.0), "ETF_CLOSE": np.full((D, 1), 100.0)})
    if late:
        b.a["X_SELL"][6:11] = False
        b.a["R"][11, 0] = b.a["BENCH"][11] = .05
        b.a["ETF_OPEN"][11:] = b.a["ETF_CLOSE"][11:] = 105
    return b


def lst(b, t, picks=("A",), w=(1.0,), **k):
    return {"date": str(b.days[t].date()), "h": "short", "days": 5, "picks": list(picks), "sealed": True, "w": list(w), **k}


# ---------------------------------------------------------------- P0-B 逐席時鐘
def test_a_delayed_seat_is_compared_with_0050_over_the_same_days():
    """原訂第 6 天出場、第 11 天才賣掉；五天裡兩邊都漲 5%。3.50.0 把 0050 停在第 6 天，得到 +4.70 個百分點。"""
    b = world()
    e = F.entry_returns(b, [lst(b, 0)]).iloc[0]
    assert e["net_w"] - e["bench_net"] == pytest.approx(-0.003, abs=1e-9)                      # 個股成本 0.671% − 0050 成本 0.371%
    x = LC.stock_entries(b, [lst(b, 0)]).iloc[0]
    assert x["excess"] == pytest.approx(0.0, abs=1e-12)


def test_money_locked_in_a_delayed_seat_cannot_start_a_second_list():
    b = world()
    g = F.entry_returns(b, [lst(b, 0), lst(b, 6)])
    assert len(F.independent(b, g, "net_w")["short"]) == 1                                     # 3.50.0 用名目天數，算成 2 份


def test_formal_counts_follow_the_real_exit():
    b = world()
    c = F.formal_counts(b, [lst(b, 0), lst(b, 6)]).iloc[0]
    assert c["封存且不重疊已到期（正式樣本）"] == 1


def test_an_unsettled_list_blocks_everything_after_it():
    b = world()
    b.a["X_SELL"][6:] = False                                                                 # 到最後一天都賣不掉
    g = F.entry_returns(b, [lst(b, 0), lst(b, 7)])
    assert not g["comparable"].iloc[0] and len(F.independent(b, g, "net_w")["short"]) == 1


def test_seats_leave_on_different_days_and_each_has_its_own_benchmark():
    b = world(n=2)
    b.a["X_SELL"][6:11, 1] = True                                                             # B 準時賣掉，A 延後
    from kosto import seatbook as S
    s = S.score_list(b, lst(b, 0, ("A", "B"), (.6, .4)))
    a, c = s["seats"]
    assert (a["exit"], c["exit"], a["bench"], c["bench"]) == (11, 6, pytest.approx(.05), pytest.approx(0.0))
    assert s["bench"] == pytest.approx(.6 * .05) and s["exit_i"] == 11 and s["known_i"] == 11
    w = S.windows(b, [lst(b, 0, ("A", "B"), (.6, .4))])
    assert list(w["延後天數"]) == [5, 0] and list(w["真正出場"]) == [str(b.days[11].date()), str(b.days[6].date())]


# ---------------------------------------------------------------- P0-E 封存權重、費後口徑
@pytest.mark.parametrize("w,want", [((.9, .1), .08), ((.1, .9), -.08)])
def test_scores_use_the_weights_that_were_sealed(w, want):
    """A 漲 10%、B 跌 10%。3.50.0 不管當時封存 90/10 還是 10/90，都用名次重建，得到同一個 +5%。"""
    b = world(late=False, n=2)
    b.a["R"][3] = [.10, -.10]
    e = F.entry_returns(b, [lst(b, 0, ("A", "B"), w)]).iloc[0]
    assert e["ret_w"] == pytest.approx(want, abs=1e-9)
    assert float(np.prod(1 + LC.tranche_nav(b, [lst(b, 0, ("A", "B"), w)], "short")["strat"]) - 1) == pytest.approx(want, abs=1e-9)


def test_weights_below_one_leave_cash_and_old_lists_say_they_were_rebuilt():
    from kosto import seatbook as S
    b = world(late=False, n=2)
    b.a["R"][3] = [.10, .10]
    s = S.score_list(b, lst(b, 0, ("A", "B"), (.3, .2)))
    assert s["w"][0] == pytest.approx(.05) and s["cash_weight"] == pytest.approx(.5) and s["weight_source"] == "封存"
    o = lst(b, 0, ("A", "B"))
    o.pop("w")
    assert S.score_list(b, o)["weight_source"] == "重建"
    for bad in ([.9], [.9, .9], [float("nan"), 1.0], [-.1, 1.1]):                              # 長度不對、超過 1、缺值、負的 → 不採用
        assert S.weights_of({"picks": ["A", "B"], "w": bad})[1] == "重建"


def test_every_dollar_is_accounted_for():
    from kosto import seatbook as S
    b = world(n=3)
    b.a["R"][3] = [.1, -.05, .02]
    b.a["OC"][1, 2] = np.nan                                                                  # 第三檔進場日沒有開盤 → 沒買到
    r = S.reconcile(b, [lst(b, 0, ("A", "B", "C"), (.5, .2, .2)), lst(b, 0, ("A", "B", "C"), (.5, .3, .2))])
    assert (r["對帳差"].abs() < 1e-12).all() and r["沒買到留現金"].tolist() == [.2, .2] and r["原本就是現金"].round(9).tolist() == [.1, 0]
    assert (r["買進"] + r["沒買到留現金"] + r["原本就是現金"]).round(12).eq(1).all()


def test_shadow_line_and_tilt_table_use_costs_on_both_sides():
    b = world(late=False)
    r = SH.compare(b, {"KX": {"short": [lst(b, 0)]}}, [lst(b, 0)])[0]
    v = r.get("excess_net_net", r.get("vs_0050"))
    assert v == pytest.approx(-0.003, abs=1e-9)                                               # 3.50.0 的 vs_0050 只扣個股成本，得到 −0.671%
    t = [x for x in F.tilt_table(b, [lst(b, 0)], boot=50) if x["tilt"] == "等權"][0]
    assert t.get("excess_net_net", t.get("vs_0050")) == pytest.approx(-0.003, abs=1e-9)


def test_the_front_page_judges_wins_after_costs():
    from kosto import frontpage as FP
    b = world(late=False)
    b.a["R"][3] = .005                                                                        # 漲 0.5%：扣成本前贏，扣成本後賠
    r = FP.record(F.entry_returns(b, [lst(b, 0)]))[0]
    assert r["n"] == 1 and r["win_abs"] == 0 and r["win_rel"] == 1 and r["ret"] == pytest.approx(.005 - .00671, abs=1e-9)


# ---------------------------------------------------------------- P0-A 封存截止
DAY = "2026-12-29"
ROW = {"days": 5, "latest": {"picks": [{"ticker": "A", "w": 1.0}]}}
RES = {"protocol": {"last_date": DAY}, "data_status": {"final": True}, "horizons": {"short": ROW}, "meta": {"built": "x"}}
KX = {"date": DAY, "rows": {"KX": {"since": DAY, "short": {"picks": ["A"], "w": [1.0], "days": 5}}}}


@pytest.mark.parametrize("now,ok", [("2026-12-29 22:59:59", False), ("2026-12-29 23:00:00", True), ("2026-12-30 05:00", True), ("2026-12-30 08:29:59", True), ("2026-12-30 08:30:00", False), ("2026-12-30 10:00", False)])
def test_a_list_only_counts_if_it_existed_before_the_next_trade(now, ok):
    """3.50.0 沒有截止：隔天上午 10 點補寫的名單也標成正式封存。"""
    assert bool(T.log_picks({}, RES, now=now)["picks_log"][0].get("sealed")) == ok
    assert bool(SH.seal({}, KX, RES, now=now)["KX"]["short"][0].get("sealed")) == ok


def test_the_cutoff_skips_holidays():
    """12/24（四）的名單，下一個交易日是 12/28（一）；25 日休市、26～27 日週末，都還來得及。"""
    r = {**RES, "protocol": {"last_date": "2026-12-24"}}
    assert T.log_picks({}, r, now="2026-12-27 20:00")["picks_log"][0].get("sealed")
    assert not T.log_picks({}, r, now="2026-12-28 08:31")["picks_log"][0].get("sealed")


def test_a_late_rerun_neither_becomes_official_nor_replaces_the_preview():
    a = T.log_picks({}, RES, now="2026-12-29 18:00")
    assert "sealed" not in a["picks_log"][0] and "late" not in a["picks_log"][0]
    changed = {**RES, "horizons": {"short": {"days": 5, "latest": {"picks": [{"ticker": "Z", "w": 1.0}]}}}}
    b = T.log_picks(a, changed, now="2026-12-30 10:00")
    assert [e["picks"] for e in b["picks_log"]] == [["A"]]
    c = T.log_picks({}, RES, now="2026-12-30 10:00")["picks_log"][0]
    assert c["late"] and c["at"].startswith("2026-12-30T10:00") and "sealed" not in c
    d = T.log_picks({"picks_log": [c]}, RES, now="2026-12-30 11:00")["picks_log"]
    assert len(d) == 1 and "sealed" not in d[0]


def test_every_official_seal_carries_when_where_and_a_hash():
    from kosto import sealtime as ST
    e = T.log_picks({}, RES, now="2026-12-29 23:10")["picks_log"][0]
    assert e["mkt"] == "TW" and e["at"] == "2026-12-29T23:10:00+08:00" and e["cut"] == "2026-12-30T08:30:00+08:00" and e["exec"] == "2026-12-30T09:00:00+08:00" and e["data"] == "x" and e["ver"]
    assert e["hash"] == ST.digest(e) and ST.proof(e)["ok"]
    assert ST.proof({**e, "picks": ["B"]})["kind"] == "內容被改過" and ST.proof({**e, "w": [.5]})["kind"] == "內容被改過"
    assert ST.proof({**e, "at": "2026-12-30T09:05:00+08:00"})["kind"] == "過了截止" and ST.proof({k: v for k, v in e.items() if k != "at"})["kind"] == "沒有封存時間"


def test_old_lists_without_a_time_are_kept_but_cannot_release_anything():
    from kosto import sealtime as ST
    old = {"date": "2026-12-22", "h": "mid", "days": 20, "picks": ["A"], "w": [1.0], "sealed": True}
    chain = lambda at: [{"data_asof": "2026-12-22", "role": "official", "payload": {"data_asof": "2026-12-22", "ts": {"sealed": at}, "lines": {"B0-mid": {"tickers": ["A"]}}}}]      # noqa: E731
    assert ST.formal([old]) == [] and len(ST.formal([old], chain("2026-12-22T23:20:00+08:00"))) == 1
    assert ST.formal([old], chain("2026-12-23T09:30:00+08:00")) == [] and ST.formal([{**old, "picks": ["B"]}], chain("2026-12-22T23:20:00+08:00")) == []
    a = ST.audit({"picks_log": [old], "lines": {"KX": {"mid": [T.log_picks({}, RES, now="2026-12-30 10:00")["picks_log"][0]]}}})
    assert a["可當證據"].tolist() == [False, False] and a["類別"].tolist() == ["沒有封存時間", "過了截止"]


def test_the_seal_chain_uses_the_same_window():
    from kosto import loop as LP
    assert [LP.kind_of(DAY, x) for x in ("2026-12-29 22:59", "2026-12-29 23:00", "2026-12-30 08:29", "2026-12-30 08:30")] == ["close_preview", "sealed_2300", "sealed_2300", "after_cutoff"]


def test_side_logs_record_the_time_and_late_rows_do_not_count():
    from kosto import sealtime as ST
    prev = [{"date": "2026-12-28", "h": "mid", "x": 1}, {"date": DAY, "h": "mid", "x": 2, "at": "a", "seal": "preview"}]
    same = ST.mark_new(prev, [*prev, {"date": DAY, "h": "short", "x": 3}], True, "2026-12-29 23:05")
    assert same[0] is prev[0] and "at" not in same[0] and same[2]["seal"] == "sealed"
    redo = ST.mark_new(prev, [prev[0], {"date": DAY, "h": "mid", "x": 9}], True, "2026-12-30 10:00")
    assert redo[1]["x"] == 2                                                                  # 開盤前那一筆沒有被換掉
    assert ST.mark_new([], [{"date": DAY, "h": "mid"}], True, "2026-12-30 10:00")[0]["seal"] == "late"


# ---------------------------------------------------------------- 敏感度只說明不確定，不拿來挑
def test_start_shift_and_leave_one_out_are_reported():
    b = world(late=False)
    r = np.random.default_rng(0)
    b.a["R"][:, 0] = r.normal(0, .03, D)
    s = F.seat_sensitivity(b, [lst(b, t) for t in range(9)])["short"]
    assert s["n"] == 9 and 1 < len(s["shifts"]) <= 6 and s["drop_lo"] < s["mean"] < s["drop_hi"]


def test_the_report_carries_recomputable_ledgers():
    from kosto import proofs as P
    b = world()
    out = P.build(b, {"auto": {"picks_log": [lst(b, 0), lst(b, 6)]}, "data_status": {"final": True}})
    assert set(out) == {"seal_audit.csv", "seat_windows.csv", "cash_reconcile.csv", "cap_matrix.csv", "formal_counts.csv", "start_shift.csv", "basis_contract.json", "gate_log.jsonl", "issue_log.csv", "effective_weights.csv"}
    assert not any("錯誤" in t for t in out.values() if isinstance(t, pd.DataFrame)) and out["formal_counts.csv"]["可當放行依據"].tolist() == [0]
    import importlib
    for v in P.BASIS.values():                                                                # 契約裡寫的函式真的存在
        for w in v.get("where", []) if isinstance(v, dict) else []:
            m, f = w.split(".")
            assert hasattr(importlib.import_module("kosto." + m), f), w
