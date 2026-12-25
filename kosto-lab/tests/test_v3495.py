"""v3.49.5：依 RC12（兩份同儕評分 51／100）修正。全部是新測試；3.49.4 的三個斷言依 RC12 明確推翻而修訂（見 docs/v3.49.5_protocol.md 第 9 節）。
外部價格只用 RC12 第 12 頁列出的公開參考價（2330、0050 2026-12 月開盤參考價與 2330 第二季配息）；注入的事件（部分成交、跌停鎖住）都標明是情境。"""
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from kosto import feeds as FD
from kosto import forward
from kosto import intraday as IDY
from kosto import ledger as LG
from kosto import quote_guard as QG
from kosto import quotehub as QH
from kosto import quoteverdict as QV
from kosto import r349
from kosto import structure as SX

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")
TZ = "Asia/Taipei"


def ep(s):
    return float(pd.Timestamp(s).tz_localize(TZ).timestamp())


# ================================================================ 1. RC12 數字重算（同一份公式，結果一致）
def test_rc12_cases_a_b_reproduced():
    a = (LG.gross_return(2110, 1980, 7.00000137), LG.ratio_return(2110, 1980, 7.00000137), LG.ratio_return(90.15, 84.10, etf=True))
    b = (LG.gross_return(2010, 2155), LG.ratio_return(2010, 2155), LG.ratio_return(87.45, 92.65, etf=True))
    assert [round(x * 100, 3) for x in a] == [-5.829, -6.458, -7.057] and round((a[1] - a[2]) * 100, 3) == 0.598
    assert [round(x * 100, 3) for x in b] == [7.214, 6.496, 5.554] and round((b[1] - b[2]) * 100, 3) == 0.942
    a2 = LG.ratio_return(2110, 1980, 7.00000137, slip_mult=2) - LG.ratio_return(90.15, 84.10, etf=True, slip_mult=2)
    b2 = LG.ratio_return(2010, 2155, slip_mult=2) - LG.ratio_return(87.45, 92.65, etf=True, slip_mult=2)
    assert round(a2 * 100, 3) == 0.505 and round(b2 * 100, 3) == 0.835
    assert round((LG.gross_return(2110, 1980, 7.00000137) - LG.gross_return(2110, 1980)) * 100, 3) == 0.332     # 少算股息差 0.332 點


def test_rc12_batch_cost_and_account_caps():
    rows = [(LG.batch_cost(1_000_000 * s / 4)) for s in (1.0, 0.5, 0.2061)]
    assert [round(r["rate"] * 100, 3) for r in rows] == [0.679, 0.756, 1.121] and [r["min_fee_seats"] for r in rows] == [2, 7, 8]
    assert abs(rows[0]["breakeven"] - 23392) < 1
    mdd = {"mid": 0.417, "0050": 0.34}
    k4 = r349.fit_mix_to_L({"mid": 0.5, "0050": 0.5}, 0.20, mdd)
    k4d = r349.fit_mix_to_L({"mid": 0.5, "0050": 0.5}, 0.20, mdd, d=0.15)
    only = r349.fit_mix_to_L({"mid": 1.0}, 0.20, mdd)
    assert round(k4["needed_L"] * 100, 4) == 47.8125
    assert [round(k4["mix"][k] * 100, 2) for k in ("mid", "0050", "cash")] == [20.61, 20.61, 58.78]
    assert [round(k4d["mix"][k] * 100, 2) for k in ("mid", "0050", "cash")] == [5.69, 5.69, 88.62]
    assert round(only["mix"]["mid"] * 100, 2) == 37.41


def test_fit_order_size_iterates_costs_and_lots():
    cm = LG.CostModel()
    o = LG.fit_order_size(51_519 * 0.1875, 2110.0, cm)                                # 第一席、20.61% 情境：買得起幾股零股
    assert o["shares"] == 4 and o["total"] <= 51_519 * 0.1875 and o["fee"] == 20       # 觸低消
    assert LG.fit_order_size(1_000_000, 2110.0, cm, odd_lot=False)["shares"] == 0       # 整股買不起一張
    big = LG.fit_order_size(3_000_000, 2110.0, cm, odd_lot=False)
    assert big["shares"] == 1000 and big["total"] <= 3_000_000


# ================================================================ 2. 完整個案
# v3.49.6 修訂：這一節原本測 ledger.Ledger／ledger.replay。RC13 與另一份審查指出它們的行為是錯的（賣款當天變現金、入金移到期初算報酬、
# 用未發生的開盤價定股數、從價格倒推股息、漲停前一檔就當鎖死），兩者已移除；同一個個案改由 tests/test_v3496_books.py 用新帳本重做，
# 逐日數字對 RC13 第 4 頁。這裡保留「舊介面已不存在」的檢查，避免有人再接回去。
def test_rejected_ledger_and_replay_are_gone():
    assert not hasattr(LG, "Ledger") and not hasattr(LG, "replay") and not (ROOT / "scripts" / "replay_b1b.py").exists()


# ================================================================ 3. 報價判斷（RC12 p.9 的五個情境）
NOW = "2026-12-21 09:50:00"


def test_rc12_p9_five_cases():
    # ① 前次成功 09:01:23，只有 09:30 分 K → 現價留空、僅圖表
    assert QV.verdict(None, NOW, session=True, delayed_only=True)["state"] == "blank"
    # ② 09:49:59 收到快照，成交仍是 09:01:23 → 停操作提示（逾 120 秒：主欄留空、另列時間）
    q2 = {"src": "trade", "price": 1500, "date": "20261221", "time": "09:01:23", "trade_ts": ep("2026-12-21 09:01:23"),
          "vendor_ts": ep("2026-12-21 09:49:59"), "recv_ts": ep("2026-12-21 09:49:59")}
    v2 = QV.verdict(q2, NOW, session=True)
    assert v2["state"] == "thin" and v2["trade_state"] == "NO_NEW_TRADE" and not v2["show_price"] and 2900 < v2["ages"]["trade"] < 2920
    # ③ 只有試撮或缺成交時間 → 停操作提示，不得以收件時間補成交
    q3 = {"src": "pz", "price": 1500, "date": "20261221", "time": "09:49:59", "recv_ts": ep("2026-12-21 09:49:59")}
    v3 = QV.verdict(q3, NOW, session=True)
    assert v3["state"] == "no_action" and v3["ages"]["trade"] is None and any("時間未明" in x for x in v3["reasons"])
    assert QV.verdict(dict(q3, src="trade", trial=True, trade_ts=ep("2026-12-21 09:49:58"), vendor_ts=ep("2026-12-21 09:49:59")),
                      NOW, session=True)["state"] == "no_action"
    # ④ 兩來源同一成交事件但價格不符 → 隔離
    rows = [{"ticker": "2330", "date": "20261221", "time": "09:49:56", "serial": "123", "price": 1500.0},
            {"ticker": "2330", "date": "20261221", "time": "09:49:56", "serial": "123", "price": 1505.0}]
    assert QV.same_event_conflict(rows) and not QV.same_event_conflict([dict(r, serial=None) for r in rows])   # 沒序號＝不可比
    assert QV.verdict({**rows[0], "src": "trade", "conflict": True}, NOW, session=True)["state"] == "conflict"
    # ⑤ 09:49:56 成交、58 更新、59 到 → 可人工複核（列出三個年齡）
    q5 = {"src": "trade", "price": 1500, "bid": 1495, "ask": 1500, "trade_ts": ep("2026-12-21 09:49:56"), "vendor_ts": ep("2026-12-21 09:49:58"),
          "recv_ts": ep("2026-12-21 09:49:59")}
    v5 = QV.verdict(q5, NOW, session=True)
    assert v5["state"] == "review" and [round(v5["ages"][k]) for k in ("trade", "vendor", "recv")] == [4, 2, 1]
    # 10 分鐘以上：事故
    assert QV.verdict(dict(q5, recv_ts=ep("2026-12-21 09:39:00")), NOW, session=True)["state"] == "incident"


def test_best_quote_uses_same_verdict_and_blanks():
    # v3.49.6 修訂：成交時間要有來源（trade_ts），不再從 time 欄推；可複核需雙邊報價
    q = {"src": "trade", "price": 1500.0, "prev": 1490.0, "date": "20261221", "time": "09:49:56", "age": 3.0, "bid": 1495.0, "ask": 1500.0,
         "trade_ts": ep("2026-12-21 09:46:00"), "vendor_ts": ep("2026-12-21 09:49:56")}
    b = IDY.best_quote(q, None, 1490.0, 0.0, "2026-12-18", today="2026-12-21 09:50:00")
    assert b["verdict"] == "thin" and np.isnan(b["px"]) and b["px_last"] == 1500.0 and "09:46:00" in b["label"] and not b["live"]
    q_ok = dict(q, trade_ts=ep("2026-12-21 09:49:30"))
    b2 = IDY.best_quote(q_ok, None, 1490.0, 0.0, "2026-12-18", today="2026-12-21 09:50:00")
    assert b2["verdict"] == "review" and b2["live"] and b2["px"] == 1500.0
    b3 = IDY.best_quote(dict(q_ok, age=25.0), None, 1490.0, 0.0, "2026-12-18", today="2026-12-21 09:50:00")
    assert b3["verdict"] == "no_action" and not b3["live"] and b3["px"] == 1500.0                       # 收件逾 20 秒：顯示但不給操作


def test_merge_live_old_quote_does_not_patch_high_low_beyond_trade():
    t = pd.date_range("2026-12-21 09:00", "2026-12-21 09:30", freq="1min")
    d = {"t": t, "v": np.linspace(1495, 1501, len(t)), "vol": np.ones(len(t)), "prev": 1490.0, "last": 1501.0, "high": 1501.0, "low": 1495.0,
         "open": 1495.0, "date": t[0].date(), "time": t[-1], "start": t[0], "end": t[0] + pd.Timedelta(hours=4.5)}
    m = IDY.merge_live(d, {"price": 1480.0, "src": "trade", "time": "09:01:00", "date": "20261221", "prev": 1490.0},
                       now=pd.Timestamp("2026-12-21 09:50"))
    assert m["last"] == 1501.0


# ================================================================ 4. 來源：Yahoo 預設關閉、Retry-After、逐檔逾期才補、成交時間比較
def test_feeds_default_off_and_retry_after():
    assert [f.name for f in FD.make_feeds(None)] == [] and [f.name for f in FD.make_feeds("k")] == ["fugle"]

    class R:
        status_code, headers, text = 429, {"Retry-After": "600"}, ""
    with pytest.raises(FD.FeedError) as e:
        FD.check_response(R(), "x")
    assert e.value.retry_after == 600.0
    clk = SimpleNamespace(t=1000.0)
    f = FD.Feed("fugle", lambda chs: (_ for _ in ()).throw(e.value), batch=8, snapshot=True, clock=lambda: clk.t)
    assert f.run(["tse_2330.tw"]) is None and 599 < f.health()["blocked_for"] <= 600                 # 照伺服器要求等 600 秒（不是 30）


def test_hub_per_symbol_fallback_and_trade_time_pick():
    t = {"now": ep("2026-12-21 10:00:00")}
    clk = lambda: t["now"]                                                              # noqa: E731

    vol = iter(range(1000, 9999, 10))

    def mis(chs):                                                                       # 證交所只回 2330，6488 沒回（個別標的逾期）；v3.49.6 補累計量與快照時間
        return pd.DataFrame([{"ticker": "2330", "price": 1500.0, "src": "trade", "prev": 1490.0, "time": "09:59:59", "date": "20261221",
                              "volume": next(vol), "vendor_ts": clk() - 1}])
    calls = []

    def fug(chs):
        calls.append(list(chs))
        return pd.DataFrame([{"ticker": "6488", "price": 520.0, "src": "fugle", "prev": 515.0, "time": "09:59:58", "date": "20261221",
                              "trade_ts": ep("2026-12-21 09:59:58"), "vendor_ts": ep("2026-12-21 09:59:59")}])
    alt = FD.Feed("fugle", fug, batch=8, snapshot=True, clock=clk)
    hub = QH.QuoteHub(mis, clock=clk, alts=[alt], live_fn=lambda: True)
    chs = ["tse_2330.tw", "otc_6488.tw"]
    hub.request(chs)
    hub.tick()
    t["now"] += 6
    hub.tick()                                                                          # 第二次快照：累計量增加，才推得出成交時間
    t["now"] += 31
    hub.request(chs)
    assert hub.alt_tick() == 1 and calls[-1][0] == "otc_6488.tw"                       # 逾期最久（從沒拿到）的先補
    df = hub.get(chs).set_index("ticker")
    assert df.loc["6488", "feed"] == "fugle" and df.loc["2330", "feed"] == "twse" and "_ch" in df
    # 同一檔兩個來源：比成交時間（09:59:58 富果 vs 證交所保守推定 09:59:59）→ 取證交所；不拿收件時間比
    hub.alt_cache["fugle"]["tse_2330.tw"] = {"ticker": "2330", "price": 1499.0, "src": "fugle", "time": "09:59:58", "date": "20261221",
                                            "trade_ts": ep("2026-12-21 09:59:58"), "_ts": t["now"]}
    assert hub.get(["tse_2330.tw"]).iloc[0]["feed"] == "twse"


# ================================================================ 5. 報價品質監測
def test_quote_guard_grid_metrics_refs_and_gaps():
    assert QG.grid("2026-12-19") == [] and len(QG.grid("2026-12-21")) == 270                           # 週六沒有格；週一 270 格（每分鐘）
    m = QG.Monitor()
    now = ep("2026-12-21 10:00:00")
    rows = [{"_ch": "tse_2330.tw", "ticker": "2330", "src": "trade", "price": 1500.0, "date": "20261221", "time": "09:59:58",
             "trade_ts": now - 2, "vendor_ts": now - 2, "recv_ts": now - 1, "bid": 1495.0, "ask": 1500.0},
            {"_ch": "tse_2317.tw", "ticker": "2317", "src": "trade", "price": 210.0, "date": "20261221", "time": "09:55:00",
             "trade_ts": now - 300, "vendor_ts": now - 2, "recv_ts": now - 1}]
    m.record(now, rows, ["tse_2330.tw", "tse_2317.tw", "tse_1301.tw"])
    met = QG.metrics(m.frame(), scheduled=6, refs=pd.DataFrame([{"ticker": "2330", "date": "20261221", "time": "09:59:58", "price": 1500.5}]))
    assert met["availability"] == pytest.approx(1 / 6) and met["cats"]["缺報"] == 1 and "false_lit" not in met       # v3.49.6 誤亮改由獨立稽核重算
    assert met["cats"]["缺格（程序未執行）"] == 3 and met["ref"]["matched"] == 1 and abs(met["ref"]["bp_p50"] - 3.33) < 0.01
    g = QG.grid("2026-12-21")
    assert QG.grid_gaps([g[0], g[1]], g[:3]) == 1 and QG.grid_gaps([], g[:3]) == 3


def test_threshold_replay_tradeoff():
    """v3.49.6 修訂：原表只看成交 60 秒、漏了快照 20 秒，結論不成立（RC13 第 6 頁）。改測精確容量式；完整數字在 test_v3496_quotes.py。"""
    assert not hasattr(QG, "replay_thresholds") and QG.capacity(40) == 0.4 and QG.capacity(16) == 1.0


# ================================================================ 6. 結構、前瞻對帳、權重防呆
def test_structure_numbers_match_rc12():
    w = SX.seat_weights(8)
    assert round(w[:3].sum() * 100, 2) == 50.89 and round(SX.effective_n(w), 2) == 7.23 and round(SX.effective_n(w, 0.7), 2) == 1.35
    sm = SX.concentration({"t_rs120": .1892, "t_mom120x20": .1241, "t_high252": .0987, "f_rev_rel": .15}, .2975)
    lg = SX.concentration({"t_rs120": .3124, "t_mom120x20": .1445, "t_high252": .0956, "f_rev_rel": .15}, .2975)
    assert round(sm["momentum_fixed"] * 100, 2) == 41.20 and round(sm["upper_if_estimated_all_momentum"] * 100, 2) == 70.95
    assert round(lg["momentum_fixed"] * 100, 2) == 55.25 and round(lg["upper_if_estimated_all_momentum"] * 100, 2) == 85.00
    log = [{"date": "2026-12-18", "h": "short", "picks": list("ABCDEFGH")}, {"date": "2026-12-18", "h": "mid", "picks": list("ABCDWXYZ")}]
    ov = SX.list_overlap(log)
    assert ov["overlap_mean"] == 0.5 and ov["weight_overlap_mean"] == pytest.approx(w[:4].sum())
    rel = pd.Series([0.05, 0.04, 0.03, -0.01, -0.02, 0.06, -0.03, -0.04, 0.02, -0.05], index=pd.bdate_range("2026-01-01", periods=10))
    dd = SX.day_dependence(rel, 5)
    assert dd["cum"] > 0 and dd["cum_without_best"] < 0 and dd["sign_flips"] and len(dd["months"]) == 1


def test_formal_counts_separate_lists_batches_and_independent():
    days = pd.bdate_range("2026-10-30", periods=40)
    B = SimpleNamespace(days=days)
    log = [{"date": str(d.date()), "h": "mid", "days": 20, "picks": ["A"], **({"sealed": True} if i >= 5 else {})}
           for i, d in enumerate(days[:7])]
    fc = forward.formal_counts(B, log).iloc[0]
    assert fc["每日名單"] == 7 and fc["已到期"] == 7 and fc["不重疊已到期"] == 1 and fc["封存且不重疊已到期（正式樣本）"] == 1
    assert fc["輪動批次"] <= 2                                                                         # RC12：7 份每日名單 ≠ 7 個獨立證據


def test_shrink_weights_zero_signal_branch():
    w, g = r349.shrink_weights([-0.1, -0.2, 0.0, -0.3], [0.1, 0.1, 0.1, 0.1])
    assert g == 0.0 and np.all(np.isfinite(w))                                         # S＝0 先分支，不除以零


# ================================================================ 7. 接線
def test_app_wiring_v3495():
    for s in ("def research_stale", "研究資料過期，名單可能不是最新", "def monitor_section", "def structure_section", "def evidence_legend",
              "研究排名＝相對強弱，不是成交結果", "formal_counts(B, log)", "quote_hub().monitor.frame()"):
        assert s in APP, s
    src = (ROOT / "kosto" / "quotehub.py").read_text(encoding="utf-8")
    assert "self.observe()" in src and "def _pick" in src
    assert QH.MAX_REQ == 2 and QH.WINDOW == 6.0 and QH.BATCH == 80                     # RC12 Q6：沒有證據就不改 80 檔


def test_version():
    from kosto import __version__
    assert __version__ == "3.50.0"


def test_single_change_experiments_w21_w22():
    from kosto import watch as W
    from kosto.research import Variant
    it = {i["key"]: i for i in W.ITEMS}
    assert it["W21"]["since"] == "2026-12-22" and it["ABL-O"]["since"] == "2026-12-23" and it["W21"]["wait_since"] and it["ABL-O"]["wait_since"]

    class FakeR:
        def __init__(self):
            self.B = SimpleNamespace(factors=["t_rs120", "f_rev_rel"])
            self.cfg = {"research": {"overlay": {"f_rev_rel": 0.15}}}
            self.calls = []

        def schedule(self, rule, size, h, v):
            self.calls.append(v)
            return [np.ones(2, np.float32) / 2], None
    R = FakeR()
    v = Variant("B0", mode="sparse", hyp_blend=0.5, growth_blend=0.25, anchor=0.2)
    W.variant(R, "W21", "mid", "r", 30, v, [None], "s")
    assert (R.calls[-1].hyp_blend, R.calls[-1].growth_blend, R.calls[-1].anchor) == (0.0, 0.25, 0.2)      # 只改一處
    # v3.49.6 修訂：W22 用 exclude 移除，連可選因子也一起拿掉（兩處改動），在第一筆觀測前作廢；改由 ABL-O 只關疊加
    W.variant(R, "ABL-O", "mid", "r", 30, v, [None], "s")
    assert R.calls[-1].exclude == () and R.calls[-1].overlay is False and R.calls[-1].hyp_blend == 0.5
    ids = [r["variant_id"] for r in __import__("kosto.loop", fromlist=["load_registry"]).load_registry()]
    assert ids.index("W20") < ids.index("W21") < ids.index("W22")                                       # 只能追加


def test_pool_members_sealed_and_weight_diag():
    from kosto import loop as LP
    B = SimpleNamespace(meta={"rules": ["ADV", "MCAP"]}, tickers=["A", "B", "C"], a={"RANKS": np.array([[[1, 3, 2]], [[2, 1, 0]]])})
    res = {"horizons": {"mid": {"chosen_pool": {"rule": "ADV", "size": 2}}}}
    pm = LP.pool_members(B, res)
    assert pm["mid"]["members"] == "A|C" and pm["mid"]["n"] == 2
    s1 = LP.make_seal({"protocol": {"last_date": "2026-12-18"}, "horizons": {}}, {"days": ["2026-12-18"]}, {}, "3.49.5",
                      pd.Timestamp("2026-12-18 23:30", tz=TZ), commit="x", pools=pm)
    s2 = LP.make_seal({"protocol": {"last_date": "2026-12-18"}, "horizons": {}}, {"days": ["2026-12-18"]}, {}, "3.49.5",
                      pd.Timestamp("2026-12-18 23:30", tz=TZ), commit="x", pools={"mid": dict(pm["mid"], members="A|B")})
    assert s1["pools"]["mid"]["members"] == "A|C" and s1["payload_sha256"] != s2["payload_sha256"]       # 母池改一檔，雜湊就不同
    assert set(s1["ts"]) == {"period", "effective", "sources", "fetched", "sealed"}                     # 五個時戳（3.49.1 起）
    hist = [{"date": "2025-01-02", "g": 0.2, "weights": {"mom": 0.3, "rev": 0.2}}, {"date": "2025-07-01", "g": 0.3, "weights": {"mom": 0.2, "rev": 0.35}},
            {"date": "2026-01-02", "g": 0.25, "weights": {"mom": 0.2, "rev": 0.35}}]
    wd = r349.weight_diag(hist)
    assert wd["n"] == 3 and wd["flip_rate"] == 0.5


def test_verdict_vectors_are_the_shared_contract():
    """跨端共用判斷：行動版目前只用完整日線、沒有盤中報價（mobile/src/ui.js「未接即時逐筆行情」）；日後若加入，須通過同一份向量。"""
    import json
    vec = json.loads((ROOT / "docs" / "v3496" / "verdict_vectors.json").read_text(encoding="utf-8"))
    assert vec["thresholds"] == {"snap_ok": 20.0, "trade_ok": 60.0, "blank_after": 120.0, "incident_after": 600.0}
    for c in vec["cases"]:
        v = QV.verdict(c["quote"], c["now"], session=True, delayed_only=c["delayed_only"])
        assert (v["state"], v["show_price"]) == (c["expect_state"], c["expect_show_price"]), c["name"]
    assert {c["expect_state"] for c in vec["cases"]} == {"blank", "no_action", "conflict", "review", "incident", "thin"}      # v3.49.6 向量 v2
    assert "未接即時逐筆行情" in (ROOT / "mobile" / "src" / "ui.js").read_text(encoding="utf-8")
