"""3.52.0 五個面向：每一檔由技術、基本、籌碼哪幾面推薦。只負責說明，不改名單；位置用另一條路徑重算核對；歷史有沒有用用慢的寫法重算核對。"""
import tempfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import pytest

from kosto import deck as DK, facets as FA, lagwhy as LW

ROOT = Path(__file__).resolve().parents[1]
RULE, SIZE = "ADV", 30


@pytest.fixture(scope="module")
def B():
    from kosto.bundle import build_bundle
    from kosto.config import load_config
    from kosto.panel import build_panel
    from kosto.sources.synthetic import write_demo
    from kosto.store import Store
    d = Path(tempfile.mkdtemp())
    s = Store(d)
    write_demo(s, 60, 9, start="2020-01-02", end="2023-06-30", world=True, holders=True, fin=True)
    cfg = load_config(overrides={"data": {"dir": str(d)}, "research": {"start": "2021-06-01"}, "pools": {"sizes": [SIZE], "rules": [RULE, "MCAP"]}})
    return build_bundle(build_panel(s), cfg, log=lambda *_: None)


def picks(B, n=8):
    m = FA.members(B, RULE, SIZE)
    return {"date": str(B.sig_dates[-1].date()), "picks": [{"ticker": str(B.tickers[j])} for j in m[:n]], "weights": {"t_rs120": .4, "f_rev_rel": .3, "f_size": -.1, "f_ep": .2}}


def slow(B, i, js):
    """位置的慢寫法：逐檔逐因子用 pandas rank 算，和 facets 的向量寫法沒有共用程式。"""
    F, m = list(B.factors), list(FA.members(B, RULE, SIZE, i))
    u = pd.DataFrame(np.where(np.asarray(B.a["U"][i], float) > 0, np.asarray(B.a["U"][i], float), np.nan), columns=F)
    win = lambda pool, x: np.nan if not np.isfinite(x) else ((pool < x).sum() + .5 * (pool == x).sum()) / len(pool)              # noqa: E731
    p = pd.DataFrame({f: [win(u.loc[m, f].dropna(), x) for x in u[f]] for f in F})
    loss = p["f_ep"].isna() & p["f_bp"].notna()
    p.loc[loss, "f_ep"] = 0.0
    out = {}
    for k, (_, fs) in FA.FACETS.items():
        fs = [f for f in fs if f in F]
        s = p[fs].mean(axis=1).where(p[fs].notna().mean(axis=1) >= FA.NEED)
        pool = s.loc[m].dropna()
        out[k] = [100 * win(pool, s[j]) for j in js]
    return pd.DataFrame(out).to_numpy()


# ------------------------------------------------------------------ 位置
def test_positions_match_an_independent_slow_version(B):
    for i in (-1, -7):
        js = list(range(0, len(B.tickers), 5))
        P, _ = FA.positions(B, RULE, SIZE, i, js)
        W = slow(B, len(B.sig_dates) + i, js)
        assert np.allclose(P, W, atol=1e-6, equal_nan=True) and np.isfinite(P).any()


def test_facets_only_explain_and_never_touch_the_model(B):
    keep = {k: np.asarray(v).copy() for k, v in B.a.items() if k in ("U", "RANKS", "TRADE", "FWD")}
    lt = picks(B)
    order = [p["ticker"] for p in lt["picks"]]
    rs = FA.rows(B, lt, RULE, SIZE, B.meta["sectors"], B.meta["names"])
    FA.history(B, "mid", RULE, SIZE)
    assert [r["t"] for r in rs] == order == [p["ticker"] for p in lt["picks"]] and [r["rank"] for r in rs] == list(range(1, len(order) + 1))
    assert all(np.array_equal(keep[k], np.asarray(B.a[k]), equal_nan=True) for k in keep)


def test_verdicts_are_fixed_and_share_adds_to_one():
    assert (FA.HI, FA.LO) == (70, 40)
    assert [FA.verdict("tech", v) for v in (70, 69.9, 40, 39.9, None, float("nan"))] == ["前 30%", "中段", "中段", "後 40%", "資料不足", "資料不足"]
    assert [FA.verdict("value", v) for v in (80, 50, 10)] == ["便宜", "中段", "偏貴"] and [FA.risk_word(v) for v in (80, 50, 10, None)] == ["低", "中", "高", "不明"]
    assert FA.verdict_line({"tech": 90, "fund": 71, "chip": 70}) == "技術、基本、籌碼都在前 30%" and FA.verdict_line({"tech": 90, "fund": 30, "chip": None}) == "技術在前 30%"
    assert FA.verdict_line({"tech": 50, "fund": 10, "chip": 39}) == "沒有一面在前 30%，基本、籌碼在後 40%"
    s = FA.share({"t_rs120": .189, "f_rev_rel": .15, "f_ep": .068, "f_size": -.063, "t_lowidio": .072})
    assert sum(s.values()) == pytest.approx(1) and s["chip"] == 0 and s["size"] == pytest.approx(.063 / .542)


def test_every_indicator_belongs_to_the_facet_it_is_listed_under():
    """因子分面只有一張表：指標清單不能把一個面向的因子放到另一面。"""
    for k, (_, fs) in FA.FACETS.items():
        assert {FA.facet_of(f) for f in fs} == {k}, k
    assert len({f for _, fs in FA.FACETS.values() for f in fs}) == sum(len(fs) for _, fs in FA.FACETS.values())
    with pytest.raises(Exception):
        FA.facet_of("x_not_a_factor")


def test_a_company_that_loses_money_is_not_called_cheap(B):
    """沒有本益比、只有淨值比：盈餘那一項算最後。只看淨值比會把虧損股說成便宜。"""
    F = list(B.factors)
    p = np.full((2, len(F)), np.nan)
    for f, v in (("f_bp", .9), ("f_dy", .9), ("f_pe_self", np.nan), ("f_ep", np.nan)):
        p[0, F.index(f)] = p[1, F.index(f)] = v
    p[1, F.index("f_ep")] = .9
    s = FA._score(p, p, FA._cols(F), F)[:, list(FA.FACETS).index("value")]
    assert s[0] == pytest.approx(.6) and s[1] == pytest.approx(.9)


# ------------------------------------------------------------------ 理由
def test_reasons_carry_numbers_and_plain_words(B):
    rs = FA.rows(B, picks(B), RULE, SIZE, B.meta["sectors"], B.meta["names"])
    text = "".join("".join(r["say"].values()) + "".join(r["care"]) for r in rs)
    assert sum(ch.isdigit() for ch in text) > 60 and all(r["say"][k] for r in rs for k in FA.FACETS) and all(1 <= len(r["care"]) <= 2 for r in rs)
    for w in ("反證", "保證", "必買", "一定會", "勝率", "nan", "None", "t_", "f_"):
        assert w not in text, w


def test_strong_facets_lead_with_the_good_and_weak_ones_with_the_bad():
    x = {"rs": .4, "high": -.01, "d20": .1, "d60": .1, "d240": .1}
    y = {"rs": -.2, "high": -.3, "d20": -.1, "d60": -.05, "d240": -.1}
    assert FA.say("tech", x, 90).startswith("半年比 0050 多漲 40 個百分點") and "跌破" not in FA.say("tech", x, 90)
    assert "落後 0050 20 個百分點" in FA.say("tech", y, 10)
    c = FA.cautions({"yoy": -.1, "ym": 202611, "d240": .5, "pe_pos": .9, "amt": 5e7, "volx": 2.0}, 4, "半導體業", 20)
    assert c == ["11 月營收比去年同期少 10%", "名單裡有 4 檔半導體業，會一起漲跌"]
    assert FA.cautions({}) == ["沒有明顯的警訊；不代表沒有風險"]


# ------------------------------------------------------------------ 過去準不準
def test_history_matches_a_slow_rewrite_and_discounts_overlap(B):
    B = NS(factors=B.factors, tickers=B.tickers, meta=B.meta, sig_dates=B.sig_dates[-40:], a={"U": B.a["U"][-40:], "TRADE": B.a["TRADE"][-40:], "RANKS": B.a["RANKS"][:, -40:], "FWD": B.a["FWD"][:, -40:]})      # 慢寫法只核對最近 40 個換股日
    h = FA.history(B, "mid", RULE, SIZE)
    fwd, hi, n3 = np.asarray(B.a["FWD"][1], float), [], []
    for i in range(len(B.sig_dates)):
        m = FA.members(B, RULE, SIZE, i)
        y = fwd[i, m]
        if np.isfinite(y).sum() < 30:
            continue
        P = pd.DataFrame(slow(B, i, list(m)), columns=list(FA.FACETS))
        ok, avg = np.isfinite(y), np.nanmean(y)
        a = (P["tech"].to_numpy() >= 70) & ok
        hi.append(y[a].mean() - avg if a.sum() >= 5 else np.nan)
        n3.append(((P[["tech", "fund", "chip"]] >= 70).sum(axis=1) == 3).mean())
    v = np.array(hi)[np.isfinite(hi)]
    q = h["facets"]["tech"]["hi"]
    assert h["dates"] == len(hi) and q["n"] == len(v) and q["mean"] == pytest.approx(v.mean(), abs=1e-9)
    assert q["t"] == pytest.approx(v.mean() / v.std(ddof=1) * np.sqrt(len(v) / 4), abs=1e-9)                # 每 5 天發一份、抱 20 天：四份才算一份
    assert h["count"][3]["share"] == pytest.approx(np.mean(n3), abs=1e-9)


def test_words_about_the_past_need_to_survive_the_joint_correction():
    """3.52.0 是 t 值過 ±2 就寫「有效」；3.53.0 改成 27 個比較一起校正，沒過就只列數字。"""
    f = lambda ok, m=.004: FA.proof_word({"mean": m, "lo": m - .002, "hi": m + .002, "ok": ok})              # noqa: E731
    assert f(False) == ("過去比同池 +0.40（+0.20～+0.60）", "no") and f(True) == ("過去比同池 +0.40（+0.20～+0.60），校正後仍成立", "ok") and f(True, -.004)[1] == "bad"
    assert FA.proof_word(None) == ("過去：樣本不足", "na") == FA.proof_word({"mean": None})


# ------------------------------------------------------------------ 畫面
def test_board_shows_every_facet_of_every_pick_and_escapes_names(B):
    rs = FA.rows(B, picks(B), RULE, SIZE, B.meta["sectors"], ["<b>x"] * len(B.tickers))
    h = DK.board(rs, FA.share({"t_rs120": .5, "f_rev_rel": .5}), None, days=20, cost=.00671, evidence="待證 0／12 份")
    assert h.count("<details class='r'>") == len(rs) and "<b>x" not in h and "&lt;b&gt;x" in h
    for k in ("k-tech", "k-fund", "k-chip", "k-value"):
        assert h.count(f"class='c {k} ") == len(rs), k
    assert h.count("要注意") >= len(rs) and "占分數 50%" in h and "直接加分 0%" in h and "反證" not in h and "推薦" not in h and "靠" not in h
    assert "不是上漲機率" in DK.legend()


def test_headline_states_what_is_recommended_without_promising(B):
    rs = FA.rows(B, picks(B), RULE, SIZE, B.meta["sectors"], B.meta["names"])
    for want in ({"tech": 90, "fund": 90, "chip": 90}, {"tech": 90, "fund": 10, "chip": 10}, {"tech": 10, "fund": 10, "chip": 10}):
        q = [{**r, "pos": {**r["pos"], **want}} for r in rs]
        t = DK.headline(FA.tally(q), q, "中線")
        assert t and not any(w in t for w in ("必買", "保證", "推薦")) and "前 30%" in t
        q = [{**r, "pts": {**{k: 0.0 for k in FA.BLOCKS}, "tech": 12.0, "fund": 5.0, "calm": -1.0, "total": 16.0}} for r in q]
        assert "分數主要來自" in DK.headline(FA.tally(q), q, "中線") and "技術面</span>和<span class='nb'>基本面" in DK.headline(FA.tally(q), q, "中線")


def test_single_compare_and_proof_blocks_survive_missing_data(B):
    rs = FA.rows(B, picks(B, 3), RULE, SIZE, B.meta["sectors"], B.meta["names"])
    gone = {**rs[0], "pos": {k: None for k in FA.FACETS}, "ind": {k: [("x", "某因子", None)] for k in FA.FACETS}}
    assert "資料不足" in DK.single(gone) and DK.versus(rs[:1]) == "" and DK.versus(rs).count("class='nm'") == 3 and DK.board([]) == ""
    assert "歷史樣本不足" in DK.proof_table({}, "中線", 20) and "沒有扣成本" in DK.proof_table(FA.history(B, "mid", RULE, SIZE), "中線", 20)


# ------------------------------------------------------------------ 和 0050 的差拆成五塊
def test_five_parts_add_up_to_the_net_difference(B):
    from kosto.forward import entry_returns
    log = []
    for i in range(20, 60, 4):
        m = FA.members(B, RULE, SIZE, i)
        log += [{"date": str(B.sig_dates[i].date()), "h": h, "days": d, "picks": [str(B.tickers[j]) for j in m[2:10]], "sealed": True, "w": [.125] * 8} for h, d in (("short", 5), ("mid", 20))]
    t = LW.table(B, log, {h: (RULE, SIZE) for h in ("short", "mid", "long")}).set_index("h")
    e = entry_returns(B, log)
    e = e[e["comparable"].astype(bool)]
    for h in ("short", "mid"):
        assert t.loc[h, "合計"] == pytest.approx(e[e["h"] == h]["excess_net_net"].mean(), abs=1e-9) and int(t.loc[h, "份數"]) == int((e["h"] == h).sum())
        assert t.loc[h, "成本"] == pytest.approx(-.003, abs=1e-3)
    s = LW.sentence(t.reset_index().iloc[0])
    assert "個百分點" in s and "同產業裡挑股票這一塊" in s
    assert DK.lag_table(t.reset_index(), {"short": "短線", "mid": "中線"}).count("<tr>") == 3 and DK.lag_table(None, {}) == ""


def test_a_seat_that_was_never_filled_goes_to_its_own_column():
    """開盤漲停買不到：報酬 0，但 0050 漲了，落後要算在「沒買到」，不能算成選股差。"""
    days = pd.bdate_range("2026-01-05", periods=16)
    n = 4
    b = NS(days=days, tickers=list("ABCD"), factors=[], sig_dates=days[:1], sig_pos=np.array([0]),
           meta={"etf_tickers": ["0050"], "etf_days": days, "rules": ["ADV"], "sectors": ["甲"] * n},
           a={"R": np.zeros((16, n)), "OC": np.zeros((16, n)), "X_SELL": np.ones((16, n), bool), "X_BUY": np.ones((16, n), bool), "BENCH": np.zeros(16), "ETF_OPEN": np.full((16, 1), 100.0), "ETF_CLOSE": np.full((16, 1), 100.0),
              "RANKS": np.arange(1, n + 1)[None, None, :], "TRADE": np.ones((1, n), bool)})
    b.a["ETF_OPEN"][6:] = b.a["ETF_CLOSE"][6:] = 110.0
    b.a["BENCH"][6] = .1
    b.a["X_BUY"][:, 0] = False
    d = LW.seats(b, [{"date": str(days[0].date()), "h": "short", "days": 5, "picks": ["A", "B"], "sealed": True, "w": [.5, .5]}], {"short": ("ADV", 4)})
    a = d[d["ticker"] == "A"].iloc[0]
    assert a["沒買到"] == pytest.approx(-.1, abs=1e-6) and a["選股"] == 0 and a["成本"] > 0
