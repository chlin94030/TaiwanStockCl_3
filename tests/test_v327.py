"""v3.27：存股配息檢驗（income.py）——說法檢驗、本金試算、10 萬元比較、美股（台幣、扣預扣稅）、示範資料 ETF、App 分頁。"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import etf as E
from kosto import income as INC
from kosto import review as rv
from kosto import ui

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


def _synthetic(D=1400, seed=1):
    """0050 半年配、0056／00878／00919 季配（月份錯開）、00406A 月配且最近才上市；除息當天參考價＝前收 − 配息。"""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range("2021-06-01", periods=D)
    spec = {"0050": ("元大台灣50", 0.0009, (1, 7), 0.015, 0), "0056": ("元大高股息", 0.0004, (1, 4, 7, 10), 0.018, 0),
            "00878": ("國泰永續高股息", 0.0004, (2, 5, 8, 11), 0.018, 0), "00919": ("群益台灣精選高息", 0.0004, (3, 6, 9, 12), 0.02, 300),
            "00406A": ("主動中信台灣收益", 0.0, tuple(range(1, 13)), 0.012, D - 120)}
    px, dv = [], []
    for t, (nm, mu, months, q, start) in spec.items():
        p, last = 20.0 if t != "0050" else 100.0, None
        for k, d in enumerate(days):
            if k < start:
                continue
            prev, cash = p, 0.0
            if d.month in months and d.day >= 15 and last != (d.year, d.month):
                last, cash = (d.year, d.month), round(prev * q, 3)
            ref = prev - cash
            p = round(ref * (1 + rng.normal(mu, 0.01)), 2)
            px.append({"date": d, "ticker": t, "close": p, "change": round(p - ref, 2), "event": "", "amount": 5e8, "name": nm, "board": "TWSE"})
            if cash:
                dv.append({"date": d, "ticker": t, "before": prev, "ref": ref})
    return pd.DataFrame(px), pd.DataFrame(dv)


def _packed():
    px, dv = _synthetic()
    a, meta = E.pack(px, dv)
    tr = pd.DataFrame(a["ETF_TR"].astype(float), index=pd.DatetimeIndex(meta["etf_days"]), columns=meta["etf_tickers"])
    return px, tr, meta


def test_pack_keeps_full_dividend_window_and_price_path_is_exact():
    px, tr, meta = _packed()
    assert meta["etf_div_from"] == str(tr.index[0].date())                       # 除息紀錄涵蓋整段含息淨值（原 800 天）
    d = INC.divs_frame(meta)
    assert d["date"].min() >= tr.index[0] and (d["date"].min() - tr.index[0]).days < 200
    close = px.pivot(index="date", columns="ticker", values="close")
    t = pd.DataFrame(meta["etf_table"]).set_index("ticker")
    for c in ("0050", "0056", "00919"):
        pp = INC.price_path(tr[c], d[d["ticker"] == c].groupby("date")["cash"].sum(), float(t.loc[c, "close"]))
        assert float((pp / close[c].reindex(pp.index) - 1).abs().max()) < 1e-5


def test_schedule_check_and_verdict():
    px, tr, meta = _packed()
    t, d, asof = pd.DataFrame(meta["etf_table"]), INC.divs_frame(meta), meta["etf_asof"]
    sc = INC.schedule(d, "0056", asof)
    assert sc["months"] == [1, 4, 7, 10] and sc["n"] == 4 and sc["last"] > 0
    assert INC.pay_months([1, 4, 7, 10]) == [2, 5, 8, 11] and INC.pay_months([12]) == [1]
    c = INC.check({"0056": 10, "00878": 10, "00919": 10, "00406A": 10}, t, d, asof)
    assert c["months"] == list(range(1, 13)) and c["every_month"] and abs(c["m12"] * 12 - c["cash12"]) < 1e-6
    r56 = next(r for r in c["rows"] if r["ticker"] == "0056")
    assert abs(r56["cash12"] - r56["sum12"] * 10_000) < 1e-6 and abs(r56["run"] - r56["last"] * 4 * 10_000) < 1e-6
    assert any("月月配說法成立" in x for x in c["verdict"])
    c2 = INC.check({"0056": 100, "00878": 100}, t, d, asof, prices={"0056": float(t.set_index("ticker").loc["0056", "close"]) * 1.05},
                   cost=1_000_000, claim=(200_000, 250_000))
    assert any("都不到說法" in x for x in c2["verdict"]) and any("以成本 100 萬算" in x for x in c2["verdict"])
    hi = INC.check({"0056": 100}, t, d, asof, claim=(1, 2))
    assert "達到說法" in hi["verdict"][0]
    amt = INC.check({"0056": 100_000}, t, d, asof, by="amount")
    assert abs(amt["value"] - 100_000) < 1
    miss = INC.check({"9999X": 1}, t, d, asof)
    assert miss["missing"] == ["9999X"] and any("資料包沒有" in x for x in miss["verdict"])
    assert abs(INC.need_capital(30_000, 0.10) - 3_600_000) < 1e-6 and np.isnan(INC.need_capital(30_000, 0))


def test_claim_verdict_uses_run_rate_wording():
    c = {"claim": (160_000, 200_000), "m12": 125_000, "mrun": 175_000, "cost": 8_800_000, "y_cost": 0.17, "run_y_cost": 0.24,
         "value": 12_500_000, "y_value": 0.12, "months": list(range(1, 13)), "missing": []}
    v = INC.verdict(c)
    assert "拿最近、最高的一次乘上去" in v[0] and "880 萬" in v[1] and "月月配說法成立" in v[2]


def test_growth_cash_mode_and_compare():
    px, tr, meta = _packed()
    t, d = pd.DataFrame(meta["etf_table"]), INC.divs_frame(meta)
    start = tr.index[-757]
    g = INC.growth(tr["0050"], start)
    assert abs(g["final"] - 100_000 * tr["0050"].iloc[-1] / tr["0050"].loc[start]) < 1e-6 and g["mdd"] <= 0 and g["years"] > 2.9
    close = {r["ticker"]: r["close"] for _, r in t.iterrows()}
    cm = INC.cash_mode(tr["0056"], d, "0056", close["0056"], start, div_from=meta["etf_div_from"])
    reinv = INC.growth(tr["0056"], start)["final"]
    assert cm and cm["cash"] > 0 and abs(cm["total"] - reinv) / reinv < 0.05            # 領現金 vs 再投入：總值相近（差在再投入的複利）
    assert INC.cash_mode(tr["0056"], d, "0056", close["0056"], tr.index[0] - pd.Timedelta(days=5), div_from=str(tr.index[10].date())) is None
    model = (1 + pd.Series(0.0005, index=tr.index[::5])).cumprod()
    us_idx = (1 + pd.Series(0.0004, index=tr.index)).cumprod()
    df = INC.compare(start, tr, {"0050": "元大台灣50"}, INC.TW_CORE + INC.TW_DIV, model, {"VOO": (us_idx, "標普 500")}, dv=d, close=close,
                     div_from=meta["etf_div_from"])
    assert list(df["final"]) == sorted(df["final"], reverse=True)
    assert {"0050", "0056", "00878", "00919", "00406A", "模型", "VOO"} <= set(df["key"])
    assert bool(df.set_index("key").loc["00406A", "late"]) and not bool(df.set_index("key").loc["0050", "late"])
    assert df.set_index("key").loc["00878", "group"] == "台股高股息" and df.set_index("key").loc["VOO", "group"].startswith("美股")
    assert INC.growth(pd.Series([1.0, 1.1]), "2020-01-01") is None


def _us_frame():
    idx = pd.bdate_range("2025-01-01", periods=6)
    close = pd.Series([100, 101, 99, 100, 102, 103.0], idx)                     # 第 3 天除息 2 元
    f = pd.Series(1.0, idx)
    f.iloc[:2] = 1 - 2 / 101
    return pd.DataFrame({"close": close, "adj": close * f}), idx


def test_us_net_of_withholding_and_twd():
    df, idx = _us_frame()
    r = INC.us_net(df)
    assert abs(r.iloc[2] - (-0.3 * 2 / 101)) < 1e-9 and abs(r.iloc[1] - 0.01) < 1e-9        # 除息日：總報酬 0，扣 30% 股利稅
    assert abs(INC.us_net(df, 0.0).iloc[2]) < 1e-9
    fx = pd.Series([30, 30, 30.3, 30.3, 30, 30.0], idx)
    tw = INC.to_twd(r, fx)
    assert abs(tw.iloc[2] - ((1 + r.iloc[2]) * 1.01 - 1)) < 1e-9 and abs(tw.iloc[4] - ((1 + r.iloc[4]) * (30 / 30.3) - 1)) < 1e-9
    ix = INC.us_index(df, fx)
    assert abs(ix.iloc[-1] - float((1 + tw).cumprod().iloc[-1])) < 1e-9
    # Yahoo JSON → DataFrame
    ts = [int(pd.Timestamp(d, tz="America/New_York").timestamp()) for d in idx]
    payload = {"chart": {"result": [{"meta": {"gmtoffset": -18000}, "timestamp": ts,
                                     "indicators": {"quote": [{"close": list(df["close"])}], "adjclose": [{"adjclose": list(df["adj"])}]}}]}}
    p = INC.us_parse(payload)
    assert len(p) == 6 and abs(p["adj"].iloc[0] - df["adj"].iloc[0]) < 1e-9 and INC.us_parse({}).empty


def test_presets_and_demo_etf_data():
    keys = {p["key"]: p for p in INC.PRESETS}
    assert keys["c1"]["lots"] == {"00927": 50, "00878": 150, "00919": 150, "00922": 30, "00881": 30}
    assert keys["c1"]["cost"] == 8_800_000 and keys["c1"]["claim"] == (160_000, 200_000)
    assert set(keys["post"]["lots"]) == {"0056", "00878", "00919", "00406A"} and len(keys["c2"]["amount"]) == 7
    assert {s for s, _ in INC.US} >= {"VOO", "QQQ", "SCHD", "JEPI"} and INC.WHT == 0.30
    from kosto.sources.synthetic import generate, synthetic_etf
    tb = generate(40, "2022-01-03", "2026-10-23", 3)
    px, dv = synthetic_etf(tb["price"])
    assert {"0050", "0056", "00878", "00919", "00406A"} <= set(px["ticker"]) and (px["name"].str.contains("合成")).all()
    a, meta = E.pack(px, dv)
    assert "ETF_TR" in a and len(INC.divs_frame(meta)) > 20
    assert INC.schedule(INC.divs_frame(meta), "00878", meta["etf_asof"])["months"] == [2, 5, 8, 11]


def _exec(names, g):
    tree = ast.parse(APP)
    for fn in names:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn)
        exec(ast.get_source_segment(APP, node), g)


def test_app_tab_and_html():
    for s in ('"🧮 存股配息檢驗"', 'st.query_params.get("tab") == "income"', "income_section()", "def us_income", "def income_live_prices",
              "abs(float(r[\"price\"]) / out[k] - 1) <= 0.11", "看「🧮 存股配息檢驗」"):
        assert s in APP, s
    assert "with tabs[0]:" not in APP.split("def page_etf", 1)[1].split("def etf_correction_section", 1)[0]
    g = {"ui": ui, "pd": pd, "np": np}
    _exec(["parse_holdings", "claim_html", "income_compare_html"], g)
    assert g["parse_holdings"]("0056:10，00878：20、00919, x:y") == {"0056": 10.0, "00878": 20.0, "00919": 1.0}
    px, tr, meta = _packed()
    c = INC.check({"0056": 10, "00878": 10}, pd.DataFrame(meta["etf_table"]), INC.divs_frame(meta), meta["etf_asof"], cost=500_000, claim=(10_000, 20_000))
    h = g["claim_html"](c, {"claim_text": "月領 1 萬"})
    for s in ("近 12 個月實領・平均每月", "用最近一次年化・每月", "說法：「月領 1 萬」", "0056", "以成本 50 萬算"):
        assert s in h, s
    df = INC.compare(tr.index[-253], tr, {"0050": "元大台灣50"}, INC.TW_CORE + INC.TW_DIV, None, {}, dv=INC.divs_frame(meta),
                     close={r["ticker"]: r["close"] for r in meta["etf_table"]}, div_from=meta["etf_div_from"])
    h2 = g["income_compare_html"](df, 100_000)
    assert "10 萬變成" in h2 and "上市較晚" in h2 and "0050" in h2


def test_docs_and_review_v327():
    doc = (ROOT / "docs" / "v3.27_notes.md").read_text(encoding="utf-8")
    for s in ("月月配", "880 萬", "已實現資本利得", "+212.6%", "預扣 30%", "?tab=income", "模型不變"):
        assert s in doc, s
    assert len(rv.V327_DIVS) >= 6 and len(rv.V327_RETURNS) >= 3 and len(rv.V327_US) >= 3 and "含息總報酬" in rv.V327_NOTE
    row = [x for x in rv.IDEAS if x[0] == "v3.27"][0]
    assert row[2] == "使用者提問" and not row[5].startswith("✅")
    assert '__version__ = "3.2' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")
