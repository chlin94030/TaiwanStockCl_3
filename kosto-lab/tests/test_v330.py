"""v3.30 整體大改版：漲跌點＋幅度、導覽分區、扁平化圖表、ETF 配息日曆（頻率變更、下一次除息）、除息前後買進、本金＋配息、
年化報酬最佳組合（前推驗證）、圓餅圖、ETF 成分股（MoneyDJ）與證交所除息預告（TWT48U）。"""
from pathlib import Path

import numpy as np
import pandas as pd

from kosto import charts as C
from kosto import divcal as D
from kosto import holdings as H
from kosto import ui

ROOT = Path(__file__).resolve().parents[1]
APP = (ROOT / "app.py").read_text(encoding="utf-8")


# ---------------------------------------------------------------------------------------------- 漲跌點
def test_points_and_percent():
    h = ui.chg(-0.0261, px=40936.5, digits=0)
    assert "▼1,097" in h and "(2.61%)" in h and "var(--dn)" in h
    assert "▲15" in ui.chg(0.0101, px=1515) and "(1.01%)" in ui.chg(0.0101, px=1515)          # ≥500 元：整數
    assert "▲1.5" in ui.chg(0.01, px=151.5, prev=150.0)                                        # 有昨收就用 現價−昨收
    assert "▲0.43" in ui.chg(0.0123, px=35.25)                                                 # <50 元：兩位
    assert ui.chg(0.01) == f"<span style='color:var(--up)'>▲1.00%</span>"                         # 沒給價格：維持舊格式
    assert ui.pts_fmt(-12.345, digits=1, sign=True) == "−12.3" and ui.pts_of(0.1, None) is None
    t = ui.tile("費半", "7,000", 0.0123, px=7000, digits=1)
    assert "▲85.1 (1.23%)" in t
    assert "(" not in ui.tile("x", "1", 0.01).replace("var(--", "")                                                  # 沒給價格：只有幅度


def test_app_points_wiring():
    for s in ("def wchg(k, d)", "ui.chg(tx['chg'], px=tx['px'], digits=0)", "ui.chg(ch, px=px)", "ui.chg(chg, px=px)",
              "ui.chg(r['chg'], px=r['px'])", "ui.chg(ch, px=close)", "def mini_digits(", "px=d.get(\"price\"), digits=wdig(k"):
        assert s in APP, s
    live = (ROOT / "kosto" / "live.py").read_text(encoding="utf-8")
    assert "ui.chg(d['chg'], px=px if np.isfinite(px) else None, digits=2)" in live
    usv = (ROOT / "kosto" / "us" / "view.py").read_text(encoding="utf-8")
    assert usv.count("px=px, digits=2") >= 3


# ---------------------------------------------------------------------------------------------- 配息節奏
def _semi_to_quarter():
    ds = ["2021-01-20", "2021-07-19", "2022-01-18", "2022-07-18", "2023-01-17", "2023-04-18", "2023-07-18", "2023-10-17", "2024-01-16",
          "2024-04-16", "2024-07-16", "2024-10-16", "2025-01-16", "2025-04-17", "2025-07-17", "2025-10-16", "2026-01-16", "2026-04-16",
          "2026-07-16", "2026-10-16"]
    return pd.DataFrame({"date": pd.to_datetime(ds), "ticker": "0056", "cash": np.linspace(1.0, 0.8, len(ds))})


def test_cadence_change_and_next():
    dv = _semi_to_quarter()
    c = D.cadence(D.events(dv, "0056"), "2026-12-04")
    assert c["freq"] == "季配" and c["per_year"] == 4 and c["changed"] and c["change_from"] == "半年配"
    assert c["change_at"] == pd.Timestamp("2023-04-18") and c["months"] == [1, 4, 7, 10]
    assert c["next"] == pd.Timestamp("2027-01-15") and c["next_src"] == "預估" and 40 <= c["days_to"] <= 43
    assert abs(c["ttm"] - dv["cash"].iloc[-4:].sum()) < 1e-9
    txt = D.cadence_text(c)
    assert "2023-04 起由半年配改為季配" in txt and "推估" in txt
    a = D.cadence(D.events(dv, "0056"), "2026-12-04", {"date": pd.Timestamp("2027-01-19"), "cash": None})
    assert a["next"] == pd.Timestamp("2027-01-19") and a["next_src"] == "公告" and "金額待公告" in D.cadence_text(a)
    b = D.cadence(D.events(dv, "0056"), "2026-12-04", {"date": pd.Timestamp("2027-01-19"), "cash": 0.866})
    assert abs(b["next_cash"] - 0.866) < 1e-12 and "0.866 元" in D.cadence_text(b)
    one = pd.concat([dv, pd.DataFrame({"date": [pd.Timestamp("2026-11-16")], "ticker": "0056", "cash": [0.3]})])
    s = D.cadence(D.events(one, "0056"), "2026-12-04")
    assert s["suspect"] and s["freq"] == "月配" and not s["changed"]                      # 只有一個新間隔：疑似，待確認


def test_cadence_annual_and_buy_hint():
    da = pd.DataFrame({"date": pd.to_datetime(["2022-10-20", "2023-10-19", "2024-10-21", "2025-10-20", "2026-11-20"]),
                       "ticker": "X", "cash": [3.0, 3.2, 3.4, 3.6, 1.0]})
    c = D.cadence(D.events(da, "X"), "2026-12-04")
    assert c["freq"] == "年配" and c["days_since"] == 14
    h = D.buy_hint(c, "2026-12-04")
    assert "剛在 14 天前除息" in h and "含息總報酬不吃虧" in h
    near = D.cadence(D.events(_semi_to_quarter(), "0056"), "2027-01-05")
    assert "快除息了" in D.buy_hint(near, "2027-01-05") and "2.11%" in D.buy_hint(near, "2027-01-05")
    assert D.cadence(D.events(pd.DataFrame(columns=["date", "ticker", "cash"]), "X"), "2026-12-04")["freq"] == "無配息紀錄"


# ---------------------------------------------------------------------------------------------- 除息事件研究、本金＋配息
def _tr_with_divs(n=900, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2023-01-02", periods=n)
    tr = pd.Series(np.cumprod(1 + rng.normal(0.0003, 0.008, n)), index=idx)
    ex = idx[[100, 163, 226, 289, 352, 415, 478, 541, 604, 667, 730, 793, 856]]
    return tr, pd.DataFrame({"date": ex, "cash": 0.5})


def test_ex_study_and_pooled():
    tr, ev = _tr_with_divs()
    bench = tr * 1.0
    st = D.ex_study(tr, bench, list(ev["date"]))
    assert st["n"] == 13 and abs(st["post20"]) < 1e-12 and st["post60_n"] == 12        # 和自己比 → 超額 0；最後一次之後不滿 60 日不算
    st2 = D.ex_study(tr, None, list(ev["date"]))
    assert np.isfinite(st2["post60"]) and np.isfinite(st2["base60"]) and np.isfinite(st2["pre"])
    dv = ev.assign(ticker="A")
    pool = D.pooled_study(pd.DataFrame({"A": tr}), None, dv, ["A", "B"])
    assert pool["post60_n"] == 12 and pool["pre_n"] == 13
    v = D.study_verdict({"post60_n": 40, "post60": 0.004, "post60_t": 0.5})
    assert "看不出差別" in v and "2.11%" in v
    assert "有差" in D.study_verdict({"post60_n": 40, "post60": -0.03, "post60_t": -3.1})


def test_principal_track_erosion():
    idx = pd.bdate_range("2024-01-01", periods=300)
    # 含息淨值持平、每 60 天配 1 元 → 股價一路下降（配息吃本金）
    tr = pd.Series(1.0, index=idx)
    ev = pd.DataFrame({"date": idx[[60, 120, 180, 240]], "cash": 1.0})
    pt = D.principal_track(tr, ev, 16.0, idx[0], 100_000)
    assert pt is not None and abs(pt["principal"].iloc[0] - 100_000) < 1e-6
    sm = D.principal_summary(pt, ev)
    assert sm["erosion"] and sm["principal_ret"] < -0.15 and abs(sm["total"] - 100_000) < 1e-6   # 本金＋配息＝原本的 10 萬（沒賺）
    assert "拿本金在發" in D.principal_verdict(sm)
    assert sm["by_year"] == {2024: 4.0}
    tr2 = pd.Series(np.linspace(1, 1.3, 300), index=idx)
    sm2 = D.principal_summary(D.principal_track(tr2, ev, 30.0, idx[0]), ev)
    assert not sm2["erosion"] and sm2["total"] > 100_000 and "沒有被配息吃掉" in D.principal_verdict(sm2)
    rk = D.rank_cash_mode(pd.DataFrame({"A": tr, "B": tr2}), pd.concat([ev.assign(ticker="A"), ev.assign(ticker="B")]),
                          {"A": 16.0, "B": 30.0}, ["A", "B", "Z"], idx[0])
    assert list(rk["ticker"]) == ["B", "A"]


# ---------------------------------------------------------------------------------------------- 最佳組合
def test_best_mix_and_walk_forward():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2021-01-01", periods=1300)
    R = pd.DataFrame(rng.normal(0.0002, 0.01, (1300, 6)), index=idx, columns=["A", "B", "C", "D", "E", "0050"])
    R["A"] += 0.002                                                                       # A 明顯最好
    b = D.best_mix(R.iloc[-504:], list(R.columns), "cagr", max_n=3)
    assert b and abs(sum(b["w"].values()) - 1) < 1e-9 and max(b["w"].values()) <= 0.6 + 1e-9 and b["w"].get("A", 0) == 0.6
    assert 2 <= len(b["w"]) <= 3
    c = D.best_mix(R.iloc[-504:], list(R.columns), "calmar", max_n=2)
    assert c and c["score"] == max(c["score"], 0) and len(c["w"]) == 2
    months = {"A": [1, 7], "B": [2, 5, 8, 11], "C": [3, 6, 9, 12], "D": [4, 10], "E": [], "0050": [1, 7]}
    m = D.best_mix(R.iloc[-504:], list(R.columns), "cagr", max_n=4, months=months, need_all_months=True)
    assert m and set().union(*[set(months[k]) for k in m["w"]]) == set(range(1, 13))
    assert D.best_mix(R.iloc[-504:], ["A", "E"], "cagr", max_n=2, months=months, need_all_months=True) is None
    wf = D.walk_forward(R, list(R.columns), "cagr", max_n=3)
    assert len(wf["segs"]) == 3 and wf["oos"]["cagr"] > wf["bench"]["cagr"] and 0 <= wf["beat"] <= 3
    assert all(g["train"] < g["test"] for g in wf["segs"]) and len(wf["oos"]["nav"]) == 3 * 252
    assert list(D.compositions(3, 10, 6))[0].sum() == 10 and all(p.max() <= 6 for p in D.compositions(3, 10, 6))


def test_universe_and_cash_calendar():
    idx = pd.bdate_range("2024-01-01", periods=600)
    tr = pd.DataFrame({c: np.linspace(1, 1.2, 600) for c in ["0050", "0056", "00878", "00631L", "NEW"]}, index=idx)
    tr.loc[idx[:400], "NEW"] = np.nan
    table = pd.DataFrame([{"ticker": "0050", "type": "國內股票", "成交額": 50.0}, {"ticker": "0056", "type": "國內股票", "成交額": 20.0},
                          {"ticker": "00878", "type": "國內股票", "成交額": 30.0}, {"ticker": "00631L", "type": "槓桿反向", "成交額": 90.0},
                          {"ticker": "NEW", "type": "主動式", "成交額": 99.0}])
    u = D.universe(table, tr, 504, must=["0056"])
    assert u[0] == "0056" and "00631L" not in u and "NEW" not in u and set(u) == {"0050", "0056", "00878"}
    dv = _semi_to_quarter()
    cal = D.cash_calendar({"0056": 1.0}, 1_000_000, dv, {"0056": 40.0}, "2026-12-04")
    assert list(cal.columns) == list(range(1, 13)) and (cal.loc["0056", [2, 5, 8, 11]] > 0).all() and cal.loc["0056", 1] == 0
    units = 1_000_000 / 40.0
    assert abs(cal.to_numpy().sum() - units * dv["cash"].iloc[-4:].sum()) < 1e-6
    assert "不會被扣" in D.nhi_note(cal / 10) and "2.11%" in D.nhi_note(cal)


# ---------------------------------------------------------------------------------------------- 成分股、除息預告
HTML = """<html><body><div class='t'>資料日期：2026/12/03</div>
<table><tr><td>選單</td><td>x</td></tr></table>
<table class='datalist'><tr><th>個股名稱</th><th>投資比例(%)</th><th>持有股數 / 口數</th></tr>
<tr><td><a href='/z.djhtm?a=1303'>南亞(1303.TW)</a></td><td>9.99</td><td>280,359,180.00</td></tr>
<tr><td><a>永豐金(2890.TW)</a></td><td>4.20</td><td>828,715,496</td></tr>
<tr><td>華南金(2880.TW)</td><td>4.17</td><td>771,777,581</td></tr>
<tr><td>臺股期貨 202612(FITXN12.TF)</td><td>1.01</td><td>923</td></tr></table></body></html>"""


def test_parse_moneydj_and_lookthrough():
    o = H.parse_moneydj(HTML)
    r = o["rows"]
    assert o["asof"] == "2026-12-03" and len(r) == 4 and list(r["code"][:3]) == ["1303", "2890", "2880"]
    assert r["weight"].iloc[0] == 9.99 and r["shares"].iloc[0] == 280_359_180 and r.loc[r["code"] == "FITXN12", "kind"].iloc[0] == "期貨"
    assert H.split_name("Tsakos Energy Navigation(TEN.US)") == ("Tsakos Energy Navigation", "TEN", "US")
    labels, vals = H.top_slices(r, 2)
    assert labels == ["1303 南亞", "2890 永豐金", "其他"] and abs(sum(vals) - 100) < 1e-9
    b = {"rows": pd.DataFrame([{"code": "1303", "name": "南亞", "mkt": "TW", "kind": "股票", "weight": 50.0, "shares": 1.0},
                               {"code": "2330", "name": "台積電", "mkt": "TW", "kind": "股票", "weight": 50.0, "shares": 1.0}])}
    lt = H.lookthrough({"A": o, "B": b}, {"A": 50, "B": 30, "C": 20})
    w = dict(zip(lt["name"], lt["weight"]))
    assert abs(w["南亞"] - (0.5 * 9.99 + 0.3 * 50)) < 1e-9 and abs(w["台積電"] - 15) < 1e-9 and abs(w["（沒有持股資料的 ETF）"] - 20) < 1e-9
    assert abs(lt["weight"].sum() - 100) < 1e-6
    assert abs(H.overlap(r, b["rows"]) - 9.99) < 1e-9 and np.isnan(H.overlap(r, None))
    assert len(H.parse_moneydj("<html>沒有表</html>")["rows"]) == 0


def test_parse_twt48u():
    p = {"stat": "OK", "fields": ["除權除息日期", "股票代號", "名稱", "除權息", "無償配股率", "現金增資配股率", "現金增資認購價", "現金股利", "詳細資料",
                                  "參考價<br>試算", "最近一次申報資料 季別/日期", "最近一次申報每股 (單位)淨值", "最近一次申報每股 (單位)盈餘"],
         "data": [["115年12月08日", "00400A", "主動國泰動能高息", "息", "0.00000000", "0.00000000", "0.00000000", "待公告實際收益分配金額", "除權息資料",
                   "試算", "", "0.00", ""],
                  ["115年12月02日", "00406A", "主動中信台灣收益", "息", "0", "0", "0", "0.13800000", "除權息資料", "試算", "", "0.00", ""],
                  ["115年12月21日", "00713", "元大台灣高息低波", "息", "0", "0", "0", "待公告實際收益分配金額", "", "", "115年12月02日", "59.55", "N/A"],
                  ["115年12月10日", "2330", "台積電", "息", "0", "0", "0", "5.00000000", "", "", "", "", ""]]}
    d = H.parse_twt48u(p)
    assert list(d["ticker"]) == ["00406A", "00400A", "00713"] and d["date"].iloc[0] == pd.Timestamp("2026-12-02")
    assert d["cash"].iloc[0] == 0.138 and d["status"].iloc[1] == "待公告"
    m = H.announced_map(d, "2026-12-04")
    assert set(m) == {"00400A", "00713"} and m["00713"]["date"] == pd.Timestamp("2026-12-21")
    assert len(H.parse_twt48u({"tables": [{"fields": p["fields"], "data": p["data"]}]})) == 3          # rwd 新格式
    assert len(H.parse_twt48u({"stat": "很抱歉，沒有符合條件的資料!"})) == 0


# ---------------------------------------------------------------------------------------------- 圖表、版面、導覽
def test_charts_and_flat_layout():
    f = C.donut(["A", "B", "其他"], [50, 30, 20], center="100 萬")
    assert f.data[0].hole > 0.5 and list(f.data[0].marker.colors)[-1] == C.OTHER
    assert all(c not in (C.UP, C.DOWN) for c in C.CAT)                                     # 類別色避開漲跌紅綠
    cal = pd.DataFrame([np.arange(12.0), np.ones(12)], index=["0056", "00878"], columns=range(1, 13))
    assert C.cash_bars(cal).layout.barmode == "stack"
    ev = pd.DataFrame({"date": pd.to_datetime(["2025-01-01", "2025-04-01"]), "cash": [1.0, 1.1]})
    assert len(C.div_timeline(ev, pd.Timestamp("2025-07-01"), None, pd.Timestamp("2025-04-01")).data) == 2
    pt = pd.DataFrame({"principal": [1.0, 2.0], "dividends": [0.0, 1.0], "total": [1.0, 3.0], "reinvest": [1.0, 3.0]},
                      index=pd.to_datetime(["2025-01-01", "2025-02-01"]))
    assert C.principal_figure(pt).data[1].stackgroup == "a"
    assert len(C.hbars(["a", "b"], [0.1, -0.05]).data[0].x) == 2
    import inspect
    assert inspect.signature(ui.intraday_mini).parameters["h"].default == 64 and inspect.signature(ui.trend_mini).parameters["h"].default == 64
    css = ui.css(True)
    for s in ("minmax(300px, 1fr)", ".kq-hub", ".kq-pie", ".kq-cal", ".kq-chg", "--shadow:none"):
        assert s in css, s
    assert "border-radius:14px" not in css


def test_app_wiring_v330():
    for s in ('"市場": [', '"ETF・配置": [', '"研究與說明": [', "def hub_html()", "st.markdown(hub_html(), unsafe_allow_html=True)",
              '"最佳組合", "配息日曆", "成分股", "ETF 排行"', "def etf_best_section", "def etf_calendar_section",
              "def etf_holdings_section", "def etf_rank_section", "def etf_cash_rank_section", "DC.walk_forward(", "HD.lookthrough(",
              "def picks_mix_html", "def holdings_return_chart", "pie_html(", "./etf?tab=holdings&e=", "def _neg_cached",
              "heat_tab = tabs[1]", "with heat_tab:", "hub.fill(list(chs), wait=1.0)", '("market", "大盤")'):
        assert s in APP, s
    # 產業鏈：全景圖先畫、熱力圖最後畫
    a = APP.index("def page_chain():")
    body = APP[a:APP.index("# ================================================================== navigation", a)]
    assert body.index("cm.overview_html(gs, sel)") < body.index("chain_live_section()") < body.index("with heat_tab:")
    doc = (ROOT / "docs" / "v3.30_notes.md").read_text(encoding="utf-8")
    for s in ("漲跌點", "TWT48U", "MoneyDJ", "前推", "本金", "模型不變", "半年配"):
        assert s in doc, s
    assert '__version__ = "3.' in (ROOT / "kosto" / "__init__.py").read_text(encoding="utf-8")


def test_cadence_today_and_principal_range():
    dv = _semi_to_quarter()
    c = D.cadence(D.events(dv, "0056"), "2026-10-23", today="2026-12-04")             # 資料到 10/23、今天 12/04
    assert c["next"] == pd.Timestamp("2027-01-15") and c["days_to"] == 42 and c["days_since"] == 49
    assert abs(c["ttm"] - dv[dv["date"] > pd.Timestamp("2025-10-23")]["cash"].sum()) < 1e-9
    idx = pd.bdate_range("2024-01-01", periods=60)
    pt = pd.DataFrame({"principal": np.linspace(100, 90, 60), "dividends": np.linspace(0, 12, 60)}, index=idx)
    pt["total"] = pt["principal"] + pt["dividends"]
    pt["reinvest"] = pt["total"]
    lo, hi = C.principal_figure(pt).layout.yaxis.range
    assert 80 < lo < 90 and hi > 102                                                      # 不從 0 開始
    assert len(set(C.CAT[:10])) == 10


def test_overdue_estimate_text():
    dv = _semi_to_quarter()
    c = D.cadence(D.events(dv, "0056"), "2026-12-04", today="2027-01-25")              # 預估 01/15 已過 10 天、資料沒有這次
    assert c["days_to"] < 0 and "已過" in D.cadence_text(c)
