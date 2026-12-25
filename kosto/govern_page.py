"""v3.49.8 模型驗證頁：停用與試行、因子總表、名次斜率、因子增量、B1c 逐項差異、影子封存、多重試驗、開盤後檢驗。只讀每日研究存好的結果。"""
from __future__ import annotations

import streamlit as st

from . import ui
from .evidence_page import _ci, _p
from .frontpage import H_ZH

e = ui.esc
STATE_COLOR = {"停用": "#a3246f", "退回基準": "#a3246f", "人工檢視": "#8a6400", "延長觀察": "#2743d3", "還沒到檢查點": "#5f636c"}


def _t(head, rows, left=(0,)):
    st.markdown(ui.table(head, rows, left=left), unsafe_allow_html=True)


def _wait(what: str) -> None:
    st.info(f"還沒有{what}。更新到 3.50.0 後的下一次每日研究會自動產生。")


def render(res: dict | None, gap: dict | None = None) -> None:
    res = res or {}
    st.markdown(ui.section("停用、試行與因子證據", "先看能不能用，再看為什麼；歷史數字只說明原因，不是換模理由"), unsafe_allow_html=True)
    if (res.get("evidence2") or res.get("evidence") or {}).get("synthetic"):
        st.markdown("<div class='kq-warn'>這是示範資料算出來的，只證明流程能跑，數字沒有意義；因子總表的歷史數字除外（真實報告）。</div>", unsafe_allow_html=True)
    t = st.tabs(["停用與試行", "因子總表", "押在哪裡", "名次斜率", "因子前段", "因子增量", "B1c 差異", "影子封存", "多重試驗", "開盤後"])
    for tab, fn in zip(t, (_verdicts, _catalog, _influence, _tilts, _tops, _incr, _b1c, _lines, _multi, lambda r: _open(r, gap))):
        with tab:
            fn(res)


def _verdicts(res: dict) -> None:
    v = (res.get("verdicts") or {}).get("rows")
    if not v:
        return _wait("停用線與試行上限")
    cards = []
    for h, x in v.items():
        k, c = x["kill"], x["cap"]
        cards.append(ui.kpi(H_ZH.get(h, h), f"{c['cap']:.0%}", f"因模型新增部位的上限｜{e(k['state'])}（不重疊 {x['n']}／{c['need']} 份）", STATE_COLOR.get(k["state"], "")))
    st.markdown("<div class='kq-grid'>" + "".join(cards) + "</div>", unsafe_allow_html=True)
    from . import plates as PL
    st.markdown("<div class='kq-two3'>" + "".join(PL.fig(f"{H_ZH.get(h, h)}：集滿 {x['cap']['need']} 份才下判斷", f"互不重疊、已到期的名單，現在 {x['n']} 份", PL.stamps(x["n"], x["cap"]["need"])) for h, x in v.items()) + "</div>", unsafe_allow_html=True)
    _t(["期間", "規則", "現在", "有沒有觸發"], [[H_ZH.get(h, h), q["rule"], e(q["text"]), "觸發" if q["hit"] else "沒有"] for h, x in v.items() for q in x["kill"]["lines"]], left=(0, 1, 2))
    _t(["期間", *next(iter(v.values()))["robust"]], [[H_ZH.get(h, h), *["過" if y else "沒過" for y in x["robust"].values()]] for h, x in v.items()])
    st.caption("規則先寫好：資料污染立即停；費後超額要滿一個檢查點（中線 12 份、短線 52 份、長線 4 份不重疊）、區間整段在 0 以下、年化差超過 5 個百分點、前後兩半都負；12 個月裡 10 個月排序相關為負只觸發人工檢視；"
               "真實成交滿 60 筆而且滑價超過假設兩倍就退回 0050。上限 0 → 5% → 10% → 25% → 40%，要有證據才往上；再和你的授權額、壓力後餘裕、可成交量取最小。個別帳戶的上限以帳戶頁為準。")
    _protocols()
    _power()


def _protocols() -> None:
    """v3.50.0 兩條寫死的治理協議：停用以後怎麼重來、跨市場沒有重現的因子最多占多少。"""
    from . import lines350 as L
    st.markdown(ui.section("兩條寫死的規矩", "先寫好才有用；事後為了讓某個版本過關而改，等於沒有規矩"), unsafe_allow_html=True)
    w = {k: L.cross_share(L.weights(k, "mid")) for k in ("Q-EQ", "Q16", "OPT-EHO")}
    st.markdown("<div class='kq-two'>"
                f"<div class='kq-rule'><b>停用以後怎麼重來</b><p>{e(L.REBIRTH['text'])}</p></div>"
                f"<div class='kq-rule'><b>跨市場沒有重現的因子，最多占 {L.CROSS_CAP:.0%}</b><p>九個台股價量因子搬到標普 500（2004–2026、含下市）沒有一個重現。之後登錄的新候選，這九個合計不能超過 {L.CROSS_CAP:.0%}，超過就登錄不了。"
                f"正式模型不回頭改。同一天登錄的線：OPT-EHO {w['OPT-EHO']:.1%}，{'符合' if L.check_cap('OPT-EHO', L.weights('OPT-EHO', 'mid')) is None else '超過'}；整合候選 KX 新指定的只有它的一半；Q-EQ {w['Q-EQ']:.1%}、Q16 {w['Q16']:.1%} 是審查者寫死的規格，列為例外。</p></div></div>", unsafe_allow_html=True)


def _power(te: float = 0.18) -> None:
    import json
    from pathlib import Path
    p = Path(__file__).resolve().parent / "data" / "rule_power.json"
    if not p.is_file():
        return
    r = [q for q in json.loads(p.read_text(encoding="utf-8"))["rows"] if q["h"] == "mid" and q["te"] == te]
    st.markdown(ui.section("這些規則有多靈敏", "假設模型真正的年化費後超額是左邊那個數字，模擬兩萬次，看規則會怎麼做（中線、追蹤誤差 18%）"), unsafe_allow_html=True)
    from . import plates as PL
    pick = {q["mu"]: q for q in r}
    ys = ("1y", "2y", "3y", "5y")
    a = PL.curves_plate([{"name": n, "y": [pick[m][f"stop_{y}"] for y in ys], "c": c, "w": w_, "o": o} for m, n, c, w_, o in ((-.2, "每年輸 20%", "ink", 2.8, 1), (-.1, "每年輸 10%", "b", 2.8, 1), (0.0, "和 0050 一樣", "b", 1.8, .55), (.1, "每年贏 10%", "faint", 1.8, 1))], [1, 2, 3, 5], w=560, h=300)
    b = PL.forest_plate([{"name": f"真正超額 {m:+.0%}", "v": pick[m]["pilot10_3y"], "tail": f"{pick[m]['pilot10_3y']:.0%}"} for m in (.1, .05, 0.0, -.05, -.1, -.2)], w=560, fmt=lambda q: f"{q:.0%}", left=130, note=60)
    st.markdown("<div class='kq-two'>" + PL.fig("停用線很慢，壞模型要好幾年才會被停", "累積停用的機率。藍線：真的每年輸一成", a) + PL.fig("好模型也要等", "三年內曾經被放行到 10% 上限的機率", b) + "</div>", unsafe_allow_html=True)
    _t(["真正的年化超額", "一年內停用", "三年內停用", "五年內停用", "三年內曾被放行到 10%", "三年內曾被放行到 25%"],
       [[f"{q['mu']:+.0%}", *[f"{q[k]:.0%}" for k in ("stop_1y", "stop_3y", "stop_5y", "pilot10_3y", "pilot25_3y")]] for q in sorted(r, key=lambda q: q["mu"])])
    st.caption("停用線很慢：每年輸一成的模型，三年內大約只有三分之一會被判停用。所以真正的保護不是停用線，而是「沒有證據以前上限是 0」。上限只在檢查點重算，不因為某幾天好看就放行。")


@st.cache_data(show_spinner=False)
def _table():
    from pathlib import Path

    import pandas as pd
    p = Path(__file__).resolve().parents[1] / "docs" / "v3500" / "factors" / "catalog.csv"
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str).fillna("") if p.is_file() else None


def _weights(t) -> None:
    """v3.49.9 兩張圖：B0 的權重壓在哪裡、同樣的價格因子到美股還有沒有用。"""
    from . import plates as PL
    from .us.view import R5_ZH, round5
    n = lambda x: float(x) if str(x).strip() else None                                                     # noqa: E731
    rows = [{"name": r["名稱"].split("(")[0].split("（")[0], "w": n(r["權重_中線"]), "g": n(r["證據分"])} for r in t.to_dict("records") if n(r["權重_中線"])]
    rows.sort(key=lambda r: -abs(r["w"]))
    weak = sum(abs(r["w"]) for r in rows if (r["g"] or 0) <= 5)
    st.markdown(PL.fig(f"正式模型有 {weak:.0%} 的權重，押在證據分 5 分以下的因子", "中線與短線的權重。黑色＝證據分 5 分以下", PL.weight_plate(rows), "歷史數字來自使用者 App 的驗證報告；證據分的規則在下方說明。"), unsafe_allow_html=True)
    d = round5()
    if d:
        fr = [{"name": R5_ZH[r["factor"]].split("（")[0], "sub": f"全母池排序相關 {r['全期']['ic']:+.3f}", "v": r["全期"]["top"], "lo": r["全期"]["lo"], "hi": r["全期"]["hi"]} for r in d["factors"] if r["H"] == 20]
        st.markdown(PL.fig("同樣的價格因子搬到標普 500，22 年看不出效果", "每個因子的前一成比母池平均多多少（持有 20 日）。橫線是 90% 區間，碰到 0 就是分不出來", PL.forest_plate(fr, fmt=lambda q: f"{q:+.2%}"),
                           f"標普 500 時點成分股、含下市，2004 年到 {d['asof']}；{d['tests']} 項檢查 {d['supported']} 項支持。細節在美股頁「驗證與說明」。"), unsafe_allow_html=True)


def _catalog(res: dict) -> None:
    t = _table()
    if t is None:
        return _wait("因子總表")
    _weights(t)
    a, b, c = st.columns([2, 2, 2])
    q = a.text_input("找因子", placeholder="代號或名稱", key="cat_q")
    g = b.selectbox("分類", ["全部", *dict.fromkeys(t["分類"])], key="cat_g")
    s = c.selectbox("狀態", ["全部", *dict.fromkeys(t["狀態"])], key="cat_s")
    x = t[(t["分類"] == g if g != "全部" else True) & (t["狀態"] == s if s != "全部" else True)] if g != "全部" or s != "全部" else t
    if q:
        x = x[x["id"].str.contains(q, case=False, regex=False) | x["名稱"].str.contains(q, case=False, regex=False) | x["定義"].str.contains(q, case=False, regex=False)]
    st.caption(f"共 {len(t)} 項，現在顯示 {len(x)} 項。證據分是規則計分（資料時點、開發期、歷史留出與近一年同號、覆蓋、前瞻），衡量因子站不站得住，不是預期報酬；沒有前瞻以前最高 8 分。歷史數字截至 2026-12-15。")
    show = ["id", "名稱", "狀態", "證據分", "證據分二版", "二版待證", "權重_短線", "權重_中線", "權重_長線", "IC_全期", "t_全期", "IC_近一年", "定義", "可用時間", "用在哪裡", "處理與理由", *(["跨市場檢查"] if "跨市場檢查" in x else []), "出處", "分類"]
    st.dataframe(x[show], hide_index=True, width="stretch", height=430)
    st.download_button("下載完整因子總表（CSV）", t.to_csv(index=False).encode("utf-8-sig"), "KOSTO_因子總表.csv", "text/csv", key="cat_dl")


def _influence(res: dict) -> None:
    """v3.50.0（RC16 T09）權重寫多少是一回事，實際左右名次多少是另一回事。"""
    x = res.get("influence") or {}
    if not x.get("h"):
        return _wait("各條線的實際影響力")
    from . import plates as PL
    h = st.segmented_control("期間", list(x["h"]), default="mid" if "mid" in x["h"] else list(x["h"])[0], format_func=lambda k: H_ZH.get(k, k), key="expo_h") or "mid"
    ls = x["h"].get(h) or {}
    b = (ls.get("B0") or {}).get("avg")
    if not b:
        return _wait("這個期間的影響力")
    i = int(max(range(len(x["families"])), key=lambda k: b["actual"][k]))
    rows = [{"name": k, "note": f"最大 {p['avg']['max']:.0%}・有效 {p['avg']['eff_n']:.0f} 個", "v": p["avg"]["actual"], "u": p["avg"]["nominal"]} for k, p in ls.items()]
    st.markdown(PL.fig(f"正式模型的名次，{b['actual'][i]:.0%} 由{x['families'][i]}決定，權重只寫 {b['nominal'][i]:.0%}", "長條＝實際左右名次的比例，黑線＝權重寫的比例；最近 60 個換股日平均，橫列合計 100%", PL.matrix(rows, x["families"], "線"),
                       "實際＝這一族的分數對總分變異的貢獻。因子彼此同方向時，影響力會比權重大；斜紋是和總分反向。"), unsafe_allow_html=True)
    _t(["線", "前八名和 B0 相同", "整個母池名次相關", "最大單一因子", "最大單一權重", "有效因子數"], [[e(k), "–" if "overlap" not in p["avg"] else f"{p['avg']['overlap']:.1f} 檔", "–" if "corr" not in p["avg"] else f"{p['avg']['corr']:.2f}", e(p["now"]["max_f"]), f"{p['avg']['max']:.1%}", f"{p['avg']['eff_n']:.1f}"] for k, p in ls.items()], left=(0, 3))
    g = (x.get("screen") or {}).get(h) or {}
    if g:
        st.caption(f"「綜合評分」頁的分數（全市場百分位、族內平均）和影子線 W16（同母池線性加總）不是同一個分數：同一天、同一批股票，前八名平均只有 {g['overlap']:.1f} 檔相同，名次相關 {g['corr']:.2f}。W16 的成績不能拿來證明那一頁有效。")
    from .influence import rows as flat
    import pandas as pd
    st.download_button("下載逐日影響力（CSV）", pd.DataFrame(flat(x)).to_csv(index=False).encode("utf-8-sig"), "KOSTO_各線逐日影響力.csv", "text/csv", key="expo_dl")
    st.caption("這張表沒有報酬，只說明每條線押在哪裡。和 B0 重疊越多的線，越難在前瞻裡分出勝負。" + (f"沒算出來的：{e('；'.join(x['errors'][:3]))}。" if x.get("errors") else ""))


def _tilts(res: dict) -> None:
    x = (res.get("evidence2") or {}).get("tilts") or {}
    if not x.get("rows"):
        return _wait("名次斜率對照")
    _t(["版本", "最大單席", "費後年化對數超額", "最大回撤", "換手", "和等權差（90% 區間）"], [[e(r["version"]), _p(r.get("max_seat"), 1, False), _p(r.get("excess_log_yr")), _p(r.get("mdd"), 1, False), _p(r.get("turnover"), 0, False), _ci(r)] for r in x["rows"]])
    st.caption(f"{e(x['verdict'])}。{'每一期選股完全相同，只差資金分配。' if x.get('same_picks') else ''}真實前瞻的同名單對照在「上線以來」表：到 2026-12-15 為止，短線 28 份、中線 14 份，現行斜率都比等權略差（−0.13、−0.16 個百分點），樣本太少不能下結論。")
    s = (res.get("evidence2") or {}).get("horizons") or {}
    if s.get("rows"):
        _t(["短線標籤", "費後年化對數超額", "最大回撤", "5 日排序相關"], [[e(r["version"]), _p(r.get("excess_log_yr")), _p(r.get("mdd"), 1, False), "–" if r.get("ic5") is None else f"{r['ic5']:+.3f}"] for r in s["rows"]])
        st.caption(e(s["note"]) + f"改用純 5 日標籤，平均每期換 {s['swap']:.1f} 檔。")


def _tops(res: dict) -> None:
    x = (res.get("evidence2") or {}).get("tops") or {}
    if not x.get("rows"):
        return _wait("因子前一成對照")
    f = lambda v: "–" if v is None or v != v else f"{v:+.3f}"                                              # noqa: E731
    from . import plates as PL
    fr = [{"name": r["name"].split("(")[0].split("（")[0], "sub": f"權重 {r['weight']:+.3f}", "v": r["holdout_top"], "lo": r["holdout_lo"], "hi": r["holdout_hi"]} for r in x["rows"]]
    st.markdown(PL.fig("每個因子的前一成，有沒有贏過母池平均", "歷史留出期、持有 20 日；實心點＝90% 區間沒有碰到 0", PL.forest_plate(fr, fmt=lambda q: f"{q:+.1%}")), unsafe_allow_html=True)
    _t(["因子", "權重", "整體排序：開發期", "歷史留出期", "前一成減母池：開發期", "90% 區間", "歷史留出期", "90% 區間", "讀法"],
       [[e(r["name"]), f"{r['weight']:+.3f}", f(r["dev_ic"]), f(r["holdout_ic"]), _p(r["dev_top"], 2), f"{_p(r['dev_lo'], 2)}～{_p(r['dev_hi'], 2)}", _p(r["holdout_top"], 2), f"{_p(r['holdout_lo'], 2)}～{_p(r['holdout_hi'], 2)}", e(r["read"])]
        for r in x["rows"]], left=(0, 8))
    st.caption(e(x["text"]) + "。我們只買前幾名，所以整體排序有用、前一成沒用的因子，幫助有限。這張表不改權重。")


def _incr(res: dict) -> None:
    x = (res.get("evidence2") or {}).get("increments") or {}
    if not x.get("rows"):
        return _wait("因子增量")
    f = lambda v: "–" if v is None or v != v else f"{v:+.3f}"                                              # noqa: E731
    _t(["因子", "覆蓋", "不重疊期數", "單獨排序相關", "扣掉現有訊號後", "90% 區間"], [[e(r["factor"]), _p(r["cover"], 0, False), str(r["independent"]), f(r["ic"]), f(r["partial"]), f"{f(r['lo'])}～{f(r['hi'])}"] for r in x["rows"]])
    st.caption(f"控制變數：{e(x['controls'])}。一共 {x['tests']} 項，就算全部沒用，平均也會有約 {x['expected_false']} 項的 90% 區間碰巧不含 0。集保與財報類資料期間短，區間寬是正常的。")
    m = (res.get("evidence2") or {}).get("matched") or {}
    if m.get("all"):
        _t(["母池配對", "期數", "入選減未入選", "90% 區間"], [["全部", str(m["all"]["dates"]), _p(m["all"]["diff"], 2), f"{_p(m['all']['lo'], 2)}～{_p(m['all']['hi'], 2)}"]] + [[e(r["age"]), str(r["dates"]), _p(r["diff"], 2), f"{_p(r['lo'], 2)}～{_p(r['hi'], 2)}"] for r in m["by_age"]])
        st.caption(e(m["note"]))


def _b1c(res: dict) -> None:
    x = res.get("b1c") or {}
    if not x.get("h"):
        return _wait("修正基準 B1c")
    _t(["期間", "名單進", "名單出", "缺件不新買", "平均每期換幾檔"], [[H_ZH.get(h, h), " ".join(r["in"]) or "無", " ".join(r["out"]) or "無", str(r.get("gated", 0)), f"{r.get('swap_mean', 0):.1f}"] for h, r in x["h"].items()], left=(0, 1, 2))
    gb = {h: r.get("gate_bias") for h, r in x["h"].items() if (r.get("gate_bias") or {}).get("size_pct") is not None}
    if gb:
        st.caption("缺件閘門擋下的股票：" + "；".join(f"{H_ZH.get(h, h)}平均擋 {b['rate']:.1%}，市值百分位平均 {b['size_pct']:.0%}" for h, b in gb.items()) + "（母池平均是 50%；明顯低於 50% 表示閘門偏向留下大型股）。")
    w = x.get("waterfall") or {}
    if w.get("rows"):
        g = lambda r, k, c: _p((r.get(k) or {}).get(c))                                                    # noqa: E731
        _t(["一次多改一項", "和上一列換幾檔", "和 B0 換幾檔", "開發期超額", "歷史留出期超額", "整段超額"], [[e(r["step"]), f"{r['swap']:.1f}", f"{r['swap_total']:.1f}", g(r, "dev", "excess_cagr"), g(r, "holdout", "excess_cagr"), g(r, "oos", "excess_cagr")] for r in w["rows"]])
        st.caption(e(w["status"]) + "。B1c 從原始列重做母池、籌碼、估值，用可成交的標籤估計，缺值略過，漲跌停照升降單位計算，缺件不新買。排序與交易規則和正式模型相同。")


def _lines(res: dict) -> None:
    r = (res.get("lines") or {}).get("rows")
    if not r:
        return _wait("影子線的正式封存")
    _t(["線", "期間", "正式封存", "到期可比", "不重疊", "比 B0（費後）", "90% 區間", "判斷"], [[x["key"], H_ZH.get(x["h"], x["h"]), str(x["sealed"]), str(x["comparable"]), str(x["independent"]), _p(x["vs_b0"], 2), f"{_p(x['lo'], 2)}～{_p(x['hi'], 2)}", e(x["text"])] for x in r], left=(0, 1, 7))
    st.caption("只算當天 23:00 後定版、事後不能改的名單；「回算」的累積報酬另外列在影子模型表，不能當正式證據。")


def _multi(res: dict) -> None:
    m = (res.get("watch") or {}).get("multi") or {}
    m = {h: x for h, x in m.items() if not x.get("error")}
    if not m:
        return _wait("多重試驗統計")
    n = next(iter(m.values()))["trials"]
    f = lambda v: "–" if v is None else f"{v:.0%}"                                                          # noqa: E731
    _t(["期間", "B0 年化資訊比率", "運氣門檻", f"真的有優勢的機率（試 {n['n']} 個）", f"同左（試 {n['n_strict']:,} 個）", "過度擬合機率", "樣本內最好、樣本外賠錢"],
       [[H_ZH.get(h, h), f"{x['b0'].get('ir', float('nan')):+.2f}", f"{x['b0'].get('hurdle_ir', float('nan')):.2f}", f(x["b0"].get("dsr")), f(x["b0_strict"].get("dsr")), f(x["pbo"].get("pbo")), f(x["pbo"].get("loss_prob"))] for h, x in m.items()])
    st.caption(f"試過的版本數：現行登錄 {n['lines']} 條＋歷史協議裡算過績效的台股候選 {n['history_tw']} 個；參數網格另有約 {n['n_strict']:,} 組，最右邊那欄用它當嚴格版。運氣門檻＝全部沒用時最好的那個會有的資訊比率。"
               "過度擬合機率＝把歷史切 16 塊、所有對半切法裡，樣本內第一名在樣本外掉到後半的比例，50% 等於用丟銅板選模型。")
    _coverage()


def _coverage() -> None:
    """v3.50.0 我們自己的 90% 區間準不準：已知答案的模擬，看區間有沒有涵蓋真值。"""
    from pathlib import Path

    import pandas as pd
    p = Path(__file__).resolve().parents[1] / "docs" / "v3500" / "interval_stress.csv"
    if not p.is_file():
        return
    from . import plates as PL
    x = pd.read_csv(p, encoding="utf-8-sig")
    x = x[x["波動群聚"] == 0]
    st.markdown(ui.section("我們的 90% 區間，真的有九成把握嗎", "用已知答案的假資料試兩千次，數一數區間有幾次把正確答案包進去"), unsafe_allow_html=True)
    zh = {1: "不重疊", 4: "重疊 4 期（中線）", 12: "重疊 12 期（長線）"}
    rows = [{"name": f"{zh[int(r['重疊份數'])]}、{int(r['期數'])} 期", "sub": f"持續性風險占 {r['持續性風險占比']:.0%}", "a": r["舊_涵蓋率"], "b": r["新_涵蓋率"]} for r in x.to_dict("records") if int(r["期數"]) in (60, 150) and int(r["重疊份數"]) in (1, 4)]
    st.markdown(PL.fig("舊區間在行情有慣性時只剩五成把握，已經換掉", "空心＝3.49.9 以前的算法，實心＝現在。直線是應該要有的 90%", PL.shift_plate(rows, .90), "docs/v3500/interval_stress.csv；每一格 2,000 次。"), unsafe_allow_html=True)
    st.caption("現在同時用三種算法，取最寬的那一個。樣本只有 60 期而且行情慣性很強時，把握仍然只有七到八成，所以另外規定：不到 150 期，或不重疊不到 12 份，一律只能寫「初步」，不能寫「支持」。")


def _open(res: dict, gap: dict | None) -> None:
    x = res.get("openday") or {}
    if x.get("rows"):
        _t(["規則", "方向", "次數", "扣成本前", "扣成本後", "90% 區間", "多重比較後"], [[e(r["rule"]), e(r["direction"]), str(r["n"]), _p(r.get("gross"), 2), _p(r.get("net"), 2), f"{_p(r.get('lo'), 2)}～{_p(r.get('hi'), 2)}", "通過" if r.get("fdr_ok") and (r.get("lo") or 0) > 0 else "沒過"] for r in x["rows"]], left=(0, 1))
        st.caption(e(x["text"]) + f"。方向與係數只看 {x['train_end']} 以前，成績從 {x['test_from']} 起；用開盤價成交是最樂觀的假設。")
    else:
        _wait("開盤後檢驗")
    g = gap or {}
    if g.get("n"):
        _t(["開盤前封存 × 實際開盤", "平均誤差（基點）"], [["直接猜 0", f"{g['zero']:.0f}"], ["只看費半", f"{g['sox']:.0f}"], ["現行模型", f"{g['model']:.0f}"]])
        st.caption(f"{g['n']} 天正式封存；模型比只看費半少 {g['gain']:+.1f} 基點（90% 區間 {g['lo']:+.1f}～{g['hi']:+.1f}）。{e(g['text'])}。")
    else:
        st.caption("開盤前預測封存：" + e(g.get("error") or g.get("text") or "更新後的下一個交易日清晨開始，每天 08:55 以前封存一份，開盤後和「只看費半」比誤差；滿 60 天才下判斷。"))
