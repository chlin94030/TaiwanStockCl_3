"""v3.49.8 模型驗證頁：停用與試行、因子總表、名次斜率、因子增量、B1c 逐項差異、影子封存、多重試驗、開盤後檢驗。只讀每日研究存好的結果。"""
from __future__ import annotations

import streamlit as st

from . import ui
from .evidence_page import _ci, _p
from .frontpage import H_ZH

e = ui.esc
STATE_COLOR = {"停用": "#9c1854", "退回基準": "#9c1854", "人工檢視": "#8a5a00", "延長觀察": "#2552aa", "還沒到檢查點": "#5c667a"}


def _t(head, rows, left=(0,), ph=None):
    """ph＝手機版的小卡（每列一張）；沒有給就用同一張表，欄位多的可以左右滑。"""
    t = ui.table(head, rows, left=left)
    st.markdown(ui.resp(t, "".join(ph)) if ph else t, unsafe_allow_html=True)


def _wait(what: str) -> None:
    st.info(f"還沒有{what}。更新後的下一次每日研究會自動產生。")


def render(res: dict | None, gap: dict | None = None) -> None:
    res = res or {}
    st.markdown(ui.section("停用、試行與因子證據", "先看能不能用，再看為什麼；歷史數字只說明原因，不是換模理由"), unsafe_allow_html=True)
    if (res.get("evidence2") or res.get("evidence") or {}).get("synthetic"):
        st.markdown("<div class='kq-warn'>這是示範資料算出來的，只證明流程能跑，數字沒有意義；因子總表的歷史數字除外（真實報告）。</div>", unsafe_allow_html=True)
    t = st.tabs(["停用與試行", "因子總表", "押在哪裡", "名次斜率", "因子前段", "因子增量", "B1c 差異", "影子封存", "多重試驗", "開盤後", "逐項移除", "重估與權重", "選池與籌碼", "應封清單"])
    for tab, fn in zip(t, (_verdicts, _catalog, _influence, _tilts, _tops, _incr, _b1c, _lines, _multi, lambda r: _open(r, gap), _drop, _clocks, _chips, _due)):
        with tab:
            fn(res)


def _verdicts(res: dict) -> None:
    """v3.51.0 三個互不混用的數字：證據上限、同意的試行、此刻可新增（kosto.capgate）。gates 由 App 傳進來；沒有傳（獨立檢視報告）就用研究結果自己算，帳戶一律當沒有授權。"""
    from . import capgate as CG
    from . import plates as PL
    V = res.get("verdicts") or {}
    v = V.get("rows")
    g = res.get("_gates") or {h: CG.gate(h, CG.row_evidence(V, h), ((v or {}).get(h) or {}).get("kill"), {}) for h in CG.H}
    st.markdown(PL.gate_plate(g), unsafe_allow_html=True)
    mx, p0 = CG.matrix(g), lambda r, k: f"{r[k]:.0%}" if r[k] != "" else ""                              # noqa: E731
    _t(["期間", "證據上限", "同意的試行", "此刻可新增", "停用線", "擋住的原因"], [[r["期間"], *[p0(r, k) for k in ("證據上限", "同意的試行", "此刻可新增")], e(r["停用線"]), e(r["擋住的原因"])] for r in mx], left=(0, 4, 5),
       ph=[ui.mcard(f"<b>{e(r['期間'])}</b>", f"<b>{p0(r, '此刻可新增')}</b>", f"證據 {p0(r, '證據上限')}、試行 {p0(r, '同意的試行')}" if r["證據上限"] != "" else "三個期間加起來", f"停用線：{e(r['停用線'])}" if r["停用線"] else "") for r in mx])
    if not v:
        _wait("停用線的判定")
    else:
        st.markdown("<div class='kq-two3'>" + "".join(PL.fig(f"{H_ZH.get(h, h)}：集滿 {CG.NEED[h]} 份才下判斷", f"能證明早於開盤、已結清、互不重疊的名單，現在 {x['n']} 份", PL.stamps(x["n"], CG.NEED[h])) for h, x in v.items()) + "</div>", unsafe_allow_html=True)
        ks = [(H_ZH.get(h, h), q) for h, x in v.items() for q in x["kill"]["lines"]]
        _t(["期間", "規則", "現在", "有沒有觸發"], [[h, q["rule"], e(q["text"]), "觸發" if q["hit"] else "沒有"] for h, q in ks], left=(0, 1, 2),
           ph=[ui.mcard(f"<b>{h}</b>　{e(q['rule'])}", "<b>觸發</b>" if q["hit"] else "沒有觸發", e(q["text"])) for h, q in ks])
        _t(["期間", *next(iter(v.values()))["robust"]], [[H_ZH.get(h, h), *["過" if y else "沒過" for y in x["robust"].values()]] for h, x in v.items()])
    st.caption(f"放行：封存時間能證明早於開盤、每一席結清、互不重疊，兩邊都扣成本；中線、長線滿 {CG.NEED['mid']} 份、短線滿 {CG.NEED['short']} 份才看第一次，保守下緣大於 0 才給 {CG.PILOT:.0%}。不會自動往上跳：10% 以上要另一筆核准、滿 {CG.FILLS} 筆真實成交而且核帳沒有差、六項壓力都過、至少兩次檢查點。"
               "停用：資料污染立即停；費後超額要到檢查點、區間整段在 0 以下、年化差超過 5 個百分點、前後兩半都負；12 個月裡 10 個月排序相關為負＝人工檢視，期間不新增。各期間各自取得資格，帳戶合計最多 40%。")
    with st.expander("我想先用小額試，收集真實成交成本，要怎麼開"):
        st.markdown(ui.bullets(["在 GitHub 打開 <code>config/signoff.yaml</code>，把下面這段貼進去（日期改成你的），commit。到期自動失效。", "這是你自己同意的試行，只為了知道真實滑價，和模型有沒有用無關；最多 5%。",
                                "開了以後，資料過期、沒定版、觸及停用線、成交沒核帳，仍然會回到 0%。系統只提示，不下單、不接券商。"]), unsafe_allow_html=True)
        st.code(CG.snippet(), language="yaml")
    with st.expander("這些規矩有多嚴（模擬：會看錯幾次、多久才會停用、停用以後怎麼重來）"):      # v3.57.0 平常不用看，收起來
        _protocols()
        _size()
        _power()


def _size() -> None:
    """v3.51.0（RC17 7.1）放行規則的誤放率：把真正沒有用的模型丟進去，五次檢查合計會放行多少次。"""
    from . import capgate as CG
    from . import plates as PL
    d = CG.size_table()
    if not d:
        return
    st.markdown(ui.section("這條放行規則會看錯幾次", f"把真正沒有用的模型丟進去跑 {d['R']:,} 次，反覆檢查也算在內；門檻先用一批亂數找好，再用另一批沒看過的亂數驗收"), unsafe_allow_html=True)
    w = {}
    for r in d["rows"]:
        k = (r["期間"], r["自相關"])
        q = w.setdefault(k, {"new": 0.0, "old": 0.0, "post": 0.0, "stop": 0.0})
        for a, b in (("new", "新規則：全部檢查點誤放"), ("old", "舊：全部檢查點"), ("post", "舊：後驗（全部檢查點）"), ("stop", "停用線誤停（全部檢查點）")):
            q[a] = max(q[a], r[b])
    a = PL.shift_plate([{"name": H_ZH[h], "sub": f"相鄰名單自相關 {p:g}", "a": x["post"], "b": x["new"]} for (h, p), x in w.items()], d["alpha"], w=560, left=130, note=110, fmt=lambda q: f"{q:.0%}", both=True)
    pw = d["power"]["mid"]
    b = PL.curves_plate([{"name": f"年化資訊比率 {q['ir']:g}", "y": [q[str(k)] for k in range(1, 6)], "c": c, "w": z, "o": o} for q, (c, z, o) in zip(pw, (("faint", 1.8, 1), ("b", 1.8, .55), ("b", 2.8, 1), ("ink", 2.8, 1)))], [1, 2, 3, 4, 5], w=560, h=300, both=True, xlab=lambda i: f"第 {i} 次")
    st.markdown("<div class='kq-two'>" + PL.fig("舊規則反覆看，沒有用的模型有三成以上會被放行", "五次檢查合計的誤放率，每一列取最壞的情境。空心＝舊規則，實心＝新規則，直線＝5%", a) + PL.fig("代價是好模型也要等", "中線在第幾次檢查點以前被放行的機率（一次約一年）", b) + "</div>", unsafe_allow_html=True)
    _t(["期間", "相鄰名單自相關", "新規則誤放", "舊：單看 90% 下緣", "舊：後驗機率 80%", "停用線誤停"], [[H_ZH[h], f"{p:g}", *[f"{x[k]:.1%}" for k in ("new", "old", "post", "stop")]] for (h, p), x in w.items()])
    st.caption(f"門檻（t 值）：短線 {d['crit']['short']:.2f}、中線 {d['crit']['mid']:.2f}、長線 {d['crit']['long']:.2f}。名單的自相關估計值超過 {d['phi_max']:.2f} 就只觀察。停用線沒有改，但它的誤停率也不低：沒有用但也不差的模型，五次檢查合計有一到四成會被停掉；"
               "停用的代價只是回到 0050，所以保留。情境是模擬的，真實名單可能更糟；這只證明規則不會因為運氣而亂放行。")


def _protocols() -> None:
    """v3.50.0 兩條寫死的治理協議：停用以後怎麼重來、跨市場沒有重現的因子最多占多少。"""
    from . import lines350 as L
    st.markdown(ui.section("兩條寫死的規矩", "先寫好才有用；事後為了讓某個版本過關而改，等於沒有規矩"), unsafe_allow_html=True)
    w = {k: L.cross_share(L.weights(k, "mid")) for k in ("Q-EQ", "Q16", "OPT-EHO")}
    st.markdown("<div class='kq-two'>"
                f"<div class='kq-rule'><b>停用以後怎麼重來</b><p>{e(L.REBIRTH['text'])}</p></div>"
                f"<div class='kq-rule'><b>跨市場沒有重現的因子，最多占 {L.CROSS_CAP:.0%}</b><p>九個台股價量因子搬到標普 500（2004–2026、含下市）沒有一個重現。之後登錄的新候選，這九個（連同一件事的其他算法）合計不能超過 {L.CROSS_CAP:.0%}，超過就登錄不了。"
                f"正式模型不回頭改。規則同一天登錄的四條線，中線用同一把尺重算：OPT-EHO {w['OPT-EHO']:.1%}、Q-EQ {w['Q-EQ']:.1%}、Q16 {w['Q16']:.1%} 都超過，KX 新指定的部分是 {L.KX_MIX * w['OPT-EHO']:.1%}。它們改列例外：只觀察，不能升級；例外綁定登錄當時的權重，內容改了就失效。</p></div></div>", unsafe_allow_html=True)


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
    a = PL.curves_plate([{"name": n, "y": [pick[m][f"stop_{y}"] for y in ys], "c": c, "w": w_, "o": o} for m, n, c, w_, o in ((-.2, "每年輸 20%", "ink", 2.8, 1), (-.1, "每年輸 10%", "b", 2.8, 1), (0.0, "和 0050 一樣", "b", 1.8, .55), (.1, "每年贏 10%", "faint", 1.8, 1))], [1, 2, 3, 5], w=560, h=300, both=True)
    b = PL.forest_plate([{"name": f"真正超額 {m:+.0%}", "v": pick[m]["pilot10_3y"], "tail": f"{pick[m]['pilot10_3y']:.0%}"} for m in (.1, .05, 0.0, -.05, -.1, -.2)], w=560, fmt=lambda q: f"{q:.0%}", left=130, note=60, both=True)
    st.markdown("<div class='kq-two'>" + PL.fig("停用線很慢，壞模型要好幾年才會被停", "累積停用的機率。藍線：真的每年輸一成", a) + PL.fig("舊規則太容易放行", "3.50.0 以前的規則，三年內曾經給到 10% 的機率；和 0050 一樣的模型也有機會", b) + "</div>", unsafe_allow_html=True)
    _t(["真正的年化超額", "一年內停用", "三年內停用", "五年內停用", "三年內曾被放行到 10%", "三年內曾被放行到 25%"],
       [[f"{q['mu']:+.0%}", *[f"{q[k]:.0%}" for k in ("stop_1y", "stop_3y", "stop_5y", "pilot10_3y", "pilot25_3y")]] for q in sorted(r, key=lambda q: q["mu"])])
    st.caption("停用線很慢：每年輸一成的模型，三年內大約只有三分之一會被判停用。所以真正的保護不是停用線，而是「沒有證據以前上限是 0」。放行 10%、25% 的欄位是 3.50.0 以前的舊規則，留著對照，現在不用了。")


@st.cache_data(show_spinner=False)
def _table():
    from pathlib import Path

    import pandas as pd
    r = Path(__file__).resolve().parents[1] / "docs"
    p = next((q for q in (r / "v3550" / "factors" / "catalog.csv", r / "v3540" / "factors" / "catalog.csv", r / "v3530" / "factors" / "catalog.csv", r / "v3520" / "factors" / "catalog.csv", r / "v3510" / "factors" / "catalog.csv", r / "v3500" / "factors" / "catalog.csv") if q.is_file()), None)
    return pd.read_csv(p, encoding="utf-8-sig", dtype=str).fillna("") if p else None


def _weights(t) -> None:
    """v3.49.9 兩張圖：B0 的權重壓在哪裡、同樣的價格因子到美股還有沒有用。"""
    from . import plates as PL
    from .us.view import R5_ZH, round5
    n = lambda x: float(x) if str(x).strip() else None                                                     # noqa: E731
    rows = [{"name": r["名稱"].split("(")[0].split("（")[0], "w": n(r["權重_中線"]), "g": n(r["證據分"])} for r in t.to_dict("records") if n(r["權重_中線"])]
    rows.sort(key=lambda r: -abs(r["w"]))
    weak = sum(abs(r["w"]) for r in rows if (r["g"] or 0) <= 5)
    st.markdown(PL.fig(f"正式模型有 {weak:.0%} 的權重，押在證據分 5 分以下的因子", "中線與短線的權重。黑色＝第一版證據分 5 分以下；第三版把前瞻也算進去，最高的因子只有 4.5 分", PL.weight_plate(rows, both=True), "歷史數字來自使用者 App 的驗證報告；證據分的規則在下方說明。"), unsafe_allow_html=True)
    d = round5()
    if d:
        fr = [{"name": R5_ZH[r["factor"]].split("（")[0], "sub": f"全母池排序相關 {r['全期']['ic']:+.3f}", "v": r["全期"]["top"], "lo": r["全期"]["lo"], "hi": r["全期"]["hi"]} for r in d["factors"] if r["H"] == 20]
        st.markdown(PL.fig("同樣的價格因子搬到標普 500，22 年看不出效果", "每個因子的前一成比母池平均多多少（持有 20 日）。橫線是 90% 區間，碰到 0 就是分不出來", PL.forest_plate(fr, fmt=lambda q: f"{q:+.2%}", both=True),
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
    st.caption(f"共 {len(t)} 項，現在顯示 {len(x)} 項。證據分衡量因子站不站得住，不是預期報酬。第三版分五欄，滿分 10，沒驗的寫待證、給 0，分母不縮小：定義與時點 2、母池覆蓋 1、樣本外穩定 2、增量與摩擦 2、正式前瞻 3。歷史數字截至 2026-12-15。")
    show = ["id", "名稱", "狀態", *(["證據分三版", "三版待證"] if "證據分三版" in x else []), "證據分", "證據分二版", "權重_短線", "權重_中線", "權重_長線", "IC_全期", "t_全期", "IC_近一年", "定義", "可用時間", "用在哪裡", "處理與理由", *(["跨市場檢查"] if "跨市場檢查" in x else []), "出處", "分類"]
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
    if "drop" in b:
        _layers(x, ls, h)
    g = (x.get("screen") or {}).get(h) or {}
    if g:
        st.caption(f"「綜合評分」頁的分數（全市場百分位、族內平均）和影子線 W16（同母池線性加總）不是同一個分數：同一天、同一批股票，前八名平均只有 {g['overlap']:.1f} 檔相同，名次相關 {g['corr']:.2f}。W16 的成績不能拿來證明那一頁有效。")
    from .influence import rows as flat
    import pandas as pd
    st.download_button("下載逐日影響力（CSV）", pd.DataFrame(flat(x)).to_csv(index=False).encode("utf-8-sig"), "KOSTO_各線逐日影響力.csv", "text/csv", key="expo_dl")
    st.caption("這張表沒有報酬，只說明每條線押在哪裡。和 B0 重疊越多的線，越難在前瞻裡分出勝負。" + (f"沒算出來的：{e('；'.join(x['errors'][:3]))}。" if x.get("errors") else ""))


def _layers(x: dict, ls: dict, h: str) -> None:
    """v3.51.0（RC17 5.1、5.2）四種權重不能混著講：係數、左右名次的比例、拿掉以後換掉幾席、跨市場沒有重現的占比（新指定與整體都列）。"""
    from . import lines350 as L
    f = x["families"]
    i, j = f.index("動能"), f.index("營收")
    new = lambda k: "正式模型，不受上限" if k == "B0" else f"{L.KX_MIX * L.cross_share(L.weights('OPT-EHO', h)):.1%}" if k == "KX" else f"{p['avg']['cross']:.1%}" if k in L.KEYS else "登錄早於規則"       # noqa: E731,B023
    rows = []
    for k, p in ls.items():
        a = p["avg"]
        rows.append([e(k), f"{a['nominal'][i] + a['nominal'][j]:.0%}", f"{a['actual'][i] + a['actual'][j]:.0%}", *[f"{v:.1f}" for v in a["drop"]], f"{a['cross']:.1%}", new(k)])
    _t(["線", "動能＋營收：權重寫的", "動能＋營收：左右名次的", *[f"拿掉{n}，八席換掉" for n in f], "跨市場沒有重現：整體", "其中新指定的"], rows)
    st.caption("四件事分開看：① 係數怎麼寫 ② 分數起伏由誰造成（不是獲利來源，也不是持股風險）③ 拿掉一族以後，前八名會換掉幾席 ④ 到美股沒有重現的因子占多少。KX 新指定的部分沒有超過上限，但一半是 B0，整體仍然超過三成，兩個數字都要看。")


def _drop(res: dict) -> None:
    """v3.51.0（RC17 5.4、6.1）每次只動一件事：拿掉或換掉一個成分，看費後差多少、換掉幾檔。全部是看過的歷史。"""
    x = res.get("evidence3") or {}
    if not x:
        return _wait("逐項移除試驗")
    from . import plates as PL
    for k, title, desc in (("rs120", "120 日相對強度，拿掉或減半會怎樣", "只動這一欄，其餘依原比例補足"), ("revrel", "營收相對同業，換一種作法會怎樣", "全市場排名只是另一種作法，不是下界"), ("k1", "KOSTO 母池，一次拿掉一項", "母池大小與下游分數不變，只換誰能進池")):
        r = x.get(k) or {}
        if r.get("error") or not r.get("rows"):
            st.caption(f"{title}：{e(r.get('error') or (x.get('errors') or {}).get(k) or '沒有結果')}")
            continue
        rows = [{"name": q["version"], "sub": f"平均換掉 {q['swap']:.1f} 檔" + (f"、母池換 {q['pool_changed']:.0%}" if "pool_changed" in q else ""), "v": q.get("vs_diff_yr"), "lo": q.get("vs_lo"), "hi": q.get("vs_hi")} for q in r["rows"] if q.get("vs_diff_yr") is not None]
        st.markdown(PL.fig(title, f"{desc}；和原本相比，費後每年差多少（中線、{e(r['pool'])}，歷史回測）。橫線是 90% 區間", PL.forest_plate(rows, left=250, fmt=lambda q: f"{q:+.1%}", both=True), e(r.get("note", ""))), unsafe_allow_html=True)
        _t(["版本", "費後年化對數超額", "開發期年化超額", "歷史留出年化超額", "最大回撤", "平均換掉幾檔"], [[e(q["version"]), _p(q.get("excess_log_yr")), _p(q.get("dev_excess")), _p(q.get("holdout_excess")), _p(q.get("mdd"), 1, False), f"{q['swap']:.1f}"] for q in r["rows"]])
        if (r.get("pit") or {}).get("text"):
            st.caption(e(r["pit"]["text"]) + "。")
    k = x.get("k4") or {}
    if k.get("rows"):
        g = lambda v: "–" if v is None or v != v else f"{v:+.3f}"                                              # noqa: E731
        st.markdown(ui.section("集保持股：四個級距拆開看", "大戶不等於主力；級距看不出是公司派、外資保管、ETF 還是庫藏股"), unsafe_allow_html=True)
        _t(["級距（4 週變化）", "不重疊期數", "單獨排序相關", "扣掉現有訊號", "再扣掉法人買賣超", "90% 區間"], [[e(q["級距"]), str(q.get("independent") or 0), g(q.get("ic")), g(q.get("partial")), g(q.get("partial_ex_inst")), f"{g(q.get('lo'))}～{g(q.get('hi'))}"] for q in k["rows"]])
        if k.get("text"):
            st.caption(e(k["text"]) + "。")
    st.caption(("這是示範資料算的，數字沒有意義。" if x.get("synthetic") else "") + "看過的歷史只能決定下一個要驗誰：拿掉以後比較好，也要用新代號登錄、從零累積前瞻名單。")


def _cells(rows: list[dict], name: str) -> list[list]:
    return [[e(q[name]), _p(q.get("excess_log_yr")), _p(q.get("dev_excess")), _p(q.get("holdout_excess")), _p(q.get("mdd"), 1, False), _p(q.get("turnover"), 0, False), f"{q.get('swap') or 0:.1f}", _ci(q)] for q in rows]


CELLS = ["費後年化對數超額", "開發期年化超額", "歷史留出年化超額", "最大回撤", "換手", "平均換掉幾檔", "和對照差（90% 區間）"]


def _clocks(res: dict) -> None:
    """v3.53.0（RC18 3.4、3.1）回測與實際名單的重估頻率不同，差多少；最後係數由哪一層給。"""
    from .factors import REGISTRY
    x, w = res.get("evidence4") or {}, res.get("weight_bridge") or {}
    if not x and not w:
        return _wait("重估頻率與權重橋")
    for k, zh in (("clocks", "中線"), ("clocks_short", "短線"), ("clocks_long", "長線")):
        r = x.get(k) or {}
        if not r.get("rows"):
            continue
        st.markdown(ui.section(f"{zh}：重估頻率 × 要不要帶原持股", "歷史回測是 B，每天看到的名單是 D；兩條路差多少，回測才能不能拿來講現在的名單"), unsafe_allow_html=True)
        _t(["路徑", *CELLS], _cells(r["rows"], "path"))
        st.caption(f"B 和 D 的前八名平均重疊 {r['overlap']:.0%}，同一天全池排序相關 {r['rank_corr']:.3f}，權重平均差 {r['weight_gap']:.1%}；第一次出現不同名單是 {e(r.get('first_split') or '沒有')}。{e(r.get('note', ''))}")
    st.markdown(ui.section("最後係數是哪一層給的", "四層各寫多少，加起來等於正式權重；對不平會寫出來"), unsafe_allow_html=True)
    for h, b in w.items():
        rows = sorted(b.get("rows") or [], key=lambda q: -abs(q["最後係數"]))
        lay = [k for k in (rows[0] if rows else {}) if k not in ("期間", "因子", "中文", "最後係數", "合計", "差")]
        f = b.get("focus") or {}
        st.markdown(f"<div class='kq-muted'><b>{H_ZH.get(h, h)}</b>　" + "、".join(f"{e(k)} {v:.2%}" for k, v in (b.get("shares") or {}).items()) + (f"　前三大占 {f['前三大']:.1%}、等效 {f['等效因子數']:.1f} 個因子" if "前三大" in f and "等效因子數" in f else "") + "</div>", unsafe_allow_html=True)
        _t(["因子", *lay, "最後係數"], [[e(REGISTRY[q["因子"]].zh if q["因子"] in REGISTRY else q["因子"]), *[f"{q[k]:+.3f}" if abs(q[k]) > 5e-5 else "–" for k in lay], f"{q['最後係數']:+.3f}"] for q in rows if abs(q["最後係數"]) > 5e-5])
        st.caption("和正式權重對平，差小於百萬分之一。" if not b.get("bad") else "對不平：" + e("；".join(b["bad"])))
    st.caption(("示範資料，數字沒有意義。" if x.get("synthetic") else "") + "「每天重估」以前寫得不準：每天都會重算，但名單只在換股日換，正式封存以後不會被之後的重算蓋掉。")


def _chips(res: dict) -> None:
    """v3.53.0（RC18 4.1、3.3、5.1）法人在選池和打分各有多少作用；拿掉一族會怎樣；換組合方法會怎樣。"""
    x = res.get("evidence4") or {}
    if not x:
        return _wait("選池與籌碼的四格試驗")
    r = x.get("poolxchip") or {}
    if r.get("rows"):
        st.markdown(ui.section("法人買超：用在選池，還是用在打分", f"母池大小固定，只換兩件事；中線，法人池用 {e(r['pool'])}（正式模型選的是 {e(r.get('chosen') or '–')}）"), unsafe_allow_html=True)
        _t(["做法", *CELLS], _cells([{**q, "n": f"{q['cell']}　{q['what']}"} for q in r["rows"]], "n"))
        if r.get("effects"):
            _t(["拆開來看", "每年差多少", "90% 區間"], [[e(q["效果"]), _p(q["diff_yr"]), f"{_p(q['lo'])}～{_p(q['hi'])}"] for q in r["effects"]])
        st.caption("籌碼沒有直接加分，不等於沒有影響：法人買超會決定哪些股票能進池。這裡把兩件事分開量。")
    r = x.get("leave_out") or {}
    if r.get("rows"):
        st.markdown(ui.section("拿掉一個因子，或整族拿掉", "其餘依原比例補足；整族拿掉的差，不等於各自拿掉的差相加"), unsafe_allow_html=True)
        _t(["拿掉什麼", *CELLS], _cells(sorted(r["rows"], key=lambda q: (q["kind"] != "基準", q["kind"] != "整族", -(q.get("weight") or 0))), "item"))
    r = x.get("build") or {}
    if r.get("rows"):
        st.markdown(ui.section("同一份分數，換一種組合方法", "滑價放大 1.5 倍、2 倍以後還剩多少"), unsafe_allow_html=True)
        _t(["做法", *CELLS, "滑價 1.5 倍", "滑價 2 倍"], [[*c, _p(q.get("slip_1.5x")), _p(q.get("slip_2x"))] for c, q in zip(_cells(r["rows"], "what"), r["rows"])])
    r = x.get("sector") or {}
    if r.get("rows"):
        st.markdown(ui.section("產業分類用的是今天的版本，分錯多少才會翻", f"把一部分公司隨機換到別的產業，各做 {r.get('seeds', 5)} 次"), unsafe_allow_html=True)
        _t(["分錯的比例", "平均換掉幾檔", "費後超額平均變動", "變動最大的一次"], [[f"{q['分錯比例']:.0%}", f"{q['平均換幾檔']:.1f}", _p(q["費後超額變動"]), _p(q["變動最大"], 1, False)] for q in r["rows"]])
    st.caption(("這是示範資料算的，數字沒有意義。" if x.get("synthetic") else "") + "看過的歷史只能決定下一個要驗誰；這些都沒有登錄成影子線，也不改正式名單。")


def _due(res: dict) -> None:
    """v3.53.0（RC18 6.1、工單 01）應該封存的每一個交易日，恰好一個結果；外部收件時間由 GitHub 伺服器記。"""
    from . import receipts as RC
    m = RC.manifest((res.get("auto") or {}).get("seals"), res.get("receipts"))
    if not len(m):
        return _wait("封存紀錄")
    t = RC.tally(m)
    st.markdown(ui.section("應封的日子，每天一個結果", f"應封 {t['due']} 天：" + "、".join(f"{k} {n}" for k, n in t["by"].items()) + f"；GitHub 收件時間成立 {t['proved']} 天"), unsafe_allow_html=True)
    f = lambda v: str(v).replace("T", " ")[5:16] if v else "–"                                             # noqa: E731
    _t(["資料日", "應封", "結果", "寫入時間", "截止", "GitHub 收件", "外部證明", "原因"], [[r["資料日"], "是" if r["應封"] else "還沒裝", e(r["結果"]), f(r["寫入時間"]), f(r["截止"]), f(r["伺服器收件"]), e(r["外部證明"]) or "–", e(r["原因"]) or "–"] for r in m[::-1].head(60).to_dict("records")], left=(0, 1, 2, 6, 7))
    st.caption(f"最晚 {RC.LAUNCH_BY} 啟動、08:30 截止（不含 08:30）。封存檔只准新增；同一天第二個執行放不進去，內容不同會寫出來。提交時間可以自己指定，所以不拿來當證明。")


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
    st.markdown(PL.fig("每個因子的前一成，有沒有贏過母池平均", "歷史留出期、持有 20 日；實心點＝90% 區間沒有碰到 0", PL.forest_plate(fr, fmt=lambda q: f"{q:+.1%}", both=True)), unsafe_allow_html=True)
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
    _t(["線", "期間", "正式封存", "過了截止不收", "到期可比", "不重疊", "能證明早於開盤", "比 B0（費後）", "90% 區間", "比 0050（兩邊都扣成本）", "判斷"],
       [[x["key"], H_ZH.get(x["h"], x["h"]), str(x["sealed"]), str(x.get("rejected", "–")), str(x["comparable"]), str(x["independent"]), str(x.get("proven", "–")), _p(x["vs_b0"], 2), f"{_p(x['lo'], 2)}～{_p(x['hi'], 2)}", _p(x.get("excess_net_net", x.get("vs_0050")), 2), e(x["text"])] for x in r], left=(0, 1, 10))
    st.caption("只算資料日 23:00 以後、下一個交易日 08:30 以前定版的名單；過了截止才寫下的留著回顧，不算證據。每一席和自己同一段時間的 0050 比。「回算」的累積報酬另外列在影子模型表，不能當正式證據。")
    _seals(res)
    _gate()


def _gate() -> None:
    """v3.51.0（RC17 5.3）登錄資格：哪些線只能觀察、為什麼。"""
    from .gatekeeper import review
    from .loop import load_registry
    r = [x for x in review(load_registry()) if x["state"] not in ("note", "unverified")]
    zh = {"ok": "可以審議", "exempt": "例外，只觀察", "retired": "理由作廢，只觀察", "blocked": "擋下"}
    st.markdown(ui.section("哪些線不能升級", "登錄、每日回算、封存前都檢查同一套規則；升級要用新代號重新登錄、從零累積"), unsafe_allow_html=True)
    _t(["線", "判定", "跨市場沒有重現的因子占比（短／中／長）", "為什麼"], [[e(x["id"]), zh.get(x["state"], x["state"]), "／".join(f"{v:.0%}" for v in (x["share"] or {}).values()) or "–", e(x["why"])] for x in r], left=(0, 1, 2, 3))
    st.caption("占比把「同一件事的不同算法」算在一起：低特異波動有兩個版本，換一個代號不能繞過上限。其他登錄較早的線權重由資料估計，不能用固定權重檢查，一樣只觀察。")


def _seals(res: dict) -> None:
    """v3.51.0（RC17 P0-A）封存時間稽核：哪些紀錄能證明在開盤前就存在。"""
    from . import sealtime as ST
    t = ST.tally(res.get("auto"))
    if not t:
        return
    kinds = ["封存時間早於開盤", "封存鏈可以證明", "沒有封存時間", "過了截止", "收盤預覽", "時間不對", "內容被改過"]
    st.markdown(ui.section("這些名單，真的在開盤前就寫好了嗎", "要當證據，名單必須在資料日 23:00 到下一個交易日 08:30 之間定版；3.50.0 以前沒有存時間，只能靠封存鏈證明"), unsafe_allow_html=True)
    _t(["線", "期間", *kinds], [[e(ln), H_ZH.get(h, h), *[str(x.get(k, 0)) for k in kinds]] for ln, hs in t.items() for h, x in hs.items()], left=(0, 1))
    st.caption("只有前兩欄能當放行依據。沒有封存時間的舊紀錄照樣留著、照樣看得到，但不能拿來說「模型在開盤前就選對了」；這裡不回填、不補時間。")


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
    st.markdown(PL.fig("舊區間在行情有慣性時只剩五成把握，已經換掉", "空心＝3.49.9 以前的算法，實心＝現在。直線是應該要有的 90%", PL.shift_plate(rows, .90, both=True), "docs/v3500/interval_stress.csv；每一格 2,000 次。"), unsafe_allow_html=True)
    st.caption("現在同時用三種算法，取最寬的那一個。樣本只有 60 期而且行情慣性很強時，把握仍然只有七到八成，所以另外規定：不到 150 期，或不重疊不到 12 份，一律只能寫「初步」，不能寫「支持」。")


def _windows(res: dict) -> None:
    """v3.51.0（RC17 6.2）費半大漲大跌以後，台股的報酬發生在哪一段：開盤那一跳賺不到，要看開盤以後還剩多少。"""
    x = ((res.get("evidence3") or {}).get("windows")) or {}
    r = [q for q in x.get("rows") or [] if q.get("毛差") is not None]
    if not r:
        return
    from . import plates as PL
    top = [q for q in r if q["群"] == "連動高的三分之一"]
    rows = [{"name": q["段"].split("（")[0], "sub": q["事件"] + "・" + q["狀態"], "v": q["費後差"] if q["費後差"] is not None else q["毛差"], "lo": q["90%下"], "hi": q["90%上"]} for q in top]
    st.markdown(PL.fig("美股大漲大跌以後，台股還剩多少可以賺", f"和費半連動最高的三分之一，三段報酬減同一段時間的 0050；可交易的兩段已扣成本。{e(x['from'])} 起", PL.forest_plate(rows, left=250, fmt=lambda q: f"{q:+.2%}", both=True), e(x["note"])), unsafe_allow_html=True)
    _t(["事件", "群", "哪一段", "事件日數", "扣成本前", "扣成本後", "成本加倍", "拿掉最大一天"], [[e(q["事件"]), e(q["群"]), e(q["段"]), str(q["事件日數"]), _p(q["毛差"], 2), _p(q["費後差"], 2), _p(q["成本加倍後"], 2), _p(q["拿掉最大一天"], 2)] for q in r], left=(0, 1, 2))
    st.caption("第一段是昨收到開盤，看到消息時已經反映完，只能解釋、不能交易。消息、跳空預測、開盤後規則是三件不同的事，不合成一個勝率。")


def _open(res: dict, gap: dict | None) -> None:
    x = res.get("openday") or {}
    if x.get("rows"):
        _t(["規則", "方向", "次數", "扣成本前", "扣成本後", "90% 區間", "多重比較後", "做得到嗎"], [[e(r["rule"]), e(r["direction"]), str(r["n"]), _p(r.get("gross"), 2), _p(r.get("net"), 2), f"{_p(r.get('lo'), 2)}～{_p(r.get('hi'), 2)}", "過" if r.get("fdr_ok") and (r.get("lo") or 0) > 0 else "沒過", "開盤前就能決定" if r.get("can_do") else "不能：" + e(r.get("why_not") or "舊版結果，沒有標示")] for r in x["rows"]], left=(0, 1, 7))
        st.caption(e(x["text"]) + f"。方向與係數只看 {x['train_end']} 以前，成績從 {x['test_from']} 起；用開盤價成交是最樂觀的假設；要看到開盤價才能決定的規則，統計過了也不列入可用。")
    else:
        _wait("開盤後檢驗")
    _windows(res)
    g = gap or {}
    if g.get("n"):
        _t(["開盤前封存 × 實際開盤", "平均誤差（基點）"], [["直接猜 0", f"{g['zero']:.0f}"], ["只看費半", f"{g['sox']:.0f}"], ["現行模型", f"{g['model']:.0f}"]])
        st.caption(f"{g['n']} 天正式封存；模型比只看費半少 {g['gain']:+.1f} 基點（90% 區間 {g['lo']:+.1f}～{g['hi']:+.1f}）。{e(g['text'])}。")
    else:
        st.caption("開盤前預測封存：" + e(g.get("error") or g.get("text") or "更新後的下一個交易日清晨開始，每天 08:55 以前封存一份，開盤後和「只看費半」比誤差；滿 60 天才下判斷。"))
