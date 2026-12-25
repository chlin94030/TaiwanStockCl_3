"""v3.49.7 模型驗證頁：研究證據（M 頭、簡單對照、名次來源、十分位、衰減、同規模母池）與修正基準 B1b。只讀每日研究存好的結果，不在這裡重新挑模型。"""
from __future__ import annotations

import streamlit as st

from . import ui
from .frontpage import H_ZH


def _p(x, d=1, plus=True) -> str:
    return "–" if x is None or x != x else (f"{x:+.{d}%}" if plus else f"{x:.{d}%}")


def _ci(r, k="vs_") -> str:
    if r.get(f"{k}lo") is None or r.get(f"{k}lo") != r.get(f"{k}lo"):
        return "–"
    return f"{_p(r.get(f'{k}diff_yr'))}（{_p(r[f'{k}lo'])}～{_p(r[f'{k}hi'])}）"


def render(res: dict | None, compute=None) -> None:
    res = res or {}
    st.markdown(ui.section("研究證據：每次只動一件事", "同一份資料、同一套交易與成本；中線是主要問題"), unsafe_allow_html=True)
    ev = res.get("evidence")
    if not ev:
        st.info("目前的研究結果還沒有這些對照。更新後的下一次每日研究會自動產生，也可以現在用手上的資料包計算。")
        if compute is not None and st.button("現在計算（約 1 分鐘）", key="ev_run"):
            with st.spinner("計算中…"):
                res = {**res, **compute()}
                ev = res.get("evidence")
        if not ev:
            _b1b(res)
            return
    st.markdown(f"<div class='kq-warn'>{ui.esc(ev['status'])}。{'這是示範資料的結果，只證明流程能跑，數字沒有意義。' if ev.get('synthetic') else ''}</div>", unsafe_allow_html=True)
    m = ev.get("primary", "mid")
    t = st.tabs(["M 頭", "簡單對照", "名次來源", "分數與門檻", "衰減", "母池"])
    with t[0]:
        _mhead((ev.get("mhead") or {}).get(m) or {})
    with t[1]:
        _simple((ev.get("simple") or {}).get(m) or {})
    with t[2]:
        for h, x in (ev.get("attribution") or {}).items():
            _attr(h, x)
    with t[3]:
        _dec((ev.get("deciles") or {}).get(m) or {})
    with t[4]:
        _decay((ev.get("decay") or {}).get(m) or {})
    with t[5]:
        _pools((ev.get("pools") or {}).get(m) or {})
    if ev.get("errors"):
        st.warning("有幾項沒有算出來：" + "、".join(f"{k}（{v}）" for k, v in ev["errors"].items()))
    _b1b(res)


def _mhead(x: dict) -> None:
    if not x:
        return
    d = x["today"]
    st.markdown("<b>M 頭：避開下跌，還是排掉強勢股？</b>", unsafe_allow_html=True)
    st.markdown(f"<div class='kq-muted'>今天母池 {d['pool']} 檔，量能過關 {d['liquid']} 檔，再過 M 頭限制剩 {d['after_mhead']} 檔；只因 M 頭被擋 {d['only_mhead']} 檔、只因量小 {d['only_liquidity']} 檔、兩項都不過 {d['both']} 檔。</div>",
                unsafe_allow_html=True)
    st.markdown(ui.table(["版本", "費後超額（年）", "絕對報酬（年）", "最大回撤", "最差 5% 日", "未創高天數", "扣最佳 5 日", "相對硬擋（90% 區間）"],
                         [[r["version"], _p(r["excess_log_yr"]), _p(r["abs_log_yr"]), _p(r["mdd"]), _p(r["es5_day"], 2), str(r["recover_days"]), _p(r["ex_best5"]), _ci(r)] for r in x["runs"]], left=(0,)), unsafe_allow_html=True)
    e = (x.get("events") or {}).get("不擋") or []
    st.markdown("<div style='margin-top:10px'><b>被擋下的高分股，對上實際替補的股票</b>（同金額、扣同樣成本）</div>", unsafe_allow_html=True)
    st.markdown(ui.table(["當時市場", "日期數", "被擋股", "替補股", "差（90% 區間）", "被擋股最差 5%", "替補股最差 5%", "60 日內回升 被擋／替補"],
                         [[r["state"], str(r["dates"]), *([_p(r["blocked"]), _p(r["repl"]), f"{_p(r['diff'])}（{_p(r['lo'])}～{_p(r['hi'])}）", _p(r["es5_blocked"]), _p(r["es5_repl"]),
                                                           f"{_p(r['recover60_blocked'], 0, False)}／{_p(r['recover60_repl'], 0, False)}"] if r["dates"] else ["–"] * 6)] for r in e], left=(0,)), unsafe_allow_html=True)
    st.caption("區間跨過 0 就是看不出差別。取消或放寬 M 頭排除只登錄為影子線 MH-N、MH-D，正式名單照舊。")


def _simple(x: dict) -> None:
    if x.get("error") or not x:
        st.info(x.get("error") or "沒有結果")
        return
    st.markdown(f"<b>簡單對照：</b>{ui.esc(x['verdict'])}", unsafe_allow_html=True)
    st.markdown(ui.table(["版本", "費後超額（年）", "最大回撤", "滑價加倍", "晚一天", "量減半", "換手", "相對簡單對照（90% 區間）"],
                         [[ui.esc(r["version"]), _p(r["excess_log_yr"]), _p(r["mdd"]), _p(r["robust"]["滑價加倍"]), _p(r["robust"]["晚一天成交"]), _p(r["robust"]["可成交量減半"]), _p(r["turnover"], 0, False), _ci(r)] for r in x["rows"]],
                         left=(0,)), unsafe_allow_html=True)
    st.caption("規則先寫好：複雜版要同時有較高的費後超額（區間下緣大於 0）而且回撤沒有更深，才算比簡單版好；否則兩者並列，都不加碼信任。")


def _attr(h: str, x: dict) -> None:
    if not x.get("rows"):
        return
    st.markdown(f"<b>{H_ZH.get(h, h)}：名次差異來自哪裡</b>（{x['dates']} 個換股日的分布）", unsafe_allow_html=True)
    st.markdown(ui.table(["來源", "名目權重", "實際占比 中位數", "10%～90%"], [[r["source"], _p(r["nominal"], 1, False), _p(r["median"], 1, False), f"{_p(r['p10'], 0, False)}～{_p(r['p90'], 0, False)}"] for r in x["rows"]], left=(0,)),
                unsafe_allow_html=True)
    st.caption(f"動能＋營收合計占名次差異 {x['trend'][1]:.0%}（{x['trend'][0]:.0%}～{x['trend'][2]:.0%}），超過 55% 的日子占 {x['trend_over_55']:.0%}"
               + (f"；兩個主要動能因子的相關中位數 {x['rho_rs_mom'][1]:.2f}" if x.get("rho_rs_mom") else "") + "。影子線 CAP55 測試把上限壓到 55%。")


def _dec(x: dict) -> None:
    if not x.get("table"):
        st.info(x.get("error") or "沒有結果")
        return
    st.markdown(f"<b>{ui.esc(x['text'])}</b>", unsafe_allow_html=True)
    st.markdown(ui.table(["分數組（1＝最高）", "日期數", "費後相對 0050 中位數", "平均（90% 區間）", "虧輸比例", "最差 5%"],
                         [[str(r["decile"]), str(r["dates"]), _p(r["median"]), f"{_p(r['mean'])}（{_p(r['lo'])}～{_p(r['hi'])}）", _p(r["loss"], 0, False), _p(r["es5"])] for r in x["table"]], left=(0,)), unsafe_allow_html=True)
    st.markdown(ui.table(["檢驗段", "以前資料選出的門檻", "訓練平均", "下一段平均", "同段全池"], [[f"{r['from']}～{r['to']}", f"前 {r['cut']}0%", _p(r["train"]), _p(r["test"]), _p(r["all"])] for r in x["walk"]], left=(0, 1)),
                unsafe_allow_html=True)
    st.caption("門檻只用之前已到期的資料挑，鎖定後才看下一段。分數沒有校準成機率，任何頁面都不寫勝率。")


def _decay(x: dict) -> None:
    rows = x.get("rows") or []
    if rows:
        ks = [k for k in rows[0] if isinstance(rows[0][k], dict)]
        st.markdown(ui.table(["持有", "不重疊份數", "前 8 名比同池", *ks], [[f"{r['H']} 日", str(r["independent"]), f"{_p(r['top8_vs_pool'])}（{_p(r['top8_lo'])}～{_p(r['top8_hi'])}）", *[("–" if r[k]["ic"] is None else f"{r[k]['ic']:+.3f}") for k in ks]] for r in rows], left=(0,)),
                    unsafe_allow_html=True)
        st.caption("同一個母池、同一組分數，只改持有天數；數字是當天名次與之後報酬的等級相關。")


def _pools(x: dict) -> None:
    if x.get("rows"):
        st.markdown(ui.table(["母池", "檔數", "費後超額（年）", "最大回撤", "每月換股", "入池比池外", "最大產業", "相對流動性池（90% 區間）"],
                             [[r["pool"], str(r["size"]), _p(r["excess_log_yr"]), _p(r["mdd"]), _p(r["monthly_change"], 0, False), _p(r["in_minus_out"], 2), f"{ui.esc(r['top_sector'][0])} {r['top_sector'][1]:.0%}" if r.get("top_sector") else "–", _ci(r)] for r in x["rows"]],
                             left=(0, 6)), unsafe_allow_html=True)
        st.caption(x["ranking"] + "。先確定母池本身有沒有增益，再談池內排名。")


def _b1b(res: dict) -> None:
    b = res.get("b1b") or {}
    st.markdown(ui.section("修正基準 B1b", "排序與交易規則和正式模型一樣，只修正輸入；每天平行封存、各記一本帳"), unsafe_allow_html=True)
    if not b.get("h"):
        st.info("還沒有資料。要用 3.49.7 以後的每日研究重建資料包才會開始。")
        return
    m = b.get("meta") or {}
    st.markdown(ui.table(["期間", "母池", "名單進", "名單出", "母池進／出", "名單平均重疊", "整段樣本外超額 正式／修正", "回撤 正式／修正"],
                         [[H_ZH.get(h, h), x["pool"], " ".join(x["in"]) or "無", " ".join(x["out"]) or "無", f"{x['pool_in']}／{x['pool_out']}", _p(x["overlap_mean"], 0, False),
                           f"{_p((x['oos'].get('B0') or {}).get('excess_cagr'))}／{_p((x['oos'].get('B1b') or {}).get('excess_cagr'))}", f"{_p((x['oos'].get('B0') or {}).get('mdd'))}／{_p((x['oos'].get('B1b') or {}).get('mdd'))}"]
                          for h, x in b["h"].items()], left=(0, 1, 2, 3)), unsafe_allow_html=True)
    if m:
        st.caption("今天合格股票 " + str(m.get("eligible")) + " 檔；融資：" + "、".join(f"{k} {v}" for k, v in (m.get("margin") or {}).items()) + "；估計 ROE：" + "、".join(f"{k} {v}" for k, v in (m.get("roe") or {}).items())
                   + f"；法人歷史不足 {m.get('inst_short')} 檔；籌碼轉移缺值 {m.get('hands_missing')} 檔（正式模型把其中 {m.get('hands_filled_as_zero_by_b0')} 檔當成沒有變化）。")
        st.caption("還缺：" + "、".join(m.get("missing_evidence") or []) + f"。資料庫裡已下市或停止交易的股票 {(m.get('delisted') or {}).get('n')} 檔，有產業分類的 {(m.get('delisted') or {}).get('with_sector')} 檔。")
