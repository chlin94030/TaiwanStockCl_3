"""v3.55.0「歷史驗效」頁：如果過去每一天都照著名單買，會怎樣。先放真的跑過的歷史報告，再放部署後自動跑的逐日盲走與 2013 年起的長歷史。只讀存好的結果。"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import streamlit as st

from . import arena_view as V
from . import deck as DK
from . import proof_view as P
from . import real_view as RV
from .arena_page import card, put
from .arena_view import e, pc, sg

HZ = ("mid", "short", "long")
VER = "v1.9"


@lru_cache(maxsize=1)
def real() -> dict:
    p = Path(__file__).parent / "data" / "real_history.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


@lru_cache(maxsize=1)
def shipped() -> dict:
    """v3.58.0 交付前先跑好的逐日盲走（公開的官方歷史）；使用者自己的 GitHub 還沒跑過時先看這一份。"""
    p = Path(__file__).parent / "data" / "rc21_real.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def big(xs: list) -> str:
    return "<dl class='pv-big'>" + "".join(f"<div><dt>{e(a)}</dt><dd>{b}{f'<small>{e(c)}</small>' if c else ''}</dd></div>" for a, b, c in xs) + "</dl>"


def _top(head: list, rows: list, num: tuple, n: int = 6) -> str:
    """長表先列前幾名，其餘收起來（過幾關、下限高的在前面）。"""
    t = P.table(head, rows[:n], num)
    return t + (f"<details class='ky-n'><summary>其餘 {len(rows) - n} 個模型</summary>{P.table(head, rows[n:], num)}</details>" if len(rows) > n else "")


def fan2(rows: list) -> str:
    return P.two(P.fan(rows, label="持有天數與平均超額"), P.fan(rows, 320, 210, label="持有天數與平均超額"))


def hero(r: dict, w: dict | None) -> str:
    b0 = {x["name"].split("・")[-1]: x for x in (r.get("b0") or {}).get("rows") or []}
    if w and not w.get("synthetic"):
        ok = [h for h in HZ if any(m["verdict"]["ok"] for m in w["h"][h]["models"].values())]
        t = f"{'、'.join(P.ZH[h][:2] for h in ok)}有模型通過八關，等前瞻確認" if ok else "站在過去的每一天重選一次：還沒有模型八關全過"
        s = f"{w['from'][:4]} 年起 {w['signal_days']:,} 個交易日，每天用當時的資料選八檔，看之後 1～60 天，扣全部成本。"
        f = [("決策日", f"{w['signal_days']:,}", ""), ("比過幾次", f"{w['tests']}", ""), ("抽日", "5,000 次", ""), ("同日隨機籃", "1,000 組", "")]
        return DK.head([f"資料到 {w['asof']}", "真實行情", "每 5 個交易日自動重跑"], t, s, f, "", None)
    n = sum(1 for x in b0.values() if x.get("3y_ret") is not None and x["3y_ret"] > x["3y_b"])
    t = "六年加起來贏很多，近三年只剩長線還贏 0050" if n and (b0.get("長線") or {}).get("3y_ret", 0) > (b0.get("長線") or {}).get("3y_b", 9) and (b0.get("短線") or {}).get("3y_ret", 9) < (b0.get("短線") or {}).get("3y_b", 0) else "真的跑過的歷史，好的壞的都在這裡"
    return DK.head([f"{r['from']}～{r['to']}", f"{r['trading_days']:,} 個交易日", "你電腦裡真實報告的逐日淨值"], t, "真實行情、扣過成本。看著同一段歷史改出來的，只能參考，不能當成以後也會這樣。",
                   [("版本 × 期間", f"{len(r['versions'])} × 3", ""), ("名單", f"{sum(z['versions'][v]['lists']['n'] for z in r['h'].values() for v in z['versions']):,} 份", ""), ("抽日", "5,000 次", ""), ("可以新增的部位", "0%", "")], "", None)


def render(w: dict | None, lg: dict | None, plan: dict | None = None) -> None:
    """w＝rc21.json（逐日盲走）；lg＝rc21_long.json（2013 年起）；plan＝autopilot.json（看長歷史補到哪裡）。"""
    r = real()
    own = bool((w or {}).get("h"))
    w = w if own else shipped() or w
    put(hero(r, w))
    z, a, b, c, d = st.tabs(["真實歷史重跑", "真的跑過的六年", "逐日盲走", "2013 年起", "怎麼驗、還缺什麼"])
    with z:
        replay_tab()
    with a:
        real_tab(r)
    with b:
        if not own and (w or {}).get("h"):
            st.markdown("<div class='kq-note keep'>交付前用公開的官方歷史先跑好；你的 GitHub 重播完會自動換成你的。</div>", unsafe_allow_html=True)
        walk_tab(w, plan)
    with c:
        long_tab(lg, plan)
    with d:
        how_tab(w, plan)


# ------------------------------------------------------------------ v3.58.0 部署前用公開的官方歷史重跑
def replay_tab() -> None:
    """先回答觀察，再看哪一條線、哪一段歷史；期間用分頁切換。"""
    R = RV.data()
    if not R:
        st.caption("這個版本沒有附真實歷史重跑的結果。")
        return
    st.markdown(RV.head(R), unsafe_allow_html=True)
    for h, t in zip(("mid", "short", "long"), st.tabs(["中線 20 日", "短線 5 日", "長線 60 日"])):
        t.markdown(RV.grid(R, h) + RV.block(R, "design", h) + RV.block(R, "unseen", h), unsafe_allow_html=True)
    st.markdown("<div class='rd-tt' role='heading' aria-level='2'>你的觀察，真實歷史怎麼說</div>" + RV.asks(R), unsafe_allow_html=True)


# ------------------------------------------------------------------ 真實報告
def real_tab(r: dict) -> None:
    if not r:
        st.info("沒有真實報告的資料檔。")
        return
    h = st.segmented_control("期間", list(HZ), default="mid", format_func=lambda x: P.ZH[x], key="kh_real", label_visibility="collapsed") or "mid"
    z = r["h"][h]
    m = z["versions"][VER]
    H, q = z["H"], m["by"][str(z["H"])]
    ys = list(m["year"].items())
    ahead = [y for y, x in ys if x["ret"] > x["b"]]
    close = [y for y in ahead if m["year"][y]["ret"] - m["year"][y]["b"] < .02]
    put(card(f"2021 年起，任何一天照著買、抱 {H} 天", f"一天一條線：藍色往上是贏 0050，赭色往下是輸，長度是差多少。最新一版的歷史模型（{VER}），扣成本。",
             P.legend((("u", "贏 0050"), ("d", "輸 0050"))) + P.two(P.ticks(z["ticks"]["d"], z["ticks"]["v"], label=f"{P.ZH[h]}逐日超額"), P.ticks(z["ticks"]["d"], z["ticks"]["v"], w=350, row=44, left=44, right=36, label=f"{P.ZH[h]}逐日超額"))
             + f"<p class='nt'>整年連續操作，{len(ys)} 個年度裡有 {len(ahead)} 個贏 0050{'，其中 ' + str(len(close)) + ' 個只多不到 2 個百分點' if close else ''}。去掉最好的 10 份名單以後，年化超額從 {sg(100 * m['lists']['ex_yr'], 0)} 變成 {sg(100 * m['lists']['ex_yr_no10'], 0)} 個百分點：賺的錢集中在少數幾次。</p>"))
    put(card("抱幾天比較好", "點是平均多賺多少，淡色帶是 90% 區間；實心點＝區間在 0 以上。虛線是和同母池每檔都買一點比。", P.legend((("l1", "比 0050"), ("l2", "比同母池等權"))) + fan2([{"H": int(k), **v} for k, v in m["by"].items()])),
        card("什麼樣的市場才有用", "用那一天以前的 0050 走勢與波動分六種。", P.six(m["state"], "上漲與震盪的時候贏，下跌的時候沒有優勢；模型沒有擋住大跌。" if min((m["state"].get("下跌・平靜") or {}).get("ex", 0), (m["state"].get("下跌・震盪") or {}).get("ex", 0)) < .005 else "")), cls="ar-2")
    b0 = r.get("b0") or {}
    if b0.get("rows"):
        rows = [[e(x["name"].replace("台股個股・", "")), *(f"<span class='{'p' if x[f'{k}_ret'] > x[f'{k}_b'] else 'n'} b'>{sg(100 * x[f'{k}_ret'], 0)}%</span><small>0050 {sg(100 * x[f'{k}_b'], 0)}%</small>" for k in ("3m", "1y", "3y", "all")), f"{pc(-x['all_mdd'])}<small>0050 {pc(-x['all_mdd_b'])}</small>"] for x in b0["rows"]]
        put(card(f"現在用的模型，到 {b0['asof']} 的真實成績", "你 12 月 24 日匯出的報告。藍字＝贏同期 0050，赭字＝輸。", P.table(["", "近 3 個月", "近 1 年", "近 3 年", "2021 年起", "最大回撤"], rows, (1, 2, 3, 4, 5))
                 + f"<p class='nt'>用半年滾動看，{'、'.join(f'{y} 年 {pc(x['ahead'])}' for y, x in b0['rolling'].items())} 的日子領先 0050。2025 年幾乎整年落後，所以現在不新增資金。</p>"))
    ov = r.get("overlay") or {}
    if ov:
        rows = [[e(x["name"]), f"<span class='{'p' if x['dg'] > 0 else 'n'} b'>{sg(100 * x['dg'], 1)}</span>", f"{x['better_growth']}／{x['lines']}", f"<span class='{'p' if x['dmdd'] > 0 else 'n'} b'>{sg(100 * x['dmdd'], 1)}</span>", f"{x['better_mdd']}／{x['lines']}", pc(x["invested"])] for x in ov.values()]
        put(card("加一條避險規則，會不會更好", "五條常見規則、沒有調過參數，套在 24 條真實淨值上。報酬與回撤都是和「不加規則」比的百分點。", P.table(["規則", "年化報酬", "幾條變好", "最大回撤", "幾條變小", "平均水位"], rows, (1, 2, 3, 4, 5))
                 + "<p class='nt'>回撤多半能變小，但沒有一條能讓多數模型賺更多；「輸給 0050 就換去 0050」賺得少、回撤還更深。大跌減半的代價最小，已經登錄成影子線繼續觀察，正式模型不改。</p>"))
    pw = (r.get("walk") or {}).get(h) or {}
    if pw.get("rows"):
        rows = [[f"{x['year']}", e(x["picked"]), f"{sg(100 * x['ret'], 0)}%", f"{sg(100 * x['b'], 0)}%", f"第 {x['rank']}／{x['of']}", f"{e(x['best'])}<small>{sg(100 * x['best_ret'], 0)}%</small>"] for x in pw["rows"]]
        put(card("每年年初改用「目前最好的那一版」，有用嗎", "站在年初，選到那時候為止成績最好的版本，看它下一年。", P.table(["年", "年初選到", "那一年", "0050", "八版裡的名次", "事後最好的"], rows, (2, 3, 4, 5))
                 + f"<p class='nt'>{pw['years']} 年裡贏 0050 {pw['beat_0050']} 年，贏「八版平均」{pw['beat_mean']} 年。追著去年的冠軍換模型，沒有明顯好處，這就是不自動換模型的原因。</p>"))
    with st.expander("八個版本、三個期間的完整比較"):
        rows = []
        for v, x in z["versions"].items():
            a, k = x["account"], x["by"][str(H)]
            rows.append([f"{e(v)}<small>{e(x['pool'])}</small>", f"{pc(a['cagr'])}<small>0050 {pc(a['cagr_0050'])}</small>", f"{pc(a['since2024']['cagr'])}<small>0050 {pc(a['since2024']['cagr_0050'])}</small>", f"{pc(-a['mdd'])}", f"{pc(k['beat'])}", f"{sg(100 * k['a']['mean'], 2)}%<small>下限 {sg(100 * (k['a']['lo'] or 0), 2)}</small>", pc(x["draw"]), f"{x['p_adj']:.2f}"])
        put(P.table(["版本", "年化", "2024 起年化", "最大回撤", "贏 0050 的日子", "平均超額", "抽日贏", "校正後 p"], rows, tuple(range(1, 8))),
            f"<p class='nt'>「抽日贏」＝把日子依年份與市場狀態各抽一半，重複 5,000 次，有多少次平均贏 0050。「校正後 p」＝考慮到同時試了 24 種以後，這個結果是運氣的機率；要小於 0.10 才算數，這個期間 {len(z['versions'])} 版裡有 {sum(x['p_adj'] <= .10 for x in z['versions'].values())} 版做到。過度擬合機率 {pc((z['overfit'] or {}).get('pbo') or 0)}。</p>")
    st.caption("原始檔：docs/v3550/real/（歷史選股明細 6,584 份已到期名單、每日淨值、抽日表、各模型費後績效），重算程式 verification/rc21_real.py。")


# ------------------------------------------------------------------ 逐日盲走
def _pick(z: dict) -> str:
    return z.get("lead") or next(iter(z["models"]))


def walk_tab(w: dict | None, plan: dict | None) -> None:
    if not (w or {}).get("h"):
        put(card("還沒有跑過", "", "<p class='nt' style='font-size:14px!important'>部署後的第一個晚上會自動跑：從 2019 年起的每一個交易日，用那天以前已經公布的資料重選一次，再看之後 1、3、5、10、20、40、60 個交易日。大約 1 到 2 小時，不用開著 App。之後每 5 個交易日重跑一次。</p>"))
        return
    put(V.warn(w.get("synthetic")))
    cv = w["coverage"]
    h = st.segmented_control("期間", list(HZ), default="mid", format_func=lambda x: P.ZH[x], key="kh_walk", label_visibility="collapsed") or "mid"
    z = w["h"][h]
    M, lead = z["models"], _pick(z)
    k = st.selectbox("看哪一個模型", list(M), index=list(M).index(lead), format_func=lambda x: f"{M[x]['name']}（過 {M[x]['verdict']['passed']}／{M[x]['verdict']['of']} 關）", key=f"kh_m_{h}")
    m = M[k]
    H = z["H"]
    q, a = m["by"][str(H)], m.get("account") or {}
    put(big([("份數", f"{q['lists']:,}", f"不重疊 {q['spaced'].get('n', 0)}"), ("每檔贏 0050", pc(q["beat"] or 0), f"買到 {pc(q['fill'])}"), ("比 0050 平均多", f"{sg(100 * q['vs_b']['mean'], 2)}%", f"90% 下限 {sg(100 * (q['vs_b'].get('lo') or 0), 2)}"), ("比同類隨機籃多", f"{sg(100 * q['vs_cm']['mean'], 2)}%", f"贏過 {pc(q['pct'])} 的隨機籃")]))
    tk = z.get("ticks") or {}
    if k in tk:
        put(card("每一個交易日都重選一次", f"{cv['with_list']:,}／{cv['trading_days']:,} 個交易日都有名單。一天一條線，抱 {H} 天後比 0050 多或少。", P.legend((("u", "贏 0050"), ("d", "輸 0050"))) + P.two(P.ticks(tk["d"], tk[k], row=50, label="逐日超額"), P.ticks(tk["d"], tk[k], w=350, row=40, left=44, right=36, label="逐日超額"))))
    put(card("八道關卡", "門檻在看結果以前就寫死；全部過也只代表可以繼續前瞻，不會自動換模型。", P.gates(m["verdict"])))
    put(card("抱幾天比較好", "淡色帶是 90% 區間。虛線是和同一天、同產業、同規模的 1,000 個隨機籃子比。", P.legend((("l1", "比 0050"), ("l2", "比隨機籃"))) + fan2([{"H": int(n), "a": x["vs_b"], "b": x["vs_cm"]} for n, x in m["by"].items()])),
        card("什麼樣的市場才有用", "六種市場狀態，只用當天以前的走勢判斷。", P.six(m["state"])), cls="ar-2")
    put(card("分數高的，後來真的比較好嗎", f"股票池依分數分十組。Rank IC {sg(q['ic']['mean'], 3)}；前八名落在後來最強一成的機會是隨便選的 {q.get('lift') or 0:.2f} 倍。", P.deciles(m.get("deciles")) + f"<p class='nt'>{e(m['calibration'].get('why') or '')}</p>"),
        card("遇到大事的時候", "同一件事只算一次。", P.table(["事件", "次數", "平均超額", "贏的比例"], [[e(n), x["events"], f"<span class='{'p' if x['ex'] > 0 else 'n'} b'>{sg(100 * x['ex'], 2)}%</span>", pc(x["win"])] for n, x in m["event"].items()], (1, 2, 3))), cls="ar-2")
    rows = []
    for n, x in sorted(M.items(), key=lambda t: -(t[1]["verdict"]["passed"] * 10 + (t[1]["by"][str(H)]["vs_b"].get("lo") or -1))):
        y, ac = x["by"][str(H)], x.get("account") or {}
        rows.append([f"{e(x['name'])}<small>{x['verdict']['passed']}／{x['verdict']['of']} 關</small>", f"{sg(100 * y['vs_b']['mean'], 2)}%<small>下限 {sg(100 * (y['vs_b'].get('lo') or 0), 2)}</small>", f"{sg(100 * y['vs_cm']['mean'], 2)}%<small>下限 {sg(100 * (y['vs_cm'].get('lo') or 0), 2)}</small>", sg(y["ic"]["mean"], 3), pc(y["draw_b"].get("positive") or 0), f"{pc(ac['cagr'][1])}<small>{pc(ac['cagr'][0])}～{pc(ac['cagr'][2])}</small>" if ac else "–", pc(ac["mdd"]) if ac else "–", f"{ac.get('wins', 0)}／{ac.get('phases', 0)}"])
    b = z.get("bench") or {}
    put(card("全部模型放在一起", f"同一天、同一個股票池、同一本扣成本的帳。連續帳：0050 年化 {pc(b.get('cagr') or 0)}、最大回撤 {pc(b.get('mdd') or 0)}。", _top(["模型", "比 0050", "比隨機籃", "Rank IC", "抽日贏", "連續帳年化", "最大回撤", "幾個起點贏"], rows, tuple(range(1, 8)))))
    sens = [x for x in w.get("sensitivity") or [] if x["h"] == h and x["model"] == (k if any(y["model"] == k for y in w["sensitivity"]) else "B0R")]
    if sens:
        nm = M.get(sens[0]["model"], {}).get("name", sens[0]["model"])
        base = next((x for x in sens if x["改什麼"] == "基準"), sens[0])
        rows = [[e(x["改什麼"]) + (f"<small>{x['資金'] / 1e4:,.0f} 萬元</small>" if x["改什麼"] == "資金規模" else ""), pc(x["cagr"], 1), f"<span class='{'p' if x['cagr'] >= base['cagr'] else 'n'}'>{sg(100 * (x['cagr'] - base['cagr']), 1)}</span>", pc(x["mdd"]), pc(x["cost_yr"], 1)] for x in sens]
        with st.expander(f"交易假設換一種，答案會不會翻（{nm}）"):
            put(P.table(["只改這一項", "年化", "差幾個百分點", "最大回撤", "一年成本"], rows, (1, 2, 3, 4)))


# ------------------------------------------------------------------ 長歷史
def long_tab(x: dict | None, plan: dict | None) -> None:
    lg = (plan or {}).get("long") or {}
    if not (x or {}).get("h"):
        p = float(lg.get("percent") or 0)
        g = "".join(f"<li><b>{e(k)}</b><span class='pg'><i style='width:{100 * v:.0f}%'></i></span><small>{pc(v)}</small></li>" for k, v in (lg.get("groups") or {}).items())
        put(card("把資料補到 2013 年", "嚴格的檢驗要三年訓練、三年比較、一年驗收。正式資料從 2017 年開始，只湊得到一個完整的驗收年；補到 2013 年可以有四到五個（2021～2025）。",
                 big([("補了多少", pc(p), ""), ("什麼時候補", "每晚", "私人 repo 要手動開始一次"), ("放在哪裡", "另外一份", "不動正式資料"), ("補完以後", "每 20 天", "滾動重驗")]) + (f"<ul class='pv-lgp'>{g}</ul>" if g else "") + "<p class='nt'>第一次從現有資料複製起步，只補 2013～2016 年缺的交易日，大約一個晚上。各來源最早抓得到哪一年會先試抓再記錄；抓不到的年份，用到它的模型在那幾年就不算。</p>"))
        return
    put(V.warn(x.get("synthetic")))
    n = ((x.get("nested") or {}).get("h") or {})
    for h in HZ:
        if h in n:
            nets = n[h].get("nested") or {}
            put(card(P.ZH[h], "每一年只用以前的成績挑，凍結以後拿下一年驗。", "".join(f"<div class='ar-h' role='heading' aria-level='4'>{e(k)}</div><p class='nt'>{e(v['text'])}</p>" for k, v in nets.items())))
    w = x["h"]["mid"]
    if w.get("ticks"):
        put(card("2015 年起逐日盲走（中線）", "", P.legend((("u", "贏 0050"), ("d", "輸 0050"))) + P.two(P.ticks(w["ticks"]["d"], w["ticks"][w["lead"]], row=46), P.ticks(w["ticks"]["d"], w["ticks"][w["lead"]], w=350, row=36, left=44, right=36))))


# ------------------------------------------------------------------ 方法與缺口
def how_tab(w: dict | None, plan: dict | None) -> None:
    put(card("怎麼驗", "", P.table(["步驟", "做什麼", "為什麼"], [
        ["站在過去的每一天", "只用那天收盤後已經公布的資料；股票池是當時的成員，後來下市的也在", "避免偷看未來、避免只剩活下來的公司"],
        ["隔天開盤才買", "漲停買不到留現金；跌停賣不掉照抱；手續費、稅、價差、衝擊、零股都扣", "歷史成績才接近真的能做到的"],
        ["五個換股起點", "每 5 天換一次，所以從第 1～5 天各開始一次，合起來每個交易日都有名單", "避免剛好挑到幸運的那一天開始"],
        ["5,000 次抽日", "依年份 × 六種市場分格，每格抽一半", "看換一批日子結論會不會翻"],
        ["1,000 組同日隨機籃", "同一天、同產業、規模與成交量接近的股票隨便選八檔", "分清楚是會選股，還是剛好押對產業"],
        ["重疊的日子不重複算", "區間用整塊重抽，另外列不重疊的份數", "抱 60 天的名單，連續 60 天其實是同一份證據"],
        ["截斷未來再重建", "把資料切到過去某一天重建，和完整資料逐格比對", "有一格不同就是偷看到未來"]])))
    if (w or {}).get("leak"):
        rows = [[e(x["cut"]), "一格不差" if x["ok"] else "有差異", f"{sum(b['cells'] for b in x['blocks'].values()):,}", f"{sum(b['different'] for b in x['blocks'].values()):,}"] for x in w["leak"]]
        put(card("最近一次截斷檢查", "", P.table(["截到哪一天", "結果", "比了幾格", "不同幾格"], rows, (2, 3))))
    bl = (w or {}).get("blocked") or [{"what": "市場共識的盈餘意外", "why": "免費來源沒有「公告以前」的分析師預估歷史；付費的 TEJ、FactSet 需要你自己訂閱後放檔案進來", "instead": "先用季節性 EPS 意外＋月營收跳升，另外登錄成一條線"},
                                          {"what": "1,000 組隨機籃、Rank IC", "why": "真實報告只留下名單和淨值，沒有落選股票的行情", "instead": "部署後第一個晚上用真實資料包自動跑"}]
    put(card("還缺什麼", "缺的寫清楚，不拿別的數字代替，也不擋其他部分。", P.table(["缺什麼", "為什麼", "先用什麼代替"], [[e(x["what"]), e(x["why"]), e(x.get("instead") or "–")] for x in bl])))
