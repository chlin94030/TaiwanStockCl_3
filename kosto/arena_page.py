"""v3.54.0「重新競爭」頁：先看結論，再看成績、權重、每個主題在四個地方的貢獻、外層年度、成本；其他診斷收起來。只讀每日研究存好的結果。"""
from __future__ import annotations

import streamlit as st

from . import arena_view as V
from . import deck as DK
from . import ui
from .rc20 import ZH_H, name_of
from .signals20 import THEME_ZH

HZ = ("mid", "short", "long")
TITLE = {"mid": "中線 20 日", "short": "短線 5 日", "long": "長線 60 日"}


def card(title: str, dek: str, body: str) -> str:
    return f"<section class='ar-c'><div class='tt' role='heading' aria-level='3'>{V.e(title)}</div>{f'<p class=dk>{V.e(dek)}</p>' if dek else ''}{body}</section>" if body else ""


def put(*xs: str, cls: str = "") -> None:
    xs = [x for x in xs if x]
    if xs:
        st.markdown(f"<div class='{cls}'>{''.join(xs)}</div>" if cls and len(xs) > 1 else "".join(xs), unsafe_allow_html=True)


def hero(rc: dict) -> str:
    v, hs = rc["verdict"], rc["h"]
    ok = [h for h in v if v[h]["action"] != "KEEP_CONTROL"]
    n = sum(z["tried"] for z in hs.values())
    wins = sum(len(z["family"].get("passed") or []) for z in hs.values())
    title = f"{'、'.join(ZH_H[h] for h in ok)}有對手通過，等前瞻確認" if ok else "維持原模型：沒有對手通過全部檢驗"
    if rc.get("synthetic"):
        title = "示範資料：流程跑通，數字不是績效"
    sub = "全部因子歸零重來，同一份資料、同一本扣成本的帳。通過歷史檢驗只代表可以開始封存比較，不會自動換模型，也不會放寬部位上限。"
    pb = [z["pbo"].get("pbo") for z in hs.values() if z["pbo"].get("pbo") is not None]
    facts = [("試過幾種", f"{n:,}", ""), ("整體檢定後還成立", f"{wins}", ""), ("過度擬合機率", f"{V.pc(min(pb))}～{V.pc(max(pb))}" if pb else "–", ""), ("可以新增的部位", "0%", "")]
    ran = rc.get("ran") or {}
    return DK.head([f"資料到 {rc['asof']}", f"{next(iter(hs.values()))['start'][:4]} 年起的歷史重播", f"{rc['since'][5:].replace('-', '/')} 起每天封存", *([f"上次整套重跑 {ran['asof']}"] if ran.get("asof") else [])], title, sub, facts, "", None)


def render(rc: dict | None, names: dict, zh: dict, lines: list | None = None, proposals: list | None = None) -> None:
    """names＝{代號: 公司名}；zh＝{因子: 白話}；lines＝影子線封存比較（res['lines']['rows']）。"""
    if not (rc or {}).get("h"):
        st.info("還沒有結果。更新後的第一次每日研究會整套跑一次（約 5～10 分鐘），之後每 5 個交易日重跑；登錄的線每天封存，權重提案每 20 個交易日一次。")
        real_first()
        put(card("還缺哪些資料", "沒有資料的訊號不給分，也不拿別的數字代替。", V.gaps(_blocked())))
        return
    from .rc20_daily import LINES
    put(V.warn(rc.get("synthetic")), hero(rc))
    a = rc.get("alerts") or {}
    if a.get("red"):
        put(f"<p class='ar-syn'>紅燈：{V.e('；'.join(a['red']))}。先停止因為模型而新增的部位，人工檢查滑價與資料。</p>")
    hs = [h for h in HZ if h in rc["h"]]
    tabs = st.tabs([TITLE[h] for h in hs] + ["三個期間合起來", "每天封存與預警", "資料缺口", "12/24 真實推估"])
    for tab, h in zip(tabs, hs):
        with tab:
            horizon(rc, h, names, zh, LINES)
    with tabs[len(hs)]:
        combined(rc)
    with tabs[len(hs) + 1]:
        daily(rc, hs, names, LINES, lines, proposals)
    with tabs[len(hs) + 2]:
        put(card("還缺哪些資料", "沒有資料的訊號不給分，也不拿別的數字代替。每一項寫清楚缺什麼、為什麼不能回頭補、接下來怎麼蒐集。", V.gaps(rc.get("blocked"))))
        cov(rc)
    with tabs[len(hs) + 3]:
        real_first()


def _real():
    """使用者 2026-12-24 報告的真實因子表推估（verification/real_rc20.py 產生，跟著程式走）。"""
    from pathlib import Path

    import pandas as pd
    d = Path(__file__).parent / "data"
    return [pd.read_csv(d / f"rc20_real_{n}.csv", encoding="utf-8-sig").to_dict("records") if (d / f"rc20_real_{n}.csv").is_file() else [] for n in ("weight_sets", "themes", "theme_weights")]


REAL_NAME = {"十因子核心": "十因子核心", "核心＋籌碼半額＋KOSTO半額": "核心＋籌碼＋KOSTO", "六組等權": "六組等權", "全部因子重選（開發期挑，照登錄方向）": "全部因子重選", "同樣開發期挑，再排除前視與重複（寫死，R20-DEV）": "開發期重選（寫死）", "全部因子等權（照登錄方向）": "全部因子等權"}


def real_first() -> None:
    """真實資料先說了什麼：只有排序能力，沒有成本與回撤。"""
    ws, th, tw = _real()
    if not ws:
        return
    best = [r for r in ws if r["權重"].startswith("同樣開發期挑")]
    alt = {r["期間"]: V.sg(100 * r["比現行多_近一年窗口"]).replace("−0.0", "0.0").replace("+0.0", "0.0") for r in best}
    up, big = sum((r["比現行多"] or 0) > 0 for r in best), max(abs(r["t"] or 0) for r in ws if r["t"] == r["t"])
    put(f"<p class='ar-h' style='font-size:15px!important;margin:4px 0 12px!important'>用你 12 月 24 日匯出的真實因子表推估：只看開發期挑出來、寫死的權重，到最後 12 個月，{"三個期間" if up == 3 else f"{up} 個期間"}的排序能力都高於現行模型；最多只有 {big:.1f} 個標準誤。往前挪三個月換個窗口再算，差距變成短線 {alt["短線"]}、中線 {alt["中線"]}、長線 {alt["長線"]}：結論會跟著起算日變，只能當方向。</p>")
    cs, lim = [], 5 * -(-max(100 * (abs(r["比現行多"]) + 1.645 * r["比現行多_標準誤"]) for r in ws if r["權重"] in REAL_NAME) // 5)
    for z in ("短線", "中線", "長線"):
        rs = [{"name": REAL_NAME[r["權重"]], "diff": r["比現行多"], "lo": r["比現行多"] - 1.645 * r["比現行多_標準誤"], "hi": r["比現行多"] + 1.645 * r["比現行多_標準誤"], "seen": r["權重"][:3] in ("十因子", "核心＋", "六組等")} for r in ws if r["期間"] == z and r["權重"] in REAL_NAME]
        cs.append(card(z, "", V.effects(rs, lambda r: V.e(r["name"]) + ("<small>設計者看過這 12 個月</small>" if r["seen"] else ""), unit="", lim=lim)))
    put(*cs, cls="ar-3")
    put("<p class='nt'>最後 12 個月的排序相關（IC × 100），減掉現行模型；線是 90% 區間。因子之間的相關報告沒有，用三種假設取最保守的。沒有扣成本，也不是前八名的報酬。</p>")
    W = {f"{r['期間']}{r['模型']}": {"themes": {}} for r in tw}
    for r in tw:
        W[f"{r['期間']}{r['模型']}"]["themes"][r["主題"]] = 100 * r["占比"]
    put(card("哪個主題，兩段時間都站得住", "左邊的大字是開發期，右邊是最後 12 個月。藍＝兩段都是正的，越深越強；赭色標「反」＝兩段方向相反，等於沒有證據。", V.two_ends(th)),
        card("權重搬到哪裡", "左：現行模型。右：開發期重選。", V.heat(W, list(W), {k: k.replace("現行模型", " 現行").replace("開發期重選", " 重選") for k in W})), cls="ar-2")


def _blocked() -> list:
    from .signals20 import BLOCKED
    return BLOCKED


def horizon(rc: dict, h: str, names: dict, zh: dict, LINES: dict) -> None:
    z = rc["h"][h]
    rows, W = z["rows"], z["weights"]
    R = {r["id"]: r for r in rows}
    prim = "RC20.C1K1X0N0"
    lead = z["lead"][0]
    show = list(dict.fromkeys(["0050", "CORE", prim, lead, *[r["id"] for r in sorted((r for r in rows if r.get("lower") is not None and not r["id"].startswith("RC20.")), key=lambda r: -r["lower"])]]))[:12]
    show = sorted(show, key=lambda k: -(R[k].get("b0r_diff") or 0))
    put(f"<p class='ar-h' style='font-size:15px!important;margin:4px 0 12px!important'>{V.e(rc['verdict'][h]['text'])}。</p>")
    put(card("扣成本後，誰比現行模型好", f"每年多幾個百分點，{z['start']}～{z['end']}，大家用同一份股票池。圓點實心＝90% 區間沒有跨過 0；但這只是單獨看，{z['tried']} 種一起校正後還成立的有 {len(z['family'].get('passed') or [])} 種。", V.intervals(rows, show)))
    cols = list(dict.fromkeys(["B0R", "CORE", prim, "OPEN.MV9", lead if (W.get(lead) or {}).get("themes") else "OPEN.LEAGUE"]))
    d = z.get("dev_line") or {}
    if d:
        put(f"<p class='nt' style='margin:0 0 14px!important'>「開發期重選（寫死）」的權重看過 {V.e(d['from'])} 以前的真實資料，所以只看之後的 {d['n']} 個交易日：{V.sg(100 * d['sum'])}%，現行模型 {V.sg(100 * d['sum_b0r'])}%，0050 {V.sg(100 * d['sum_0050'])}%。{'不到一年，看不出高下。' if d['n'] < 245 else ''}</p>")
    put(card("權重放在哪裡", "九個主題各占多少。每個主題都可以是 0。", V.heat(W, cols)),
        card(f"「{name_of(lead)}」最看重什麼" if (W.get(lead) or {}).get("factors") or (W.get(lead) or {}).get("importance") else "「全部因子重選」最看重什麼", "最新一次重估的權重；歷史上每一季都重估一次。", V.factors(W.get(lead) if (W.get(lead) or {}).get("factors") or (W.get(lead) or {}).get("importance") else W.get("OPEN.LEAGUE"), zh)), cls="ar-2 w")
    put(card("扣成本後的淨值與回撤", "", ui.resp(*(V.curves(z.get("curves"), list(dict.fromkeys(["B0R", "0050", "CORE", lead if lead != "CORE" else prim])), *wh) for wh in ((1160, 280), (324, 190))))))
    if R.get("B0R") and names is not None:
        tx = V.agree((rc.get("today") or {}), names, h, LINES)
        put(card("今天有幾條線選到同一檔", f"名單日 {(rc.get('today') or {}).get('asof', '—')}。研究名單，不是買進清單。", tx))

    with st.container(key=f"kq_more_ar_{h}"):                                 # v3.57.0 一個期間先看三張圖，其他收成一行一題
        st.markdown("<p class='ky-mh'>想看更多</p>", unsafe_allow_html=True)
        with st.expander("每個主題，用在哪裡才有用"):
            put(card("每個主題，用在哪裡才有用", "同一個主題分別拿去選股、決定進出、判斷大盤風險、分配資金，四種用途分開算。", V.matrix(z.get("contrib"))))
        with st.expander("照著選，下一年真的比較好嗎"):
            put(card("照著選，下一年真的比較好嗎", "每一年只用前三年的成績挑，凍結以後拿下一年驗。這是在驗「這套挑法」，不是驗最後那組權重。", V.outer(z["nested"].get("嚴格：至少三年訓練"))))
        with st.expander("一年付掉多少成本；大跌的時候"):
            put(card("一年付掉多少成本", "", V.costs(rows, list(dict.fromkeys(["B0R", "CORE", prim, lead, "SPEC.ORTHO", "OPEN.FREE"])))),
                card("大跌的時候", "", V.crises({**(z.get("stress") or {}), "crises": ((z.get("stress") or {}).get("crises") or [])[:3]})), cls="ar-2")
        with st.expander("進場門檻、母池、水位、分錢、少換股：一次只換一層"):
            put(V.layers(z.get("layers")))
        with st.expander("拿掉一項會差多少；兩個訊號一起出現有沒有更好"):
            ab = (z.get("ablation") or {}).get("rows") or []
            put("<div class='ar-h' role='heading' aria-level='4'>核心＋籌碼＋KOSTO：逐項拿掉</div>", V.effects([r for r in ab if r["model"] != "OPEN.LEAGUE"], lambda r: f"{V.e(zh.get(r['drop'], r['drop']))}<small>權重 {V.sg(r['weight'])}</small>", value="adds"), "<p class='nt'>往右＝這一項有貢獻，拿掉會變差。</p>",
                "<div class='ar-h' role='heading' aria-level='4'>全部因子重選：整個主題拿掉再重選一次</div>", V.effects([r for r in ab if r["model"] == "OPEN.LEAGUE"], lambda r: V.e(THEME_ZH[r["drop"]]), value="adds"))
            cr = (z.get("cross") or {}).get("rows") or []
            put("<div class='ar-h' role='heading' aria-level='4'>事先寫好的七個交互作用，比兩個單項各放一半好多少</div>", V.effects(cr, lambda r: V.e(r["name"]) + f"<small>{'一起校正後成立' if r['ok'] else '看不出一起出現有額外的好處'}</small>"))
            g = (z.get("grid") or {}).get("rows") or []
            if g:
                put("<div class='ar-h' role='heading' aria-level='4'>籌碼、KOSTO、美股衝擊兩兩相加</div>", ui.table(["組合", "份量", "合起來多出來的（百分點／年）", "比最強單項好多少"], [[r["pair"], r["level"], V.sg(100 * r["I"], 2), V.sg(100 * r["over_best"], 2)] for r in g], left=(0, 1)))
        with st.expander("真的是籌碼和 KOSTO 的功勞嗎：打亂、晚一期、偷看"):
            put(V.placebo(z.get("placebo")))
        with st.expander("上漲、震盪、危機各贏在哪裡；防守有沒有用"):
            sr = (z.get("states") or {}).get("rows") or []
            if sr:
                zs, by = list(dict.fromkeys(r["state"] for r in sr)), {(r["id"], r["state"]): r for r in sr}
                sh = {r["state"]: r["share"] for r in sr}
                put("<div class='ar-h' role='heading' aria-level='4'>每種市場裡，比現行模型多多少（百分點／年）</div>", ui.table(["模型", *[f"{s} {sh[s]:.0%}" for s in zs]], [[V.e(V.SHORT.get(k, n)), *[V.sg(100 * by[(k, s)]["vs_b0r"]) if (k, s) in by and by[(k, s)]["days"] >= 60 else "天數太少" for s in zs]] for k, n in dict((r["id"], r["name"]) for r in sr if r["id"] != "B0R").items()], left=(0,)), "<p class='nt'>百分比是那種日子占多少。市場狀態只用當天以前的 0050 判斷。某一種日子不到 60 天就不列。</p>")
            df = [r for r in ((z.get("defense") or {}).get("rows") or []) if r["ok"]]
            put("<div class='ar-h' role='heading' aria-level='4'>調到同樣波動以後，回撤和最差的日子有沒有比較小</div>", ui.table(["模型", "成長差（百分點／年）", "下界", "回撤", "現行模型回撤", "最差 5% 日", "現行模型"], [[V.e(V.SHORT.get(r["id"], r["name"])), V.sg(100 * r["diff"]), V.sg(100 * r["lo"]), V.pc(r["mdd"]), V.pc(r["mdd_b0r"]), f"{100 * r['es5']:.1f}%", f"{100 * r['es5_b0r']:.1f}%"] for r in df], left=(0,)) if df else "<p>沒有一個參賽者同時做到：成長最多少 1 個百分點、回撤更小、最差的日子更輕。</p>")
        with st.expander("成本加重、賣不掉、量變少、資金放大"):
            hd, tr = V.harsh(z.get("stress"))
            put("<div class='ar-h' role='heading' aria-level='4'>每年報酬（對數百分點）在各種壓力下剩多少</div>", ui.table(hd, tr, left=(0,)) if tr else "")
            cp = (z.get("capacity") or {}).get("rows") or []
            if cp:
                cp = [r for r in cp if r["participation"] <= .011]
                ms, by = list(dict.fromkeys(r["id"] for r in cp)), {(r["capital"], r["id"]): r for r in cp}
                cell = lambda r: f"{V.sg(100 * r['log_yr'])}　成本 {100 * r['cost_yr']:.1f}%　閒置 {V.pc(r['idle'])}"                                   # noqa: E731
                put("<div class='ar-h' role='heading' aria-level='4'>資金放大以後，每年剩多少</div>", ui.table(["資金", *[V.e(V.SHORT.get(m, name_of(m))) for m in ms]], [[f"{c / 1e4:,.0f} 萬", *[cell(by[(c, m)]) for m in ms]] for c in dict.fromkeys(r["capital"] for r in cp)], left=(0,)), "<p class='nt'>一筆最多買掉 20 日均量的 1%，買不完的留現金。放寬到 5% 的結果在報告 ZIP 的 capacity.csv。</p>")
            lk = z.get("luck") or {}
            if lk:
                put("<div class='ar-h' role='heading' aria-level='4'>和亂選比</div>", f"<p>同一份股票池、同樣規則，亂數選股 {lk['n']} 次：中間那一次每年 {V.sg(100 * lk['median'])}，好運的一成在 {V.sg(100 * lk['p90'])} 以上。" + "、".join(f"{V.e(name_of(k) if k != '0050' else '0050')}贏過 {v:.0%}" for k, v in lk["rank"].items()) + "。</p>")
        with st.expander(f"全部 {len(rows) - 1} 個參賽者與沒過的原因"):
            put(ui.table(["參賽者", "類別", "每年報酬", "比現行模型", "最差的下界", "回撤", "最差 5% 日", "每年成本", "內層", "沒過的原因"], [[V.e(r["name"]), V.e(r["group"]), V.sg(100 * r["log_yr"]), V.sg(100 * r["b0r_diff"]) if r.get("b0r_diff") is not None else "–", V.sg(100 * r["lower"]) if r.get("lower") is not None else "–", V.pc(r["mdd"]), f"{100 * r['es5']:.1f}%", f"{100 * r['cost_yr']:.1f}%",
                 "過" if r.get("inner_ok") else "–" if r.get("inner_ok") is None else "沒過", V.e(r.get("why") or "")] for r in rows], left=(0, 1, 9)))
            b = z["blocked_designs"]
            st.caption(f"審查者的網格共 {b['all']} 組，跑了 {b['run']} 組，{b['blocked']} 組因缺資料沒有跑：{b['why']}。")

def combined(rc: dict) -> None:
    sl = rc.get("sleeves") or {}
    if not sl:
        st.info("三個期間都算完才有。")
        return
    r0 = [r for x in sl.values() for r in x["rows"]]
    put(card("三個期間放在一起，比 0050 多多少", "三條線各自一本帳再合起來。照市場狀態換比重的那一種，換比重的成本也扣了。", V.effects([{**r, "diff": r.get("vs0050_diff"), "lo": r.get("vs0050_lo"), "hi": r.get("vs0050_hi")} for r in r0], lambda r: f"{V.e(name_of(r['model']))}<small>{V.e(r['mix'])}</small>", side=lambda r: f"回撤 {V.pc(r['mdd'])}")))
    x = next(iter(sl.values()))
    li = "".join(f"<li><span>{V.e(k)}</span><b>{V.pc(v)}</b><em></em></li>" for k, v in x["regime_share"].items())
    put(card("市場狀態各占多少時間", "只看當天以前的 0050；定義先寫死。", f"<ul class='ar-ls'>{li}</ul>"), card("內部互抵", "同一天短線要賣、長線要買的同一檔，不用真的送兩筆單。", f"<p>現行模型三條線之間，可以互抵的金額占 {V.pc(x['crossing'], 1)}，一年省 {100 * x['saving_yr']:.2f} 個百分點。三條線日報酬的相關：短中 {x['corr'][0][1]:.2f}、短長 {x['corr'][0][2]:.2f}、中長 {x['corr'][1][2]:.2f}；越接近 1，分成三條的好處越小。</p>"), cls="ar-2")


def daily(rc: dict, hs: list, names: dict, LINES: dict, lines: list | None, proposals: list | None) -> None:
    from .rc20_daily import fixed_weights, since
    ds = [since(k) for k in LINES]
    when = "、".join(f"{ds.count(d)} 條從 {d[5:].replace('-', '/')} 起算" for d in sorted(set(ds)))
    t = rc.get("today") or {}
    rs = [r for r in lines or [] if r.get("key") in LINES]                    # v3.57.0 以前只認 R20-、R21- 開頭，新登錄的線會一直顯示 0 份
    kind = lambda k: "權重寫死" if fixed_weights(k) else "規則寫死，每季重估；對照組，不是候選" if k == "R21-B0R" else "規則寫死，每季重估；要升級得先凍結成新代號"
    tb = [[V.e(LINES[k][2]), "、".join(ZH_H[h] for h in LINES[k][1]), *[str(sum(int(r.get(c) or 0) for r in rs if r["key"] == k)) for c in ("sealed", "comparable", "independent", "proven")], kind(k)] for k in LINES]
    put(card("登錄的線，每天封存", f"{when}，每天和現行模型用同一套規則封存：23:00 以後、開盤以前、不能覆寫，GitHub 另外記收件時間。到期、不重疊的份數夠了才比較。", ui.table(["線", "期間", "已封存", "已到期可比", "不重疊", "能證明早於開盤", "性質"], tb, left=(0, 1, 6))))
    for h in hs:
        put(card(f"{TITLE[h]}：失效預警", "", V.alarm(((t.get("now") or {}).get(h) or {}).get("_alarm"))))
    p = [x for x in reversed(proposals or [])][:6]
    if p:
        put(card("定期重新最佳化的提案", "每次整套重跑都留一筆，包括「不換」。只能新增，不能改。", ui.table(["資料日", "期間", "結論", "點估計最好的", "比現行模型（90% 區間）", "沒過的原因"], [[x["asof"], ZH_H[h], "維持原模型" if r["action"] == "KEEP_CONTROL" else V.e(r["action"]), V.e(name_of(r["lead"])), f"{V.sg(100 * (r['vs_b0r'] or 0))}（{V.sg(100 * (r['lo'] or 0))}～{V.sg(100 * (r['hi'] or 0))}）", V.e((r["why"] or "外層年數不足").replace("B0R", "現行模型"))] for x in p for h, r in x["h"].items()], left=(1, 2, 3, 5))))


def cov(rc: dict) -> None:
    c = rc.get("coverage") or []
    if c:
        with st.expander("每個資料來源：從哪天到哪天、缺幾天、有沒有逐版紀錄"):
            put(ui.table(["來源", "起", "迄", "缺幾天", "什麼時候才准用", "逐版紀錄", "狀態"], [[V.e(r.get("內容") or r.get("來源")), V.e(r.get("起") or "–"), V.e(r.get("迄") or "–"), V.e("–" if r.get("缺的天數") is None else int(r["缺的天數"])), V.e(r.get("何時才准用") or "–"), V.e(r.get("逐版紀錄") or "–"), V.e(r.get("狀態") or "")] for r in c], left=(0, 4, 5, 6)))
