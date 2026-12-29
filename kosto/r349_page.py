"""v3.49「3.49 研究室」頁面（app.py 的 page_r349 呼叫）：R2′ 影子名單、族權重、帳戶壓力預算、落差歸因、制度與檢定。

研究副本：不是正式名單、不進今日選股；與正式名單衝突時以正式名單為準。所有互動計算只在這次連線內，不寫檔。
"""
from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from . import r349 as R
from . import ui

STATE_ZH = {"ready": "就緒（依估計誤差收縮）", "all_nonpos": "就緒但四族 IC-IR 皆 ≤ 0 → 四族各 22.5%", "not_ready": "未就緒 → 不發新名單"}
STATE_SHORT = {"ready": "就緒", "all_nonpos": "等權", "not_ready": "未就緒"}


def _pp(x, d=2) -> str:
    return "–" if x is None or not ui.ok(x) else f"{100 * float(x):.{d}f}%"


def render(out: dict | None, res_r349: bool, p: dict, ctx: dict | None = None) -> None:
    st.markdown(ui.section("3.49 R2′ 影子模型",
                           "研究副本：不是正式名單，不進「今日選股」；規格 r2p-rc11 已凍結（docs/v3.49_protocol.md），"
                           "3.49.1 勘誤 E1 於前瞻開始前修正（docs/v3.49.1_protocol.md）"),
                unsafe_allow_html=True)
    out = out or {}
    con = out.get("contract") or []
    wt = out.get("weights") or {}
    fwd_from = str(p.get("forward_from", ""))
    cards = [("規格", ui.esc(out.get("spec") or R.SPEC), "RC11 凍結＋勘誤 E1（同分排序、負淨值、小母池、資料契約）"),
             ("資料日", ui.esc(out.get("asof", "–")), "每日研究" if res_r349 else "App 即時試算（每日研究尚未產生）"),
             ("前瞻紀錄", "進行中" if out.get("forward") else "尚未開始", f"起算日 {ui.esc(fwd_from)}；未滿 735 個交易日不作判斷"),
             ("資料契約", f"{sum(1 for c in con if c['ok'])}／{len(con)} 通過" if con else "–", "任一項沒過 → 當天停發"),
             ("族權重", ui.esc(STATE_SHORT.get(wt.get("state"), "–")),
              (f"依估計誤差收縮，g＝{wt['g']:.3f}" if ui.ok(wt.get("g")) else ui.esc(STATE_ZH.get(wt.get("state"), ""))))]
    st.markdown(ui.cards(cards), unsafe_allow_html=True)
    views = {"今日研究名單": lambda: _today(out), "族權重": lambda: _weights(out), "帳戶壓力預算": lambda: _account(p, ctx or {}),
             "實帳落差歸因": _attribution, "制度與檢定": lambda: _rules(p)}
    pick = st.segmented_control("檢視", list(views), default="今日研究名單", key="r349_view") or "今日研究名單"   # 研究室分頁內不再巢狀分頁
    views[pick]()
    st.caption("僅供研究參考，非投資建議；系統不接券商、不會自動下單。研究名單與正式名單衝突時，以正式名單為準。")


def _today(out: dict) -> None:
    if out.get("halt"):
        st.warning("今天不發 R2′ 研究名單：" + out["halt"])
    rows = [[ui.badge("通過", "#2552aa") if c["ok"] else ui.badge("未通過", "#9c1854"), ui.esc(c["name"]), ui.esc(c["text"])]
            for c in out.get("contract") or []]
    if rows:
        with st.expander("資料契約（失效即停）", expanded=bool(out.get("halt"))):
            st.markdown(ui.table(["結果", "檢查", "說明"], rows, left=(1, 2)), unsafe_allow_html=True)
    if out.get("halt") or not out.get("picks"):
        return
    st.markdown(ui.section(f"第 {out.get('batch', 0) + 1} 批今日研究名單（{ui.esc(out.get('asof', ''))} 收盤）",
                           "前 8 名、名次權重 1.5→0.5；同批上一期持股名次 ≤ 16 續抱"), unsafe_allow_html=True)
    pr = [[ui.esc(x["ticker"]), ui.esc(x.get("name", "")), str(x["rank"]), f"{x['score']:.1f}", _pp(x["w"], 1),
           "續抱" if x.get("kept") else "新入選"] for x in out["picks"]]
    st.markdown(ui.table(["代號", "名稱", "名次", "總分", "權重", "狀態"], pr, left=(1,)), unsafe_allow_html=True)
    st.caption("總分 0～100、50 為中性，不是勝率。")
    tb = out.get("table") or []
    if tb:
        with st.expander("前 30 名與五族百分位（0～100）"):
            body = [[ui.esc(r["ticker"]), ui.esc(r["name"]), str(r["rank"]), f"{r['score']:.1f}"]
                    + [("–" if r.get(k) is None else f"{100 * r[k]:.0f}") for k in R.FAMILIES]
                    + ["★" if r.get("pick") else ""] for r in tb]
            st.markdown(ui.table(["代號", "名稱", "名次", "總分"] + [R.FAM_ZH[k] for k in R.FAMILIES] + ["入選"], body, left=(1,)),
                        unsafe_allow_html=True)
    dg = (out.get("diag") or {}).get("chip") or {}
    if dg:
        st.caption(f"籌碼中性化（連續分段殘差）：有效 {dg.get('n', 0)} 檔、與動能 Pearson {dg.get('pearson', 0):+.3f}、"
                   f"Spearman {dg.get('spearman', 0):+.3f}、診斷斜率 {dg.get('ols_slope', 0):+.3f}"
                   + ("　相關超過 0.10，已標記" if dg.get("flag") else ""))
    fs = out.get("forward_stats") or {}
    if fs:
        st.caption(f"前瞻已到期 {fs.get('n', 0)} 批" + (f"，費後平均 {_pp(fs.get('mean_net'))}" if fs.get("mean_net") is not None else "")
                   + "（" + fs.get("note", "") + "）")


def _weights(out: dict) -> None:
    wt = out.get("weights") or {}
    if not wt:
        st.info("族權重尚未計算。")
        return
    if wt.get("state") == "not_ready":
        st.warning("族權重未就緒：" + str(wt.get("why", "")) + "。未就緒時不發新名單，不套用等權。")
    st.markdown(ui.section("核心四族 90%：(1−g)×等權 ＋ g×正 IC-IR 比例；籌碼固定 10%",
                           f"估權日 {ui.esc(wt.get('date', ''))}｜截面 {wt.get('sections', 0)} 個｜視窗 {wt.get('months', 0)} 個月（擴張視窗）"),
                unsafe_allow_html=True)
    w = wt.get("weights") or {}
    rows = []
    for k in R.FAMILIES:
        rows.append([ui.esc(R.FAM_ZH[k]), _pp(w.get(k), 1),
                     f"{wt['ir'][k]:+.3f}" if k in (wt.get("ir") or {}) else "固定",
                     f"{wt['u'][k]:.3f}" if k in (wt.get("u") or {}) else "–",
                     f"{wt['ic_mean'][k]:+.4f}" if k in (wt.get("ic_mean") or {}) else "–"])
    st.markdown(ui.table(["族", "權重", "IC-IR", "估計誤差", "平均 IC"], rows, left=(0,)), unsafe_allow_html=True)
    if ui.ok(wt.get("g")):
        st.caption(f"S＝{wt.get('S', 0):.3f}、U＝{wt.get('U', 0):.3f}、g＝0.5×S÷(S＋U)＝{wt['g']:.3f}"
                   + ("｜動能＋營收觸及 55% 上限" if wt.get("trend_cap_hit") else "")
                   + (f"｜觸及單族 35%：{'、'.join(R.FAM_ZH[k] for k in wt.get('cap_hit') or [])}" if wt.get("cap_hit") else ""))
    hist = out.get("weights_history") or []
    if len(hist) > 1:
        with st.expander("每半年估權紀錄"):
            body = [[ui.esc(h.get("date", "")), ui.esc(STATE_ZH.get(h.get("state"), "")),
                     ("–" if not ui.ok(h.get("g")) else f"{h['g']:.3f}")]
                    + [_pp((h.get("weights") or {}).get(k), 1) for k in R.FAMILIES] for h in hist]
            st.markdown(ui.table(["估權日", "狀態", "g"] + [R.FAM_ZH[k] for k in R.FAMILIES], body, left=(1,)), unsafe_allow_html=True)


def _account(p: dict, ctx: dict | None = None) -> None:
    st.markdown(ui.section("帳戶壓力預算（RC11 第 7 節；3.49.1 與規則選出的組合合成同一套）", "超限立即提示；系統只提示、不下單"),
                unsafe_allow_html=True)
    opts = [f"{100 * float(x):.0f}%" for x in p.get("l_choices") or (0.10, 0.20, 0.30, 0.40, 0.50)]
    L_opt = st.radio("可承受回撤 L（第一次使用必選，不預設）", opts, index=None, horizontal=True, key="r349_L")
    c1, c2, c3 = st.columns(3)
    d = c1.number_input("目前回撤（以單位淨值計，%）", 0.0, 60.0, 0.0, 0.5, key="r349_d") / 100
    held = c2.number_input("目前模型部位（占總資產 %）", 0.0, 100.0, 0.0, 1.0, key="r349_held") / 100
    mdd = c3.number_input("模型歷史最大回撤（%）", 5.0, 90.0, 100 * float(p["model_mdd"]), 0.1, key="r349_mdd") / 100
    c4, c5, c6 = st.columns(3)
    etf = c4.number_input("另持含息 0050（%）", 0.0, 100.0, 0.0, 1.0, key="r349_etf") / 100
    etf_mdd = c5.number_input("0050 歷史最大回撤（%）", 5.0, 90.0, 100 * float(p["etf_mdd"]), 0.1, key="r349_etfmdd") / 100
    tc = c6.number_input("計畫交易的預估成本（占總資產 %）", 0.0, 5.0, 0.0, 0.05, key="r349_tc") / 100
    if L_opt is None:
        st.info("請先選擇可承受回撤 L。選項的代價：L 越小，模型部位越小、現金越多，長期報酬也越低；部位變小還會放大最低手續費。")
        _presets(p, mdd)
        _min_fee(p)
        return
    L = float(L_opt.rstrip("%")) / 100
    if L >= 0.5 - 1e-9:
        st.warning("L＝50%：歷史同步壓力下帳戶可能虧損一半。只有在你確定要用「0050 五成＋中線五成」這類高曝險配置時才選。")
    reserve = float(p["reserve"]) + tc
    a = R.account_cap(L, d, mdd, reserve, [(etf, etf_mdd)] if etf > 0 else [], float(p["stress_mult"]))
    stt = R.cap_status(held, a["cap"])
    st.session_state["kq_stress_room"] = max(0.0, a["cap"] - held)          # v3.51.0 給 kosto.capgate：壓力後還能再放多少（只存在這次開啟的頁面）
    col = {"over": "#9c1854", "under": "#8a5a00", "ok": "#2552aa"}[stt["level"]]
    st.markdown(ui.cards([("剩餘緩衝 b", _pp(a["buffer"]), f"1 −（1 − {L_opt}）÷（1 − {_pp(d, 1)}）"),
                          ("模型部位上限", _pp(a["cap"]), f"壓力跌幅 {_pp(a['model_stress'], 3)}；準備 {_pp(reserve)}"),
                          ("其他資產壓力", _pp(a["other_stress"]), "0050 以 1.25 × 歷史回撤計"),
                          ("現金至少", _pp(max(0.0, 1 - a["cap"] - etf)), "其餘放現金")]), unsafe_allow_html=True)
    st.markdown(f"<div class='kq-panel' style='border-left:4px solid {col}'>{ui.esc(stt['text'])}</div>", unsafe_allow_html=True)
    if a["raw"] < 0:
        st.error("剩餘緩衝已不足：模型部位上限為 0，停止新增風險，並列出無法賣出的持倉（處置、跌停鎖死）。")
    if L < float(p["etf_mdd"]) and etf > 0:
        st.caption(f"L 低於 0050 歷史回撤 {_pp(p['etf_mdd'], 0)} 時，0050 本身也會用掉大部分預算，已在上限中扣除。")
    _forced(L, held if held > 0 else a["cap"], mdd, reserve, [(etf, etf_mdd)] if etf > 0 else [], p)
    _mix(L, d, reserve, mdd, etf_mdd, p, ctx or {})
    _feasible(L, d, reserve, mdd, etf_mdd, p)
    _presets(p, mdd)
    _min_fee(p)


def _forced(L: float, held: float, mdd: float, reserve: float, others: list, p: dict) -> None:
    """R-11：回撤預算的順週期性質——跌越多、上限越低，守上限就得在低點賣。事先看清楚，不要臨時才發現。"""
    rows = R.forced_sell_path(L, held, mdd, reserve, float(p["stress_mult"]), others=others)
    st.markdown(ui.section("如果模型繼續下跌：上限會降多少、要賣多少（逼賣帶）",
                           f"以模型部位 {_pp(held)} 試算；其他資產與現金不變。這是回撤預算的固有性質：守住 L 的代價是跌深時被迫減碼"),
                unsafe_allow_html=True)
    st.markdown(ui.table(["模型再跌", "帳戶回撤", "自然比重", "新的上限", "要賣出（占總資產）"],
                         [[_pp(r["drop"], 0), _pp(r["acct_dd"]), _pp(r["natural"]), _pp(r["cap"]), _pp(r["sell"])] for r in rows]),
                unsafe_allow_html=True)
    st.caption("不想在低點被迫賣出，就選較大的 L 或一開始持有較少；系統只提示，不下單。")


def _mix(L: float, d: float, reserve: float, mdd: float, etf_mdd: float, p: dict, ctx: dict) -> None:
    """R-02：規則選出的組合（例如 K4＝0050 五成＋中線五成）和 L 是否衝突；衝突時依同一套公式下修，差額放現金。"""
    from .checkup import CANDS, WEIGHTS
    zh = dict(CANDS)
    mdd_map = {"mid": mdd, "short": mdd, "long": mdd, "0050": etf_mdd, "TSMC": etf_mdd}
    # 中線與 0050 用上面輸入的歷史最大回撤（使用者可改大）；長線、短線、台積電才用「模型全面體檢」的回測淨值
    mdd_map.update({k: v for k, v in (ctx.get("mdd") or {}).items() if k in ("long", "short", "TSMC") and v is not None and ui.ok(v)})
    rec = ctx.get("rec") or {}
    keys = ([f"規則選出的組合（{rec['key']}）"] if rec.get("key") else []) + [f"{k} {zh[k]}" for k in ("K4", "K8", "K2", "K6")]
    sel = st.selectbox("用哪個配置檢查（規則選出的組合來自「模型全面體檢」）", keys, key="r349_mix")
    if sel.startswith("規則選出的組合"):
        mix = dict(rec.get("weights") or {})
    else:
        mix = dict(WEIGHTS[sel.split()[0]])
    f = R.fit_mix_to_L(mix, L, mdd_map, d, reserve, float(p["stress_mult"]))
    st.markdown(ui.section("配置與 L 是否衝突", f"同步壓力跌幅＝Σ 比重 × 1.25 × 各自歷史最大回撤；需要 L ≥ {_pp(f['needed_L'])}"),
                unsafe_allow_html=True)
    rows = [[R.MIX_ZH.get(k, k), _pp(mix.get(k, 0.0)), _pp(f["mix"].get(k, 0.0))] for k in list(mix) + ["cash"]]
    st.markdown(ui.table(["資產", "原配置", f"L＝{_pp(L, 0)} 下的上限"], rows, left=(0,)), unsafe_allow_html=True)
    if f["conflict"]:
        st.error(f"衝突：這個配置的壓力跌幅 {_pp(f['stress_before'])} 超過剩餘預算 {_pp(f['budget'])}。"
                 f"依同一套規則，模型部位乘以 {f['scale_model']:.2f}"
                 + (f"、其他資產乘以 {f['scale_other']:.2f}" if f["scale_other"] < 1 else "") + "，其餘放現金。")
    else:
        st.success(f"不衝突：壓力跌幅 {_pp(f['stress_before'])} 在剩餘預算 {_pp(f['budget'])} 以內。")


def _feasible(L: float, d: float, reserve: float, mdd: float, etf_mdd: float, p: dict) -> None:
    """v3.49.6：上限算得出來不代表做得到。小額分批會被最低手續費吃掉，回撤接近 L 時還會鎖在現金。"""
    from . import account as AC
    st.markdown(ui.section("這個上限實際做得到嗎", "用你的資金與券商低消檢查；低於門檻就減席、併入 0050 或停止新增"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cap = c1.number_input("總資金（元）", 50_000, 100_000_000, 1_000_000, 50_000, key="r3496_cap")
    mf = c2.number_input("每筆最低手續費（元）", 0.0, 100.0, 20.0, 1.0, key="r3496_minfee")
    half = c3.radio("配置", ["中線與 0050 各半", "只用中線"], horizontal=True, key="r3496_mix")
    sm = float(p["stress_mult"])
    mix, stress = ({"mid": 0.5, "0050": 0.5} if half.startswith("中線與") else {"mid": 1.0}), {"mid": mdd * sm, "0050": etf_mdd * sm}
    cm = AC.CostModel(min_fee_board=mf, min_fee_odd=mf)
    r = AC.Rules(L=L, b=reserve)                            # v3.49.7 每席下限由費率模型推出，低消只要改一個地方
    rows = []
    for x in dict.fromkeys([d, 0.0, L * 0.25, L * 0.5, L * 0.75, L * 0.9]):
        q = AC.plan(cap, mix, stress, r, x, cm=cm)
        rows.append([_pp(x) + ("（目前）" if x == d else ""), _pp(q["target"]["mid"], 2), _pp(q["weights"]["mid"], 2), _pp(q["weights"].get("0050", 0.0), 2), _pp(q["cash"], 2),
                     f"{q['batch']:,.0f}" if q["seats"] else "—", _pp(q["round_trip"], 2) if q["round_trip"] is not None else "—", ui.esc(q["action"])])
    st.markdown(ui.table(["帳戶回撤", "風險上限（中線）", "實際中線", "實際 0050", "現金", "每批金額", "換一輪成本", "做法"], rows, left=(0, 7)), unsafe_allow_html=True)
    n4, n8 = AC.min_capital(mix, stress, r, cm=cm), AC.min_capital(mix, stress, r, cm=cm, seats=r.seats)
    st.caption(f"最小一席付得過低消的總資金：{r.min_seats} 席約 {n4 / 1e4:,.0f} 萬、{r.seats} 席約 {n8 / 1e4:,.0f} 萬。這是策略設定，不是門檻：未達也能買，只是每筆都付低消，成本率較高；"
               "這裡的做法是把股票部位併入 0050。"
               f"回撤到 {_pp(AC.lock_drawdown(L, reserve), 2)} 時上限會變成 0，淨值不再變動、就永遠回不來。所以規則先寫好：剩餘額度低於滿額 {r.floor:.0%} 就先停；"
               f"冷卻 {r.cool} 個交易日而且大盤站回 200 日線，才能把風險高點重設到當時的淨值；自起點累計損失 {r.total_L:.0%} 就停用，不再重設。"
               "這表示你選的回撤是「每一輪」的上限，不是一輩子的上限。這套再進場規則還沒有用真實資料驗證過。")


def _min_fee(p: dict) -> None:
    """R-04：100 萬資金分 4 批（中線）或 12 批（長線）時，名次權重小的幾檔會碰到最低手續費。"""
    st.markdown(ui.section("最低手續費的實際成本", "回測假設來回約 0.671%；資金分批後，小額部位會碰到最低手續費"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns(3)
    cap = c1.number_input("模型部位金額（元）", 50_000, 100_000_000, 1_000_000, 50_000, key="r349_fee_cap")
    mf = c2.number_input("最低手續費（元，依你的券商）", 0.0, 100.0, 20.0, 1.0, key="r349_minfee")
    disc = c3.number_input("手續費折扣", 0.1, 1.0, 0.6, 0.05, key="r349_disc")
    rows = R.effective_cost(cap, 1.0, (1, 4, 12), 8, mf, 0.001425 * disc)
    zh = {1: "一次買齊", 4: "4 批（中線、R2′）", 12: "12 批（長線）"}
    st.markdown(ui.table(["分批", "每批金額", "最小一檔", "碰到低消", "實際來回成本", "比假設多", "不碰低消需要"],
                         [[zh.get(r["batches"], r["batches"]), f"{r['batch']:,.0f}", f"{r['smallest']:,.0f}", f"{r['hits']}／8",
                           _pp(r["rate"], 3), _pp(r["extra"], 3), f"{r['need'] / 1e4:,.1f} 萬"] for r in rows], left=(0,)),
                unsafe_allow_html=True)
    st.caption("每檔各買賣一次的上限估計（續抱的股票不必換手，實際會低一些）。盤中零股的最低手續費各券商不同（有 1 元也有 20 元），請填你的。")


def _presets(p: dict, mdd: float) -> None:
    cap_in = st.number_input("總資金（元，用來估算每批成本）", 50_000, 100_000_000, 1_000_000, 50_000, key="r349_cap")
    rows = []
    for L in p.get("l_choices") or (0.10, 0.20, 0.30, 0.40, 0.50):
        a = R.account_cap(L, 0.0, mdd, float(p["reserve"]), [], float(p["stress_mult"]))
        bc = R.batch_cost(cap_in, a["cap"])
        g = a["cap"] * 0.12 + (1 - a["cap"]) * 0.015
        rows.append([f"{L:.0%}", _pp(a["cap"]), f"{bc['batch']:,.0f}", _pp(bc["rate"], 3), f"{(1 + g) ** 10:.2f} 倍"])
    st.markdown(ui.table(["L", "起始部位上限", "每批金額（四批）", "單批來回成本率", "十年終值示例"], rows), unsafe_allow_html=True)
    st.caption("十年終值示例假設股票年報酬 12%、現金 1.5%、不再平衡（滿倉為 3.11 倍），只說明 L 的長期代價，不是預測。"
               "成本：手續費 0.1425% 六折、最低 20 元、賣出稅 0.3%、雙邊滑價各 0.1%。")


def _attribution() -> None:
    st.markdown(ui.section("實帳與紙上落差：依固定順序逐步替換", "每一步只改一項；各步差額加總必須等於總差"), unsafe_allow_html=True)
    ex = R.attribution_example()
    df = pd.DataFrame({"步驟": [r["step"] for r in ex["rows"]], "這一步之後的損益（元）": [r["pnl"] for r in ex["rows"]]})
    ed = st.data_editor(df, hide_index=True, disabled=["步驟"], key="r349_attr", width="stretch")
    try:
        a = R.attribution(list(ed["這一步之後的損益（元）"].astype(float)), tuple(ed["步驟"]))
    except Exception:  # noqa: BLE001
        st.warning("請輸入數字。")
        return
    rows = [[ui.esc(r["step"]), f"{r['pnl']:,.0f}", "—" if r["diff"] is None else f"{r['diff']:+,.0f}"] for r in a["rows"]]
    st.markdown(ui.table(["步驟", "損益", "與上步差"], rows, left=(0,)), unsafe_allow_html=True)
    st.caption(f"紙上到實帳合計 {a['total']:+,.0f} 元；逐步加總{'一致' if a['check'] else '不一致（請檢查輸入）'}。"
               "沒有同時點可比價格時，把「成交時間」與「成交價差」合併為「執行差待拆」，不要虛構拆分。")


def _rules(p: dict) -> None:
    st.markdown(ui.section("制度斷點日曆", "回測與重播依生效日切換"), unsafe_allow_html=True)
    st.markdown(ui.table(["生效日", "制度", "對系統的影響"],
                         [[r["date"], ui.esc(r["item"]), ui.esc(r["effect"])] for r in R.REGIME_CALENDAR], left=(1, 2)),
                unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    px = c1.number_input("股價（元）", 0.01, 100000.0, 1050.0, 1.0, key="r349_px")
    day = c2.date_input("日期", pd.Timestamp("2027-07-05"), key="r349_day")
    st.caption(f"上市股票升降單位：{R.tick_size(px, day):g} 元")
    cr = p.get("crit") or R.DEFAULTS["crit"]
    st.markdown(ui.section("確認性檢定（H1 R1、H2 R2′、H3 R3 對 B1b）", "QS 核 fixed-b，b＝0.2；Holm 依序"), unsafe_allow_html=True)
    st.markdown(ui.table(["關卡", "名目 α", "臨界值"], [["第一關", "1/60", f"{cr['first']:.3f}"], ["第二關", "1/40", f"{cr['second']:.3f}"],
                                                   ["第三關", "1/20", f"{cr['third']:.3f}"]]), unsafe_allow_html=True)
    st.caption("臨界值為 RC11 試算值（每格 10 萬次）；P1 以每格 100 萬次重新校準後覆寫設定檔。另需通過急跌段閘門（平均差 ≥ −2pp、最差段 ≥ −5pp）"
               "與下行 β（不高於 B1b 0.05 以上）才可能換模。")
    st.markdown(ui.section("落後警戒線（自我標準化，試行）", "只觸發人工健檢，不自動停用或改權重"), unsafe_allow_html=True)
    a1, a2, a3, a4 = st.columns(4)
    cum = a1.number_input("累計對數落後（%）", -80.0, 80.0, -6.0, 0.5, key="r349_cum") / 100
    sd = a2.number_input("日差標準差（%）", 0.01, 10.0, 0.64, 0.01, key="r349_sd") / 100
    t = a3.number_input("天數 t", 2, 245, 60, 1, key="r349_t")
    kap = a4.number_input("κ（長期變異／日變異，≥1）", 1.0, 20.0, 1.0, 0.1, key="r349_k")
    c = float(p.get("alarm_c", 2.392))
    z = cum / (sd * math.sqrt(t) * math.sqrt(kap))
    line = -c * sd * math.sqrt(t) * math.sqrt(kap)
    st.markdown(ui.kv([("Z 值", f"{z:+.3f}"), ("警戒線（對數）", f"{100 * line:+.2f}%"),
                       ("警戒線（相對財富）", f"{100 * (math.exp(line) - 1):+.2f}%"),
                       ("結果", "觸發人工健檢" if z < -c else "未觸發")]), unsafe_allow_html=True)
    st.caption(f"倍數 {c} 在獨立情境下單條線一年誤報約 5%；日差有相依時會升高（MA(5)、κ 已知時約 7.4%）。"
               "真實誤報率要在 P1 以開發期重播量測後才定案。")
