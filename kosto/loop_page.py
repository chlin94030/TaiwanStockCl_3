"""v3.49.1「研究室 → 實績閉環」分頁：燈號、封存鏈、前瞻成績榜、實帳匯入與落差、調整提案與簽核。

只顯示與提示：不改模型、不下單、不上傳任何使用者資料（實帳 CSV 只在這次連線內處理）。
"""
from __future__ import annotations

import io

import pandas as pd
import streamlit as st

from . import loop as LP
from . import ui

LIGHT = {"red": ("警示", "var(--bad)"), "yellow": ("留意", "var(--warn)"), "green": ("正常", "var(--ok)"), "gray": ("未開始", "var(--off)")}   # v3.49.3 燈號色與漲跌色分開
TEMPLATE = "日期,代號,買賣,股數,價格,手續費,交易稅,委託股數\n2026-12-22,2330,買,100,1050,63,0,100\n2026-12-22,0050,買,1000,195.5,116,0,1000\n"


def _pp(x, d=2) -> str:
    return "–" if x is None or not ui.ok(x) else f"{100 * float(x):.{d}f}%"


def render(res: dict | None, B=None) -> None:
    res = res or {}
    lp = res.get("loop") or {}
    chain = (res.get("auto") or {}).get("seals") or []
    st.markdown(ui.section("實績驗效閉環（3.49.1）",
                           "真實資料每天回到系統：正式封存＋雜湊鏈、停滯偵測、前瞻成績榜、實帳落差、調整提案；只提示，不改模型、不下單"),
                unsafe_allow_html=True)
    if not lp:
        st.info("每日研究還沒有實績閉環結果（3.49.1 更新後、台北 23:00 之後的第一次 GitHub 每日研究會開始封存）。"
                "下方「實帳匯入與落差」與「規則」可以先用。")
    hb = lp.get("heartbeat") or {}
    name, col = LIGHT.get(hb.get("light", "gray"), LIGHT["gray"])
    stl = hb.get("stale") or {}
    st.markdown(ui.cards([("燈號", f"<span style='color:{col}'>●</span> {name}", "警示（紫紅）＝停滯、鏈斷、落後警戒；留意（琥珀）＝停發、IC 轉負、不完整；正常＝藍"),
                          ("最新正式封存", ui.esc(stl.get("last_official") or "–"), f"應有 {ui.esc(stl.get('expected') or '–')}"),
                          ("封存鏈", f"{len(chain)} 筆", "完整" if (hb.get("verify") or {}).get("ok", True) else "驗證不過"),
                          ("待處理提案", f"{sum(1 for x in lp.get('proposals') or [] if not x.get('signed'))} 件", "A 自動、B／C／D 需簽核")]),
                unsafe_allow_html=True)
    views = {"燈號總覽": lambda: _lights(lp), "封存鏈": lambda: _chain(chain), "前瞻成績榜": lambda: _board(lp, res),
             "實帳匯入與落差": lambda: _ledger(B, chain, res), "調整提案與簽核": lambda: _proposals(lp), "規則": _rules}
    pick = st.segmented_control("檢視", list(views), default="燈號總覽", key="loop_view") or "燈號總覽"
    views[pick]()
    st.caption("僅供研究參考，非投資建議；系統不接券商、不會自動下單、不會自動換模型。")


def _lights(lp: dict) -> None:
    hb = lp.get("heartbeat") or {}
    items = hb.get("items") or []
    if not items:
        st.markdown("<div class='kq-muted'>還沒有燈號。</div>", unsafe_allow_html=True)
        return
    rows = [[f"<span style='color:{LIGHT.get(x['level'], LIGHT['gray'])[1]}'>●</span> {ui.esc(LIGHT.get(x['level'], LIGHT['gray'])[0])}",
             ui.esc(x["name"]), ui.esc(x["text"])] for x in items]
    st.markdown(ui.table(["燈號", "項目", "說明"], rows, left=(0, 1, 2)), unsafe_allow_html=True)
    stl = hb.get("stale") or {}
    if stl.get("missing"):
        st.warning("鏈開始後缺少正式封存的交易日：" + "、".join(stl["missing"]) + "（若是颱風等臨時休市，請加到 config/daily/closures.json）")
    sl = lp.get("seal") or {}
    if sl:
        ts = sl.get("ts") or {}
        st.markdown(ui.section("今天這次執行", f"身分：{ui.esc(lp.get('role', ''))}（official＝正式；audit＝重跑稽核；failed＝資料未定版；preview＝23:00 前）"),
                    unsafe_allow_html=True)
        src = "、".join(f"{k} {v}" for k, v in (ts.get("sources") or {}).items())
        st.markdown(ui.table(["時間戳", "值"], [["所屬交易日", ui.esc(ts.get("period", ""))], ["生效（下一個交易日開盤）", ui.esc(ts.get("effective", ""))],
                                               ["各資料來源日期", ui.esc(src)], ["資料包建立", ui.esc(str(ts.get("fetched", "")))],
                                               ["封存時間", ui.esc(ts.get("sealed", ""))]], left=(0, 1)), unsafe_allow_html=True)
        if sl.get("regime"):
            st.caption("已生效的制度斷點：" + "、".join(sl["regime"]) + "（前後的成交與處置規則不同，比較時分段）")


def _chain(chain: list) -> None:
    vf = LP.verify(chain)
    if vf["ok"]:
        st.success(f"雜湊鏈完整：{vf.get('n', 0)} 筆、正式封存 {vf.get('official', 0)} 天。")
    else:
        st.error(f"雜湊鏈在第 {vf['bad']} 筆驗證不過：{vf['why']}")
    if chain:
        rows = [[r["seq"], ui.esc(r["role"]), ui.esc(r["data_asof"]), ui.esc((r["payload"].get("ts") or {}).get("sealed", "")),
                 ui.esc(r["payload"]["lines_sha256"][:12]), "–" if "same_as_official" not in r else ("相同" if r["same_as_official"] else "不同")]
                for r in chain[-15:][::-1]]
        st.markdown(ui.table(["序", "身分", "交易日", "封存時間", "名單雜湊", "與正式封存比"], rows), unsafe_allow_html=True)
        st.download_button("下載封存鏈（JSONL，自己保存一份）", LP.export_jsonl(chain), file_name="kosto_seals.jsonl", mime="application/json")
    f = st.file_uploader("比對：上傳你之前下載的封存鏈", type=["jsonl", "json", "txt"], key="loop_cmp")
    if f is not None:
        try:
            c = LP.compare_copy(LP.load_jsonl(f.getvalue()), chain)
            (st.success if c["ok"] else st.error)(
                f"你保存的 {c['mine']} 筆" + ("全部原封不動地在線上鏈中（只往後新增）。" if c["ok"] else f"中有 {len(c['changed'])} 筆在線上找不到：{c['changed']}（紀錄可能被改動）"))
        except Exception as e:  # noqa: BLE001
            st.error("檔案讀不出來：" + str(e)[:150])
    st.caption("規則：台北 23:00 之後第一次「資料已定版」的執行＝當天正式封存；之後重跑只記成稽核，不會取代。名單與時間戳都在雜湊裡。")


def _books(res: dict) -> None:
    """v3.49.6 四帳日結：同一套帳、同本金、同日期；沒有資料的帳寫缺件。"""
    from .frontpage import H_ZH
    from .replay import BOOKS_ZH
    bk = res.get("books") or {}
    st.markdown(ui.section("四帳日結", "封存名單用交易帳重算：開盤前定股數、T＋2、低消、合法檔位、漲跌停、股息；0050 用同一套規則"), unsafe_allow_html=True)
    if not bk:
        st.caption("還沒有資料。更新到 3.49.6 後的第一次每日研究會開始記錄。")
        return
    rows = []
    for h, x in (bk.get("h") or {}).items():
        a, b, c = x.get("B0R"), x.get("0050"), x.get("compare") or {}
        if not a:
            rows.append([H_ZH.get(h, h), ui.esc(x.get("state", "")), str(x.get("entries", 0)), "–", "–", "–", "–", "–", "–"])
            continue
        if a.get("grade") == "僅供參考":
            st.warning(f"{H_ZH.get(h, h)}：有 {a.get('capacity_unknown', 0)} 筆容量未知、{a.get('unresolved_corp', 0)} 筆除權息未解，成績只供參考。")
        k = [f"空手 {a['flat_lists']}" if a.get("flat_lists") else "", f"沒產生 {a['missing_lists']}" if a.get("missing_lists") else "", f"來源故障 {a['source_fail_lists']}" if a.get("source_fail_lists") else "",
             f"拒收 {a['rejected_lists']}" if a.get("rejected_lists") else "", f"缺件 {a['missing_tickers']} 檔" if a.get("missing_tickers") else ""]
        k = "、".join(z for z in k if z)
        rows.append([H_ZH.get(h, h), f"{a['from']} 起 {a['days']} 天", str(x["entries"]) + (f"（{k}）" if k else ""), f"{a['net_pnl']:+,.0f}", f"{b['net_pnl']:+,.0f}", _pp(c.get("log_excess")),
                     f"{_pp(a['mdd'])}／{_pp(b['mdd'])}", f"{a['fees'] + a['taxes']:,.0f}", f"{a['min_fee_orders']}／{a['orders']}"])
    st.markdown(ui.table(["期間", "範圍", "封存名單", "名單淨損益（元）", "0050 淨損益（元）", "費後對數差", "回撤 名單／0050", "費用＋稅", "碰低消"], rows, left=(0, 1)), unsafe_allow_html=True)
    st.caption(f"本金 {bk.get('capital', 0):,.0f} 元的試算，不是實際成交。{BOOKS_ZH['B1b']}：{(bk.get('B1b') or {}).get('state')}。{BOOKS_ZH['REAL']}：{(bk.get('REAL') or {}).get('state')}。"
               "逐筆追溯（名單 → 目標股數 → 委託 → 成交 → 交割日）在驗證報告 zip 的 books 資料夾。")
    bad = [(h, u) for h, x in (bk.get("h") or {}).items() for u in x.get("unresolved") or []]
    if bad:
        st.warning("有除權息還沒有類別資料，淨值先不補差額：" + "、".join(f"{u['ticker']}（{u['day']}）" for _, u in bad[:8]))


def _broker(raw: bytes | None, B=None, res: dict | None = None) -> None:
    """v3.49.7 成交回報閉環：自己的成交明細 → 對帳 → 差異拆解 → 滑價校準 → 重播參數。只在這個工作階段的記憶體裡處理。"""
    from . import broker as BR
    from .replay import Policy
    st.markdown(ui.section("成交回報閉環", "匯入自己的成交明細，看建議和實際差在哪裡；檔案不會儲存或上傳"), unsafe_allow_html=True)
    st.caption("用上面同一份成交明細；加上「下單時價格」欄可以把等待和價差分開。有帳號、姓名等欄位會整份拒收，請先刪掉。")
    if raw is None:
        st.markdown(f"<div class='kq-muted'>{BR_NOTE}</div>", unsafe_allow_html=True)
        return
    try:
        fills = BR.parse(raw)
    except BR.PrivateColumn as e:
        st.error(str(e))
        return
    except Exception as e:  # noqa: BLE001
        st.error("檔案讀不出來：" + str(e)[:160])
        return
    st.success(f"讀到 {len(fills)} 筆成交、{fills['ticker'].nunique()} 檔、{fills['date'].min()}～{fills['date'].max()}")
    auto = _sealed(B, res, fills) if B is not None else None                # v3.49.8：直接用當天封存的名單對帳，不必自己做建議檔
    g = st.file_uploader("或自己放當天建議（CSV：代號、買賣別、股數、參考價、期末價）", type=["csv", "txt"], key="br_g")
    if g is None and auto:
        return
    if g is None:
        st.info("再放入當天的建議檔，就能拆出「沒買、少買、沒成交、價差、費稅」各差多少。")
        return
    try:
        q = pd.read_csv(io.BytesIO(g.getvalue()), dtype=str).rename(columns=lambda c: str(c).strip())
        plan = [{"ticker": r["代號"], "side": "B" if "買" in r["買賣別"] else "S", "shares": int(r["股數"]), "ref": float(r["參考價"])} for _, r in q.iterrows()]
        end = {r["代號"]: float(r["期末價"]) for _, r in q.iterrows()}
        for t in set(fills["ticker"]) - set(end):
            end[t] = float(fills[fills["ticker"] == t]["price"].iloc[-1])
        a = BR.attribute(plan, fills, end)
    except Exception as e:  # noqa: BLE001
        st.error("建議檔讀不出來：" + str(e)[:160])
        return
    st.markdown(ui.table(["步驟", "損益（元）", "和上一步差"], [[ui.esc(r["step"]), f"{r['pnl']:+,.0f}", "—" if r["diff"] is None else f"{r['diff']:+,.0f}"] for r in a["rows"]], left=(0,)), unsafe_allow_html=True)
    st.caption(f"建議到實帳合計差 {a['total']:+,.0f} 元，逐步加總{'一致' if a['check'] else '不一致'}。沒下單：{'、'.join(a['missed']) or '無'}；名單外：{'、'.join(a['extra']) or '無'}。"
               + ("" if a["fees_known"] else "部分成交沒有手續費欄，用模型費率估。"))
    o = fills.merge(pd.DataFrame(plan)[["ticker", "side", "ref"]], on=["ticker", "side"], how="inner")
    cal = BR.calibrate(o, str(fills["date"].max()))
    p, t = BR.to_policy(cal, Policy())
    st.caption("回灌重播參數：" + t + "。" + ("" if p == Policy() else "只在這個畫面試算，不會自動改掉每日四帳的設定。"))


def _sealed(B, res: dict | None, fills) -> bool:
    """封存名單 × 成交明細，逐席對帳＋損益拆解。"""
    from . import broker as BR
    from .frontpage import H_ZH
    log = ((res or {}).get("auto") or {}).get("picks_log") or []
    a, b, c = st.columns(3)
    day = a.selectbox("成交日", sorted(fills["date"].astype(str).unique(), reverse=True), key="br_day")
    h = b.selectbox("照哪一份名單", ["mid", "short", "long"], format_func=lambda x: H_ZH.get(x, x), key="br_h")
    cap = c.number_input("這份名單投入的金額（元）", 1000.0, 1e9, 100000.0, 1000.0, key="br_cap")
    p = BR.sealed_plan(B, log, h, day, cap)
    if p.get("error"):
        st.info("不能自動對帳：" + p["error"] + "。")
        return False
    x = BR.sealed_check(p, fills)
    st.markdown(ui.table(["席", "代號", "應買股數", "開盤", "實買", "均價", "滑價", "結果"], [[r["seat"], r["ticker"], f"{r['shares']:,}", r["ref"] or "–", f"{r['filled']:,}", f"{r['avg_price']:.2f}" if r["avg_price"] else "–", _bp(r["slip_bp"]), r["state"]] for r in x["rows"]], left=(1, 7)), unsafe_allow_html=True)
    st.caption(f"名單 {p['list_date']} 封存，{p['fill_day']} 進場，{p['settle']} 交割。買到 {x['count']['買到']}、部分 {x['count']['部分買到']}、沒下單 {x['count']['沒下單']}、開盤買不到 {x['count']['開盤買不到']}；名單外：{'、'.join(x['extra']) or '無'}。"
               f"可用滑價樣本 {x['fills']}／{x['need']} 筆，滿了才會用來校準成本。")
    pl = [{"ticker": r["ticker"], "side": "B", "shares": r["shares"], "ref": r["ref"]} for r in p["rows"] if r["shares"] and r["ref"]]
    f = fills[(fills["date"].astype(str) == day) & (fills["side"] == "B")]
    end = {r["ticker"]: r["end"] for r in p["rows"] if r["end"]}
    end.update({t: float(f[f["ticker"] == t]["price"].iloc[-1]) for t in set(f["ticker"]) - set(end)})
    if pl and len(f):
        q = BR.attribute(pl, f, end)
        st.markdown(ui.table(["步驟", "損益（元）", "和上一步差"], [[ui.esc(r["step"]), f"{r['pnl']:+,.0f}", "—" if r["diff"] is None else f"{r['diff']:+,.0f}"] for r in q["rows"]], left=(0,)), unsafe_allow_html=True)
        st.caption(f"用最新收盤估到今天。逐步加總{'一致' if q['check'] else '不一致'}。")
        st.session_state["kq_fill_state"] = {"n": int(len(fills)), "reconciled": bool(q["check"] and not x["extra"])}          # v3.51.0 對不平或有名單外的成交 → 新增部位的門會關上（只存在這次開啟的頁面）
    return True


BR_NOTE = "還沒有匯入。沒有券商成交時，實帳欄會一直寫「缺件」，不會用試算代填。"


def _board(lp: dict, res: dict) -> None:
    _books(res)
    bd = lp.get("board") or {}
    rows = bd.get("rows") or []
    if rows:
        out = []
        for r in rows:
            nav = r.get("nav") or {}
            out.append([ui.esc(r["line"]), ui.esc(r["role"]), ui.esc(str(r.get("since") or "–")), r.get("records", 0), r.get("independent", 0),
                        _pp(r.get("mean_excess")), _pp(r.get("all_excess")),
                        (_pp(nav.get("ret")) + "／" + _pp(nav.get("mdd"))) if nav.get("days") else "–", ui.esc(r.get("note", ""))])
        st.markdown(ui.table(["線", "角色", "起算", "紀錄", "獨立批次", "獨立批次平均超額", "全部平均", "影子帳 報酬／回撤", "備註"], out,
                             left=(0, 8)), unsafe_allow_html=True)
        b = bd.get("bench") or {}
        st.caption(f"含息 0050 同期：{_pp(b.get('ret'))}（回撤 {_pp(b.get('mdd'))}）。名單每天重疊時，只有「獨立批次」是互相獨立的樣本；"
                   "樣本少時一律標示無法判定，未滿 735 個交易日不作換模判斷。")
    sc = bd.get("screen") or []
    if sc:
        st.markdown(ui.section("W 系列：第一階段初篩", "通過只代表沒有明顯變差、可送確認軌；零超額模擬下報酬型規則單條約五成會「通過」"),
                    unsafe_allow_html=True)
        st.markdown(ui.table(["影子線", "期間", "天數", "報酬差", "狀態"],
                             [[ui.esc(x["key"]), ui.esc(x.get("h", "")), x.get("days") or 0, _pp(x.get("d_ret")), ui.esc(x.get("status", ""))] for x in sc]),
                    unsafe_allow_html=True)
    ic = (res.get("r349") or {}).get("ic_monthly") or []
    if ic:
        st.markdown(ui.section("快軌：R2′ 每月（不重疊）訊號檢查", "總分 IC 與 Q5−Q1；最近 12 個月有 10 個月 IC < 0 才亮黃燈，只觸發人工檢視"),
                    unsafe_allow_html=True)
        st.markdown(ui.table(["截面", "總分 IC", "Q5−Q1", "動能", "營收", "估值", "穩健"],
                             [[x["date"], _n(x.get("ic")), _pp(x.get("q51")), _n(x.get("mom")), _n(x.get("rev")), _n(x.get("val")), _n(x.get("risk"))]
                              for x in ic[::-1]]), unsafe_allow_html=True)


def _n(x) -> str:
    return "–" if x is None or not ui.ok(x) else f"{float(x):+.3f}"


def _ledger(B, chain: list, res: dict | None = None) -> None:
    st.markdown(ui.section("實帳匯入與落差（只在這次連線內處理，不會上傳）",
                           "券商成交明細 CSV → 對照開盤價的滑價、最低手續費、未成交；每組 ≥ 30 筆且偏差 > 5bp 才產生成本提案（待簽核）"),
                unsafe_allow_html=True)
    st.download_button("下載範本 CSV", TEMPLATE.encode("utf-8-sig"), file_name="kosto_fills_template.csv", mime="text/csv")
    f = st.file_uploader("上傳成交明細 CSV（代號請保留前導零）", type=["csv"], key="loop_fills")
    if f is None:
        st.caption("欄位：日期、代號、買賣（買／賣）、股數、價格；選填：手續費、交易稅、委託股數、類別（整股／零股，沒填依股數判斷）。")
        _broker(None)
        return
    try:
        fills = LP.read_fills(f.getvalue())
    except Exception as e:  # noqa: BLE001
        st.error("未載入：" + str(e)[:200])
        return
    if B is None:
        st.warning("沒有研究資料包，無法對照開盤價。")
        return
    c1, c2 = st.columns(2)
    mf = c1.number_input("最低手續費（元）", 0.0, 100.0, 20.0, 1.0, key="loop_minfee")
    slip = c2.number_input("目前假設的單邊滑價（bp）", 0.0, 100.0, 10.0, 1.0, key="loop_slip")
    dr = LP.drift(B, fills, min_fee=mf, assumed_slip=slip / 1e4)
    g = dr["groups"]
    if g:
        st.markdown(ui.table(["類別", "金額", "筆數", "可對照", "中位滑價", "p90 滑價", "碰到低消", "未成交比例"],
                             [[ui.esc(x["route"]), ui.esc(x["size"]), x["n"], x["n_ref"], _bp(x["median_bp"]), _bp(x["p90_bp"]),
                               _pp(x["fee_hit"], 0), _pp(x["unfilled"], 0)] for x in g]), unsafe_allow_html=True)
    for p in dr["proposals"]:
        st.info(f"B 級提案 {p['id']}：{p['text']} → {p['action']}")
    for line in ("B0-mid", "B0-short", "B0-long", "R2p"):
        fr = LP.follow_rate(chain, fills, line)
        if fr.get("n"):
            st.caption(f"{line}：正式封存建議 {fr['n']} 檔次，封存後 2 個交易日內買進 {fr['followed']} 檔次（{_pp(fr['rate'], 0)}）——落差歸因的「使用者選擇」一步。")
    st.download_button("下載對照結果（CSV）", dr["rows"].to_csv(index=False).encode("utf-8-sig"), file_name="kosto_fill_drift.csv", mime="text/csv")
    _broker(f.getvalue(), B, res)


def _bp(x) -> str:
    return "–" if x is None or not ui.ok(x) else f"{float(x):.1f}bp"


def _proposals(lp: dict) -> None:
    props = lp.get("proposals") or []
    if props:
        st.markdown(ui.table(["編號", "級別", "內容", "建議處置", "簽核"],
                             [[ui.esc(p["id"]), p["level"], ui.esc(p["text"]), ui.esc(p["action"]),
                               ui.esc(f"{p['signed'].get('decision', '')} {p['signed'].get('date', '')}") if p.get("signed") else "待簽核" if p["level"] != "A" else "自動"]
                              for p in props], left=(2, 3)), unsafe_allow_html=True)
        todo = [p for p in props if not p.get("signed") and p["level"] != "A"]
        if todo:
            snip = "signoff:\n" + "".join(f"  - id: {p['id']}\n    date: {pd.Timestamp.now(tz='Asia/Taipei').date()}\n    decision: approve  # 或 reject\n    note: \n"
                                          for p in todo[:5])
            st.markdown("<div class='kq-muted'>簽核方式：在 GitHub 打開 config/signoff.yaml，把下面這段貼到 signoff 底下（刪掉不簽的），commit。git 會記下誰、何時簽。</div>",
                        unsafe_allow_html=True)
            st.code(snip, language="yaml")
    else:
        st.markdown("<div class='kq-muted'>目前沒有提案。</div>", unsafe_allow_html=True)
    st.markdown(ui.section("四級受控調整", "沒有任何一級會自動改正式模型；C 級一律從核准當天重新起算前瞻"), unsafe_allow_html=True)
    st.markdown(ui.table(["級別", "名稱", "觸發條件", "允許動作", "簽核", "樣本"],
                         [[k, *map(ui.esc, v)] for k, v in LP.LEVELS.items()], left=(2, 3)), unsafe_allow_html=True)
    st.caption("D 級漸進配比（正式模型：候選）＝" + " → ".join(f"{int(a * 100)}:{int(b * 100)}" for a, b in LP.D_STEPS)
               + "；每一步都要確認軌通過與簽核，並先算換倉成本回本門檻。")
    reg = lp.get("registry") or {}
    if reg:
        (st.caption if reg.get("ok") else st.error)(f"研究登錄表（config/research_registry.jsonl，只能追加）：{reg.get('n', 0)} 筆，計入變體數 N 的 {reg.get('N', 0)} 條"
                                                     + ("" if reg.get("ok") else f"；第 {reg.get('changed')} 筆被改寫"))


def _rules() -> None:
    st.markdown(ui.section("規則（docs/v3.49.1_protocol.md）", "雙速：快軌只診斷與防禦，慢軌才做確認性判斷"), unsafe_allow_html=True)
    st.markdown("""
- **正式封存**：台北 23:00 之後第一次資料已定版的每日研究＝當天正式封存；之後重跑只記稽核，不取代。隔天 06:00 後仍不完整，以「不完整」身分封存。
- **停滯**：交易日 D 的正式封存最晚在 D+1 日 07:00 前出現；颱風等臨時休市請加到 config/daily/closures.json。
- **快軌（每月）**：R2′ 總分的不重疊 IC、Q5−Q1、資料契約、覆蓋率驟降；只允許查錯、停發、提醒，不改權重。
- **慢軌（確認）**：沿用 RC11——735 個交易日、QS fixed-b、Holm、急跌段閘門、下行 β。期中檢視（α 花費）與不劣性檢定經查核後不採用：
  同一個 5pp 優勢，三次檢視的檢定力 10.0%（單次 10.2%），不劣性 2pp 只有 3.7%，都解決不了樣本不足。
- **W 系列**：第一階段初篩；通過只代表可送進確認軌，不能單獨換模。
- **實帳**：只在 App 內處理；成本提案每組 ≥ 30 筆、偏差 > 5bp 才產生，簽核後只改前瞻試算，不回改歷史回測。
""")
