"""v3.55.0「自動驗效」頁：App 沒開的時候系統在做什麼、該有的東西在不在、前瞻累積到哪裡。只讀 kosto/autopilot.py 寫好的狀態檔。"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from . import arena_view as V
from . import deck as DK
from . import keys as KY
from . import proof_view as P
from .arena_page import card, put
from .arena_view import e, pc, sg
from .autopilot import EVERY, JOB_ZH, MAX_TRY, TZ, gone, next_trading, now_tw
from .rc20_daily import LINES

NEED = {"short": 52, "mid": 12, "long": 12}
H0 = {"short": 5, "mid": 20, "long": 60}


def _t(x, f: str = "%m/%d %H:%M") -> str:
    try:
        t = pd.Timestamp(x)
        return t.tz_convert(TZ).strftime(f) if t.tzinfo else t.strftime(f)
    except (ValueError, TypeError):
        return "–"


def headline(s: dict, now: pd.Timestamp) -> tuple[str, str]:
    if not s.get("heartbeat"):
        return "還沒開始：放上 autopilot.yml 以後就會自己跑", "它不需要金鑰、不需要設定，也不需要你開著 App。第一個晚上會做歷史盲走，並開始把資料補回 2013 年。"
    age = (now - pd.Timestamp(s["heartbeat"])).total_seconds() / 3600
    bad = [c for c in s.get("checks") or [] if not c["ok"]]
    need = [v for v in (s.get("incidents") or {}).values() if v.get("told") and not v.get("closed")]
    if age > 14:
        return f"自動流程 {f'{age:.0f} 小時' if age < 48 else f'{age / 24:.0f} 天'}沒有回報", "到 GitHub 的 Actions 看「KOSTO 自動驗效」有沒有被停用；60 天沒有任何更新時 GitHub 會自動停掉排程，按 Enable 就會恢復。"
    if need:
        return f"有 {len(need)} 件事自動補不起來，要看一下", "、".join(f"{v['name']}（{v['text']}）" for v in need[:2])
    if bad:
        return f"{len(bad)} 項還沒到位，正在自動補跑", "、".join(f"{c['name']}：{c['text']}" for c in bad[:2])
    n = EVERY["replay"] - gone((s.get("gates") or {}).get("replay"), str((s.get("good") or {}).get("data") or now.date()))
    return "都在正軌上，沒有要處理的事", (f"下一次完整歷史重播在 {n} 個交易日後。" if 0 < n <= EVERY["replay"] else "今天晚上會做完整歷史重播。") + "每天的名單、到期成績、漂移檢查都會自己完成。"


def today_runs(s: dict, now: pd.Timestamp) -> list:
    out = []
    for r in (s.get("runs") or [])[-120:]:
        t = pd.Timestamp(r["begin"])
        t = t.tz_convert(TZ) if t.tzinfo else t.tz_localize(TZ)
        if (now - t).total_seconds() < 86400:
            out.append((t.hour + t.minute / 60, f"{t:%H:%M} {JOB_ZH.get(r['job'], r['job'])}", r["status"]))
    return out


def render(s: dict | None, f: dict | None, intra: dict | None, res: dict | None, now: pd.Timestamp, synthetic: bool = False) -> None:
    """s＝autopilot.json；f＝forward.json；intra＝intraday.json。"""
    s, f = s or {}, f or {}
    t, sub = headline(s, now)
    g, good, lg = s.get("gates") or {}, s.get("good") or {}, s.get("long") or {}
    done = sum(r["done"] for r in f.get("rows") or [] if r["H"] == H0.get(r["h"]))
    facts = [("最後回報", _t(s.get("heartbeat")) if s.get("heartbeat") else "–", ""), ("登錄的線", f"{len(LINES)}", ""), ("到期且可證明", f"{done} 份", ""), ("長歷史", "補完了" if lg.get("complete") else pc(float(lg.get("percent") or 0)), "")]
    h = DK.head([f"現在 {now:%m/%d %H:%M}", "在 GitHub 上跑，和 App 開不開無關"], e(t), e(sub), facts, "", None)
    dl = P.dial(now.hour + now.minute / 60, today_runs(s, now), 300, f"{now:%H:%M}", "台北時間")
    put(h.replace("</section>", f"<figure>{dl}</figure></section>"))
    put(P.legend((("a1", "盤中暫估"), ("a2", "收盤資料到齊就更新"), ("a3", "封存到隔天開盤前"), ("a4", "重播、回補、審查"), ("a5", "盤前日報"))))
    a, b, c, d = st.tabs(["現在", "前瞻成績", "漂移與審查", "紀錄與回復"])
    with a:
        now_tab(s, intra, now)
    with b:
        forward_tab(f, synthetic)
    with c:
        drift_tab(s)
    with d:
        log_tab(s, res)


SCHEDULE = [["盤中", "每 30 分鐘", "已封存名單的暫估漲跌；不進統計、不改名單"], ["收盤後", "資料一到就更新", "法人、融資券到齊後重算名單"], ["23:00 以後", "正式封存", "40 組名單、權重與真正配置一起上鎖，另外存一份讓 GitHub 記時間"], ["資料定版後", "對答案", "每份名單在 1、3、5、10、20、40、60 個交易日各結清一次"],
            ["每 5 個交易日", "完整歷史重播", "全部模型重新競爭；五個起點逐日盲走、5,000 次抽日、1,000 組隨機籃"], ["每 20 個交易日", "重新最佳化權重", "只產生提案；一次最多動 5 個百分點，超過就當成新模型重新登錄"], ["每季", "升降級審查", "六關全過才建議升級，仍要你同意；觸到紅線會自動退回登錄的模型"], ["隨時", "看門狗", f"漏了就補，一天最多 {MAX_TRY} 次；補不起來才開一張 Issue，好了自動關"]]


def start_here() -> None:
    """還沒有貼流程檔：直接在畫面上給步驟和內容，不用去找檔案。"""
    from pathlib import Path
    put(card("只差一個動作就會自己跑", "GitHub 不允許更新包改流程檔，所以要手動貼一次；只要做一次。", P.table(["步驟", "怎麼做"], [
        ["1", "打開你的 GitHub 專案 → Add file → Create new file"], ["2", "檔名輸入 <b>.github/workflows/autopilot.yml</b>"], ["3", "按下面方塊右上角的複製，整份貼上 → Commit changes"], ["4", "不用再按任何東西；想馬上開始就到 Actions → KOSTO 自動驗效 → Run workflow"]])))
    p = Path(__file__).resolve().parents[1] / "autopilot_workflow_COPY.txt"
    if p.is_file():
        with st.expander("要貼上的內容", expanded=False):
            st.code(p.read_text(encoding="utf-8"), language="yaml")


def now_tab(s: dict, intra: dict | None, now: pd.Timestamp) -> None:
    if not s.get("heartbeat"):
        start_here()
    cs = s.get("checks") or []
    left = card("該有的都在嗎", "少一樣就自動補跑；過了開盤時間才補的，只能標成回補，不會冒充事前封存。", P.checks(cs)) if cs else card("該有的都在嗎", "", "<p class='nt'>第一次回報後就會出現清單。</p>")
    put(left, card("它自己會做的事", "", P.table(["什麼時候", "做什麼", "細節"], [[e(x) for x in r] for r in SCHEDULE])), cls="ar-2")
    if (intra or {}).get("rows") and intra.get("day") == str(now.date()):
        rows = []
        from .rc20_daily import LINES
        for k, x in intra["rows"].items():
            ln, h = k.split("|")
            if x["ret"] is None:
                continue
            rows.append([f"{e('正式名單' if ln == 'B0' else LINES.get(ln, ('', '', ln))[2])}<small>{P.ZH[h]}</small>", e(x["date"][5:].replace("-", "/")), f"{sg(100 * x['ret'], 1)}%", "–" if x["b"] is None else f"{sg(100 * x['b'], 1)}%", f"{x['quoted']}／{x['of']}"])
        put(card(f"盤中暫估，{_t(intra['at'], '%H:%M')}", "沒扣成本，只是現在的位置；不進統計，也不會改名單。", P.table(["名單", "名單日", "到現在", "0050", "有報價"], rows, (1, 2, 3, 4))))


def forward_tab(f: dict, synthetic: bool) -> None:
    from .rc20_daily import LINES
    nm = {"B0": "正式名單（現行模型）", **{k: v[2] for k, v in LINES.items()}}
    rows = [{"line": r["line"], "name": nm.get(r["line"], r["line"]), "h": r["h"], "n": r["spaced"], "need": NEED[r["h"]], "hold": r["holding"], "vs": r["vs0050"]} for r in f.get("rows") or [] if r["H"] == H0.get(r["h"]) and (r["line"] in nm)]
    if synthetic:
        put(V.warn(True))
    if not rows:
        put(card("還沒有到期的名單", "", "<p class='nt' style='font-size:14px!important'>第一份正式封存之後，短線最快 5 個交易日就有第一份答案。只有「能證明早於開盤」的封存才算數；示範資料不會出現在這裡。</p>"))
        return
    put(card("累積到幾份，才可以下判斷", "只算彼此不重疊、而且能證明早於開盤的名單：短線 52 份、中線與長線各 12 份。右邊的數字是目前平均比 0050 多或少；份數不夠以前只當參考。", P.progress(rows)))
    k = st.selectbox("看一條線在每個持有天數的成績", list(dict.fromkeys(r["line"] for r in rows)), format_func=lambda x: nm.get(x, x), key="ka_line")
    out = []
    for h in ("short", "mid", "long"):
        for r in f["rows"]:
            if r["line"] == k and r["h"] == h:
                out.append([f"{P.ZH[h][:2]}，抱 {r['H']} 日", f"{r['done']}<small>不重疊 {r['spaced']}</small>", str(r["holding"]), "–" if r["ret"] is None else f"{sg(100 * r['ret'], 2)}%", "–" if r["vs0050"] is None else f"<span class='{'p' if r['vs0050'] > 0 else 'n'} b'>{sg(100 * r['vs0050'], 2)}%</span>", "–" if r["win"] is None else pc(r["win"]), "–" if r["beat"] is None else pc(r["beat"])])
    if out:
        put(card(nm.get(k, k), "", P.table(["持有天數", "已結清", "還沒到期", "平均報酬", "比 0050", "個股上漲", "個股贏 0050"], out, tuple(range(1, 7)))))
    ac = [(x, v) for x, v in (f.get("accounts") or {}).items() if x.split("|")[0] in nm]
    if ac:
        put(card("前瞻組合帳", "用封存時就寫好的股票、0050 與現金比例，走和歷史重播同一本逐單帳。", P.table(["線", "從", "報酬", "0050", "最大回撤", "沒有合格封存的換股日"], [[f"{e(nm[x.split('|')[0]])}<small>{P.ZH[x.split('|')[1]]}</small>", e(v["from"]), f"{sg(100 * v['ret'], 1)}%", f"{sg(100 * v['ret_0050'], 1)}%", pc(-v["mdd"]), str(len(v["unsealed_days"]))] for x, v in ac], (2, 3, 4, 5))))


LV = {0: "正常", 1: "留意", 2: "警告", 3: "要處理"}


def _first(head: list, rows: list, num: tuple, n: int = 6) -> str:
    """最要緊的 n 列先看，其他收成一行（v3.57.0）。"""
    return P.table(head, rows[:n], num) + (KY.fold(P.table(head, rows[n:], num), f"其他 {len(rows) - n} 列") if len(rows) > n else "")


def drift_tab(s: dict) -> None:
    d = s.get("drift") or {}
    if d.get("rows"):
        rows = sorted(d["rows"], key=lambda r: (-r["level"], -abs(r["weight"])))[:18]
        put(card(f"模型漂移：{LV[d.get('level', 0)]}", d.get("text") or "", _first(["因子", "權重", "覆蓋率", "最近 13 期 IC", "以前", "差幾個標準差", "狀態"], [[f"{e(r.get('name') or r['factor'])}<small>{P.ZH[r['h']][:2]}・{e(r['factor'])}</small>", pc(abs(r["weight"]), 1), pc(r["coverage"]), "–" if r["ic_now"] is None else sg(r["ic_now"], 3), "–" if r["ic_past"] is None else sg(r["ic_past"], 3), "–" if r["z"] is None else sg(r["z"], 1), LV[r["level"]]] for r in rows], (1, 2, 3, 4, 5))
                 + "<p class='nt'>只看權重最大的因子。資料突然少一截、或預測力比自己的歷史差很多，就會亮起來；重疊的標籤已經折算，不會把同一件事算很多次。</p>"))
    else:
        put(card("模型漂移", "", "<p class='nt'>每日結算後會算：資料覆蓋率、最近的預測力、名單換手。</p>"))
    rv = (s.get("reviews") or [])[-1:]
    if rv:
        r = rv[0]
        rows = [[f"{e(x['name'])}<small>{P.ZH[x['h']]}</small>", f"{x['passed']}／{x['of']}", e("、".join(t["name"] for t in x["tests"] if not t["ok"]) or "全部通過"), e(x["action"])] for x in sorted(r["rows"], key=lambda q: -q["passed"])]
        put(card(f"{r['quarter']} 升降級審查", f"建議升級：{'、'.join(r['promote']) or '沒有'}；停止新封存：{'、'.join(r['stop']) or '沒有'}。建議不等於替換，要你同意才會換。", _first(["線", "過幾關", "還差什麼", "建議"], rows, (1,))))
    else:
        put(card("每季升降級審查", "", "<p class='nt'>第一次結算以後的第一個安靜時段會做第一次；之後每季第一個交易日後做一次。六關：歷史盲走、長歷史滾動、前瞻份數、前瞻贏 0050、下檔不比現行差、規格沒改過。</p>"))


def log_tab(s: dict, res: dict | None) -> None:
    from . import duty as DY
    t = DY.table(s, now_tw())
    mn = [v for _, v in t["minutes"] if v]
    put(card("該做的事有沒有準時", "每個交易日一格，最近 20 天" + (f"；自動驗效平均一天用 {sum(mn) / len(mn):.0f} 分鐘" if mn else ""), DY.html(t)))
    good, bad = s.get("good") or {}, s.get("bad") or {}
    rb = s.get("rollbacks") or []
    body = big_ = ""
    if good:
        big_ = f"<p class='nt' style='font-size:14px!important'>最後一份好的結果：資料到 <b>{e(good.get('data'))}</b>，{_t(good.get('at'))} 確認。" + (f"目前這一份有問題（{e('；'.join(bad.get('why') or []))}），會自動退回。" if bad else "目前就是這一份。") + "</p>"
    if rb:
        body = P.table(["時間", "退回到", "原因"], [[_t(x["at"]), e((x.get("to") or {}).get("data") or "–"), e(x["why"])] for x in rb[::-1][:6]])
    ct = s.get("control") or {}
    put(card("版本與回復", "名單變空、日期倒退或封存鏈變短，就整組換回上一份好的；前瞻紀錄另外備份，不受影響。", (big_ or "<p class='nt'>第一次結算後開始保留。</p>") + body + (f"<p class='nt'>自動降級中：{e(ct.get('why') or '')}</p>" if ct.get("hold_champions") else "")),
        card("最近做了什麼", "同一份輸入重跑會記成第二次，不會重複入帳。", P.runs(s.get("runs"), {**JOB_ZH, "rollback": "回復"}) or "<p class='nt'>還沒有紀錄。</p>"), cls="ar-2")
    inc = [v for v in (s.get("incidents") or {}).values()]
    if inc:
        put(card("曾經補過的事", "", P.table(["項目", "內容", "開始", "結束"], [[e(v["name"]), e(v["text"]), _t(v["opened"]), _t(v["closed"]) if v.get("closed") else "還沒"] for v in inc[::-1][:12]])))


def tile(s: dict | None, now: pd.Timestamp) -> str:
    """首頁的小卡：鐘面＋一句話。"""
    s = s or {}
    t, _ = headline(s, now)
    cs = s.get("checks") or []
    k = f"{sum(c['ok'] for c in cs)}／{len(cs)} 項到位" if cs else "等第一次回報"
    return f"<div class='pv-ap'>{P.dial(now.hour + now.minute / 60, today_runs(s, now), 300, f'{now:%H:%M}', mini=True)}<div><b>{e(t.split('：')[0])}</b><span>{e(k)}</span><span>下一個交易日 {next_trading(str(now.date()))[5:].replace('-', '/')}</span></div></div>"
