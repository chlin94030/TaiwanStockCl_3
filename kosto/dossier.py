"""v3.53.0 RC18 第 10.1 節指定的可重算檔案。每一張都由程式現算，放進 report.zip 的 evidence 資料夾；沒有真實資料的欄位寫「待證」，不填示範數字。"""
from __future__ import annotations

import itertools
import json

import numpy as np
import pandas as pd

WAIT = "待證"
GATES = (("fresh", "資料最新"), ("final", "資料定版"), ("live", "沒被停用"), ("proof", "前瞻證據"), ("auth", "帳戶授權"), ("books", "帳對得平"))


def _case(state: tuple[str, ...]) -> tuple[dict, dict | None, dict]:
    """六關各自「通過、否決、未知」→ gate() 的輸入。未知＝那份資料根本沒有，不是空字串。"""
    s = dict(zip([k for k, _ in GATES], state))
    ev = {"cap": 0.05, "n": 12, "need": 12, "used": 12, "why": ""} if s["proof"] == "通過" else {"cap": 0.0, "n": 12, "need": 12, "used": 12, "why": "保守下緣沒有大於 0"} if s["proof"] == "否決" else {}
    kill = {"state": "正常"} if s["live"] == "通過" else {"state": "停用"} if s["live"] == "否決" else None
    acc = {"authorised": 0.05, "stress_room": 0.05, "tradable": 0.05} if s["auth"] == "通過" else None if s["auth"] == "否決" else {"authorised": 0.05, "stress_room": None, "tradable": None}
    ctx = {"stale": {"通過": False, "否決": True, "未知": None}[s["fresh"]], "final": {"通過": True, "否決": False, "未知": None}[s["final"]], "account": acc, "today": "2027-01-04",
           "fills": {"n": 5, "reconciled": True} if s["books"] == "通過" else {"n": 5, "reconciled": False} if s["books"] == "否決" else {"n": 5}, "dirty": []}
    return ev, kill, ctx


def gate_matrix(h: str = "mid") -> pd.DataFrame:
    """3 的 6 次方＝729 種狀態，逐一跑正式的 gate()；只有六關都通過那一列可以大於 0。"""
    from .capgate import gate
    rows = []
    for st in itertools.product(("通過", "否決", "未知"), repeat=6):
        ev, kill, ctx = _case(st)
        g = gate(h, {**{"n": 0, "need": 12, "used": 0}, **ev}, kill, ctx)
        rows.append({**{zh: s for (_, zh), s in zip(GATES, st)}, "可新增": g["addable"], "先卡在": g["stop"] or "無", "理由": "；".join(g["blockers"]) or "無", "符合規則": (g["addable"] > 0) == all(s == "通過" for s in st)})
    return pd.DataFrame(rows)


def decision_log(res: dict, gates: dict, now=None) -> str:
    """這一次研究對三個期間的放行決定，一行一筆 JSON：每一關的結果、理由、上限、名單指紋。沒有帳戶資料時一律當沒有授權。"""
    a = res.get("auto") or {}
    last = {e.get("h"): e for e in a.get("picks_log") or []}
    at = (pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="Asia/Taipei")).isoformat(timespec="seconds")
    return "\n".join(json.dumps({"at": at, "h": h, "list_date": (last.get(h) or {}).get("date"), "list_hash": str((last.get(h) or {}).get("hash") or ""), "steps": [{k: s[k] for k in ("k", "zh", "ok", "why")} for s in g["steps"]],
                                 "evidence": g["evidence"], "ceiling": g["ceiling"], "addable": g["addable"], "blockers": g["blockers"], "new_orders": 0 if not g["addable"] else None}, ensure_ascii=False) for h, g in gates.items())


def orders(B, log: list[dict]) -> pd.DataFrame:
    """紙上委託：每一席一列。這個 App 不接券商、不送單；「結果」是用公開行情推的，不是成交回報。"""
    from .seatbook import windows
    w = windows(B, log)
    if not len(w):
        return w
    st = {"未成交": "沒買到（開盤到收盤都鎖漲停或沒有成交），現金留著，不換成下一名", "缺行情": "資料包沒有這檔的行情，不知道", "等待賣出": "到期那天賣不掉，順延", "可評價": "照規則賣出"}
    return pd.DataFrame({"名單日": w["名單日"], "期間": w["期間"], "名次": w["名次"], "代號": w["代號"], "方向": "買進後到期賣出", "資金比重": w["資金比重"], "委託方式": "次一交易日開盤市價（紙上）", "預定買進": w["進場"], "預定賣出": w["原訂出場"], "實際賣出": w["真正出場"],
                         "延後天數": w["延後天數"], "狀態": w["狀態"], "說明": w["狀態"].map(st).fillna("還沒到期"), "真實成交": WAIT})


def pools_of(res: dict) -> dict:
    return {h: ((x.get("chosen_pool") or {}).get("rule"), int((x.get("chosen_pool") or {}).get("size") or 0)) for h, x in (res.get("horizons") or {}).items() if (x.get("chosen_pool") or {}).get("rule")}


def seat_ledger(B, log: list[dict], res: dict) -> pd.DataFrame:
    """每一席五塊相加＝這一席扣成本後和 0050 的差；最後一欄是差額，應該小於 1e-9。"""
    from .lagwhy import PARTS, seats
    d = seats(B, log, pools_of(res))
    w = __import__("kosto.seatbook", fromlist=["windows"]).windows(B, log)
    if not len(d):
        return d
    w = w.rename(columns={"名單日": "date", "期間": "h", "代號": "ticker"})[["date", "h", "ticker", "狀態", "進場", "原訂出場", "真正出場", "個股毛報酬", "同窗0050", "同窗費後差"]]
    d = d.merge(w, on=["date", "h", "ticker"], how="left")
    d["五塊合計"] = d[list(PARTS)].sum(axis=1)
    from .seatbook import COST_ETF, COST_STOCK
    miss = d["狀態"] == "未成交"
    d["個股成本"], d["0050成本"] = np.where(miss, 0.0, COST_STOCK), COST_ETF                              # RC23A-13：「成本」那一欄是 0050 成本減個股成本；兩邊分開列，未成交的席位才不會看起來像賺到成本
    d["直接算"] = np.where(miss, 0.0, d["個股毛報酬"].fillna(0) - COST_STOCK) - (d["同窗0050"] - COST_ETF)
    d["對帳差"] = d["五塊合計"] - d["直接算"]
    return d


def gate_power() -> pd.DataFrame:
    """放行規則的誤放率：單次、同一期間全部檢查點、三個期間合計、換版本重來。單次與檢查點是模擬（固定種子、R 次），合計用 1−Π(1−p)，假設期間互相獨立；最壞情況用相加。"""
    from .capgate import NEED, ZH, size_table
    t = size_table()
    rows = []
    for phi in (0.0, 0.3):
        ps = {}
        for r in t.get("rows") or []:
            if r["自相關"] == phi and r["尾巴"] == "常態" and r["缺日"] == 0:
                p, one, n = r["新規則：全部檢查點誤放"], r["新規則：一次誤放"], int(t["R"])
                se = lambda q: 1.96 * (q * (1 - q) / n) ** .5                                               # noqa: E731
                ps[r["期間"]] = p
                rows.append({"範圍": ZH[r["期間"]], "自相關": phi, "檢查次數": r["檢查點"], "每次份數": NEED[r["期間"]], "單次誤放": one, "單次95%下": one - se(one), "單次95%上": one + se(one), "全部檢查點誤放": p, "全部95%下": p - se(p), "全部95%上": p + se(p), "模擬次數": n, "算法": "模擬"})
        q = 1 - float(np.prod([1 - v for v in ps.values()]))
        rows.append({"範圍": "三個期間至少一個誤放", "自相關": phi, "全部檢查點誤放": q, "全部95%上": min(1.0, sum(ps.values())), "算法": "期間獨立時相乘；上緣用相加（不假設獨立）"})
        for k in (2, 3):
            rows.append({"範圍": f"中線換 {k} 個版本、每版從零累積", "自相關": phi, "全部檢查點誤放": 1 - (1 - ps["mid"]) ** k, "全部95%上": min(1.0, k * ps["mid"]), "算法": "版本獨立時相乘；上緣用相加"})
    return pd.DataFrame(rows)


def protocol() -> dict:
    """放行與換模規則，和誤放率一起存。改任何一個數字都是新規則，不追溯。"""
    from . import capgate as G
    from . import shadow
    t = G.size_table()
    return {"rule": "capgate", "schema": 1, "forward_unit": "不重疊、已結清、封存時間能證明早於可成交截止的名單", "statistic": "平均費後超額 ÷（標準差／√n），雙邊都扣成本", "critical_t": t.get("crit"), "strict": "下緣必須大於 0；等於 0 不過",
            "first_look": G.NEED, "max_looks": t.get("looks"), "phi_max": {"value": G.PHI_MAX, "rule": "估計值等於上限可以過，大於就只觀察；估不出來當作不過"}, "cap_after_pass": G.PILOT, "ladder_after_expand": list(G.LADDER), "between": "5% 與 10% 之間沒有定義：核准寫 7% 一律只算 5%",
            "account_max": G.ACCOUNT_MAX, "family": {k: G.family_table().get(k) for k in ("family_alpha", "per_horizon", "crit", "worst_sum")}, "false_release": {"R": t.get("R"), "note": "gate_power.csv；5% 是每個期間各自的目標，三個期間合計最壞約 11%，所以沒過合計門檻以前合計最多 5% 部位"}, "shadow_need": shadow.NEED, "version_change": "重大改版換新代號，前瞻從零累積；停用的線不能用舊代號回來"}


def shadow_registry(res: dict, registry: list) -> pd.DataFrame:
    """全部影子線一張表：不挑最好的。鍵是「代號｜期間｜規格指紋｜比較起點」，規格或起點不同就是不同的試驗。"""
    from .gatekeeper import review
    g = {}
    for x in review(registry):
        if x["state"] != "note":
            g.setdefault(x["id"], x)
    ln = {(r["key"], r["h"]): r for r in (res.get("lines") or {}).get("rows") or []}
    rows = []
    for r in (res.get("watch") or {}).get("rows") or []:
        q, s = g.get(r["key"]) or {}, ln.get((r["key"], r["h"])) or {}
        rows.append({"鍵": f"{r['key']}｜{r['h']}｜{str(q.get('fp') or '')[:12]}｜{r.get('first') or '還沒開始'}", "代號": r["key"], "期間": r["h"], "名稱": r["name"], "母池": r.get("pool"), "日數": r["days"], "起": r["first"], "迄": r["last"], "這條線費後": r["ret_var"], "同日現行模型": r["ret_base"],
                     "同期0050": r["ret_0050"], "比現行模型": r["d_ret"], "比0050": None if r["ret_var"] is None or r["ret_0050"] is None else r["ret_var"] - r["ret_0050"], "回撤差": r["d_mdd"], "狀態": r["status_zh"], "可證明的名單": s.get("proven", 0), "可比名單": s.get("comparable", 0), "登錄狀態": q.get("state", "登錄表沒有"), "可升級": bool(q.get("promotable")), "原因": q.get("why", "")})
    return pd.DataFrame(rows)


def factor_evidence(res: dict) -> pd.DataFrame:
    """每個因子 × 每個期間：開發期、留出期、方向一致、是否正式、係數、所屬面向。這是單因子排名相關，不是加進模型後的增量，也不是前瞻。"""
    from . import facets
    fin = {h: ((x.get("latest") or {}).get("weights") or {}) for h, x in (res.get("horizons") or {}).items()}
    of = {f: k for k, fs in facets.BLOCKS.items() for f in fs} if isinstance(getattr(facets, "BLOCKS", None), dict) else {}
    rows = []
    for h, x in (res.get("horizons") or {}).items():
        t = x.get("factor_table")
        for r in t.to_dict("records") if t is not None and hasattr(t, "to_dict") else []:
            d, o = r.get("ic_dev"), r.get("ic_holdout")
            ok = d == d and o == o and d is not None and o is not None
            rows.append({"期間": h, "因子": r["factor"], "中文": r.get("中文"), "族": r.get("family"), "面向": of.get(r["factor"], ""), "先驗方向": r.get("prior_dir"), "覆蓋率": r.get("coverage"), "開發期IC": d, "開發期t": r.get("t_dev"), "留出期IC": o, "全期IC": r.get("ic_all"), "全期t": r.get("t_all"),
                         "兩段同方向": bool(np.sign(d) == np.sign(o)) if ok else None, "正式係數": float(fin[h].get(r["factor"], 0.0)), "前瞻": WAIT, "用途": "正式" if abs(fin[h].get(r["factor"], 0.0)) > 0 else "研究"})
    return pd.DataFrame(rows)


LINEAGE = {"price": ("每日收盤行情", "當天 14:30 後", "收盤後就能用；進場在下一個開盤", "還原價用除權息事件重算，事件日以後才生效", "成立"),
           "institutional": ("三大法人買賣超", "當天 15:00～16:30", "當天收盤名單可用", "官方很少修訂；我們只存第一次收到的", "成立"),
           "margin": ("融資融券餘額、集保", "當天約 21:00", "23:00 以後的定版名單才用；較早的預覽用前一天", "同上", "成立"),
           "valuation": ("本益比、淨值比、殖利率", "當天約 17:00 後", "當天收盤名單可用；財報沒更新時分母不變，所以有值不代表是新的", "證交所用已公告財報", "成立"),
           "revenue": ("月營收", "每月 10 日前", "法定期限當天以後才用；延長月份與保險業另計", "歷史是現在下載的修訂後數字，沒有首版", "歷史首版缺"),
           "world": ("國際指數與產業鏈分類", "美股收盤後；分類是人工表", "台股盤前", "產業鏈分類用今天的表回算，有前視；不得進正式名單", "有前視")}


def pit_lineage(B=None) -> pd.DataFrame:
    """每個因子一列：來源、什麼時候公布、名單什麼時候才准用、修訂怎麼處理、歷史能不能照當時重播。"""
    from .catalog import LOOKAHEAD
    from .factors import REGISTRY
    from .frontpage import source_of_factor
    rows = []
    asof = (getattr(B, "meta", None) or {}).get("dataset_last") or {}
    for f, m in REGISTRY.items():
        s = source_of_factor(f)
        src, pub, use, rev, ok = LINEAGE[s]
        look = f in LOOKAHEAD
        rows.append({"因子": f, "中文": m.zh, "資料": src, "公布時間": pub, "可用規則": use, "修訂": rev, "時點狀態": "歷史用今天的官方產業別回算，有前視；3.49.8 起每天另存官方分類。分錯多少會影響結論，見 sector_noise.csv" if f == "f_rev_rel" else "用今天的分類回算，有前視；只能研究" if look else ok, "資料日": str(asof.get(s, "")), "首次收到": "公開來源沒有歷史收件時間，3.49.7 起逐筆記", "進正式模型": False})
    return pd.DataFrame(rows)


def files(B, res: dict, gates: dict) -> dict:
    """{檔名: 內容}；算不出來的寫錯誤，不讓整份報告失敗。"""
    from . import bridges as X
    from . import receipts as RC
    from .loop import load_registry
    from .lagwhy import heavy
    a = res.get("auto") or {}
    log = a.get("picks_log") or []

    def lineage():
        t = pit_lineage(B)
        on = {f for x in (res.get("horizons") or {}).values() for f, c in ((x.get("latest") or {}).get("weights") or {}).items() if abs(c) > 0}
        return t.assign(進正式模型=t["因子"].isin(on))

    def seal_json():
        m = RC.manifest(a.get("seals"), res.get("receipts"))
        return {**RC.tally(m), "chain_rows": len(a.get("seals") or []), "rows": m.to_dict("records")}
    out = {}
    for nm, fn in {"seal_manifest.csv": lambda: RC.manifest(a.get("seals"), res.get("receipts")), "seal_audit.json": seal_json, "pit_lineage.csv": lineage, "orders.csv": lambda: orders(B, log), "benchmark_split.csv": lambda: heavy(B, log, pools_of(res)), "seat_ledger.csv": lambda: seat_ledger(B, log, res),
                   "nav_bridge.csv": lambda: X.nav_bridge(B, log), "calendar.csv": lambda: X.calendar(B, a, res), "unfilled.csv": lambda: X.unfilled(B, log), "gate_matrix.csv": gate_matrix, "decision_log.jsonl": lambda: decision_log(res, gates),
                   "factor_evidence.csv": lambda: factor_evidence(res), "shadow_registry.csv": lambda: shadow_registry(res, load_registry()), "gate_power.csv": gate_power, "protocol.json": protocol}.items():
        try:
            out[nm] = fn()
        except Exception as e:  # noqa: BLE001
            out[nm] = pd.DataFrame([{"錯誤": f"{type(e).__name__}：{e}"}])
    return out
