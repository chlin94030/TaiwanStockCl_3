"""因模型新增部位的唯一答案（v3.51.0，RC17 P0-C）。首頁、個股、配置、開盤報、離線版、匯出都只讀 gate()。

以前「上限」有三種答案：文件寫「滿 12 份而且費後區間下緣大於 0」，畫面寫「滿 12 份而且贏 0050」，程式用後驗機率 80% 就給 10%；
同一次執行還會同時輸出「人工檢視、停止加碼」和 10%。現在拆成三個互不混用的數字：

  證據上限     只看正式前瞻（封存時間能證明早於開盤、每席結清、不重疊、兩邊都扣成本）。到了檢查點、平均值減掉「校準過的門檻 × 標準誤」
              還大於 0，才到 5%。不會自動再往上跳
  同意的試行   使用者自己在 config/signoff.yaml 簽核的小額試行（kind: cost_pilot），只為了收集真實成交成本，和模型有沒有用無關
  此刻可新增   上面兩者取大，再和授權額、壓力後餘裕、可成交量取最小；只要有任何一項擋住就是 0。預設沒有授權＝0

10% 以上要另一筆核准（kind: expand，寫明上限與日期），而且真實成交滿 60 筆、對帳沒有差、六項壓力都過、檢查點至少兩次。
短、中、長線各自取得資格，不能靠中線解鎖其他期間；帳戶合計另外設限。

門檻從哪裡來：verification/decision_size.py。用沒有參與調整的亂數驗收，在相鄰名單自相關 0～0.3、厚尾、缺日、最多看五次檢查點的情境下，
真正沒有用的模型被誤放的機率不超過 5%。自相關估計值超過 PHI_MAX 的，校準涵蓋不到，只准觀察。"""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
H = ("short", "mid", "long")
ZH = {"short": "短線", "mid": "中線", "long": "長線"}
NEED = {"short": 52, "mid": 12, "long": 12}                          # 第一次能放行的份數；長線每 4 份檢視一次，但放行要 12 份
PILOT = 0.05                                                         # 證據上限與成本試行都只到 5%
LADDER = (0.10, 0.25, 0.40)                                          # 需要另一筆核准
PHI_MAX = 0.30                                                       # 相鄰名單的自相關（修正小樣本偏誤後）超過這個就只准觀察
ACCOUNT_MAX = 0.40                                                   # 三個期間合計
FILLS = 60
KILL = {"停用": "模型已停用", "退回基準": "觸及停用線，已退回基準", "人工檢視": "排序能力警戒，要人工檢視後才解除"}


@lru_cache(maxsize=1)
def size_table() -> dict:
    p = Path(__file__).resolve().parent / "data" / "decision_size.json"
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


@lru_cache(maxsize=1)
def family_table() -> dict:
    """v3.53.0 三個期間合計誤放 5% 以內的門檻（verification/family_size.py）；讀不到就當沒過合計門檻。"""
    try:
        return json.loads((Path(__file__).resolve().parent / "data" / "family_size.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def crit(h: str) -> float | None:
    """校準過的門檻（t 值）。讀不到校準結果就不放行，不退回沒校準的數字。"""
    v = (size_table().get("crit") or {}).get(h)
    return float(v) if v else None


def evidence(net, h: str, crit_: float | None = None, **kw) -> dict:
    """證據上限。net＝依時間排序、不重疊、已結清的費後超額（兩邊都扣成本）。只看到最近一個檢查點，之後的不提前偷看。"""
    c = kw.get("crit", crit_) or crit(h)
    x = np.asarray([v for v in (net if net is not None else []) if v is not None and v == v], float)
    need, n = NEED[h], len(x)
    out = {"cap": 0.0, "n": n, "need": need, "used": n // need * need, "crit": c, "mean": None, "low": None, "phi": None, "family": False, "why": ""}
    if n < need:
        return {**out, "why": f"{ZH[h]}不重疊的到期名單 {n}／{need} 份"}
    if c is None:
        return {**out, "why": "找不到校準過的門檻，不放行"}
    y = x[: out["used"]]
    m, s, k = float(y.mean()), float(y.std(ddof=1)), len(y)
    if not s > 0:
        return {**out, "mean": m, "why": "每份結果都一樣，無法判定"}
    d = y - m
    rho = float((d[1:] * d[:-1]).sum() / (d ** 2).sum())
    phi, low = rho + (1 + 3 * rho) / k, m - c * s / math.sqrt(k)
    out |= {"mean": m, "low": low, "phi": phi}
    if phi > PHI_MAX:
        return {**out, "why": f"相鄰名單太像（自相關約 {phi:.2f}，上限 {PHI_MAX:.2f}），校準涵蓋不到，只觀察"}
    if low <= 0:
        return {**out, "why": f"{k} 份平均 {m:+.2%}，保守下緣 {low:+.2%}，還沒大於 0"}
    c2 = (family_table().get("crit") or {}).get(h)
    fam = bool(c2) and m - max(float(c2), c) * s / math.sqrt(k) > 0
    return {**out, "cap": PILOT, "family": fam, "why": f"{k} 份平均 {m:+.2%}，保守下緣 {low:+.2%} 大於 0" + ("" if fam else "；還沒過三個期間合計的門檻，合計最多 5%")}


def signed(signoff: list | None, kind: str, h: str, today: str) -> dict | None:
    """config/signoff.yaml 裡今天有效、而且講明是這個期間（或 all）的核准；最晚的一筆。寫不完整的不算。"""
    ok = [x for x in signoff or [] if isinstance(x, dict) and x.get("kind") == kind and str(x.get("decision")) == "approve" and x.get("h") in (h, "all") and x.get("cap") is not None
          and str(x.get("date") or "9999") <= today <= str(x.get("until") or "0000")]
    return max(ok, key=lambda x: str(x["date"])) if ok else None


def account(signoff: list | None, h: str, today: str, room: float | None = None, tradable: float | None = None) -> dict | None:
    """帳戶授權：signoff.yaml 裡今天有效的 authorise、cost_pilot 或 expand 核准。一筆都沒有＝None＝沒有授權。
    壓力後餘裕、可成交量由畫面現算（使用者填了資金與可承受回撤）；沒填就看核准裡有沒有寫；都沒有＝None＝不知道，當成擋住。"""
    a = next((x for x in (signed(signoff, k, h, today) for k in ("authorise", "cost_pilot", "expand")) if x), None)
    if not a:
        return None
    pick = lambda now, key: float(now) if now is not None else float(a[key]) if a.get(key) is not None else None          # noqa: E731
    return {"authorised": float(a["cap"]), "stress_room": pick(room, "stress_room"), "tradable": pick(tradable, "tradable")}


def row_evidence(verdicts: dict | None, h: str) -> dict:
    """研究結果裡這個期間的證據上限。3.50.0 以前的結果是舊規則（後驗機率 80% 就給 10%）算的，不能沿用：份數照抄，上限當 0。"""
    v = verdicts or {}
    x = (v.get("rows") or {}).get(h) or {}
    if v.get("rule") == "capgate" and x.get("cap"):
        return x["cap"]
    return {**evidence([], h), "n": int(x.get("n") or 0), "why": "這份研究是舊規則算的，等下一次每日研究" if x else f"{ZH[h]}還沒有前瞻紀錄"}


def gate(h: str, ev: dict, kill: dict | None, ctx: dict | None = None) -> dict:
    """一個期間此刻可以新增多少。ctx：
      stale     研究資料過期（True／False／None＝不知道）        final  資料已定版（同上）
      signoff   人工核准清單                                       today  今天日期
      dirty     沒解決的帳差或污染（清單）                         fills  真實成交 {n, reconciled}
      account   {authorised, stress_room, tradable}；沒有帳戶資料＝沒有授權
      robust    六項壓力的結果"""
    c = ctx or {}
    today = str(c.get("today") or "")
    pilot, wide = signed(c.get("signoff"), "cost_pilot", h, today), signed(c.get("signoff"), "expand", h, today)
    fills, robust, state = c.get("fills") or {}, c.get("robust") or {}, (kill or {}).get("state") or ""
    top, src = float(ev.get("cap") or 0), "證據"
    if wide and top > 0:
        need = {"真實成交滿 60 筆而且對帳沒有差": int(fills.get("n") or 0) >= FILLS and bool(fills.get("reconciled")), "六項壓力都過": len(robust) >= 6 and all(robust.values()), "至少兩次檢查點": int(ev.get("used") or 0) >= 2 * NEED[h], "三個期間合計的門檻也過": bool(ev.get("family"))}
        miss = [k for k, v in need.items() if not v]
        step = max([PILOT, *(x for x in LADDER if x <= float(wide["cap"]) + 1e-12)])                                                 # v3.53.0 只認得 10%、25%、40%；寫 7% 不自己插值，算 5%
        top, src = (step, "核准擴大") if not miss else (top, f"證據（擴大還缺：{'、'.join(miss)}）")
    if pilot and top < PILOT:
        top, src = min(float(pilot["cap"]), PILOT), "同意的成本試行"
    acc = c.get("account")
    t3 = lambda x, yes, no, na: (x is True, yes if x is True else no if x is False else na)                  # noqa: E731
    fresh = t3(None if c.get("stale") is None else not c["stale"], "最新交易日", "研究資料過期", "不知道資料是不是最新")
    final = t3(c.get("final") if c.get("final") is None else bool(c["final"]), "已定版", "資料還沒定版", "不知道資料定版了沒有")
    live = (bool(state) and state not in KILL, KILL.get(state) or (state or "沒有停用線的判定"))
    proof = (top > 0, src if top > 0 else ev.get("why") or "還沒有前瞻紀錄")
    miss_ = [f"還不知道{zh}" for k, zh in (("stress_room", "壓力後餘裕"), ("tradable", "可成交量")) if (acc or {}).get(k) is None] if acc else ["沒有帳戶授權"]
    auth = (bool(acc) and not miss_, "、".join(miss_) or "已授權")
    open_ = (["帳差未解：" + "、".join(map(str, c["dirty"]))] if c.get("dirty") else []) + (["成交還沒核帳"] if int(fills.get("n") or 0) and not fills.get("reconciled") else [])
    books = (not open_, "、".join(open_) or ("核帳無差" if int(fills.get("n") or 0) else "還沒有真實成交"))
    steps = [{"k": k, "zh": zh, "ok": bool(ok), "why": why} for k, zh, (ok, why) in (("fresh", "資料最新", fresh), ("final", "資料定版", final), ("live", "沒被停用", live), ("proof", "前瞻證據", proof), ("auth", "帳戶授權", auth), ("books", "帳對得平", books))]
    lim = {src: top, **({"授權額": float(acc.get("authorised") or 0), "壓力後餘裕": float(acc.get("stress_room") or 0), "可成交量": float(acc.get("tradable") or 0)} if acc else {})}
    block = [x["why"] for x in steps if not x["ok"]]
    raw = max(0.0, min(lim.values()))
    return {"h": h, "evidence": float(ev.get("cap") or 0), "consent": min(float(pilot["cap"]), PILOT) if pilot else 0.0, "ceiling": top, "source": src if top > 0 else "沒有", "limits": lim, "binding": min(lim, key=lim.get),
            "steps": steps, "blockers": block, "addable": 0.0 if block else raw, "gap": block[0] if block else "", "stop": next((x["zh"] for x in steps if not x["ok"]), ""), "ev": ev, "kill": state}


def matrix(gates: dict) -> list[dict]:
    """cap_matrix：短中長各一列，加上帳戶合計。"""
    rows = [{"期間": ZH[h], "證據上限": g["evidence"], "同意的試行": g["consent"], "此刻可新增": g["addable"], "上限來源": g["source"], "停用線": g["kill"] or "沒有判定", "擋住的原因": "；".join(g["blockers"]) or "無", "先卡在": g["stop"] or "無",
             "不重疊名單": g["ev"]["n"], "需要": g["ev"]["need"]} for h, g in gates.items()]
    return [*rows, {"期間": "帳戶合計", "證據上限": "", "同意的試行": "", "此刻可新增": total(gates), "上限來源": f"三個期間相加；有期間還沒過合計門檻時最多 {PILOT:.0%}，都過了最多 {ACCOUNT_MAX:.0%}", "停用線": "", "擋住的原因": "", "先卡在": "", "不重疊名單": "", "需要": ""}]


def total(gates: dict) -> float:
    """三個期間合計。每個期間各自守 5% 誤放，三個一起看最壞約 11%；所以只要有一個放行的期間還沒過合計門檻，合計就停在 5%（v3.53.0，只收緊）。"""
    on = [g for g in gates.values() if g["addable"] > 0]
    lim = ACCOUNT_MAX if on and all((g.get("ev") or {}).get("family") for g in on) else PILOT
    return min(sum(g["addable"] for g in on), lim)


def snippet(h: str = "mid", today: str = "2027-01-04", until: str = "2027-06-30") -> str:
    """貼到 config/signoff.yaml 的範例；預設只有 5%，不含任何個人資料。"""
    return ("signoff:\n"
            f"  - id: pilot-{h}-{today}\n    kind: cost_pilot        # 只為了收集真實成交成本；和模型有沒有用無關\n    h: {h}                  # short／mid／long／all\n    cap: 0.05               # 占總資產，最多 5%\n"
            f"    stress_room: 0.05       # 資金配置頁算出來的壓力後餘裕\n    tradable: 0.05          # 不超過成交額限制的部位\n    date: {today}\n    until: {until}       # 到期自動失效\n    decision: approve\n")


def headline(gates: dict, h: str = "mid") -> str:
    """一行：新增上限多少、卡在哪一關。"""
    g = gates.get(h)
    if not g:
        return "新增上限 0%｜還沒有前瞻紀錄"
    return f"新增上限 {g['addable']:.0%}｜" + (f"卡在「{g['stop']}」：{g['gap']}" if g["stop"] else f"來源：{g['source']}，受限於{g['binding']}")
