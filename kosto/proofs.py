"""可以由第三方重算的帳（v3.51.0，RC17 工單 01～05、10）。每日研究把這些表放進 report.zip 的 evidence 資料夾；裡面只有公開名單與研究數字，沒有任何個人資料。

  seal_audit.csv          每一份封存什麼時候寫下、什麼時候可以成交、差幾分鐘、算不算證據
  seat_windows.csv        每一席的進場、原訂出場、真正出場、什麼時候知道結果、同一段時間的 0050
  cash_reconcile.csv      每份名單從 1 元開始，買了多少、成本多少、留多少現金；期末要等於費後報酬
  cap_matrix.csv          三個期間的證據上限、同意的試行、此刻可新增、卡在哪一關
  formal_counts.csv       名單份數對帳：每日、封存、能證明早於開盤、已結清、不重疊、可當放行依據
  start_shift.csv         不重疊序列換起點、每次拿掉一份的敏感度（只當敏感度，不能拿來挑）
  basis_contract.json     每一個績效欄位扣了誰的成本、和誰比
  gate_log.jsonl          每一條登錄的線能不能算、能不能升級、為什麼、權重指紋（kosto/gatekeeper.py）
  issue_log.csv           每個交易日應不應該發榜、實際有沒有、沒有的原因
  （3.53.0 起另有 seal_manifest、nav_bridge、gate_matrix 等 RC18 指定的檔案，見 kosto/dossier.py）
  effective_weights.csv   正式模型每一個不是 0 的係數一列：族、係數、母池裡有值的比例、缺值怎麼處理（kosto/weightbook.py）"""
from __future__ import annotations

import pandas as pd

BASIS = {
    "excess_net_net": {"left": "個股費後（每席同窗、封存權重）", "right": "同窗 0050 費後", "use": "全部勝負判斷：放行、停用、影子線、首頁成績", "where": ["forward.entry_returns", "forward.tilt_table", "shadow.compare", "verdicts.assess", "livecheck.stock_entries"]},
    "excess_net_gross": {"left": "個股費後", "right": "同窗 0050 毛報酬", "use": "舊口徑對照，不判斷輸贏（比 net_net 低約 0.371 個百分點）", "where": ["forward.entry_returns", "forward.summary"]},
    "excess": {"left": "等權毛報酬", "right": "同窗 0050 毛報酬", "use": "描述用", "where": ["forward.summary", "livecheck.list_stats"]},
    "net_w": {"left": "封存權重費後報酬", "right": None, "use": "絕對損益", "where": ["forward.entry_returns"]},
    "net_eq／net_half／net_full": {"left": "同一批股票換三種名次斜率", "right": None, "use": "情境比較，不是成績", "where": ["forward.entry_returns"]},
    "vs_b0": {"left": "影子線 excess_net_net", "right": "同一天 B0 excess_net_net", "use": "換模比較", "where": ["shadow.compare"]},
    "成本": {"個股來回": .0067100, "0050 來回": .0037100, "說明": "手續費 6 折、單邊滑價個股 0.10%／0050 0.05%、證交稅個股 0.3%／ETF 0.1%"},
    "weight_source": {"封存": "用封存當時存下的權重，可以小於 1，其餘是現金", "重建": "舊紀錄沒有存權重，照名次重建"},
}


def gates(res: dict, stale: bool | None = False) -> dict:
    """研究當下的三個期間；沒有帳戶資料，一律當沒有授權。"""
    from . import capgate as G
    from .loop import load_signoff
    v = res.get("verdicts") or {}
    ds = res.get("data_status") or {}
    sign, today = load_signoff(), str(pd.Timestamp.now(tz="Asia/Taipei").date())
    base = {"stale": stale, "final": bool(ds.get("final", ds.get("complete"))) if ds else None, "signoff": sign, "today": today}
    return {h: G.gate(h, G.row_evidence(v, h), ((v.get("rows") or {}).get(h) or {}).get("kill"), {**base, "robust": ((v.get("rows") or {}).get(h) or {}).get("robust"), "account": G.account(sign, h, today)}) for h in G.H}


def gate_log() -> str:
    """每一條登錄的線一行 JSON：狀態、能不能升級、理由、權重指紋。"""
    import json

    from .gatekeeper import review
    from .loop import load_registry
    return "\n".join(json.dumps(x, ensure_ascii=False) for x in review(load_registry()) if x["state"] != "note")


def issue_log(B, res: dict) -> pd.DataFrame:
    """v3.51.0（RC17 4.2 之六、每日順序 1）上線以來每個交易日：應發榜、有沒有名單、有沒有正式封存、沒有的原因。原因只寫看得到的證據，查不到就寫查不到，不回補。"""
    from .loop import trading_days
    a = res.get("auto") or {}
    log = a.get("picks_log") or []
    if not log:
        return pd.DataFrame(columns=["交易日", "應發榜", "名單份數", "正式封存", "狀態", "原因"])
    first, last = min(str(e["date"]) for e in log), str(pd.DatetimeIndex(B.days)[-1].date())
    have = {str(pd.Timestamp(d).date()) for d in B.days}
    ev = {str(x.get("at", ""))[:10]: f"換股日倒退（那次的名單日 {x.get('run_signal_date')}），沒有寫入" for x in a.get("signal_events") or []}
    rows = []
    for d in trading_days(first, last):
        d = str(d)[:10]
        g = [e for e in log if str(e["date"]) == d]
        s = sum(bool(e.get("sealed")) for e in g)
        if g and s:
            st, why = "已封存", ""
        elif g:
            st, why = "只有預覽", next((str(e["late"]) for e in g if e.get("late")), "資料沒定版，或 23:00 以後沒有再跑")
        elif d in ev:
            st, why = "沒有名單", ev[d]
        else:
            st, why = "沒有名單", "資料包有這一天的收盤，但沒有名單紀錄；可能是當天沒跑或失敗，GitHub Actions 的紀錄才查得到" if d in have else "資料包沒有這一天的收盤"
        rows.append({"交易日": d, "應發榜": True, "名單份數": len(g), "正式封存": s, "空手": sum(e.get("state") == "空手" for e in g), "狀態": st, "原因": why})
    return pd.DataFrame(rows)


def build(B, res: dict) -> dict:
    """{檔名: DataFrame、dict 或文字}。哪一張算不出來就寫明原因，不讓整份報告失敗。"""
    from . import capgate as G
    from . import forward as F
    from . import seatbook as S
    from . import sealtime as T
    from . import weightbook
    a = res.get("auto") or {}
    log = a.get("picks_log") or []

    def shifts():
        r = []
        for h, x in F.seat_sensitivity(B, [e for e in log if not e.get("late")]).items():
            r += [{"期間": h, "起點": q["start"], "不重疊份數": q["n"], "平均費後超額": q["mean"], "換起點會變號": x["flip"], "拿掉一份最低": x["drop_lo"], "拿掉一份最高": x["drop_hi"]} for q in x["shifts"]]
        return pd.DataFrame(r)
    out = {}
    for nm, fn in {"seal_audit.csv": lambda: T.audit(a), "seat_windows.csv": lambda: S.windows(B, log), "cash_reconcile.csv": lambda: S.reconcile(B, log), "cap_matrix.csv": lambda: pd.DataFrame(G.matrix(gates(res))),
                   "formal_counts.csv": lambda: F.formal_counts(B, log, chain=a.get("seals")), "start_shift.csv": shifts, "basis_contract.json": lambda: BASIS, "gate_log.jsonl": gate_log, "issue_log.csv": lambda: issue_log(B, res), "effective_weights.csv": lambda: weightbook.book(B, res)}.items():
        try:
            out[nm] = fn()
        except Exception as e:  # noqa: BLE001
            out[nm] = pd.DataFrame([{"錯誤": f"{type(e).__name__}：{e}"}])
    from . import dossier                                                    # v3.53.0 RC18 指定的檔案
    out |= dossier.files(B, res, gates(res))
    return out
