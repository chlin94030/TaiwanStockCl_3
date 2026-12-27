"""v3.35 模型驗證現況：一張卡回答「驗證還有在持續嗎？最近的結果如何？」（docs/v3.35_notes.md）。

三件事分開看：
1. 每日研究有沒有在跑：研究資料最後一天 vs 現在應該到哪一天（落後幾個交易日）。
2. 前瞻紀錄（上線後真的公布過的名單，照隔日開盤買進計算，不經回測挑選）：筆數、已到期、平均超額、勝過 0050 的比例。
3. 最近的研究結果（每天用全部資料重算的回測）：中線模型與 0050 近 1 個月／3 個月／1 年；2021 起樣本外年化。
燈號：紅＝研究停了（落後 ≥ 3 個交易日）；黃＝落後 1～2 天，或前瞻紀錄目前輸 0050；綠＝研究正常、前瞻紀錄不輸 0050。
前瞻紀錄滿 120 個交易日（約 6 個月）之前，只說「目前領先／落後」，不下結論。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NEED = 120


def _f(x):
    try:
        x = float(x)
        return x if np.isfinite(x) else np.nan
    except (TypeError, ValueError):
        return np.nan


def status(last_date, expected, fwd: pd.DataFrame | None = None, wins: dict | None = None, phase: dict | None = None,
           live_since: str | None = None, fwd_days: int | None = None, signal_date=None) -> dict:
    """回傳 {lamp, title, lines[], research{}, forward{}, recent{}}。wins＝{"中線模型": {...}, "0050": {...}}（checkup.window_stats）。"""
    last, exp = pd.Timestamp(last_date), pd.Timestamp(expected)
    try:                                                     # v3.49.2：用台股交易日曆（含國定假日）算落後天數
        from .loop import trading_days
        behind = len(trading_days(str((last + pd.Timedelta(days=1)).date()), str(exp.date()))) if last < exp else 0
    except Exception:  # noqa: BLE001
        behind = len(pd.bdate_range(last + pd.Timedelta(days=1), exp)) if last < exp else 0
    res = {"last": f"{last:%Y-%m-%d}", "expected": f"{exp:%Y-%m-%d}", "behind": behind,
           "state": "ok" if behind == 0 else "late" if behind <= 2 else "stopped"}
    fw = {"n": 0}
    if fwd is not None and len(fwd) and "mid" in fwd.index:
        r = fwd.loc["mid"]
        fw = {"n": int(r.get("筆數", 0)), "matured": int(r.get("已到期", 0)), "ret": _f(r.get("平均報酬")), "bench": _f(r.get("0050同期")),
              "excess": _f(r.get("平均超額")), "win": _f(r.get("勝過0050比例")), "since": live_since or "",
              "m_excess": _f(r.get("已到期平均超額")), "m_win": _f(r.get("已到期勝率")), "o_excess": _f(r.get("持有中平均超額")),
              "ind_n": int(r.get("不重疊已到期份數") or 0) if pd.notna(r.get("不重疊已到期份數", np.nan)) else None,
              "ind_excess": _f(r.get("不重疊平均超額", np.nan)), "comparable": int(_f(r.get("完整可比")) if np.isfinite(_f(r.get("完整可比"))) else 0),
              "net": _f(r.get("到期費後超額（名次權重）")), "both": _f(r.get("到期費後超額（兩邊都扣成本）", np.nan)), "why_out": r.get("排除原因") if isinstance(r.get("排除原因"), str) else ""}
    fw["days"] = fwd_days
    rc = {}
    if wins:
        m, b = wins.get("中線模型") or {}, wins.get("0050") or {}
        for k in ("1m", "3m", "1y"):
            if k in m and k in b:
                rc[k] = {"model": _f(m[k]["ret"]), "bench": _f(b[k]["ret"])}
    if phase:
        rc["oos"] = {"model": _f(phase.get("樣本外年化_平均")), "bench": _f(phase.get("0050樣本外"))}
    lines = []
    sg = pd.Timestamp(signal_date) if signal_date is not None else None
    res["signal"] = f"{sg:%Y-%m-%d}" if sg is not None else res["last"]
    if res["state"] == "ok":
        lines.append(f"✓ 每日研究正常：資料到 {res['last']}（已是最新）"
                     + (f"；名單是 {sg:%m/%d} 換股日算的（每 5 個交易日換一次）" if sg is not None and sg < last else ""))
    elif res["state"] == "late":
        lines.append(f"每日研究落後 {behind} 個交易日：資料到 {res['last']}，應到 {res['expected']}")
    else:
        lines.append(f"每日研究停了：資料停在 {res['last']}（落後 {behind} 個交易日）→ 驗證也跟著停，請看「系統狀態」或按「立即更新」")
    if fw.get("n"):
        prog = f"（累積 {fw['days']} 個交易日，滿 {NEED} 天才下結論）" if fw.get("days") is not None and fw["days"] < NEED else ""
        me, oe = fw.get("m_excess", np.nan), fw.get("o_excess", np.nan)
        if np.isfinite(me if me is not None else np.nan):          # v3.42 已到期與持有中分開，不混在一起算
            both = fw.get("both", np.nan)
            x = both if np.isfinite(both) else me                     # v3.49.9：判斷輸贏一律用扣成本後的正式權重；扣成本前的等權只當參考列在後面
            lines.append(f"{'' if x > 0 else ''} 前瞻紀錄（中線，{fw.get('since') or '上線'}起、真的公布過的名單）：已到期 {fw['matured']} 份"
                         + (f"（{fw['comparable']} 份可比）" if fw["comparable"] < fw["matured"] else "")
                         + (f"，兩邊都扣成本平均比 0050 {both:+.1%}（扣成本前、等權平均超額 {me:+.1%}，勝過 0050 {fw['m_win']:.0%}）" if np.isfinite(both) else f"平均超額 {me:+.1%}、勝過 0050 {fw['m_win']:.0%}")
                         + (f"；持有中 {fw['n'] - fw['matured']} 份（市價、扣成本前）{oe:+.1%}" if np.isfinite(oe if oe is not None else np.nan) else "")
                         + prog)
            if fw.get("ind_n") is not None:                         # v3.49.1 同儕審查 R-09：每天一份、持有 20 天 → 名單互相重疊
                ie = fw.get("ind_excess")
                lines.append(f"　其中持有期互不重疊的獨立批次只有 {fw['ind_n']} 份" + (f"（平均超額 {ie:+.1%}）" if ie is not None and np.isfinite(ie) else "")
                             + "：已到期份數多半是重疊的同一段行情，不是獨立證據")
        elif fw["matured"] and fw.get("why_out"):
            lines.append(f"前瞻紀錄：已到期 {fw['matured']} 份，但都不能拿來比較（{fw['why_out']}）")
        elif np.isfinite(fw.get("excess", np.nan)):
            lead = fw["excess"] > 0
            lines.append(f"{'' if lead else ''} 前瞻紀錄（中線，{fw.get('since') or '上線'}起）：{fw['n']} 份都還在持有中，以市價計平均超額 "
                         f"{fw['excess']:+.1%}{prog}")
        else:
            lines.append(f"前瞻紀錄累積中：{fw['n']} 份名單（還沒有到期的）")
    else:
        lines.append("前瞻紀錄剛開始累積（約 3 個月後有參考價值）")
    if rc:
        parts = [f"{zh} 模型 {rc[k]['model']:+.1%}／0050 {rc[k]['bench']:+.1%}" for k, zh in (("1m", "近 1 月"), ("3m", "近 3 月"), ("1y", "近 1 年"))
                 if k in rc and np.isfinite(rc[k]["model"]) and np.isfinite(rc[k]["bench"])]
        if parts:
            lines.append("最近的研究結果（中線）：" + "；".join(parts))
        if "oos" in rc and np.isfinite(rc["oos"]["model"]):
            lines.append(f"2021 起樣本外年化：模型 {rc['oos']['model']:+.1%}／0050 {rc['oos']['bench']:+.1%}")
    lag = res["state"] != "ok"
    fw_x = fw.get("both", np.nan) if np.isfinite(fw.get("both", np.nan)) else fw.get("m_excess", np.nan)          # v3.49.9：綠燈的條件改成扣成本後不輸
    enough = bool(fw.get("matured",0) >= 5 and (fw.get("days") or 0)>=NEED and np.isfinite(fw_x))
    fw_bad = bool(fw.get("n")) and np.isfinite(fw_x if fw_x is not None else np.nan) and fw_x < 0
    rc_bad = "1y" in rc and np.isfinite(rc["1y"]["model"]) and rc["1y"]["model"] < rc["1y"]["bench"]
    lamp = "red" if res["state"] == "stopped" else "amber" if (lag or fw_bad or rc_bad or not enough) else "green"
    title = {"red": "驗證停了：每日研究沒有更新", "amber": "驗證持續中，但要留意" + ("（研究資料落後）" if lag else "（最近輸 0050）"),
             "green": "驗證持續中：研究正常、前瞻紀錄不輸 0050"}[lamp]
    if lamp == "amber" and not lag and fw_bad and not rc_bad:
        title = "驗證持續中，但要留意（已到期的前瞻名單輸 0050；樣本還少）"
    if not lag and not enough and not fw_bad:
        title = "資料已更新，已結算證據仍不足"
    return {"model_evidence":"insufficient" if not enough else "negative" if fw_bad else "review",
            "lamp": lamp, "title": title, "lines": lines, "research": res, "forward": fw, "recent": rc}
