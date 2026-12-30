"""v3.54.0 資料覆蓋與缺口（RC20 6.2）：每個來源從哪天到哪天、該有幾天、缺幾天、有沒有逐版紀錄、哪些參賽者因此能跑或不能跑。
只有日期、沒有收件時間的歷史，照保守的公布期限加一個交易日使用，列為「可重播，低可信」；沒有修訂紀錄的不能當主要驗證的證據。"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

SOURCES = {  # 資料集：(白話, 用到的主題, 使用時點)
    "price": ("日行情、漲跌停、除權息", "技術量價、低波動、全部", "當天收盤後"), "institutional": ("三大法人", "籌碼、供應鏈法人", "當天 18:00 前"), "margin": ("融資融券", "籌碼、KOSTO", "當天 21:30 前"), "valuation": ("本益比、淨值比、殖利率", "基本面與估值", "當天收盤後"),
    "shares": ("發行股數、外資持股比率", "籌碼", "晚一個交易日"), "revenue": ("月營收", "營收成長、供應鏈", "申報期限後一個交易日"), "holders": ("集保股權分散", "籌碼", "資料日加 3 日"), "fin": ("季損益表", "基本面", "申報期限後一個交易日"),
    "bs": ("季資產負債表與現金流量表", "基本面（ROIC、應計、自由現金流）", "申報期限後一個交易日"), "world": ("美股、日韓、匯率", "台美連動", "美股用台北前一晚以前收盤的那一場"), "mkt": ("上市三大法人與融資合計", "大盤風險", "當天 21:30 前")}
DAILY = ("price", "institutional", "margin", "valuation")


def coverage(P, store) -> pd.DataFrame:
    from .firstseen import TRACK, FirstSeen
    fs, days, rows = FirstSeen(store.raw).summary(), pd.DatetimeIndex(P.dates), []
    for ds, (zh, use, clock) in SOURCES.items():
        try:
            f = store.read(ds, days[0], days[-1])
        except Exception as e:  # noqa: BLE001
            f = pd.DataFrame()
            rows.append({"來源": ds, "內容": zh, "狀態": f"讀不到：{type(e).__name__}"})
            continue
        v = fs.get(ds) or {}
        r = {"來源": ds, "內容": zh, "用在": use, "何時才准用": clock, "列數": int(len(f)), "逐版紀錄": ("有" if ds in TRACK else "沒有（收到時間沒存，只能照保守時點用）"), "有收件時間的列數": int(v.get("timed", 0)), "修訂筆數": int(v.get("revised", 0)), "開始逐筆存": v.get("since")}
        if f.empty:
            rows.append({**r, "狀態": "還沒有資料，下一次更新開始蒐集" if ds == "bs" else "沒有資料"})
            continue
        if "date" in f:
            d = pd.DatetimeIndex(pd.to_datetime(f["date"]).unique()).sort_values()
            r |= {"起": str(d[0].date()), "迄": str(d[-1].date())}
            if ds in DAILY:
                need = days[days >= d[0]]
                miss = need.difference(d)
                r |= {"應有天數": len(need), "實有天數": len(need) - len(miss), "缺的天數": len(miss), "最近缺的": "、".join(str(x.date()) for x in miss[-5:])}
        elif "ym" in f:
            r |= {"起": str(int(f["ym"].min())), "迄": str(int(f["ym"].max())), "實有天數": int(f["ym"].nunique())}
        elif "yq" in f:
            r |= {"起": str(int(f["yq"].min())), "迄": str(int(f["yq"].max())), "實有天數": int(f["yq"].nunique())}
        m_, n_ = int(r.get("缺的天數") or 0), int(r.get("應有天數") or 0)
        rows.append({**r, "完整度": "完整" if not m_ else "有缺口", "可以用": bool(not m_ or (n_ and m_ <= .02 * n_)), "狀態": "可用" if not m_ else f"可用，缺 {m_} 天"})
    dead = [t for t in P.tickers if not np.isfinite(P["close"][t].iloc[-20:].to_numpy(float)).any()]
    first, last = P["close"].notna().any(axis=1).idxmax(), days[-1]
    rows.append({"來源": "母池存續", "內容": "期間內曾經有行情、最近 20 日沒有的股票（下市、合併、長期停牌）", "列數": len(dead), "起": str(pd.Timestamp(first).date()), "迄": str(last.date()), "狀態": "有納入，沒有只留活下來的" if dead else "沒有任何已消失的股票：要檢查是不是只抓了現存名單"})
    return pd.DataFrame(rows)


def write(P, store, art: Path) -> pd.DataFrame:
    d = Path(art) / "evidence" / "rc20"
    d.mkdir(parents=True, exist_ok=True)
    t = coverage(P, store)
    t.to_csv(d / "coverage.csv", index=False, encoding="utf-8-sig")
    return t


def runnable(cov: list[dict] | None, n_pit: dict | None = None) -> dict:
    """{模組: (能不能跑, 原因)}。C 籌碼、K KOSTO、X 美股衝擊、N 盈餘意外。
    v3.55.0（RC21）：看「可以用」這一欄（缺的天數在 2% 以內），不再用狀態文字判斷；N 看這一份資料包有沒有合法共識（B.meta["n_pit"]），以前寫死不能跑。"""
    ok = {r["來源"] for r in cov or [] if (bool(r["可以用"]) if r.get("可以用") is not None else str(r.get("狀態", "")) == "可用")}
    return {"C": (bool({"institutional", "shares", "holders"} <= ok), "三大法人、外資持股、集保"), "K": (bool({"price", "margin", "institutional"} <= ok), "日行情、融資融券、三大法人"), "X": ("world" in ok, "費半、輝達、那斯達克"), "N": ((n_pit or {}).get("state") == "OK", (n_pit or {}).get("why") or ("有合法共識" if (n_pit or {}).get("state") == "OK" else "沒有公告前的共識快照（BLOCKED_DATA）"))}
