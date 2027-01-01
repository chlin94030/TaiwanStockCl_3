"""每一頁的頁首：頁名、一句話說明、這一頁最重要的一個數字、分數來源。文字在這裡統一編輯，頁面程式不自己寫標題。
v3.49.9～3.51.0 是整版的色塊與照片，一頁佔掉半個螢幕；v3.52.0 依使用者回報改成一行頁名，畫面留給內容。頁名直接寫這一頁做什麼，不用比喻。"""
from __future__ import annotations

from . import plates as P

ALIAS = {"daily": "每日一讀"}
DEPT = {"y": "選股", "b": "市場", "s": "ETF・配置", "k": "研究與說明"}
# 頁 → (部門色, 舊版插圖代號, 頁名, 一句話)。前兩欄只給 static/art 的對照與舊版回復用，畫面不再顯示。
PAGES = {
    "daily": ("y", "paper", "開盤報", "開盤前十分鐘讀完；趕時間就看簡報，不到一分鐘。"),
    "sync": ("b", "two", "台美同步走勢", "台股、夜盤、美股期貨放在同一條時間軸。"),
    "flash": ("b", "bark", "即時快訊", "短時間急漲急跌才提醒。"),
    "live": ("b", "watch", "盤中監控", "只看成交時間夠新的價格。"),
    "insight": ("b", "rain", "盤勢儀表板", "大盤在哪、止穩了沒、消息影響誰。"),
    "market": ("b", "hill", "大盤", "指數、量能、法人、融資。"),
    "world": ("b", "globe", "國際盤", "美股、期貨、日韓、匯率，和台股的關係。"),
    "chain": ("b", "chain", "產業鏈地圖", "你買的股票在電子業的哪一格，現在哪一群最熱。"),
    "picks": ("y", "eggs", "今日選股", "分數從哪幾面來、理由、要注意什麼。"),
    "score": ("y", "podium", "綜合評分排名", "全部因子分八族計分，只排名次。"),
    "screens": ("y", "candles", "線型與策略", "每一種線型，過去真的有用嗎？"),
    "rebound": ("y", "hole", "跌深反彈績優股", "品質好、跌得深、開始反彈，三個都過才列。"),
    "stock": ("y", "lens", "個股診斷", "輸入代號，看五個面向與模型名次。"),
    "us": ("y", "crown", "美股", "主力先看 ETF；個股從三大指數的龍頭挑。"),
    "etf": ("s", "basket", "ETF", "比總報酬，不只看配息率。"),
    "alloc": ("s", "seesaw", "資金配置", "輸入金額，換算每一檔買幾股。"),
    "validate": ("k", "scale", "模型驗證", "扣掉成本，有沒有比 0050 好？"),
    "arena": ("k", "medal", "重新競爭", "全部因子歸零重來，誰真的比較好？"),
    "history": ("k", "ticks", "歷史驗效", "過去每一天都照著買，後來怎樣？"),
    "autopilot": ("k", "clock", "自動驗效", "App 沒開的時候，系統自己在做什麼。"),
    "health": ("k", "nap", "系統狀態", "資料新不新、有沒有漏、有沒有備份。"),
    "lab": ("k", "flask", "研究室", "回測與原始證據，給想查細節的人。"),
    "guide": ("k", "sign", "操作指南", "每天三個時間，各看一頁。"),
}


# 分數來源：同一檔股票在不同頁面的名次會不一樣，因為不是同一套規則（RC16 第 5 節）。績效不能放在同一欄比。
SOURCE = {
    "picks": "正式模型 B0：取前 8 名，隔日開盤買，跌停賣不掉就順延，名次還在門檻內就續抱",
    "score": "綜合分 C1／C2：全部因子分 8 族，只排名次；和正式模型是兩套規則",
    "screens": "線型與策略規則：只顯示有沒有成立，不計分",
    "rebound": "跌深績優的固定條件：三道門檻同時成立，不是正式模型的分數",
    "etf": "ETF 綜合分：動能、趨勢、穩健（長線另加收益），同類之間排名",
    "us": "美股參考模型：沒有任何一條通過驗證，只供參考",
    "stock": "正式模型 B0 三個期間的名次；沒進母池的股票不評分",
}


def html(key: str, extra: str = "", num: str = "", title: str | None = None, lead: str | None = None, dept: str = "") -> str:
    """一頁的頁首。左邊是分區、頁名、一句話與分數來源；右邊是最重要的一個數字（kosto/leash.number）。"""
    c, _, t, ld = PAGES[key]
    t, ld = title or t, lead or ld
    dep = f"<div class='dp'>{P.esc(dept) or ALIAS.get(key, DEPT[c])}</div>"
    src = f"<details class='ky-n sc kq-sc2'><summary>分數來源</summary><div>{P.esc(SOURCE[key])}</div></details>" if key in SOURCE else ""      # v3.57.0 收成一行
    return f"<section class='kq-op bar{' hasno' if num else ''}'><div class='tx'>{dep}<h1>{P.esc(t)}</h1><p class='ld'>{P.esc(ld)}</p>{extra}{src}</div>{num}</section>"
