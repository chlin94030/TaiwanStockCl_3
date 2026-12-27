"""v3.49.9 每一頁的開版：大標、前言（楷體）、插圖。文字在這裡統一編輯，頁面程式不自己寫標題。
v3.50.0：插圖換成整版靜物照片（kosto/photo.py）；static/art/ 沒有上傳時退回原本的色塊加向量插圖。
部門用直排；每一頁最重要的一個數字放最大（kosto/leash.number，由頁面算好傳進來）；有分數的頁面標明分數是哪一套規則算的。"""
from __future__ import annotations

from . import photo as F
from . import plates as P

ALIAS = {"daily": "每日一讀"}
DEPT = {"y": "選股", "b": "市場", "s": "ETF・配置", "k": "研究與說明"}
# 頁 → (色, 插圖, 大標, 前言)
PAGES = {
    "daily": ("y", "paper", "開盤報", "開盤前十分鐘讀完：美股昨晚發生什麼、台股可能怎麼開、今天該不該動。"),
    "sync": ("b", "two", "台股和美股，同一條時間軸", "兩個市場差半天，卻常常一起跑。把台北的 24 小時攤開，看誰先動、誰跟上、誰落後。"),
    "flash": ("b", "bark", "有動靜，先叫一聲", "指數、期貨、半導體、殖利率、油金。短時間急漲急跌才提醒，平常安靜。"),
    "live": ("b", "watch", "盤中監控", "只看成交時間夠新的價格。過期的報價會自己消失，不會假裝還是現在。"),
    "insight": ("b", "rain", "今天要不要帶傘", "大盤在哪個位置、止穩了沒有、急跌時怎麼辦。先看天氣，再決定出門走多遠。"),
    "market": ("b", "hill", "大盤", "加權指數、成交金額、三大法人、融資與漲跌家數。主人走到哪裡，從這裡看。"),
    "world": ("b", "globe", "國際盤", "美股收盤、期貨、日韓早盤與匯率。台股開盤前，世界已經先走了一圈。"),
    "chain": ("b", "chain", "一條牽繩，牽著一整串", "從材料、封裝到整櫃伺服器，誰的上游是誰，消息來的時候會先打到哪一家。"),
    "picks": ("y", "eggs", "今天的名單", "模型每天收盤後排一次名次。名次只是同一天、同一池裡的相對強弱，不是上漲機率。"),
    "score": ("y", "podium", "綜合評分排名", "基本面、營收、籌碼、技術、國際連動分族計分。沒有通過歷史留出，所以只排名次，不寫勝率。"),
    "screens": ("y", "candles", "線型與策略", "K 棒、均線、量價與放風箏策略。每一種都附上全市場回測，多數只跟丟銅板差不多。"),
    "rebound": ("y", "hole", "跌深之後，誰先跳起來", "品質過關、跌得夠深、已經開始反彈，三道門檻同時成立才列。"),
    "stock": ("y", "lens", "把一檔股票看仔細", "輸入代號或名稱：走勢、營收、籌碼、估值，還有三個期間的模型怎麼看它。"),
    "us": ("y", "crown", "美股", "個股模型五輪研究都沒有長期贏過 S&P 500，所以這一頁先講 ETF，個股只供參考。"),
    "etf": ("s", "basket", "雞蛋先放進籃子裡", "ETF 是核心部位。看總報酬、配息的確切日期、成分股重疊，不只看配息率。"),
    "alloc": ("s", "seesaw", "錢怎麼分", "輸入金額，換算到每一檔幾張幾股。先決定核心和衛星各占多少，再談買哪一檔。"),
    "validate": ("k", "scale", "把模型抱上體重計", "扣掉成本以後，到底有沒有比 0050 好？證據夠不夠？還沒有答案的地方也一起列出來。"),
    "health": ("k", "nap", "系統狀態", "資料來源有沒有睡著、每日研究跑到哪一天、前瞻紀錄有沒有備份。"),
    "lab": ("k", "flask", "研究室", "回測、母池、因子、完整報告與實際成交對帳。會失敗的實驗也留著紀錄。"),
    "guide": ("k", "sign", "操作指南", "收盤後看名單，開盤前看國際盤，盤中照價位做，定期檢查。照這個順序就好。"),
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
    c, sc, t, ld = PAGES[key]
    t, ld = title or t, lead or ld
    dep = f"<div class='dp'>{P.esc(dept) or ALIAS.get(key, DEPT[c])}</div>"
    src = f"<p class='sc'><b>分數來源</b>{P.esc(SOURCE[key])}</p>" if key in SOURCE else ""
    if F.has(f"p_{key}"):
        return (f"<section class='kq-op ph {F.ink('p_' + key)}{' hasno' if num else ''}' style='{F.bg('p_' + key)}'>{F.wide('p_' + key)}<div class='tx'>{dep}{num}"
                f"<h1>{P.esc(t)}</h1><p class='ld'>{P.esc(ld)}</p>{extra}{src}</div></section>" + (f"<p class='kq-sc2'><b>分數來源</b>{P.esc(SOURCE[key].split('：')[0])}</p>" if src else ""))      # 手機開版縮成橫幅，分數來源移到下面一行
    return (f"<section class='kq-op {c} s-{sc}{' hasno' if num else ''}'><div class='tx'>{dep}{num}<h1>{P.esc(t)}</h1><p class='ld'>{P.esc(ld)}</p>{extra}{src}</div>"
            f"<div class='il'>{P.scene(sc)}</div></section>")
