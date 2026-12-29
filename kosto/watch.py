"""v3.12 觀察名單前瞻追蹤（docs/v3.12_protocol.md 第五節）。

歷次研究「差一點通過、列入觀察」的候選，以前只寫在文件裡，之後常常沒有再檢查（v3.12 回頭檢視時發現：v1.9 的「營收驚喜」
寫了「下一版第一優先」，到 v3.11 都沒有再測）。同一份歷史資料再測只是多一次運氣，真正的新證據是「之後的資料」。

做法：每日研究多算幾個影子模型——與正式模型相同的資料、母池、走勢前進權重，只多一個預先寫好的改動——
與現行模型比較 SINCE（v3.12 研究沒有看過的第一天）之後的表現。不影響選股、不會自動換模型；
前瞻期滿 NEED_DAYS 個交易日後，依預先寫好的規則標示「前瞻支持／前瞻不支持」，由下一版決定是否採用。

v3.49.1（同儕審查 R-03，docs/v3.49.1_protocol.md）：W 系列改為「第一階段初篩」。
零超額模擬（16 條線、120 日、本專案實際的 10 條報酬型＋6 條平衡型規則）：至少一條「通過」的機率 87%～99.9%，
報酬型單條約 42%～50%（等於擲硬幣）。所以「通過」只代表「沒有明顯變差、可以送進確認軌」，不代表勝出，
也不能單獨作為換模理由；確認軌沿用 RC11（735 日、QS 檢定、Holm、急跌段閘門），並把 W 線數計入變體台帳 N。
"""
from __future__ import annotations

import dataclasses

import numpy as np
from .observations import moments
import pandas as pd

from .backtest import run

SINCE = "2026-10-23"          # v3.12 研究資料到 2026-10-22；之後的資料才是新證據
NEED_DAYS = 120               # 約 6 個月（2027-05）才判定
PANIC = {"enabled": True, "factors": [], "r20": -0.08, "dd120": 0.12, "hold": 0}    # v2.2 急跌狀態定義

ITEMS = [
    {"key": "W1", "hz": ("long",), "kind": "return", "name": "長線加「營收驚喜」15%",
     "why": "v1.9 第一優先候選；v3.12 長線五種換股日全部進步（超額 +3.9、回撤淺 3.3），但中線拖累"},
    {"key": "W2", "hz": ("mid",), "kind": "return", "name": "中線加籌碼組合 15%",
     "why": "v2.3 D2；v3.12 中線 +1.9、回撤淺 6.6，但五種換股日只有 3 種為正"},
    {"key": "W3", "hz": ("short", "mid", "long"), "kind": "balanced", "name": "同產業最多 3 檔",
     "why": "v2.2 C3；v3.12 回撤淺 1～4，長線整段樣本外 −1.02（門檻 −1.0）"},
    {"key": "W4", "hz": ("mid",), "kind": "balanced", "name": "急跌時中線加券資比 15%",
     "why": "v2.3 S2：回撤淺 4.7、超額 −0.3；需要新的急跌事件"},
    {"key": "W5", "hz": ("short", "mid", "long"), "kind": "return", "name": "產業調整後動能（動能權重一半）",
     "why": "v3.15 N3（第二份評審策略 B）：歷史門檻全過（中線 +2.1、5/5 換股日、三期間回撤都較淺），多重檢定 q=0.31 未過"},
    {"key": "W6", "hz": ("short", "mid", "long"), "kind": "return", "name": "急跌時改用反彈候選選股",
     "why": "v3.17 C4：急跌換股日改選跌深、營收優於同業、投信沒追高的股票；全期中線 +2.0、短線 +6.1，但急跌期間只多 0.9pp（門檻 1pp）、回撤深 1.8"},
    {"key": "W7", "hz": ("short", "mid", "long"), "kind": "return", "name": "美股風險關閉時動能減半",
     "why": "v3.18 A3：前一晚費半在 50 日線之下且 VIX≥25 → 動能群權重減半；門檻 1～4 全過（中線 +1.7、短線 +3.8、5/5 換股日、弱勢狀態不變差），"
            "但效果集中在 2022 年，q 0.71 未過"},
    {"key": "W8", "since": "2026-11-25", "hz": ("short", "mid"), "kind": "return", "name": "輝達重大消息後押反轉 15%",
     "why": "v3.21 E1：輝達特有消息日（|輝達扣那指| ≥ 5%）後 10 個交易日內，加 15% 押「跟輝達連動高的股票會回吐消息反應」（利空後買、利多後賣）"},
    {"key": "W9", "since": "2026-11-25", "hz": ("short", "mid"), "kind": "return", "name": "輝達重大消息後押延續 15%",
     "why": "v3.21 E2：與 W8 相反方向（消息反應會延續），兩個一起測，由資料決定方向"},
    {"key": "W10", "since": "2026-11-25", "hz": ("short", "mid", "long"), "kind": "balanced", "name": "不新買輝達特有連動最高的 10%",
     "why": "v3.21 E3：降低單一公司消息（如黃仁勳去留）的集中風險；風險型"},
    {"key": "W11", "since": "2026-11-27", "hz": ("short", "mid", "long"), "kind": "balanced", "name": "不新買投信擁擠最高的 10%",
     "why": "v3.24：投信 60 日累計買超（占股本）最高 10%＝主動式 ETF／基金擁擠；大量買回時基金會賣這些股票"},
    {"key": "W12", "since": "2026-11-27", "hz": ("short", "mid", "long"), "kind": "balanced", "name": "急跌時才不新買投信擁擠最高的 10%",
     "why": "v3.24：同 W11，但只在急跌狀態（0050 近 20 日 ≤ −8% 或距 120 日高 ≥ 12%）避開"},
    {"key": "W13", "since": "2026-12-03", "hz": ("mid", "long"), "kind": "balanced", "name": "巴菲特品質過濾：不新買 ROE 持續性最低的 30%",
     "why": "v3.26：巴菲特「只買好公司」；ROE 持續性＝最近四個季點的 ROE 百分位取最低（buffett.py）。只擋新買進、已持有照模型續抱"},
    {"key": "W14", "since": "2026-12-09", "hz": ("mid", "long"), "kind": "return", "name": "加「展望組合」15%（獲利上修＋營收驚喜各 7.5%）",
     "why": "v3.37 使用者：推薦除了跌深，也要看預期績效、業績成長、展望。中長線已有營收成長類因子，缺的是「預期」：獲利上修、營收驚喜（docs/v3.37_protocol.md）"},
    {"key": "W15", "since": "2026-12-16", "hz": ("short", "mid", "long"), "kind": "return", "name": "全因子綜合評分（族權重 IC-IR 收縮）",
     "why": "v3.44 使用者：所有因子分 8 族計分、權重不同；同母池、同取前 8 名，只把權重換成綜合分（docs/v3.44_composite_protocol.md）"},
    {"key": "W16", "since": "2026-12-16", "hz": ("short", "mid", "long"), "kind": "return", "name": "全因子綜合評分（8 族等權）",
     "why": "v3.44：同 W15，族權重固定等權（不估權重，最不容易過度擬合）"},
    {"key": "W17", "since": "2026-12-21", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "balanced", "name": "不讓資料決定正負號：移除 4 個方向未定的因子",
     "why": "v3.49.1 同儕審查 Q2：B0 的精簡模型讓 t_vol_surge、c_dealer5、c_short_ratio、f_size 依 |t|>1 由資料定號；"
            "3.36 發現其中 3 個權重方向與近一年 IC 相反。同母池重估權重、只把這 4 個排除在可選因子外。"
            "【v3.50.0 更正】「近一年相反」是欄位貼錯列造成的：還原後小市值與量能放大都和權重同方向，券資比近一年接近 0；線照跑，但登錄理由只剩「不讓資料定號」這個原則"},
    # v3.49.2（2026-12-20，看過 2026-12-18 真實驗證報告後、2026-12-21 之前預先登錄；docs/v3.49.2_protocol.md）
    {"key": "W18", "since": "2026-12-21", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return",
     "name": "不用固定假說：只用資料估計的精簡因子（營收相對同業 15% 照舊）",
     "why": "v3.49.2：修正權重顯示後，正式模型約七成是固定假說；其中權重最大的 t_rs120 全期 IC 近 0（短線 −0.002、中線 0.003、"
            "長線 0.032），長線動能三因子約占六成。同母池、同精簡估權，只把成長假說、V24 假說、趨勢錨拿掉"},
    {"key": "W19", "since": "2026-12-21", "wait_since": True, "hz": ("long",), "kind": "return",
     "name": "長線：接近一年新高（t_high252）權重減半",
     "why": "【v3.50.0 更正：理由作廢】還原後近一年 +0.156（t＝2.3）、一季前 +0.129，是長線有權重的因子裡最強的，沒有理由減半；線照跑、不列為優先。原登錄文字："
            "v3.49.2：驗證報告「連續兩季近一年 IC 與權重方向相反」（近一年 −0.038、一季前 −0.026；全期 +0.097）；"
            "依 v3.36.1 協定的建議做法登錄影子線，前瞻初篩"},
    {"key": "W20", "since": "2026-12-21", "wait_since": True, "hz": ("mid",), "kind": "return",
     "name": "中線：低特異波動（t_lowidio）權重減半",
     "why": "【v3.50.0 更正：理由作廢】還原後近一年 +0.048、一季前 −0.009，沒有連續兩季反向；線照跑、不列為優先。原登錄文字："
            "v3.49.2：修正權重顯示後才看到中線固定假說裡有 t_lowidio 約 7.2%；近一年 IC −0.014、一季前 −0.029（全期 +0.049），"
            "符合「連續兩季反向」；同 W19 做法"},
    # v3.49.5（RC12 p.5「最值得先做的選股實驗」：固定交易規則與母池，每次只改一處；全部登錄為探索，不追改 B0）
    {"key": "W21", "since": "2026-12-22", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return",
     "name": "單獨移除 V24 價格假說（成長假說、趨勢錨、營收疊加照舊）",
     "why": "RC12：W18 一次拿掉三種固定假說，無法分辨是哪一種的貢獻；這條只拿掉 hyp_blend"},
    # v3.49.6：W22 用 exclude 移除，同時把 f_rev_rel 從「可選因子」拿掉＝一次改了兩件事，在第一筆觀測前作廢；改用新代號、只動一處。
    # （代號不再沿用 W 序號：3.49-Final 規格曾把「W21／W21s」用在另一條 R-Max 十檔線，撞號。）
    {"key": "ABL-O", "since": "2026-12-23", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return",
     "name": "只移除營收相對同業疊加（可選因子不變）",
     "why": "取代 W22：名目權重由 29.75／12.75／42.5／15 變成 35／15／50／0（短中線），其餘三層等比例放大"},
    {"key": "ABL-G", "since": "2026-12-23", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return",
     "name": "只移除成長假說（短中線）／趨勢錨（長線）",
     "why": "補上三個固定層裡唯一沒有單獨檢查的一層：名目權重變成 42.5／0／42.5／15；放大規則相同"},
    # v3.49.7（RC14 第 5、7、11 頁）：2026-12-24 之前登錄；參數寫死在 kosto/evidence.py。一律探索，不能直接換模。
    {"key": "MH-N", "since": "2026-12-24", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "取消 M 頭排除（流動性條件不變）",
     "why": "合成樣本裡 263 檔有 102 檔只因 M 頭被擋；要分清楚是避開下跌，還是排掉強勢復甦"},
    {"key": "MH-D", "since": "2026-12-24", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "M 頭改成降分（減一個母池標準差），不硬擋",
     "why": "硬擋與不擋之間的中間作法；降分幅度事前固定"},
    {"key": "EQ4", "since": "2026-12-24", "wait_since": True, "hz": ("mid",), "kind": "return", "name": "簡單對照：動能、營收、估值、穩健各 22.5%＋籌碼 10%，族內等權",
     "why": "不估任何權重；用來檢驗複雜度有沒有換到東西。複雜版看不出更好時，保留簡單版為並列基準"},
    {"key": "EQ4-C0", "since": "2026-12-24", "wait_since": True, "hz": ("mid",), "kind": "return", "name": "簡單對照去掉籌碼（四族各 25%）", "why": "籌碼 10% 有沒有增量"},
    {"key": "EQ4-CR", "since": "2026-12-24", "wait_since": True, "hz": ("mid",), "kind": "return", "name": "簡單對照的籌碼改成去重配方（法人一半＋扣掉法人後的籌碼轉移一半）", "why": "法人合成與籌碼轉移相關 0.611，扣掉共同成分後還剩多少"},
    {"key": "CAP55", "since": "2026-12-24", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "balanced", "name": "動能＋營收分數分攤目標 55%（用過去一年估計，當期可能超過）",
     "why": "合成樣本裡動能＋營收名目 61%、實際決定 87% 的名次差異；只用當時以前的橫斷面估共變異"},
    # v3.49.8（RC15 第 3、6、8、14 頁；3.49.8 規格）：2026-12-25 登錄，第一個交易日 12/28 起算。參數寫死在 kosto/evidence2.py、kosto/extra.py。
    {"key": "TILT0", "since": "2026-12-28", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "同一份名單，八席等權（各 12.5%）",
     "why": "真實前瞻 42 份名單裡，名次加碼短線少賺 0.13、中線少賺 0.16 個百分點；只換權重、不換股票"},
    {"key": "TILT5", "since": "2026-12-28", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "同一份名單，斜率減半（15.625% → 9.375%）", "why": "等權與現行之間"},
    {"key": "S5", "since": "2026-12-28", "wait_since": True, "hz": ("short",), "kind": "return", "name": "短線改用自己的 5 日標籤估權重",
     "why": "短線與中線共用 20 日標籤＝同一個訊號、持有期不同；要短中長分工，就要有自己的標籤"},
    {"key": "CAP55H", "since": "2026-12-28", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "balanced", "name": "動能＋營收分數分攤逐期硬上限 55%",
     "why": "CAP55 用過去一年估倍數，合成樣本裡約一半的日期仍超過 55%；這條用當期合格池求解"},
    {"key": "EQ4-VI", "since": "2026-12-28", "wait_since": True, "hz": ("mid",), "kind": "return", "name": "簡單對照的估值改成同業內比較，虧損與缺報分開",
     "why": "估值跨產業直接比，等於在押產業；虧損要有財報佐證才排最後，缺報中性"},
    {"key": "HLD", "since": "2026-12-28", "wait_since": True, "hz": ("mid",), "kind": "return", "name": "簡單對照的籌碼改用集保持股集中度（扣掉動能、法人、規模）",
     "why": "集保週資料已經在收，從來沒有當成因子檢驗；覆蓋或歷史不足時不產生"},
    {"key": "EV8", "since": "2026-12-28", "wait_since": True, "hz": ("mid", "long"), "kind": "return", "name": "只用證據分 8 分的因子：四族各 25%、族內等權",
     "why": "因子總表發現正式模型最大的兩個權重（相對強度、中期動能，中線合計 31%、長線 46%）全母池排序能力接近 0；這條只留資料時點乾淨、開發期顯著、歷史留出期與近一年同號、方向事先固定的因子"},
    # v3.50.0（RC16 第 5.1 節、另一份審查第 3.3 節）：2026-12-25 登錄，12/29 起算（留一個交易日給部署）。權重寫死在 kosto/lines350.py。
    {"key": "Q-EQ", "since": "2026-12-29", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "四族各三個因子、全部等權（審查者的十三個因子）",
     "why": "先只換成員、不加權：和 EQ4-C0 比是換成員的差別；和 Q16 比是用 t 值加權的差別"},
    {"key": "Q16", "since": "2026-12-29", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "同一批因子，族內依開發期 t 值加權（單項上限 10%）",
     "why": "動能＋營收名目占比由 76～89% 降到 50%；和 Q-EQ 只差族內權重"},
    {"key": "OPT-EHO", "since": "2026-12-29", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "balanced", "name": "證據加權分層：短中長各一組權重",
     "why": "拿掉相對強度（和中期動能重疊 83%）與 EPS 反推，動能降到 12～14%，補回估值、防追高與去重集保；短線沿用現行續抱門檻當換手阻尼"},
    {"key": "KX", "since": "2026-12-29", "wait_since": True, "hz": ("short", "mid", "long"), "kind": "return", "name": "整合候選：一半現行、一半證據權重",
     "why": "還原後的真實 IC 推估，證據權重的排序能力約為現行的 1.5～2 倍，但前 8 名的報酬還沒有證據；所以留一半已經有名單層績效的現行權重"},
]
EV8 = {"趨勢": ("t_high252",), "營收": ("f_rev_accel", "f_rev_high", "f_rev_surprise"), "估值": ("f_dy", "f_garp"), "穩健": ("t_max20", "t_lowidio_rc11")}      # 依 catalog.grade 的規則產生（2026-12-15 報告），凍結
HALVE = {"W19": "t_high252", "W20": "t_lowidio"}                       # v3.49.2：權重減半的影子線（其餘等比例放大）
DIR0_ACTIVE = ("t_vol_surge", "c_dealer5", "c_short_ratio", "f_size")   # v3.49.1：B0 可挑選、方向未定（由資料定號）的因子
STAGE_ZH = "第一階段初篩"                                              # v3.49.1 R-03：W 線只能初篩，不能單獨換模
CROWD = "c_trust60"                                                    # v3.24 擁擠度：投信 60 日累計買超（占股本）
MOM_GROUP = ("t_rs120", "t_mom120x20", "t_high252", "t_mom60", "t_high20", "t_rmom240")    # v3.18 動能群
REBOUND = (("t_mom20", -1), ("t_high60", -1), ("f_rev_rel", 1), ("c_trust20", -1))
SPLIT = {"enabled": True, "to": "t_mom_secrel", "from": ["t_rs120", "t_mom120x20"], "share": 0.5}
KIND_ZH = {"return": "報酬型", "balanced": "平衡型"}
RULE = {"return": "累積報酬高於現行，且最大回撤不深於 2 個百分點",
        "balanced": "最大回撤淺 ≥ 2 個百分點，且累積報酬少不超過 2 個百分點"}


def _norm(w):
    return w / max(float(np.abs(w).sum()), 1e-12)


def _unit(n, j, d=1.0):
    e = np.zeros(n, np.float32)
    e[j] = d
    return e


def _dev_ic(R, rule, size, hz):
    dev = np.where((np.arange(R.S) >= R.first_oos) & (np.arange(R.S) < R.holdout))[0]
    dev = np.intersect1d(dev, R.train_rows(R.holdout, hz))
    return moments(R.ic(rule, size, hz)[dev])[0]


MIN_KNOWN = 26                                                       # 不到半年的已結清換股日，不決定籌碼的方向


def _known_ic(R, rule, size, hz) -> list:
    """v3.54.0（RC20 6.1）：每個換股日各自的平均 IC，只用那一天以前已經結清的期別。
    歷史留出期（含上線以後）沿用登錄時的開發期平均，所以前瞻紀錄一筆都不變；以前的寫法把整段開發期的結果拿去決定開發期第一天的方向。樣本不足 → None。"""
    ic, fixed, out = R.ic(rule, size, hz), _dev_ic(R, rule, size, hz), []
    for i in range(R.S):
        if i >= R.holdout:
            out.append(fixed)
            continue
        rows = np.asarray(R.train_rows(i, hz), int)
        rows = rows[rows < i]
        out.append(moments(ic[rows])[0] if len(rows) >= MIN_KNOWN else None)
    return out


def variant(R, key: str, h: str, rule: str, size: int, v, W: list, spec):
    """回傳 (權重序列, 回測設定)；資料包缺少需要的因子時回傳 None。"""
    F = list(R.B.factors)
    n = len(F)
    if key == "W1":
        if "f_rev_surprise" not in F:
            return None
        ov = {f: float(s) for f, s in (R.cfg["research"].get("overlay") or {}).items() if f in F and s}
        tot = sum(ov.values())
        add = sum((_unit(n, F.index(f), s) for f, s in ov.items()), np.zeros(n, np.float32))
        js = F.index("f_rev_surprise")

        def f1(w):
            if w is None:
                return None
            raw = (_norm(w) - add) / max(1 - tot, 1e-9)           # 拿掉現行疊加，回到原模型
            return ((1 - tot - 0.15) * raw + add + 0.15 * _unit(n, js)).astype(np.float32)
        return [f1(w) for w in W], spec
    if key == "W14":                                                    # v3.37 展望組合：獲利上修＋營收驚喜各 7.5%
        js = [F.index(f) for f in ("f_eps_rev", "f_rev_surprise") if f in F]
        if len(js) < 2:
            return None
        ov = {f: float(s) for f, s in (R.cfg["research"].get("overlay") or {}).items() if f in F and s}
        tot = sum(ov.values())
        add = sum((_unit(n, F.index(f), s) for f, s in ov.items()), np.zeros(n, np.float32))
        gx = 0.075 * _unit(n, js[0]) + 0.075 * _unit(n, js[1])

        def f14(w):
            if w is None:
                return None
            raw = (_norm(w) - add) / max(1 - tot, 1e-9)                  # 同 W1：拿掉現行疊加，回到原模型再加上展望
            return ((1 - tot - 0.15) * raw + add + gx).astype(np.float32)
        return [f14(w) for w in W], spec
    if key == "W2":
        fam = np.array(R.B.meta["families"])
        hz_of = R.B.meta["horizons"]
        inact = set(R.cfg["research"].get("inactive_factors") or [])
        def chips_at(mic):
            if mic is None:
                return None
            cs = [j for j, f in enumerate(F) if fam[j] == "C" and f not in inact and h in hz_of[j] and np.isfinite(mic[j])]
            top3 = sorted(cs, key=lambda j: -abs(mic[j]))[:3]
            return sum((_unit(n, j, np.sign(mic[j]) / len(top3)) for j in top3), np.zeros(n, np.float32)) if top3 else None
        E = [chips_at(m) for m in _known_ic(R, rule, size, v.label_h or h)]
        if all(e is None for e in E):
            return None
        return [w if w is None or e is None else (0.85 * _norm(w) + 0.15 * e).astype(np.float32) for w, e in zip(W, E)], spec
    if key == "W3":
        return W, dataclasses.replace(spec, max_per_sector=3)
    if key == "W6":
        dirs = np.array(R.B.meta["directions"], float)
        dirs[dirs == 0] = 1
        if not all(f in F for f, _ in REBOUND):
            return None
        reb = np.zeros(n, np.float32)
        for f, sg in REBOUND:
            reb[F.index(f)] = sg * dirs[F.index(f)]
        reb /= np.abs(reb).sum()
        panic = R.panic_signals(PANIC)
        return [reb if (panic[i] and w is not None) else w for i, w in enumerate(W)], spec
    if key == "W7":
        Mi = [F.index(f) for f in MOM_GROUP if f in F]
        off = us_off_signals(R.B)
        if not Mi or off is None:
            return None

        def half(w):
            w = _norm(np.asarray(w, float)); w2 = w.copy(); w2[Mi] *= 0.5
            m = np.ones(n, bool); m[Mi] = False
            o = np.abs(w[m]).sum()
            if o > 0:
                w2[m] *= (1 - np.abs(w2[Mi]).sum()) / o
            return w2.astype(np.float32)
        return [half(w) if (w is not None and off[i]) else w for i, w in enumerate(W)], spec
    if key in ("W11", "W12"):
        nn = crowd_mask(R, rule, size)
        if nn is None:
            return None
        if key == "W12":
            panic = R.panic_signals(PANIC)
            nn = nn & np.asarray(panic, bool)[:, None]
        return W, dataclasses.replace(spec, no_new=nn)
    if key == "W13":
        from .buffett import quality_mask
        nn = quality_mask(R, rule, size)
        if nn is None:
            return None
        return W, dataclasses.replace(spec, no_new=nn)
    if key in ("W8", "W9", "W10"):
        arr = news_arrays(R.B)
        if arr is None:
            return None
        beta, sgn = arr
        view = R.view(rule, size)
        if key == "W10":
            nn = np.zeros(beta.shape, bool)
            for i, m in enumerate(view.members):
                b = beta[i, m]
                if np.isfinite(b).sum() >= 20:
                    nn[i, m[b >= np.nanquantile(b, 0.9)]] = True
            return W, dataclasses.replace(spec, no_new=nn)
        from .optimize import PoolView, pool_view
        d = -1.0 if key == "W8" else 1.0
        col = np.nan_to_num(d * sgn[:, None] * beta, nan=0.0).astype(np.float32)
        ri = R.B.meta["rules"].index(rule)
        rk = R.B.a["RANKS"][ri]
        vz = pool_view(col[:, :, None], (rk >= 1) & (rk <= size), R.B.a["TRADE"])
        v2 = PoolView(view.members, [np.c_[z, zz] for z, zz in zip(view.Z, vz.Z)])
        W2 = [None if w is None else (np.r_[0.85 * _norm(np.asarray(w, float)), 0.15] if sgn[i] != 0 else np.r_[np.asarray(w, float), 0.0]).astype(np.float32)
              for i, w in enumerate(W)]
        return W2, spec, v2
    if key in ("W15", "W16"):                                           # v3.44 全因子綜合評分（kosto/composite.py）
        from .composite import pool_weights
        return pool_weights(R, h, "C1" if key == "W15" else "C2"), spec
    if key == "W18":                                                    # v3.49.2：拿掉固定假說（成長、V24、趨勢錨），只留精簡估權＋疊加
        if v.mode != "sparse" or not (v.hyp_blend or v.growth_blend or v.anchor):
            return None
        v2 = dataclasses.replace(v, hyp_blend=0.0, growth_blend=0.0, anchor=0.0)
        W2, _ = R.schedule(rule, size, h, v2)
        return W2, spec
    if key == "W21":                                                    # v3.49.5：只拿掉 V24 價格假說
        if v.mode != "sparse" or not v.hyp_blend:
            return None
        W2, _ = R.schedule(rule, size, h, dataclasses.replace(v, hyp_blend=0.0))
        return W2, spec
    if key == "ABL-O":                                                  # v3.49.6：只關掉疊加，可選因子不變
        if "f_rev_rel" not in F or not (R.cfg["research"].get("overlay") or {}):
            return None
        W2, _ = R.schedule(rule, size, h, dataclasses.replace(v, overlay=False))
        return W2, spec
    if key == "ABL-G":                                                  # v3.49.6：短中線拿掉成長假說、長線拿掉趨勢錨
        if v.mode != "sparse" or not (v.growth_blend or v.anchor):
            return None
        W2, _ = R.schedule(rule, size, h, dataclasses.replace(v, growth_blend=0.0, anchor=0.0))
        return W2, spec
    if key in ("MH-N", "MH-D"):                                         # v3.49.7：只動 M 頭這一個條件
        from .evidence import DEMOTE
        if not spec.block_dtop:
            return None
        return W, dataclasses.replace(spec, block_dtop=False, demote_dtop=DEMOTE if key == "MH-D" else 0.0)
    if key == "CAP55":
        from .evidence import cap_trend
        return cap_trend(R, R.view(rule, size), W), spec
    if key == "CAP55H":                                                 # v3.49.8：當期合格池求解
        from .evidence2 import cap_hard
        return cap_hard(R, R.view(rule, size), W, spec), spec
    if key in ("TILT0", "TILT5"):                                       # v3.49.8：選股完全相同，只換名次斜率
        if spec.weighting != "rank":
            return None
        return W, dataclasses.replace(spec, tilt=0.0 if key == "TILT0" else 0.5)
    if key == "S5":                                                     # v3.49.8：短線用自己的 5 日標籤
        if (v.label_h or h) == h:
            return None
        return R.schedule(rule, size, h, dataclasses.replace(v, label_h=h))[0], spec
    if key in ("EQ4-VI", "HLD"):                                        # v3.49.8：簡單對照只換一族，用另外存的研究候選
        from .evidence import fixed_family
        from .extra import add_column
        from .r349 import FAMILIES, REQUIRED
        if any(f not in F for f in REQUIRED):
            return None
        view2 = add_column(R, R.view(rule, size), [("v_ep_ind", .5), ("v_bp_ind", .5)] if key == "EQ4-VI" else [("h_conc_res", 1.0)])
        if view2 is None:
            raise LookupError("研究候選因子的覆蓋率或歷史還不夠，先不產生")
        w = fixed_family(F, .90, .10)
        fam = FAMILIES["val" if key == "EQ4-VI" else "chip"][1]
        w[-1] = sum(float(w[F.index(f)]) for f in fam)
        for f in fam:
            w[F.index(f)] = 0.0
        return [w] * len(W), spec, view2
    if key == "EV8":
        if any(f not in F for fs in EV8.values() for f in fs):
            return None
        w = np.zeros(n, np.float32)
        for fs in EV8.values():
            for f in fs:
                w[F.index(f)] = .25 / len(fs)
        return [w] * len(W), spec
    if key in ("Q-EQ", "Q16", "OPT-EHO", "KX"):                               # v3.50.0：審查者寫死的權重
        from .lines350 import build
        return build(R, key, h, rule, size, spec, W)
    if key in ("EQ4", "EQ4-C0", "EQ4-CR"):
        from .evidence import add_dedup, fixed_family
        from .r349 import REQUIRED
        if any(f not in F for f in (*REQUIRED, "k_hands")):
            return None
        chip = 0.0 if key == "EQ4-C0" else 0.10
        w = fixed_family(F, 1 - chip, chip, "dedup" if key == "EQ4-CR" else "orig")
        if key == "EQ4-CR":
            return [w] * len(W), spec, add_dedup(R, R.view(rule, size))
        return [w[:-1]] * len(W), spec
    if key in HALVE:                                                    # v3.49.2：W19 長線 t_high252、W20 中線 t_lowidio 權重減半
        if HALVE[key] not in F:
            return None
        j = F.index(HALVE[key])

        def f19(w):
            if w is None:
                return None
            w2 = np.asarray(w, dtype=float).copy()
            w2[j] *= 0.5
            return _norm(w2).astype(np.float32)
        return [f19(w) for w in W], spec
    if key == "W17":                                                    # v3.49.1：方向未定的因子不准由資料定號
        drop = tuple(f for f in DIR0_ACTIVE if f in F)
        if not drop:
            return None
        v2 = dataclasses.replace(v, exclude=tuple(v.exclude) + drop)
        W2, _ = R.schedule(rule, size, h, v2)
        return W2, spec
    if key == "W5":
        if "t_mom_secrel" not in F:
            return None
        return [R.split_momentum(w, SPLIT) for w in W], spec
    if key == "W4":
        if "c_short_ratio" not in F:
            return None
        js = F.index("c_short_ratio")
        mic = [m[js] if m is not None else np.nan for m in _known_ic(R, rule, size, v.label_h or h)]
        if not any(np.isfinite(x) and x != 0 for x in mic):
            return None
        panic = R.panic_signals(PANIC)
        return [w if w is None or not panic[i] or not np.isfinite(mic[i]) or mic[i] == 0 else
                (0.85 * _norm(w) + 0.15 * _unit(n, js, float(np.sign(mic[i])))).astype(np.float32) for i, w in enumerate(W)], spec
    raise KeyError(key)


def crowd_mask(R, rule: str, size: int, q: float = 0.9, factor: str = CROWD):
    """v3.24：每個換股日，母池內「投信 60 日累計買超（占股本）」最高 10% 的股票（只用當天以前的資料；缺值不算）。"""
    F = list(R.B.factors)
    if factor not in F:
        return None
    U = R.B.a["U"]
    j = F.index(factor)
    view = R.view(rule, size)
    nn = np.zeros((len(view.members), U.shape[1]), bool)
    for i, m in enumerate(view.members):
        u = np.asarray(U[i, m, j], float)
        ok = u > 0
        if ok.sum() >= 20:
            nn[i, m[ok & (u >= np.quantile(u[ok], q))]] = True
    return nn


_NEWS: dict = {}


def news_arrays(B, lookback: int = 250, window: int = 10, thr: float = 0.05):
    """v3.21：每個換股日每檔股票對「輝達特有報酬」的 β（前 250 日、只用當天以前）＋最近 10 個交易日最大的輝達特有消息方向（|e| ≥ 5%，否則 0）。"""
    key = (id(B), len(B.days), str(B.days[-1]), int(lookback), int(window), float(thr), str(B.meta.get("built")), len(B.sig_pos))      # v3.50.0：門檻、回看天數、資料版本不同就不能共用（RC16 P0-08）
    if key in _NEWS:
        return _NEWS[key]
    while len(_NEWS) >= 2:                                                # v3.40：只留最近兩份（以前沒上限）
        _NEWS.pop(next(iter(_NEWS)))
    from .shock import nvda_news
    nd = nvda_news(B)
    if nd is None:
        return None
    e = nd["e"]
    Rr = pd.DataFrame(np.where(np.abs(np.asarray(B.a["R"], float)) < 0.5, np.asarray(B.a["R"], float), np.nan))
    ee = pd.Series(e.to_numpy())
    Rm = Rr.where(ee.notna(), axis=0)
    mp = int(lookback * 0.5)
    cov = Rm.mul(ee, axis=0).rolling(lookback, min_periods=mp).mean() - Rm.rolling(lookback, min_periods=mp).mean().mul(
        ee.rolling(lookback, min_periods=mp).mean(), axis=0)
    var = ee.rolling(lookback, min_periods=mp).var(ddof=0)
    sp = np.asarray(B.sig_pos, int)
    beta = cov.div(var, axis=0).to_numpy(np.float32)[sp]
    ev = ee.to_numpy()
    sgn = np.zeros(len(sp))
    for i, p in enumerate(sp):
        w = ev[max(0, p - window + 1): p + 1]
        if np.isfinite(w).any() and np.nanmax(np.abs(w)) >= thr:
            sgn[i] = np.sign(w[np.nanargmax(np.abs(w))])
    _NEWS.clear()
    _NEWS[key] = (beta, sgn)
    return _NEWS[key]


def us_off_signals(B, vix_min: float = 25.0, ma: int = 50):
    """v3.18 美股風險關閉（每個換股日）：前一晚費半收盤低於 50 日均線，且 VIX ≥ 25（WORLD＝美國日期 ≤ T−1）。"""
    keys = list(B.meta.get("world_keys") or [])
    if "WORLD" not in B.a or "SOX" not in keys or "VIX" not in keys:
        return None
    Wd = np.asarray(B.a["WORLD"], float)
    sox = pd.Series(Wd[:, keys.index("SOX")]).ffill()
    vix = pd.Series(Wd[:, keys.index("VIX")]).ffill()
    off = ((sox < sox.rolling(ma, min_periods=40).mean()) & (vix >= vix_min)).to_numpy()
    return off[np.asarray(B.sig_pos, int)]


def forward(nav: pd.Series, since: str = SINCE) -> dict:
    """since 起（含）的累積報酬與最大回撤；起點＝since 前一個交易日的淨值。"""
    nav = pd.Series(nav).dropna()
    if nav.empty:
        return {"days": 0}
    k = int(nav.index.searchsorted(pd.Timestamp(since)))
    if k >= len(nav):
        return {"days": 0}
    start = float(nav.iloc[k - 1]) if k > 0 else float(nav.iloc[0])
    f = np.r_[1.0, nav.iloc[k:].to_numpy(float) / start]
    return {"days": len(nav) - k, "ret": float(f[-1] - 1), "mdd": float((f / np.maximum.accumulate(f) - 1).min()),
            "first": str(nav.index[k].date()), "last": str(nav.index[-1].date())}


def verdict(kind: str, days: int, d_ret, d_mdd, need: int = NEED_DAYS) -> tuple[str, str]:
    """(狀態代碼, 中文)；未滿 need 天只顯示目前領先或落後。"""
    if not days or d_ret is None or not np.isfinite(d_ret):
        return "wait", "等待新資料"
    if kind == "return":
        good = d_ret > 0 and d_mdd >= -0.02
    else:
        good = d_mdd >= 0.02 and d_ret >= -0.02
    if days < need:
        return "accum", f"累積中 {days}／{need} 日（目前{'領先' if good else '落後'}）"
    # v3.49.1 R-03：「通過」只是初篩，不是勝出；要換模必須進確認軌（RC11：735 日、QS 檢定、Holm、急跌段閘門）
    return ("pass", "通過初篩（不代表勝出；需進確認軌才可換模）") if good else ("fail", "未通過初篩（移出觀察）")


def evaluate(R, res: dict, since: str = SINCE, need: int = NEED_DAYS) -> dict:
    """每日研究呼叫：每個影子模型 × 期間，比較現行模型（同母池、同權重流程）在 since 之後的表現。"""
    from . import tournament as T
    out = {"since": since, "need": need, "asof": str((res.get("protocol") or {}).get("last_date", "")), "rows": [], "errors": [],
           "basis": "回算：從歷史起點重跑再切出登錄日之後，會帶入登錄前的部位；正式確認只用當日封存的名單（kosto.shadow）"}
    from .shadow import entry, latest_picks
    out["lists"] = {"date": out["asof"], "rows": {}}
    base_cache = {}
    navs: dict = {}
    from .gatekeeper import allowed                                      # v3.51.0（RC17 5.3）登錄表裡沒有、超過上限、例外規格被改的線：不算、不封存，留紀錄
    from .loop import load_registry
    can, out["gate"] = allowed(load_registry(), [it["key"] for it in ITEMS])
    out["errors"] += [f"{x['id']} 擋下：{x['why']}" for x in out["gate"]]
    for it in ITEMS:
        if it["key"] not in can:
            continue
        if it.get("wait_since") and str(it["since"]) > out["asof"]:       # v3.49.1：前瞻起點之前不計算（沒有新資料可比）
            out.setdefault("pending", []).append(it["key"])
            continue
        for h in it["hz"]:
            hb = (res.get("horizons") or {}).get(h)
            if not hb:
                continue
            try:
                rule, size = hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"])
                v = T.variant_of(R, h, T.base_params(R.cfg, h))
                W, _ = R.schedule(rule, size, h, v)
                spec = R.spec(h, v)
                view = R.view(rule, size)
                if h not in base_cache:
                    rb = run(R.B, view, W, spec, start_i=R.first_oos)
                    base_cache[h] = (rb, R.segments(rb).get("dev") or {})
                    out.setdefault("score_ic", {})[h] = score_ic(R, view, W, h)
                rb, db = base_cache[h]
                vv = variant(R, it["key"], h, rule, size, v, W, spec)
                if vv is None:
                    out["errors"].append(f"{it['key']} {h}：資料包缺少需要的因子")
                    continue
                rv = run(R.B, vv[2] if len(vv) > 2 else view, vv[0], vv[1], start_i=R.first_oos)
                navs.setdefault(h, {})[it["key"]] = rv.nav
                vw = vv[2] if len(vv) > 2 else view
                out["lists"]["rows"].setdefault(it["key"], {"since": str(it.get("since", since))})[h] = {**entry(it["key"], latest_picks(R.B, vw, vv[0], vv[1], rv.tranches, R.S)), "days": int(hb.get("days") or R.H(h))}
                dv = R.segments(rv).get("dev") or {}
                si = it.get("since", since)                                # v3.21：新加入的候選從加入之後才算前瞻（黃仁勳事件不算新證據）
                fb, fv = forward(rb.nav, si), forward(rv.nav, si)
                fz = forward(rb.bench, si)
                d_ret = (fv["ret"] - fb["ret"]) if fv.get("days") and fb.get("days") else None
                d_mdd = (fv["mdd"] - fb["mdd"]) if fv.get("days") and fb.get("days") else None
                code, zh = verdict(it["kind"], fv.get("days", 0), d_ret, d_mdd, need)
                out["rows"].append({"key": it["key"], "name": it["name"], "h": h, "kind": it["kind"], "why": it["why"],
                                    "pool": f"{rule}{size}", "days": fv.get("days", 0), "first": fv.get("first"), "last": fv.get("last"),
                                    "ret_var": fv.get("ret"), "ret_base": fb.get("ret"), "ret_0050": fz.get("ret"),
                                    "mdd_var": fv.get("mdd"), "mdd_base": fb.get("mdd"), "d_ret": d_ret, "d_mdd": d_mdd,
                                    "dev_d_excess": (dv.get("excess_cagr") or np.nan) - (db.get("excess_cagr") or np.nan),
                                    "dev_d_mdd": (dv.get("mdd") or np.nan) - (db.get("mdd") or np.nan),
                                    "status": code, "status_zh": zh})
            except Exception as e:  # noqa: BLE001  影子模型失敗不影響每日研究
                out["errors"].append(f"{it['key']} {h}：{e}")
    from .verdicts import multiplicity                                  # v3.49.8 多重試驗：折減夏普與過度擬合機率（歷史歸因）
    for h, z in navs.items():
        try:
            out.setdefault("multi", {})[h] = multiplicity(z, base_cache[h][0].nav, base_cache[h][0].bench)
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"多重試驗 {h}：{e}")
    return out


def score_ic(R, view, W: list, h: str, months: int = 13) -> list[float]:
    """B0 總分的不重疊月 IC（20 日標籤，長線也用月頻，警戒只看排序有沒有持續反向）；最近 months 個，由舊到新。"""
    F, out = R.B.a["FWD"][1], []
    step = max(1, 20 // int(R.cfg["research"]["signal_step"]))
    for i in range(R.S - 1, R.first_oos - 1, -1):
        if W[i] is None or int(R.B.sig_pos[i]) + 21 >= len(R.B.days):
            continue
        for k in range(i, R.first_oos - 1, -step):
            if W[k] is None:
                continue
            f, s = F[k, view.members[k]], view.Z[k] @ W[k]
            ok = np.isfinite(f)
            if ok.sum() >= 30:
                out.append(float(pd.Series(s[ok]).rank().corr(pd.Series(f[ok]).rank())))
            if len(out) >= months:
                break
        break
    return out[::-1]


def factorial(R, res: dict, hz=("mid", "long")) -> dict:
    """v3.49.6 三個固定層的 2³ 消融（開發期、費後、年化對數超額）：同母池、同交易規則，八格各跑一次。
    這是歷史歸因，全部資料都看過 → 只能說明「歷史上誰有貢獻」，不能當換模理由，也不計入前瞻證據。短線與中線共用同一組權重，不重複列。"""
    from .governance import factorial as FX
    from . import tournament as T
    out = {}
    for h in hz:
        hb = (res.get("horizons") or {}).get(h)
        if not hb:
            continue
        rule, size = hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"])
        v = T.variant_of(R, h, T.base_params(R.cfg, h))
        spec, view = R.spec(h, v), R.view(rule, size)

        def value(on):
            w = dataclasses.replace(v, overlay="O" in on, hyp_blend=v.hyp_blend if "P" in on else 0.0, growth_blend=v.growth_blend if "X" in on else 0.0,
                                    anchor=v.anchor if "X" in on else 0.0)
            r = run(R.B, view, R.schedule(rule, size, h, w)[0], spec, start_i=R.first_oos)
            a, b = r.nav.dropna(), r.bench.reindex(r.nav.dropna().index)
            n = max(len(a) - 1, 1)
            return float((np.log(a.iloc[-1] / a.iloc[0]) - np.log(b.iloc[-1] / b.iloc[0])) * 245 / n)
        out[h] = {**FX(value), "pool": f"{rule}{size}"}
    return out
