"""v3.54.0 新候選訊號（RC20 重新競爭用）。B0 選不到這裡的任何一項；全部另外存在資料包的 N20_U、N20_MACRO。

原則
· 只用當天收盤後看得到的資料：月營收照真正申報期限再下一個交易日、季財報照各類公司的期限、外資持股晚一天、美股用台北前一晚以前收盤的那一場。
· 每一項的方向在這裡先寫死（+1＝數值越大越好），不從結果反推；看不看好，由 kosto/rc20_validate.py 的內外層檢驗決定，可以是零。
· 沒有資料的不算、不用別的東西冒名頂替，寫進 BLOCKED：缺什麼、為什麼不能回填、從哪一天起自動蒐集。
· 產業鏈分組是今天整理的版本，拿去算過去有前視；標 HINDSIGHT，歷史結果不能當晉級理由。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import states as S

THEME_ZH = {"chip": "籌碼", "kosto": "KOSTO 心法", "us": "台美連動", "news": "消息與事件", "chain": "產業供應鏈", "value": "基本面與估值", "growth": "營收成長", "tech": "技術量價", "calm": "低波動與規模"}
THEMES = tuple(THEME_ZH)

# 代號：(主題, 白話名稱, 算法, 資料來源)
SPEC = {
    "s_resid5": ("tech", "5 日超跌（扣掉同業）", "−(5 日報酬 − 同產業中位數)", "日行情"),
    "s_resid10": ("tech", "10 日超跌（扣掉同業）", "−(10 日報酬 − 同產業中位數)", "日行情"),
    "s_absorb": ("tech", "放量收在高檔", "近 5 日平均：量比（對 20 日，取對數、0～2）× 收盤在當天高低點的位置（−1～1）", "日行情"),
    "s_gapgo": ("tech", "跳空後守得住", "近 10 日：跳空 ≥1.5% 而且當天收在開盤價同方向的跳空加總", "日行情"),
    "s_squeeze": ("tech", "壓縮後往上", "(1 − 布林帶寬在 120 日的百分位) × (收盤在帶內的位置 − 0.5)", "日行情"),
    "s_volfade": ("calm", "波動正在縮小", "−ln(5 日波動 ÷ 60 日波動)", "日行情"),
    "s_liqup": ("tech", "流動性正在變好", "−(20 日成交衝擊 ÷ 60 日成交衝擊 − 1)", "日行情"),
    "m_sharpe60": ("tech", "60 日漲得穩（扣近 5 日）", "日報酬平均 ÷ 標準差，第 60 到第 5 日前", "日行情"),
    "m_indrs": ("tech", "同業裡的相對強度", "60 日報酬 − 同產業中位數", "日行情"),
    "c_smart20": ("chip", "外資加投信 20 日買超（占股本）", "兩者淨買超 ÷ 股數，20 日至少 18 日有檔", "三大法人"),
    "c_both20": ("chip", "外資投信同一天都買的天數", "近 20 日兩者同日淨買超的比例", "三大法人"),
    "c_both_streak": ("chip", "外資投信連續同買天數", "兩者同一天都買才算一天；真的 0 中斷，缺檔未知", "三大法人"),
    "c_quiet": ("chip", "法人買、股價還沒動", "法人 20 日買超百分位 − 20 日漲幅百分位", "三大法人、日行情"),
    "c_margcool": ("chip", "融資沒有突然增加", "−(20 日融資變化 − 自己一年平均) ÷ 自己一年標準差", "融資融券"),
    "x_inst_paid": ("chip", "法人買 × 融資低", "兩個百分位相乘", "三大法人、融資融券"),
    "x_conc_quiet": ("chip", "大戶增加、股價還沒動", "集中度變化百分位 − 20 日漲幅百分位", "集保週報、日行情"),
    "k_usbad": ("kosto", "美股大跌隔天的韌性", "費半前晚 ≤−1.5% 的隔天，股票減全市場中位數，120 日平均（至少 3 次）", "日行情、費半"),
    "x_accel_firm": ("kosto", "營收加速 × 逆市韌性", "兩個百分位相乘", "月營收、日行情"),
    "x_high_calm": ("kosto", "接近新高 × 沒有過熱", "兩個百分位相乘", "日行情、融資融券"),
    "u_catch": ("us", "落後費半的補漲空間", "250 日連動係數 × 費半 5 日報酬 − 自己 5 日報酬", "日行情、費半"),
    "u_resid": ("us", "扣掉費半以後的強度", "60 日報酬 − 連動係數 × 費半 60 日報酬", "日行情、費半"),
    "e_revreact": ("news", "營收公布期間的反應", "每月 1 日到營收期限後一個交易日，股票減全市場中位數的累計報酬；期限過後才看得到，用到下次公布", "日行情、月營收期限"),
    "sc_rev": ("chain", "同一段供應鏈的營收加速", "同細產業其他公司的營收加速平均（不含自己）", "月營收、產業鏈分組"),
    "sc_flow": ("chain", "同一段供應鏈的法人買超", "同細產業其他公司的法人 20 日買超平均", "三大法人、產業鏈分組"),
    "sc_quiet": ("chain", "供應鏈營收先動、自己還沒漲", "sc_rev 百分位 − 自己 20 日漲幅百分位", "月營收、日行情、產業鏈分組"),
    "g_steady": ("growth", "營收成長夠不夠穩", "近 12 個月年增率的中位數 ÷ (0.05 + 四分位距)", "月營收"),
    "g_slope": ("growth", "一年營收的趨勢", "近 12 個月累計營收的對數斜率 ÷ 偏離趨勢的幅度", "月營收"),
    "x_grow_cheap": ("growth", "成長而且不貴", "營收加速百分位 × 同業內益本比百分位", "月營收、本益比"),
    "q_gmstable": ("value", "毛利率穩定", "−近 8 季毛利率標準差（至少 6 季）", "季財報"),
    "q_accr": ("value", "獲利有沒有收到現金", "−(近四季淨利 − 營業現金流) ÷ 總資產", "季財報、現金流量表"),
    "q_roic": ("value", "投入資本報酬率", "近四季營業利益 × 0.8 ÷ (權益＋非流動負債)", "季財報、資產負債表"),
    "v_fcf": ("value", "自由現金流殖利率", "近四季（營業＋投資現金流）÷ 市值", "現金流量表、日行情"),
    "q_delever": ("value", "負債比在下降", "一年前的負債比 − 現在的負債比", "資產負債表"),
    "e_epsyoy": ("news", "單季 EPS 比去年同季", "(這一季 − 去年同季) ÷ 股價，只用公布後 20 個交易日、每 5 日減半；不是市場預期", "季財報"),
    "e_sue": ("news", "單季 EPS 意外（季節性）", "(這一季 − 去年同季) ÷ 過去八季這個差的標準差，截在 ±5；公布後 20 個交易日、每 5 日減半。不是市場預期", "季財報"),
    "e_season": ("news", "單季 EPS 意外（和同業比）", "(這一季 − 去年同季) ÷ 股價，再用同產業過去三年已公布的中位數與離散程度標準化（至少 40 件）；公布後 20 日、每 5 日減半。不是市場預期", "季財報"),
    "n_rev": ("news", "月營收年增率跳升", "最新年增率 − 前六份的中位數；不是市場預期", "月營收"),
    "l_downbeta": ("calm", "大盤跌時跌得少", "−只用 0050 下跌日估的 250 日 β", "日行情"),
}
HINDSIGHT = ("sc_rev", "sc_flow", "sc_quiet", "g_seg_mom20", "g_seg_lag5", "g_seg_breadth5", "t_ind_mom", "t_mom_secrel", "f_rev_rel", "n_accel_ind", "v_ep_ind", "v_bp_ind", "v_dy_ind", "s_resid5", "s_resid10", "m_indrs", "x_grow_cheap")

# 規格書要、但現在沒有「當時看得到」資料的訊號。不拿別的代替，不填 0。
BLOCKED = [
    {"id": "N_earnings", "theme": "news", "what": "公告 EPS 對當時市場共識的意外", "lack": "沒有公告前最後一份有時間的共識快照", "why": "現在抓得到的是最新版共識，拿去算過去就是偷看", "collect": "沒有合格的免費來源；可以自己匯入 data/import/consensus.csv，程式會蓋上第一次看到的時間（kosto/rc20_events.py）", "need": "同市場同業至少 40 件已公布事件，約 4～6 季"},
    {"id": "N_supply", "theme": "news", "what": "美國客戶財測、訂單、出口管制對台灣供應商", "lack": "沒有事件前就揭露的客戶營收占比，也沒有歷史事件的收件時間", "why": "今天整理的供應鏈占比用在過去有前視", "collect": "重大訊息與美股公告從 2026-12 起逐筆存首次收件時間（kosto/firstseen.py）", "need": "30 個獨立事件群"},
    {"id": "news_tone", "theme": "news", "what": "新聞情緒斜率", "lack": "沒有逐篇首見時間與固定版本的分類器", "why": "語言模型可能看過事件後的內容", "collect": "只存標題、來源、首見時間與分類器版本；不給分", "need": "120 個交易日再評估"},
    {"id": "ofi", "theme": "tech", "what": "委託單流不平衡（OFI）", "lack": "沒有逐筆委託簿", "why": "公開行情只有五檔快照，沒有歷史", "collect": "無免費合格來源；要付費授權", "need": "使用者決定是否採購"},
    {"id": "intraday5", "theme": "tech", "what": "開盤 09:05 以後的量價", "lack": "沒有歷史分鐘行情", "why": "NO_INTRADAY_TEST：不能證明買得到", "collect": "App 開著時的盤中紀錄（報價稽核檔）", "need": "五個完整交易日通過稽核後開始累積"},
    {"id": "eps_revision", "theme": "value", "what": "分析師 EPS 上修幅度", "lack": "沒有歷史修正紀錄", "why": "同 N_earnings", "collect": "同一份共識快照逐日相減", "need": "60 個交易日有兩份以上快照"},
    {"id": "ev_ebitda", "theme": "value", "what": "EV/EBITDA", "lack": "彙總表沒有折舊攤銷與現金餘額", "why": "不能用別的欄位硬湊", "collect": "沒有合格的免費彙總來源", "need": "使用者決定是否採購"},
    {"id": "buyback", "theme": "value", "what": "淨回購率與負債改善", "lack": "沒有庫藏股執行與負債歷史", "why": "公告只有計畫、沒有逐日執行", "collect": "重大訊息的庫藏股公告從 2026-12 起存", "need": "8 季"},
    {"id": "fin_first", "theme": "growth", "what": "月營收與季財報的初版", "lack": "2026-12-24 以前只有最新版", "why": "事後更正不會標示", "collect": "每次收件存版次（kosto/firstseen.py）", "need": "12 個月"},
]
MACRO = {  # 大盤層級：數值越大＝環境越好。只拿來決定「投入多少」，不改變個股排名
    "chip": ("margin_cool", "全市場融資 20 日沒有快速增加"), "kosto": ("stage_ok", "大盤階段沒有過熱或轉弱"), "us": ("sox_trend", "費半站在 100 日均線上"), "news": ("no_shock", "近 10 日沒有輝達或費半的重大利空"),
    "chain": ("chain_breadth", "60 日報酬為正的產業鏈比例"), "value": ("cheap", "全市場益本比中位數在自己三年裡的位置"), "growth": ("rev_breadth", "近 3 月營收年增為正而且加速的公司比例"), "tech": ("breadth60", "站上季線的股票比例"), "calm": ("index_calm", "0050 的 20 日波動不高")}


def theme_of(code: str) -> str:
    """因子屬於哪一個主題（九選一）。沒列出來直接失敗，不猜。"""
    if code in SPEC:
        return SPEC[code][0]
    if code in _OLD:
        return _OLD[code]
    raise KeyError(f"因子 {code} 沒有指定主題（kosto/signals20.py）")


_OLD = {f: t for t, fs in {
    "chip": "c_foreign5 c_foreign20 c_trust5 c_trust20 c_dealer5 c_inst60 c_inst_streak c_margin_chg20 c_short_ratio c_foreign_hold c_inst2y c_trust60 c_fr_high c_foreign20s c_trust20s h_conc h_conc_res h_big1000_4w h_big400_4w h_retail_4w h_holders_4w x_crowd",
    "kosto": "k_egg k_vp k_hands k_resilience k_mw k_paid k_calm",
    "us": "g_us_beta g_us_lead g_asia_lead g_fx_flow X_postopen",
    "news": "f_rev_surprise n_surp_calm N_earnings",
    "chain": "g_seg_mom20 g_seg_lag5 g_seg_breadth5 t_ind_mom",
    "value": "f_ep f_bp f_dy f_roe f_eps_yoy f_pe_self f_dy_rel f_margin_chg f_eps_rev f_garp f_bp_rc11 v_ep_ind v_bp_ind v_dy_ind q_gm_yoy q_om_yoy q_core",
    "growth": "f_rev_yoy f_rev_yoy3 f_rev_accel f_rev_streak f_rev_high f_rev_rel n_accel_ind",
    "tech": "t_mom20 t_mom60 t_mom120x20 t_rs120 t_rev5 t_ma_align t_above_ma60 t_high20 t_high60 t_high252 t_kd t_macd t_rsi_health t_vol_surge t_bbw t_mom_secrel t_rmom240 n_smooth n_overnight n_intraday n_illiq n_turncv",
    "calm": "t_lowvol t_lowidio t_lowidio_rc11 t_lowbeta_rc11 t_max20 t_limitup20 t_skew60 f_size"}.items() for f in fs.split()}


# ------------------------------------------------------------------ 計算
def _pct(x: np.ndarray, elig: np.ndarray) -> np.ndarray:
    from .universe import _pct as p
    return p(x, elig)


def _med(a: np.ndarray) -> np.ndarray:
    """每一列的中位數；整列都缺＝缺（不發警告）。"""
    return pd.DataFrame(a).median(axis=1).to_numpy(float)


def _med_rel(x: pd.DataFrame, code: np.ndarray, min_n: int = 5) -> np.ndarray:
    """減同產業當天中位數；同業不到 min_n 檔有值 → 減全市場中位數。"""
    v = x.to_numpy(float)
    out = v - _med(np.where(np.isfinite(v), v, np.nan))[:, None]
    for s in np.unique(code):
        j = np.flatnonzero(code == s)
        g = v[:, j]
        n = np.isfinite(g).sum(1)
        m = _med(g)
        ok = n >= min_n
        out[np.ix_(ok, j)] = g[ok] - m[ok, None]
    return out


def _beta(r: np.ndarray, m: np.ndarray, n: int, need: int, only: np.ndarray | None = None) -> np.ndarray:
    """滾動 β：r[D, N] 對 m[D]。only＝只用這些日子（例如 0050 下跌日）。"""
    use = np.isfinite(r) & np.isfinite(m)[:, None]
    if only is not None:
        use &= only[:, None]
    mm = np.where(use, np.nan_to_num(m)[:, None], 0.0)
    rr = np.where(use, np.nan_to_num(r), 0.0)
    k = S._roll(use.astype(float), n)
    sx, sy, sxy, sxx = S._roll(mm, n), S._roll(rr, n), S._roll(mm * rr, n), S._roll(mm * mm, n)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = sxx / k - (sx / k) ** 2
        return np.where((k >= need) & (v > 1e-12), (sxy / k - sx * sy / k ** 2) / v, np.nan)


def _quarter_tables(P, q, tabs: dict) -> dict:
    """季表 → 每個換股日看得到的值（依公司類別的申報期限，下一個交易日才用；最多用 200 天）。"""
    from .extra import company_kind, report_due
    from .panel import day_after_deadline
    N, out = len(P.tickers), {}
    day, kind = P.dates[np.asarray(q)], company_kind(P)
    for nm, t in tabs.items():
        o = np.full((len(q), N), np.nan)
        for k in t.index:
            y, s = divmod(int(k), 10)
            v0 = t.loc[k].to_numpy(float)
            for who, due in report_due(y, s).items():
                m = kind == who
                if m.any():
                    r = np.flatnonzero((day >= day_after_deadline(P.dates, due)) & (day <= due + pd.Timedelta(days=200)))
                    v = np.where(m, v0, np.nan)
                    o[r] = np.where(np.isfinite(v), v, o[r])
        out[nm] = o
    return out


def _rev_window(P, ret: np.ndarray, trad: np.ndarray) -> np.ndarray:
    """營收公布期間的反應 [D, N]：每月第一個交易日到（期限後第一個交易日）收盤的超額累計；看得到以後一直用到下一次。"""
    from .panel import day_after_deadline
    from .sources.official import revenue_due
    D, N = ret.shape
    x = np.where(trad, ret, np.nan)
    ab = np.nan_to_num(x - _med(x)[:, None])
    cum = np.vstack([np.zeros((1, N)), np.cumsum(ab, axis=0)])
    out = np.full((D, N), np.nan)
    d = P.dates
    for p in pd.period_range(d[0], d[-1], freq="M"):
        ym = (p - 1).year * 100 + (p - 1).month
        a = int(np.searchsorted(d, p.start_time))
        e = int(np.searchsorted(d, day_after_deadline(d, revenue_due(ym))))
        if a >= D or e >= D or e <= a:
            continue
        out[e:] = np.where(trad[a:e + 1].sum(0) >= 3, cum[e + 1] - cum[a], np.nan)          # 後面的月份會再蓋掉
    return out


def panel_arrays(P, ctx, cx: dict, xf: dict, sig_idx, elig, universe: dict) -> tuple[dict, dict, dict]:
    """回傳 ({因子: [期, 檔]}, {主題: [期]}, 說明)。cx＝修正基準 B1c 的原值；xf＝集保與同業估值；universe＝B0 的原值（只取日行情類）。"""
    import copy

    from .factors import Ctx, _seg_loo, _yoy
    from .panel import revenue_daily
    q, f = np.asarray(sig_idx), {}
    trad = P["tradable"].to_numpy(bool)
    ret = np.where(trad, P["ret"].to_numpy(float), np.nan)
    D, N = ret.shape
    dates = P.dates
    frame = lambda a: pd.DataFrame(a, index=dates, columns=P.tickers)                                    # noqa: E731
    at = lambda a: (a.to_numpy(float) if hasattr(a, "to_numpy") else np.asarray(a, float))[q]             # noqa: E731
    sec = np.unique(P.info["sector"].astype(str).reindex(P.tickers).fillna("NA").to_numpy() if P.info is not None else np.array(["NA"] * N), return_inverse=True)[1]
    pc = lambda a: _pct(a, elig)                                                                         # noqa: E731
    with np.errstate(all="ignore"):
        # ---- 技術量價
        for n in (5, 10):
            f[f"s_resid{n}"] = -_med_rel(ctx.mom(n).iloc[q].astype(float), sec)
        f["m_indrs"] = _med_rel(ctx.mom(60).iloc[q].astype(float), sec)
        hi, lo, cl = (P[k].to_numpy(float) for k in ("high", "low", "close"))
        rng = hi - lo
        clv = np.where(rng > 0, ((cl - lo) - (hi - cl)) / np.where(rng > 0, rng, np.nan), 0.0)
        av = np.clip(np.log(np.where(trad, P["volume"].to_numpy(float), np.nan) / ctx.vma(20).to_numpy(float)), 0, 2)
        f["s_absorb"] = at(frame(np.where(trad, clv * av, np.nan)).rolling(5, min_periods=4).mean())
        gap, oc = P["gap"].to_numpy(float), P["oc"].to_numpy(float)
        go = np.where((np.abs(gap) >= .015) & (np.sign(gap) == np.sign(oc)), gap, 0.0)
        f["s_gapgo"] = at(frame(np.where(trad, np.nan_to_num(go), np.nan)).rolling(10, min_periods=8).sum())
        del hi, lo, cl, rng, clv, av, gap, oc, go
        a, ma, sd = ctx.adj.astype(float), ctx.ma(20).astype(float), None
        sd = a.rolling(20, min_periods=16).std()
        wid = (sd / ma)
        wrank = np.full((len(q), N), np.nan)
        W = wid.to_numpy(np.float32)
        for i, t in enumerate(q):                                                                         # 只在換股日算 120 日百分位，不留整張日表
            z = W[max(0, t - 119): t + 1]
            ok = np.isfinite(z)
            wrank[i] = np.where(ok.sum(0) >= 80, ((z <= z[-1]) & ok).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
        f["s_squeeze"] = (1 - wrank) * (at((a - ma) / (4 * sd.where(sd > 0))).clip(-.5, .5))
        del wid, W, wrank, sd
        rt = frame(ret)
        s5, s60 = rt.rolling(5, min_periods=4).std(), rt.rolling(60, min_periods=48).std()
        f["s_volfade"] = -np.log(at(s5 / s60.where(s60 > 0)))
        amt = np.where(trad, P["amount"].to_numpy(float), np.nan)
        ill = frame(np.where(amt > 0, np.abs(ret) / np.where(amt > 0, amt, np.nan), np.nan))
        f["s_liqup"] = -(at(ill.rolling(20, min_periods=16).mean() / ill.rolling(60, min_periods=48).mean()) - 1)
        del ill, amt, s5, s60
        sh55 = rt.shift(5).rolling(55, min_periods=44)
        f["m_sharpe60"] = at(sh55.mean() / sh55.std())
        # ---- 籌碼（從原始列重算：缺檔＝未知，不是 0）
        files, rows = getattr(P, "src_files", None) or {}, getattr(P, "src_rows", None) or {}
        boards = P.info["board"].astype(str).reindex(P.tickers).to_numpy() if P.info is not None and "board" in P.info else np.array(["TWSE"] * N)
        fi, fm = (S.file_state(files.get(k), dates, P.tickers, boards) for k in ("institutional", "margin"))
        seen = rows["institutional"].to_numpy(bool) if rows.get("institutional") is not None else np.zeros((D, N), bool)
        ist = S.inst_state(seen, fi)
        fo, tr = (S.values(P[k].to_numpy(float), ist, trad) for k in ("foreign", "trust"))
        shr = P["shares"].to_numpy(float)
        shr = np.where(shr > 0, shr, np.nan)
        smart = S.total(fo + tr, 20, 18)[0] / shr
        f["c_smart20"] = smart[q]
        both = np.where(np.isfinite(fo) & np.isfinite(tr), ((fo > 0) & (tr > 0)).astype(float), np.nan)
        k20 = S.total(np.where(np.isfinite(both), 1.0, np.nan), 20, 18)[0]
        f["c_both20"] = (S.total(both, 20, 18)[0] / k20)[q]
        f["c_both_streak"] = np.clip(S.streak(np.where(np.isfinite(both), np.where(both > 0, 1.0, 0.0), np.nan)), 0, 10)[q]
        mom20 = at(ctx.mom(20))
        f["c_quiet"] = pc(f["c_smart20"]) - pc(mom20)
        raw = P["mbal_raw"].to_numpy(float) if P.has("mbal_raw") else np.full((D, N), np.nan)
        mst, _ = S.margin_state(raw, fm)
        from .b1c import share_factor
        F, _u = share_factor(P)
        dm = frame(S.endpoint(raw, mst, 20, F) * 1000 / shr)
        mu, sg = dm.rolling(250, min_periods=120).mean(), dm.rolling(250, min_periods=120).std()
        f["c_margcool"] = -at((dm - mu) / sg.where(sg > 0))
        mtot = np.nansum(np.where(mst == S.OK, raw * np.nan_to_num(P["close"].astype(float).ffill().to_numpy()), 0.0), axis=1)          # 全市場融資金額（張 × 價 × 千；只看變化）
        del dm, mu, sg, raw, F, seen
        f["x_inst_paid"] = pc(f["c_smart20"]) * pc(cx["k_paid"])
        f["x_conc_quiet"] = pc(xf["h_conc"]) - pc(mom20) if "h_conc" in xf else np.full((len(q), N), np.nan)
        # ---- 台美與 KOSTO
        w = P.world if P.world is not None else pd.DataFrame(index=dates)
        chg = {k: (w[k].astype(float) / w[k].astype(float).shift(1) - 1).to_numpy() if k in w else np.full(D, np.nan) for k in ("SOX", "NVDA", "IXIC")}
        med = np.nan_to_num(_med(ret))
        bad = np.nan_to_num(chg["SOX"], nan=0.0) <= -.015
        nb, sb = S._roll((np.isfinite(ret) & bad[:, None]).astype(float), 120), S._roll(np.where(bad[:, None], np.nan_to_num(ret - med[:, None]), 0.0), 120)
        f["k_usbad"] = np.where(nb >= 3, sb / np.maximum(nb, 1), np.nan)[q]
        del nb, sb
        beta = _beta(ret, chg["SOX"], 250, 120)[q]
        cum = lambda n: (w["SOX"].astype(float) / w["SOX"].astype(float).shift(n) - 1).to_numpy()[q, None] if "SOX" in w else np.full((len(q), 1), np.nan)          # noqa: E731
        f["u_catch"], f["u_resid"] = beta * cum(5) - at(ctx.mom(5)), at(ctx.mom(60)) - beta * cum(60)
        b0 = P.bench.reindex(dates).fillna(0).to_numpy(float) if P.bench is not None else np.zeros(D)
        f["l_downbeta"] = -_beta(ret, b0, 250, 60, only=b0 < 0)[q]
        # ---- 營收、財報、事件
        P2 = copy.copy(P)
        P2.rev_exact = True
        accel = revenue_daily(P2, lambda r: _yoy(r, 3) - _yoy(r, 12)).astype(float)

        def steady(r):
            y = _yoy(r, 1)
            g = y.rolling(12, min_periods=12)
            return g.median() / (.05 + g.quantile(.75) - g.quantile(.25))

        def slope(r):
            z = np.log(r.rolling(12, min_periods=12).sum().where(lambda v: v > 0)).to_numpy(float)
            t = np.arange(12) - 5.5
            out = np.full_like(z, np.nan)
            for i in range(11, len(z)):
                y = z[i - 11: i + 1]
                b = (t[:, None] * y).sum(0) / (t ** 2).sum()
                e = y - y.mean(0) - b * t[:, None]
                out[i] = b / (.002 + np.sqrt((e ** 2).mean(0)))
            return pd.DataFrame(out, index=r.index, columns=r.columns)
        f["g_steady"], f["g_slope"] = at(revenue_daily(P2, steady)), at(revenue_daily(P2, slope))
        yoy3 = at(revenue_daily(P2, lambda r: _yoy(r, 3)))
        f["n_rev"] = at(revenue_daily(P2, lambda r: _yoy(r, 1) - _yoy(r, 1).shift(1).rolling(6, min_periods=5).median()))
        f["e_revreact"] = _rev_window(P, np.nan_to_num(ret), trad)[q]
        c2 = Ctx(P)
        for k in ("chain_segments", "chain_groups"):
            if k in ctx._c:
                c2._c[k] = ctx._c[k]
        live = S._roll(np.nan_to_num(np.asarray(trad, float)), 20) > 0                                  # v3.55.0（截斷未來重建抓到的）同業平均只算「那時候已經掛牌、最近 20 天有交易」的公司；以前會把之後才上市的公司的舊營收也算進去
        f["sc_rev"] = at(_seg_loo(c2, accel.where(live)))
        f["sc_flow"] = at(_seg_loo(c2, frame(smart)))
        f["sc_quiet"] = pc(f["sc_rev"]) - pc(mom20)
        acc = accel.to_numpy(float)[q]
        f["x_accel_firm"] = pc(acc) * pc(np.asarray(universe["k_resilience"], float))
        f["x_high_calm"] = pc(np.asarray(universe["t_high252"], float)) * pc(cx["k_calm"])
        f["x_grow_cheap"] = pc(acc) * pc(xf["v_ep_ind"]) if "v_ep_ind" in xf else np.full((len(q), N), np.nan)
        f |= _statements(P, q, len(P.tickers))
        macro = _macro(P, ctx, q, elig, mtot, chg, yoy3, acc, cx, b0, w)
    f = {k: np.where(np.isfinite(f[k]), f[k], np.nan) for k in SPEC}
    cover = {k: float((np.isfinite(v[-1]) & elig[-1]).sum() / max(elig[-1].sum(), 1)) for k, v in f.items()}
    first = {k: next((str(dates[q[i]].date()) for i in range(len(q)) if (np.isfinite(v[i]) & elig[i]).sum() >= .5 * max(elig[i].sum(), 1)), None) for k, v in f.items()}
    return f, macro, {"names": {k: v[1] for k, v in SPEC.items()}, "theme": {k: v[0] for k, v in SPEC.items()}, "cover_last": cover, "first_half_covered": first, "macro": {k: {"id": v[0], "zh": v[1]} for k, v in MACRO.items()}, "hindsight": list(HINDSIGHT)}


def _single(w: pd.DataFrame) -> pd.DataFrame:
    """今年累計 → 單季；前一季缺就不算。"""
    d = w.copy()
    for k in w.index:
        if k % 10 > 1:
            d.loc[k] = w.loc[k] - w.loc[k - 1] if (k - 1) in w.index else np.nan
    return d


def _ttm(w: pd.DataFrame) -> pd.DataFrame:
    """今年累計 → 近四季：今年累計＋去年全年−去年同期累計。缺任何一塊就不算。"""
    d = pd.DataFrame(np.nan, index=w.index, columns=w.columns)
    for k in w.index:
        y, s = divmod(int(k), 10)
        if s == 4:
            d.loc[k] = w.loc[k]
        elif {(y - 1) * 10 + 4, (y - 1) * 10 + s} <= set(w.index):
            d.loc[k] = w.loc[k] + w.loc[(y - 1) * 10 + 4] - w.loc[(y - 1) * 10 + s]
    return d


def _season(P, d: pd.DataFrame) -> pd.DataFrame:
    """[季, 檔] 季節意外的標準分數 ÷6：u＝(這一季 − 去年同季) ÷ 期限前股價；和同產業過去三年已經公布的 u 比（中位數、MAD，至少 40 件），截在 ±3。"""
    from .extra import report_due
    from .rc20_events import NEED
    px, dates = P["close"].astype(float).ffill(), P.dates
    sec = P.info["sector"].astype(str).reindex(P.tickers).fillna("NA").to_numpy() if getattr(P, "info", None) is not None and "sector" in P.info else np.array(["NA"] * len(P.tickers))
    u = pd.DataFrame(np.nan, index=d.index, columns=d.columns)
    for k in d.index:
        i = int(np.searchsorted(dates, min(report_due(*divmod(int(k), 10)).values()))) - 1
        if 0 <= i < len(dates):
            p = px.iloc[i].reindex(P.tickers).to_numpy(float)
            u.loc[k] = d.loc[k].to_numpy(float) / np.where(p > 0, p, np.nan)
    U, out = u.to_numpy(float), np.full(u.shape, np.nan)
    for r, k in enumerate(u.index):
        old = [n for n, x in enumerate(u.index) if x < k and x >= k - 30]                                                       # 前十二季
        for g in np.unique(sec):
            c = sec == g
            h = U[old][:, c]
            h = h[np.isfinite(h)]
            if len(h) < NEED:
                continue
            m = np.median(h)
            mad = np.median(np.abs(h - m))
            if mad > 0:
                out[r, c] = np.clip((U[r, c] - m) / (1.4826 * mad), -3, 3) / 6
    return pd.DataFrame(out, index=u.index, columns=u.columns)


def _statements(P, q, N: int) -> dict:
    """季財報五項＋毛利率穩定＋單季 EPS 年增。沒有資料的整欄缺值，開始蒐集以後自己會有。"""
    from .extra import report_due
    tk, out = [str(x) for x in P.tickers], {k: np.full((len(q), N), np.nan) for k in ("q_gmstable", "q_accr", "q_roic", "v_fcf", "q_delever", "e_epsyoy", "e_sue", "e_season")}

    def wide(t, c):
        return t.drop_duplicates(["yq", "ticker"], keep="last").pivot(index="yq", columns="ticker", values=c).reindex(columns=tk).sort_index().astype(float) if t is not None and len(t) and c in t else None
    fin, bs = getattr(P, "fin", None), getattr(P, "bs", None)
    g_, r_, op, net, eps = (wide(fin, c) for c in ("gross", "revenue", "op", "net", "eps"))
    if g_ is not None and r_ is not None:
        a, b = _single(g_), _single(r_)
        out["q_gmstable"] = _quarter_tables(P, q, {"x": -(a / b.where(b > 0)).rolling(8, min_periods=6).std()})["x"]
    if eps is not None:
        e = _single(eps)
        d = pd.DataFrame({k: e.loc[k] - e.loc[k - 10] if (k - 10) in e.index else pd.Series(np.nan, index=e.columns) for k in e.index}).T
        v = _quarter_tables(P, q, {"x": d})["x"]
        dates, px = P.dates, P["close"].astype(float).ffill().to_numpy()[q]
        from .panel import day_after_deadline
        due = sorted({int(np.searchsorted(dates, day_after_deadline(dates, x))) for k in d.index for x in report_due(*divmod(int(k), 10)).values()})
        age = np.array([min((t - x for x in due if x <= t), default=999) for t in q])                                        # 距離最近一次「一定看得到」過了幾個交易日
        live = np.where((age <= 19), 2.0 ** (-age / 5), np.nan)[:, None]
        out["e_epsyoy"] = v / np.where(px > 0, px, np.nan) * live
        # v3.55.0（RC21）：沒有市場共識時的兩個替代品，名字和真共識分開
        sd = d.rolling(8, min_periods=6).std().shift(1)                                                                      # 只用這一季以前的八季
        out["e_sue"] = _quarter_tables(P, q, {"x": (d / sd.where(sd > 0)).clip(-5, 5)})["x"] * live
        out["e_season"] = _season(P, d) if len(d) else out["e_season"]
        out["e_season"] = _quarter_tables(P, q, {"x": out["e_season"]})["x"] * live if isinstance(out["e_season"], pd.DataFrame) else out["e_season"]
    as_, li, eq, nc, cfo, cfi = (wide(bs, c) for c in ("assets", "liab", "equity", "ncl", "cfo", "cfi"))
    tabs = {}
    if as_ is not None and li is not None:
        lev = li / as_.where(as_ > 0)
        tabs["q_delever"] = pd.DataFrame({k: lev.loc[k - 10] - lev.loc[k] if (k - 10) in lev.index else pd.Series(np.nan, index=lev.columns) for k in lev.index}).T
    if cfo is not None and net is not None and as_ is not None:
        tabs["q_accr"] = -(_ttm(net) - _ttm(cfo)) / as_.where(as_ > 0)
    if op is not None and eq is not None and nc is not None:
        ic = eq + nc.fillna(0)
        tabs["q_roic"] = .8 * _ttm(op) / ic.where(ic > 0)
    if cfo is not None and cfi is not None:
        tabs["v_fcf"] = _ttm(cfo) + _ttm(cfi)
    if tabs:
        from .extra import company_kind
        z = _quarter_tables(P, q, tabs)
        fi = company_kind(P) == "金控"
        sec = P.info["sector"].astype(str).reindex(P.tickers).fillna("").to_numpy() if getattr(P, "info", None) is not None and "sector" in P.info else np.array([""] * N)
        fi |= np.array(["金融" in x or "保險" in x for x in sec])                                                             # v3.55.0：金融保險業的資產負債表沒有流動／非流動之分，四個比率都不算（RC21）
        for k in z:
            z[k][:, fi] = np.nan
        if "v_fcf" in z:
            m = P["mcap"].to_numpy(float)[q]
            z["v_fcf"] = z["v_fcf"] / np.where(m > 0, m, np.nan)
        out |= z
    return out


def _macro(P, ctx, q, elig, mtot, chg, yoy3, acc, cx, b0, w) -> dict:
    """九個大盤層級的指標，全部朝「越大越好」。"""
    from .kostolany import market_regime
    D = len(P.dates)
    m = pd.Series(np.where(mtot > 0, mtot, np.nan)).ffill(limit=5)
    out = {"chip": -(m / m.shift(20) - 1).to_numpy()[q]}
    from .config import STAGES
    soft = {"A1": 1.0, "A2": 1.0, "A3": .6, "B1": .5, "B2": .4, "B3": 1.0}
    st = market_regime(ctx)["stage"].astype(str).to_numpy()[q]
    out["kosto"] = np.array([soft.get(x, np.nan) if x in STAGES else np.nan for x in st])
    sox = w["SOX"].astype(float) if "SOX" in w else pd.Series(np.nan, index=P.dates)
    out["us"] = (sox / sox.rolling(100, min_periods=80).mean() - 1).to_numpy()[q]
    e = np.nanmin(np.stack([np.nan_to_num(chg["NVDA"], nan=0.0) - np.nan_to_num(chg["SOX"], nan=0.0), np.nan_to_num(chg["SOX"], nan=0.0)]), axis=0)
    out["news"] = pd.Series(e).rolling(10, min_periods=1).min().to_numpy()[q]
    from .factors import chain_groups
    g = ctx.get("chain_groups", lambda: chain_groups(P)).to_numpy()
    m60 = ctx.mom(60).to_numpy(float)[q]
    out["chain"] = np.array([np.mean([np.nanmedian(r[g == k]) > 0 for k in np.unique(g) if (np.isfinite(r) & (g == k)).sum() >= 3] or [np.nan]) for r in m60])
    ep = np.array([np.nanmedian(x[e_ & np.isfinite(x)]) if (e_ & np.isfinite(x)).any() else np.nan for x, e_ in zip(np.where(np.isfinite(cx["f_ep"]) & (cx["f_ep"] > 0), cx["f_ep"], np.nan), elig)])
    out["value"] = np.array([np.nan if i < 26 or not np.isfinite(ep[i]) else np.nanmean(ep[max(0, i - 150): i + 1] <= ep[i]) for i in range(len(q))])
    k = np.isfinite(yoy3) & np.isfinite(acc) & elig
    out["growth"] = np.where(k.sum(1) >= 30, ((yoy3 > 0) & (acc > 0) & k).sum(1) / np.maximum(k.sum(1), 1), np.nan)
    up = (ctx.adj > ctx.ma(60)).to_numpy()[q]
    out["tech"] = (up & elig).sum(1) / np.maximum(elig.sum(1), 1)
    out["calm"] = -pd.Series(b0).rolling(20, min_periods=15).std().to_numpy()[q]
    assert D and set(out) == set(MACRO)
    return {k: np.asarray(v, float) for k, v in out.items()}
