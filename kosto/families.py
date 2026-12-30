"""因子 → 族的唯一對照表（v3.51.0，RC17 5.3、第二份審查 NEW-P2-07）。歸因、權重表、推估、畫面都查這一張；一個一個寫清楚，不靠字首猜。

以前三個地方各有一套：畫面用字首比對（漏了 t_rmom240），每日歸因把認不得的一律算成籌碼，離線推估又有另一套六族。
結果 Q16、Q-EQ 明明沒有籌碼因子，歸因表卻寫籌碼 7～9%。只影響說明，沒有影響分數與名單。
of() 遇到沒列的代號直接失敗：寧可歸因表做不出來，也不要歸錯。

CONCEPT＝同一族裡的概念標籤（例如 k_paid 屬籌碼，概念是「融資占股本低」）。
SAME＝經濟上是同一件事、只是算法或視窗不同；治理上限（kosto/lines350.py）以群組計算，不能換一個代號就繞過。"""
from __future__ import annotations

ORDER = ("動能", "營收", "估值獲利", "籌碼", "規模與波動")
_T = {
    "動能": "t_mom20 t_mom60 t_mom120x20 t_rs120 t_rev5 t_ma_align t_above_ma60 t_high20 t_high60 t_high252 t_kd t_macd t_rsi_health t_vol_surge t_ind_mom t_bbw t_mom_secrel t_rmom240 g_seg_mom20 g_seg_lag5 g_seg_breadth5 n_smooth n_overnight n_intraday s_resid5 s_resid10 s_absorb s_gapgo s_squeeze s_liqup m_sharpe60 m_indrs u_catch u_resid X_postopen x_high_calm",
    "營收": "f_rev_yoy f_rev_yoy3 f_rev_accel f_rev_streak f_rev_high f_rev_surprise f_rev_rel n_accel_ind n_surp_calm e_revreact sc_rev sc_quiet g_steady g_slope x_accel_firm x_grow_cheap n_rev",
    "估值獲利": "f_ep f_bp f_dy f_roe f_eps_yoy f_pe_self f_dy_rel f_margin_chg f_eps_rev f_garp f_bp_rc11 v_ep_ind v_bp_ind v_dy_ind q_gm_yoy q_om_yoy q_core q_gmstable q_accr q_roic v_fcf q_delever e_epsyoy e_sue e_season N_earnings",
    "籌碼": "c_foreign5 c_foreign20 c_trust5 c_trust20 c_dealer5 c_inst60 c_inst_streak c_margin_chg20 c_short_ratio c_foreign_hold c_inst2y c_trust60 c_fr_high c_foreign20s c_trust20s k_egg k_vp k_hands k_resilience k_mw k_paid k_calm h_conc h_conc_res h_big1000_4w h_big400_4w h_retail_4w h_holders_4w x_crowd c_smart20 c_both20 c_both_streak c_quiet c_margcool x_inst_paid x_conc_quiet k_usbad sc_flow",
    "規模與波動": "t_lowvol t_lowidio t_lowidio_rc11 t_lowbeta_rc11 t_max20 t_limitup20 t_skew60 f_size n_illiq n_turncv s_volfade l_downbeta",
    "連動": "g_us_beta g_us_lead g_asia_lead g_fx_flow",                                             # 停用中，沒有任何一條線給權重
}
FAMILY = {f: k for k, v in _T.items() for f in v.split()}
CONCEPT = {"k_paid": "融資占股本低", "k_calm": "量價不亢奮", "k_hands": "籌碼集中在法人", "k_egg": "雞蛋階段", "k_vp": "價漲量增", "k_mw": "M 頭 W 底", "k_resilience": "逆市韌性", "t_rev5": "短線反轉", "t_rmom240": "扣掉大盤後的動能", "h_conc_res": "大戶集中（扣掉動能、法人、規模）",
           "t_max20": "避開單日暴漲", "t_limitup20": "近期漲停次數", "n_smooth": "漲得平順", "f_eps_yoy": "本益比反推的獲利年增（代理）", "f_roe": "淨值比÷本益比（代理）"}
SAME = {"相對強度": ("t_rs120", "u_resid", "m_indrs"), "中期動能": ("t_mom120x20", "m_sharpe60"), "接近一年新高": ("t_high252", "x_high_calm"), "低特異波動": ("t_lowidio", "t_lowidio_rc11"), "上漲連續性": ("n_smooth",), "隔夜報酬": ("n_overnight",), "日內報酬": ("n_intraday",), "成交衝擊": ("n_illiq", "s_liqup"), "成交量變動": ("n_turncv",)}
GROUP = {f: g for g, fs in SAME.items() for f in fs}


class UnknownFactor(KeyError):
    """代號不在對照表裡。"""

    def __str__(self):
        return f"因子 {self.args[0]} 不在對照表（kosto/families.py），歸因停止；請先補上它屬於哪一族"


def of(code: str) -> str:
    if code not in FAMILY:
        raise UnknownFactor(code)
    return FAMILY[code]


def share(w: dict) -> dict:
    """{族: 占絕對權重的比例}，五族都列。"""
    s = sum(abs(v) for v in w.values()) or 1.0
    out = {k: 0.0 for k in ORDER}
    for f, v in w.items():
        out[of(f)] = out.get(of(f), 0.0) + abs(v) / s
    return out
