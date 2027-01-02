"""總表每一項對到哪一段程式（v3.51.0，RC17 8.2 之三）。格式「模組:函式」；行號由 factor_dictionary.py 自動查，函式改名就會失敗。
沒有程式的分兩種：只有想法或缺資料（IDEA）；做過、沒通過、程式已移除，只剩協定（HIST）。"""
import re
from pathlib import Path

R = {}


def put(ref: str, *ids: str) -> None:
    for i in " ".join(ids).split():
        R[i] = ref


put("lines350:weights", "Q_EQ Q16 OPT_EHO")
put("lines350:build", "KX_mix")
put("rc20_daily:LINES", "R20-CORE R20-CK R20-C R20-K R20-NINE R20-DEV R20-OPEN R20-FREE R20-MS R21-B0R R21-CKS R21-DN R22-S R22-SM R22-M R22-L R22-LP R22-B2 R23-M")                     # 3.54.0、3.55.0、3.57.0
put("us/leaders:scores", "US_LEAD US_LMOM US_LDIP US_LSAFE")
put("pulse:panel", "heat5")
put("pulse:focus", "focus3")
put("whole:combine", "expo4")
put("duty:note", "duty5")
put("us/etfview:block", "US8_TREND US8_M1 US8_M2 US8_FIX US8_VOL")
put("place:locate", "place3")
put("scorebook:table", "scorebook")
put("ask:down_days", "downday")
put("signals20:_season", "e_season")
put("rc21_walk:states", "state6")
put("rc21_report:verdict", "gate8")
put("autopilot:drift", "drift3")
put("autopilot:review", "review6")
put("breaker:factor_state", "breaker3")
put("pricetag:of", "cost_swing")
put("signals20:_macro", "macro_margin_cool macro_stage_ok macro_sox_trend macro_no_shock macro_chain_breadth macro_cheap macro_rev_breadth macro_breadth60 macro_index_calm")
put("signals20:_statements", "q_gmstable q_accr q_roic v_fcf q_delever e_epsyoy e_sue")
put("signals20:_rev_window", "e_revreact")
put("rc20_events:surprises", "N_earnings")
put("rc20_events:event_row", "N_supply")
put("signals20:panel_arrays", "n_rev s_resid5 s_resid10 s_absorb s_gapgo s_squeeze s_volfade s_liqup m_sharpe60 m_indrs c_smart20 c_both20 c_both_streak c_quiet c_margcool x_inst_paid x_conc_quiet k_usbad x_accel_firm x_high_calm u_catch u_resid sc_rev sc_flow sc_quiet g_steady g_slope x_grow_cheap l_downbeta")
put("governance:nominal", "PRICE_ALPHA_8 PRICE_ALPHA_5 growth_hyp trend_anchor overlay_rev")
put("composite:combine", "comp_c1c2")
put("compdecide:run", "G1")
put("watch:variant", "RMax sector_cap short_combo trust_crowd us_risk_off nvda_beta nvda_avoid roe_persist")
put("universe:pool_ranks", "KOSTO_pool")
put("seatbook:tilt_weights", "rank_weight")
put("backtest:choose", "dtop_block liquidity label_design no_chase")
put("b1c:exact_limits", "limit_exact")
put("seatbook:seat", "sell_defer")
put("evidence2:caps", "cap55")
put("evidence2:cap_hard", "cap55h")
put("account:plan", "cppi")
put("entry:simulate", "entry_af")
put("plan:trade_plan", "atr_stop")
put("evidence2:tops", "top_decile")
put("b1c:revenue_state", "real_deadline")
put("verdicts:kill", "rule_power")
put("lines350:check_cap", "cross_cap")
put("lines350:rebirth_ok", "rebirth")
put("gauges:dq", "dq_mc")
put("market:tilt_weights", "tilt_0050")
put("optimize:avg_rank_cols", "norm_choice")
put("optimize:fit_sparse", "layer_grid")
put("checkup:candidates", "tsmc_anchor auto_core")
put("beat0050:candidates", "large_pool enhanced_0050 lev_0050 ma200_0050")
put("beat0050:theories", "halloween dual_mom magic graham")
put("egg:market_stage", "mkt_stage")
put("crash:reversal_checklist", "vix_fall limitdown_cnt margin_flush foreign_streak_mkt sox_ma20 deleverage")
put("uslink:study", "index_multi U_m0m4")
put("morning:link_predict", "L_m1 L_m2 L_grp L_stk")
put("xmarket:transmission", "L_group_beta")
put("overnight:live", "night_futures")
put("taifex:quote", "txf_night")
put("morning:fetch_live", "macro")
put("flash:tag_news", "news_theme")
put("news:google_news", "news_tone")
put("news:material_status", "official_ann")
put("impact:event_returns", "event_shock")
put("events:all_events", "earnings_call")
put("r349:contract", "disposal")
put("us/model:score", "US_RS120 US_MOM120x20 US_HIGH252 US_LOWIDIO US_MOM12_1 US_TREND US_REV5 US_LOWVOL US_MAX21 US_MOMVOL US_G1 UM_MOM UM_BAL_REV UM_LEADERS UM_BALANCED UM_HIGH UM_TREND_Q")
put("us/view:round5", "US_R5")
put("us/view:etf_html", "US_etf_rules")
put("etfscore:families_at", "E_mom E_trend E_risk E_inc")
put("app:etf_rank_section", "E_prem")
put("kite:conditions", "kite_w1 kite_w2 kite_o2 kite_b")
put("kite:exit_check", "kite_exit")
put("qrebound:screen", "q_rebound")
put("buffett:score", "bf1 bf2")
put("buffett:fear_states", "bf3")
put("holdcheck:advise", "hold_check")
put("techcard:power_state", "bull_power")
put("phases:consensus", "consensus_days")
put("impact:event_summary", "impact_depth")
put("flash:scan", "flash_moves")
put("diagnose:run", "anomaly")
put("daily_model:features", "dd_score dd_trend dd_setup dd_risk dd_liq dd_sales dd_quality dd_value dd_flow dd_sector dd_etf")
put("bigsmall:classify", "bigsmall")
put("vprofile:value_area", "vprofile")
put("entry:_open_buy", "twap_0915")
put("sectorlog:update", "sector_pit")
put("extra:quarterly", "m0_seg")
put("factors:_f_rev_surprise", "seasonal_rev")
put("research:Research.schedule", "B0 retrain")
put("b1b:make", "B1b")
put("b1c:make", "B1c")
put("governance:nominal", "momentum_anchor")
put("r349:run", "R2p")
put("watch:variant", "R3 EV8 rebound")
put("research:Research.panic_days", "panic")
put("evidence:fixed_family", "EQ4")
put("backtest:run", "top8 hysteresis invvol")
put("checkup:evaluate", "core_mix")
put("verdicts:kill", "kill")
put("capgate:gate", "pilot_cap")
put("sealtime:qualify", "seal_cut")
put("seatbook:score_list", "same_window")
put("capgate:evidence", "phi_gate")
put("vault:pack", "vault")
put("gauges:offsite", "offsite")
put("env:ma_breadth", "breadth")
put("kite:wind_frame", "wind cycle")
put("gapcast:study", "O1 O2 O3 O4 O5 O6")
put("shock:nvda_news", "nvda_news")
put("beat0050:fib_study", "fib")
put("holdcheck:outlook", "outlook")
put("env:env_card", "env_card")
put("facets:positions", "facet_tech", "facet_fund", "facet_chip", "facet_value", "facet_calm")
put("lagwhy:seats", "lag_parts")
put("facets:points", "facet_points")
put("lagwhy:heavy", "market_split")
put("capgate:total", "family_gate")
put("receipts:check", "seal_receipt")
put("techcard:focus_of", "focus")
put("plan:price_fit", "price_fit")
put("egg:money_psych", "money_psych")
put("peers:themes_for", "themes")
put("cyber:TW", "cyber")
put("brief:brief", "brief")
put("note:write", "note")
put("quoteverdict:verdict", "quote_gate")
put("isignal:vwap", "vwap")
RULES = ((re.compile(r"^s_"), "screens:conditions"), (re.compile(r"^(tc_|ts_)"), "techcard:conditions"), (re.compile(r"^is_"), "isignal:events"), (re.compile(r"^drv_"), "uslink:study"), (re.compile(r"^stab_c"), "market:checklist"),
         (re.compile(r"^t_|^f_|^c_|^k_|^g_"), "factors:"))
IDEA = "沒有程式：只有想法或缺資料"
HIST = "試過、沒有採用，程式已移除：協定"
DOCS = Path(__file__).resolve().parents[1] / "docs"


def lookup(k: str, status: str, origin: str) -> str:
    """回傳「模組:函式」、IDEA，或「協定 docs/…（程式已移除）」。"""
    if k in R:
        return R[k]
    for p, v in RULES:
        if p.search(k) and not v.endswith(":"):
            return v
    if status in ("未實作", "資料不足"):
        return IDEA
    v = re.search(r"v(\d+\.\d+(?:\.\d+)?)", origin)                      # 試過、沒通過、程式已移除：指到當時的協定
    d = next((x for x in (f"v{v[1]}_protocol.md", f"v{v[1]}_notes.md", *sorted(q.name for q in DOCS.glob(f"v{v[1]}_*.md"))) if (DOCS / x).is_file()), None) if v else None
    return f"{HIST} docs/{d}" if d else ""
