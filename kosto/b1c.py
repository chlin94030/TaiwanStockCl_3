"""v3.49.8 修正基準 B1c（RC15 第 8、13、14 頁；3.49.8 規格 2.1、2.3）。模型、檔數、交易規則和 B0 相同，只把輸入、標籤、成交判斷改正；B0 一個位元都不動。

B1b（3.49.7）只換了兩個母池名次和籌碼轉移一欄，而且讀到的已經是補過值的面板。B1c 從原始列重新做：
 1 母池    融資資格看每天的信用交易清單；停止信用交易的不進正式排名；法人兩年累計看真的有檔案的日子。
 2 籌碼欄  外資、投信、自營、三大法人的 5／20／60 日與兩年累計、連買天數、融資增減、券資比、籌碼轉移、已付清、不追熱門、雞蛋階段分數。
           分子分母用同一組日期（20 日至少 18 日）；融資兩端都要真的有資料；缺檔＝未知，不是 0。
 3 估值欄  虧損要有財報每股盈餘佐證才排最後；本益比空白但原因不明＝未報（中性）；淨值為負排最後。
 4 公布時點 月營收與財報用當年真正的申報期限、再下一個交易日才用（2019、2020、2024、2027 年 1 月營收展延到 2/15；2026 年起保險業與金控到 15 日；金控、金融保險業、KY 的財報期限較晚）；
           外資持股比率晚一個交易日用（v3.49.9）。
 5 標籤    出場日跌停或沒有成交 → 之後第一個能賣的開盤；進場日買不到 → 沒有標籤。每一檔另記「哪一天才知道結果」，估權重時只用截止日以前已經知道的（v3.50.0，RC16 P0-02）。
 6 估計    因子歷史較短的日子略過，不當成 IC＝0；IC 用因子與報酬都有值的股票重新排名（v3.50.0，RC16 P0-04）。
 7 漲跌停  用升降單位算出的真正漲跌停價，不用 ±9.5% 近似。
 8 閘門    因來源缺件而沒有值的因子，權重合計超過兩成的股票，不新買（留在觀察區）。來源＝法人、融資、估值、月營收（v3.50.0 補上，RC16 P0-05）；一個因子用到兩個來源只計一次。
waterfall() 一次只多改一項，列出每一步換掉幾檔、開發期／歷史留出期差多少。歷史結果是研究歸因；新證據只從 SINCE 起的每日封存算起。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import states as S
from .b1b import rank_monthly, share_factor  # noqa: F401
from .universe import _pct

SINCE = "2026-12-28"                                                # 12/25 休市；登錄後第一個交易日
MIN_INST, GATE = 250, 0.20
AGE = ((120, 249), (250, 499), (500, None))
LOSS, NEG, UNREPORTED, UNCLEAR = 1, 3, 2, 4                          # 與 b1b.roe_state 同碼，多一個 UNCLEAR＝本益比空白但沒有財報佐證
CHIP_INST = ("c_foreign5", "c_foreign20", "c_trust5", "c_trust20", "c_dealer5", "c_inst60", "c_inst_streak", "c_inst2y", "c_trust60", "c_foreign20s", "c_trust20s")
CHIP_MARGIN = ("c_margin_chg20", "c_short_ratio", "k_hands", "k_paid", "k_calm", "k_egg")
VALUE = ("f_ep", "f_roe", "f_bp")
REVENUE = ("f_rev_yoy", "f_rev_yoy3", "f_rev_accel", "f_rev_streak", "f_rev_high", "f_rev_surprise", "f_rev_rel", "f_garp")
FOREIGN = ("c_foreign_hold", "c_fr_high", "g_fx_flow")                # 外資持股比率：公布時間沒有逐日核對，修正基準固定晚一個交易日用
# v3.50.0（RC16 P0-05）「因子 → 來源 → 狀態 → 動作」：B1C_LOST 的位元；一個因子用到兩個來源，任一個缺件就算缺，但權重只計一次
SRC_INST, SRC_MARGIN, SRC_VALUE, SRC_REV = 1, 2, 4, 8
SRC_ZH = {SRC_INST: "三大法人", SRC_MARGIN: "融資融券", SRC_VALUE: "本益比與財報", SRC_REV: "月營收"}
SOURCES = {**{f: SRC_INST for f in CHIP_INST}, **{f: SRC_MARGIN for f in CHIP_MARGIN}, "k_hands": SRC_INST | SRC_MARGIN, **{f: SRC_VALUE for f in (*VALUE, "f_bp_rc11", "f_eps_yoy", "f_pe_self", "f_eps_rev")},
           **{f: SRC_REV for f in REVENUE}, "f_garp": SRC_REV | SRC_VALUE, "f_margin_chg": SRC_REV | SRC_VALUE}
REV_OK, REV_LATE, REV_NONE, REV_YOUNG = 0, 1, 2, 3                    # 月營收：有、最近一期還沒收到、整個來源或這一檔都沒有、上市太短算不出年增率（公司的狀態，不是缺件）
REV_ZH = {REV_OK: "有資料", REV_LATE: "最近一期還沒收到", REV_NONE: "來源沒有這一檔", REV_YOUNG: "上市未滿 13 個月"}
ACTION = {REV_OK: "照用", REV_LATE: "因子沒有值就計入缺件", REV_NONE: "計入缺件", REV_YOUNG: "中性，不計入缺件"}
STEPS = ("母池", "籌碼欄", "估值欄", "公布時點", "標籤", "估計", "漲跌停", "閘門")


# ---------------------------------------------------------------- 純函式
def eps_ttm(P) -> np.ndarray:
    """近四季每股盈餘（元），依法定申報期限後才可用；沒有財報＝NaN。用來佐證「本益比空白」是不是真的虧損。"""
    D, N = len(P.dates), len(P.tickers)
    out = np.full((D, N), np.nan)
    f = getattr(P, "fin", None)
    if f is None or f.empty or "eps" not in f:
        return out
    c = f.drop_duplicates(["ticker", "yq"], keep="last").pivot(index="yq", columns="ticker", values="eps").reindex(columns=[str(t) for t in P.tickers]).sort_index().astype(float)
    q = c.copy()
    for k in c.index:
        if k % 10 > 1:
            q.loc[k] = c.loc[k] - c.loc[k - 1] if (k - 1) in c.index else np.nan
    ttm = q.rolling(4, min_periods=4).sum()
    span = pd.Series([k // 10 * 4 + k % 10 for k in q.index], index=q.index)
    ttm = ttm.mul(np.where((span - span.shift(3) == 3).to_numpy(), 1.0, np.nan), axis=0)               # 四季必須連續
    from .extra import company_kind, report_due
    from .panel import day_after_deadline
    kind = company_kind(P)
    for k in ttm.index:
        y, s = divmod(int(k), 10)
        for who, due in report_due(y, s).items():                                                      # v3.49.9：金控、金融保險業、KY 的期限比較晚；期限當天深夜才申報也不會提早用到
            m = kind == who
            i = int(P.dates.searchsorted(day_after_deadline(P.dates, due)))
            if m.any() and i < D:
                v = np.where(m, ttm.loc[k].to_numpy(float), np.nan)
                out[i:] = np.where(np.isfinite(v), v, out[i:])
    return out


def value_state(pe, pb, ttm) -> np.ndarray:
    """0 正常、1 虧損（財報佐證）、2 未報、3 淨值為負或零、4 本益比空白但原因不明。"""
    pe, pb, ttm = (np.asarray(x, float) for x in (pe, pb, ttm))
    has = np.isfinite(pe) & (pe > 0)
    return np.where(~np.isfinite(pb), UNREPORTED, np.where(pb <= 0, NEG, np.where(has, 0, np.where(np.isfinite(ttm) & (ttm <= 0), LOSS, UNCLEAR)))).astype(np.int8)


def worst_last(x: np.ndarray, bad: np.ndarray) -> np.ndarray:
    """bad 的股票排在最後（並列），不塞任意報酬率。"""
    lo = np.nanmin(np.where(np.isfinite(x), x, np.inf), axis=1, keepdims=True)
    lo = np.where(np.isfinite(lo), lo, 0.0)
    return np.where(bad, lo - 1.0, x)


def kosto_score(adv, inst2y, mcap, mratio, mst, roe, vst, elig) -> tuple[np.ndarray, np.ndarray]:
    """修正後的母池分數（35／25／20／20）與「觀察」旗標。整個市場當天沒有融資檔案時，那一項對全體拿掉（其餘等比例），不讓個別股票因缺件加減分。"""
    with np.errstate(invalid="ignore", divide="ignore"):
        iv = inst2y / np.where(mcap > 0, mcap, np.nan)
    m = _pct(np.where(mst == S.OK, -mratio, np.nan), elig)
    m = np.where(mst == S.NOT_LISTED, 0.5, m)
    r = _pct(worst_last(np.where(vst == 0, roe, np.nan), np.isin(vst, (LOSS, NEG))), elig)
    r = np.where(np.isin(vst, (UNREPORTED, UNCLEAR)), 0.5, r)
    have = (np.isin(mst, (S.OK, S.NOT_LISTED)) & elig).sum(1) >= 0.5 * np.maximum(elig.sum(1), 1)           # 當天有一半以上股票查得到融資狀態
    base = 0.35 * _pct(adv, elig) + 0.25 * _pct(iv, elig) + 0.20 * r
    sc = np.where(have[:, None], base + 0.20 * m, base / 0.80)
    watch = elig & np.isin(mst, (S.SUSPENDED, *S.LOST)) & have[:, None]
    return np.where(watch, np.nan, sc), watch


def group_rank(x: np.ndarray, part: np.ndarray, elig: np.ndarray) -> np.ndarray:
    """兩種公式算出來的分數不能直接比：先在各自的組內排百分位（part 的每個值是一組）。"""
    out = np.full(x.shape, np.nan)
    for k in np.unique(part[elig]) if elig.any() else ():
        out = np.where(part == k, _pct(x, elig & (part == k)), out)
    return out


def exact_limits(P) -> tuple[np.ndarray, np.ndarray]:
    """(開盤能買, 開盤能賣)：參考價 ±10% 往內對齊升降單位＝當天真正的漲跌停價；上市前五日沒有漲跌幅限制。"""
    from .r349 import tick_size
    ref, o = P["ref"].to_numpy(float), P["open"].to_numpy(float)
    fin = np.isfinite(o) & P["tradable"].to_numpy(bool)
    free = P["listed_days"].to_numpy(float) <= 5
    day = np.asarray(P.dates)
    late = day >= np.datetime64("2027-07-05")
    up, dn = ref * 1.1, ref * 0.9
    tk = np.full((2, *ref.shape), np.nan)
    for q, px in enumerate((up, dn)):
        for f, d in ((~late, "2026-12-28"), (late, "2027-07-05")):
            if not f.any():
                continue
            for lo, hi in ((0, 10), (10, 50), (50, 100), (100, 500), (500, 1000), (1000, np.inf)):
                m = (px >= lo) & (px < hi) & f[:, None]
                if m.any():
                    tk[q][m] = tick_size(max(lo, 0.01), pd.Timestamp(d).date())
    with np.errstate(invalid="ignore"):
        hi_px, lo_px = np.floor(np.round(up / tk[0], 6)) * tk[0], np.ceil(np.round(dn / tk[1], 6)) * tk[1]
        return fin & (free | ~np.isfinite(ref) | (o < hi_px - 1e-4)), fin & (free | ~np.isfinite(ref) | (o > lo_px + 1e-4))


OK_, UNFILLED, UNSOLD, IMMATURE = 0, 1, 2, 3                       # 標籤狀態：已知、進場買不到、到現在都賣不掉、還沒到期


def forward_exec(R: np.ndarray, OC: np.ndarray, buy: np.ndarray, sell: np.ndarray, sig_rel, H: int) -> np.ndarray:
    return forward_state(R, OC, buy, sell, sig_rel, H)[0]


def forward_state(R: np.ndarray, OC: np.ndarray, buy: np.ndarray, sell: np.ndarray, sig_rel, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """（標籤, 哪一個交易日才知道, 狀態）。
    標籤：t+1 開盤買 → t+H+1 開盤賣；進場日買不到＝沒有標籤；出場日賣不掉 → 之後第一個能賣的開盤（和回測、實盤規則相同）。資料裡一直賣不掉＝沒有標籤，不當成平盤出場。
    知道的日子：正常＝t+H+1；延賣＝實際賣掉那天；買不到＝t+1；一直賣不掉、還沒到期＝−1。"""
    D, N = R.shape
    L = np.vstack([np.zeros((1, N)), np.cumsum(np.log1p(np.nan_to_num(R.astype(float))), axis=0)])
    with np.errstate(invalid="ignore", divide="ignore"):
        gap = np.where(np.isfinite(OC), (1 + R.astype(float)) / (1 + OC.astype(float)) - 1, np.nan)
    nxt = np.full((D + 1, N), D, np.int64)                                                             # 從這天起第一個能賣的日子
    for d in range(D - 1, -1, -1):
        nxt[d] = np.where(sell[d] & np.isfinite(gap[d]), d, nxt[d + 1])
    out = np.full((len(sig_rel), N), np.nan, np.float32)
    known, state = np.full((len(sig_rel), N), -1, np.int32), np.full((len(sig_rel), N), IMMATURE, np.uint8)
    c = np.arange(N)
    for k, t in enumerate(sig_rel):
        e, x = int(t) + 1, int(t) + H + 1
        if e < D:
            no = ~(buy[e] & np.isfinite(OC[e]))
            known[k], state[k] = np.where(no, e, -1), np.where(no, UNFILLED, IMMATURE)
        if x >= D:
            continue
        z = nxt[x]
        ok = (z < D) & buy[e] & np.isfinite(OC[e])
        zz = np.where(ok, z, x)
        v = (1 + np.nan_to_num(OC[e].astype(float))) * np.exp(L[zz, c] - L[e + 1]) * (1 + np.nan_to_num(gap[zz, c])) - 1
        out[k] = np.where(ok, v, np.nan)
        known[k] = np.where(ok, z, known[k])
        state[k] = np.where(ok, OK_, np.where(state[k] == UNFILLED, UNFILLED, UNSOLD))
    return out, known, state


def revenue_state(P, idx) -> np.ndarray:
    """[期, 檔] 月營收狀態：每一期先找「依法定期限此刻應該看得到的最近一個月」，再看那一檔有沒有。整個月收到的家數不到一半＝來源失敗，全部記成來源沒有。"""
    from .panel import day_after_deadline
    from .sources.official import INSURERS, revenue_due
    q, N = np.asarray(idx), len(P.tickers)
    out = np.full((len(q), N), REV_NONE, np.int8)
    r = getattr(P, "rev_m", None)
    if r is None or r.empty:
        return out
    r = r.sort_index().reindex(columns=P.tickers)
    v = np.isfinite(r.to_numpy(float))
    ins = np.array([str(t) in INSURERS for t in P.tickers])
    listed = P["listed_days"].to_numpy(float)[q]
    day = P.dates[q]
    for who in (False, True):
        m = ins == who
        if not m.any():
            continue
        ok = pd.DatetimeIndex([day_after_deadline(P.dates, revenue_due(int(ym), who)) for ym in r.index])
        k = ok.searchsorted(day, side="right") - 1
        for i, j in enumerate(k):
            if j < 0:
                continue
            old = listed[i] >= 20
            full = v[j, old].mean() >= .5 if old.any() else False
            prev = v[j - 1] if j else np.zeros(N, bool)
            st = np.where(v[j], REV_OK, np.where(prev & full, REV_LATE, REV_NONE))
            out[i] = np.where(m, np.where(listed[i] < 270, REV_YOUNG, st), out[i])
    return out


# ---------------------------------------------------------------- 由面板產生（build_bundle 呼叫）
def panel_arrays(P, ctx, base: dict, sig_dates, sig_idx) -> dict:
    from .universe import pool_ranks
    D, N = len(P.dates), len(P.tickers)
    trad = P["tradable"].to_numpy(bool)
    boards = P.info["board"].astype(str).reindex(P.tickers).to_numpy() if P.info is not None and "board" in P.info else np.array(["TWSE"] * N)
    files, rows = getattr(P, "src_files", None) or {}, getattr(P, "src_rows", None) or {}
    fi, fm = (S.file_state(files.get(k), P.dates, P.tickers, boards) for k in ("institutional", "margin"))
    seen = rows["institutional"].to_numpy(bool) if rows.get("institutional") is not None else np.zeros((D, N), bool)
    ist = S.inst_state(seen, fi)
    raw = P["mbal_raw"].to_numpy(float) if P.has("mbal_raw") else np.full((D, N), np.nan)
    mst, age = S.margin_state(raw, fm)
    x = {k: S.values(P[k].to_numpy(float), ist, trad) for k in ("foreign", "trust", "dealer", "total")}
    vol = np.where(trad, P["volume"].to_numpy(float), np.nan)
    sh = P["shares"].to_numpy(float)
    sh = np.where(sh > 0, sh, np.nan)
    F, unk = share_factor(P)
    v20, _ = S.total(vol, 20, 18)
    f = {}
    q = np.asarray(sig_idx)
    with np.errstate(invalid="ignore", divide="ignore"):
        for nm, k, n in (("c_foreign5", "foreign", 5), ("c_trust5", "trust", 5), ("c_dealer5", "dealer", 5)):
            f[nm] = (S.total(x[k], 5, 5)[0] / (v20 / 20 * 5))[q]
        for nm, k in (("c_foreign20", "foreign"), ("c_trust20", "trust")):
            f[nm] = S.ratio(x[k], vol, 20, 18)[0][q]
        for nm, k, n in (("c_inst60", "total", 60), ("c_trust60", "trust", 60), ("c_foreign20s", "foreign", 20), ("c_trust20s", "trust", 20)):
            f[nm] = (S.total(x[k], n, int(np.ceil(.9 * n)))[0] / sh)[q]
        f["c_inst_streak"] = S.streak(x["foreign"] + x["trust"])[q]
        px = P["close"].astype(float).ffill().to_numpy()
        val = x["total"] * px
        nobs = S._roll(np.isfinite(val).astype(float), 500)
        i2y = np.where(nobs >= MIN_INST, S._roll(np.nan_to_num(val), 500) / np.maximum(nobs, 1) * 500, np.nan)
        mcap = P["mcap"].astype(float).rolling(250, min_periods=60).mean().to_numpy()
        f["c_inst2y"] = (i2y / np.where(mcap > 0, mcap, np.nan))[q]
        # 融資：兩端都要真的有資料；籌碼轉移的法人與成交量用同一組日期
        dm = S.endpoint(raw, mst, 20, F) * 1000
        cm = np.isfinite(x["total"]) & np.isfinite(vol)
        k20 = S._roll(cm.astype(float), 20)
        num = S._roll(np.where(cm, x["total"] / F, 0.0), 20) * F
        den = S._roll(np.where(cm, vol / F, 0.0), 20) * F
        big = S._roll(unk.astype(float), 20) > 0
        ok20 = (k20 >= 18) & (den > 0) & ~big
        f["k_hands"] = np.where(ok20, (num - dm) / np.where(den > 0, den, np.nan), np.nan)[q]
        full20 = (np.where(ok20 & (k20 >= 20), (num - dm) / np.where(den > 0, den, np.nan), np.nan))[q]
        f["c_margin_chg20"] = np.where(big, np.nan, -dm / np.where(v20 > 0, v20, np.nan))[q]
        sb = P["sbal"].to_numpy(float)
        f["c_short_ratio"] = np.where((mst == S.OK) & (raw > 0), sb / np.where(raw > 0, raw, np.nan), np.nan)[q]
        mr = np.where(mst == S.OK, raw * 1000 / sh, np.nan)
        f["k_paid"] = -mr[q]
        vz = np.log(ctx.vma(5).astype(float) / ctx.vma(60).astype(float)).clip(0, 3).to_numpy()
        spike = ((ctx.mom(3).astype(float) - 0.08).clip(lower=0) * 5).to_numpy()
        r5 = np.full((D, N), np.nan)
        b5 = np.where(mst == S.OK, raw, np.nan)
        r5[5:] = b5[5:] / np.where(b5[:-5] > 0, b5[:-5], np.nan) - 1
        surge = np.where(mst == S.NOT_LISTED, 0.0, np.clip(r5, 0, 1))                                   # 沒有信用資格＝真的沒有融資暴增；其他缺值就是缺值
        f["k_calm"] = -(vz + spike + surge)[q]
    del x, val, vol, sh, F, unk, v20, px, mcap, dm, cm, k20, num, den, big, ok20, sb, raw, vz, spike, r5, b5, surge     # v3.51.0 整張日資料用完就放（全市場約 0.8 GB）；下面只用換股日那幾列
    from .kostolany import stage_scores
    g = stage_scores(ctx)
    egg = (g["A1"] + g["B3"] + 0.5 * g["A2"] - g["A3"] - g["B1"] - 0.7 * g["B2"]).to_numpy(float)[q]
    part = np.where(mst[q] == S.OK, 1, np.where(mst[q] == S.NOT_LISTED, 2, 0))
    f["k_egg"] = np.where(part > 0, group_rank(egg, part, base["elig"]), np.nan)                       # 有融資、沒有信用資格各自排名；缺件不給
    pe, pb = P["pe"].to_numpy(float)[q], P["pb"].to_numpy(float)[q]
    vst = value_state(pe, pb, eps_ttm(P)[q])
    with np.errstate(invalid="ignore", divide="ignore"):
        roe = np.where(vst == 0, pb / pe, np.nan)
        f["f_ep"] = worst_last(np.where(vst == 0, 1 / pe, np.nan), vst == LOSS)
        f["f_roe"] = worst_last(roe, np.isin(vst, (LOSS, NEG)))
        f["f_bp"] = worst_last(np.where(pb > 0, 1 / np.where(pb > 0, pb, np.nan), np.nan), vst == NEG)
        sc, watch = kosto_score(base["adv"], i2y[q], base["mcap"], mr[q], mst[q], roe, vst, base["elig"])
    import copy

    from .factors import REGISTRY, Ctx
    P2 = copy.copy(P)
    P2.rev_exact = True
    c2 = Ctx(P2)
    for k in ("chain_groups", "listed_mask"):                                                          # 和營收時點無關的共用中間值不重算
        if k in ctx._c:
            c2._c[k] = ctx._c[k]
    P2.m = dict(P.m)
    if "foreign_ratio" in P2.m:
        P2.m["foreign_ratio"] = P2.m["foreign_ratio"].shift(1)
    for nm in (*REVENUE, *FOREIGN):
        f[nm] = REGISTRY[nm].func(c2).replace([np.inf, -np.inf], np.nan).to_numpy(float)[q]
    rk = pool_ranks({**base, "inst2y": i2y[q], "mratio": np.nan_to_num(mr[q]), "roe": roe}, sig_dates)
    ranks = {"INST2Y": rk["INST2Y"], "KOSTO": rank_monthly(sc, base["elig"], sig_dates)}
    lost = (np.isin(ist[q], S.LOST) * 1 + np.isin(mst[q], (*S.LOST, S.SUSPENDED)) * 2 + np.isin(vst, (UNREPORTED, UNCLEAR)) * 4).astype(np.uint8)
    rst = revenue_state(P, q)
    lost |= (np.isin(rst, (REV_LATE, REV_NONE)) * SRC_REV).astype(np.uint8)
    buy, sell = exact_limits(P)
    el, last = base["elig"], -1
    listed = P["listed_days"].to_numpy(float)[q]
    ages = []
    for lo, hi in AGE:
        m = el[last] & (listed[last] >= lo) & (listed[last] <= (hi or 1e9))
        ages.append({"age": f"{lo}–{hi}" if hi else f"{lo} 以上", "eligible": int(m.sum()), "in_pool300": int((m & (ranks["KOSTO"][last] >= 1) & (ranks["KOSTO"][last] <= 300)).sum()),
                     "inst_ready": int((m & (nobs[q][last] >= MIN_INST)).sum())})
    appx = trad & np.isfinite(P["oc"].to_numpy(float)) & ~(P["gap"].to_numpy(float) >= 0.095)
    meta = {"since": SINCE, "eligible": int(el[last].sum()), "inst": S.tally(ist[q][last], el[last]), "margin": S.tally(mst[q][last], el[last]),
            "margin_days_since": {"中位": float(np.median(age[q][last][el[last] & (age[q][last] >= 0)])) if (el[last] & (age[q][last] >= 0)).any() else None, "最長": int(age[q][last][el[last]].max()) if el[last].any() else None},
            "value": {z: int(((vst[last] == k) & el[last]).sum()) for k, z in ((0, "有值"), (LOSS, "虧損（財報佐證）"), (UNREPORTED, "未報"), (NEG, "淨值為負"), (UNCLEAR, "本益比空白、原因不明"))},
            "revenue": {REV_ZH[k]: int(((rst[last] == k) & el[last]).sum()) for k in REV_ZH},
            "watch": int(watch[last].sum()), "hands_ok": int((np.isfinite(f["k_hands"][last]) & el[last]).sum()), "hands_full20": int((np.isfinite(full20[last]) & el[last]).sum()),
            "files_missing": {"三大法人": int((fi == S.NO_FILE).any(1).sum()), "融資融券": int((fm == S.NO_FILE).any(1).sum()),
                              "法人不完整": int((fi == S.PARTIAL).any(1).sum()), "融資不完整": int((fm == S.PARTIAL).any(1).sum())},
            "source_known": bool((fi != S.UNKNOWN).any() and (fm != S.UNKNOWN).any()), "age": ages, "limit_diff_days": int((buy != appx).sum()),
            "missing_evidence": ["歷年產業分類（目前版本回填）", "財報與月營收的初版（2026-12-24 起逐日保存）", "2026-12 以前各來源的實際到檔時間", "下市公司的產業與財報"]}
    return {"ranks": ranks, "factors": f, "lost": lost, "buy": buy, "sell": sell, "mstate": mst[q], "istate": ist[q], "vstate": vst, "watch": watch, "meta": meta}


# ---------------------------------------------------------------- 組出研究資料包
def available(B) -> bool:
    return "B1C_U" in B.a and "X_BUY" in B.a and bool((B.meta.get("b1c") or {}).get("source_known"))


def make(B, steps=STEPS):
    """B1c 的研究資料包：依 steps 指定的項目換掉輸入，其餘和 B0 共用（唯讀）。閘門由 gate() 另給。"""
    from .bundle import Bundle
    if "B1C_U" not in B.a:
        raise ValueError("資料包沒有 B1c 輸入（要用 3.49.8 以後的研究流程重建）")
    if not (B.meta.get("b1c") or {}).get("source_known"):
        raise ValueError("來源沒有逐日檔案紀錄，分不出缺檔與零交易 → 不產生 B1c")
    a, meta = dict(B.a), {**B.meta, "line": "B1c"}
    if "母池" in steps:
        RK, rules = np.array(a["RANKS"], copy=True), list(B.meta["rules"])
        for k, r in enumerate(("INST2Y", "KOSTO")):
            if r in rules:
                RK[rules.index(r)] = a["B1C_RANKS"][k]
        a["RANKS"] = RK
    names = list(B.meta["b1c_factors"])
    want = (CHIP_INST + CHIP_MARGIN if "籌碼欄" in steps else ()) + (VALUE if "估值欄" in steps else ()) + (REVENUE + FOREIGN if "公布時點" in steps else ())
    if want:
        U, F = np.array(a["U"], copy=True), list(B.factors)
        for nm in want:
            if nm in names and nm in F:
                U[:, :, F.index(nm)] = a["B1C_U"][:, :, names.index(nm)]
        a["U"] = U
    if "標籤" in steps:
        a["FWD"] = a["B1C_FWD"]
        if "B1C_KNOWN" in a:
            a["FWD_KNOWN"] = a["B1C_KNOWN"]
    if "估計" in steps:
        meta["ic_missing"], meta["ic_def"] = "skip", "paired"
    if "漲跌停" in steps:
        a["OK"], a["SELLOK"] = a["X_BUY"], a["X_SELL"]
    return Bundle(meta, a)


def gate(B1, W: list) -> np.ndarray:
    """[期, 檔] True＝因來源缺件而沒有值的因子權重合計超過兩成 → 不新買；剛好兩成不擋。B1C_LOST 位元：1 法人、2 融資、4 估值、8 月營收。一個因子只計一次。"""
    return missing_weight(B1, W) > GATE + 1e-6                      # 權重是 32 位元浮點數：0.15＋0.05 會變成 0.20000000298，容許誤差避免剛好兩成被擋


def missing_weight(B1, W: list) -> np.ndarray:
    """[期, 檔] 因來源缺件而沒有值的因子，權重合計占多少。"""
    F, L = list(B1.factors), np.asarray(B1.a["B1C_LOST"])
    js = [j for j, f in enumerate(F) if f in SOURCES]
    need = np.array([SOURCES[F[j]] for j in js], np.uint8)
    out = np.zeros(L.shape)
    for i, w in enumerate(W):
        if w is None:
            continue
        a = np.abs(np.asarray(w, float))
        miss = (np.asarray(B1.a["U"][i][:, js]) == 0) & ((L[i][:, None] & need[None]) > 0)
        out[i] = miss @ a[js] / max(a.sum(), 1e-12)
    return out


def gate_bias(B, members: list, no_new: np.ndarray, start: int) -> dict:
    """缺件閘門會不會只留下大型股：每一期在母池裡，被擋的股票市值百分位平均、全母池＝50%；另給被擋的比例。"""
    M, r, n = np.asarray(B.a["MCAP"], float), [], []
    sec = np.asarray((getattr(B, "meta", None) or {}).get("sectors") or ["—"] * M.shape[1])
    lst = np.asarray(B.a["X_AGE"], float) if "X_AGE" in B.a else None
    by: dict = {}
    for i in range(start, len(members)):
        idx = members[i]
        m = M[i, idx]
        g = no_new[i, idx] & np.isfinite(m)
        n.append(float(no_new[i, idx].mean()) if len(idx) else 0.0)
        for nm, lab in (("產業", sec[idx]), *(() if lst is None else (("上市天數", np.where(lst[i, idx] < 250, "不到一年", np.where(lst[i, idx] < 500, "一到兩年", "兩年以上"))),))):
            for s in np.unique(lab):
                w = by.setdefault(nm, {}).setdefault(str(s), [0, 0])
                w[0] += int(no_new[i, idx][lab == s].sum())
                w[1] += int((lab == s).sum())
        if g.any() and np.isfinite(m).sum() > 10:
            r.append(float(np.mean([(m[np.isfinite(m)] <= v).mean() for v in m[g]])))
    return {"rate": float(np.mean(n)) if n else 0.0, "size_pct": float(np.mean(r)) if r else None, "dates": len(r),
            "by": {nm: {s: {"n": b, "rate": a / b} for s, (a, b) in sorted(d.items(), key=lambda z: -z[1][0] / max(z[1][1], 1))[:8] if b >= 20} for nm, d in by.items()}}


def _line(X, h, rule, size, v, gated: bool):
    import dataclasses

    from .backtest import run
    W, _ = X.schedule(rule, size, h, v)
    sp = X.spec(h, v)
    if gated:
        sp = dataclasses.replace(sp, no_new=gate(X.B, W))
    r = run(X.B, X.view(rule, size), W, sp, start_i=X.first_oos)
    return W, sp, r


def _seg(s: dict, k: str) -> dict:
    return {q: s[k].get(q) for q in ("cagr", "bench_cagr", "excess_cagr", "ir", "mdd")} if s.get(k) else {}


def _overlap(a, b) -> float | None:
    j = a[["i", "picks"]].merge(b[["i", "picks"]], on="i")
    x = [len(set(p) - set(q)) for p, q in zip(j["picks_x"], j["picks_y"]) if len(p)]
    return float(np.mean(x)) if x else None


def waterfall(R, res: dict, h: str = "mid") -> dict:
    """RC15 第 14 頁第一個問題：把修正輸入版和 B0 做差，一次多改一項。每一列＝加上這一項之後，和前一列平均換掉幾檔、開發期／歷史留出期的費後超額。"""
    from . import tournament as T
    from .research import Research
    cp = res["horizons"][h]["chosen_pool"]
    rule, size, v = cp["rule"], int(cp["size"]), T.variant_of(R, h, T.base_params(R.cfg, h))
    W, sp, prev = _line(R, h, rule, size, v, False)
    base, rows = prev, [{"step": "B0（正式）", **{k: _seg(R.segments(prev), k) for k in ("dev", "holdout", "oos")}, "swap": 0.0, "swap_total": 0.0}]
    for n in range(1, len(STEPS) + 1):
        st = STEPS[:n]
        X = Research(make(R.B, st), R.cfg, log=lambda *_: None)
        _, _, r = _line(X, h, rule, size, v, "閘門" in st)
        s = X.segments(r)
        rows.append({"step": "＋" + STEPS[n - 1], **{k: _seg(s, k) for k in ("dev", "holdout", "oos")}, "swap": _overlap(prev.tranches, r.tranches), "swap_total": _overlap(base.tranches, r.tranches)})
        prev = r
    return {"h": h, "pool": f"{rule}{size}", "rows": rows, "status": "歷史歸因：資料已看過，只說明每一項改了多少，不能當換模理由"}


def run(R, res: dict, log=lambda *_: None) -> dict:
    """同母池規則、同檔數、同模型設定、同交易規則，在修正後的輸入上重跑。"""
    from . import tournament as T
    from .research import Research
    out = {"since": SINCE, "meta": R.B.meta.get("b1c") or {}, "h": {}, "horizons": {}, "errors": {}}
    if not available(R.B):
        out["errors"]["B1c"] = "來源沒有逐日檔案紀錄或資料包版本太舊，沒有產生"
        return out
    X = Research(make(R.B), R.cfg, log=log)
    for h, hb in (res.get("horizons") or {}).items():
        cp = hb.get("chosen_pool") or {}
        if not cp.get("rule"):
            continue
        rule, size, v = cp["rule"], int(cp["size"]), T.variant_of(R, h, T.base_params(R.cfg, h))
        _, _, r0 = _line(R, h, rule, size, v, False)
        W, sp, r1 = _line(X, h, rule, size, v, True)
        p0 = [p["ticker"] for p in (hb.get("latest") or {}).get("picks") or []]
        from .shadow import latest_picks
        picks = latest_picks(X.B, X.view(rule, size), W, sp, r1.tranches, X.S)
        s0, s1 = R.segments(r0), X.segments(r1)
        out["h"][h] = {"pool": f"{rule}{size}", "gate_bias": gate_bias(X.B, X.view(rule, size).members, sp.no_new, X.first_oos), "picks_b0": p0, "picks_b1c": picks, "in": [t for t in picks if t not in p0], "out": [t for t in p0 if t not in picks], "swap_mean": _overlap(r0.tranches, r1.tranches),
                       "gated": int((sp.no_new[-1] & np.isin(np.arange(len(R.B.tickers)), X.view(rule, size).members[-1])).sum()), **{k: {"B0": _seg(s0, k), "B1c": _seg(s1, k)} for k in ("dev", "holdout", "oos")}}
        lt = X.latest(h, rule, size, v, res=r1)
        order = {t: k for k, t in enumerate(picks)}
        lt["picks"] = [p for p in lt["picks"] if p["ticker"] in order] or [{"ticker": t} for t in picks]
        out["horizons"][h] = {"days": int(hb["days"]), "latest": lt, "chosen_pool": cp}
    try:
        out["waterfall"] = waterfall(R, res)
    except Exception as e:  # noqa: BLE001
        out["errors"]["waterfall"] = f"{type(e).__name__}: {e}"
    return out


def seal(prev: dict | None, out: dict, res: dict, now=None) -> dict:
    """B1c 自己的前瞻紀錄；規則與 B0 相同（23:00 後定版才算正式封存）。SINCE 之前不記。"""
    from . import tournament as T
    st = dict(prev or {})
    if str((res.get("protocol") or {}).get("last_date", "")) < SINCE or not out.get("horizons"):
        return st
    st = T.log_picks(st, {"protocol": res["protocol"], "horizons": out["horizons"], "data_status": res.get("data_status"), "meta": res.get("meta")}, now=now)
    st["log"] = st.get("picks_log", [])
    return st
