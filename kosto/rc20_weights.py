"""v3.54.0 重新競爭的參賽者：權重怎麼來。這個檔只有定義和數值方法，不碰行情，也不決定誰贏。

一、照審查者寫的（RC20 第 3 節）    CKXN 模組網格，三個期間 81＋81＋27＝189 組；全部關閉＝RC19 十因子核心。
二、固定比例的對手（第 4.2 節）      EQ6 六組等權、EW9 九個主題等權。不看任何結果，用來檢查「有學習的方法」是不是真的學到東西。
三、讓全部因子重新競爭（權重可以是零）
    LEAGUE  每個因子只准照登錄的方向；t 值不到 1 的歸零，同主題最多三個、彼此相關 0.7 以上只留一個，主題最多 35%、單項最多 12%。
    FREE    不預設方向；用相關矩陣去掉重複（嶺迴歸），t 值小的自動縮小；最多 25 個、單項最多 10%。
    MV9     九個主題各自先做成一個組合，再用扣成本後的報酬與共變異決定主題比重；不能放空，可以是零。
    SEARCH  九個主題每次移 10 個百分點，在訓練期重播換股與成本，連續兩輪沒有進步就停。只能找到局部較好的點。
    TREE    兩層決策樹的加總（60 次），允許「甲高而且乙低」這種交互作用；其他方法都是直線相加。
    ENS     LEAGUE、FREE、EW9、TREE 四個分數的名次平均。
四、另一份規格書（多週期重構）        ORTHO：五類因子對稱正交化，先驗權重＋貝氏收縮＋單期最多動 5 個百分點＋上下限；換股要先算划不划算。
學習型的方法每 13 個換股日（一季）重估一次，只用已經結清、而且再隔一個換股週期的標籤；標籤是扣掉預估來回成本以後的淨報酬。
"""
from __future__ import annotations

import itertools

import numpy as np

HZ = ("short", "mid", "long")
# ------------------------------------------------------------------ 一、RC20 附件的網格（原樣）
CORE_KEYS = "f_rev_accel f_rev_high f_ep f_dy f_bp t_lowvol t_lowidio t_high252 f_size t_rev5".split()
CORE = {"short": [11, 12, 13, 13, 9, 9, 7, 7, -10, 9], "mid": [12, 14, 14, 15, 10, 11, 7, 7, -10, 0], "long": [12, 12, 14, 16, 10, 12, 7, 7, -10, 0]}
CAP = {"short": (6, 6, 4, 4), "mid": (10, 6, 2, 2), "long": (6, 8, 0, 2)}
C = {"short": {"x_crowd": -.6, "c_foreign5": .4}, "mid": {"c_foreign_hold": .4, "h_conc_res": .3, "x_crowd": -.3}, "long": {"c_foreign_hold": .4, "h_conc_res": .6}}
K = {"short": {"k_calm": .6, "k_vp": .4}, "mid": {"k_paid": .5, "k_hands": .5}, "long": {"k_paid": .5, "k_vp": .5}}
ZERO = "C0K0X0N0"
PRIMARY = ("mid", "C1K1X0N0")                                         # RC20 第 2 節指定的唯一主要問題


# v3.55.0（RC21 5.1）沒有市場共識時的獨立替代線：季節性 EPS 意外＋月營收跳升。份量和 N 一樣，代號用 S，成績不能掛在那 126 組真共識名下
SUB = {"e_season": .5, "n_rev": .5}


def designs(h: str, enabled: str = "CKXN", sub: bool = False):
    """{代號: {core, mix, coeff}}；和附件的 rc20.py 逐位元相同（tests/test_v3540_weights.py 核對）。"""
    if h not in CORE or set(enabled) - set("CKXN"):
        raise ValueError("期間或模組不對")
    caps = CAP[h]
    packs = [C[h], K[h], {"X_postopen": 1.0}, SUB if sub else {"N_earnings": 1.0}]
    for t in itertools.product(*[(0, 1, 2) if m in enabled and v else (0,) for m, v in zip("CKXN", caps)]):
        add = [i * v / 200 for i, v in zip(t, caps)]
        b = 1 - sum(add)
        w = {k: b * v / 100 for k, v in zip(CORE_KEYS, CORE[h]) if v}
        for frac, pack in zip(add, packs):
            for k, v in pack.items():
                if frac:
                    if k in w:
                        raise ValueError("因子重複")
                    w[k] = frac * v
        if abs(sum(map(abs, w.values())) - 1) > 1e-10 or b < .799999:
            raise ValueError("絕對預算不對")
        yield "".join(m + str(i) for m, i in zip("CKXS" if sub else "CKXN", t)), {"core": b, "mix": dict(zip("CKXN", add)), "coeff": w}


# ------------------------------------------------------------------ 二、固定比例
SIX = {"營收": (("f_rev_accel", 1), ("f_rev_high", 1)), "估值": (("f_ep", 1), ("f_dy", 1), ("f_bp", 1)), "風險": (("t_lowvol", 1), ("t_lowidio", 1)), "價格": (("t_high252", 1),), "籌碼": (("c_foreign_hold", 1), ("h_conc_res", 1), ("x_crowd", -1)),
       "KOSTO": (("k_paid", 1), ("k_hands", 1), ("k_calm", 1))}
NINE = {  # 每個主題三到四個代表，方向先寫死；選的理由寫在 docs/v3.54.0_protocol.md 第 4 節
    "chip": (("c_foreign_hold", 1), ("h_conc_res", 1), ("c_both20", 1), ("x_crowd", -1)), "kosto": (("k_paid", 1), ("k_calm", 1), ("k_usbad", 1), ("x_accel_firm", 1)), "us": (("u_catch", 1), ("u_resid", 1), ("g_us_lead", 1)),
    "news": (("e_revreact", 1), ("f_rev_surprise", 1), ("n_surp_calm", 1)), "chain": (("sc_rev", 1), ("sc_quiet", 1), ("sc_flow", 1)), "value": (("f_ep", 1), ("f_dy", 1), ("v_ep_ind", 1), ("q_gmstable", 1)),
    "growth": (("f_rev_accel", 1), ("f_rev_high", 1), ("g_steady", 1), ("f_rev_rel", 1)), "tech": (("t_high252", 1), ("m_sharpe60", 1), ("m_indrs", 1), ("s_absorb", 1)), "calm": (("t_lowvol", 1), ("t_lowidio", 1), ("l_downbeta", 1), ("f_size", -1))}
NINE_SHORT = {**NINE, "tech": (("t_rev5", 1), ("s_resid10", 1), ("s_absorb", 1), ("t_high252", 1))}          # 美股衝擊 X 要早上 08:25 才看得到，晚上封存的線一律不用


# 真實資料定出來、寫死的一組：只用使用者 2026-12-24 報告的開發期（2025-12-24 以前）單因子 IC 與 t 值，照 LEAGUE 同一套規則挑；
# 用今天的產業分類回算的因子不准參加，同一概念只留一個寫法，跨市場沒有重現的合計 15% 以內（既有規則）。verification/real_rc20.py 重算必須和這裡一字不差（tests/test_v3540_real.py）。
DEV_FROM = "2025-12-24"                                               # 這一天以後才是沒有拿來挑權重的日子
DEV = {
    "short": {"f_garp": .12, "f_dy": .092, "f_ep": .09, "f_rev_high": .082, "f_rev_surprise": .076, "t_max20": .074, "t_lowidio": .066, "t_skew60": .063, "f_rev_accel": .06, "c_short_ratio": -.046, "t_rev5": .034, "c_trust20s": -.033, "k_paid": .033, "f_rev_yoy": .031, "k_calm": .029, "t_high252": .028, "t_rmom240": .019, "c_fr_high": .012, "k_vp": .012},
    "mid": {"f_garp": .12, "f_dy": .113, "f_ep": .104, "f_rev_high": .103, "f_rev_accel": .074, "f_rev_surprise": .073, "t_lowidio_rc11": .071, "t_high252": .064, "t_max20": .063, "f_size": -.062, "c_short_ratio": -.046, "k_paid": .038, "c_fr_high": .027, "t_rmom240": .022, "t_high60": .02},
    "long": {"f_dy": .119, "f_ep": .092, "f_garp": .088, "f_rev_surprise": .083, "t_high252": .076, "t_lowidio_rc11": .072, "t_high60": .07, "f_rev_accel": .062, "f_rev_high": .06, "t_lowvol": .056, "k_paid": .053, "t_high20": .053, "t_max20": .05, "c_short_ratio": -.035, "c_fr_high": .02, "c_foreign_hold": .011},
}


# v3.57.0 短中長線分工（docs/v3.57.0_protocol.md 第 1 節；寫死）。SM、LP 是使用者的看法，和其他線用同一把尺。接近一年新高最多 15%：跨市場沒有重現的因子有合計上限（kosto/gatekeeper.py）
R22 = {"R22S": {"short": {"f_garp": .25, "f_rev_surprise": .20, "k_calm": .15, "f_dy": .15, "t_rev5": .15, "t_max20": .10}},
       "R22SM": {"short": {"t_mom20": .30, "t_high20": .20, "g_seg_mom20": .20, "t_vol_surge": .15, "c_trust20": .15}},
       "R22M": {"mid": {"f_garp": .25, "f_rev_surprise": .20, "t_high252": .15, "f_rev_accel": .15, "f_dy": .15, "t_max20": .10}},
       "R22L": {"long": {"f_rev_surprise": .25, "f_garp": .20, "t_high252": .15, "f_dy": .15, "f_rev_accel": .15, "c_foreign_hold": .10}},
       "R22LP": {"long": {"f_rev_surprise": .25, "f_garp": .20, "t_high252": .15, "f_dy": .15, "t_rev5": .25}}}               # 和 R22L 只差 25%：營收加速＋外資 ↔ 近 5 日拉回
# v3.58.0：真實歷史（2019–2026）上比過 332 種組合以後留下的一條（docs/v3.58.0_protocol.md 第 7 節；打開 2016–2018 以前寫死）。12 檔；扣掉大盤以後連動 0.5 以上的最多 2 檔，不靠今天的產業分類
R23 = {"R23M": {"mid": {"f_rev_accel": .20, "f_rev_surprise": .18, "f_rev_high": .09, "f_ep": .14, "q_gmstable": .06, "q_accr": .06, "q_roic": .06, "v_fcf": .06, "t_rs120": .06, "t_mom120x20": .04, "t_high252": .03, "t_lowidio": .02}}}
SHAPE23 = {"K": 12, "corr": (.5, 2)}
CAP22 = 2                                                             # 同一個產業最多幾檔；電子股看產業鏈位置、其他看官方產業別（kosto/chain.cap_group）


def nine(h: str) -> dict:
    return NINE_SHORT if h == "short" else NINE


def flat(groups: dict, have=None, weights: dict | None = None) -> dict:
    """{組: ((因子, 方向)…)} → {因子: 權重}，絕對值合計 1；組內等分；資料包沒有的因子由同組其他人分。整組都沒有就由其他組分。"""
    out: dict = {}
    g = {k: [(f, s) for f, s in v if have is None or f in have] for k, v in groups.items()}
    w = {k: (1.0 if weights is None else max(float(weights.get(k, 0.0)), 0.0)) for k, v in g.items() if v}
    tot = sum(w.values())
    for k, v in g.items():
        for f, s in v:
            if tot > 0 and w.get(k):
                out[f] = out.get(f, 0.0) + s * w[k] / tot / len(v)
    t = sum(map(abs, out.values()))
    return {f: v / t for f, v in out.items()} if t > 0 else {}


# ------------------------------------------------------------------ 四、多週期規格書：先驗、上下限、收縮
SLEEVE = {  # 類別：(先驗, 下限, 上限, 代表因子)。沒有合格資料的代表寫在 GAPS
    "short": {"短期反轉": (.25, .10, .35, (("t_rev5", 1), ("s_resid5", 1), ("s_resid10", 1))), "微結構與流動性": (.20, .10, .30, (("s_liqup", 1), ("n_illiq", 1))), "量價背離": (.20, .10, .30, (("s_absorb", 1), ("n_intraday", 1))),
              "事件與催化劑": (.20, .05, .30, (("s_gapgo", 1), ("e_revreact", 1))), "波動率擠壓": (.15, .05, .25, (("s_squeeze", 1), ("s_volfade", 1)))},
    "mid": {"盈餘修正與驚喜": (.30, .15, .40, (("f_rev_surprise", 1), ("e_revreact", 1), ("f_rev_accel", 1))), "中期風險調整動能": (.25, .10, .35, (("m_sharpe60", 1), ("t_rmom240", 1))), "機構資金流": (.20, .10, .30, (("c_smart20", 1), ("c_both20", 1))),
            "產業輪動與相對強弱": (.15, .05, .25, (("m_indrs", 1), ("sc_flow", 1))), "情緒與關注度": (.10, .00, .20, (("c_margcool", 1), ("k_calm", 1)))},
    "long": {"品質與獲利能力": (.30, .20, .40, (("q_gmstable", 1), ("f_roe", 1), ("q_core", 1), ("q_roic", 1), ("q_accr", 1))), "自由現金流與估值": (.25, .15, .35, (("v_ep_ind", 1), ("v_bp_ind", 1), ("v_fcf", 1))), "成長可持續性": (.20, .10, .30, (("g_steady", 1), ("g_slope", 1))),
             "低風險與防禦性": (.15, .05, .25, (("l_downbeta", 1), ("t_lowidio", 1))), "股東回報與資本紀律": (.10, .00, .20, (("f_dy", 1), ("q_delever", 1)))}}
GAPS = {"short": "OFI 沒有逐筆委託簿，用流動性變化代替；盤後籌碼集中度沒有歷史", "mid": "沒有分析師上修與 SUE，用月營收驚喜、營收公布期間反應、營收加速代替；沒有新聞情緒", "long": "ROIC、應計項目、自由現金流、負債變化從 3.54.0 開始蒐集資產負債表與現金流量表，第一次更新後才有值；在那之前同組其他代表分攤。EV/EBITDA 與淨回購沒有合格來源"}
TAU, STEP, KAPPA = {"short": .35, "mid": .25, "long": .15}, .05, .5
NTZ = {"short": 2.5, "mid": 1.5, "long": 1.5}                         # 預期多賺要大於來回成本的幾倍才換；短線 2.5 是規格書寫的，另外兩個是這裡定的


def project(w: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """合計 1、每項在上下限內，離 w 最近的點（二分平移量）。條件互相矛盾就報錯（不用 assert：python -O 會把它拿掉）。"""
    if not (np.asarray(lo) <= np.asarray(hi) + 1e-12).all():
        raise ValueError("下限大於上限，沒有可行的權重")
    if lo.sum() > 1 + 1e-9 or hi.sum() < 1 - 1e-9:
        raise ValueError("上下限湊不出合計 1")
    a, b = float((lo - w).min()) - 1, float((hi - w).max()) + 1
    for _ in range(80):
        m = (a + b) / 2
        if np.clip(w + m, lo, hi).sum() > 1:
            b = m
        else:
            a = m
    return np.clip(w + (a + b) / 2, lo, hi)


def update_factor_weights(prior: np.ndarray, icir: np.ndarray, turnover: np.ndarray, tau: float, step: float, lo: np.ndarray, hi: np.ndarray, last: np.ndarray | None = None) -> np.ndarray:
    """w ← (1−τ)·先驗 ＋ τ·S/ΣS，S＝max(0, 淨ICIR·(1−κ·換手))；單期最多動 step；上下限；合計 1。S 全部是 0 → 回到先驗。"""
    s = np.maximum(0.0, np.nan_to_num(icir) * (1 - KAPPA * np.clip(np.nan_to_num(turnover), 0, 2)))
    goal = (1 - tau) * prior + tau * (s / s.sum() if s.sum() > 0 else prior)
    last = prior if last is None else last
    w = project(goal, np.maximum(lo, last - step), np.minimum(hi, last + step))
    if not (abs(w.sum() - 1) < 1e-8 and (w >= lo - 1e-9).all() and (w <= hi + 1e-9).all() and (np.abs(w - last) <= step + 1e-9).all()):
        raise ValueError("更新後的權重不符合上下限或單期步幅")
    return w


def symmetric_orth(X: np.ndarray, ridge: float = .05) -> np.ndarray:
    """對稱（Löwdin）正交化：每一欄先標準化，乘上相關矩陣的 −1/2 次方。沒有誰先誰後，和原本的欄最接近。"""
    Z = X - X.mean(0)
    sd = Z.std(0)
    Z = np.where(sd > 1e-9, Z / np.where(sd > 1e-9, sd, 1.0), 0.0)
    G = (1 - ridge) * (Z.T @ Z) / max(len(Z), 1) + ridge * np.eye(X.shape[1])
    v, U = np.linalg.eigh(G)
    return Z @ (U / np.sqrt(np.maximum(v, 1e-6))) @ U.T


# ------------------------------------------------------------------ 三、重新競爭
def ic_summary(ic: np.ndarray, overlap: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """每個因子：平均、t 值（依標籤重疊打折）、有效期數。ic [期, 因子]，缺值略過。"""
    ok = np.isfinite(ic)
    n = ok.sum(0)
    m = np.where(n > 0, np.nansum(np.where(ok, ic, 0.0), axis=0) / np.maximum(n, 1), 0.0)
    sd = np.sqrt(np.where(n > 1, np.sum(np.where(ok, ic - m, 0.0) ** 2, axis=0) / np.maximum(n - 1, 1), np.inf))
    ne = n / max(overlap, 1.0)
    return m, np.where((ne >= 3) & (sd > 0) & np.isfinite(sd), m / np.where(sd > 0, sd, np.inf) * np.sqrt(ne), 0.0), ne


def _cap(w: np.ndarray, cap: float) -> np.ndarray:
    """單一因子上限。檔數太少、全部頂到上限也湊不滿 1 時，就每個都給上限、其餘留現金（v3.58.0；以前會跳過上限）。"""
    a = np.abs(w)
    k = a > 0
    if k.any() and k.sum() * cap < 1:
        return np.where(k, np.sign(w) * cap, 0.0)
    if a.sum() <= 0:
        return w
    a = a / a.sum()
    for _ in range(50):
        over = a > cap + 1e-12
        if not over.any() or (a > 0).sum() * cap < 1:
            break
        free = (a > 0) & (a < cap - 1e-12)
        extra = (a[over] - cap).sum()
        a[over] = cap
        if a[free].sum() <= 0:
            break
        a[free] += extra * a[free] / a[free].sum()
    return np.sign(w) * a / a.sum()


def league(m, t, corr, theme, prior, max_theme=.35, max_one=.12, per_theme=3, tmin=1.0) -> np.ndarray:
    """prior：＋1／−1＝登錄方向，0＝由訓練期決定。回傳全零＝沒有任何因子值得給權重。
    v3.55.0（RC21）：過門檻的主題不到三個時，上限照樣有效，合計會小於 1；差額是現金（見 cash_share），不集中到單一主題。以前會跳過上限。"""
    s = np.where(prior == 0, np.sign(m), prior)
    a = np.maximum(0.0, t * s - tmin)
    w = np.zeros(len(m))
    for g in np.unique(theme):
        kept: list = []
        for j in sorted(np.flatnonzero((theme == g) & (a > 0)), key=lambda j: -a[j]):
            if len(kept) < per_theme and all(abs(corr[j, q]) < .7 for q in kept):
                kept.append(j)
        w[kept] = a[kept]
    if w.sum() <= 0:
        return w
    w = w / w.sum()
    few = len(np.unique(theme[w > 0]))
    if few * max_theme < 1:
        for g in np.unique(theme[w > 0]):
            q = theme == g
            w[q] = _cap(w[q], max_one / max_theme) * max_theme if (w[q] > 0).sum() * max_one >= max_theme else np.where(w[q] > 0, max_one, 0.0)
        return w * s
    for _ in range(30):                                               # 主題上限：超過的縮回去，分給其他主題
        tot = np.array([w[theme == g].sum() for g in theme])
        over = tot > max_theme + 1e-9
        if not over.any() or len(np.unique(theme[w > 0])) * max_theme < 1:
            break
        w = np.where(over, w * max_theme / np.maximum(tot, 1e-12), w)
        if w[~over].sum() > 0:
            w[~over] *= (1 - w[over].sum()) / w[~over].sum()
    return both_caps(_cap(w, max_one), theme, max_theme, max_one) * s


def both_caps(w: np.ndarray, theme, max_theme: float, max_one: float, it: int = 200) -> np.ndarray:
    """單項上限與主題上限同時成立（RC23-03 A）：已經成立就原樣回傳；不成立就輪流截掉超出的、把多的分給兩邊都還有空間的，直到收斂；分不完的留現金。"""
    w, theme = np.asarray(w, float).copy(), np.asarray(theme)
    tot = lambda: np.array([w[theme == g].sum() for g in theme])                                        # noqa: E731
    if (w <= max_one + 1e-9).all() and (tot() <= max_theme + 1e-9).all():
        return w
    goal = min(1.0, float(w.sum()))
    for _ in range(it):
        w = np.minimum(w, max_one)
        t = tot()
        w = np.where(t > max_theme, w * max_theme / np.maximum(t, 1e-12), w)
        left = goal - w.sum()
        room = np.where(w > 0, np.minimum(max_one - w, (max_theme - tot()) / np.maximum(np.array([(w[theme == g] > 0).sum() for g in theme]), 1)), 0.0).clip(0)
        if left <= 1e-10 or room.sum() <= 1e-12:
            break
        w = w + room * min(1.0, left / room.sum())
    return w


def cash_share(w) -> float:
    """權重合計不到 1 的部分：證據只來自一兩個主題時，不把整筆錢押上去。"""
    t = float(np.abs(np.asarray(w, float)).sum())
    return max(0.0, 1 - t) if t > 0 else 0.0


def free(m, t, corr, lam=.5, top=25, max_one=.10) -> np.ndarray:
    x = m * t ** 2 / (1 + t ** 2)
    if not np.abs(x).sum() > 0:
        return np.zeros(len(m))
    w = np.linalg.solve(corr + lam * np.eye(len(m)), x)
    keep = np.argsort(-np.abs(w))[:top]
    out = np.zeros(len(m))
    out[keep] = w[keep]
    return _cap(out, max_one)


def nnls_mv(mu: np.ndarray, S: np.ndarray, shrink: float = .5, iters: int = 2000) -> np.ndarray:
    """max wμ − ½ w'Σw，w ≥ 0；共變異往對角線收縮一半。座標下降，解到 KKT。回傳合計 1，或全零（沒有主題的扣成本報酬大於 0）。"""
    S = (1 - shrink) * S + shrink * np.diag(np.diag(S))
    w, d = np.zeros(len(mu)), np.maximum(np.diag(S), 1e-12)
    for _ in range(iters):
        old = w.copy()
        for j in range(len(mu)):
            w[j] = max(0.0, (mu[j] - S[j] @ w + S[j, j] * w[j]) / d[j])
        if np.abs(w - old).max() < 1e-12 * max(w.max(), 1e-12):
            break
    return w / w.sum() if w.sum() > 0 else w


class Tree:
    """兩層樹的加總（最小平方）。輸入是 0～15 的格子（缺值＝8，中間），所以樹只看得到名次。"""

    def __init__(self, rounds=60, eta=.08, min_leaf=400, bins=16):
        self.rounds, self.eta, self.min_leaf, self.bins, self.trees = rounds, eta, min_leaf, bins, []

    @staticmethod
    def codes(Z: np.ndarray, bins: int = 16) -> np.ndarray:
        return np.clip(((Z + .5) * bins).astype(np.int16), 0, bins - 1).astype(np.uint8)

    def _best(self, X, g, rows):
        """單一切點：找平方和減少最多的（因子, 切在哪格）。"""
        n, G = len(rows), float(g[rows].sum())
        best = (0.0, -1, 0, 0.0, 0.0)
        sub, gr, B = X[rows], g[rows], self.bins
        for j in range(X.shape[1]):
            c = np.bincount(sub[:, j], minlength=B).cumsum()[:-1]
            s = np.bincount(sub[:, j], weights=gr, minlength=B).cumsum()[:-1]
            ok = (c >= self.min_leaf) & (n - c >= self.min_leaf)
            if not ok.any():
                continue
            gain = np.where(ok, s ** 2 / np.maximum(c, 1) + (G - s) ** 2 / np.maximum(n - c, 1), -np.inf) - G ** 2 / n
            q = int(np.argmax(gain))
            if gain[q] > best[0]:
                best = (float(gain[q]), j, q, float(s[q] / c[q]), float((G - s[q]) / (n - c[q])))
        return best

    def fit(self, X: np.ndarray, y: np.ndarray) -> "Tree":
        r = y - y.mean()
        self.trees = []
        for _ in range(self.rounds):
            allr = np.arange(len(r))
            _, j, q, _, _ = self._best(X, r, allr)
            if j < 0:
                break
            left = X[:, j] <= q
            node = [j, q]
            step = np.zeros(len(r))
            for side in (left, ~left):
                rows = np.flatnonzero(side)
                _, k, p, a, b = self._best(X, r, rows)
                if k < 0:
                    v = float(r[rows].mean())
                    node.append((0, self.bins, v, v))
                    step[rows] = v
                else:
                    node.append((k, p, a, b))
                    step[rows] = np.where(X[rows, k] <= p, a, b)
            self.trees.append(node)
            r = r - self.eta * step
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        out = np.zeros(len(X))
        for j, q, l, u in self.trees:
            a, b = (np.where(X[:, k] <= p, x, y) for k, p, x, y in (l, u))
            out += self.eta * np.where(X[:, j] <= q, a, b)
        return out

    def importance(self, F: int) -> np.ndarray:
        c = np.zeros(F)
        for j, _, l, u in self.trees:
            c[j] += 1
            for x in (l, u):
                if x[1] < self.bins:
                    c[x[0]] += .5
        return c / max(c.sum(), 1)

    def pairs(self) -> dict:
        """第一層和第二層用到的因子對，出現幾次：交互作用在哪裡。"""
        out: dict = {}
        for j, _, l, u in self.trees:
            for x in (l, u):
                if x[1] < self.bins and x[0] != j:
                    k = (min(j, x[0]), max(j, x[0]))
                    out[k] = out.get(k, 0) + 1
        return dict(sorted(out.items(), key=lambda z: -z[1]))
