"""v3.50.0 新登錄的四條探索線與治理協議（docs/v3.50.0_protocol.md）。權重全部寫死，看到前瞻資料之前就固定；改數字＝新代號。

Q-EQ     RC16 第 5.1 節的十三個因子，四族各 25%、族內三個各三分之一。先回答「換成員」有沒有用。
Q16      同一批因子，族內依開發期 t 值加權（單項上限 10%）。和 Q-EQ 只差這一件事。
OPT-EHO  另一份審查第 3.3 節：三個期間各自一組權重，拿掉相對強度（和中期動能重疊 83%）與 EPS 反推，補回估值與防追高。

KX       一半 B0（照當期重估的權重）、一半 OPT-EHO；同一個母池與交易規則。這一版的整合候選。

四條都是看過歷史才寫的，只有 2026-12-29 之後的前瞻算數；歷史數字只能列為歸因。
"""
from __future__ import annotations

import numpy as np

SINCE = "2026-12-29"
FAM_Q = {"short": (("t_high252", "t_rmom240", "t_rev5"), ("f_rev_accel", "f_rev_high", "f_rev_surprise"), ("f_ep", "f_bp", "f_dy"), ("t_lowidio_rc11", "t_lowvol", "t_max20")),
         "mid": (("t_high252", "t_rmom240", "t_mom120x20"), ("f_rev_accel", "f_rev_high", "f_rev_surprise"), ("f_ep", "f_bp", "f_dy"), ("t_lowidio_rc11", "t_lowvol", "t_max20"))}
FAM_Q["long"] = FAM_Q["mid"]
Q16 = {  # 百分比；a＝1＋clip(開發期 t, 0, 3)，w＝min(10%, c·a)，二分找 c 讓每族合計 25%。tests/test_v3500_rc16.py 從驗證報告重算核對
    "short": {"t_high252": 8.46, "t_rmom240": 7.48, "t_rev5": 9.06, "f_rev_accel": 8.34, "f_rev_high": 8.33, "f_rev_surprise": 8.33, "f_ep": 8.80, "f_bp": 7.41, "f_dy": 8.79, "t_lowidio_rc11": 8.42, "t_lowvol": 8.17, "t_max20": 8.41},
    "mid": {"t_high252": 10.00, "t_rmom240": 8.74, "t_mom120x20": 6.26, "f_rev_accel": 8.04, "f_rev_high": 8.94, "f_rev_surprise": 8.02, "f_ep": 9.32, "f_bp": 6.36, "f_dy": 9.32, "t_lowidio_rc11": 8.90, "t_lowvol": 7.57, "t_max20": 8.53},
    "long": {"t_high252": 10.00, "t_rmom240": 7.60, "t_mom120x20": 7.40, "f_rev_accel": 7.97, "f_rev_high": 8.09, "f_rev_surprise": 8.94, "f_ep": 8.47, "f_bp": 6.92, "f_dy": 9.61, "t_lowidio_rc11": 9.42, "t_lowvol": 8.02, "t_max20": 7.56}}
OPT = {  # 負號＝和登錄方向相反（f_size＝−ln 市值，負的就是偏好大公司）
    "short": {"f_rev_surprise": 10, "f_rev_accel": 10, "f_rev_rel": 8, "f_ep": 10, "f_dy": 8, "t_lowidio_rc11": 10, "t_max20": 10, "t_limitup20": -5, "t_lowvol": 5, "t_high252": 8, "t_mom120x20": 4, "h_conc_res": 6, "f_size": -6},
    "mid": {"f_rev_surprise": 6, "f_rev_accel": 10, "f_rev_high": 8, "f_rev_rel": 6, "f_ep": 10, "f_dy": 8, "f_bp_rc11": 4, "t_lowidio_rc11": 10, "t_max20": 8, "t_limitup20": -4, "t_high252": 10, "t_mom120x20": 4, "h_conc_res": 6, "f_size": -6},
    "long": {"f_rev_accel": 10, "f_rev_high": 8, "f_rev_rel": 8, "f_ep": 10, "f_dy": 12, "f_bp_rc11": 6, "t_lowidio_rc11": 10, "t_max20": 8, "t_high252": 10, "t_mom120x20": 4, "h_conc_res": 4, "f_roe": 4, "f_size": -6}}
KX_MIX = 0.5                                                                  # KX＝(1 − 0.5) × B0 ＋ 0.5 × OPT-EHO，兩邊權重絕對值各自先歸一
KEYS = ("Q-EQ", "Q16", "OPT-EHO", "KX")

# ---------------------------------------------------------------- 治理協議（RC16 問題 2、4；另一份審查第 4.3 節 1、3）
NOT_REPRODUCED = ("t_rs120", "t_mom120x20", "t_high252", "t_lowidio",          # 搬到標普 500（2004–2026、含下市）沒有一項支持的台股因子：第五輪 0／12
                  "n_smooth", "n_overnight", "n_intraday", "n_illiq", "n_turncv")          # 第六輪 0／15
CROSS_CAP = 0.15                                                              # 之後新登錄的候選版本：上面這幾個因子的權重合計上限；B0 與已登錄的線不回頭改
EXEMPT = {"Q-EQ", "Q16"}                                                      # 和規則同一天登錄、照審查者寫死的規格（中長線 16.3～17.4%），改了就不是「只差一件事」
REBIRTH = {"months": 6, "lists": {"short": 52, "mid": 12, "long": 12},
           "text": "停用的線不能用原代號復活。要重來：用新代號登錄（計入多重試驗數）、寫明和舊線的差別、至少凍結 6 個月，再從零累積不重疊前瞻名單（中長線 12 份、短線 52 份）重新審議。"}


def weights(key: str, h: str) -> dict:
    """{因子: 權重}，絕對值合計 1。"""
    if key == "Q-EQ":
        return {f: .25 / 3 for fam in FAM_Q[h] for f in fam}
    t = Q16[h] if key == "Q16" else OPT[h]
    s = sum(abs(v) for v in t.values())
    return {f: v / s for f, v in t.items()}


def cross_share(w: dict) -> float:
    return sum(abs(v) for f, v in w.items() if f in NOT_REPRODUCED) / max(sum(abs(v) for v in w.values()), 1e-12)


def check_cap(key: str, w: dict) -> str | None:
    """新候選的先驗上限；超過就回傳原因（登錄時要擋）。"""
    x = cross_share(w)
    return None if x <= CROSS_CAP + 1e-9 or key in EXEMPT else f"{key}：跨市場沒有重現的因子合計 {x:.1%}，超過 {CROSS_CAP:.0%}"


def rebirth_ok(stopped_at: str, registered_at: str, old_id: str, new_id: str, n_lists: int, h: str) -> tuple[bool, str]:
    import pandas as pd
    a, b = pd.Timestamp(stopped_at), pd.Timestamp(registered_at)
    if new_id == old_id:
        return False, "不能沿用原代號"
    if b < a + pd.DateOffset(months=REBIRTH["months"]):
        return False, f"凍結未滿 {REBIRTH['months']} 個月"
    need = REBIRTH["lists"][h]
    return (n_lists >= need, "可以重新審議" if n_lists >= need else f"不重疊前瞻名單 {n_lists}／{need} 份")


def growth_norm(cfg: dict) -> dict:
    """成長假說的歸一權重（合計 1.000，四位小數，尾差補在最大項）。設定檔保留原始值 0.93：執行時本來就會除以合計，改寫設定檔會讓 B0 的浮點尾數與設定指紋改變，所以只在說明與畫面用這一組。"""
    g = {k: float(v) for k, v in cfg["research"]["growth_hypothesis"].items()}
    s = sum(g.values())
    r = {k: round(v / s, 4) for k, v in g.items()}
    k = max(r, key=r.get)
    r[k] = round(r[k] + 1 - sum(r.values()), 4)
    return r


def build(R, key: str, h: str, rule: str, size: int, spec, base: list | None = None):
    """watch.variant 用：（權重序列, 回測設定[, 母池檢視]）；缺因子回傳 None。集保集中度歷史不足的期別記中性 0，比重保留，不分給別人。base＝B0 的權重序列（只有 KX 用）。"""
    F, w = list(R.B.factors), weights("OPT-EHO" if key == "KX" else key, h)
    if any(f not in F for f in w if f != "h_conc_res"):
        return None
    v = np.zeros(len(F) + (1 if "h_conc_res" in w else 0), np.float32)
    for f, x in w.items():
        v[-1 if f == "h_conc_res" else F.index(f)] = x
    W = [v] * R.S
    if key == "KX":
        if base is None:
            return None
        pad = np.zeros(len(v) - len(F))
        W = [None if b is None else ((1 - KX_MIX) * np.r_[np.asarray(b, float) / max(float(np.abs(b).sum()), 1e-12), pad] + KX_MIX * v).astype(np.float32) for b in base]
    if "h_conc_res" not in w:
        return W, spec
    from .extra import add_column
    from .optimize import PoolView
    view = R.view(rule, size)
    v2 = add_column(R, view, [("h_conc_res", 1.0)]) or PoolView(view.members, [np.c_[z, np.zeros(len(z), np.float32)] for z in view.Z])
    return W, spec, v2
