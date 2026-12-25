"""v3.49.6 研究治理：名目權重拆解、2³ 消融、探索與確認分池、檢定力、IC 警戒的誤報率（RC13 第 8、13 頁與另一份審查第 2 點）。

名目權重（B0 是四層混合，逐層按比例縮放；拿掉一層＝把它的混合比例設 0，其餘等比例放大）
    w = (1−o)·{(1−y)·[(1−x)·S + x·X] + y·P} + o·O
    S 資料估計的精簡因子、X 短中線＝成長假說／長線＝趨勢錨、P 價格假說、O 營收相對同業疊加；短中 x＝y 參數為 30%／50%，o＝15%
"""
from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import numpy as np

TRADING_DAYS = 245                                                # 台股一年約 245 個交易日
CONFIRM_K = 3                                                     # 確認池最多 3 條（H1、H2、H3），QS＋Holm
LAYERS = {"S": "資料估計（精簡因子）", "X": "成長假說（短中）／趨勢錨（長）", "P": "V24 價格假說", "O": "營收相對同業疊加"}
CELLS = {"W18": ("X", "P"), "W21": ("P",), "ABL-O": ("O",), "ABL-G": ("X",)}      # 影子線 → 拿掉哪幾層


def nominal(cfg: dict, h: str, remove=()) -> dict:
    """四層名目權重（合計 1）。拿掉的層記 0。"""
    m = cfg["horizons"][h]["model"]
    x = 0.0 if "X" in remove else float(m.get("growth_blend") or m.get("anchor") or 0.0)
    y = 0.0 if "P" in remove else float(m.get("hyp_blend") or 0.0)
    o = 0.0 if "O" in remove else float(sum((cfg["research"].get("overlay") or {}).values()))
    s = {"S": (1 - o) * (1 - y) * (1 - x), "X": (1 - o) * (1 - y) * x, "P": (1 - o) * y, "O": o}
    assert abs(sum(s.values()) - 1) < 1e-12
    return s


def ablation_table(cfg: dict) -> list[dict]:
    out = []
    for h in ("short", "mid", "long"):
        for nm, rm in {"B0": (), **CELLS}.items():
            out.append({"期間": h, "版本": nm, **{k: round(v, 6) for k, v in nominal(cfg, h, rm).items()}})
    return out


def factorial(value) -> dict:
    """2³ 消融：X、P、O 各自開關。value(frozenset(開啟的層)) → 指標（例如費後年化對數超額）。
    回傳 8 格、Shapley 分攤（三項合計＝全開−全關）、兩兩交互作用。單獨拿掉一層的差＝全開時的邊際，不等於貢獻，兩者並列。"""
    L = ("X", "P", "O")
    v = {frozenset(c): float(value(frozenset(c))) for r in range(4) for c in itertools.combinations(L, r)}
    full = frozenset(L)
    sh, last, first = {}, {}, {}
    for a in L:
        rest = [b for b in L if b != a]
        s = 0.0
        for r in range(3):
            for c in itertools.combinations(rest, r):
                c = frozenset(c)
                s += math.factorial(r) * math.factorial(2 - r) / 6 * (v[c | {a}] - v[c])
        sh[a], last[a], first[a] = s, v[full] - v[full - {a}], v[frozenset({a})] - v[frozenset()]
    inter = {a + b: v[full] - v[full - {a}] - v[full - {b}] + v[full - {a, b}] for a, b in itertools.combinations(L, 2)}
    return {"cells": {"".join(sorted(k)) or "只有S": x for k, x in v.items()}, "shapley": sh, "remove_one": last, "add_one": first, "interaction": inter,
            "total": v[full] - v[frozenset()]}


# ------------------------------------------------------------------ 常態分布（不加 scipy）
def _cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / math.sqrt(2))


def z_of(p: float) -> float:
    lo, hi = -12.0, 12.0
    for _ in range(200):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if _cdf(m) < p else (lo, m)
    return (lo + hi) / 2


def expected_max_z(n: int) -> float:
    """n 個獨立標準常態最大值的期望（數值積分，精確到 1e-6）。"""
    if n <= 1:
        return 0.0
    x = np.linspace(-9, 9, 20001)
    F = np.array([_cdf(t) for t in x]) ** n
    return float(np.trapezoid((x > 0) - F, x))


def power_row(n: int, days: int, alpha: float = 0.05, power: float = 0.8) -> dict:
    """同時看 n 條線、觀察 days 個交易日：單條要多大的年化資訊比率才過得了 Bonferroni、才有 80% 機會被看出來；全部沒用時最好的一條期望值。
    這是常態近似，只用來看探索線的量級；確認池的檢定力一律用 power_sim()（實際 QS 統計量＋Holm＋相關＋缺日的模擬），不引用這裡的數字。"""
    z = z_of(1 - alpha / n)
    yr = math.sqrt(TRADING_DAYS / days)
    return {"N": n, "T": days, "z": z, "min_ir": z * yr, "ir80": (z + z_of(power)) * yr, "null_best_ir": expected_max_z(n) * yr, "detect_ir05": 1 - _cdf(z - 0.5 / yr),
            "detect_ir10": 1 - _cdf(z - 1.0 / yr)}


def years_needed(ir: float, n: int = CONFIRM_K, alpha: float = 0.05, power: float = 0.8) -> float:
    return ((z_of(1 - alpha / n) + z_of(power)) / ir) ** 2


POWER_FILE = Path(__file__).resolve().parents[1] / "verification" / "qs" / "power.json"


def power_sim(T: int = 735, rho: float = 0.5, missing: float = 0.05, noise: str = "normal", path=None) -> dict | None:
    """v3.49.7 確認池檢定力：verification/qs/qs_power.c 的模擬結果（每格 20 萬次；T＝1470 為 5 萬次）。找不到就回傳 None，不退回常態近似。"""
    p = Path(path or POWER_FILE)
    if not p.is_file():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    return next((c for c in d["cells"] if c["T"] == T and abs(c["rho"] - rho) < 1e-9 and abs(c["missing"] - missing) < 1e-9 and c["noise"] == noise), None)


# ------------------------------------------------------------------ 月 IC 警戒
def two_in_a_row_rate(months: int = 12, p: float = 0.5) -> float:
    """months 個月裡至少出現一次「連兩月 IC<0」的機率（每月獨立、負的機率 p）。"""
    a, b, hit = 1.0, 0.0, 0.0                                     # a：上月非負、b：上月為負且尚未觸發
    for _ in range(months):
        a, b, hit = (a + b) * (1 - p), a * p, hit + b * p
    return hit


def binom_tail(n: int, k: int, p: float = 0.5) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k, n + 1))


def scan_rate(window: int = 12, need: int = 10, months: int = 12, p: float = 0.5, sims: int = 200_000, seed: int = 1) -> float:
    """滿 window 個月之後，連續觀察 months 個月，至少亮一次的機率（滾動視窗，模擬）。"""
    r = np.random.default_rng(seed)
    x = (r.random((sims, window - 1 + months)) < p).astype(np.int16)
    c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
    return float(((c[:, window:] - c[:, :-window]) >= need).any(axis=1).mean())


ALARM = {"window": 12, "need": 10}


def ic_alarm(monthly_ic) -> dict:
    """v3.49.6 新規則：最近 12 個不重疊月，負的 ≥ 10 個才亮黃燈（只觸發人工檢視，不改權重）。不滿 12 個月＝樣本不足，不亮。
    舊規則「連兩月負」在完全沒有訊號時一年有 90.8% 會亮，幾乎沒有資訊。"""
    x = [float(v) for v in (monthly_ic or []) if v is not None and v == v]
    w, k = ALARM["window"], ALARM["need"]
    if len(x) < w:
        return {"state": "樣本不足", "n": len(x), "neg": sum(v < 0 for v in x), "on": False}
    neg = sum(v < 0 for v in x[-w:])
    return {"state": "黃燈" if neg >= k else "正常", "n": len(x), "neg": neg, "on": neg >= k}


def alarm_table(ps=(0.5, 0.6, 0.7, 0.8, 0.9), windows: int = 12) -> list[dict]:
    """IC 警戒看得出問題的能力（RC14 第 14 頁）：每月 IC 為負的真實機率 p → 第一個完整視窗（12 個月）就亮的機率、連看 windows 個滾動視窗（共 11＋windows 個月）至少亮一次的機率。
    p＝0.5 是「沒有問題」的誤報率。它很慢也很鈍，不能當作模型仍然有效的證明。"""
    w, k = ALARM["window"], ALARM["need"]
    return [{"p_neg": p, "first_window": binom_tail(w, k, p), "months_first": w, "any_window": scan_rate(w, k, windows, p), "months_any": w - 1 + windows} for p in ps]


# ------------------------------------------------------------------ 名單的有效賭注
def realized_corr(R: np.ndarray, w=None) -> dict:
    """持股近 60 日報酬的實際相關：平均兩兩相關、有效賭注數（主成分熵）、前三檔風險貢獻。R：日 × 檔。"""
    R = np.asarray(R, float)
    R = R[np.isfinite(R).all(axis=1)]
    n = R.shape[1] if R.ndim == 2 else 0
    if len(R) < 20 or n < 2:
        return {"n": n, "days": len(R), "rho": None, "eff": None, "top3_risk": None}
    S = np.cov(R, rowvar=False)
    C = np.corrcoef(R, rowvar=False)
    w = np.full(n, 1 / n) if w is None else np.asarray(w, float) / np.sum(w)
    lam = np.clip(np.linalg.eigvalsh(C), 1e-12, None)
    p = lam / lam.sum()
    rc = w * (S @ w) / float(w @ S @ w)
    iu = np.triu_indices(n, 1)
    return {"n": n, "days": int(len(R)), "rho": float(C[iu].mean()), "eff": float(np.exp(-(p * np.log(p)).sum())), "top3_risk": float(np.sort(rc)[::-1][:3].sum()),
            "eff_weight": float(1 / (w ** 2).sum())}
