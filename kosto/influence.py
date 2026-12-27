"""v3.50.0 每條線實際押在哪裡（RC16 T09）。只描述，不改任何權重。

權重寫 10% 不代表影響力就是 10%：同一個母池裡，因子會互相加強或抵消。每個換股日算兩個數字：
名目＝|權重| 依因子族加總，合計 100%。
實際＝這一族的分數對總分變異的貢獻：cov(族分數, 總分) ÷ var(總分)，合計 100%；和總分反向的族是負的。
另外列最大單一因子、有效因子數（1 ÷ Σ 權重占比²）、前八名和 B0 重疊幾檔、整個母池的名次相關。
"""
from __future__ import annotations

import numpy as np

from .families import ORDER, of

FAMILIES = ORDER
LINES = ("EQ4-C0", "EQ4", "EV8", "W21", "Q-EQ", "Q16", "OPT-EHO", "KX")
KEEP = 60


def _fam(names: list[str], w=None) -> np.ndarray:
    """每個因子屬於第幾族（kosto/families.py）。v3.51.0：以前認不得的代號一律算籌碼，Q16 的扣大盤動能（t_rmom240）因此被記成籌碼；
    現在代號沒列就失敗；停用的連動族（−1）只要有權重也失敗。"""
    g = {n: i for i, n in enumerate(FAMILIES)}
    k = np.array([g.get(of(f), -1) for f in names])
    if w is not None and (np.abs(np.asarray(w, float))[k < 0] > 1e-9).any():
        raise ValueError("有權重落在不在歸因表裡的族：" + "、".join(f for f, q, v in zip(names, k, w) if q < 0 and abs(v) > 1e-9))
    return k


def one(Z: np.ndarray, w: np.ndarray, fam: np.ndarray) -> dict | None:
    """一天。Z＝母池 × 因子（置中的百分位），w＝權重。總分沒有變異就回 None。"""
    w = np.asarray(w, float)
    a = np.abs(w)
    if a.sum() <= 0:
        return None
    P = np.zeros((len(Z), len(FAMILIES)))
    for k in range(len(FAMILIES)):
        P[:, k] = np.asarray(Z[:, fam == k], float) @ w[fam == k]
    s = P.sum(1)
    v = float(((s - s.mean()) ** 2).sum())
    if v <= 1e-15:
        return None
    share = a / a.sum()
    return {"nominal": [float(share[fam == k].sum()) for k in range(len(FAMILIES))], "actual": [float(((P[:, k] - P[:, k].mean()) * (s - s.mean())).sum() / v) for k in range(len(FAMILIES))],
            "max": float(share.max()), "max_i": int(share.argmax()), "eff_n": float(1 / (share ** 2).sum()), "score": s, "parts": P}


def dropped(P: np.ndarray, s: np.ndarray, top: int = 8) -> list[int]:
    """拿掉一族（分數減掉那一族）以後，前 top 名會換掉幾席。v3.51.0（RC17 5.1 之四）：分數變異貢獻說的是橫斷面起伏，這個才是對名單的影響。"""
    best = lambda x: set(np.argsort(-x, kind="stable")[:top].tolist())                       # noqa: E731
    b = best(s)
    return [len(b - best(s - P[:, k])) for k in range(P.shape[1])]


def _rank(x: np.ndarray) -> np.ndarray:
    o = np.empty(len(x))
    o[np.argsort(x, kind="stable")] = np.arange(len(x))
    return o


def profile(view, W: list, names: list[str], dates, base: dict | None = None, keep: int = KEEP, top: int = 8) -> dict:
    """最近 keep 個換股日。base＝{期別: (母池代號, 分數)}，用來算和 B0 的重疊與名次相關；母池相同才比。"""
    from .lines350 import cross_share
    names = [*names, "h_conc_res"]
    rows, keepers = [], {}
    n = len(W)
    for i in range(max(0, n - keep), n):
        if W[i] is None:
            continue
        w = np.asarray(W[i], float)
        x = one(view.Z[i], w, _fam(names[:len(w)], w))
        if x is None:
            continue
        m, s, P = np.asarray(view.members[i]), x.pop("score"), x.pop("parts")
        keepers[i] = (m, s)
        r = {"date": str(dates[i])[:10], "pool": len(m), **{k: (round(v, 4) if isinstance(v, float) else [round(q, 4) for q in v] if isinstance(v, list) else v) for k, v in x.items()}, "max_f": names[x["max_i"]]}
        r.pop("max_i")
        r["drop"] = dropped(P, s, top)
        r["cross"] = round(cross_share({f: float(v) for f, v in zip(names, w) if abs(v) > 1e-12}), 4)
        b = (base or {}).get(i)
        if b is not None and len(b[0]) == len(m) and (b[0] == m).all():
            r["overlap"] = int(len(set(np.argsort(-s, kind="stable")[:top]) & set(np.argsort(-b[1], kind="stable")[:top])))
            r["corr"] = round(float(np.corrcoef(_rank(s), _rank(b[1]))[0, 1]), 3)
        rows.append(r)
    if not rows:
        return {}
    avg = {k: [round(float(np.mean([r[k][j] for r in rows])), 4) for j in range(len(FAMILIES))] for k in ("nominal", "actual", "drop")}
    for k in ("max", "eff_n", "overlap", "corr", "cross"):
        v = [r[k] for r in rows if k in r]
        if v:
            avg[k] = round(float(np.mean(v)), 3)
    return {"avg": avg, "now": rows[-1], "daily": rows, "_scores": keepers}


def screen_gap(R, h: str, view, W16: list, n: int = 12, top: int = 8) -> dict:
    """畫面上的綜合分（C2：全市場百分位 → 族內平均 → 族等權）和影子線 W16（同一個母池裡的線性加總）差多少：同一天、同一批母池成員。"""
    from . import composite as CM
    el = CM.eligible(R.B)
    idx = [i for i in range(len(W16)) if W16[i] is not None][-n:]
    P, fams = CM.family_pct(R.B, h, rows=np.array(idx), elig=el)
    S = CM.combine(P, np.full(len(fams), 1.0 / len(fams)))
    cs, ov = [], []
    for k, i in enumerate(idx):
        m = np.asarray(view.members[i])
        a, b = np.asarray(S[k])[m], view.Z[i] @ np.asarray(W16[i], float)
        g = np.isfinite(a)
        if g.sum() < 30:
            continue
        cs.append(float(np.corrcoef(_rank(a[g]), _rank(b[g]))[0, 1]))
        ov.append(len(set(m[g][np.argsort(-a[g], kind="stable")[:top]]) & set(m[g][np.argsort(-b[g], kind="stable")[:top]])))
    return {"days": len(cs), "corr": round(float(np.mean(cs)), 3), "overlap": round(float(np.mean(ov)), 2)} if cs else {}


def run(R, res: dict) -> dict:
    """每日研究呼叫。回傳 {"families", "h": {期間: {線: profile}}, "errors"}；還沒到起算日的新線也算，因為這裡沒有報酬。"""
    from . import tournament as T
    from .watch import variant
    out: dict = {"families": list(FAMILIES), "top": 8, "keep": KEEP, "h": {}, "errors": []}
    F = list(R.B.factors)
    for h, hb in (res.get("horizons") or {}).items():
        if not (hb or {}).get("chosen_pool"):
            continue
        rule, size = hb["chosen_pool"]["rule"], int(hb["chosen_pool"]["size"])
        v = T.variant_of(R, h, T.base_params(R.cfg, h))
        W, _ = R.schedule(rule, size, h, v)
        view, spec = R.view(rule, size), R.spec(h, v)
        b = profile(view, W, F, R.B.sig_dates)
        if not b:
            continue
        base = b.pop("_scores")
        out["h"][h] = {"B0": b}
        for k in LINES:
            try:
                x = variant(R, k, h, rule, size, v, W, spec)
                if x is None:
                    continue
                p = profile(x[2] if len(x) > 2 else view, x[0], F, R.B.sig_dates, base)
                if p:
                    p.pop("_scores")
                    out["h"][h][k] = p
            except Exception as e:  # noqa: BLE001  一條線失敗不影響其他線
                out["errors"].append(f"{k} {h}：{type(e).__name__} {str(e)[:80]}")
        try:
            out.setdefault("screen", {})[h] = screen_gap(R, h, view, variant(R, "W16", h, rule, size, v, W, spec)[0])
        except Exception as e:  # noqa: BLE001
            out["errors"].append(f"畫面綜合分對照 {h}：{type(e).__name__} {str(e)[:80]}")
    return out


def rows(x: dict) -> list[dict]:
    """攤平成一列一天（CSV 用）。"""
    f = x["families"]
    return [{"期間": h, "線": k, "換股日": r["date"], "母池檔數": r["pool"], **{f"名目_{n}": r["nominal"][i] for i, n in enumerate(f)}, **{f"實際_{n}": r["actual"][i] for i, n in enumerate(f)}, **({f"拿掉換幾席_{n}": r["drop"][i] for i, n in enumerate(f)} if "drop" in r else {}), "跨市場沒有重現": r.get("cross", ""),
             "最大單一因子": r["max_f"], "最大單一權重": r["max"], "有效因子數": r["eff_n"], "前八名和B0重疊": r.get("overlap", ""), "名次和B0相關": r.get("corr", "")}
            for h, ls in x["h"].items() for k, p in ls.items() for r in p["daily"]]
