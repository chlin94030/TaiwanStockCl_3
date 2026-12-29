"""v3.53.0 權重橋（RC18 第 3.1 節、工單 03）：正式模型的每一個係數，從哪一層來、各來多少，加起來要等於最後的係數。

四層（config/default.yaml；B0 凍結，這裡只拆解、不改任何數字）
  精簡層     每次重估從資料挑出來的幾個因子
  成長或趨勢 短中線是固定的成長動能假說；長線是固定的趨勢錨
  價格假說   固定
  營收疊加   固定 15% 的「營收年增相對同業」
固定的三層可以直接從設定算出來；精簡層＝最後係數 − 固定三層。精簡層裡不該有「設定不准它挑的因子」，有的話表示設定和係數對不起來，check() 會抓到。"""
from __future__ import annotations

import pandas as pd

LAYERS = ("精簡層", "成長或趨勢", "價格假說", "營收疊加")
SCHEMA = 2


def _norm(d: dict | None, names: set, dirs: dict) -> dict:
    x = {f: float(v) * (dirs.get(f) or 1) for f, v in (d or {}).items() if f in names}
    s = sum(abs(v) for v in x.values()) or 1.0
    return {f: v / s for f, v in x.items()}


def shares(cfg: dict, h: str) -> dict:
    """四層的名目配置，合計 1。"""
    m, r = cfg["horizons"][h]["model"], cfg["research"]
    ov = sum(float(v) for v in (r.get("overlay") or {}).values())
    hyp, mid = float(m.get("hyp_blend") or 0), float(m.get("growth_blend") or 0) or float(m.get("anchor") or 0)
    k = 1 - ov
    return {"精簡層": k * (1 - hyp) * (1 - mid), "成長或趨勢": k * (1 - hyp) * mid, "價格假說": k * hyp, "營收疊加": ov}


def fixed(cfg: dict, h: str, names, dirs: dict | None = None) -> dict:
    """固定三層：{層: {因子: 係數}}。"""
    from .factors import REGISTRY
    names = set(names)
    dirs = dirs or {f: REGISTRY[f].direction for f in names if f in REGISTRY}
    m, r, s = cfg["horizons"][h]["model"], cfg["research"], shares(cfg, h)
    second = r.get("growth_hypothesis") if float(m.get("growth_blend") or 0) > 0 else r.get("momentum_anchor")
    hyp = (r.get("score_hypotheses") or {}).get(m.get("hypothesis") or "")
    return {"成長或趨勢": {f: s["成長或趨勢"] * v for f, v in _norm(second, names, dirs).items()}, "價格假說": {f: s["價格假說"] * v for f, v in _norm(hyp, names, dirs).items()},
            "營收疊加": {f: float(v) * (dirs.get(f) or 1) for f, v in (r.get("overlay") or {}).items() if f in names}}


def bridge(cfg: dict, h: str, final: dict, names=None, dirs: dict | None = None) -> pd.DataFrame:
    """一個期間：每個因子一列，四層與最後係數；精簡層是差額。"""
    names = list(names or final)
    fx = fixed(cfg, h, names, dirs)
    rows = []
    for f in names:
        a = {k: fx[k].get(f, 0.0) for k in fx}
        w = float(final.get(f, 0.0))
        q = w - sum(a.values())
        if abs(w) > 1e-9 or any(abs(v) > 1e-9 for v in a.values()):
            rows.append({"期間": h, "因子": f, "精簡層": q if abs(q) > 5e-7 else 0.0, **a, "最後係數": w})
    t = pd.DataFrame(rows, columns=["期間", "因子", *LAYERS, "最後係數"])
    return t.sort_values("最後係數", key=abs, ascending=False, ignore_index=True)


def check(cfg: dict, h: str, t: pd.DataFrame, tol: float = 2e-6) -> list[str]:
    """對不起來的地方；空清單＝全部對平。"""
    r, bad, s = cfg["research"], [], shares(cfg, h)
    ban = set(r.get("sparse_exclude") or ()) | set(r.get("inactive_factors") or ())
    if len(t) and abs(float(t["最後係數"].abs().sum()) - 1) > 1e-4:
        bad.append(f"係數絕對值合計 {float(t['最後係數'].abs().sum()):.4f}，不是 1")
    for x in t.to_dict("records"):
        if abs(sum(x[k] for k in LAYERS) - x["最後係數"]) > tol:
            bad.append(f"{x['因子']} 四層加起來不等於最後係數")
        if x["因子"] in ban and abs(x["精簡層"]) > tol:
            bad.append(f"{x['因子']} 不准進精簡層，卻有 {x['精簡層']:+.4f}")
    q = float(t["精簡層"].abs().sum()) if len(t) else 0.0
    if q > s["精簡層"] + 1e-4:
        bad.append(f"精簡層合計 {q:.4f}，超過名目 {s['精簡層']:.4f}")
    n = int((t["精簡層"].abs() > tol).sum()) if len(t) else 0
    if n > int(cfg["horizons"][h]["model"].get("k") or 99):
        bad.append(f"精簡層有 {n} 個因子，超過設定的 {cfg['horizons'][h]['model'].get('k')} 個")
    return bad


def concentration(final: dict) -> dict:
    """係數集中度：前三大、動能三項、營收、等效因子數。"""
    a = sorted((abs(float(v)) for v in final.values() if abs(float(v)) > 1e-9), reverse=True)
    s = sum(a) or 1.0
    g = lambda fs: sum(abs(float(final.get(f, 0))) for f in fs) / s                                        # noqa: E731
    return {"非零因子": len(a), "前三大": sum(a[:3]) / s, "動能三項": g(("t_rs120", "t_mom120x20", "t_high252")), "營收": g(("f_rev_rel", "f_rev_accel", "f_rev_high", "f_rev_yoy3", "f_rev_yoy", "f_rev_streak", "f_rev_surprise")),
            "等效因子數": s * s / (sum(x * x for x in a) or 1.0)}


def meta(res: dict, h: str, cfg: dict) -> dict:
    """匯出係數時一定要附的四個欄位：少了任何一個，匯入端直接拒收（同一份權重不會被換算兩次）。"""
    p = res.get("protocol") or {}
    return {"schema_version": SCHEMA, "weight_stage": "final", "label_horizon": (cfg["horizons"][h].get("model") or {}).get("label_horizon") or h, "fit_cutoff": str(p.get("last_date") or "")}


NEED = ("schema_version", "weight_stage", "label_horizon", "fit_cutoff")
STAGES = ("final",)


def read(rows, h: str) -> dict:
    """讀回匯出的係數，直接就是最後係數，不再套任何一層（同一份匯入兩次得到同一組數字）。
    四個欄位缺一個、階段不是 final、版本不認得、期間對不上、同一個因子出現兩次、絕對值合計不是 1：一律報錯，不猜。
    5 日健康表沒有這四個欄位，所以不會被當成短線的正式係數。"""
    t = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
    miss = [k for k in (*NEED, "期間", "因子", "最後係數") if k not in t.columns]
    if miss:
        raise ValueError("缺少欄位：" + "、".join(miss) + "；不能判斷這是哪一個階段的係數")
    t = t[t["期間"] == h]
    if not len(t):
        raise ValueError(f"這份檔案沒有 {h} 的係數")
    if set(t["schema_version"].astype(str)) != {str(SCHEMA)}:
        raise ValueError(f"格式版本是 {sorted(set(t['schema_version'].astype(str)))}，這一版只認得 {SCHEMA}")
    if not set(t["weight_stage"]) <= set(STAGES):
        raise ValueError(f"階段是 {sorted(set(map(str, t['weight_stage'])))}；只收最後係數，不替你補疊加")
    if t["fit_cutoff"].astype(str).str.len().lt(10).any() or t["因子"].duplicated().any():
        raise ValueError("估計截止日不完整，或同一個因子出現兩次")
    w = {str(f): float(v) for f, v in zip(t["因子"], t["最後係數"])}
    if abs(sum(map(abs, w.values())) - 1) > 1e-3:
        raise ValueError(f"係數絕對值合計 {sum(map(abs, w.values())):.4f}，不是 1")
    return w
