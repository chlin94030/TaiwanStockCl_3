"""v3.58.0 整戶風險：把三個期間的名單（或真的持股）合成一個帳戶再看，不是一張名單看一次（RC23-23、兩份審查的風險控制）。

單張名單限制「同產業最多 2 檔」擋不住三張名單同時選到同一檔。這裡先把同一檔股票在各期間、各批次的錢加起來，再算：
最大一檔、前三檔、最大產業、一起漲跌的最大一群（近 120 日扣掉 0050 之後的報酬相關 ≥ 0.5）、等效檔數（1／Σw²）。
超過上限就是「停止新增」；鎖住賣不掉的照實算在裡面，不假設能賣。這裡不下單，也不改名單。"""
from __future__ import annotations

import numpy as np

LIMIT = {"one": .15, "sector": .30, "cluster": .35, "names": 10}        # 單檔、單一產業、同一群、最少等效檔數；事先寫死，不隨名單調整
ZH = {"short": "短線", "mid": "中線", "long": "長線"}


def combine(lists: dict, split: dict | None = None, sector: dict | None = None, clusters: dict | None = None, locked: dict | None = None) -> dict | None:
    """lists＝{期間: [(代號, 在那張名單裡的權重)]}，權重合計 ≤ 1（不足的是現金）；split＝每個期間占整戶多少，沒給就平分。
    clusters＝{代號: 群}（沒給就不算那一項）；locked＝{代號: 整戶權重}，已經持有而且賣不掉的。"""
    hs = [h for h in lists if lists[h]]
    if not hs:
        return None
    sp = split or {h: 1 / len(hs) for h in hs}
    w: dict = dict(locked or {})
    src: dict = {t: {"鎖住"} for t in w}
    for h in hs:
        for t, x in lists[h]:
            w[str(t)] = w.get(str(t), 0.0) + float(x) * float(sp.get(h, 0.0))
            src.setdefault(str(t), set()).add(ZH.get(h, h))
    ws = sorted(w.items(), key=lambda q: -q[1])
    tot = sum(v for _, v in ws)
    by = lambda m: sorted(_sum(ws, m).items(), key=lambda q: -q[1]) if m else []                       # noqa: E731
    sec, clu = by(sector), by(clusters)
    eff = tot ** 2 / sum(v * v for _, v in ws) if tot > 0 else 0.0
    bad = []
    if ws[0][1] > LIMIT["one"] + 1e-9:
        bad.append(("one", f"{ws[0][0]} 一檔就占 {ws[0][1]:.0%}，上限 {LIMIT['one']:.0%}"))
    if sec and sec[0][1] > LIMIT["sector"] + 1e-9:
        bad.append(("sector", f"{sec[0][0]}占 {sec[0][1]:.0%}，上限 {LIMIT['sector']:.0%}"))
    if clu and clu[0][1] > LIMIT["cluster"] + 1e-9:
        bad.append(("cluster", f"一起漲跌的一群占 {clu[0][1]:.0%}，上限 {LIMIT['cluster']:.0%}"))
    if eff < LIMIT["names"]:
        bad.append(("names", f"等效只有 {eff:.1f} 檔，至少要 {LIMIT['names']} 檔"))
    return {"weights": dict(ws), "from": {t: sorted(src[t]) for t, _ in ws}, "n": len(ws), "seats": sum(len(lists[h]) for h in hs), "invested": tot, "top1": ws[0], "top3": sum(v for _, v in ws[:3]), "effective": eff, "sector": sec[0] if sec else None, "sectors": sec, "cluster": clu[0] if clu else None,
            "breach": [{"id": a, "text": b} for a, b in bad], "stop": bool(bad), "repeat": [t for t, _ in ws if len(src[t] - {"鎖住"}) >= 2]}


def _sum(ws: list, m: dict) -> dict:
    out: dict = {}
    for t, v in ws:
        g = m.get(t) or "未分類"
        out[g] = out.get(g, 0.0) + v
    return out


def groups(C: np.ndarray, names: list, rho: float = .5) -> dict:
    """{代號: 群}：相關 ≥ rho 的連在一起（連通圖）。C＝兩兩相關；群名用裡面排第一的那一檔。"""
    n = len(names)
    root = list(range(n))

    def find(a):
        while root[a] != a:
            a = root[a]
        return a
    for a in range(n):
        for b in range(a + 1, n):
            if np.isfinite(C[a, b]) and C[a, b] >= rho:
                x, y = find(a), find(b)
                root[max(x, y)] = min(x, y)
    return {names[a]: names[find(a)] for a in range(n)}


def resid_corr(R: np.ndarray, bench: np.ndarray, n: int = 120) -> np.ndarray:
    """近 n 個交易日、扣掉 0050 之後的兩兩相關。R＝[日, 檔]，最後一列是最近一天。"""
    r, b = np.nan_to_num(np.asarray(R, float)[-n:]), np.nan_to_num(np.asarray(bench, float)[-n:])
    r, b = r - r.mean(0), b - b.mean()
    e = r - np.outer(b, (b @ r) / max(float(b @ b), 1e-12))
    s = np.sqrt((e ** 2).sum(0))
    return (e.T @ e) / np.outer(np.where(s > 0, s, np.inf), np.where(s > 0, s, np.inf))


def jaccard(a, b) -> float:
    a, b = set(map(str, a)), set(map(str, b))
    return len(a & b) / len(a | b) if a | b else 0.0


def overlap(lists: dict) -> list[dict]:
    """三張名單兩兩有多像：共同幾檔、Jaccard（共同 ÷ 聯集）。"""
    hs = [h for h in ("short", "mid", "long") if lists.get(h)]
    return [{"a": ZH[x], "b": ZH[y], "same": len({str(t) for t, _ in lists[x]} & {str(t) for t, _ in lists[y]}), "jaccard": jaccard([t for t, _ in lists[x]], [t for t, _ in lists[y]])} for i, x in enumerate(hs) for y in hs[i + 1:]]


def html(x: dict | None, names: dict, repeat: bool = True) -> str:
    """三份名單合成一個帳戶：四條尺，白線是事先寫死的上限。names＝{代號: 名稱}。"""
    from .ui import esc
    if not x:
        return ""
    t = max(x["invested"], 1e-9)
    nm = lambda k: str(names.get(k) or k)                                                                  # noqa: E731
    bar = lambda zh, v, lim, who, over: f"<li class='{'over' if over else ''}'><b>{zh}<small>{esc(who)}</small></b><i><u style='width:{min(100, 100 * v):.0f}%'></u><s style='left:{100 * lim:.0f}%'></s></i><em>{v:.0%}</em></li>"      # noqa: E731
    o = bar("最大一檔", x["top1"][1] / t, LIMIT["one"], nm(x["top1"][0]), x["top1"][1] / t > LIMIT["one"])
    if x.get("sector"):
        o += bar("最大產業", x["sector"][1] / t, LIMIT["sector"], x["sector"][0], x["sector"][1] / t > LIMIT["sector"])
    if x.get("cluster"):
        o += bar("一起漲跌的一群", x["cluster"][1] / t, LIMIT["cluster"], f"{nm(x['cluster'][0])} 那一群", x["cluster"][1] / t > LIMIT["cluster"])
    e = x["effective"]
    o += f"<li class='{'over' if e < LIMIT['names'] else ''}'><b>等於幾檔<small>{x['n']} 檔，但大小不一</small></b><i><u style='width:{min(100, 5 * e):.0f}%'></u><s style='left:{5 * LIMIT['names']:.0f}%'></s></i><em>{e:.1f}</em></li>"
    k = len(x["breach"])
    return f"<div class='xp'><div class='h'>三份名單合成一個帳戶<small>{f'{k} 項超過上限：超過就不新增' if k else '都在上限內'}</small></div><ul>{o}</ul></div>"


CSS = """
.xp { margin:18px 0 0; padding-top:14px; border-top:1px solid var(--line2); } .xp .h { font-size:13px; font-weight:600; color:var(--strong); margin:0 0 4px; } .stMarkdown .xp .h small { margin-left:8px; font-size:12px !important; font-weight:400; color:var(--muted); } .stMarkdown .xp ul { list-style:none; display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:0 34px; width:100% !important; margin:0 !important; padding:0 !important; } .xp li { display:grid; grid-template-columns:132px minmax(0,1fr) 42px; gap:0 12px; align-items:center; margin:0 !important; padding:6px 0 !important; font-size:13px !important; } .xp b { font-weight:500; color:var(--strong); line-height:1.35; } .stMarkdown .xp b small { display:block; font-size:11.5px !important; font-weight:400; color:var(--muted); } .xp i { position:relative; display:block; height:8px; border-radius:4px; background:var(--track); } .xp u { position:absolute; left:0; top:0; bottom:0; border-radius:4px; background:var(--b); text-decoration:none; } .xp .over u { background:var(--warn); } .xp s { position:absolute; top:-4px; bottom:-4px; width:2px; margin-left:-1px; background:var(--strong); text-decoration:none; } .xp em { font-style:normal; text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .xp .over em { color:var(--warn); } @media (max-width:760px) { .stMarkdown .xp ul { grid-template-columns:1fr; } .xp li { grid-template-columns:118px minmax(0,1fr) 40px; } }
"""
