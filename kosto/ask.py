"""v3.57.0 「你的觀察，資料怎麼說」：把常見的看法拿去問全市場歷史資料，照實回答。

使用者 2027-01-01：「短線是否較著重漲勢動能，強勢股較不會受大環境影響？長線較重視趨勢或回測壓力？航運股也沒如預期的強？台股是不是比較不看實質營收或EPS，消息面影響股價較大？
（以上這些是個人觀感，還是以系統分析為重）」
答案每天由資料重算，不寫死：
  短線、長線、營收  每個因子的長期 t 值（每日研究的因子表；絕對值 2 以上才算數）
  抗不抗跌          近兩年大盤跌超過 1% 的日子，前一天就已經漲最多的兩成股票當天跌多少（全市場日報酬）
  集中的產業        已到期名單裡，席次最多的那個產業和其他席次比，誰的費後超額高
  消息              新聞沒有可以回測的歷史，直接說不能驗證；能驗證的「消息」只有月營收公布
因子的 t 值看的是「全市場平均」，名單只買 8 檔，兩件事的答案可以相反。所以每張卡另外寫「以前把同一個想法加進名單」的結果（PAST）。
只回答問題，不改模型；要改模型只能走登錄過的試驗線。"""
from __future__ import annotations

import html as _h
import warnings

import numpy as np

CHASE = ("t_mom20", "t_ma_align", "t_high20", "t_vol_surge")
CALM = ("t_max20", "k_calm", "t_rev5")
TREND = ("t_high252", "t_mom120x20", "t_rs120")
DIP = ("t_rev5", "f_pe_self", "g_seg_lag5")
SALES = ("f_rev_surprise", "f_rev_accel", "f_rev_high")
EPS = ("f_eps_yoy", "f_eps_rev")
ZH = {"t_mom20": "近 20 日漲最多", "t_ma_align": "均線多頭排列", "t_high20": "接近 20 日新高", "t_vol_surge": "爆量", "t_max20": "近 20 日沒有暴漲", "k_calm": "不追熱門", "t_rev5": "近 5 日跌多（拉回）", "t_high252": "接近一年新高", "t_mom120x20": "中期漲勢", "t_rs120": "半年贏過 0050",
      "f_pe_self": "本益比低於自己兩年水準", "g_seg_lag5": "同族群裡還沒漲", "f_rev_surprise": "營收比平常好", "f_rev_accel": "營收成長加速", "f_rev_high": "營收創新高", "f_eps_yoy": "EPS 年增", "f_eps_rev": "獲利上修"}


# 以前把同一個想法加進 8 檔名單，2021～2025 開發期每年多或少幾個百分點；mdd＝中線最大回撤淺幾個百分點。數字照抄協定裡的那一列（測試會核對）
PAST = {"calm": {"doc": "docs/v3.5_protocol.md", "row": "T2 非彩券股 15%", "short": -19.3, "mid": -16.5, "long": -11.5, "mdd": 14.9},
        "cap2": {"doc": "docs/v2.2_crash_protocol.md", "row": "C2 同產業最多 2 檔", "short": -4.2, "mid": -3.8, "long": -3.5, "mdd": 4.7},
        "surprise": {"doc": "docs/v1.9_protocol.md", "row": "f_rev_surprise (b) 營收驚喜，固定 15%", "short": -1.46, "mid": 4.59, "long": 5.59},
        "garp": {"doc": "docs/v3.9_protocol.md", "row": "Q3 成長合理價", "short": -3.7, "mid": -1.0, "long": 3.5, "mdd": 4.3},
        "seg": {"doc": "docs/v2.1_linkage_protocol.md", "row": "g_seg_mom20 (b) 固定 15%", "short": -1.7, "mid": -1.1, "long": -10.7},
        "no_trend": {"doc": "docs/v3.12_protocol.md", "row": "R4 長線不混價格假說", "long": -8.02, "mdd": 18.97}}


def esc(x) -> str:
    return _h.escape(str(x))


def tvals(ft, names: tuple) -> list[tuple[str, float]]:
    """因子表 → [(白話, 長期 t)]，沒有資料的不列。"""
    if ft is None or not len(ft):
        return []
    m = dict(zip(ft["factor"].astype(str), ft["t_all"].astype(float)))
    return [(ZH.get(n, n), m[n]) for n in names if n in m and np.isfinite(m[n])]


def _avg(xs: list[tuple[str, float]]) -> float:
    return float(np.mean([v for _, v in xs])) if xs else float("nan")


def past(k: str, agree: int, what: str, *hs: tuple[str, str], end: str = "中線跌得淺") -> tuple[str, str]:
    """以前加進 8 檔名單的結果：（標籤, 一句話）。agree＝和上面的 t 值同方向 1、相反 −1、說不上 0。"""
    z, w = PAST[k], lambda v: f"{'多' if v > 0 else '少'} {abs(v):.0f} 點"                                    # noqa: E731
    t = "、".join(f"{zh}{'每年' if i == 0 else ''}{w(z[h])}" for i, (h, zh) in enumerate(hs))
    return {1: "結論一致", -1: "結論相反"}.get(agree, "以前測過"), f"{what}：{t}" + (f"，{end} {z['mdd']:.0f} 點" if z.get("mdd") and end else "") + "（2021～2025）"


def _side(v: float) -> int:
    """t 值平均的方向：1.5 以上才算有方向（單一因子的門檻是 2，平均會被稀釋）。"""
    return 0 if not np.isfinite(v) or abs(v) < 1.5 else 1 if v > 0 else -1


def down_days(R: np.ndarray, amt: np.ndarray, special: list[int] | None = None, look: int = 60, days: int = 500, drop: float = -.01) -> dict | None:
    """大盤（成交金額前 800 名平均）跌超過 1% 的日子：前一天為止 60 日漲最多的兩成、漲最少的兩成、全體、指定族群，當天平均跌多少。"""
    R = np.asarray(R, float)
    T = len(R)
    if T < look + 60:
        return None
    lo = max(look + 1, T - days)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        cum = np.nancumsum(np.log1p(np.clip(R, -.5, None)), axis=0)
        am = np.nan_to_num(np.asarray(amt, float))
        ca = np.cumsum(am, axis=0)
        out = []
        for t in range(lo, T):
            size = ca[t - 1] - ca[max(0, t - 21)]
            pool = np.flatnonzero(np.isfinite(R[t]) & (size > 0))
            if len(pool) < 50:
                continue
            pool = pool[np.argsort(-size[pool])[:800]]
            mk = float(np.nanmean(R[t, pool]))
            if mk > drop:
                continue
            m = cum[t - 1, pool] - cum[t - 1 - look, pool]
            k = max(5, len(pool) // 5)
            o = np.argsort(-m)
            sp = [j for j in special or [] if np.isfinite(R[t, j])]
            out.append((mk, float(np.nanmean(R[t, pool[o[:k]]])), float(np.nanmean(R[t, pool[o[-k:]]])), float(np.nanmean(R[t, sp])) if len(sp) >= 3 else np.nan))
    if len(out) < 10:
        return None
    a = np.array(out)
    return {"n": len(a), "all": float(a[:, 0].mean()), "strong": float(a[:, 1].mean()), "weak": float(a[:, 2].mean()), "special": float(np.nanmean(a[:, 3])) if np.isfinite(a[:, 3]).any() else None, "worse": float((a[:, 1] < a[:, 0]).mean())}


def seats(df, sector: dict[str, str]) -> dict | None:
    """已到期席次：最集中的產業和其他產業比。df 欄位：date, h, ticker, excess_net_net, matured。
    v3.58.0（RC23-15）：平均和贏的比例都用扣成本後那一欄；沒有那一欄就不算，不退回扣成本前。另外給「同一天相減」的版本（每天一票）。"""
    if df is None or not len(df):
        return None
    d = df[df["matured"].astype(bool)].copy()
    col = "excess_net_net"
    if col not in d:
        return None
    d = d[np.isfinite(d[col].astype(float))]
    if len(d) < 24:
        return None
    d["_s"] = [sector.get(str(t), "") for t in d["ticker"]]
    top = d["_s"].value_counts().index[0]
    a, b = d[d["_s"] == top][col].astype(float), d[d["_s"] != top][col].astype(float)
    if len(a) < 8 or len(b) < 8:
        return None
    pair = None
    if "date" in d:
        q = d.assign(_t=d["_s"] == top, _v=d[col].astype(float)).groupby([*(["h"] if "h" in d else []), "date", "_t"])["_v"].mean().unstack()
        if {True, False} <= set(q.columns):
            v = (q[True] - q[False]).dropna()
            pair = {"days": int(len(v)), "diff": float(v.mean()), "median": float(v.median()), "wins": int((v > 0).sum())} if len(v) >= 8 else None
    return {"pair": pair, "sector": top, "n": int(len(a)), "share": float(len(a) / len(d)), "in": float(a.mean()), "out": float(b.mean()), "in_win": float((a > 0).mean()), "out_win": float((b > 0).mean()), "total": int(len(d))}


def build(tables: dict, dd: dict | None, st: dict | None, special_zh: str = "資安股") -> list[dict]:
    """五張問答卡。tables＝{short, mid, long: 因子表}。"""
    out = []
    ch, ca = tvals(tables.get("short"), CHASE), tvals(tables.get("short"), CALM)
    if ch and ca:
        a, b = _side(_avg(ch)), _side(_avg(ca))
        ans = "平均會輸，但飆股也在裡面" if a < 0 else "追漲有用" if a > 0 else "追漲沒有用" + ("，等它冷一點" if b > 0 else "")
        out.append({"q": "短線該追漲勢嗎？", "a": ans, "why": "往左＝以前這樣選，5 天後輸給別人" if a < 0 else "往右＝以前這樣選，5 天後贏過別人", "kind": "t", "rows": [*ch[:3], *ca[:3]], "note": "5 個交易日後，和同一天全市場比",
                    "but": past("calm", a, "8 檔名單加重「不暴漲」", ("short", "短線"), ("mid", "中線"))})
    if dd:
        g = dd["strong"] - dd["all"]
        rows = [("前 60 日漲最多的兩成", dd["strong"]), ("全市場平均", dd["all"]), ("前 60 日漲最少的兩成", dd["weak"])]
        if dd.get("special") is not None:
            rows.insert(1, (special_zh, dd["special"]))
        out.append({"q": "強勢股比較不受大盤影響嗎？", "a": "沒有，跌得更深" if g < -.0015 else "有，跌得比較少" if g > .0015 else "差不多，一樣會跌", "why": f"近兩年大盤跌超過 1% 的 {dd['n']} 天，當天平均跌多少", "kind": "p", "rows": rows, "note": f"其中 {dd['worse']:.0%} 的日子，強勢股跌得比平均深"})
    tr, di = tvals(tables.get("long"), TREND), tvals(tables.get("long"), DIP)
    if tr and di:
        a, b = _avg(tr[:2]), _avg(di[:1])
        ans = "看趨勢，站得穩比跌很多重要" if a >= b + .5 and a > 1 else "等拉回比較好" if b >= a + .5 and b > 1 else "兩邊差不多"
        out.append({"q": "長線看趨勢，還是等拉回？", "a": ans, "why": "往右＝以前這樣選，60 天後贏過別人", "kind": "t", "rows": [*tr[:3], *di[:2]], "note": "60 個交易日後，和同一天全市場比",
                    "but": past("no_trend", 1 if ans.startswith("看趨勢") else -1 if ans.startswith("等拉回") else 0, "8 檔名單拿掉趨勢", ("long", "長線"), end="跌得淺")})
    s1, e1 = tvals(tables.get("mid"), SALES), tvals(tables.get("mid"), EPS)
    if s1:
        a, b = _side(_avg(s1)), _side(_avg(e1)) if e1 else 0
        ans = ("看營收，不看 EPS 年增" if a > 0 and b <= 0 else "營收和 EPS 都看" if a > 0 else "這段資料看不出來")
        out.append({"q": "台股不看營收和 EPS 嗎？", "a": ans, "why": "股價反應的是「營收比預期好多少」，不是賺多少" if a > 0 else "絕對值 2 以上才算數", "kind": "t", "rows": [*s1, *e1[:2]], "note": "20 個交易日後；新聞沒有可回測的歷史，不能驗證",
                    "but": past("surprise", 1 if a > 0 else 0, "8 檔名單加重營收驚喜", ("mid", "中線"), ("long", "長線"), ("short", "短線"))})
    if st:
        g, pr = st["in"] - st["out"], st.get("pair")
        flip = pr is not None and abs(g) > .002 and (pr["diff"] > 0) != (g > 0)                                # 逐席平均和「同一天相減」方向相反：不下結論
        out.append({"q": f"名單集中在{st['sector']}，它有比較強嗎？", "a": "還分不出來，兩種算法方向相反" if flip else "沒有，反而拖累" if g < -.002 else "有，比其他強" if g > .002 else "沒有差別", "why": f"已到期的 {st['total']} 個席次裡占 {st['share']:.0%}", "kind": "p", "rows": [(st["sector"], st["in"]), ("其他產業", st["out"])], "note": f"扣成本後比 0050 多（少）多少；贏的比例 {st['in_win']:.0%} 對 {st['out_win']:.0%}",
                    "but": past("cap2", 0, "同產業最多 2 檔", ("mid", "中線"), end="跌得淺")})
    return out


# ------------------------------------------------------------------ 畫面
def _bars(rows: list, kind: str) -> str:
    """kind：t＝t 值（不到 2 畫淡）、p＝百分比、n＝原來的數字（相關係數）。"""
    m = max([abs(v) for _, v in rows] + [2.0 if kind == "t" else .001]) * 1.08
    li = ""
    for zh, v in rows:
        x = f"{v:+.1f}" if kind == "t" else f"{v:+.2f}" if kind == "n" else f"{100 * v:+.1f}%"
        x = x[1:] if not x.strip("+-0.%") else x.replace("-", "−")
        weak = kind == "t" and abs(v) < 2
        li += f"<li><span>{esc(zh)}</span><i><u class='{'p' if v >= 0 else 'n'}{' w' if weak else ''}' style='width:{50 * abs(v) / m:.1f}%'></u></i><b>{x}</b></li>"
    return f"<ul>{li}</ul>"


def cards(xs: list[dict]) -> str:
    li = "".join(f"<li><p class='q'>{esc(x['q'])}</p><h4>{esc(x['a'])}</h4><p>{esc(x['why'])}</p>{_bars(x['rows'], x['kind'])}{f"<p class='y'><b>{x['but'][0]}</b>{esc(x['but'][1])}</p>" if x.get('but') else ''}<p class='f'>{esc(x['note'])}{'。數字是 t 值，淡色＝不到 2，不算數' if x['kind'] == 't' else ''}</p></li>" for x in xs)
    return f"<ol class='ask'>{li}</ol>" if li else ""


CSS = """
.stMarkdown ol.ask { list-style:none; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; width:100% !important; margin:0 0 16px !important; padding:0 !important; } @media (min-width:681px) { .stMarkdown ol.ask:has(> li:nth-child(4):last-child) { grid-template-columns:repeat(2,minmax(0,1fr)); } } @media (max-width:1050px) { .stMarkdown ol.ask { grid-template-columns:repeat(2,minmax(0,1fr)); } } .ask > li { margin:0 !important; padding:16px 20px 12px !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); min-width:0; } .stMarkdown .ask p { margin:0 !important; font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; } .stMarkdown .ask p.q { font-size:13.5px !important; color:var(--text) !important; } .stMarkdown .ask h4 { margin:1px 0 2px !important; padding:0 !important; font-size:21px !important; font-weight:600 !important; line-height:1.4 !important; color:var(--strong) !important; } .stMarkdown .ask ul { list-style:none; width:100% !important; margin:10px 0 8px !important; padding:0 !important; } .ask li li { display:grid; grid-template-columns:minmax(96px,1.15fr) minmax(0,1fr) 48px; gap:10px; align-items:center; margin:0 !important; padding:3px 0 !important; font-size:12.5px !important; } .ask li li span { color:var(--text); } .ask i { position:relative; display:block; height:14px; background:linear-gradient(var(--faint),var(--faint)) 50% 0 / 1px 100% no-repeat; } .ask u { position:absolute; top:3px; height:8px; border-radius:3px; background:var(--b); } .ask u.p { left:50%; } .ask u.n { right:50%; background:var(--warn); } .ask u.w { opacity:.35; } .ask b { text-align:right; font-weight:600; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .ask p.y { margin:0 0 9px !important; padding:7px 11px !important; background:var(--panel2); border-radius:9px; color:var(--text) !important; } .ask p.y b { margin-right:8px; text-align:left; } .stMarkdown .ask p.f { font-size:12px !important; border-top:1px solid var(--line2); padding-top:7px; }
@media (max-width:680px) { .stMarkdown ol.ask { grid-template-columns:none; grid-auto-flow:column; grid-auto-columns:88%; gap:10px; overflow-x:auto; scroll-snap-type:x mandatory; padding:2px 2px 16px !important; margin-bottom:4px !important; scrollbar-width:none; } .ask > li { scroll-snap-align:start; padding:14px 16px 10px !important; } }
"""
