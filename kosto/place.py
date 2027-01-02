"""v3.57.0 「我的股票在哪一格」：輸入一檔，看它在產業鏈的第幾層、誰供貨給它、它賣給誰、重不重要、獨不獨特、跟誰一起漲跌。

給沒有科技背景的人看：文字在 kosto/learn.py 與 kosto/supply.py，這裡用真實資料算三把尺，再畫出來。
  重要性  有幾格直接和它做生意（供貨給它＋向它買），以及它停擺時往下幾格會受影響
  獨特性  同一格台股有幾家、它占這一格近三個月營收多少
  相關性  近 120 個交易日，和同一格、台積電、0050、其他各格的日報酬相關
供應關係是人工整理的常見關係，不代表有公開合約；只幫助理解，不進選股模型。"""
from __future__ import annotations

import html as _h
import re

import numpy as np

from . import learn as LN
from . import supply as S

DAYS = 120
AI = {2: "很高：營收大多來自 AI 與資料中心", 1: "一部分：AI 只是其中一種客戶", 0: "不高：主要看手機、面板或一般消費"}
_I = {  # 九層各一個線條小圖（24×24，自己畫的）
    "L1": "M12 3l7.8 4.5v9L12 21l-7.8-4.5v-9zM12 3v18M4.2 7.5L19.8 16.5M19.8 7.5L4.2 16.5", "L2": "M4 20l1-4L16 5l3 3L8 19zM14 7l3 3M4 20h16", "L3": "M12 3a9 9 0 100 18 9 9 0 000-18zM12 3v18M3 12h18M6 6.5h12M6 17.5h12",
    "L4": "M5 14l7 4 7-4M5 10l7 4 7-4-7-4z", "L5": "M4 5h16v14H4zM8 5v5h4v9M16 5v8h4", "L6": "M3 12h6M15 12h6M9 6v12M15 6v12", "L7": "M12 12m-2 0a2 2 0 104 0 2 2 0 10-4 0M12 10c0-5 5-6 6-3s-3 4-5 4M14 12c5 0 6 5 3 6s-4-3-4-5M12 14c0 5-5 6-6 3s3-4 5-4M10 12c-5 0-6-5-3-6s4 3 4 5",
    "L8": "M5 4h14v5H5zM5 10h14v5H5zM5 16h14v4H5zM8 6.5h.01M8 12.5h.01M8 18h.01", "L9": "M12 3l5 18M12 3L7 21M8.7 15h6.6M10 9.5h4M4 7h16"}


def esc(x) -> str:
    return _h.escape(str(x))


def _n0(v) -> str:
    """整數百分點：+3、−12、0。"""
    return "–" if v is None or v != v else "0" if abs(100 * v) < .5 else f"{100 * v:+.0f}".replace("-", "−")


def icon(l: str) -> str:
    return f"<svg class='pl-i' viewBox='0 0 24 24' aria-hidden='true'><path d='{_I[l]}'/></svg>"


def walk(g: str, down: bool = True) -> set[str]:
    """沿著供應關係一路走：直接與間接的下游（或上游）。"""
    nx = S.customers if down else S.suppliers
    seen, todo = set(), [g]
    while todo:
        for q in nx(todo.pop()):
            if q not in seen and q != g:
                seen.add(q)
                todo.append(q)
    return seen


def cell_of(t: str, sector: str) -> tuple[str | None, bool]:
    """（在哪一格, 是不是推定的）。代表個股名單優先；沒列到的電子股用產業鏈標籤推定；非電子＝None。"""
    g = S.groups_of(t)
    if g:
        return g[0], False
    from .chain import label
    q = S.primary_group(t, label(t, sector))
    return (q, True) if q in S.SUBGROUPS else (None, False)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() >= 60 and a[ok].std() > 0 and b[ok].std() > 0 else float("nan")


def locate(B, t: str, sectors: list, names: list) -> dict | None:
    """這一檔的全部資料；查不到代號回傳 None。"""
    ix = {str(q): j for j, q in enumerate(B.tickers)}
    j = ix.get(str(t))
    if j is None:
        return None
    raw = str(B.meta["sectors"][j])
    g, guess = cell_of(str(t), raw)
    R = np.asarray(B.a["R"], float)[-DAYS:]
    me = R[:, j]
    rev = np.nansum(np.asarray(B.a["REV_M"], float)[-3:], axis=0) if "REV_M" in B.a else np.full(len(B.tickers), np.nan)
    mc = np.nan_to_num(np.asarray(B.a["MCAP"] if "MCAP" in B.a else B.a["CAP"], float)[-1])

    def grp(ts):
        q = [ix[x] for x in ts if x in ix and ix[x] != j]
        return np.nanmean(R[:, q], axis=1) if q else np.full(len(R), np.nan)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rel = sorted(((k, _corr(me, grp([x for x, _ in d["members"]]))) for k, d in S.SUBGROUPS.items()), key=lambda q: -(q[1] if q[1] == q[1] else -9))
        rel = [q for q in rel if q[1] == q[1]]
        out = {"t": str(t), "name": names[j], "sector": sectors[j], "g": g, "guess": guess, "corr": {"tsmc": _corr(me, R[:, ix["2330"]]) if "2330" in ix and str(t) != "2330" else None, "0050": _corr(me, np.asarray(B.a["BENCH"], float)[-DAYS:])}, "rel": rel}
        if g:
            d = S.SUBGROUPS[g]
            ts = list(dict.fromkeys([x for x, _ in d["members"]] + [str(t)]))
            out["role"] = next((r for x, r in d["members"] if x == str(t)), "")
            out["corr"]["cell"] = _corr(me, grp(ts))
        else:
            ts = [str(q) for k, q in enumerate(B.tickers) if str(B.meta["sectors"][k]) == raw]
            out["corr"]["cell"] = _corr(me, grp(ts))
    ps = [ix[x] for x in ts if x in ix]
    tot = float(np.nansum(rev[ps])) if len(ps) else 0.0
    use, by = (rev, "近三個月營收") if tot > 0 and np.isfinite(rev[j]) and rev[j] > 0 else (mc, "市值")
    s = float(np.nansum(use[ps])) or 1.0
    top = sorted(ps, key=lambda q: -np.nan_to_num(use[q]))
    out |= {"n": len(ps), "share": float(use[j] / s), "by": by, "place": top.index(j) + 1, "peers": [{"t": str(B.tickers[q]), "name": names[q], "share": float(np.nan_to_num(use[q]) / s)} for q in top[:6]]}
    if g:
        dn, up = walk(g), walk(g, False)
        out |= {"up": S.suppliers(g), "down": S.customers(g), "reach": len(dn), "need": len(up), "all": len(S.SUBGROUPS) - 1, "layer": S.SUBGROUPS[g]["layer"], "ai": S.SUBGROUPS[g]["ai"]}
    return out


# ------------------------------------------------------------------ 畫面
def floors(on: str | None = None) -> str:
    """九層一排：由上游到下游，亮起來的是它的位置。"""
    li = "".join(f"<li class='{'on' if k == on else ''}'><i>{icon(k)}</i><b>{esc(n.removeprefix('延伸：'))}</b><span>{esc(a.split('：')[0].removeprefix('像'))}</span></li>" for k, n, _, a in S.LAYERS)
    me = next((f"<p class='pl-fl'><b>{esc(n)}</b>{esc(a)}</p>" for k, n, _, a in S.LAYERS if k == on), "")
    return f"<ol class='pl-f' aria-label='電子業九層，由上游到下游'>{li}</ol>{me}"


def _chips(gs: list[str], none: str) -> str:
    return "<ul>" + ("".join(f"<li><a href='./chain?g={q}' target='_self'>{esc(S.group_name(q))}</a></li>" for q in gs[:7]) or f"<li class='no'>{esc(none)}</li>") + "</ul>"


def flow(g: str, me: str = "這一格") -> str:
    """一格的上下游：誰供貨給它、它自己、它賣給誰。"""
    wy = LN.CELL.get(g, ("", "", ""))[0]
    return (f"<div class='pl-w'><div class='c'><span>誰供貨給它</span>{_chips(S.suppliers(g), '原料商、國外設備')}</div><div class='c me'><span>{esc(me)}</span><b>{esc(S.group_name(g))}</b><em>{esc(wy)}</em></div>"
            f"<div class='c'><span>它賣給誰</span>{_chips(S.customers(g), '直接賣給國外品牌與雲端業者')}</div></div>")


LINKS = max(len(S.suppliers(g)) + len(S.customers(g)) for g in S.SUBGROUPS)                                # 往來最多的那一格（晶圓代工、伺服器組裝）＝滿格


def _links(me: str) -> str:
    """和它同一把尺：往來最多的五格，外加它自己。"""
    n = {g: len(S.suppliers(g)) + len(S.customers(g)) for g in S.SUBGROUPS}
    top = sorted(n, key=lambda g: -n[g])[:5]
    li = "".join(f"<li class='{'on' if g == me else ''}'><a href='./chain?g={g}' target='_self'>{esc(re.split('（|・', S.group_name(g))[0])}</a><i><u style='width:{100 * n[g] / LINKS:.0f}%'></u></i><em>{n[g]}</em></li>" for g in (top if me in top else [*top[:4], me]))
    return f"<ul class='pr'>{li}</ul>"


def _meter(zh: str, big: str, word: str, v: float, tip: str, body: str = "") -> str:
    return f"<div class='pl-m'><div class='h'>{zh}<em>{esc(word)}</em></div><b>{big}</b><i><u style='width:{100 * max(0, min(1, v)):.0f}%'></u></i><p>{esc(tip)}</p>{body}</div>"


def _lv(v: float, hi: float, lo: float) -> str:
    return "高" if v >= hi else "低" if v < lo else "中"


def _corr_rows(x: dict) -> str:
    c, zh = x["corr"], (("cell", "同一格的公司" if x["g"] else "同產業的公司"), ("tsmc", "台積電"), ("0050", "0050"))
    li = "".join(f"<li><span>{a}</span><i><u style='width:{100 * max(0, c[k]):.0f}%'></u></i><em>{c[k]:.2f}</em></li>" for k, a in zh if c.get(k) is not None and c[k] == c[k])
    return f"<ul class='cr'>{li}</ul>" if li else ""


def four(items: list[tuple]) -> str:
    """30 秒看懂：固定四格——位置、重要性、獨特性、連動（v3.58.0）。items＝[(標題, 大字, 一句話, 等級 0–3 或 None)]。"""
    bar = lambda k: "" if k is None else "<i>" + "".join("<s class='on'></s>" if q < k else "<s></s>" for q in range(3)) + "</i>"      # noqa: E731
    li = "".join(f"<li><span>{esc(a)}{bar(k)}</span><b>{esc(b)}</b><p>{esc(c)}</p></li>" for a, b, c, k in items)
    return f"<ol class='pl-4'>{li}</ol>"


SRC = "<p class='pl-src'><b>資料可信度</b>上下游＝產業的一般關係，人工整理，不代表這家公司真的有往來；占比＝這裡收錄的公司近三個月營收，不是全球市占；連動＝近一年股價算出來的。</p>"


def page(x: dict) -> str:
    """一檔股票的完整說明：先四格看懂，再看圖，數字收在最後。"""
    g = x["g"]
    pe = "".join(f"<li class='{'on' if q['t'] == x['t'] else ''}'><a href='./stock?s={esc(q['t'])}' target='_self'>{esc(q['name'])}</a><i><u style='width:{100 * q['share']:.0f}%'></u></i><em>{q['share']:.0%}</em></li>" for q in x["peers"])
    ps = f"<ul class='pr'>{pe}</ul>"
    uq = max(x["share"], 1 / max(1, x["n"]) if x["n"] <= 3 else 0)
    cc = x["corr"].get("cell")
    cw = "和同一格幾乎同進退" if cc is not None and cc >= .6 else "會跟著同一格走" if cc is not None and cc >= .35 else "走自己的路"
    rel = [q for q in x["rel"] if q[0] != g][:3]
    rt = "最像：" + "、".join(S.group_name(q) for q, _ in rel) if rel else ""
    if g:
        d = S.SUBGROUPS[g]
        lid, lname, _, ana = next(q for q in S.LAYERS if q[0] == d["layer"])
        _, uqt, see = LN.CELL.get(g, ("", "", ""))
        hd = (f"<div class='pl-h'><i>{icon(lid)}</i><div><p>第 {lid[1:]} 層，{esc(lname)}{'（依產業標籤推定）' if x['guess'] else ''}</p><h3>{esc(x['name'])}<small>{esc(x['t'])}</small>　在「{esc(d['name'])}」這一格</h3><p class='s'>{esc(d['plain'])}{f'它在這裡做：{esc(x["role"])}。' if x.get('role') else ''}</p><p class='a'>{esc(ana)}</p></div></div>")
        fl = flow(g, "它這一格")
        lk = len(x["up"]) + len(x["down"])
        ms = (_meter("重要性", f"{lk}<small>格直接和它做生意</small>", "整條鏈的樞紐" if lk >= 7 else "中" if lk >= 3 else "偏低" if lk else "不在主線上", lk / LINKS,
                     (f"{len(x['up'])} 格供貨給它、{len(x['down'])} 格向它買" if lk else "獨立的應用，不在晶片到伺服器的主線上") + (f"；它一停擺，往下 {x['reach']} 格都會受影響" if x["reach"] else "；做出來就賣到國外" if lk else "") + "。", _links(x["g"]))
              + _meter("獨特性", f"{x['share']:.0%}<small>占這一格</small>", _lv(uq, .4, .12), x["share"], f"{x['n']} 家裡排第 {x['place']}（{x['by']}）。{uqt}", ps)
              + _meter("相關性", f"{cc:.2f}" if cc is not None and cc == cc else "–", cw, cc if cc == cc and cc is not None else 0, rt, _corr_rows(x)))
        nt = f"<ul class='pl-n'><li><span>看什麼數字</span><b>{esc(see)}</b></li><li><span>和 AI 的關係</span><b>{esc(AI[d['ai']])}</b></li></ul>"
        imp = 3 if lk >= 7 else 2 if lk >= 3 else 1
        q4 = four([("位置", f"第 {lid[1:]} 層　{lname.removeprefix('延伸：')}", ana.split("：")[-1].split("；")[0].split("。")[0], None),
                   ("重要性", "樞紐" if imp == 3 else "中" if imp == 2 else "偏低", f"停擺會影響往下 {x['reach']} 格" if x["reach"] else "最後一站，直接賣出去" if lk else "獨立應用，不在主線", imp),
                   ("獨特性", _lv(uq, .4, .12), uqt.split("；")[0].split("，")[0] if uqt else f"{x['n']} 家裡排第 {x['place']}", {"高": 3, "中": 2, "低": 1}[_lv(uq, .4, .12)]),
                   ("連動", cw, (f"最像{S.group_name(rel[0][0])}" if rel else "沒有特別像誰"), None if cc is None or cc != cc else 3 if cc >= .6 else 2 if cc >= .35 else 1)])
        return f"<section class='pl'>{hd}{q4}{floors(d['layer'])}{fl}<details class='ky-n'><summary>排第幾、跟誰一起漲跌</summary><div class='pl-3'>{ms}</div>{nt}</details>{SRC}</section>"
    q = LN.sector(x["sector"])
    hd = f"<div class='pl-h'><i>{icon('L9')}</i><div><p>不在電子業的鏈上</p><h3>{esc(x['name'])}<small>{esc(x['t'])}</small>　{esc(x['sector'])}</h3><p class='s'>{esc(q[0]) + '。' if q else '這個產業還沒有整理說明。'}</p></div></div>"
    fl = f"<div class='pl-w'><div class='c'><span>向誰買</span><p>{esc(q[1])}</p></div><div class='c me'><span>它在做什麼</span><b>{esc(x['sector'])}</b><em>{esc(q[0])}</em></div><div class='c'><span>賣給誰</span><p>{esc(q[2])}</p></div></div>" if q else ""
    ms = (_meter("在同業的分量", f"{x['share']:.0%}<small>占同產業</small>", _lv(x["share"], .2, .04), x["share"], f"{x['n']} 家裡排第 {x['place']}（{x['by']}）", ps) + _meter("相關性", f"{cc:.2f}" if cc is not None and cc == cc else "–", "和同業一起漲跌" if cc is not None and cc >= .5 else "和同業不太同步", cc if cc == cc and cc is not None else 0, rt.replace("最像", "電子業裡最像"), _corr_rows(x)))
    nt = f"<ul class='pl-n'><li><span>看什麼數字</span><b>{esc(q[3])}</b></li></ul>" if q else ""
    lv = _lv(x["share"], .2, .04)
    q4 = four([("位置", x["sector"], "不在電子業的鏈上", None), ("重要性", lv, f"同業 {x['n']} 家裡排第 {x['place']}", {"高": 3, "中": 2, "低": 1}[lv]),
               ("獨特性", f"占同業 {x['share']:.0%}", "只算這裡收錄的公司", 3 if x["share"] >= .4 else 2 if x["share"] >= .12 else 1), ("連動", "和同業同步" if cc is not None and cc >= .5 else "不太同步", rt.replace("最像：", "電子業裡最像").split("、")[0] or "沒有特別像誰", None if cc is None or cc != cc else 3 if cc >= .6 else 2 if cc >= .35 else 1)])
    return f"<section class='pl'>{hd}{q4}{fl}<details class='ky-n'><summary>排第幾、跟誰一起漲跌</summary><div class='pl-3 two'>{ms}</div>{nt}</details>{SRC}</section>"


# ------------------------------------------------------------------ 全景圖
def map_(heat: dict[str, dict], sel: str | None = None, mine: set | None = None) -> str:
    """九層 × 三十八格：顏色＝近 20 日比大盤強或弱，點一格看細節；mine＝你有的股票在哪幾格。heat＝{代號: {x20, n, lead}}。"""
    out = ""
    for k, n, desc, ana in S.LAYERS:
        cs = ""
        for g, d in S.SUBGROUPS.items():
            if d["layer"] != k:
                continue
            x = heat.get(g) or {}
            v = x.get("x20")
            a = 0 if v is None or v != v else min(1, abs(v) / .12)
            c = "" if a < .08 else ("up" if v > 0 else "dn")
            cs += (f"<a class='{c}{' on' if g == sel else ''}' style='--a:{.08 + .3 * a:.2f}' href='./chain?g={g}' target='_self'><b>{esc(d['name'])}</b><span>{_n0(v)}</span>"
                   f"{'<em>AI 核心</em>' if d['ai'] == 2 else ''}{'<em class=my>你有</em>' if mine and g in mine else ''}</a>")
        out += f"<li><div class='l'><i>{icon(k)}</i><div><b>{k[1:]}　{esc(n)}</b><span>{esc(ana)}</span></div></div><div class='g'>{cs}</div></li>"
    cu = "".join(f"<li><b>{esc(n)}</b>{esc(d)}</li>" for n, d in S.CUSTOMERS)
    return f"<ol class='pl-map'>{out}</ol><div class='pl-cu'><b>最後賣給</b><ul>{cu}</ul></div>"


CSS = """
/* ================= v3.57.0 產業鏈 ================= */
.stMarkdown ol.pl-4 { list-style:none; display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:10px; width:100% !important; margin:16px 0 0 !important; padding:0 !important; } .pl-4 > li { min-width:0; margin:0 !important; padding:11px 14px 10px !important; border-radius:12px; background:var(--panel2); border:1px solid var(--line2); } .pl-4 li > span { display:flex; justify-content:space-between; align-items:center; font-size:12px; color:var(--muted); } .pl-4 i { display:inline-flex; gap:3px; } .pl-4 s { width:12px; height:6px; border-radius:2px; background:var(--track); text-decoration:none; } .pl-4 s.on { background:var(--b); } .pl-4 li > b { display:block; margin-top:3px; font-size:16px; font-weight:600; line-height:1.4; color:var(--strong); } .stMarkdown .pl-4 p { margin:2px 0 0 !important; font-size:12.5px !important; line-height:1.5 !important; color:var(--muted) !important; } .stMarkdown p.pl-src { margin:14px 0 0 !important; padding-top:10px; border-top:1px solid var(--line2); font-size:12px !important; line-height:1.6 !important; color:var(--muted) !important; } .pl-src b { font-weight:600; margin-right:8px; } @container (max-width:640px) { .stMarkdown ol.pl-4 { grid-template-columns:1fr 1fr; gap:8px; } .pl-4 > li { padding:9px 11px !important; } .pl-4 li > b { font-size:15px; } }
.pl-i { width:24px; height:24px; fill:none; stroke:currentColor; stroke-width:1.5; stroke-linecap:round; stroke-linejoin:round; display:block; }
.pl { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:20px 22px 18px; margin:0 0 18px; container-type:inline-size; width:100%; box-sizing:border-box; } .pl-h { display:grid; grid-template-columns:52px minmax(0,1fr); gap:0 16px; align-items:start; } .pl-h > i { display:flex; align-items:center; justify-content:center; width:52px; height:52px; border-radius:12px; background:var(--gbg); color:var(--accent); } .stMarkdown .pl-h p { margin:0 !important; font-size:13px !important; line-height:1.6 !important; color:var(--muted) !important; } .stMarkdown .pl-h h3 { margin:0 0 4px !important; padding:0 !important; font-size:20px !important; line-height:1.4 !important; font-weight:600 !important; color:var(--strong) !important; font-family:var(--sans,inherit) !important; } .stMarkdown .pl-h h3 small { font-size:13px !important; font-weight:400; color:var(--muted); margin-left:8px; } .stMarkdown .pl-h .s { font-size:14.5px !important; color:var(--text) !important; } .stMarkdown .pl-h .a { margin-top:2px !important; }
.stMarkdown ol.pl-f { list-style:none; display:grid; grid-template-columns:repeat(9,minmax(0,1fr)); gap:0; margin:18px 0 0 !important; padding:0 !important; width:100% !important; } .pl-f > li { position:relative; margin:0 !important; padding:0 4px !important; text-align:center; font-size:12px !important; line-height:1.4 !important; } .pl-f > li::before { content:''; position:absolute; top:19px; left:calc(-50% + 22px); right:calc(50% + 22px); height:2px; background:var(--line); } .pl-f > li:first-child::before { display:none; } .pl-f i { display:flex; align-items:center; justify-content:center; width:38px; height:38px; margin:0 auto 6px; border-radius:50%; border:1.5px solid var(--line); color:var(--faint); background:var(--panel); } .pl-f i svg { width:19px; height:19px; } .pl-f b { display:block; font-size:12.5px; font-weight:500; color:var(--muted); } .pl-f span { display:block; font-size:11.5px; color:var(--faint); overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .pl-f .on i { background:var(--b); border-color:var(--b); color:var(--panel); box-shadow:0 0 0 5px color-mix(in srgb,var(--b) 16%,transparent); } .pl-f .on b { color:var(--strong); font-weight:600; } .pl-f .on span { color:var(--accent); }
.stMarkdown p.pl-fl { display:none; margin:10px 0 0 !important; font-size:13px !important; line-height:1.6 !important; color:var(--muted) !important; } .pl-fl b { font-weight:600; color:var(--accent); margin-right:8px; }
.pl-w { display:grid; grid-template-columns:minmax(0,1fr) minmax(0,1.05fr) minmax(0,1fr); gap:30px; margin:20px 0 0; align-items:stretch; } .pl-w .c { position:relative; border:1px solid var(--line); border-radius:12px; padding:12px 14px; min-width:0; } .pl-w .c + .c::before { content:''; position:absolute; left:-23px; top:50%; width:14px; height:14px; margin-top:-8px; border-right:2px solid var(--faint); border-top:2px solid var(--faint); transform:rotate(45deg); } .pl-w .c > span { display:block; font-size:12px; color:var(--muted); margin-bottom:6px; } .pl-w .me { border-color:var(--b); background:color-mix(in srgb,var(--b) 7%,transparent); } .pl-w .me b { display:block; font-size:16px; font-weight:600; color:var(--strong); line-height:1.4; } .pl-w .me em { font-style:normal; font-size:13px; line-height:1.55; color:var(--text); } .stMarkdown .pl-w ul { list-style:none; display:flex; flex-wrap:wrap; gap:6px; margin:0 !important; padding:0 !important; width:100% !important; } .pl-w li { margin:0 !important; padding:0 !important; font-size:13px !important; line-height:1.5 !important; } .pl-w li a { display:block; padding:3px 9px; border-radius:7px; background:var(--panel2); color:var(--strong) !important; text-decoration:none !important; } .pl-w li.no { color:var(--muted); } .stMarkdown .pl-w p { margin:0 !important; font-size:14px !important; color:var(--strong) !important; }
.pl-3 { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:26px; margin:20px 0 0; padding-top:18px; border-top:1px solid var(--line2); } .pl-3.two { grid-template-columns:repeat(2,minmax(0,1fr)); } .pl-m { min-width:0; } .pl-m .h { font-size:13px; font-weight:600; color:var(--strong); display:flex; justify-content:space-between; gap:8px; } .pl-m .h em { font-style:normal; font-weight:500; color:var(--accent); } .pl-m > b { display:block; font-size:28px; font-weight:600; line-height:1.3; letter-spacing:-.02em; color:var(--strong); font-variant-numeric:tabular-nums; } .stMarkdown .pl-m > b small { font-size:13px !important; font-weight:400; letter-spacing:0; color:var(--muted); margin-left:5px; } .pl-m > i { display:block; height:7px; border-radius:4px; background:var(--track); overflow:hidden; margin:4px 0 7px; } .pl-m u { display:block; height:100%; background:var(--b); text-decoration:none; } .stMarkdown .pl-m p { margin:0 0 8px !important; font-size:12.5px !important; line-height:1.6 !important; color:var(--muted) !important; }
.stMarkdown .pl-m ul { list-style:none; margin:0 !important; padding:0 !important; width:100% !important; } .pl-m li { display:grid; grid-template-columns:minmax(64px,auto) minmax(0,1fr) 36px; gap:10px; align-items:center; margin:0 !important; padding:3px 0 !important; font-size:12.5px !important; color:var(--muted); } .pl-m li a { color:var(--text) !important; text-decoration:none !important; } .pl-m li i { display:block; height:6px; border-radius:3px; background:var(--track); overflow:hidden; } .pl-m li em { font-style:normal; text-align:right; font-variant-numeric:tabular-nums; color:var(--text); } .pl-m li u { background:var(--faint); } .pl-m li.on u { background:var(--b); } .pl-m li.on a { font-weight:600; color:var(--strong) !important; } .pl-m .cr u { background:var(--b); }
.stMarkdown ul.pl-n { list-style:none; display:grid; grid-template-columns:repeat(auto-fit,minmax(260px,1fr)); gap:10px; margin:18px 0 0 !important; padding:0 !important; width:100% !important; } .pl-n li { margin:0 !important; padding:10px 14px !important; border-radius:10px; background:var(--panel2); font-size:13px !important; } .pl-n span { display:block; font-size:12px; color:var(--muted); } .pl-n b { font-weight:500; color:var(--strong); }
.stMarkdown ol.pl-map { list-style:none; margin:0 0 12px !important; padding:0 !important; width:100% !important; background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); overflow:hidden; } .pl-map > li { display:grid; grid-template-columns:224px minmax(0,1fr); gap:16px; margin:0 !important; padding:12px 18px !important; border-top:1px solid var(--line2); align-items:center; } .pl-map > li:first-child { border-top:0; } .pl-map .l { display:grid; grid-template-columns:32px minmax(0,1fr); gap:10px; align-items:start; } .pl-map .l > i { color:var(--accent); padding-top:2px; } .pl-map .l b { display:block; font-size:14.5px; font-weight:600; color:var(--strong); } .pl-map .l span { display:block; font-size:12px; line-height:1.5; color:var(--muted); } .pl-map .g { display:flex; flex-wrap:wrap; gap:7px; } .pl-map .g a { display:inline-flex; align-items:center; gap:8px; padding:6px 11px; border-radius:9px; background:var(--panel2); border:1px solid transparent; text-decoration:none !important; } .pl-map .g a b { font-size:13px; font-weight:500; color:var(--strong); } .pl-map .g a span { font-size:12.5px; font-weight:600; color:var(--muted); font-variant-numeric:tabular-nums; } .pl-map .g .up { background:color-mix(in srgb,var(--up) calc(var(--a)*100%),var(--panel)); } .pl-map .g .dn { background:color-mix(in srgb,var(--dn) calc(var(--a)*100%),var(--panel)); } .pl-map .g .up span { color:var(--up); } .pl-map .g .dn span { color:var(--dn); } .pl-map .g .on { border-color:var(--strong); } .pl-map .g em { font-style:normal; font-size:11px; padding:0 5px; border-radius:4px; background:var(--gbg); color:var(--gtx); } .pl-map .g .my { background:var(--strong); color:var(--panel); }
.pl-q { display:flex; flex-wrap:wrap; gap:7px; align-items:center; padding-top:30px; margin-bottom:12px; font-size:13px; } .pl-q span { color:var(--muted); margin-right:4px; } .stMarkdown .pl-q a { padding:5px 11px; border-radius:8px; border:1px solid var(--line); background:var(--panel); color:var(--text) !important; text-decoration:none !important; } .pl-q a:hover { border-color:var(--b); } .cm-lg { display:flex; flex-wrap:wrap; gap:4px 18px; font-size:12.5px; color:var(--muted); margin:0 0 8px; } .cm-lg span { display:inline-flex; align-items:center; gap:6px; } .cm-lg i { width:12px; height:12px; border-radius:3px; } .cm-lg .up { background:color-mix(in srgb,var(--up) 34%,var(--panel)); } .cm-lg .dn { background:color-mix(in srgb,var(--dn) 34%,var(--panel)); }
.pl-cu { display:grid; grid-template-columns:auto minmax(0,1fr); gap:14px; align-items:start; font-size:13px; margin:0 0 16px; padding:0 4px; } .pl-cu > b { font-weight:600; color:var(--strong); line-height:1.9; } .stMarkdown .pl-cu ul { list-style:none; display:flex; flex-wrap:wrap; gap:4px 20px; margin:0 !important; padding:0 !important; } .pl-cu li { margin:0 !important; padding:0 !important; font-size:12.5px !important; line-height:1.9 !important; color:var(--muted); } .pl-cu li b { color:var(--text); font-weight:600; margin-right:6px; }
@media (max-width:760px) { .pl-q { padding-top:0; } .pl { padding:16px 16px 14px; } .pl-h { grid-template-columns:42px minmax(0,1fr); gap:0 12px; } .pl-h > i { width:42px; height:42px; } .stMarkdown .pl-h h3 { font-size:17px !important; } .pl-f > li { padding:0 !important; } .pl-f > li::before { top:14px; left:calc(-50% + 14px); right:calc(50% + 14px); } .pl-f i { width:28px; height:28px; margin:0 auto; } .pl-f i svg { width:15px; height:15px; } .pl-f b, .pl-f span { display:none; } .pl-f .on i { box-shadow:0 0 0 4px color-mix(in srgb,var(--b) 16%,transparent); } .stMarkdown p.pl-fl { display:block !important; } .pl-w { grid-template-columns:1fr; gap:22px; } .pl-w .c + .c::before { left:50%; top:-20px; margin:0 0 0 -7px; transform:rotate(135deg); width:11px; height:11px; } .pl-3, .pl-3.two { grid-template-columns:1fr; gap:18px; } .pl-map > li { grid-template-columns:1fr; gap:8px; padding:12px 14px !important; } .pl-cu { grid-template-columns:1fr; gap:2px; } }
"""
