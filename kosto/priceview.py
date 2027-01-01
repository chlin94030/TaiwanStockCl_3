"""v3.57.0 價位參考：八檔放在同一把尺上。中間那條直線是現價，往左看離警戒價多遠，往右看離追價上限多近。

以前這一頁由上到下是回測成績、五張小卡、檢驗、名單變動、兩張圓餅、八張大卡，手機要滑 17,000 px 才看完。
現在第一眼只回答三件事：現價在不在參考買進區、哪一檔最接近警戒價、這次換了誰；其他收在「想看更多」。
尺的刻度是「離現價幾 %」，八檔共用，所以上下可以直接比。只描述位置，不寫買賣動作。"""
from __future__ import annotations

import html as _h
import math

LO, HI = -.22, .12                                                     # 尺最多畫到這裡；更遠的貼邊，數字照寫


def esc(x) -> str:
    return _h.escape(str(x))


def ok(v) -> bool:
    try:
        return v is not None and math.isfinite(float(v))
    except (TypeError, ValueError):
        return False


def num(v: float) -> str:
    return f"{v:,.0f}" if v >= 1000 else f"{v:.1f}" if v >= 100 else f"{v:.2f}"


def pct(v: float, d: int = 1) -> str:
    return f"{100 * v:+.{d}f}%".replace("-", "−")


def where(px, lo, hi, cap, al) -> tuple[str, str]:
    """現價在哪一段：（說法, 等級）。只說位置。"""
    if not all(ok(v) for v in (px, lo, hi, cap, al)):
        return "沒有價位", ""
    if px < al:
        return "低於警戒價", "bad"
    if px < lo:
        return "低於參考區", "low"
    if px <= hi:
        return "在參考區", "in"
    return ("略高於參考區", "near") if px <= cap else ("高於追價上限", "high")


def scale(rows: list[dict]) -> tuple[float, float]:
    """八檔共用的左右邊界（離現價幾 %）。"""
    v = [r[k] / r["px"] - 1 for r in rows if ok(r.get("px")) and r["px"] > 0 for k in ("lo", "hi", "cap", "al") if ok(r.get(k))]
    if not v:
        return -.12, .05
    return max(LO, min(v) - .012), min(HI, max(.02, max(v) + .012))


def ticks(a: float, b: float) -> list[float]:
    st = .05 if b - a > .13 else .02
    return [round(k * st, 4) for k in range(math.ceil(a / st), math.floor(b / st) + 1)]


def ruler(r: dict, a: float, b: float, w: int = 460, h: int = 46, fs: float = 12) -> str:
    """一檔一條：藍帶＝參考買進區、金帶＝到追價上限、紅紫短線＝警戒價、圓點＝現價。"""
    px = r.get("px")
    if not ok(px) or not all(ok(r.get(k)) for k in ("lo", "hi", "cap", "al")):
        return "<p class='no'>這一檔現在沒有參考價位</p>"
    X = lambda v: max(4.0, min(w - 4.0, 6 + (v / px - 1 - a) / (b - a) * (w - 12)))                      # noqa: E731
    y, x0 = h * .36, 6 + (0 - a) / (b - a) * (w - 12)
    xl, xh, xc, xa = X(r["lo"]), X(r["hi"]), X(r["cap"]), X(r["al"])
    o = f"<path class='b' d='M4 {y:.1f}H{w - 4}'/>"
    o += f"<rect class='z' x='{xl:.1f}' y='{y - 5:.1f}' width='{max(2, xh - xl):.1f}' height='10' rx='2'/><rect class='c' x='{xh:.1f}' y='{y - 5:.1f}' width='{max(1.5, xc - xh):.1f}' height='10' rx='2'/>"
    o += f"<path class='a' d='M{xa:.1f} {y - 8:.1f}V{y + 8:.1f}'/><path class='n' d='M{x0:.1f} 0V{h}'/><circle cx='{x0:.1f}' cy='{y:.1f}' r='6'/>"
    zt, at, ct = f"{num(r['lo'])}～{num(r['hi'])}", num(r["al"]), num(r["cap"])
    tw = lambda s: len(s) * fs * .56                                                                      # noqa: E731
    zx = min(max((xl + xh) / 2, tw(zt) / 2 + 2), w - tw(zt) / 2 - tw(ct) - 14)
    ax = min(max(xa, tw(at) / 2 + 2), zx - tw(zt) / 2 - tw(at) / 2 - 8)
    cx = max(min(xc + tw(ct) / 2, w - tw(ct) / 2 - 2), zx + tw(zt) / 2 + tw(ct) / 2 + 8)
    ty = h - 3
    if ax >= tw(at) / 2:
        o += f"<text class='a' x='{ax:.1f}' y='{ty}' text-anchor='middle'>{at}</text>"
    o += f"<text class='z' x='{zx:.1f}' y='{ty}' text-anchor='middle'>{zt}</text><text class='c' x='{cx:.1f}' y='{ty}' text-anchor='middle'>{ct}</text>"
    lab = f"現價 {num(px)}，警戒價 {at}，參考買進區 {zt}，追價上限 {ct}"
    return f"<svg viewBox='0 0 {w} {h}' style='--fs:{fs}px' role='img' aria-label='{lab}'><title>{lab}</title>{o}</svg>"


def axis(a: float, b: float, w: int = 460, fs: float = 11.5) -> str:
    o = ""
    for t in ticks(a, b):
        x = 6 + (t - a) / (b - a) * (w - 12)
        if x < 16 or x > w - 16 and t:
            continue
        o += f"<text x='{x:.1f}' y='13' text-anchor='middle' class='{'n' if not t else ''}'>{'現價' if not t else pct(t, 0)}</text>"
    return f"<svg viewBox='0 0 {w} 18' style='--fs:{fs}px' aria-hidden='true'>{o}</svg>"


def sizes(f, wide: tuple, mid: tuple, narrow: tuple) -> str:
    """電腦、平板、手機各畫一張，字才不會跟著圖一起縮小；電腦和平板看的是這一欄有多寬，不是螢幕多寬。"""
    return f"<div class='pv-w'><div class='w'>{f(*wide)}</div><div class='m'>{f(*mid)}</div></div><div class='pv-n'>{f(*narrow)}</div>"


def board(rows: list[dict], note: str = "") -> str:
    """rows：{n, t, name, w, px, px_html, chg_html, lo, hi, cap, al, word（可省略）, tone, new}。"""
    if not rows:
        return ""
    a, b = scale(rows)
    li = ""
    for r in rows:
        wd, tn = where(r.get("px"), r.get("lo"), r.get("hi"), r.get("cap"), r.get("al"))
        wd = r.get("word") or esc(wd)
        far = f"離警戒 {abs(100 * (r['al'] / r['px'] - 1)):.0f}%" if ok(r.get("al")) and ok(r.get("px")) and r["px"] > r["al"] else ""
        li += (f"<li><i>{r['n']}</i><div class='nm'><a href='./stock?s={esc(r['t'])}' target='_self'>{esc(r['name'])}</a><span>{esc(r['t'])}{'　占 ' + format(100 * r['w'], '.0f') + '%' if r.get('w') else ''}{'　新進' if r.get('new') else ''}<em class='{r.get('tone') or tn}'>{wd}</em></span></div>"
               f"<div class='px'><b>{r['px_html']}</b>{r['chg_html']}</div>"
               f"<div class='ru'>{sizes(ruler, (r, a, b, 640, 44, 12), (r, a, b, 440, 44, 12), (r, a, b, 316, 46, 12.5))}</div>"
               f"<div class='wd {r.get('tone') or tn}'><b>{wd}</b><span>{far}</span></div></li>")
    return (f"<div class='pb'><div class='pb-k'><span class='z'>參考買進區</span><span class='c'>到追價上限</span><span class='a'>警戒價</span><span class='n'>現價</span></div>"
            f"<ol><li class='hd'><i></i><div class='nm'>股票</div><div class='px'>價格</div><div class='ru'>{sizes(axis, (a, b, 640, 12), (a, b, 440, 12), (a, b, 316, 12))}</div><div class='wd'>位置</div></li>{li}</ol>"
            + (f"<p class='nt keep'>{note}</p>" if note else "") + "</div>")


def facts(rows: list[dict], n_new: int, n_out: int, live: bool = False, entry: float | None = None) -> list[tuple]:
    """這一頁的三個重點：幾檔在參考區、誰最接近警戒價、換了幾檔；有檢驗結果時，加上「等拉回有沒有比較好」。"""
    v = [r for r in rows if ok(r.get("px")) and all(ok(r.get(k)) for k in ("lo", "hi", "cap", "al"))]
    out: list[tuple] = []
    if v:
        k = sum(where(r["px"], r["lo"], r["hi"], r["cap"], r["al"])[1] == "in" for r in v)
        out.append((f"{k}<small>／{len(rows)} 檔</small>", f"{'現價' if live else '收盤價'}落在參考買進區"))
        q = min(v, key=lambda r: 1 - r["al"] / r["px"])
        d = 1 - q["al"] / q["px"]
        out.append((esc(q["name"]), f"離警戒價最近，再跌 {100 * d:.0f}% 就到" if d > 0 else "已經低於警戒價", f"./stock?s={esc(q['t'])}", "hot" if d < .03 else ""))
    out.append((f"{n_new}<small> 進 </small>{n_out}<small> 出</small>", "這次名單換了幾檔"))
    if ok(entry):
        out.append(("等拉回沒比較好" if entry > 0 else "等拉回比較好", f"以前隔天開盤直接買，平均{'多' if entry > 0 else '少'} {abs(100 * entry):.1f} 點"))
    return out


CSS = """
/* ================= v3.57.0 價位參考 ================= */
.pb { background:var(--panel); border:1px solid var(--edge); border-radius:16px; box-shadow:var(--float); padding:14px 20px 10px; margin:0 0 16px; } .pb-k { display:flex; flex-wrap:wrap; gap:4px 18px; font-size:12.5px; color:var(--muted); margin:0 0 6px; } .pb-k span { display:inline-flex; align-items:center; gap:7px; } .pb-k span::before { content:""; width:18px; height:9px; border-radius:2px; background:var(--b); opacity:.45; } .pb-k .c::before { background:var(--warn); } .pb-k .a::before { width:3px; height:13px; background:var(--bad); opacity:1; } .pb-k .n::before { width:11px; height:11px; border-radius:50%; background:var(--strong); opacity:1; }
.stMarkdown .pb ol { list-style:none; width:100% !important; margin:0 !important; padding:0 !important; } .pb li { display:grid; grid-template-columns:22px minmax(118px,1fr) 116px minmax(300px,2.9fr) 112px; gap:0 16px; align-items:center; margin:0 !important; padding:6px 0 !important; border-top:1px solid var(--line2); } .pb li.hd { border-top:0; padding:0 !important; font-size:12px; color:var(--muted); } .pb li > i { font-style:normal; font-size:14px; font-weight:600; color:var(--b); font-variant-numeric:tabular-nums; }
.pb .nm { min-width:0; } .stMarkdown .pb .nm a { display:block; font-size:15px; font-weight:600; color:var(--strong) !important; text-decoration:none; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .pb .nm a:hover { text-decoration:underline; } .pb .nm em { display:none; font-style:normal; font-weight:600; margin-left:12px; color:var(--text); } .pb .nm em.in { color:var(--b); } .pb .nm em:is(.near,.high) { color:var(--warn); } .pb .nm em.bad { color:var(--bad); } .pb .nm span, .pb .wd span { display:block; font-size:12px; color:var(--muted); font-variant-numeric:tabular-nums; } .pb .px { font-variant-numeric:tabular-nums; font-size:12.5px; } .pb .px b { display:block; font-size:16px; font-weight:600; line-height:1.35; color:var(--strong); }
.pb .wd { text-align:right; } .pb .wd b { font-size:13.5px; font-weight:600; color:var(--text); } .pb .wd.in b { color:var(--b); } .pb .wd:is(.near,.high) b { color:var(--warn); } .pb .wd:is(.bad) b { color:var(--bad); } .pb .ru svg { display:block; width:100%; height:auto; overflow:visible; } .stMarkdown .pb p.no { margin:0 !important; font-size:12.5px !important; color:var(--muted) !important; }
.pb svg text { font-size:var(--fs); fill:var(--muted); font-variant-numeric:tabular-nums; } .pb svg text.z, .pb svg text.n { fill:var(--strong); } .pb svg .b { stroke:var(--line2); stroke-width:2; } .pb svg rect.z { fill:var(--b); fill-opacity:.42; } .pb svg rect.c { fill:var(--warn); fill-opacity:.42; } .pb svg path.a { stroke:var(--bad); stroke-width:2.4; } .pb svg path.n { stroke:var(--faint); stroke-width:1; stroke-dasharray:2 3; } .pb svg circle { fill:var(--strong); stroke:var(--panel); stroke-width:2; }
.pb .ru { container-type:inline-size; min-width:0; } .pb .ru .m { display:none; } @container (max-width:540px) { .pb .ru .w { display:none; } .pb .ru .m { display:block; } }
.stMarkdown .pb p.nt { margin:8px 0 0 !important; font-size:12px !important; color:var(--muted) !important; }
@media (max-width:900px) { .pb li { grid-template-columns:22px minmax(0,1fr) 104px; gap:0 10px; } .pb .ru { grid-column:1 / -1; grid-row:2; margin-top:4px; } .pb .wd, .pb li.hd :is(.nm,.px,i) { display:none; } .pb .nm em { display:inline-block; white-space:nowrap; } .pb li.hd .ru { grid-row:1; margin:0; } .pb .px { text-align:right; } }
@media (max-width:640px) { .pb { padding:12px 16px 8px; } .pb li { padding:9px 0 7px !important; } }
"""
