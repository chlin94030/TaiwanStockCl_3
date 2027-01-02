"""v3.58.0 首頁第一張卡：今天能不能照模型加碼、差在哪裡、最大的風險是什麼（RC23-A 第 7 節之三、RC23-B 第 7.1 節）。

以前第一行是「中線 8 檔，長榮 88 分最高」，底下才寫可新增 0%——同一張卡給兩個相反的暗示。現在第一行只講狀態，三個數字都是會卡住的實數，名單放在下面。
輸入全部來自全站同一份狀態（app.front_gate、app.cap_state），這裡不自己判斷。"""
from __future__ import annotations

from .ui import esc

NEED = 24                                                            # 互不重疊、開盤前封存而且到期的名單至少幾份才談證據（kosto/capgate.py 同一個數字）


def title(addable: float, stop: bool, wait: bool, lag: str = "") -> str:
    """第一行：只講狀態。"""
    if stop:
        return f"今日排名暫停：研究資料只到 {esc(lag)}"
    pill = f"<small>因模型可新增 <b>{addable:.0%}</b></small>"
    if wait:
        return f"等今天的資料{pill}"
    return f"{'今天只觀察' if addable <= 0 else '可以小額試行'}{pill}"


def _box(t: str, big: str, unit: str, pic: str, note: str, bad: bool) -> str:
    return f"<div class='td-b{' bad' if bad else ''}'><span class='t'>{esc(t)}</span><b class='n'>{big}<small>{esc(unit)}</small></b>{pic}<p>{note}</p></div>"


def proof(n: int, need: int = NEED) -> str:
    """① 真的驗過幾份。"""
    k = min(1.0, n / max(1, need))
    return _box("真的驗過", f"{int(n)}", f"／{int(need)} 份", f"<i class='bar'><u style='width:{max(2.0, 100 * k):.0f}%'></u></i>", "開盤前封存、到期、不重疊", n < need)


def result(pp: float | None, days: int, why: str = "") -> str:
    """② 連續帳扣成本後和 0050 差多少（百分點）。"""
    if pp is None:
        return _box("扣成本後比 0050", "–", "", "<i class='mid'><s></s></i>", esc(why or "上線後才有"), True)
    x = max(-46.0, min(46.0, 4.6 * pp))
    return _box("扣成本後比 0050", f"{pp:+.1f}".replace("-", "−"), "點", f"<i class='mid'><s></s><u class='{'p' if x >= 0 else 'm'}' style='left:{50 + min(x, 0):.0f}%;width:{max(2.0, abs(x)):.0f}%'></u></i>",
                f"上線 {int(days)} 個交易日{'，還太短' if days < 120 else ''}", days < 120 or pp <= 0)


def crowd(sector: str, share: float | None, limit: float = .30) -> str:
    """③ 三份名單合起來，最大的產業占多少。"""
    if share is None:
        return _box("三份合計最集中", "–", "", "<i class='bar'></i>", "沒有名單", False)
    return _box("三份合計最集中", f"{share:.0%}".rstrip("%"), "%", f"<i class='bar lim'><u style='width:{min(100.0, 100 * share):.0f}%'></u><s style='left:{100 * limit:.0f}%'></s></i>", f"{esc(sector)}；參考上限 {limit:.0%}", share > limit)


def gates(steps: list[dict]) -> str:
    """點開：六道門依序開，停在第一道沒過的；後面的還沒輪到，只寫現況（和模型驗證頁同一種數法，kosto/road.stop_of）。"""
    if not steps:
        return ""
    from .road import stop_of
    k = stop_of({"steps": steps})
    c = lambda i: ("ok", "✓") if i < k else ("no", "×") if i == k else ("lt", "·")                           # noqa: E731
    li = "".join(f"<li class='{c(i)[0]}'><i>{c(i)[1]}</i><b>{esc(s['zh'])}</b><span>{esc(s['why'])}</span></li>" for i, s in enumerate(steps))
    return f"<details class='td-g'><summary>卡在哪一關<em>{f'第 {k + 1} 關，{esc(steps[k]["zh"])}' if k < len(steps) else '六關都過'}</em></summary><ul>{li}</ul></details>"


def actions(h: str, stop: bool = False, day: str = "") -> str:
    a = f"回顧 {esc(day)} 的名單" if stop else "看研究名單"
    return f"<a class='td-a' href='{'./picks' if stop else '#kq-list'}' target='_self'>{a}</a>"


CSS = """
/* ================= v3.58.0 首頁決定卡 ================= */
.kd-hd.q .tx h1 { line-height:1.3; margin-bottom:0 !important; } .kd-hd.q .tx .sb { margin-top:8px !important; } .kd-hd h1 small { display:inline-block; font-family:var(--sans,inherit); font-size:14px !important; font-weight:500; letter-spacing:0; color:rgb(255 255 255/.86); margin-left:12px; padding:3px 11px; border:1px solid rgb(255 255 255/.34); border-radius:99px; vertical-align:5px; white-space:nowrap; } .kd-hd h1 small b { font-weight:600; color:#fff; }
.td-w { position:relative; z-index:2; flex:none; width:min(52%,600px); } .kd-hd.q:has(.td-w) figure { margin-left:4px; } .td-3 { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:10px; }
.td-b { background:rgb(255 255 255/.08); border:1px solid rgb(255 255 255/.14); border-radius:12px; padding:10px 12px 11px; min-width:0; } .td-b .t { display:block; font-size:12px; line-height:1.4; color:rgb(255 255 255/.72); white-space:nowrap; } .td-b .n { display:block; font-size:25px; font-weight:600; line-height:1.3; letter-spacing:-.02em; color:#fff; font-variant-numeric:tabular-nums; white-space:nowrap; } .td-b .n small { font-size:12.5px !important; font-weight:500; letter-spacing:0; color:rgb(255 255 255/.72); margin-left:2px; }
.td-b.bad .n { color:#ffcf7a; } .stMarkdown .td-b p { font-size:12px !important; line-height:1.45 !important; color:rgb(255 255 255/.78) !important; margin:6px 0 0 !important; }
.td-b i { position:relative; display:block; height:6px; border-radius:3px; background:rgb(255 255 255/.18); margin-top:4px; } .td-b i u { position:absolute; top:0; bottom:0; left:0; border-radius:3px; background:#9db9f5; text-decoration:none; } .td-b.bad i u { background:#e9b14c; } .td-b i s { position:absolute; top:-3px; bottom:-3px; width:2px; margin-left:-1px; background:#fff; text-decoration:none; } .td-b i.mid s { left:50%; }
.td-f { display:flex; align-items:flex-start; gap:10px; margin-top:12px; } .stMarkdown a.td-a { flex:none; display:inline-flex; align-items:center; min-height:44px; padding:0 18px; border-radius:10px; background:#fff; color:#12306e !important; font-size:14.5px; font-weight:600; text-decoration:none !important; } .td-g { flex:1 1 auto; min-width:0; } .td-g > summary { list-style:none; cursor:pointer; display:inline-flex; align-items:center; gap:8px; min-height:44px; padding:0 14px; border:1px solid rgb(255 255 255/.34); border-radius:10px; font-size:14px; color:#fff; } .td-g > summary::-webkit-details-marker { display:none; } .td-g > summary em { font-style:normal; font-size:12px; color:#ffcf7a; } .td-g[open] { flex-basis:100%; }
.stMarkdown .td-g ul { list-style:none; margin:8px 0 0 !important; padding:0 !important; } .stMarkdown .td-g li { display:grid; grid-template-columns:20px 76px minmax(0,1fr); gap:0 8px; align-items:baseline; margin:0 !important; padding:6px 0 !important; border-top:1px solid rgb(255 255 255/.12); font-size:13px !important; color:rgb(255 255 255/.86) !important; } .td-g li i { font-style:normal; font-weight:600; color:#6fd0bf; } .td-g li.no i { color:#ffcf7a; } .stMarkdown .td-g li.lt, .td-g li.lt i, .td-g li.lt b { color:rgb(255 255 255/.6) !important; } .td-g li b { font-weight:600; color:#fff; } .td-g li span { overflow-wrap:anywhere; }
@media (max-width:1100px) { .td-w { width:auto; margin-top:14px; } } @media (max-width:760px) { .td-3 { gap:7px; } .td-b { padding:9px 9px 10px; } .td-b .n { font-size:22px; } .td-b .t { font-size:11.5px; } .stMarkdown .td-b p { font-size:11.5px !important; } .kd-hd h1 small { display:table; margin:8px 0 0; } .td-f { flex-wrap:wrap; } .td-g[open] { order:3; } }
.kd-hd h1 [data-testid="stHeaderActionElements"] { display:none !important; } #kq-list { display:block; height:0; scroll-margin-top:64px; } .lx-r .nm > .lx-tag { display:inline-flex; gap:3px; margin-left:7px; vertical-align:2px; } .lx-tag i { font-style:normal; font-size:11px; font-weight:600; line-height:17px; padding:0 5px; border-radius:5px; color:var(--accent); background:var(--hover); }
@media (max-width:760px) { .lx-r > summary { position:relative; } .lx-r .nm > .lx-tag { position:absolute; left:2px; top:56px; width:41px; justify-content:center; margin:0; } .lx-tag i { padding:0 3px; } }
.lx-rest > summary { list-style:none; cursor:pointer; display:flex; align-items:center; justify-content:center; gap:8px; min-height:48px; border-top:1px solid var(--line2); font-size:14px; font-weight:600; color:var(--accent); } .lx-rest > summary::-webkit-details-marker { display:none; } .lx-rest[open] > summary { border-bottom:1px solid var(--line2); } .lx-rest > summary span { font-weight:400; color:var(--muted); font-size:12.5px; }
.td-v { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:10px; } .kd-t .lx-v { display:block; min-width:0; text-decoration:none !important; } .kd-t .lx-v .t { display:block; font-size:12px !important; color:var(--muted) !important; margin:0; } .kd-t .lx-v .v { display:flex; align-items:center; height:32px; margin:0 !important; } .stMarkdown .kd-t .lx-v p { font-size:12.5px !important; line-height:1.5 !important; color:var(--text) !important; margin:0 !important; } .kd-t .lx-v p em { display:block; font-style:normal; color:var(--muted); } .kd-t .lx-v .dots i, .kd-t .lx-v .flow i { border-color:var(--faint); } .kd-t .lx-v .dots .on { background:var(--accent); border-color:var(--accent); } .kd-t .lx-v .flow i + i::before { background:var(--line); } .kd-t .lx-v .flow .ok { background:var(--k-base,#2a9d8f); border-color:var(--k-base,#2a9d8f); }
"""
