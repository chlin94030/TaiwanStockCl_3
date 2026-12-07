"""v3.33「KOSTO 開盤報」編輯式版面（報紙／通勤刊物風格，原創設計）：刊頭、封面插圖＋頭條、今日態度印章、
三個觀盤重點、美股一分鐘、族群天氣圖、一日路線圖、今天怎麼做、名單速覽、盤前評析（雙欄＋首字放大）、冷知識、消息雷達、行事曆。
週一版（美股週五收盤後產出）多「上週回顧、下週行事曆、下週觀盤重點」。

輸入＝kosto/morning.py build() 的日報 dict；輸出 HTML（App 內嵌，或 document() 產生可下載、可轉傳的單一 HTML 檔）。
電腦三欄、平板兩欄、手機一欄（純 CSS，不偵測裝置）。
"""
from __future__ import annotations

import html

import numpy as np
import pandas as pd

from . import art as A
from . import events as EV

WEEK = "一二三四五六日"


def esc(x) -> str:
    return html.escape(str(x if x is not None else ""), quote=True)


def _ok(x) -> bool:
    try:
        return x is not None and np.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def pct(x, d=1, color=True) -> str:
    if not _ok(x):
        return "–"
    x = float(x)
    c = "kp-up" if x >= 0.5 * 10 ** -(d + 2) else "kp-dn" if x <= -0.5 * 10 ** -(d + 2) else ""
    t = f"{x * 100:+.{d}f}%"
    return f"<span class='{c}'>{t}</span>" if color else t


def bp(x) -> str:
    if not _ok(x):
        return "–"
    return f"<span class='{'kp-up' if x > 0 else 'kp-dn' if x < 0 else ''}'>{x:+.0f}bp</span>"


def ev(kind: str) -> str:
    return "<span class='kp-ev t'>已回測</span>" if kind == "tested" else "<span class='kp-ev r'>參考</span>"


def mood_of(rep: dict) -> str:
    g = ((rep.get("link") or {}).get("pred") or {}).get("gap")
    reg = ((rep.get("analysis") or {}).get("regime") or ["normal"])[0]
    w = A.weather_of(g if _ok(g) else None, 0.012, 0.004)
    if reg == "crash" and w in ("partly", "sunny"):
        return "rainbow"                                               # 急跌中的反彈
    return w


def _numbers(rep: dict) -> list[tuple[str, str, str]]:
    pr = (rep.get("link") or {}).get("pred") or {}
    us = {r["key"]: r for r in (rep.get("us") or {}).get("rows", [])}
    mv = {r["key"]: r for r in rep.get("movers") or []}
    nt = rep.get("night") or {}
    tx = nt.get("tx") or nt.get("nq") or nt.get("nq_day")
    out = []
    if pr.get("gap") is not None:
        out.append(("預估大盤開盤", pct(pr["gap"]), f"區間 {pct(pr.get('lo'), 1, False)}～{pct(pr.get('hi'), 1, False)}"))
    if pr.get("g2330") is not None:
        out.append(("台積電預估開盤", pct(pr["g2330"]), "ADR 換算"))
    if "SOX" in us:
        out.append(("費城半導體", pct(us["SOX"].get("chg"), 2), f"那指 {pct(us.get('IXIC', {}).get('chg'), 2, False)}"))
    if "TSM" in mv:
        out.append(("台積電 ADR", pct(mv["TSM"].get("chg"), 2), f"輝達 {pct(mv.get('NVDA', {}).get('chg'), 2, False)}"))
    if tx:
        out.append(("台指期夜盤" if nt.get("tx") else "那指期（台股收盤後）", pct(tx.get("chg"), 2), "夜盤到 05:00"))
    return out[:4]


def masthead(rep: dict, now=None) -> str:
    d = pd.Timestamp(rep.get("date") or pd.Timestamp.now(tz=EV.TZ).date())
    gen = pd.Timestamp(rep["generated_at"]).tz_convert(EV.TZ) if rep.get("generated_at") else None
    weekly = rep.get("edition") == "weekly"
    ed = ("週一版｜美股週五收盤後出刊" if weekly else "每日版｜開盤前出刊") + (f"｜{gen:%m/%d %H:%M} 產出" if gen is not None else "")
    wx = mood_of(rep)
    return (f"<header class='kp-mast'><div class='kp-mast-l'>{A.mark(46)}<div><div class='kp-name'>KOSTO 開盤報</div>"
            f"<div class='kp-tagline'>台股 × 美股｜開盤前 5 分鐘讀完</div></div></div>"
            f"<div class='kp-mast-r'><div class='kp-date'>{d.year} 年 {d.month} 月 {d.day} 日・星期{WEEK[d.weekday()]}</div>"
            f"<div class='kp-ed'>{esc(ed)}・No.{d:%m%d}</div>"
            f"<div class='kp-wxline'>{A.weather_icon(wx, 28)}<span>盤勢天氣：{A.WEATHER_ZH[wx]}</span></div></div></header>"
            "<div class='kp-rule'></div>")


def cover_block(rep: dict, night: bool = False) -> str:
    hd = rep.get("headline") or []
    an = rep.get("analysis") or {}
    stc = rep.get("stance") or {}
    tw = rep.get("taiex") or {}
    pr = (rep.get("link") or {}).get("pred") or {}
    g = pr.get("gap")
    title = (an.get("oneliner") or (hd[0] if hd else "今日開盤報"))
    lead = "；".join(hd[:2]) if hd else ""
    lab = f"預估開盤 {g * 100:+.1f}%" if _ok(g) else ""
    svg = A.cover(tw.get("spark") or [], mood_of(rep), night=night, label=lab, chg=g if _ok(g) else None)
    nums = "".join(f"<li><span class='l'>{esc(a)}</span><b>{b}</b><small>{c}</small></li>" for a, b, c in _numbers(rep))
    regime = (an.get("regime") or ["", ""])[1]
    side = (f"<aside class='kp-side'>{A.stamp(stc.get('zh', '照計畫執行'), stc.get('color', '#4e9cf5'))}"
            f"<div class='kp-why'>{esc(stc.get('why', ''))} {ev(stc.get('ev', 'ref'))}</div><ul class='kp-nums'>{nums}</ul></aside>")
    cap = f"盤勢天氣：{A.WEATHER_ZH[mood_of(rep)]}｜山脊＝加權指數近 60 日走勢" + (f"（{esc(tw.get('date'))} 收 {tw['close']:,.0f}）" if _ok(tw.get("close")) else "")
    return (f"<section class='kp-cover'><figure class='kp-fig'>{svg}<figcaption>{cap}</figcaption></figure>"
            f"<div class='kp-lead'><span class='kp-kicker'>今日頭條</span>" + (f"<span class='kp-regime'>市況：{esc(regime)}</span>" if regime else "")
            + f"<h1 class='kp-h1'>{esc(title)}</h1><p class='kp-dek'>{esc(lead)}</p></div>{side}</section>")


def focus_block(items: list, title: str = "三個觀盤重點", icon: str = "compass") -> str:
    if not items:
        return ""
    li = "".join(f"<li><div class='n'>{k + 1}</div><div><b>{esc(x['title'])}</b><p>{esc(x['text'])} {ev(x.get('ev', 'ref'))}</p></div></li>"
                 for k, x in enumerate(items))
    return f"<article class='kp-col'><h3>{A.icon(icon)}{esc(title)}</h3><ol class='kp-focus'>{li}</ol></article>"


def us_block(rep: dict) -> str:
    us = {r["key"]: r for r in (rep.get("us") or {}).get("rows", [])}
    mv = {r["key"]: r for r in rep.get("movers") or []}
    keys = [("SOX", "費城半導體"), ("IXIC", "那斯達克"), ("GSPC", "標普 500"), ("DJI", "道瓊")]
    rows = [(nm, us[k]) for k, nm in keys if k in us] + [(mv[k]["name"], mv[k]) for k in ("TSM", "NVDA") if k in mv]
    if not rows:
        return ""
    mx = max([abs(float(r.get("chg") or 0)) for _, r in rows] + [0.005])
    out = []
    for nm, r in rows:
        c = float(r.get("chg") or 0)
        w = min(abs(c) / mx, 1) * 50
        bar = (f"<span class='bar'><i class='{'u' if c > 0 else 'd'}' style='{'left' if c > 0 else 'right'}:50%;width:{w:.1f}%'></i></span>")
        out.append(f"<div class='kp-usrow'><span class='nm'>{esc(nm)}</span>{bar}<span class='v'>{pct(c, 2)}</span></div>")
    ext = []
    for k, nm in (("VIX", "VIX"), ("TNX", "10 年債"), ("DXY", "美元"), ("TWD", "美元/台幣")):
        if k in us and _ok(us[k].get("price")):
            p_ = us[k]["price"]
            ext.append(f"<span>{nm} <b>{p_ / 10 if k == 'TNX' and p_ > 20 else p_:.2f}{'%' if k == 'TNX' else ''}</b></span>")
    summ = (rep.get("us") or {}).get("summary", "")
    return (f"<article class='kp-col'><h3>{A.icon('globe')}美股一分鐘</h3><div class='kp-us'>{''.join(out)}</div>"
            + (f"<div class='kp-usext'>{''.join(ext)}</div>" if ext else "") + (f"<p class='kp-small'>{esc(summ)}</p>" if summ else "") + "</article>")


def groups_block(rep: dict) -> str:
    gs = ((rep.get("groups") or {}).get("groups") or [])
    if not gs:
        return ""
    pick = gs[:4] + [g for g in gs[-4:] if g not in gs[:4]]
    cards = "".join(f"<div class='kp-wx'>{A.weather_icon(A.weather_of(g.get('pred'), 0.012, 0.004), 34)}<span class='g'>{esc(g['group'])}</span>"
                    f"<b>{pct(g.get('pred'), 1)}</b></div>" for g in pick)
    return (f"<article class='kp-col'><h3>{A.icon('radar')}族群天氣圖</h3><div class='kp-wxgrid'>{cards}</div>"
            f"<p class='kp-small'>前一晚美股 → 今天開盤的族群預估（最強 4、最弱 4）；晴＝開高、雨＝開低。跳空多在開盤一次反映 {ev('tested')}</p></article>")


def route_block(rep: dict, now=None) -> str:
    day = pd.Timestamp(rep.get("date") or pd.Timestamp.now(tz=EV.TZ).date())
    st = EV.daily_route(day, now)
    if not st:
        return ""
    items = "".join(f"<li class='{x.get('state', 'later')} {x['kind']}{' big' if x['imp'] >= 3 else ''}'><span class='t'>{x['t']:%H:%M}</span>"
                    f"<span class='dot'></span><span class='lb'>{esc(x['label'])}</span></li>" for x in st)
    return (f"<section class='kp-route'><h3>{A.icon('route')}今天的路線圖<small>台北時間｜紅＝台股、藍＝美股、橘＝重大事件、墨綠＝本系統</small></h3>"
            f"<ol class='kp-metro'>{items}</ol></section>")


def todo_block(rep: dict) -> str:
    adv = rep.get("advice") or {}

    def col(nm, xs, cls):
        return (f"<div class='kp-todo {cls}'><h4>{nm}</h4><ol>" + "".join(f"<li>{esc(x['text'])} {ev(x['ev'])}</li>" for x in xs) + "</ol></div>")
    if not adv:
        return ""
    return (f"<article class='kp-col span2'><h3>{A.icon('shield')}今天怎麼做</h3><div class='kp-todo2'>"
            + col("保守型", adv.get("conservative") or [], "c") + col("積極型", adv.get("aggressive") or [], "a") + "</div></article>")


def picks_block(rep: dict, link_base: str = "./stock?s=") -> str:
    pk = rep.get("picks") or []
    if not pk:
        return ""
    chips = "".join(f"<a class='kp-pick' href='{link_base}{esc(p['ticker'])}' target='_self'><b>{esc(p['ticker'])}</b>{esc(p.get('name', ''))}"
                    f"<em>{'續抱' if p.get('kept') else '新進'}</em></a>" for p in pk)
    return (f"<article class='kp-col'><h3>{A.icon('star')}名單速覽<small>中線</small></h3><div class='kp-picks'>{chips}</div>"
            f"<p class='kp-small'>模型排名已回測；新進股掛買進區、不追開盤價 {ev('tested')}</p></article>")


def story_block(rep: dict) -> str:
    ps = (rep.get("analysis") or {}).get("paragraphs") or []
    if not ps:
        return ""
    body = "".join(f"<div class='kp-para'><h4>{esc(p['title'])} {ev(p.get('ev', 'ref'))}</h4><p>{esc(p['text'])}</p></div>" for p in ps)
    return f"<section class='kp-story'><h3>{A.icon('paper')}盤前評析</h3><div class='kp-columns'>{body}</div></section>"


def facts_block(rep: dict) -> str:
    fs = rep.get("facts") or []
    if not fs:
        return ""
    return (f"<article class='kp-col'><h3>{A.icon('bulb')}冷知識</h3>"
            + "".join(f"<div class='kp-fact'><span class='rib'>你知道嗎</span><p>{esc(x)}</p></div>" for x in fs) + "</article>")


def news_block(rep: dict) -> str:
    th = (rep.get("analysis") or {}).get("themes") or []
    items = (rep.get("news") or {}).get("items") or []
    if not th and not items:
        return ""
    if th:
        li = "".join(f"<li><span class='tag'>{esc(t['tag'])}<em>{t['n']}</em></span>"
                     + (f"<a href='{esc(t['link'])}' target='_blank' rel='noopener'>{esc(t['top'])}</a>" if t.get("link") else esc(t["top"])) + "</li>"
                     for t in th[:5])
    else:
        li = "".join(f"<li><a href='{esc(x['link'])}' target='_blank' rel='noopener'>{esc(x['title'])}</a></li>" for x in items[:5])
    return (f"<article class='kp-col'><h3>{A.icon('bolt')}消息雷達</h3><ul class='kp-news'>{li}</ul>"
            f"<p class='kp-small'>近 24 小時新聞標題依主題歸類 {ev('ref')}</p></article>")


def cal_block(now=None, days: int = 7, title: str = "本週行事曆") -> str:
    now = now if now is not None else pd.Timestamp.now(tz=EV.TZ)
    up = EV.upcoming(now, days)
    if not up:
        return (f"<article class='kp-col'><h3>{A.icon('calendar')}{esc(title)}</h3><p class='kp-small'>未來 {days} 天沒有排定的重大美國數據或聯準會會議。</p></article>")
    li = "".join(f"<li class='imp{e['imp']}'><span class='w'>{EV.when_text(e['t'])}</span><b>{esc(e['name'])}</b><small>{esc(e['why'])}</small></li>" for e in up[:6])
    return f"<article class='kp-col'><h3>{A.icon('calendar')}{esc(title)}</h3><ul class='kp-cal'>{li}</ul></article>"


def week_block(rep: dict) -> str:
    wk = rep.get("week") or {}
    if not wk:
        return ""
    tiles = "".join(
        f"<div class='kp-wtile'><span class='nm'>{esc(r['name'])}</span><b>{bp(r['bp']) if r.get('bp') is not None else pct(r['chg'], 1)}</b>"
        f"{A.bars((r.get('spark') or [])[-6:], 110, 26)}</div>"
        for r in (wk.get("review") or []))
    ah = wk.get("ahead") or []
    cal = "".join(f"<li class='imp{e['imp']}'><span class='w'>{esc(e['when'])}</span><b>{esc(e['name'])}</b><small>{esc(e['why'])}</small></li>" for e in ah)
    return (f"<section class='kp-week'><div class='kp-weekhd'><span class='kp-kicker alt'>週一版</span><h2>上週回顧・下週怎麼看</h2></div>"
            f"<div class='kp-wtiles'>{tiles}</div><div class='kp-grid2'>"
            + focus_block(wk.get("focus") or [], "下週觀盤重點", "compass")
            + f"<article class='kp-col'><h3>{A.icon('calendar')}下週行事曆</h3>"
            + (f"<ul class='kp-cal'>{cal}</ul>" if cal else "<p class='kp-small'>下週沒有排定的重大美國數據或聯準會會議：消息面相對平靜，回到個股與族群。</p>")
            + "</article></div></section>")


def foot_block(rep: dict) -> str:
    src = "、".join(f"<a href='{u}' target='_blank' rel='noopener'>{esc(n)}</a>" for n, u in EV.SOURCES)
    return (f"<footer class='kp-foot'><p>{esc(rep.get('disclaimer', '僅供研究參考，非投資建議。'))}</p>"
            f"<p>證據標示：{ev('tested')} 經過預先宣告的歷史檢驗；{ev('ref')} 輔助資訊、規則或新聞，未回測。行事曆來源：{src}。</p>"
            "<p>版面為 KOSTO 原創的通勤刊物風格；資料：Yahoo Finance、期交所、Google 新聞、每日研究。</p></footer>")


def paper_html(rep: dict, night: bool = False, now=None) -> str:
    """開盤報全文（App 內嵌用；CSS 另外以 PAPER_CSS 注入）。"""
    if not rep:
        return ""
    now = now if now is not None else pd.Timestamp.now(tz=EV.TZ)
    weekly = rep.get("edition") == "weekly"
    h = f"<div class='kp{' night' if night else ''}{' weekly' if weekly else ''}'>"
    h += masthead(rep, now) + cover_block(rep, night)
    if weekly:
        h += week_block(rep)
    h += "<section class='kp-grid3'>" + focus_block(rep.get("focus") or []) + us_block(rep) + groups_block(rep) + "</section>"
    h += route_block(rep, now)
    h += "<section class='kp-grid3'>" + todo_block(rep) + picks_block(rep) + "</section>"
    h += story_block(rep)
    h += "<section class='kp-grid3'>" + facts_block(rep) + news_block(rep) + cal_block(now) + "</section>"
    h += foot_block(rep) + "</div>"
    return h


def teaser_placeholder(night: bool = False, link: str = "./daily", when: str = "") -> str:
    """還沒有開盤報時的封面卡：點了到開盤報頁即時產生。"""
    return (f"<div class='kt-wrap'><a class='kp-teaser{' night' if night else ''}' href='{link}' target='_self'>"
            f"<div class='kt-fig'>{A.cover([], 'partly', 560, 230, night)}</div>"
            f"<div class='kt-body'><div class='kt-mast'>{A.mark(28)}<span>KOSTO 開盤報</span><em>{esc(when)}</em></div>"
            "<h2>今天的開盤報還沒出刊：點這裡用最新的美股收盤、期貨與新聞即時產生</h2>"
            "<ol class='kt-focus'><li><b>1</b>今日態度：空手觀望／分批加碼／減碼／照計畫</li><li><b>2</b>三個觀盤重點與族群天氣圖</li>"
            "<li><b>3</b>今天的路線圖：台股、美股夜盤、重大數據時間</li></ol><span class='kt-more'>立即產生 →</span></div></a></div>")


def teaser_html(rep: dict, night: bool = False, link: str = "./daily") -> str:
    """總覽頁最上方的開盤報封面卡（點了看全文）。"""
    if not rep:
        return ""
    stc = rep.get("stance") or {}
    an = rep.get("analysis") or {}
    hd = rep.get("headline") or []
    d = pd.Timestamp(rep.get("date"))
    tw = rep.get("taiex") or {}
    g = ((rep.get("link") or {}).get("pred") or {}).get("gap")
    weekly = rep.get("edition") == "weekly"
    nums = "".join(f"<li><span class='l'>{esc(a)}</span><b>{b}</b></li>" for a, b, _ in _numbers(rep)[:3])
    fc = "".join(f"<li><b>{k + 1}</b>{esc(x['title'])}</li>" for k, x in enumerate(((rep.get("week") or {}).get("focus") or rep.get("focus") or [])[:3]))
    return (f"<div class='kt-wrap'><a class='kp-teaser{' night' if night else ''}' href='{link}' target='_self'>"
            f"<div class='kt-fig'>{A.cover(tw.get('spark') or [], mood_of(rep), 560, 230, night, '', g if _ok(g) else None)}</div>"
            f"<div class='kt-body'><div class='kt-mast'>{A.mark(28)}<span>KOSTO 開盤報</span><em>{'週一版' if weekly else '每日版'}・{d:%m/%d}（{WEEK[d.weekday()]}）</em></div>"
            f"<h2>{esc(an.get('oneliner') or (hd[0] if hd else ''))}</h2><ul class='kt-nums'>{nums}</ul>"
            + (f"<ol class='kt-focus'>{fc}</ol>" if fc else "")
            + "<span class='kt-more'>閱讀全文 →</span></div>"
            f"<div class='kt-stamp'>{A.stamp(stc.get('zh', '照計畫執行'), stc.get('color', '#4e9cf5'), size=118)}</div></a></div>")


PAPER_CSS = """
.kp { --paper:#f6f1e6; --paper2:#fffaf0; --ink:#1b2433; --ink2:#3a4558; --mute:#6b6457; --rule:#1b2433; --line:#d9cdb5;
  --up:#d93a2f; --dn:#0f8f5f; --acc:#1f4e8c; --sky:#6fa8dc; --saffron:#e0b54a; --teal:#1f7a6d;
  background:var(--paper); color:var(--ink); border:1px solid var(--line); border-radius:18px; padding:clamp(14px,2.6vw,36px);
  box-shadow:0 1px 2px rgba(27,36,51,.06), 0 18px 40px -24px rgba(27,36,51,.35);
  background-image:radial-gradient(rgba(27,36,51,.07) 1px, transparent 1.2px); background-size:14px 14px;
  font-family:'Noto Sans TC','PingFang TC','Microsoft JhengHei',sans-serif; line-height:1.7; font-size:15px; }
.kp.night { --paper:#151b2b; --paper2:#1b2337; --ink:#efe8d8; --ink2:#cfc7b5; --mute:#a5a08f; --rule:#efe8d8; --line:#2c3550;
  --up:#ff6b5e; --dn:#3fcf8e; --acc:#8fb4ea; background-image:radial-gradient(rgba(239,232,216,.06) 1px, transparent 1.2px); }
.kp a { color:inherit; } .kp p, .kp li, .kp-teaser p, .kp-teaser li, .kp-teaser h2 { color:inherit; }
.kp b, .kp-teaser b { color:inherit; } .kp .kp-up, .kp-teaser .kp-up { color:var(--up, #d93a2f); } .kp .kp-dn, .kp-teaser .kp-dn { color:var(--dn, #0f8f5f); }
.kp .kp-up { color:var(--up); font-weight:700; } .kp .kp-dn { color:var(--dn); font-weight:700; }
.kp-mast { display:flex; justify-content:space-between; align-items:flex-end; gap:10px 24px; flex-wrap:wrap; }
.kp-mast-l { display:flex; gap:12px; align-items:center; }
.kp-name { font-family:'Noto Serif TC','Songti TC',serif; font-weight:900; font-size:clamp(30px,5.2vw,58px); letter-spacing:.12em; line-height:1; color:var(--ink); }
.kp-tagline { font-size:13px; color:var(--mute); letter-spacing:.2em; margin-top:6px; }
.kp-mast-r { text-align:right; font-size:13px; color:var(--ink2); }
.kp-date { font-family:'Noto Serif TC',serif; font-weight:700; font-size:16px; color:var(--ink); }
.kp-wxline { display:inline-flex; align-items:center; gap:6px; margin-top:2px; }
.kp-rule { border-top:3px solid var(--rule); border-bottom:1px solid var(--rule); height:5px; margin:12px 0 20px; }
.kp-cover { display:grid; grid-template-columns:minmax(0,1.6fr) minmax(0,1fr); grid-template-areas:"fig side" "lead side"; gap:16px 30px; }
.kp-fig { grid-area:fig; margin:0; }
.kp-fig svg { width:100%; height:auto; display:block; border-radius:14px 14px 4px 4px; border:1.5px solid var(--ink); aspect-ratio:12/5; }
.kp-fig figcaption { font-size:12px; color:var(--mute); margin-top:6px; }
.kp-lead { grid-area:lead; }
.kp-kicker { display:inline-block; background:var(--acc); color:#fff; font-weight:800; font-size:12px; padding:3px 10px; border-radius:3px; letter-spacing:.2em; }
.kp-kicker.alt { background:var(--teal); }
.kp-regime { margin-left:10px; font-size:12px; font-weight:700; color:var(--ink2); border:1px solid var(--ink2); border-radius:999px; padding:1px 9px; }
.kp-h1 { font-family:'Noto Serif TC',serif; font-weight:900; font-size:clamp(24px,3.3vw,40px); line-height:1.3; margin:10px 0 8px; color:var(--ink); letter-spacing:.02em; }
.kp-dek { font-size:16px; color:var(--ink2); margin:0; }
.kp-side { grid-area:side; border-left:1px solid var(--line); padding-left:26px; display:flex; flex-direction:column; align-items:flex-start; gap:10px; }
.kp-stamp { align-self:center; filter:drop-shadow(0 1px 0 rgba(0,0,0,.04)); }
.kp-why { font-size:14px; color:var(--ink2); }
.kp-nums { list-style:none; margin:4px 0 0; padding:0; width:100%; }
.kp-nums li { display:grid; grid-template-columns:1fr auto; gap:0 10px; padding:9px 0; border-bottom:1px dashed var(--line); }
.kp-nums .l { font-size:13px; color:var(--ink2); } .kp-nums b { font-family:Inter,'Noto Sans TC',sans-serif; font-size:24px; font-weight:800; text-align:right; font-variant-numeric:tabular-nums; }
.kp-nums small { grid-column:1 / -1; font-size:11.5px; color:var(--mute); }
.kp h3 { font-family:'Noto Serif TC',serif; font-weight:900; font-size:19px; margin:0 0 10px; padding-top:10px; border-top:2px solid var(--ink);
  display:flex; flex-wrap:wrap; align-items:center; gap:4px 8px; color:var(--ink); }
.kp h3 small { font-family:'Noto Sans TC',sans-serif; font-weight:500; font-size:12px; color:var(--mute); margin-left:auto; }
.kp h4 { margin:0 0 4px; font-size:15px; font-weight:800; color:var(--ink); }
.kp-grid3 { display:grid; grid-template-columns:repeat(3, minmax(0,1fr)); gap:26px; margin-top:28px; }
.kp-grid2 { display:grid; grid-template-columns:repeat(2, minmax(0,1fr)); gap:26px; }
.kp-col.span2 { grid-column:span 2; }
.kp-small { font-size:12.5px; color:var(--mute); margin:8px 0 0; }
.kp-ev { display:inline-block; font-size:10.5px; font-weight:700; padding:0 6px; border-radius:4px; vertical-align:1px; white-space:nowrap; }
.kp-ev.t { background:rgba(15,143,95,.14); color:var(--dn); } .kp-ev.r { background:rgba(107,100,87,.14); color:var(--mute); }
.kp-focus { list-style:none; margin:0; padding:0; display:flex; flex-direction:column; gap:12px; }
.kp-focus li { display:grid; grid-template-columns:40px 1fr; gap:10px; align-items:start; }
.kp-focus .n { width:36px; height:36px; border-radius:50%; background:var(--ink); color:var(--paper); display:flex; align-items:center; justify-content:center;
  font-family:'Noto Serif TC',serif; font-weight:900; font-size:19px; }
.kp-focus b { font-size:15.5px; } .kp-focus p { margin:2px 0 0; font-size:13.5px; color:var(--ink2); }
.kp-usrow { display:grid; grid-template-columns:88px 1fr 64px; gap:8px; align-items:center; padding:6px 0; border-bottom:1px dotted var(--line); font-size:14px; }
.kp-usrow .bar { position:relative; height:10px; background:rgba(27,36,51,.06); border-radius:5px; }
.kp-usrow .bar i { position:absolute; top:0; bottom:0; border-radius:5px; } .kp-usrow .bar i.u { background:var(--up); } .kp-usrow .bar i.d { background:var(--dn); }
.kp-usrow .v { text-align:right; font-family:Inter,sans-serif; font-variant-numeric:tabular-nums; }
.kp-usext { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:12.5px; color:var(--ink2); margin-top:8px; } .kp-usext b { font-family:Inter,sans-serif; color:var(--ink); }
.kp-wxgrid { display:grid; grid-template-columns:1fr; gap:6px; }
.kp-wx { display:grid; grid-template-columns:36px 1fr auto; align-items:center; gap:6px; background:var(--paper2); border:1px solid var(--line); border-radius:12px; padding:6px 10px; }
.kp-wx .g { font-size:13.5px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; } .kp-wx b { font-family:Inter,sans-serif; font-size:14px; }
.kp-route { margin-top:30px; }
.kp-metro { list-style:none; margin:4px 0 0; padding:18px 0 4px; display:flex; position:relative; overflow-x:auto; gap:0; scrollbar-width:thin; }
.kp-metro::before { content:""; position:absolute; left:10px; right:10px; top:47px; height:6px; border-radius:3px;
  background:linear-gradient(90deg, var(--acc), var(--saffron) 45%, var(--sky)); opacity:.85; }
.kp-metro li { position:relative; flex:1 0 92px; display:flex; flex-direction:column; align-items:center; text-align:center; gap:6px; padding:0 4px; }
.kp-metro .t { font-family:Inter,sans-serif; font-weight:700; font-size:13px; color:var(--ink2); height:18px; }
.kp-metro .dot { width:18px; height:18px; border-radius:50%; background:var(--paper); border:4px solid var(--ink); z-index:1; }
.kp-metro li.tw .dot { border-color:var(--up); } .kp-metro li.us .dot { border-color:var(--sky); } .kp-metro li.event .dot { border-color:var(--saffron); background:var(--saffron); }
.kp-metro li.kosto .dot { border-color:var(--teal); }
.kp-metro li.big .dot { width:22px; height:22px; margin-top:-2px; }
.kp-metro .lb { font-size:12.5px; line-height:1.35; color:var(--ink); max-width:110px; }
.kp-metro li.past { opacity:.45; }
.kp-metro li.next .dot { box-shadow:0 0 0 6px rgba(242,165,22,.28); animation:kpPulse 1.8s ease-in-out infinite; }
@keyframes kpPulse { 50% { box-shadow:0 0 0 11px rgba(242,165,22,.0); } }
.kp-todo2 { display:grid; grid-template-columns:1fr 1fr; gap:16px; }
.kp-todo { background:var(--paper2); border:1px solid var(--line); border-radius:14px 14px 14px 4px; padding:12px 14px; }
.kp-todo.c { border-top:4px solid var(--sky); } .kp-todo.a { border-top:4px solid var(--acc); }
.kp-todo ol { margin:4px 0 0; padding-left:18px; font-size:13.5px; } .kp-todo li { margin:4px 0; }
.kp-picks { display:flex; flex-wrap:wrap; gap:8px; }
.kp-pick { display:inline-flex; gap:6px; align-items:baseline; text-decoration:none; border:1.5px solid var(--ink); border-radius:999px; padding:4px 12px;
  background:var(--paper2); font-size:13.5px; transition:transform .15s; } .kp-pick:hover { transform:translateY(-1px); }
.kp-pick b { font-family:Inter,sans-serif; color:var(--acc); } .kp-pick em { font-style:normal; font-size:11px; color:var(--mute); }
.kp-story { margin-top:30px; }
.kp-columns { column-count:2; column-gap:34px; column-rule:1px solid var(--line); }
.kp-para { break-inside:avoid; margin-bottom:12px; } .kp-para p { margin:0; font-size:14.5px; text-align:justify; }
.kp-columns .kp-para:first-child p::first-letter { font-family:'Noto Serif TC',serif; font-weight:900; font-size:2.6em; float:left; line-height:1; margin:4px 8px 0 0; color:var(--acc); }
.kp-fact { position:relative; background:var(--paper2); border:1.5px solid var(--ink); border-radius:14px; padding:18px 14px 10px; margin:16px 0 0; }
.kp-fact .rib { position:absolute; top:-11px; left:12px; background:var(--saffron); color:#1b2433; font-weight:800; font-size:11.5px; padding:2px 9px; border-radius:999px; border:1.5px solid var(--ink); }
.kp-fact p { margin:0; font-size:13.5px; }
.kp-news { list-style:none; margin:0; padding:0; } .kp-news li { padding:7px 0; border-bottom:1px dotted var(--line); font-size:13.5px; }
.kp-news .tag { display:inline-flex; gap:4px; align-items:center; font-size:11px; font-weight:800; background:var(--ink); color:var(--paper); border-radius:4px; padding:0 6px; margin-right:6px; }
.kp-news .tag em { font-style:normal; opacity:.75; } .kp-news a { text-decoration:none; } .kp-news a:hover { text-decoration:underline; }
.kp-cal { list-style:none; margin:0; padding:0; } .kp-cal li { display:grid; grid-template-columns:auto 1fr; gap:0 10px; padding:7px 0; border-bottom:1px dotted var(--line); }
.kp-cal .w { font-family:Inter,'Noto Sans TC',sans-serif; font-weight:700; font-size:12.5px; color:var(--acc); white-space:nowrap; }
.kp-cal b { font-size:14px; } .kp-cal small { grid-column:2; font-size:12px; color:var(--mute); }
.kp-cal li.imp1 .w { color:var(--mute); }
.kp-week { margin-top:26px; background:var(--paper2); border:1.5px solid var(--ink); border-radius:16px; padding:16px 18px 18px; }
.kp-weekhd { display:flex; align-items:center; gap:12px; margin-bottom:10px; } .kp-weekhd h2 { font-family:'Noto Serif TC',serif; font-weight:900; font-size:clamp(20px,2.6vw,28px); margin:0; }
.kp-wtiles { display:grid; grid-template-columns:repeat(auto-fill, minmax(150px,1fr)); gap:10px; margin-bottom:16px; }
.kp-wtile { border:1px solid var(--line); border-radius:12px; padding:8px 10px; background:var(--paper); display:flex; flex-direction:column; gap:2px; }
.kp-wtile .nm { font-size:12.5px; color:var(--ink2); } .kp-wtile b { font-family:Inter,sans-serif; font-size:22px; font-weight:800; }
.kp-foot { margin-top:30px; border-top:3px double var(--rule); padding-top:10px; font-size:12px; color:var(--mute); }
.kp-foot p { margin:4px 0; }
/* 總覽封面卡 */
.kp-teaser { display:grid; grid-template-columns:minmax(0,1.15fr) minmax(0,1.4fr) auto; gap:18px; align-items:center; text-decoration:none !important;
  color:#1b2433 !important; background:#f6f1e6; border:1px solid #d9cdb5; border-radius:20px; padding:14px; margin:4px 0 16px;
  box-shadow:0 1px 2px rgba(27,36,51,.06), 0 18px 34px -24px rgba(27,36,51,.4); transition:transform .18s, box-shadow .18s; }
.kp-teaser:hover { transform:translateY(-2px); box-shadow:0 2px 4px rgba(27,36,51,.08), 0 24px 40px -22px rgba(27,36,51,.45); }
.kp-teaser.night { color:#efe8d8 !important; background:#151b2b; border-color:#2c3550; }
.kp-teaser *, .kp-teaser:hover * { text-decoration:none !important; }
.kp-teaser .kt-fig svg { width:100%; height:auto; display:block; border-radius:14px; border:1.5px solid currentColor; }
.kt-mast { display:flex; align-items:center; gap:8px; font-family:'Noto Serif TC',serif; font-weight:900; font-size:18px; letter-spacing:.1em; }
.kt-mast em { font-style:normal; font-family:'Noto Sans TC',sans-serif; font-weight:600; font-size:12px; letter-spacing:0; opacity:.75; margin-left:6px; }
.kp-teaser h2 { font-family:'Noto Serif TC',serif; font-weight:900; font-size:clamp(19px,2.2vw,26px); line-height:1.35; margin:8px 0 8px; color:inherit; }
.kt-nums { list-style:none; display:flex; flex-wrap:wrap; gap:6px 18px; margin:0; padding:0; } .kt-nums li { display:flex; flex-direction:column; }
.kt-nums .l { font-size:12px; opacity:.75; } .kt-nums b { font-family:Inter,sans-serif; font-size:21px; font-weight:800; }
.kt-nums .kp-up { color:#d93a2f; } .kt-nums .kp-dn { color:#0f8f5f; } .kp-teaser.night .kp-up { color:#ff6b5e; } .kp-teaser.night .kp-dn { color:#3fcf8e; }
.kt-focus { list-style:none; margin:10px 0 0; padding:0; display:flex; flex-direction:column; gap:3px; font-size:13.5px; }
.kt-focus b { display:inline-flex; width:20px; height:20px; border-radius:50%; background:currentColor; align-items:center; justify-content:center; margin-right:6px; font-size:11px; }
.kt-focus b { color:#f6f1e6; background:#1b2433; } .kp-teaser.night .kt-focus b { color:#151b2b; background:#efe8d8; }
.kt-more { display:inline-block; margin-top:10px; font-weight:800; font-size:13.5px; color:#1f4e8c; }
@media (max-width: 1100px) {
  .kp-cover { grid-template-columns:1fr; grid-template-areas:"fig" "lead" "side"; }
  .kp-side { border-left:0; padding-left:0; border-top:1px solid var(--line); padding-top:12px; display:grid; grid-template-columns:auto 1fr; align-items:center; }
  .kp-side .kp-nums { grid-column:1 / -1; }
  .kp-grid3 { grid-template-columns:repeat(2, minmax(0,1fr)); }
  .kp-teaser { grid-template-columns:minmax(0,1fr) minmax(0,1.3fr); } .kt-stamp { display:none; }
}
@media (max-width: 720px) {
  .kp { padding:14px 12px; border-radius:14px; font-size:14.5px; }
  .kp-mast { align-items:flex-start; } .kp-mast-r { text-align:left; }
  .kp h3 small { flex-basis:100%; margin-left:0; }
  .kp-grid3, .kp-grid2, .kp-todo2 { grid-template-columns:1fr; gap:18px; } .kp-col.span2 { grid-column:auto; }
  .kp-columns { column-count:1; }
  .kp-side { grid-template-columns:1fr; } .kp-stamp { width:110px; height:110px; }
  .kp-metro { flex-direction:column; padding:4px 0 4px 8px; overflow:visible; }
  .kp-metro::before { display:none; }
  .kp-metro .dot { position:relative; flex:0 0 auto; }
  .kp-metro li:not(:last-child) .dot::after { content:""; position:absolute; left:50%; top:calc(100% + 4px); width:4px; height:26px; margin-left:-2px;
    border-radius:2px; background:var(--saffron); opacity:.55; }
  .kp-metro li { flex:none; flex-direction:row; text-align:left; gap:12px; padding:5px 0; align-items:center; }
  .kp-metro .t { width:56px; height:auto; text-align:right; } .kp-metro .lb { max-width:none; }
  .kp-teaser { grid-template-columns:1fr; padding:10px; } .kp-teaser .kt-fig { order:0; }
  .kp-wtiles { grid-template-columns:repeat(2, minmax(0,1fr)); }
}
"""


def document(rep: dict, night: bool = False) -> str:
    """可下載、可用 LINE／Email 轉傳的單一 HTML 檔（內含 CSS，字型用 Google Fonts，沒有連到就用系統字）。"""
    d = rep.get("date", "")
    return ("<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width, initial-scale=1'>"
            f"<title>KOSTO 開盤報 {esc(d)}</title><link rel='preconnect' href='https://fonts.googleapis.com'>"
            "<link href='https://fonts.googleapis.com/css2?family=Noto+Sans+TC:wght@400;500;700;900&family=Noto+Serif+TC:wght@700;900&family=Inter:wght@400;600;700;800&display=swap' rel='stylesheet'>"
            f"<style>body{{margin:0;padding:12px;background:{'#0b1020' if night else '#ebe4d4'};}} .kp{{max-width:1180px;margin:0 auto;}}{PAPER_CSS}</style></head>"
            f"<body>{paper_html(rep, night)}</body></html>")
