"""v3.57.0 開盤報的簡報：把盤前日報變成七張投影片，一張只講一件事，最多三個重點。

使用者 2027-01-01：「重點是將大量資訊轉為關鍵重點，可做成簡報的型態重點呈現，如果可以每日產生短影片介紹更好」。
這裡只挑重點、不加新的判斷；數字全部來自 kosto/morning.py。畫面播放（kosto/show.py）與短影片（kosto/clip.py）用同一份內容。
影片會被轉傳，所以 market_only=True：只講市場，不放個股名單與任何買賣動作。"""
from __future__ import annotations

import math
import re

import pandas as pd

PT_MAX, TITLE_MAX = 30, 18
WEEK = "一二三四五六日"


def ok(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def p(x, d: int = 1) -> str:
    """+1.2%、−0.3%。"""
    return "–" if not ok(x) else f"{100 * x:+.{d}f}%".replace("-", "−")


def said(x, d: int = 1) -> str:
    """念出來的漲跌：上漲 1.2%。"""
    return "平盤" if not ok(x) or abs(x) < 5e-4 else f"{'上漲' if x > 0 else '下跌'} {abs(100 * x):.{d}f}%"


def tone(x, z: float = 5e-4) -> str:
    return "" if not ok(x) or abs(x) < z else "up" if x > 0 else "dn"


def cut(t: str, n: int = PT_MAX) -> str:
    """留到第一個停頓；還是太長就截斷。"""
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    if len(t) <= n:
        return t
    m = [i for i, c in enumerate(t[: n + 1]) if c in "，；。：、（｜"]
    return (t[: m[-1]] if m and m[-1] >= n * .5 else t[: n - 1]).rstrip("，；。：、（｜ ") + "…"


def _rows(rep: dict) -> dict:
    return {r["key"]: r for r in (rep.get("us") or {}).get("rows") or []}


def usable(rep: dict) -> dict:
    """開盤預估現在能不能講（RC23-19）。四件事都成立才行：歷史上驗過、昨晚美股真的收到、日期對得上、數字是有限的。
    封面、簡報、影片、朗讀都問這一個函式；不成立就寫「預估暫停」和原因，不留舊數字。回傳 {ok, why, g2330}。"""
    pr, q = (rep.get("link") or {}).get("pred") or {}, _rows(rep)
    if not ok(pr.get("gap")):
        return {"ok": False, "why": "今天沒有算出預估", "g2330": False}
    if pr.get("tested") is not True:
        return {"ok": False, "why": "這個預估還沒通過歷史檢驗", "g2330": False}
    if sum(k in q and ok(q[k].get("chg")) for k in ("GSPC", "IXIC", "SOX")) < 2:
        return {"ok": False, "why": "昨晚美股行情沒有收到", "g2330": False}
    try:
        gap = (pd.Timestamp(rep["date"]) - pd.Timestamp(rep["us_date"])).days
    except (KeyError, ValueError, TypeError):
        return {"ok": False, "why": "不知道美股是哪一天的收盤", "g2330": False}
    if not 1 <= gap <= 5:
        return {"ok": False, "why": "美股行情不是最近一個交易日", "g2330": False}
    return {"ok": True, "why": "", "g2330": bool(pr.get("g2330_tested")) and ok(pr.get("g2330"))}


def open_word(g) -> str:
    if not ok(g):
        return "開盤預估暫停"
    a = abs(g)
    return "預估平盤附近開出" if a < .003 else f"預估{'小漲' if g > 0 else '小跌'}開出" if a < .01 else f"預估{'開高' if g > 0 else '開低'}超過 1%"


def us_word(q: dict) -> str:
    v = {k: q[k]["chg"] for k in ("GSPC", "IXIC", "SOX") if k in q and ok(q[k].get("chg"))}
    if len(v) < 2:
        return "昨晚美股"
    sx = v.get("SOX")
    if sx is not None and sx == max(v.values()) and sx >= .01:
        return "美股：半導體領漲"
    if sx is not None and sx == min(v.values()) and sx <= -.01:
        return "美股：半導體跌最多"
    return "美股全面上漲" if min(v.values()) > .001 else "美股全面下跌" if max(v.values()) < -.001 else "美股漲跌互見"


def _cover(rep: dict, d: pd.Timestamp, nx: dict | None) -> dict:
    us = usable(rep)
    g, q = ((rep.get("link") or {}).get("pred") or {}).get("gap") if us["ok"] else None, _rows(rep)
    st = rep.get("taiex") or {}
    zh, mv = (rep.get("analysis") or {}).get("regime") or ["", ""], {m["key"]: m for m in rep.get("movers") or []}
    vix, tm = (q.get("VIX") or {}).get("price"), (mv.get("TSM") or {}).get("chg")
    ti = [("費半", p(q["SOX"]["chg"]), tone(q["SOX"]["chg"]))] if "SOX" in q else []
    ti += [("台積電 ADR", p(tm), tone(tm))] if ok(tm) else []
    ti += [("恐慌指數", f"{vix:.0f}", "warn" if vix >= 20 else "")] if ok(vix) else []
    ti += [("加權近 20 日", p(st["r20"]), tone(st["r20"]))] if ok(st.get("r20")) else []
    far = f"離一年高點 {p(st['dd250'], 0)}" if ok(st.get("dd250")) else ""
    pts = [x for x in ["，".join(q_ for q_ in (f"市況{zh[1]}" if zh[1] else "", far) if q_)] if x] + ([f"下一件大事：{nx['when']} {cut(nx['name'], 14)}"] if nx else [])
    pts = ([us["why"]] if not us["ok"] else []) + pts
    return {"k": "cover", "kick": f"{d.month} 月 {d.day} 日　星期{WEEK[d.weekday()]}", "title": open_word(g), "big": p(g) if ok(g) else "", "tone": tone(g, .003), "pts": pts[:3], "viz": {"type": "tiles", "rows": ti} if len(ti) >= 2 else None,
            "say": f"{d.month}月{d.day}日，星期{WEEK[d.weekday()]}。{open_word(g)}" + (f"，大約{said(g)}" if ok(g) else "") + (f"。目前市況{zh[1]}。" if zh[1] else "。")}


def _us(rep: dict) -> dict | None:
    q = _rows(rep)
    try:
        if not 1 <= (pd.Timestamp(rep["date"]) - pd.Timestamp(rep["us_date"])).days <= 5:      # 不是最近一場美股：整張不放，不拿舊行情當昨晚
            return None
    except (KeyError, ValueError, TypeError):
        pass
    mv = {m["key"]: m for m in rep.get("movers") or []}
    rows = [(nm, q[k]["chg"]) for k, nm in (("SOX", "費半"), ("IXIC", "那斯達克"), ("GSPC", "標普 500")) if k in q and ok(q[k].get("chg"))]
    rows += [(nm, mv[k]["chg"]) for k, nm in (("TSM", "台積電 ADR"), ("NVDA", "輝達"), ("MU", "美光")) if k in mv and ok(mv[k].get("chg"))]
    if len(rows) < 2:
        return None
    vix, pts = (q.get("VIX") or {}).get("price"), []
    hi, lo = max(rows, key=lambda r: r[1]), min(rows, key=lambda r: r[1])
    pts.append(f"最強：{hi[0]} {p(hi[1])}")
    pts.append(f"最弱：{lo[0]} {p(lo[1])}")
    if ok(vix):
        pts.append(f"恐慌指數 {vix:.0f}，{'緊張' if vix >= 25 else '偏高' if vix >= 20 else '平穩'}")
    return {"k": "us", "kick": "昨晚美股", "title": us_word(q), "tone": tone(rows[0][1]), "pts": pts, "viz": {"type": "bars", "rows": rows[:6]},
            "say": f"{us_word(q)}。" + "，".join(f"{n}{' ' if n[-1].isdigit() else ''}{said(v)}" for n, v in rows[:3]) + (f"。恐慌指數 {vix:.0f}。" if ok(vix) else "。")}


def _open(rep: dict, market_only: bool = False) -> dict | None:
    pr, us = (rep.get("link") or {}).get("pred") or {}, usable(rep)
    g = pr.get("gap")
    if not us["ok"]:
        return None
    if market_only or not us["g2330"]:                                         # 公開版不放任何個股的預估
        pr = {**pr, "g2330": None}
    h, pts = pr.get("hist") or {}, [f"區間 {p(pr.get('lo'))}～{p(pr.get('hi'))}"]
    if ok(pr.get("g2330")):
        pts.append("台積電約平盤" if abs(pr["g2330"]) < 5e-4 else f"台積電約 {p(pr['g2330'])}")
    if ok(h.get("oc")):
        pts.append(f"以前同樣預估，開盤到收盤平均 {p(h['oc'], 2)}")
    tip = "開高的日子，盤中常回落" if g >= .01 else "開低的日子，盤中常回升" if g <= -.01 else ""
    return {"k": "open", "kick": "台股怎麼開", "title": f"大盤約 {p(g)}", "tone": tone(g, .003), "pts": pts[:3], "viz": {"type": "range", "lo": pr.get("lo"), "hi": pr.get("hi"), "gap": g},
            "say": f"大盤預估{said(g)}，區間從 {p(pr.get('lo'))} 到 {p(pr.get('hi'))}。" + (f"台積電大約{said(pr['g2330'])}。" if ok(pr.get("g2330")) else "") + (tip + "。" if tip else "")}


def _groups(rep: dict) -> dict | None:
    gs = [g for g in (rep.get("groups") or {}).get("groups") or [] if ok(g.get("pred"))]
    if len(gs) < 4:
        return None
    nm = lambda s: str(s).split("-")[-1].split("－")[-1]                       # noqa: E731
    seen, top, bot = set(), [], []
    for g in gs:
        if nm(g["group"]) not in seen and len(top) < 3:
            seen.add(nm(g["group"]))
            top.append((nm(g["group"]), g["pred"]))
    for g in gs[::-1]:
        if nm(g["group"]) not in seen and len(bot) < 3:
            seen.add(nm(g["group"]))
            bot.append((nm(g["group"]), g["pred"]))
    return {"k": "groups", "kick": "哪一群比較強", "title": cut(f"{top[0][0]}最強", TITLE_MAX), "tone": tone(top[0][1]), "pts": [f"最強：{'、'.join(n for n, _ in top)}", f"最弱：{'、'.join(n for n, _ in bot)}", "跳空多在開盤反映完，之後很少延續"],
            "viz": {"type": "bars", "rows": top + bot[::-1]}, "say": f"開盤可能比較強的是{'、'.join(n for n, _ in top)}，比較弱的是{'、'.join(n for n, _ in bot)}。族群跳空多半在開盤就反映完。"}


def _market(rep: dict) -> dict | None:
    t = rep.get("taiex") or {}
    y = [float(v) for v in t.get("spark") or [] if ok(v)]
    if len(y) < 15:
        return None
    zh, pts = ((rep.get("analysis") or {}).get("regime") or ["", "正常"])[1], []
    if ok(t.get("r20")):
        pts.append(f"近 20 日 {p(t['r20'])}")
    if ok(t.get("dd250")):
        pts.append(f"離一年高點 {p(t['dd250'])}")
    tx = next((x["text"] for x in (rep.get("analysis") or {}).get("paragraphs") or [] if x.get("title") == "市況定位"), "")
    m = re.search(r"外資連 (\d+) 日(買|賣)超，近 5 日 ([+-][\d,]+) 億", tx)
    if m:
        pts.append(f"外資連 {m[1]} 日{m[2]}超，5 日 {m[3].replace('-', '−')} 億")
    return {"k": "market", "kick": "大盤在哪裡", "title": f"市況{zh}", "tone": "", "big": f"{t.get('close', y[-1]):,.0f}", "pts": pts[:3], "viz": {"type": "line", "y": y[-60:]},
            "say": f"加權指數收在 {t.get('close', y[-1]):,.0f} 點，市況{zh}。" + (f"近二十日{said(t['r20'])}。" if ok(t.get("r20")) else "") + (f"外資連續 {m[1]} 天{m[2]}超。" if m else "")}


def _news(rep: dict) -> dict | None:
    it = [x for x in (rep.get("news") or {}).get("items") or [] if x.get("title")]
    if not it:
        return None
    th = [r for r in (rep.get("analysis") or {}).get("themes") or [] if r.get("tag") not in (None, "其他")]
    seen, pick = set(), []
    for x in it:
        t = re.split(r"\s[-|–｜]\s", str(x["title"]))[0].strip()
        if t[:10] not in seen:
            seen.add(t[:10])
            pick.append((cut(t, 34), str(x.get("source") or "")))
        if len(pick) >= 3:
            break
    ti = f"消息集中在{th[0]['tag']}" if th else f"{'一兩三'[len(pick) - 1]}則消息"
    return {"k": "news", "kick": "消息", "title": cut(ti, TITLE_MAX), "tone": "", "pts": [], "viz": {"type": "list", "rows": pick}, "say": f"{ti}。" + "。".join(t for t, _ in pick) + "。"}


def _list(rep: dict, sectors: dict | None) -> dict | None:
    pk = rep.get("picks") or []
    if not pk:
        return None
    by: dict[str, int] = {}
    for x in pk:
        s = (sectors or {}).get(str(x["ticker"]))
        if s:
            by[s] = by.get(s, 0) + 1
    new = [x for x in pk if not x.get("kept")]
    top = max(by.items(), key=lambda q: q[1]) if by else None
    pts = [f"{top[0]}占 {top[1]}／{len(pk)} 檔" + ("，會一起漲跌" if top[1] >= 3 else "") if top else "", f"新進 {len(new)} 檔" if new else "和上一份相同", "模型還沒通過前瞻驗證，只供觀察"]
    return {"k": "list", "kick": "中線研究名單", "title": f"{len(pk)} 檔，只供觀察", "tone": "warn" if top and top[1] >= 3 else "", "pts": [x for x in pts if x], "viz": {"type": "chips", "rows": [(x.get("name") or x["ticker"], bool(x.get("kept"))) for x in pk[:8]]},
            "say": f"中線研究名單 {len(pk)} 檔。" + (f"最集中在{top[0]}，{top[1]} 檔。" if top and top[1] >= 2 else "") + "模型還沒有通過前瞻驗證，只供觀察。"}


def _today(rep: dict, d: pd.Timestamp, evs: list[dict]) -> dict:
    rows = [("09:00", "開盤，看有沒有照預估走"), ("13:30", "收盤")]
    rows += [(e["hm"], cut(e["name"], 20)) for e in evs]
    rows += [("23:00", "法人、融資到齊，名單定版")]
    rows = sorted(dict.fromkeys(rows), key=lambda r: r[0])[:5]
    big = [e for e in evs if e.get("imp", 0) >= 2]
    return {"k": "today", "kick": "今天看什麼", "title": cut(f"{big[0]['hm']} {big[0]['name']}", TITLE_MAX) if big else "今天沒有重大數據", "tone": "warn" if big else "", "pts": [], "viz": {"type": "times", "rows": rows},
            "say": (f"今天最重要的是{big[0]['hm']}的{big[0]['name']}。" if big else "今天沒有重大數據。") + "以上由程式依公開資料整理，不是投資建議。"}


def events_of(day: pd.Timestamp) -> tuple[list[dict], dict | None]:
    """（今天台北時間的大事, 下一件大事）。"""
    from . import events as EV
    try:
        a = day.tz_localize("Asia/Taipei") if day.tzinfo is None else day
        today = [{"hm": f"{e['t']:%H:%M}", "name": e["name"], "imp": e["imp"]} for e in EV.between(a, a + pd.Timedelta(hours=29), 1)]
        n = EV.next_event(a)
        return today, ({"when": f"{n['t'].month}/{n['t'].day}", "name": n["name"]} if n else None)
    except Exception:  # noqa: BLE001
        return [], None


def build(rep: dict | None, sectors: dict | None = None, market_only: bool = False) -> list[dict]:
    """日報 → 投影片。算不出來的那一張就少一張，不補話。"""
    if not rep:
        return []
    d = pd.Timestamp(rep.get("date") or pd.Timestamp.now(tz="Asia/Taipei").date())
    evs, nx = events_of(d)
    out = [_cover(rep, d, nx), _us(rep), _open(rep, market_only), _groups(rep), _market(rep), _news(rep)]
    if not market_only:
        out.append(_list(rep, sectors))
    out.append(_today(rep, d, evs))
    return [{**s, "pts": [cut(x) for x in s["pts"]][:3], "title": cut(s["title"], TITLE_MAX)} for s in out if s]


def bullets(slides: list[dict]) -> list[tuple]:
    """不播放也能掃完：每一張一行（小標, 結論, 補充, 顏色）。"""
    out = []
    for s in slides:
        v = s.get("viz") or {}
        ex = s["pts"][0] if s["pts"] else (v["rows"][0][0] if v.get("type") == "list" and v.get("rows") else "")
        if s["k"] == "news" and s["title"].endswith("則消息"):           # 沒有共同主題：直接寫最前面那一則，不寫「三則消息」
            out.append((s["kick"], cut(ex, 22), f"另外還有 {len(v['rows']) - 1} 則" if len(v["rows"]) > 1 else "", ""))
            continue
        out.append((s["kick"] if s["k"] != "cover" else "一句話", s["title"] + (f"　{s['big']}" if s.get("big") and s["k"] != "open" else ""), ex, s.get("tone") or ""))
    return out
