"""v3.33 重大即時投資快訊（docs/v3.33_notes.md）。

美股幾乎 23 小時交易（Nasdaq／NYSE Arca 夜盤 + 期貨），消息隨時反映在價格上。這個模組每 30 秒看一次：
1. 急漲急跌偵測：每個指標「最近 W 分鐘（預設 10）」的漲跌，超過門檻就發快訊；門檻依指標性質不同
   （指數 10 分鐘 1%＝警示、2%＝重大；個股 2.5%／5%；VIX、殖利率、美元、黃金、原油各自的級距），可調敏感度與時間窗。
2. 可能原因：同一時間窗內「跨資產指紋」（股、債、美元、VIX、黃金、原油誰在動）＋ 行事曆（CPI、聯準會等公布時間）
   ＋ 同時段新聞標題的關鍵字（川普／關稅、聯準會、地緣政治、半導體…）→ 依分數排出 1～3 個「可能」原因。
   只是推測：價格先動、新聞後到很常見；新聞與價格同時段不代表因果。
3. 接下來怎麼做：空手觀望／分批加碼／減碼避險／續抱（不追高），依急漲急跌程度、是否已止穩、台股市況與交易時段；
   附「接下來觀盤重點」。這些規則是參考（未回測，10 分鐘資料只有近幾週）；有引用到的歷史統計會標出處。
不改選股模型、不下單。
"""
from __future__ import annotations

import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

from . import events as EV

TZ = "Asia/Taipei"
YAHOO = os.getenv("KOSTO_YAHOO_HOST") or "https://query1.finance.yahoo.com/v8/finance/chart/"   # 環境變數只供測試
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}

# (鍵, Yahoo 代號, 中文, 性質, 小數位)
INSTR = [("NQF", "NQ=F", "那指期", "index", 0), ("ESF", "ES=F", "標普期", "index", 1), ("YMF", "YM=F", "道瓊期", "index", 0),
         ("TWII", "^TWII", "加權指數", "index", 0), ("SOXX", "SOXX", "費半 ETF", "index", 2),
         ("NVDA", "NVDA", "輝達", "stock", 2), ("TSM", "TSM", "台積電 ADR", "stock", 2),
         ("VIX", "^VIX", "VIX 恐慌指數", "vix", 2), ("TNX", "^TNX", "美 10 年債殖利率", "yield", 3),
         ("DXY", "DX-Y.NYB", "美元指數", "fx", 2), ("GC", "GC=F", "黃金", "gold", 1), ("CL", "CL=F", "原油", "oil", 2)]
ZH = {k: zh for k, _, zh, _, _ in INSTR}
KIND = {k: kd for k, _, _, kd, _ in INSTR}
DIG = {k: d for k, _, _, _, d in INSTR}
SYM = {k: s for k, s, _, _, _ in INSTR}
# 10 分鐘時間窗的三級門檻（注意、警示、重大）；yield 單位＝基點（bp），其他＝漲跌幅
THR = {"index": (0.006, 0.01, 0.02), "stock": (0.015, 0.025, 0.05), "vix": (0.08, 0.15, 0.25), "yield": (4.0, 7.0, 12.0),
       "fx": (0.003, 0.005, 0.01), "gold": (0.008, 0.015, 0.03), "oil": (0.015, 0.03, 0.05)}
LEVEL_ZH = ["平穩", "注意", "警示", "重大"]
LEVEL_COL = ["#8b8f98", "#5f636c", "#8a6400", "#a3246f"]          # v3.34：不用整片橘色，等級只用細色條與小標籤
SENS = {"敏感": 0.7, "標準": 1.0, "只看大事": 1.5}
WINDOWS = (5, 10, 15, 30)
EQ = ("NQF", "ESF", "YMF")
SEMI = ("SOXX", "NVDA", "TSM")


def thresholds(kind: str, window: float = 10, sens: float = 1.0) -> tuple:
    """時間窗越長門檻越高（約 √時間）：5 分鐘 ×0.71、15 分鐘 ×1.22、30 分鐘 ×1.73。"""
    k = (max(float(window), 1.0) / 10.0) ** 0.5 * float(sens)
    return tuple(x * k for x in THR[kind])


# ---------------------------------------------------------------------------------------------- 資料
def parse(payload: dict) -> dict | None:
    """Yahoo chart（1 分 K，含盤前盤後）→ {"s": 台北時間的收盤序列, "prev": 前一交易日收盤, "price", "time"}。"""
    res = ((payload or {}).get("chart") or {}).get("result") or []
    if not res:
        return None
    m = res[0] or {}
    meta = m.get("meta") or {}
    ts = m.get("timestamp") or []
    q = (((m.get("indicators") or {}).get("quote") or [{}])[0]) or {}
    cl = (list(q.get("close") or []) + [None] * len(ts))[:len(ts)]
    s = pd.Series([np.nan if c is None else float(c) for c in cl],
                  index=pd.to_datetime(ts, unit="s", utc=True).tz_convert(TZ).tz_localize(None), dtype=float).dropna()
    s = s[~s.index.duplicated(keep="last")].sort_index()
    if s.empty:
        return None
    prev = meta.get("chartPreviousClose") or meta.get("previousClose")
    try:
        prev = float(prev)
    except (TypeError, ValueError):
        prev = np.nan
    return {"s": s, "prev": prev, "price": float(s.iloc[-1]), "time": s.index[-1]}


def fetch(sym: str, timeout: float = 4, session=None, rng: str = "1d") -> dict | None:
    from . import netsafe as NS                       # v3.35：重試＋主機切換＋健康紀錄
    sess = session
    d = parse(NS.yahoo_chart(sym, {"range": rng, "interval": "1m", "includePrePost": "true"}, timeout=timeout, session=sess))
    if (d is None or len(d["s"]) < 15) and rng == "1d":
        d2 = fetch(sym, timeout, sess, "5d")
        return d2 or d
    return d


def fetch_all(keys=None, timeout: float = 4) -> dict:
    """{鍵: {s, prev, price, time}}；抓不到的略過（並行）。"""
    import requests
    keys = [k for k in (keys or SYM) if k in SYM]
    sess = requests.Session()

    def one(k):
        try:
            return k, fetch(SYM[k], timeout, sess)
        except Exception:  # noqa: BLE001
            return k, None
    with ThreadPoolExecutor(max_workers=min(8, len(keys) or 1)) as ex:
        return {k: d for k, d in ex.map(one, keys) if d}


# ---------------------------------------------------------------------------------------------- 開盤狀態（v3.49.7：沒有資料不能寫成休市）
def futures_clock(now=None) -> dict:
    """美股指數期貨現在有沒有交易：美東週日 18:00 到週五 17:00，每天 17:00～18:00 休息一小時（夏令時間自動換算；假日提早收盤不在這裡判斷）。
    → {open, why: '' | '週末' | '每日休息', next: 台北時間的下一次開盤}"""
    n = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    et = (n.tz_localize(TZ) if n.tzinfo is None else n).tz_convert("America/New_York").tz_localize(None)
    wd, h = et.weekday(), et.hour
    weekend = wd == 5 or (wd == 4 and h >= 17) or (wd == 6 and h < 18)
    why = "週末" if weekend else "每日休息" if h == 17 else ""
    nxt = None
    if why:
        d = et.normalize() + pd.Timedelta(days=(6 - wd) % 7 if weekend else 0) + pd.Timedelta(hours=18)
        nxt = d.tz_localize("America/New_York").tz_convert(TZ).tz_localize(None)
    return {"open": not why, "why": why, "next": nxt}


def idle_state(now=None, data: dict | None = None, enabled: bool = True) -> dict:
    """沒有任何即時指標時，照實說原因：未開啟｜休市｜抓不到｜沒有新成交。只有行事曆說休市才寫休市。"""
    if not enabled:
        return {"code": "off", "zh": "快訊未開啟", "why": "分時資料來自 Yahoo，尚未確認使用條款；這裡不判斷市場有沒有開盤"}
    c = futures_clock(now)
    if not c["open"]:
        t = c["next"]
        return {"code": "closed", "zh": "美股期貨" + ("週末休市" if c["why"] == "週末" else "每日休息一小時"),
                "why": f"{t:%m/%d}（{'一二三四五六日'[t.weekday()]}）{t:%H:%M}（台北）恢復交易"}
    last = [d["s"].index[-1] for d in (data or {}).values() if d.get("s") is not None and len(d["s"])]
    if not last:
        return {"code": "fail", "zh": "分時資料抓不到", "why": "不是休市；每 30 秒重試一次"}
    return {"code": "stale", "zh": "沒有新的成交", "why": f"最後一筆 {max(last):%m/%d %H:%M}；可能是假日提早收盤，或來源停止更新"}


# ---------------------------------------------------------------------------------------------- 偵測
def window_move(s: pd.Series, minutes: float = 10, now=None, kind: str = "index", stale_min: float = 20) -> dict | None:
    """最近 minutes 分鐘的變化：move＝最新 ÷ 時間窗起點 − 1（殖利率：差幾個基點）；hi／lo＝時間窗內高低；
    rec＝從時間窗內極端值收復了多少（0～1）；stale＝最新一筆離 now 太久（休市，或來源沒有更新）。"""
    s = s.dropna() if s is not None else None
    if s is None or len(s) < 3:
        return None
    t1 = s.index[-1]
    if now is None:
        now = t1
    else:
        now = pd.Timestamp(now)
        now = now.tz_convert(TZ).tz_localize(None) if now.tzinfo is not None else now
    t0 = t1 - pd.Timedelta(minutes=minutes)
    base_s = s[s.index <= t0]
    if base_s.empty:
        return None
    base, last = float(base_s.iloc[-1]), float(s.iloc[-1])
    seg = s[s.index > t0]
    hi, lo = float(max(seg.max(), base)), float(min(seg.min(), base))
    if kind == "yield":
        move = (last - base) * 100.0                                  # ^TNX 以百分比報價：0.07 ＝ 7bp
    else:
        move = last / base - 1 if base else np.nan
    if move < 0:
        rec = (last - lo) / (base - lo) if base > lo else 0.0
    else:
        rec = (hi - last) / (hi - base) if hi > base else 0.0
    return {"move": float(move), "base": base, "last": last, "hi": hi, "lo": lo, "t0": base_s.index[-1], "t1": t1,
            "rec": float(np.clip(rec, 0, 1)), "stale": bool(now - t1 > pd.Timedelta(minutes=stale_min)), "n": int(len(seg))}


def level_of(move: float, kind: str, window: float = 10, sens: float = 1.0) -> int:
    if move is None or not np.isfinite(move):
        return 0
    th = thresholds(kind, window, sens)
    a = abs(move)
    return 3 if a >= th[2] else 2 if a >= th[1] else 1 if a >= th[0] else 0


def scan(data: dict, window: float = 10, sens: float = 1.0, now=None) -> dict:
    """{鍵: {zh, kind, move, z（÷警示門檻，帶正負）, level, day（相對前一交易日收盤）, …}}；休市中的指標 level＝0。"""
    out = {}
    for k, d in (data or {}).items():
        if k not in KIND:
            continue
        kd = KIND[k]
        w = window_move(d["s"], window, now, kd)
        if not w:
            continue
        th = thresholds(kd, window, sens)
        lv = 0 if w["stale"] else level_of(w["move"], kd, window, sens)
        prev = d.get("prev", np.nan)
        day = ((w["last"] - prev) * 100 if kd == "yield" else w["last"] / prev - 1) if prev and np.isfinite(prev) else np.nan
        out[k] = {**w, "key": k, "zh": ZH[k], "kind": kd, "level": lv, "level_zh": LEVEL_ZH[lv], "z": float(w["move"] / th[1]),
                  "thr": th, "day": float(day) if np.isfinite(day) else np.nan, "window": window}
    return out


def alerts(sc: dict, min_level: int = 2) -> list[dict]:
    """達到 min_level（預設警示）的指標，依等級、|z| 排序。"""
    al = [dict(v) for v in sc.values() if v["level"] >= min_level]
    for a in al:
        a["dir"] = "up" if a["move"] > 0 else "down"
    return sorted(al, key=lambda a: (-a["level"], -abs(a["z"])))


def _pts(last, x, dg) -> str:
    """v3.38 統一列法：漲跌點（由現價與漲跌幅反推）＋漲跌幅。"""
    try:
        last, x = float(last), float(x)
    except (TypeError, ValueError):
        return f"{x * 100:+.2f}%"
    if not (np.isfinite(last) and np.isfinite(x)) or x <= -1:
        return f"{x * 100:+.2f}%"
    p = last - last / (1 + x)
    dg = dg if dg is not None else (0 if abs(last) >= 10000 else 1 if abs(last) >= 100 else 2)
    dg = max(dg, 2) if abs(p) < 1 else dg
    return f"{'+' if p > 0 else '−' if p < 0 else ''}{abs(p):,.{dg}f} ({x * 100:+.2f}%)"


def fmt_move(a: dict, dg: int | None = None) -> str:
    """時間窗內的漲跌幅（門檻用的數字；漲跌點另見 move_pts）。"""
    return f"{a['move']:+.0f}bp" if a.get("kind") == "yield" else f"{a['move'] * 100:+.2f}%"


def move_pts(a: dict, dg: int | None = None) -> str:
    """時間窗內的漲跌點（由現價與漲跌幅反推）。"""
    if a.get("kind") == "yield" or a.get("last") is None:
        return ""
    return _pts(a.get("last"), a["move"], dg).split(" (")[0]


def fmt_day(a: dict, dg: int | None = None) -> str:
    d = a.get("day")
    if d is None or not np.isfinite(d):
        return "–"
    if a.get("kind") == "yield":
        return f"{d:+.0f}bp"
    return _pts(a.get("last"), d, dg) if a.get("last") is not None else f"{d * 100:+.2f}%"


# ---------------------------------------------------------------------------------------------- 可能原因
NEWS_TAGS = [("聯準會／利率", r"Fed|聯準會|FOMC|升息|降息|利率|殖利率|華許|Warsh|鮑爾|Powell|通膨|CPI|PCE|非農|就業"),
             ("川普／關稅", r"川普|Trump|關稅|tariff|貿易戰|白宮|行政命令"),
             ("地緣政治", r"戰爭|衝突|飛彈|攻擊|台海|中東|伊朗|以色列|俄羅斯|烏克蘭|荷莫茲|制裁|空襲"),
             ("半導體／AI", r"輝達|NVIDIA|AI|晶片|半導體|台積|出口管制|HBM|伺服器|博通|美光"),
             ("能源", r"原油|油價|OPEC|天然氣"),
             ("財報", r"財報|營收|財測|法說|EPS")]
NEWS_Q = ["美股 急跌 OR 大跌 OR 急漲 OR 大漲 OR 重挫", "川普 OR Trump 關稅 OR 股市", "聯準會 OR Fed OR 華許", "輝達 OR 台積電 OR 半導體 OR 出口管制",
          "中東 OR 伊朗 OR 台海 OR 飛彈"]
CAUSE = {"event": ("剛公布／即將公布的重大事件", None), "dovish": ("聯準會／利率偏鴿（降息預期升溫）", "聯準會／利率"),
         "hawkish": ("利率／通膨偏鷹（數據或聯準會談話）", "聯準會／利率"), "riskoff": ("避險：地緣政治或突發事件", "地緣政治"),
         "oil": ("能源／中東：油價急動", "能源"), "semi": ("半導體／AI 個別消息（輝達、台積電、出口管制、財報）", "半導體／AI"),
         "trade": ("關稅／貿易（川普談話、白宮政策）", "川普／關稅"), "tw": ("台股本地因素（權值股、外資期貨、國內政策）", None),
         "riskon": ("風險偏好回升（利多消息、空頭回補）", None)}


def tag_news(items: list) -> list[dict]:
    out = []
    for x in items or []:
        tags = [t for t, pat in NEWS_TAGS if re.search(pat, x.get("title", ""), re.I)]
        out.append({**x, "tags": tags})
    return out


def _avg(sc, keys):
    z = [sc[k]["z"] for k in keys if k in sc and not sc[k]["stale"]]
    return float(np.mean(z)) if z else 0.0


def causes(sc: dict, now=None, news: list | None = None, near_events: list | None = None) -> list[dict]:
    """跨資產指紋＋行事曆＋新聞 → [{key, zh, score, why, news}]（分數高到低，最多 3 個）。只是推測。"""
    z = {k: (v["z"] if not v["stale"] else 0.0) for k, v in sc.items()}
    eq, semi = _avg(sc, EQ), _avg(sc, SEMI)
    tw, vix, tnx, dxy, gc, cl = (z.get(k, 0.0) for k in ("TWII", "VIX", "TNX", "DXY", "GC", "CL"))
    us_live = any(k in sc and not sc[k]["stale"] for k in EQ)
    cand = []
    for e in near_events or []:
        cand.append(("event", 3.0 + e.get("imp", 2) * 0.3, f"{EV.when_text(e['t'], now)} {e['name']}：{e.get('why', '')}", e["name"]))
    if eq > 0.5 and tnx < -0.5:
        cand.append(("dovish", min(eq, -tnx) + (0.5 if dxy < -0.3 else 0), f"股市漲（{eq:+.1f}）、殖利率降（{tnx:+.1f}）" + ("、美元走弱" if dxy < -0.3 else ""), None))
    if eq < -0.5 and tnx > 0.5:
        cand.append(("hawkish", min(-eq, tnx) + (0.5 if dxy > 0.3 else 0), f"股市跌（{eq:+.1f}）、殖利率升（{tnx:+.1f}）" + ("、美元走強" if dxy > 0.3 else ""), None))
    if eq < -0.5 and vix > 0.5 and (gc > 0.3 or tnx < -0.3):
        cand.append(("riskoff", min(-eq, vix) + 0.3 * (gc > 0.3) + 0.3 * (tnx < -0.3), f"股市跌、VIX 升（{vix:+.1f}）" + ("、黃金漲" if gc > 0.3 else "") + ("、資金躲進公債" if tnx < -0.3 else ""), None))
    if abs(cl) > 1:
        cand.append(("oil", abs(cl), f"原油 {'急漲' if cl > 0 else '急跌'}（{cl:+.1f}）", None))
    if abs(semi) > 1 and abs(semi) > abs(eq) + 0.8:
        cand.append(("semi", abs(semi) - abs(eq), f"半導體（{semi:+.1f}）動得比大盤（{eq:+.1f}）大很多", None))
    if eq < -0.7 and dxy > 0.3 and abs(tnx) < 0.6:
        cand.append(("trade", 0.8 + min(-eq, 2) * 0.2, "股市跌、美元走強、殖利率不太動：貿易或政策消息常見的組合", None))
    if abs(tw) > 1 and (abs(eq) < 0.5 or not us_live):
        cand.append(("tw", abs(tw), f"加權指數（{tw:+.1f}）大動、美股期貨{'平穩' if us_live else '休市'}", None))
    if eq > 0.8 and vix < -0.8:
        cand.append(("riskon", min(eq, -vix), f"股市漲、VIX 降（{vix:+.1f}）", None))
    if not cand and (abs(eq) > 1 or abs(semi) > 1 or abs(tw) > 1):     # 沒有明顯指紋：列最常見的兩類，靠新聞判斷
        cand += [("trade", 0.4, "指紋不明顯：政策或談話類消息最常見，請看下方同時段新聞", None),
                 ("semi" if abs(semi) >= abs(eq) else "riskoff", 0.3, "指紋不明顯", None)]
    tagged = tag_news(news)
    out = {}
    for key, score, why, ev_name in cand:
        zh, tag = CAUSE[key]
        if key == "event":
            zh = f"{ev_name}"
        hits = [x for x in tagged if tag and tag in x["tags"]]
        if hits:
            score += 1.0 + 0.3 * min(len(hits), 3)
        if key not in out or score > out[key]["score"]:
            out[key] = {"key": key, "zh": zh, "score": float(score), "why": why, "news": hits[:3],
                        "conf": "較可能" if score >= 2 else "可能" if score >= 1 else "待確認"}
    return sorted(out.values(), key=lambda c: -c["score"])[:3]


# ---------------------------------------------------------------------------------------------- 怎麼做
STANCE = {"watch": ("空手觀望", "#5f636c"), "trim": ("減碼避險", "#a3246f"), "add": ("分批加碼", "#2743d3"),
          "hold": ("續抱不動", "#2743d3"), "hold_up": ("續抱・不追高", "#2743d3")}

PAPER = {  # v3.50.0 因模型新增的部位上限 0% 時的說法：（標題, 名單, 核心）。只講狀態與風險，不寫照名單買賣
    "watch": ("先看不動", "名單：只供觀察；急跌的前 30 分鐘波動最大。", "核心 ETF：不因一則快訊改變。"),
    "trim": ("風險升高", "已經持有的人：先檢查跌破警戒價、急跌風險高的部位。", "核心 ETF：不加碼、不用融資。"),
    "add": ("急跌後收復", "名單：只供觀察。", "核心 ETF：照原本的計畫，不因一則快訊一次用完現金。"),
    "hold": ("沒有異常", "名單：只供觀察。", "核心 ETF：照原本的計畫。"),
    "hold_up": ("急漲", "名單：只供觀察；急漲時追價成本最高。", "核心 ETF：不追高（v3.16 已回測：預估開高 ≥1% 的日子，大型股盤中多半回落）。")}


PRIORITY = ("NQF", "ESF", "TWII", "YMF", "SOXX", "NVDA", "TSM")


def main_alert(al: list[dict]) -> dict | None:
    """最重要的一則：股票類（指數、個股）優先；同等級時大盤（那指期、標普期、加權）優先於半導體與個股。"""
    eq = [a for a in al if a["kind"] in ("index", "stock")]
    pool = eq or al
    if not pool:
        return None
    top = max(a["level"] for a in pool)
    best = [a for a in pool if a["level"] == top]
    return sorted(best, key=lambda a: PRIORITY.index(a["key"]) if a["key"] in PRIORITY else 99)[0]


def stance(al: list[dict], ctx: dict | None = None) -> dict:
    """ctx：phase（盤中／盤前試撮／盤前／盤後／休市）、regime（normal／correction／crash）、tone（green／amber／red）、
    m4（盤前日報「預估開低 ≤−1%」的歷史統計 {n, oc300}）、groups（台股連動最高的族群）、next_open。"""
    ctx = ctx or {}
    a = main_alert(al)
    reg, tone, ph = ctx.get("regime", "normal"), ctx.get("tone", "amber"), ctx.get("phase", "盤中")
    weak = reg in ("correction", "crash") or tone == "red"
    tw_open = ph in ("盤中", "盤前試撮")
    if not a and ctx.get("paper"):                                       # v3.50.0 模型還沒過檢查點：不寫照名單買賣
        return {"code": "hold", "zh": PAPER["hold"][0], "color": STANCE["hold"][1], "level": 0, "why": "目前沒有指標超過門檻。", "short": PAPER["hold"][1], "long": PAPER["hold"][2], "next": []}
    if not a:
        return {"code": "hold", "zh": STANCE["hold"][0], "color": STANCE["hold"][1], "level": 0,
                "why": "目前沒有指標超過門檻：照原本的名單與計畫執行。", "short": "短線：照名單與價位尺。", "long": "中長線：續抱。", "next": []}
    lv, dn, rec = a["level"], a["move"] < 0, a.get("rec", 0.0)
    if dn and lv >= 3 and weak:
        code = "trim"
    elif dn and lv >= 2 and rec >= 0.5 and not weak:
        code = "add"
    elif dn and lv >= 2:
        code = "watch"
    elif not dn and lv >= 2:
        code = "hold_up"
    else:
        code = "hold"
    m = fmt_move(a)
    why = {"trim": f"{a['zh']} {int(a['window'])} 分鐘 {m}（{LEVEL_ZH[lv]}），而且台股正處於{'急跌' if reg == 'crash' else '修正' if reg == 'correction' else '弱勢'}市況。",
           "add": f"{a['zh']} 急跌 {m} 後已收復 {rec:.0%}，市況正常：止穩後分批，不一次用完現金。",
           "watch": f"{a['zh']} {int(a['window'])} 分鐘 {m}（{LEVEL_ZH[lv]}），還沒止穩（只收復 {rec:.0%}）：急跌的前 30 分鐘不搶反彈、也不恐慌賣出。",
           "hold_up": f"{a['zh']} {int(a['window'])} 分鐘 {m}（{LEVEL_ZH[lv]}）：急漲時追價成本最高，續抱、不追。",
           "hold": f"{a['zh']} {m}，波動還在正常範圍。"}[code]
    short = {"trim": "短線：部位減碼一至兩成，先減跌破警戒價、急跌風險高的名單股。",
             "add": "短線：只買名單中回到買進區的股票，分 2～3 批、每批間隔至少 30 分鐘。",
             "watch": "短線：暫停新買；10 分鐘內不再破低、收復一半跌幅再說。",
             "hold_up": "短線：已達賣出條件的部位可趁急漲調節；不追高買進。",
             "hold": "短線：照名單與價位尺。"}[code]
    long_ = {"trim": "中長線：不加碼、不用融資；現金照分批計畫（每 20 個交易日或反轉訊號才動用一份）。",
             "add": "中長線：照名單比重補足，優先 0050 等大盤型 ETF。",
             "watch": "中長線：名單續抱，不因一則快訊換股（回測：機械式停損會拖累報酬）。",
             "hold_up": "中長線：續抱；開高不追（v3.16 已回測：預估開高 ≥1% 的日子，大型股盤中多半回落）。",
             "hold": "中長線：續抱。"}[code]
    zh = STANCE[code][0]
    if ctx.get("paper"):
        zh, short, long_ = PAPER[code]
        why = why.split("：")[0] + "。" if code in ("add", "hold_up") else why
    if not tw_open:
        long_ += f"台股現在沒開盤：這是給下一個交易日（{ctx.get('next_open', '下一個開盤')}）的準備。"
        m4 = ctx.get("m4") or {}
        if dn and m4.get("n") and m4.get("oc300") is not None:
            long_ += (f"歷史上（2024 年後）預估開低 ≤−1% 的 {m4['n']} 天，大型股開盤→收盤平均 {m4['oc300'] * 100:+.2f}%"
                      "：開低不殺。")
    nx = watch_points(a, al, ctx)
    return {"code": code, "zh": zh, "color": STANCE[code][1], "level": lv, "why": why, "short": short, "long": long_,
            "next": nx, "main": a}


def watch_points(a: dict, al: list[dict], ctx: dict) -> list[str]:
    """接下來 30 分鐘～隔天的觀盤重點（最多 4 點）。"""
    out = []
    sc = ctx.get("scan") or {}
    dn = a["move"] < 0
    half = a["base"] - (a["base"] - a["lo"]) / 2 if dn else a["base"] + (a["hi"] - a["base"]) / 2
    dg = DIG.get(a["key"], 2)
    out.append(f"{a['zh']}：{'收復一半跌幅（' if dn else '守住一半漲幅（'}{half:,.{dg}f}）{'＝止穩訊號' if dn else '＝漲勢延續'}；"
               f"{'再破 10 分鐘低點 ' + format(a['lo'], f',.{dg}f') + ' ＝跌勢延續' if dn else '跌回起漲點 ' + format(a['base'], f',.{dg}f') + ' ＝假突破'}")
    v = sc.get("VIX")
    if v and np.isfinite(v["last"]) and (v["last"] >= 18 or v["level"] >= 1):
        out.append(f"VIX {v['last']:.1f}：回到 20 以下＝情緒降溫；衝上 30＝恐慌，台股隔天開低機率高")
    y = sc.get("TNX")
    if y and y["level"] >= 1:
        out.append(f"美 10 年債殖利率 {y['last']:.2f}%（{fmt_move(y)}）：持續上升對科技股、高本益比股壓力最大")
    nx = EV.next_event(ctx.get("now") or pd.Timestamp.now(tz=TZ))
    if nx and nx["t"] - EV._tz(ctx.get("now") or pd.Timestamp.now(tz=TZ)) <= pd.Timedelta(days=3):
        out.append(f"下一個重大事件：{EV.when_text(nx['t'], ctx.get('now'))} {nx['name']}")
    if ctx.get("groups") and a["key"] in EQ + SEMI:
        out.append("台股和美股連動最高的族群：" + "、".join(ctx["groups"][:4]))
    if ctx.get("phase") not in ("盤中", "盤前試撮"):
        out.append("台指期夜盤（15:00～05:00）與明早 05:43 開盤報")
    return out[:4]


# ---------------------------------------------------------------------------------------------- 快訊紀錄
class AlertLog:
    """當天的快訊紀錄（全站共用）：同一指標同方向，等級升高或間隔 30 分鐘以上才再記一筆。"""

    def __init__(self):
        self.rows: list[dict] = []

    def add(self, al: list[dict], now=None, extra: dict | None = None) -> list[dict]:
        now = EV._tz(now or pd.Timestamp.now(tz=TZ))
        new = []
        for a in al:
            d = "up" if a["move"] > 0 else "down"
            last = next((r for r in reversed(self.rows) if r["key"] == a["key"] and r["dir"] == d), None)
            if last and a["level"] <= last["level"] and now - pd.Timestamp(last["time"]) < pd.Timedelta(minutes=30):
                continue
            row = {"time": now.isoformat(), "key": a["key"], "zh": a["zh"], "kind": a["kind"], "dir": d, "level": a["level"],
                   "move": a["move"], "window": a["window"], "last": a["last"], **(extra or {})}
            self.rows.append(row)
            new.append(row)
        self.rows = [r for r in self.rows if now - pd.Timestamp(r["time"]) <= pd.Timedelta(hours=36)][-200:]
        return new

    def recent(self, now=None, hours: float = 24) -> list[dict]:
        now = EV._tz(now or pd.Timestamp.now(tz=TZ))
        return [r for r in self.rows if now - pd.Timestamp(r["time"]) <= pd.Timedelta(hours=hours)][::-1]


def headline(al: list[dict], cs: list[dict]) -> str:
    """一行快訊標題：'那指期 10 分鐘 −1.8%（重大）｜可能：美國 CPI 剛公布'。"""
    a = main_alert(al)
    if not a:
        return ""
    t = f"{a['zh']} {int(a['window'])} 分鐘 {fmt_move(a)}（{LEVEL_ZH[a['level']]}）"
    others = [x for x in al if x is not a][:2]
    if others:
        t += "、" + "、".join(f"{x['zh']} {fmt_move(x)}" for x in others)
    if cs:
        t += f"｜{cs[0]['conf']}：{cs[0]['zh']}"
    return t


def fetch_news(since=None, hours: int = 3, n: int = 12) -> list[dict]:
    """快訊用：最近幾小時的新聞標題（Google 新聞 RSS，多個關鍵字合併去重），只留 since 之後的。"""
    from .news import google_news
    seen, out = set(), []
    with ThreadPoolExecutor(max_workers=5) as ex:
        res = list(ex.map(lambda q: google_news(q, n=8, hours=hours, timeout=4), NEWS_Q))
    try:                                              # v3.35 健康紀錄（全部關鍵字都沒有結果＝可能抓不到）
        from . import netsafe as NS
        NS.record("news", any(res), 0, "" if any(res) else "沒有取得任何新聞（可能是 RSS 沒有回應）")
    except Exception:  # noqa: BLE001
        pass
    for items in res:
        for x in items:
            k = re.sub(r"\W", "", x["title"])[:30]
            if k in seen:
                continue
            seen.add(k)
            if since is not None and x.get("time") is not None and x["time"] < EV._tz(since):
                continue
            out.append(x)
    out.sort(key=lambda x: x.get("time") or pd.Timestamp("1970-01-01", tz=TZ), reverse=True)
    return tag_news(out[:n])
