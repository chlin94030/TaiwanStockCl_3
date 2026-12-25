"""v2.5 即時消息：可靠來源連結、證交所每日重大訊息（OpenAPI）、Google 新聞 RSS 標題。

只用於 App 顯示，不參與選股。所有抓取都有逾時與失敗退回（抓不到就不顯示），不影響其他頁面。
"""
from __future__ import annotations

import html
import re
import xml.etree.ElementTree as ET
from urllib.parse import quote

import pandas as pd
import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36"}
TZ = "Asia/Taipei"

# 消息來源（官方優先；媒體只當線索，重大訊息以公開資訊觀測站為準）
SOURCES = [
    ("官方", "公開資訊觀測站｜即時重大訊息", "https://mops.twse.com.tw/mops/web/t05sr01_1", "上市櫃公司依法公告（打入供應鏈、合約、專利、人事、財測）"),
    ("官方", "證交所｜基本市況報導（盤中即時）", "https://mis.twse.com.tw/stock/index?lang=zhHant", "加權指數與個股 5 秒報價"),
    ("官方", "期交所｜台指期夜盤行情", "https://mis.taifex.com.tw/futures/", "美股交易時段的台股方向（15:00～隔日 05:00）"),
    ("官方", "證交所｜處置與注意股票", "https://www.twse.com.tw/zh/announcement/punish.html", "炒作過熱、分盤交易的股票"),
    ("媒體", "鉅亨網｜台股即時新聞", "https://news.cnyes.com/news/cat/tw_stock", "台股盤中快訊"),
    ("媒體", "經濟日報｜即時", "https://money.udn.com/money/breaknews/1001/0/1", "產業與個股新聞"),
    ("媒體", "工商時報｜證券", "https://www.ctee.com.tw/stock", "法人與產業動態"),
    ("媒體", "Yahoo 股市｜台股新聞", "https://tw.stock.yahoo.com/news", "整合多家媒體"),
    ("國際", "Reuters｜Technology", "https://www.reuters.com/technology/", "美股科技、半導體重大事件"),
    ("國際", "CNBC｜Markets", "https://www.cnbc.com/markets/", "美股盤前盤中快訊"),
    ("國際", "NVIDIA Newsroom", "https://nvidianews.nvidia.com/", "輝達官方公告（人事、財報日期）"),
    ("國際", "SEC EDGAR｜NVDA 申報（8-K）", "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK=0001045810&type=8-K", "美國上市公司重大事件申報"),
]

TWSE_MATERIAL = "https://openapi.twse.com.tw/v1/opendata/t187ap04_L"      # 上市公司每日重大訊息
TPEX_MATERIAL = "https://www.tpex.org.tw/openapi/v1/mopsfe_t187ap04_O"     # 上櫃公司每日重大訊息


def _roc_date(x) -> str:
    """民國 1151112 / 115/11/12 → 2026-11-12；看不懂就原樣回傳。"""
    s = re.sub(r"\D", "", str(x or ""))
    if len(s) == 7:
        return f"{int(s[:3]) + 1911}-{s[3:5]}-{s[5:7]}"
    if len(s) == 8:
        return f"{s[:4]}-{s[4:6]}-{s[6:8]}"
    return str(x or "")


def _pick(r: dict, *names) -> str:
    """依序找欄位（中文或英文；名稱可能帶空白或只是部分相同，例如「主旨 」）。"""
    for n in names:
        if r.get(n) not in (None, ""):
            return str(r[n]).strip()
    for n in names:
        for k, v in r.items():
            if n.lower() in k.lower() and v not in (None, ""):
                return str(v).strip()
    return ""


def clock_of(x) -> str:
    """發言時間 → 'HH:MM:SS'。來源常省略前導 0：90159＝09:01:59、905＝09:05。4 位以下只有時分（秒未知，回傳 'HH:MM'）；不合理的數字回傳空字串，不硬切。"""
    s = str(x or "").strip()
    m = re.fullmatch(r"(\d{1,2}):(\d{2})(?::(\d{2}))?", s)
    if m:
        h, mi, se = m.group(1), m.group(2), m.group(3)
    else:
        d = re.sub(r"\D", "", s)
        if len(d) in (5, 6):
            d = d.zfill(6)
            h, mi, se = d[:2], d[2:4], d[4:]
        elif len(d) in (3, 4):
            d = d.zfill(4)
            h, mi, se = d[:2], d[2:], None
        else:
            return ""
    if int(h) > 23 or int(mi) > 59 or (se is not None and int(se) > 59):
        return ""
    return f"{int(h):02d}:{mi}" + (f":{se}" if se is not None else "")


def parse_material(rows: list) -> pd.DataFrame:
    """OpenAPI 重大訊息 JSON（證交所中文欄位、櫃買中心可能是英文欄位）→ date、time（時分，顯示用）、ticker、name、title、detail；
    有資料時另附 clock（含秒）與 at（台北時間 ISO；時間不明＝空字串），排序與可用時點一律用 at。"""
    out = []
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        r = {str(k).strip(): v for k, v in r.items()}
        t = _pick(r, "公司代號", "SecuritiesCompanyCode", "CompanyCode", "Code")
        if not t:
            continue
        ck = clock_of(_pick(r, "發言時間", "SpeechTime", "Time"))
        dt = _roc_date(_pick(r, "發言日期", "SpeechDate", "出表日期", "Date"))
        out.append({"date": dt, "time": ck[:5], "clock": ck, "at": f"{dt}T{ck if len(ck) == 8 else ck + ':59'}+08:00" if ck and re.fullmatch(r"\d{4}-\d\d-\d\d", dt) else "",
                    "ticker": t, "name": _pick(r, "公司名稱", "CompanyName", "CompanyAbbreviation", "Name"),
                    "title": _pick(r, "主旨", "Subject", "Title"), "detail": _pick(r, "說明", "Description", "Content")[:600]})
    base = ["date", "time", "ticker", "name", "title", "detail"]
    return pd.DataFrame(out, columns=base + ["clock", "at"]) if out else pd.DataFrame(out, columns=base)


STATE_ZH = {"ok": "兩個來源都有回應", "partial": "只有一個來源可用，另一邊無法確認", "unknown": "兩個來源都沒有可用的回應，無法確認今天有沒有公告"}
PUBLISH_HOUR = 20                                                          # 當天 20:00 以前，官方檔案停在前一個交易日是正常的


def expected_date(now=None) -> str:
    """現在應該看得到哪一天的公告檔：交易日 20:00 以後＝當天，否則＝前一個交易日。"""
    from . import sessions as SS
    n = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ)
    n = n.tz_convert(TZ).tz_localize(None) if n.tzinfo is not None else n
    d = n.date()
    if n.hour < PUBLISH_HOUR or not SS.trading("TW", d):
        d = (pd.Timestamp(d) - pd.Timedelta(days=1)).date()
        while not SS.trading("TW", d):
            d = (pd.Timestamp(d) - pd.Timedelta(days=1)).date()
    return str(d)


def material_status(timeout: float = 6, now=None) -> dict:
    """v3.49.7（RC14 第 10 頁）：分得出「確實零公告」與「來源沒有回應」。
    回傳 {state, zh, df, sources:[{name, ok, n, error, at, file_date}]}。HTTP 200 但內容不是清單也算失敗，不當成零公告。
    v3.49.8：也檢查檔案日期。伺服器快取停在前一天時照樣回 200，以前會當成「今天都沒有公告」；現在標「資料過期」，不算可用（內容仍保留在 df，標 stale＝True）。"""
    src, frames = [], []
    want = expected_date(now)
    for name, url in (("上市（證交所）", TWSE_MATERIAL), ("上櫃（櫃買中心）", TPEX_MATERIAL)):
        at = str(pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz=TZ).floor("s"))
        try:
            r = requests.get(url, headers=UA, timeout=timeout)
            r.raise_for_status()
            j = r.json()
            if not isinstance(j, list):
                raise ValueError("回應不是清單")
            f = parse_material(j)
            if j and f.empty:
                raise ValueError("有資料但欄位看不懂")
            fd = max((_roc_date(_pick({str(k).strip(): v for k, v in x.items()}, "出表日期", "ReportDate", "發言日期", "SpeechDate", "Date")) for x in j if isinstance(x, dict)), default="")
            old = bool(re.fullmatch(r"\d{4}-\d\d-\d\d", fd)) and fd < want
            frames.append(f.assign(stale=old) if len(f) else f)
            src.append({"name": name, "ok": not old, "n": len(f), "error": f"檔案停在 {fd}，應該要有 {want}" if old else "", "at": at, "file_date": fd})
        except Exception as e:  # noqa: BLE001
            src.append({"name": name, "ok": False, "n": None, "error": type(e).__name__, "at": at, "file_date": ""})
    k = sum(s["ok"] for s in src)
    state = "ok" if k == 2 else ("partial" if k else "unknown")
    got = [f for f in frames if len(f)]
    return {"state": state, "zh": STATE_ZH[state], "sources": src, "df": pd.concat(got, ignore_index=True) if got else parse_material([])}


def material_today(timeout: float = 6) -> pd.DataFrame:
    """只要表格時用；空表不代表沒有公告，要判斷請用 material_status()。"""
    return material_status(timeout)["df"]


def parse_rss(text: str, n: int = 8) -> list[dict]:
    """Google 新聞 RSS → [{title, link, source, time}]（時間換成台北）。"""
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return []
    out = []
    for it in root.iter("item"):
        title = html.unescape((it.findtext("title") or "").strip())
        src_el = it.find("source")
        src = (src_el.text or "").strip() if src_el is not None else ""
        if src and title.endswith(" - " + src):
            title = title[: -len(src) - 3]
        try:
            tm = pd.Timestamp(it.findtext("pubDate") or "")
            tm = None if pd.isna(tm) else (tm.tz_localize("UTC") if tm.tzinfo is None else tm).tz_convert(TZ)
        except Exception:  # noqa: BLE001
            tm = None
        out.append({"title": title, "link": (it.findtext("link") or "").strip(), "source": src, "time": tm})
    out.sort(key=lambda x: x["time"] or pd.Timestamp("1970-01-01", tz=TZ), reverse=True)
    return out[:n]


def google_news(query: str, n: int = 8, days: int = 3, timeout: float = 5, hours: int | None = None) -> list[dict]:
    when = f"{int(hours)}h" if hours else f"{days}d"                   # v3.33 快訊：最近幾小時
    url = (f"https://news.google.com/rss/search?q={quote(query)}+when:{when}&hl=zh-TW&gl=TW&ceid=TW:zh-Hant")
    try:
        r = requests.get(url, headers=UA, timeout=timeout)
        r.raise_for_status()
        return parse_rss(r.text, n)
    except Exception:  # noqa: BLE001
        return []
