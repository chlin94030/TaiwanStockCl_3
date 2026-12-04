"""v3.30 ETF 成分股（持股與比重）＋證交所「除權除息預告表」（下一次除息的確切日期與金額）。只做顯示。

資料來源（都是公開網頁，App 端讀取、快取半天；抓不到就顯示「暫時無法取得」，不影響其他功能）：
* 成分股：MoneyDJ 理財網「個別ETF－全部持股」（https://www.moneydj.com/ETF/X/Basic/Basic0007B.xdjhtm?etfid=0056.TW）。
  2026-12-04 實測 0056：表頭「個股名稱｜投資比例(%)｜持有股數 / 口數」、資料日期 2026/12/03、51 列（含一列臺股期貨），
  名稱欄是「南亞(1303.TW)」的格式。官方（投信）每日申購買回清單格式各家不同；富果 API 的 ETF 持股要付費方案。
* 除息預告：證交所 TWT48U（https://www.twse.com.tw/exchangeReport/TWT48U）。2026-12-04 實測欄位「除權除息日期｜股票代號｜名稱｜除權息｜…｜現金股利｜…」，
  日期「115年12月08日」，ETF 的現金股利可能是「待公告實際收益分配金額」（發行人第二階段才公告金額）。
"""
from __future__ import annotations

import os
import re
from html.parser import HTMLParser

import numpy as np
import pandas as pd

MONEYDJ = os.getenv("KOSTO_MONEYDJ_URL", "https://www.moneydj.com/ETF/X/Basic/Basic0007B.xdjhtm")        # 測試可指到本機假伺服器
TWT48U = tuple(filter(None, [os.getenv("KOSTO_TWT48U_URL")])) or ("https://www.twse.com.tw/rwd/zh/exRight/TWT48U",
                                                                "https://www.twse.com.tw/exchangeReport/TWT48U")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124 Safari/537.36",
      "Accept-Language": "zh-TW,zh;q=0.9"}
CODE_RE = re.compile(r"^(.*?)\s*[\(（]\s*([0-9A-Za-z]+)\.([A-Za-z]+)\s*[\)）]\s*$")


class _Tables(HTMLParser):
    """把 HTML 裡所有 <table> 的儲存格文字取出來：[[列: [格…]]…]。"""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.tables, self._stack, self._cell = [], [], None

    def handle_starttag(self, tag, attrs):
        if tag == "table":
            self._stack.append([])
        elif tag == "tr" and self._stack:
            self._stack[-1].append([])
        elif tag in ("td", "th") and self._stack:
            if not self._stack[-1]:
                self._stack[-1].append([])
            self._cell = []
        elif tag == "br" and self._cell is not None:
            self._cell.append(" ")

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._stack and self._cell is not None:
            self._stack[-1][-1].append(re.sub(r"\s+", " ", "".join(self._cell)).strip())
            self._cell = None
        elif tag == "table" and self._stack:
            t = self._stack.pop()
            self.tables.append([r for r in t if r])

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_tables(html: str) -> list:
    p = _Tables()
    try:
        p.feed(html or "")
        p.close()
    except Exception:  # noqa: BLE001
        pass
    return p.tables


def _num(x) -> float:
    s = re.sub(r"[,%\s]", "", str(x or ""))
    try:
        v = float(s)
    except ValueError:
        return np.nan
    return v if np.isfinite(v) else np.nan


def split_name(s: str) -> tuple[str, str, str]:
    """'南亞(1303.TW)' → ('南亞', '1303', 'TW')；'臺股期貨 202612(FITXN12.TF)' → ('臺股期貨 202612', 'FITXN12', 'TF')。"""
    m = CODE_RE.match(str(s).strip())
    if not m:
        return str(s).strip(), "", ""
    return m.group(1).strip(), m.group(2), m.group(3).upper()


def kind_of(code: str, mkt: str, name: str) -> str:
    if mkt in ("TW", "TWO") and re.fullmatch(r"\d{4,6}[A-Z]?", code or ""):
        return "股票"
    if mkt == "TF" or "期貨" in name:
        return "期貨"
    if re.search(r"現金|CASH|保證金|應收|應付|RECEIVABLE|PAYABLE", name, re.I):
        return "現金"
    return "股票" if code else "其他"


def parse_moneydj(html: str) -> dict:
    """MoneyDJ「全部持股」頁 → {"asof": 'YYYY-MM-DD'|None, "rows": DataFrame(code, name, mkt, kind, weight, shares)}。"""
    asof = None
    m = re.search(r"資料日期\s*[:：]\s*(\d{4})[/-](\d{1,2})[/-](\d{1,2})", html or "")
    if m:
        asof = f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    best = None
    for t in html_tables(html):
        hdr = None
        for k, r in enumerate(t[:3]):
            j = " ".join(r)
            if ("名稱" in j) and ("比例" in j or "權重" in j):
                hdr = k
                break
        if hdr is None:
            continue
        h = t[hdr]
        iname = next((i for i, x in enumerate(h) if "名稱" in x), 0)
        iw = next((i for i, x in enumerate(h) if "比例" in x or "權重" in x), 1)
        ish = next((i for i, x in enumerate(h) if "股數" in x or "口數" in x), None)
        rows = []
        for r in t[hdr + 1:]:
            if len(r) <= max(iname, iw):
                continue
            nm, code, mkt = split_name(r[iname])
            w = _num(r[iw])
            if not nm or not np.isfinite(w):
                continue
            rows.append({"code": code, "name": nm, "mkt": mkt, "kind": kind_of(code, mkt, nm), "weight": w,
                         "shares": _num(r[ish]) if ish is not None and ish < len(r) else np.nan})
        if rows and (best is None or len(rows) > len(best)):
            best = rows
    df = pd.DataFrame(best or [], columns=["code", "name", "mkt", "kind", "weight", "shares"])
    if len(df):
        df = df.sort_values("weight", ascending=False).reset_index(drop=True)
    return {"asof": asof, "rows": df}


def fetch_holdings(code: str, session=None, timeout: float = 12.0) -> dict:
    """抓一檔 ETF 的全部持股（先 .TW 再 .TWO）。失敗回傳 {"asof": None, "rows": 空表, "err": 原因}。"""
    import requests
    s = session or requests.Session()
    err = ""
    for suf in ("TW", "TWO"):
        try:
            r = s.get(MONEYDJ, params={"etfid": f"{code}.{suf}"}, headers=UA, timeout=timeout)
            r.raise_for_status()
            if not r.encoding or r.encoding.lower() in ("iso-8859-1", "ascii"):
                r.encoding = r.apparent_encoding or "utf-8"
            out = parse_moneydj(r.text)
            if len(out["rows"]):
                out["src"] = f"MoneyDJ 理財網（{code}.{suf}）"
                return out
            err = "頁面沒有持股表"
        except Exception as e:  # noqa: BLE001
            err = f"{type(e).__name__}: {str(e)[:80]}"
    return {"asof": None, "rows": pd.DataFrame(columns=["code", "name", "mkt", "kind", "weight", "shares"]), "err": err}


def top_slices(rows: pd.DataFrame, n: int = 10) -> tuple[list, list]:
    """圓餅圖：前 n 大＋其他（含現金、期貨）。"""
    if rows is None or not len(rows):
        return [], []
    r = rows.sort_values("weight", ascending=False)
    top = r.head(n)
    labels = [f"{a} {b}".strip() if a and k == "股票" else b for a, b, k in zip(top["code"], top["name"], top["kind"])]
    vals = top["weight"].astype(float).tolist()
    rest = max(100.0 - float(np.nansum(vals)), 0.0)
    if rest > 0.05:
        labels.append("其他")
        vals.append(rest)
    return labels, vals


def lookthrough(hold: dict, weights: dict) -> pd.DataFrame:
    """組合穿透：{ETF: 持股表} × {ETF: 組合權重} → 每一檔股票在整個組合的實際比重（%）。沒有持股資料的 ETF 列為「未知」。"""
    acc: dict = {}
    names: dict = {}
    tot = sum(weights.values()) or 1.0
    unknown = 0.0
    for etf, w in weights.items():
        w = w / tot
        rows = (hold.get(etf) or {}).get("rows")
        if rows is None or not len(rows):
            unknown += w * 100
            continue
        for code, nm, kind, x in zip(rows["code"], rows["name"], rows["kind"], rows["weight"]):
            key = code if kind == "股票" and code else nm
            acc[key] = acc.get(key, 0.0) + w * float(x)
            names[key] = (nm, code if kind == "股票" else "")
        covered = float(np.nansum(rows["weight"]))
        if covered < 99.5:
            acc["其他／現金"] = acc.get("其他／現金", 0.0) + w * (100 - covered)
            names["其他／現金"] = ("其他／現金", "")
    rows = [{"code": names[k][1], "name": names[k][0], "weight": v} for k, v in acc.items()]
    if unknown > 0:
        rows.append({"code": "", "name": "（沒有持股資料的 ETF）", "weight": unknown})
    out = pd.DataFrame(rows, columns=["code", "name", "weight"])
    return out.sort_values("weight", ascending=False).reset_index(drop=True) if len(out) else out


def overlap(a: pd.DataFrame, b: pd.DataFrame) -> float:
    """兩檔 ETF 的持股重疊度（%）：同一檔股票取兩邊比重較小的加總。"""
    if a is None or b is None or not len(a) or not len(b):
        return np.nan
    x = a[a["kind"] == "股票"].groupby("code")["weight"].sum()
    y = b[b["kind"] == "股票"].groupby("code")["weight"].sum()
    common = x.index.intersection(y.index)
    return float(np.minimum(x[common], y[common]).sum())


# ---------------------------------------------------------------------------------------------- 證交所除權除息預告表
def _roc(s) -> pd.Timestamp | None:
    m = re.findall(r"\d+", str(s or ""))
    if len(m) < 3:
        return None
    y, mo, d = int(m[0]), int(m[1]), int(m[2])
    if y < 1911:
        y += 1911
    try:
        return pd.Timestamp(y, mo, d)
    except ValueError:
        return None


def parse_twt48u(payload: dict, etf_only: bool = True) -> pd.DataFrame:
    """TWT48U（json）→ date, ticker, name, kind(息/權/權息), cash（None＝待公告）, status。"""
    tables = []
    if isinstance(payload, dict):
        if payload.get("fields") and payload.get("data") is not None:
            tables.append((payload["fields"], payload["data"]))
        for t in payload.get("tables") or []:
            if isinstance(t, dict) and t.get("fields") and t.get("data") is not None:
                tables.append((t["fields"], t["data"]))
    rows = []
    for fields, data in tables:
        f = [re.sub(r"<[^>]+>|\s", "", str(x)) for x in fields]

        def col(*keys):
            return next((i for i, x in enumerate(f) if all(k in x for k in keys)), None)
        idt, ic, inm, ik, icash = col("除權除息日期"), col("代號"), col("名稱"), col("除權息"), col("現金股利")
        if idt is None or ic is None:
            continue
        for r in data:
            code = str(r[ic]).strip()
            if etf_only and not code.startswith("00"):
                continue
            raw = str(r[icash]).strip() if icash is not None and icash < len(r) else ""
            v = _num(raw)
            rows.append({"date": _roc(r[idt]), "ticker": code, "name": str(r[inm]).strip() if inm is not None else "",
                         "kind": str(r[ik]).strip() if ik is not None else "", "cash": v if np.isfinite(v) and v > 0 else None,
                         "status": "已公告" if np.isfinite(v) and v > 0 else ("待公告" if "待公告" in raw or not raw else raw[:20])})
    df = pd.DataFrame(rows, columns=["date", "ticker", "name", "kind", "cash", "status"])
    return df.dropna(subset=["date"]).sort_values(["date", "ticker"]).reset_index(drop=True) if len(df) else df


def fetch_twt48u(session=None, timeout: float = 12.0) -> pd.DataFrame:
    import requests
    s = session or requests.Session()
    for url in TWT48U:
        try:
            r = s.get(url, params={"response": "json"}, headers=UA, timeout=timeout)
            r.raise_for_status()
            df = parse_twt48u(r.json())
            if len(df):
                return df
        except Exception:  # noqa: BLE001
            continue
    return pd.DataFrame(columns=["date", "ticker", "name", "kind", "cash", "status"])


def announced_map(df: pd.DataFrame, asof) -> dict:
    """{代號: {"date", "cash"}}：每檔今天（含）以後最近一次的預告。"""
    if df is None or not len(df):
        return {}
    asof = pd.Timestamp(asof).normalize()
    d = df[pd.to_datetime(df["date"]) >= asof].sort_values("date")
    out = {}
    for _, r in d.iterrows():
        out.setdefault(str(r["ticker"]), {"date": pd.Timestamp(r["date"]), "cash": r["cash"], "status": r["status"]})
    return out
