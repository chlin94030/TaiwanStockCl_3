"""v3.36 驗證報告下載（給模型修正參考）：一個 ZIP＝HTML 報告＋Excel（每張表一個工作表）＋JSON 摘要＋說明。

內容（全部來自 App 已經算好的結果，不另外跑新的回測）：
 0. 摘要與燈號（vstatus）、自動產生的「模型修正參考」清單（diagnostics，規則寫在下面）
 1. 每日研究與資料檢查（audit.data_checks）
 2. 前瞻紀錄：各期間摘要＋每一份名單明細（forward.entry_returns）
 3. 模型 vs 0050 各期間報酬與回撤、組合候選（checkup）、滾動半年超額
 4. 因子健康：每個期間的權重與 IC（全期／開發期／盲測期／近一年），標出「權重方向和近一年 IC 相反」
 5. 影子模型（觀察名單）前瞻追蹤（watch.evaluate）
 6. 每個期間的回測摘要與驗收閘門
 7. 隨機進場稽核摘要（audit.summary）、跌深反彈規則檢驗（qrebound）
修正原則（寫在報告裡）：報告只提供線索；任何改動都要先寫預先宣告的規則、用沒用過的期間檢驗、影子模型前瞻滿 120 個交易日，才進主模型。
"""
from __future__ import annotations

import html
import io
import json
import math
import zipfile

import numpy as np
import pandas as pd

HZ = {"short": "短線", "mid": "中線", "long": "長線"}
LEVEL = {"high": "優先處理", "mid": "留意", "info": "參考"}
CSS = """body{font-family:-apple-system,"Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif;max-width:1040px;margin:0 auto;padding:18px;color:#1f2937;line-height:1.6}
h1{font-size:1.5rem;margin:.2rem 0}h2{font-size:1.15rem;border-bottom:2px solid #2563eb;padding-bottom:4px;margin-top:2rem}h3{font-size:1rem;margin-top:1.2rem}
.mut{color:#6b7280;font-size:.88rem}table{border-collapse:collapse;width:100%;font-size:.8rem;margin:.5rem 0;display:block;overflow-x:auto}
th,td{border:1px solid #e5e7eb;padding:4px 6px;text-align:right;white-space:nowrap}th{background:#f3f4f6}td.l,th.l{text-align:left;white-space:normal}
.card{border:1px solid #e5e7eb;border-left:5px solid var(--c,#2563eb);border-radius:8px;padding:10px 14px;margin:.6rem 0;background:#fafafa}
.pos{color:#b91c1c}.neg{color:#15803d}.tag{display:inline-block;padding:0 8px;border-radius:10px;font-size:.75rem;color:#fff}
.banner{background:#fef3c7;color:#92400e;border:1px solid #f59e0b;border-radius:8px;padding:10px;margin:10px 0;font-weight:600}
@media print{h2{page-break-before:auto}table{display:table}}"""


# ------------------------------------------------------------------------------------------ 小工具
def _f(x):
    try:
        x = float(x)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def pct(x, d=1) -> str:
    x = _f(x)
    return "–" if x is None else f"{x * 100:+.{d}f}%"


def num(x, d=2) -> str:
    x = _f(x)
    return "–" if x is None else f"{x:.{d}f}"


def esc(x) -> str:
    return html.escape(str("" if x is None else x))


def _cls(x) -> str:
    x = _f(x)
    return "" if x is None else ("pos" if x > 0 else "neg" if x < 0 else "")


def table_html(headers, rows, left=(0,)) -> str:
    th = "".join(f"<th class='{'l' if i in left else ''}'>{esc(h)}</th>" for i, h in enumerate(headers))
    body = []
    for r in rows:
        tds = []
        for i, c in enumerate(r):
            if isinstance(c, tuple):                       # (文字, 數值) → 依正負上色
                tds.append(f"<td class='{'l ' if i in left else ''}{_cls(c[1])}'>{esc(c[0])}</td>")
            else:
                tds.append(f"<td class='{'l' if i in left else ''}'>{esc(c)}</td>")
        body.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><tr>{th}</tr>{''.join(body)}</table>"


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (pd.Timestamp, np.datetime64)):
        return str(pd.Timestamp(o).date())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return _f(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


# ------------------------------------------------------------------------------------------ 因子健康
def factor_health(ft: pd.DataFrame, ic_1y: np.ndarray | None = None, t_1y: np.ndarray | None = None) -> pd.DataFrame:
    """factor_table（research.factor_table）＋近一年 IC → 加上旗標：
    reverse＝有權重、而且近一年 IC 和權重方向相反；fading＝有權重、全期 IC 同向但盲測期 IC 已經反向；
    unused_strong＝沒有權重、但近一年 |t| ≥ 2（可能值得研究）。"""
    if ft is None or not len(ft):
        return pd.DataFrame()
    df = ft.copy()
    if ic_1y is not None:
        df["ic_1y"] = ic_1y
        df["t_1y"] = t_1y if t_1y is not None else np.nan
    else:
        df["ic_1y"], df["t_1y"] = np.nan, np.nan
    w = df["weight"].astype(float)
    sign = np.sign(w)
    df["reverse"] = (w != 0) & np.isfinite(df["ic_1y"]) & (np.sign(df["ic_1y"]) == -sign) & (df["ic_1y"].abs() >= 0.005)
    df["fading"] = (w != 0) & (np.sign(df["ic_all"]) == sign) & np.isfinite(df["ic_holdout"]) & (np.sign(df["ic_holdout"]) == -sign)
    df["unused_strong"] = (w == 0) & (df["t_1y"].abs() >= 2.0)
    return df.sort_values("weight", key=lambda s: -s.abs())


def recent_ic(ic: np.ndarray, n_rows: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """最近 n_rows 個換股日（約一年）的 IC 平均與 t 值（忽略尚未到期的 NaN）。"""
    if ic is None or not len(ic):
        return None, None
    X = np.asarray(ic, float)
    ok = np.where(np.isfinite(X).any(axis=1))[0]
    rows = ok[-n_rows:]
    if not len(rows):
        return None, None
    with np.errstate(invalid="ignore", divide="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = np.nanmean(X[rows], 0)
            sd = np.nanstd(X[rows], 0, ddof=1)
            n = np.isfinite(X[rows]).sum(0)
            t = m / np.where(sd > 0, sd, np.nan) * np.sqrt(np.maximum(n, 1) / 4)        # 換股日重疊（20 日持有、5 日一次）→ 有效樣本約 1/4
    return m, t


# ------------------------------------------------------------------------------------------ 修正參考
def diagnostics(inp: dict) -> list[dict]:
    """依固定規則把報告裡的訊號整理成「模型修正參考」：[{level, area, finding, action}]。只給線索，不自動改模型。"""
    out = []
    vs = inp.get("vstatus") or {}
    res = vs.get("research") or {}
    if res.get("state") in ("late", "stopped"):
        out.append({"level": "high" if res.get("state") == "stopped" else "mid", "area": "資料管線",
                    "finding": f"每日研究資料停在 {res.get('last')}（落後 {res.get('behind')} 個交易日）",
                    "action": "先修資料：看系統狀態頁與 GitHub Actions 的錯誤訊息；資料沒有更新時，所有驗證數字都會停住，不要據此修改模型。"})
    for c in inp.get("checks") or []:
        if c.get("status") == "fail":
            out.append({"level": "high", "area": "資料檢查", "finding": f"沒通過「{c.get('item')}」：{c.get('detail')}", "action": "資料有問題時先修資料，再看績效。"})
    fs = inp.get("fwd_summary")
    if fs is not None and len(fs):
        for h, r in fs.iterrows():
            ex, n, mat = _f(r.get("平均超額")), int(r.get("筆數", 0) or 0), int(r.get("已到期", 0) or 0)
            if ex is not None and mat >= 12 and ex < 0:
                out.append({"level": "mid", "area": f"前瞻紀錄（{HZ.get(h, h)}）",
                            "finding": f"已到期 {mat} 份名單，平均超額 {pct(ex)}、勝過 0050 {num(r.get('勝過0050比例'), 2)}",
                            "action": "先分解落後來源：看「各期間報酬」裡 0050 去台積電的比較（是沒重壓台積電，還是選股本身變差），再看因子健康表。"})
    wins = inp.get("wins") or {}
    m1y, b1y = _f(((wins.get("中線模型") or {}).get("1y") or {}).get("ret")), _f(((wins.get("0050") or {}).get("1y") or {}).get("ret"))
    if m1y is not None and b1y is not None and m1y < b1y - 0.05:
        ex = _f(((wins.get("0050 去掉台積電（前 50 大市值加權近似）") or {}).get("1y") or {}).get("ret"))
        why = (f"；同期 0050 去台積電 {pct(ex)}" + ("→ 主要是台積電大漲造成，不一定是選股失靈" if ex is not None and m1y >= ex else "→ 連去掉台積電都輸，選股本身變弱")) if ex is not None else ""
        out.append({"level": "mid", "area": "近一年表現", "finding": f"中線模型近一年 {pct(m1y)}，0050 {pct(b1y)}{why}",
                    "action": "組合層面可依預先寫好的規則改用推薦組合（見組合候選表）；因子層面看下面標出的反向因子。"})
    roll = inp.get("roll")
    if roll is not None and len(roll) >= 60:
        last = roll.dropna().iloc[-60:]
        if len(last) and (last < 0).mean() > 0.8:
            out.append({"level": "mid", "area": "滾動半年超額", "finding": f"最近 60 個交易日有 {(last < 0).mean():.0%} 的時間落後 0050（目前 {pct(last.iloc[-1])}）",
                        "action": "持續落後時，先確認是不是市場風格（大型權值股獨強）造成；風格因素可以用組合比重處理，不一定要改因子。"})
    for h, df in (inp.get("factors") or {}).items():
        if df is None or not len(df):
            continue
        rev = df[df["reverse"]]
        if len(rev):
            out.append({"level": "mid" if len(rev) >= 2 else "info", "area": f"因子（{HZ.get(h, h)}）",
                        "finding": "權重方向和近一年 IC 相反：" + "、".join(f"{r['中文']}（權重 {r['weight']:+.0%}，近一年 IC {r['ic_1y']:+.3f}）" for _, r in rev.head(6).iterrows()),
                        "action": "列入觀察，不要立刻改權重：一年內 IC 反向很常見；連續兩次季度檢查都反向，再寫預先宣告的規則做影子模型。"})
        fad = df[df["fading"]]
        if len(fad):
            out.append({"level": "info", "area": f"因子（{HZ.get(h, h)}）", "finding": "全期有效、但盲測期已經反向：" + "、".join(str(x) for x in fad["中文"].head(6)),
                        "action": "可能是失效或擁擠；候選做法是降權而不是移除，一樣要先用影子模型前瞻驗證。"})
        us = df[df["unused_strong"]]
        if len(us):
            out.append({"level": "info", "area": f"因子（{HZ.get(h, h)}）", "finding": "沒有權重、但近一年很強（|t|≥2）：" + "、".join(str(x) for x in us["中文"].head(6)),
                        "action": "新增因子必須另做預先宣告的研究（v1.9 的做法），近一年強不代表長期有效。"})
    for r in ((inp.get("watch") or {}).get("rows") or []):
        if r.get("status") in ("lead", "pass", "promote"):
            out.append({"level": "info", "area": "影子模型", "finding": f"{r.get('key')} {r.get('name')}（{HZ.get(r.get('h'), r.get('h'))}）：{r.get('status_zh')}，前瞻 {r.get('days')} 個交易日",
                        "action": "滿 120 個交易日並通過預先寫好的門檻才考慮進主模型。"})
    pick = inp.get("pick") or {}
    if pick.get("key") and pick.get("passed") is False:
        out.append({"level": "info", "area": "組合", "finding": f"沒有組合同時通過三個門檻，推薦組合用預設 {pick.get('key')}",
                    "action": "這是組合層面的保守做法；等更多前瞻資料再看是否有組合通過。"})
    if not out:
        out.append({"level": "info", "area": "整體", "finding": "沒有需要處理的警訊", "action": "維持目前模型，持續累積前瞻紀錄。"})
    order = {"high": 0, "mid": 1, "info": 2}
    return sorted(out, key=lambda x: order[x["level"]])


# ------------------------------------------------------------------------------------------ 組裝
def build(inp: dict) -> bytes:
    """inp 見 app.validation_report_inputs()；回傳 ZIP 位元組。"""
    dx = diagnostics(inp)
    sheets = sheets_of(inp, dx)
    report = html_of(inp, dx)
    summary = json_of(inp, dx)
    xbuf = io.BytesIO()
    with pd.ExcelWriter(xbuf, engine="openpyxl") as xw:
        for name, df in sheets.items():
            (df if len(df) else pd.DataFrame({"說明": ["（沒有資料）"]})).to_excel(xw, sheet_name=name[:31], index=False)
    zb = io.BytesIO()
    stamp = str(inp.get("data_last", ""))
    with zipfile.ZipFile(zb, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("README_先看這裡.txt", readme(inp))
        z.writestr("validation_report.html", report)
        z.writestr("validation_report.xlsx", xbuf.getvalue())
        z.writestr("validation_summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
        for name, df in sheets.items():
            if len(df):
                z.writestr(f"csv/{name}.csv", df.to_csv(index=False).encode("utf-8-sig"))
        z.writestr("data_asof.txt", stamp)
    return zb.getvalue()


def readme(inp: dict) -> str:
    return f"""KOSTO 驗證報告（版本 {inp.get('version', '')}；研究資料到 {inp.get('data_last', '')}；產生於 {inp.get('built_at', '')}）
{'⚠️ 這是示範模式（合成資料）的報告，數字沒有投資意義。' if inp.get('synthetic') else ''}

檔案：
* validation_report.html：給人看的完整報告（用瀏覽器打開，可列印成 PDF）。
* validation_report.xlsx：每一張表一個工作表（摘要、修正參考、前瞻摘要、前瞻明細、各期間報酬、組合候選、滾動超額、因子健康、影子模型、回測摘要、資料檢查、稽核摘要、反彈檢驗）。
* validation_summary.json：機器可讀的摘要；想請 AI 協助看模型怎麼修正時，可以直接附上這個檔案。
* csv/：同 Excel 的每一張表。

怎麼用來修正模型（原則）：
1. 先看「修正參考」：優先處理（資料管線、資料檢查）→ 留意 → 參考。資料沒更新時，所有驗證數字都會停住，先修資料。
2. 落後時先分解原因：是市場風格（例如台積電獨強）還是選股本身變差？前者用組合比重處理，後者才看因子。
3. 因子表標出「權重方向與近一年 IC 相反」「盲測期已反向」「沒權重但近一年很強」——都只是線索，一年內反向很常見。
4. 任何改動都要：先寫預先宣告的規則（docs/vX.YY_protocol.md）→ 用沒用過的期間檢驗 → 影子模型前瞻滿 120 個交易日 → 通過門檻才進主模型。
5. 不要因為短期落後就改權重；做過的試驗越多，越容易選到只是運氣好的設定（多重檢定）。
"""


def sheets_of(inp: dict, dx: list[dict]) -> dict:
    vs = inp.get("vstatus") or {}
    S = {"摘要": pd.DataFrame({"項目": ["燈號", "標題"] + [f"說明{i + 1}" for i in range(len(vs.get("lines") or []))],
                              "內容": [vs.get("lamp", ""), vs.get("title", "")] + list(vs.get("lines") or [])}),
         "修正參考": pd.DataFrame([{"等級": LEVEL[d["level"]], "面向": d["area"], "發現": d["finding"], "建議做法": d["action"]} for d in dx])}
    fs = inp.get("fwd_summary")
    S["前瞻摘要"] = fs.reset_index().rename(columns={"h": "期間", "index": "期間"}) if fs is not None and len(fs) else pd.DataFrame()
    fe = inp.get("fwd_entries")
    if fe is not None and len(fe):
        fe = fe.copy()
        if "picks" in fe:
            fe["picks"] = fe["picks"].apply(lambda x: " ".join(map(str, x)) if isinstance(x, (list, tuple)) else x)
        fe["excess"] = fe["ret"] - fe["bench"]
        S["前瞻明細"] = fe
    else:
        S["前瞻明細"] = pd.DataFrame()
    rows = []
    for nm, w in (inp.get("wins") or {}).items():
        r = {"組合": nm}
        for k, v in (w or {}).items():
            r[f"{k}_報酬"], r[f"{k}_回撤"] = _f(v.get("ret")), _f(v.get("mdd"))
        rows.append(r)
    S["各期間報酬"] = pd.DataFrame(rows)
    ev = inp.get("ev")
    S["組合候選"] = ev.copy() if ev is not None and len(ev) else pd.DataFrame()
    roll = inp.get("roll")
    S["滾動超額"] = roll.rename("滾動半年超額").reset_index().rename(columns={"index": "日期"}) if roll is not None and len(roll) else pd.DataFrame()
    fac = []
    for h, df in (inp.get("factors") or {}).items():
        if df is not None and len(df):
            d = df.copy()
            d.insert(0, "期間", HZ.get(h, h))
            fac.append(d)
    S["因子健康"] = pd.concat(fac, ignore_index=True) if fac else pd.DataFrame()
    S["影子模型"] = pd.DataFrame((inp.get("watch") or {}).get("rows") or [])
    S["回測摘要"] = pd.DataFrame([{"期間": HZ.get(h, h), **v} for h, v in (inp.get("horizons") or {}).items()])
    S["資料檢查"] = pd.DataFrame(inp.get("checks") or [])
    S["稽核摘要"] = pd.DataFrame([{"名稱": k, **v} for k, v in (inp.get("audit") or {}).items()])
    rb = inp.get("rebound") or {}
    S["反彈檢驗"] = pd.DataFrame([{"條件": k, "期間": hz, **v} for k, d in rb.items() if isinstance(d, dict) for hz, v in d.items() if isinstance(v, dict)])
    return S


def html_of(inp: dict, dx: list[dict]) -> str:
    vs = inp.get("vstatus") or {}
    col = {"green": "#16a34a", "amber": "#d97706", "red": "#dc2626"}.get(vs.get("lamp"), "#6b7280")
    p = [f"<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>KOSTO 驗證報告 {esc(inp.get('data_last'))}</title><style>{CSS}</style></head><body>",
         f"<h1>KOSTO 驗證報告</h1><div class='mut'>版本 {esc(inp.get('version'))}｜研究資料到 {esc(inp.get('data_last'))}｜產生於 {esc(inp.get('built_at'))}</div>"]
    if inp.get("synthetic"):
        p.append("<div class='banner'>示範模式（合成資料）：數字只用來展示報告格式，沒有投資意義。</div>")
    p.append(f"<div class='card' style='--c:{col}'><b>{esc(vs.get('title', ''))}</b><ul>" + "".join(f"<li>{esc(x)}</li>" for x in vs.get("lines") or []) + "</ul></div>")
    p.append("<h2>0. 模型修正參考（依固定規則自動整理，只給線索）</h2>")
    tagc = {"high": "#dc2626", "mid": "#d97706", "info": "#2563eb"}
    p.append("".join(f"<div class='card' style='--c:{tagc[d['level']]}'><span class='tag' style='background:{tagc[d['level']]}'>{LEVEL[d['level']]}</span> "
                     f"<b>{esc(d['area'])}</b>：{esc(d['finding'])}<div class='mut'>建議做法：{esc(d['action'])}</div></div>" for d in dx))
    p.append("<div class='mut'>原則：任何改動都要先寫預先宣告的規則、用沒用過的期間檢驗、影子模型前瞻滿 120 個交易日，通過門檻才進主模型。</div>")
    checks = inp.get("checks") or []
    p.append("<h2>1. 每日研究與資料檢查</h2>")
    if checks:
        p.append(table_html(["項目", "狀態", "說明"], [[c.get("item"), {"ok": "通過", "warn": "注意", "fail": "失敗"}.get(c.get("status"), c.get("status")), c.get("detail")] for c in checks], left=(0, 2)))
    p.append("<h2>2. 前瞻紀錄（上線後真的公布過的名單，隔日開盤買進，不經回測挑選）</h2>")
    fs = inp.get("fwd_summary")
    if fs is not None and len(fs):
        p.append(table_html(["期間", "名單數", "已到期", "平均報酬", "0050 同期", "平均超額", "勝過 0050"],
                            [[HZ.get(h, h), int(r["筆數"]), int(r["已到期"]), (pct(r["平均報酬"], 2), r["平均報酬"]), pct(r["0050同期"], 2),
                              (pct(r["平均超額"], 2), r["平均超額"]), f"{_f(r['勝過0050比例']) or 0:.0%}"] for h, r in fs.iterrows()]))
        fe = inp.get("fwd_entries")
        if fe is not None and len(fe):
            last = fe.sort_values("date").tail(30)
            p.append("<h3>最近 30 份名單</h3>" + table_html(["日期", "期間", "到期", "報酬", "0050", "超額"],
                     [[str(r.get("date"))[:10], HZ.get(r.get("h"), r.get("h")), "是" if r.get("matured") else "否", (pct(r.get("ret"), 2), r.get("ret")),
                       pct(r.get("bench"), 2), (pct((_f(r.get("ret")) or 0) - (_f(r.get("bench")) or 0), 2), (_f(r.get("ret")) or 0) - (_f(r.get("bench")) or 0))]
                      for _, r in last.iterrows()]))
    else:
        p.append("<div class='mut'>前瞻紀錄剛開始累積。</div>")
    p.append("<h2>3. 模型 vs 0050 各期間（報酬／期間內最大回撤）</h2>")
    wins = inp.get("wins") or {}
    keys = [("1m", "近 1 月"), ("3m", "近 3 月"), ("6m", "近半年"), ("ytd", "今年"), ("1y", "近 1 年"), ("2y", "近 2 年"), ("3y", "近 3 年"), ("all", "全期")]
    if wins:
        p.append(table_html(["組合"] + [z for _, z in keys],
                            [[nm] + [((pct((w.get(k) or {}).get("ret")) + f"／{pct((w.get(k) or {}).get('mdd'), 0)}"), (w.get(k) or {}).get("ret")) if k in w else "–" for k, _ in keys]
                             for nm, w in wins.items()]))
    ev = inp.get("ev")
    if ev is not None and len(ev):
        pk = (inp.get("pick") or {}).get("key")
        p.append("<h3>組合候選（同一起點、每月再平衡；過關＝年化不輸 0050、回撤不深超過 2 個百分點、近一年不落後超過 3 個百分點）</h3>")
        p.append(table_html(["組合", "年化", "最大回撤", "Sharpe", "Calmar", "近一年", "過關"],
                            [[("⭐ " if r["key"] == pk else "") + f"{r['key']} {r['zh']}", (pct(r["cagr"]), r["cagr"]), pct(r["mdd"]), num(r["sharpe"]), num(r["calmar"]),
                              (pct(r["r1y"]), r["r1y"]), "○" if r["pass"] else "×"] for _, r in ev.iterrows()]))
    roll = inp.get("roll")
    if roll is not None and len(roll):
        rr = roll.dropna()
        p.append(f"<div class='mut'>滾動半年超額：目前 {pct(rr.iloc[-1])}；全期有 {(rr > 0).mean():.0%} 的時間領先；最近 60 個交易日 {(rr.iloc[-60:] > 0).mean():.0%} 領先。</div>")
    p.append("<h2>4. 因子健康（權重與 IC；⚠️＝權重方向和近一年 IC 相反、⤵＝盲測期已反向、＋＝沒權重但近一年很強）</h2>")
    for h, df in (inp.get("factors") or {}).items():
        if df is None or not len(df):
            continue
        d = df[(df["weight"] != 0) | df["unused_strong"]].head(30)
        p.append(f"<h3>{HZ.get(h, h)}</h3>" + table_html(["因子", "權重", "IC 全期", "IC 開發期", "IC 盲測期", "IC 近一年", "t 近一年", "旗標"],
                 [[r["中文"], pct(r["weight"], 0), num(r["ic_all"], 3), num(r["ic_dev"], 3), num(r["ic_holdout"], 3), (num(r["ic_1y"], 3), r["ic_1y"]), num(r["t_1y"], 1),
                   ("⚠️" if r["reverse"] else "") + ("⤵" if r["fading"] else "") + ("＋" if r["unused_strong"] else "")] for _, r in d.iterrows()]))
    w = inp.get("watch") or {}
    p.append(f"<h2>5. 影子模型（觀察名單）前瞻追蹤（{esc(w.get('since', ''))} 起，滿 {esc(w.get('need', 120))} 個交易日判定）</h2>")
    if w.get("rows"):
        p.append(table_html(["候選", "期間", "前瞻天數", "候選報酬", "現行模型", "差", "回撤差", "狀態"],
                            [[f"{r.get('key')} {r.get('name')}", HZ.get(r.get("h"), r.get("h")), r.get("days"), pct(r.get("ret_var")), pct(r.get("ret_base")),
                              (pct(r.get("d_ret")), r.get("d_ret")), pct(r.get("d_mdd")), r.get("status_zh")] for r in w["rows"]], left=(0, 7)))
    else:
        p.append("<div class='mut'>（下次每日研究後提供）</div>")
    hz = inp.get("horizons") or {}
    if hz:
        p.append("<h2>6. 每個期間的回測摘要（每日研究用全部資料重算）</h2>")
        p.append(table_html(["期間", "母池", "模型", "樣本外年化", "盲測年化", "樣本外回撤", "驗收閘門", "模型監控"],
                            [[HZ.get(h, h), v.get("pool"), v.get("variant"), pct(v.get("oos_cagr")), pct(v.get("hold_cagr")), pct(v.get("oos_mdd")), v.get("gates"), v.get("monitor")]
                             for h, v in hz.items()], left=(0, 1, 2, 7)))
    au = inp.get("audit") or {}
    if au:
        p.append("<h2>7. 隨機進場稽核（任一天進場、持有 O 日，相對基準；BH 校正）</h2>")
        p.append(table_html(["名稱", "顯著勝出", "勝出", "落後", "格數"], [[k, v.get("sig"), v.get("pos"), v.get("neg"), v.get("cells")] for k, v in au.items()]))
    rb = inp.get("rebound") or {}
    if rb:
        p.append("<h2>8. 跌深反彈績優股規則檢驗（只顯示、不進模型）</h2>")
        vd = rb.get("verdict") or ("", "")
        p.append(f"<div class='mut'>{esc(vd[1] if isinstance(vd, (list, tuple)) and len(vd) > 1 else vd)}</div>")
    p.append("<hr><div class='mut'>僅供研究參考，非投資建議。報告內容全部來自 App 已計算的結果；改動模型前請依 README 的原則進行。</div></body></html>")
    return "".join(p)


def json_of(inp: dict, dx: list[dict]) -> dict:
    vs = inp.get("vstatus") or {}
    fs = inp.get("fwd_summary")
    fac = {}
    for h, df in (inp.get("factors") or {}).items():
        if df is not None and len(df):
            fac[h] = {"weighted": [{"factor": r["factor"], "zh": r["中文"], "weight": _f(r["weight"]), "ic_all": _f(r["ic_all"]), "ic_holdout": _f(r["ic_holdout"]),
                                    "ic_1y": _f(r["ic_1y"]), "reverse": bool(r["reverse"]), "fading": bool(r["fading"])} for _, r in df[df["weight"] != 0].iterrows()],
                      "unused_strong": [str(x) for x in df.loc[df["unused_strong"], "factor"]]}
    return _jsonable({"version": inp.get("version"), "data_last": inp.get("data_last"), "built_at": inp.get("built_at"), "synthetic": bool(inp.get("synthetic")),
                      "status": {"lamp": vs.get("lamp"), "title": vs.get("title"), "research": vs.get("research"), "forward": vs.get("forward"), "recent": vs.get("recent")},
                      "forward_summary": fs.reset_index().to_dict("records") if fs is not None and len(fs) else [],
                      "windows": inp.get("wins") or {}, "portfolio_pick": {k: v for k, v in (inp.get("pick") or {}).items() if k != "weights"},
                      "factors": fac, "shadow_models": (inp.get("watch") or {}).get("rows") or [], "horizons": inp.get("horizons") or {},
                      "diagnostics": dx, "rules": "改動模型前：預先宣告規則 → 未用過期間檢驗 → 影子模型前瞻 ≥120 個交易日 → 通過門檻"})
