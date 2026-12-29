"""v3.36 驗證報告下載（給模型修正參考）：一個 ZIP＝HTML 報告＋Excel（每張表一個工作表）＋JSON 摘要＋說明。

內容（全部來自 App 已經算好的結果，不另外跑新的回測）：
 0. 摘要與燈號（vstatus）、自動產生的「模型修正參考」清單（diagnostics，規則寫在下面）
 1. 每日研究與資料檢查（audit.data_checks）
 2. 前瞻紀錄：各期間摘要＋每一份名單明細（forward.entry_returns）
 3. 模型 vs 0050 各期間報酬與回撤、組合候選（checkup）、滾動半年超額
 4. 因子健康：每個期間的權重與 IC（全期／開發期／歷史留出期／近一年），標出「權重方向和近一年 IC 相反」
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
CSS = """body{font-family:-apple-system,"Noto Sans TC","PingFang TC","Microsoft JhengHei",sans-serif;max-width:1040px;margin:0 auto;padding:18px;color:#2b3447;line-height:1.6}
h1{font-size:1.5rem;margin:.2rem 0}h2{font-size:1.15rem;border-bottom:2px solid #2552aa;padding-bottom:4px;margin-top:2rem}h3{font-size:1rem;margin-top:1.2rem}
.mut{color:#5c667a;font-size:.88rem}table{border-collapse:collapse;width:100%;font-size:.8rem;margin:.5rem 0;display:block;overflow-x:auto}
th,td{border:1px solid #dde2eb;padding:4px 6px;text-align:right;white-space:nowrap}th{background:#eef1f6}td.l,th.l{text-align:left;white-space:normal}
.card{border:1px solid #dde2eb;border:0;border-top:2px solid var(--c,#101828);padding:10px 14px;margin:.6rem 0;background:#f6f8fb}
.pos{color:#d3262f}.neg{color:#12804a}.tag{display:inline-block;padding:0 8px;border-radius:10px;font-size:.75rem;color:#fff}
.banner{background:#fbf1d9;color:#7a4f00;border:1px solid #ba7f14;padding:10px;margin:10px 0;font-weight:600}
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
def by_factor(ft: pd.DataFrame, arr, factors=None) -> np.ndarray:
    """把「依資料包因子順序」的陣列，對到 ft 每一列的因子。
    factor_table() 回傳時已經依族與權重排過序，直接把陣列貼上去會整欄錯列——3.36.1 到 3.49.9 的「近一年 IC」「一季前」就是這樣錯的（v3.50.0 更正；見 docs/v3500/real/README.md）。
    factors＝資料包的因子清單，照名字對；沒給就用 ft 保留的原始列號，對不起來就報錯，不猜。"""
    a = np.asarray(arr, float)
    if factors is not None:
        pos = {f: i for i, f in enumerate(factors)}
        return a[[pos[f] for f in ft["factor"]]]
    k = ft.index.to_numpy()
    if len(a) != len(ft) or not np.array_equal(np.sort(k), np.arange(len(ft))):
        raise ValueError("近一年 IC 的長度或列號和因子表對不起來；請傳入 factors")
    return a[k]


def factor_health(ft: pd.DataFrame, ic_1y: np.ndarray | None = None, t_1y: np.ndarray | None = None,
                  ic_prev: np.ndarray | None = None, factors=None) -> pd.DataFrame:
    """factor_table（research.factor_table）＋近一年 IC → 加上旗標：
    reverse＝有權重、而且近一年 IC 和權重方向相反；reverse2＝一季前算的近一年 IC 也反向（連續兩季，v3.36.1）；
    fading＝有權重、全期 IC 同向但歷史留出期 IC 已經反向；unused_strong＝沒有權重、但近一年 |t| ≥ 2（可能值得研究）。"""
    if ft is None or not len(ft):
        return pd.DataFrame()
    df = ft.copy()
    if ic_1y is not None:
        df["ic_1y"] = by_factor(df, ic_1y, factors)
        df["t_1y"] = by_factor(df, t_1y, factors) if t_1y is not None else np.nan
    else:
        df["ic_1y"], df["t_1y"] = np.nan, np.nan
    df["ic_prev"] = by_factor(df, ic_prev, factors) if ic_prev is not None else np.nan
    w = df["weight"].astype(float)
    sign = np.sign(w)
    rev = lambda c: (w != 0) & np.isfinite(df[c]) & (np.sign(df[c]) == -sign) & (df[c].abs() >= 0.005)   # noqa: E731
    df["reverse"] = rev("ic_1y")
    df["reverse2"] = df["reverse"] & rev("ic_prev")
    df["fading"] = (w != 0) & (np.sign(df["ic_all"]) == sign) & np.isfinite(df["ic_holdout"]) & (np.sign(df["ic_holdout"]) == -sign)
    df["unused_strong"] = (w == 0) & (df["t_1y"].abs() >= 2.0)
    return df.sort_values("weight", key=lambda s: -s.abs())


def recent_ic(ic: np.ndarray, n_rows: int = 50, lag: int = 0, overlap: float = 4) -> tuple[np.ndarray, np.ndarray]:
    """最近 n_rows 個換股日（約一年）的 IC 平均與 t 值（忽略尚未到期的 NaN）。
    lag＝往前退幾個換股日再算（13 ≈ 一季前），用來判斷「連續兩季都反向」。
    overlap＝持有天數 ÷ 換股間隔（短 1、中 4、長 12）：重疊的名單不是獨立樣本，t 值照這個倍數打折。v3.50.0 以前三個期間都用 4，長線的 t 高估 1.7 倍、短線低估一半。"""
    if ic is None or not len(ic):
        return None, None
    X = np.asarray(ic, float)
    ok = np.where(np.isfinite(X).any(axis=1))[0]
    if lag:
        ok = ok[:-lag] if len(ok) > lag else ok[:0]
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
            t = m / np.where(sd > 0, sd, np.nan) * np.sqrt(np.maximum(n, 1) / max(float(overlap), 1.0))        # 換股日重疊 → 有效樣本只有 1/overlap
    return m, t


# ------------------------------------------------------------------------------------------ 股災（v3.36.1）
def _mdd(s: pd.Series) -> float:
    s = s.dropna()
    return float((s / s.cummax() - 1).min()) if len(s) >= 2 else np.nan


def episodes(nav: pd.Series, thr: float = -0.15) -> list[dict]:
    """基準淨值從前高回落達 thr 的每一段崩跌：peak（前高日）、trough（低點日）、recover（回到前高日，None＝還沒回到）、dd。"""
    nav = pd.Series(nav).dropna()
    if len(nav) < 20:
        return []
    v, idx = nav.to_numpy(float), nav.index
    out, pk_i, tr_i, in_ep = [], 0, None, False
    for i in range(1, len(v)):
        if v[i] >= v[pk_i]:
            if in_ep:
                out.append({"peak": idx[pk_i], "trough": idx[tr_i], "recover": idx[i], "dd": float(v[tr_i] / v[pk_i] - 1)})
                in_ep = False
            pk_i, tr_i = i, None
            continue
        if tr_i is None or v[i] < v[tr_i]:
            tr_i = i
        if v[i] / v[pk_i] - 1 <= thr:
            in_ep = True
    if in_ep:
        out.append({"peak": idx[pk_i], "trough": idx[tr_i], "recover": None, "dd": float(v[tr_i] / v[pk_i] - 1)})
    return out


def crash_table(series: dict, bench_key: str = "0050", thr: float = -0.15, after: int = 60) -> pd.DataFrame:
    """每一段 0050 崩跌 × 每一個序列：高點→低點報酬、同一段期間（高點到回到前高）的最大回撤、低點後 after 個交易日報酬。
    全部用同一組日期（0050 的高點與低點），只描述歷史，不做任何最佳化。"""
    b = (series or {}).get(bench_key)
    if b is None or not len(b):
        return pd.DataFrame()
    rows = []
    for ep in episodes(b, thr):
        pk, tr, rc = ep["peak"], ep["trough"], ep["recover"]
        for name, s in series.items():
            s = pd.Series(s).dropna()
            if not len(s) or s.index[0] > pk + pd.Timedelta(days=7) or s.index[-1] < tr:
                continue
            p0, p1 = s[s.index <= pk], s[s.index <= tr]
            if not len(p0) or not len(p1):
                continue
            span = s[(s.index >= p0.index[-1]) & ((s.index <= rc) if rc is not None else True)]
            post = s[s.index >= p1.index[-1]].iloc[: after + 1]
            rows.append({"崩跌": f"{pk:%Y-%m-%d}→{tr:%Y-%m-%d}", "高點": pk, "低點": tr, "回到前高": rc, "0050 跌幅": ep["dd"], "組合": name,
                         "高點→低點": float(p1.iloc[-1] / p0.iloc[-1] - 1), "期間最大回撤": _mdd(span),
                         "低點後報酬": float(post.iloc[-1] / post.iloc[0] - 1) if len(post) >= 2 else np.nan, "低點後天數": max(len(post) - 1, 0)})
    return pd.DataFrame(rows)


def crash_summary(ct: pd.DataFrame, model: str = "中線模型", bench: str = "0050", tol: float = 0.03) -> dict:
    """模型在每段崩跌是否比 0050 跌得多（超過 tol）；最近一段的數字。"""
    if ct is None or not len(ct):
        return {}
    m, b = ct[ct["組合"] == model].set_index("崩跌"), ct[ct["組合"] == bench].set_index("崩跌")
    j = m.index.intersection(b.index)
    if not len(j):
        return {}
    gap = (m.loc[j, "高點→低點"] - b.loc[j, "高點→低點"]).astype(float)
    last = j[-1]
    return {"n": len(j), "worse": int((gap < -tol).sum()), "worse_last3": int((gap.iloc[-3:] < -tol).sum()), "n_last3": len(gap.iloc[-3:]),
            "last": last, "last_model": float(m.loc[last, "高點→低點"]), "last_bench": float(b.loc[last, "高點→低點"]),
            "last_model_mdd": float(m.loc[last, "期間最大回撤"]), "last_bench_mdd": float(b.loc[last, "期間最大回撤"]),
            "last_recovered": b.loc[last, "回到前高"] is not None and not pd.isna(b.loc[last, "回到前高"])}


def bench_windows(ser: dict, keys=("3m", "1y", "3y", "all")) -> pd.DataFrame:
    """策略 vs 自己的基準（台股模型、ETF 組合 vs 0050；美股 ETF 配置 vs SPY）：同一段日期的報酬與最大回撤。
    ser＝{名稱: (策略淨值, 基準淨值, 基準名, 類別)}（app.audit_series）。"""
    from .checkup import window_stats
    rows = []
    for name, tup in (ser or {}).items():
        try:
            s, b, bn, kind = tup
            s = pd.Series(s).dropna()
            b = pd.Series(b).reindex(s.index).ffill().dropna()
            s = s.reindex(b.index)
            if len(s) < 2:
                continue
            ws, wb = window_stats(s), window_stats(b)
        except Exception:  # noqa: BLE001
            continue
        r = {"策略": name, "類別": kind, "基準": bn}
        for k in keys:
            r[f"{k}_策略"], r[f"{k}_基準"] = _f((ws.get(k) or {}).get("ret")), _f((wb.get(k) or {}).get("ret"))
            r[f"{k}_策略回撤"], r[f"{k}_基準回撤"] = _f((ws.get(k) or {}).get("mdd")), _f((wb.get(k) or {}).get("mdd"))
        rows.append(r)
    return pd.DataFrame(rows)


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
    sc = inp.get("schedule") or {}
    back = [e for e in sc.get("events") or [] if e.get("type") == "regress"]
    if sc.get("regress_now") or any(not e.get("resolved") for e in back):
        e = sc.get("regress_now") or [x for x in back if not x.get("resolved")][-1]
        out.append({"level": "high", "area": "換股排程",
                    "finding": f"換股日倒退：{e.get('at', '')} 那次的名單日 {e.get('run_signal_date')} 早於已公布的 {e.get('newest_logged')}",
                    "action": "3.49.2 起不再覆蓋已公布的名單；請到 GitHub Actions 該次執行的紀錄看「資料日／名單日」，"
                              "確認是否有資料日期回退或研究起點改變。前瞻紀錄中被覆蓋過的那一份（3.49.1 以前）請以當時下載的檔案為準。"})
    elif sc and not sc.get("ok", True):
        out.append({"level": "mid", "area": "換股排程", "finding": f"名單日 {sc.get('signal')} 落後資料日 {sc.get('data')} 共 {sc.get('lag')} 個交易日（正常 0～4）",
                    "action": "檢查每日研究是否有跳過換股日。"})
    if back and not sc.get("regress_now") and all(e.get("resolved") for e in back):
        out.append({"level": "info", "area": "換股排程", "finding": f"換股日曾經倒退 {len(back)} 次（最近 {str(back[-1].get('at', ''))[:16]}，算出 {back[-1].get('run_signal_date')}，早於已公布的 {back[-1].get('newest_logged')}），"
                    f"沒有寫入紀錄；之後 {sc.get('signal')} 的名單已經正常", "action": "已經恢復，不用處理。原因是換版時換股日的起算點改過一次。"})
    miss = ((inp.get("loop") or {}).get("stale") or {}).get("missing") or []
    if miss:
        out.append({"level": "mid", "area": "正式封存", "finding": f"封存鏈開始以後，{len(miss)} 個交易日沒有正式封存：" + "、".join(str(d)[5:].replace("-", "/") for d in miss[-8:]),
                    "action": "這幾天的名單不能當正式證據，也不能事後補。3.51.0 以前的排程在資料到齊後就不再執行，換股日的名單常常只留下收盤預覽；3.52.0 起當天沒有封存就會一直補跑到隔天開盤前。"})
    for c in inp.get("checks") or []:
        if c.get("status") == "fail":
            out.append({"level": "high", "area": "資料檢查", "finding": f"沒通過「{c.get('item')}」：{c.get('detail')}", "action": "資料有問題時先修資料，再看績效。"})
    fs = inp.get("fwd_summary")
    if fs is not None and len(fs):
        for h, r in fs.iterrows():
            new = "完整可比" in r                                              # 3.49.8 以前存下來的摘要沒有這欄：照舊欄位讀，不混用
            ex, mat = (_f(r.get("已到期平均超額")), int(_f(r.get("完整可比")) or 0)) if new else (_f(r.get("平均超額")), int(_f(r.get("已到期")) or 0))
            lw = inp.get("lagwhy")
            row = lw[lw["h"] == h].iloc[0] if isinstance(lw, pd.DataFrame) and len(lw) and (lw["h"] == h).any() else None
            if row is not None and mat >= 12 and row["合計"] < 0:          # v3.52.0 落後的來源直接拆好
                from .lagwhy import sentence
                out.append({"level": "mid", "area": f"前瞻紀錄（{HZ.get(h, h)}）", "finding": sentence(row),
                            "action": "完整的五塊拆解在「落後原因」那一張表。輸在「一般股與 0050」是風格問題，用配置比例處理；輸在「選股」才回頭檢查因子。樣本彼此重疊，這是描述，不能拿來改權重。"})
            elif ex is not None and mat >= 12 and ex < 0:
                out.append({"level": "mid", "area": f"前瞻紀錄（{HZ.get(h, h)}）",
                            "finding": f"已到期且可比 {mat} 份名單，等權平均超額 {pct(ex)}、勝過 0050 {num(r.get('已到期勝率'), 2)}；名次權重扣成本 {pct(_f(r.get('到期費後超額（名次權重）')))}",
                            "action": "先分解落後來源：看「各期間報酬」裡 0050 去台積電的比較（是沒重壓台積電，還是選股本身變差），再看因子健康表。"})
    wins = inp.get("wins") or {}
    m1y, b1y = _f(((wins.get("中線模型") or {}).get("1y") or {}).get("ret")), _f(((wins.get("0050") or {}).get("1y") or {}).get("ret"))
    if m1y is not None and b1y is not None and m1y < b1y - 0.05:
        ex = _f(((wins.get("0050 去掉台積電（前 50 大市值加權近似）") or {}).get("1y") or {}).get("ret"))
        why = (f"；同期 0050 去台積電 {pct(ex)}" + ("→ 主要是台積電大漲造成，不一定是選股失靈" if ex is not None and m1y >= ex else "→ 連去掉台積電都輸，選股本身變弱")) if ex is not None else ""
        out.append({"level": "mid", "area": "近一年表現", "finding": f"中線模型近一年 {pct(m1y)}，0050 {pct(b1y)}{why}",
                    "action": "組合候選表可以看不同比例的歷史回撤；實際能放多少看「停用與試行」的上限。因子層面看下面標出的反向因子。"})
    roll = inp.get("roll")
    if roll is not None and len(roll) >= 60:
        last = roll.dropna().iloc[-60:]
        if len(last) and (last < 0).mean() > 0.8:
            out.append({"level": "mid", "area": "滾動半年超額", "finding": f"最近 60 個交易日有 {(last < 0).mean():.0%} 的時間落後 0050（目前 {pct(last.iloc[-1])}）",
                        "action": "持續落後時，先確認是不是市場風格（大型權值股獨強）造成；風格因素可以用組合比重處理，不一定要改因子。"})
    for h, df in (inp.get("factors") or {}).items():
        if df is None or not len(df):
            continue
        r2 = df[df["reverse2"]] if "reverse2" in df else df.iloc[:0]
        rev = df[df["reverse"] & ~df.index.isin(r2.index)]
        fmt = lambda d: "、".join(f"{r['中文']}（權重 {r['weight']:+.0%}，近一年 IC {r['ic_1y']:+.3f}" + (f"，一季前 {r['ic_prev']:+.3f}" if _f(r.get("ic_prev")) is not None else "") + "）"
                                for _, r in d.head(6).iterrows())   # noqa: E731
        if len(r2):
            out.append({"level": "mid", "area": f"因子（{HZ.get(h, h)}）", "finding": "連續兩季（現在與一季前的近一年 IC）都和權重方向相反：" + fmt(r2),
                        "action": "已符合協定的條件：寫預先宣告的影子模型（例如該因子權重減半），前瞻 120 個交易日、通過門檻再改主模型；不要直接改權重。"})
        if len(rev):
            hasprev = rev["ic_prev"].notna().any() if "ic_prev" in rev else False
            out.append({"level": "info" if hasprev else ("mid" if len(rev) >= 2 else "info"), "area": f"因子（{HZ.get(h, h)}）",
                        "finding": ("這一季才開始反向（一季前沒有）：" if hasprev else "權重方向和近一年 IC 相反：") + fmt(rev),
                        "action": "列入觀察，不要立刻改權重：一年內 IC 反向很常見；連續兩次季度檢查都反向，再寫預先宣告的規則做影子模型。"})
        fad = df[df["fading"]]
        if len(fad):
            out.append({"level": "info", "area": f"因子（{HZ.get(h, h)}）", "finding": "全期有效、但歷史留出期已經反向：" + "、".join(str(x) for x in fad["中文"].head(6)),
                        "action": "可能是失效或擁擠；候選做法是降權而不是移除，一樣要先用影子模型前瞻驗證。"})
        us = df[df["unused_strong"]]
        if len(us):
            out.append({"level": "info", "area": f"因子（{HZ.get(h, h)}）", "finding": "沒有權重、但近一年很強（|t|≥2）：" + "、".join(str(x) for x in us["中文"].head(6)),
                        "action": "新增因子必須另做預先宣告的研究（v1.9 的做法），近一年強不代表長期有效。"})
    for r in ((inp.get("watch") or {}).get("rows") or []):
        if r.get("status") in ("lead", "pass", "promote"):
            out.append({"level": "info", "area": "影子模型", "finding": f"{r.get('key')} {r.get('name')}（{HZ.get(r.get('h'), r.get('h'))}）：{r.get('status_zh')}，前瞻 {r.get('days')} 個交易日",
                        "action": "W 線只是初篩（3.49.1 驗算：所有線都沒有 alpha 時，16 條裡平均約 5 條會「領先」）；"
                                  "滿 120 個交易日只代表可以進第二階段，要進主模型須另走預先宣告的確認檢驗（R3491）。"})
    cs = crash_summary(inp.get("crashes"))
    if cs and cs.get("n_last3") and cs["worse_last3"] >= 2:
        out.append({"level": "mid", "area": "股災表現",
                    "finding": f"最近 {cs['n_last3']} 次 0050 跌 15% 以上的崩跌，中線模型有 {cs['worse_last3']} 次比 0050 多跌 3 個百分點以上；"
                               f"最近一次（{cs['last']}）模型 {pct(cs['last_model'])}、0050 {pct(cs['last_bench'])}"
                               f"（期間最大回撤 {pct(cs['last_model_mdd'])} vs {pct(cs['last_bench_mdd'])}）",
                    "action": "回撤面向沒有通過。v3.17 試過 5 種急跌時改選股規則都沒過門檻，所以先用部位上限與 0050 比重控制；"
                              "急跌時的選股調整看影子模型 W4、W7、W12，滿 120 個交易日再決定。"})
    for h, v in (inp.get("horizons") or {}).items():
        rows = v.get("gate_rows") or []
        if rows and sum(bool(r.get("通過")) for r in rows) / len(rows) < 0.75:
            fails = [str(r.get("閘門")) for r in rows if not r.get("通過")]
            out.append({"level": "mid", "area": f"驗收閘門（{HZ.get(h, h)}）", "finding": f"只通過 {v.get('gates')}；沒通過：" + "、".join(fails),
                        "action": "不建議單獨使用這個期間的模型；配置時以通過較多閘門的期間為主（組合候選表已反映）。"})
    ev, pick = inp.get("ev"), inp.get("pick") or {}
    if ev is not None and len(ev) and "K2" in set(ev["key"]) and pick.get("passed") and pick.get("key") != "K2":
        k2 = ev.set_index("key").loc["K2"]
        if not bool(k2["pass"]):
            why = "、".join(z for z, c in (("年化", "pass_cagr"), ("最大回撤", "pass_mdd"), ("近一年", "pass_1y")) if c in k2 and not bool(k2[c]))
            out.append({"level": "mid", "area": "配置",
                        "finding": f"以前預設的 K2（0050 兩成＋模型八成）沒通過 {why} 門檻（最大回撤 {pct(k2['mdd'])}）；預先寫好的規則選出 {pick.get('key')}（{pick.get('zh', '')}）",
                        "action": "這是 v3.34 預先宣告的規則，只說明歷史上哪個比例的回撤比較小，不是建議比例。實際能放多少，看「停用與試行」的上限；還沒過檢查點就是 0%。"})
    for nm, a in (inp.get("audit") or {}).items():
        if isinstance(a, dict) and ("ETF" in str(a.get("kind", "")) or "ETF" in nm) and (a.get("cells") or 0) and (a.get("neg") or 0) >= 0.8 * a["cells"]:
            out.append({"level": "info", "area": "ETF", "finding": f"{nm}：隨機進場 {a['cells']} 種持有期間有 {a['neg']} 種落後 {a.get('bench', '基準')}",
                        "action": f"這個組合沒有打敗直接買 {a.get('bench', '基準')}；這部分資金直接放 {a.get('bench', '基準')} 比較單純。"})
    pc = inp.get("coverage")
    if pc is not None and len(pc):
        low = pc[(pc["weight"].abs() >= 0.05) & (pc["pool"] < 0.6)]
        if len(low):
            out.append({"level": "mid", "area": "資料覆蓋率（母池內）",
                        "finding": "有權重的因子在模型母池裡缺值偏多：" + "、".join(
                            f"{r['期間']} {r['中文']}（權重 {r['weight']:+.0%}，母池 {r['pool']:.0%}，上市 {pct(r.get('上市'), 0).lstrip('+')}／上櫃 {pct(r.get('上櫃'), 0).lstrip('+')}）"
                            for _, r in low.head(6).iterrows()),
                        "action": "缺值的股票在這個因子被當成中性，等於權重被打折。先查資料源（上櫃有沒有抓到、公布時間）；補齊資料後要重跑每日研究，屬資料修正、不是改模型。"})
    for c in inp.get("checks") or []:
        if c.get("status") == "warn" and "覆蓋率" in str(c.get("item")):
            if pc is not None and len(pc) and not len(pc[(pc["weight"].abs() >= 0.05) & (pc["pool"] < 0.6)]):
                out.append({"level": "info", "area": "資料檢查", "finding": f"{c.get('item')}：{c.get('detail')}（全市場）；模型母池內有權重的因子覆蓋率都 ≥ 60%",
                            "action": "全市場的小型、冷門股缺值較多，不影響目前的名單；不用處理。"})
                continue
            out.append({"level": "info", "area": "資料檢查", "finding": f"{c.get('item')}：{c.get('detail')}",
                        "action": "覆蓋率低的因子在排名時被當成中性，效果會被稀釋；先查資料源（融資融券、外資持股、財報）是否完整，屬資料修正、不是改模型。"})
    if pick.get("key") and pick.get("passed") is False:
        out.append({"level": "info", "area": "組合", "finding": f"沒有組合同時通過三個門檻，規則退回預設 {pick.get('key')}",
                    "action": "這是組合層面的保守做法；等更多前瞻資料再看是否有組合通過。"})
    if not out:
        out.append({"level": "info", "area": "整體", "finding": "沒有需要處理的警訊", "action": "維持目前模型，持續累積前瞻紀錄。"})
    order = {"high": 0, "mid": 1, "info": 2}
    return sorted(out, key=lambda x: order[x["level"]])


# ------------------------------------------------------------------------------------------ 組裝
CATS_ZH = {"core": "核心・可參考", "weak": "長期有效、近期轉弱", "rev": "近一年反向・觀察", "rev2": "連續兩季反向・依規則做影子",
           "new": "沒有權重、近期強・需先研究", "noise": "證據不足"}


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
        for name, x in (inp.get("evidence") or {}).items():              # v3.52.0 以前只在每日研究的 report.zip 裡，驗證報告沒有，下一輪就看不到真實數字
            body = x.to_csv(index=False).encode("utf-8-sig") if isinstance(x, pd.DataFrame) else x if isinstance(x, (str, bytes)) else json.dumps(_jsonable(x), ensure_ascii=False, indent=1)
            z.writestr(f"evidence/{name}", body)
        z.writestr("data_asof.txt", stamp)
    return zb.getvalue()


def readme(inp: dict) -> str:
    return f"""KOSTO 驗證報告（版本 {inp.get('version', '')}；研究資料到 {inp.get('data_last', '')}；產生於 {inp.get('built_at', '')}）
{'⚠️ 這是示範模式（合成資料）的報告，數字沒有投資意義。' if inp.get('synthetic') else ''}

檔案：
* validation_report.html：給人看的完整報告（用瀏覽器打開，可列印成 PDF）。
* validation_report.xlsx：每一張表一個工作表（摘要、修正參考、前瞻摘要、前瞻明細、上線以來（v3.42）、上線以來明細、因子可參考性、各期間報酬、組合候選、滾動超額、股災表現、策略vs基準、因子健康、影子模型、回測摘要、驗收閘門、資料檢查、稽核摘要、反彈檢驗；3.49.2 起另有換股排程、R2′影子線、實績閉環）。
* 3.49.2 起「因子健康」的權重是正式模型真正用的權重（含成長假說、V24 假說與營收相對同業疊加）；3.49.1 以前的報告這一張表的權重有誤。
* 成本口徑：個股來回 0.671%（含單邊滑價 0.1%）；0050 來回約 0.371%（ETF 稅 0.1%、單邊滑價 0.05%）。兩者滑價假設不同，比較時請留意。
* validation_summary.json：機器可讀的摘要；想請 AI 協助看模型怎麼修正時，可以直接附上這個檔案。
* csv/：同 Excel 的每一張表。「落後原因」把和 0050 的差拆成五塊；「五個面向歷史」是技術面、基本面、籌碼面、估值、穩定度在同池前 30% 的過去準不準（v3.52.0）。
* evidence/：可以由第三方重算的帳（封存稽核、逐席時鐘、資金對帳、上限矩陣、有效權重、發榜紀錄……），和每日研究 report.zip 裡的同一份。

怎麼用來修正模型（原則）：
1. 先看「修正參考」：優先處理（資料管線、資料檢查）→ 留意 → 參考。資料沒更新時，所有驗證數字都會停住，先修資料。
2. 落後時先分解原因：是市場風格（例如台積電獨強）還是選股本身變差？前者用組合比重處理，後者才看因子。
3. 因子表標出「權重方向與近一年 IC 相反」「歷史留出期已反向」「沒權重但近一年很強」——都只是線索，一年內反向很常見。
4. 任何改動都要：先寫預先宣告的規則（docs/vX.YY_protocol.md）→ 用沒用過的期間檢驗 → 影子模型前瞻滿 120 個交易日 → 通過門檻才進主模型。
5. 不要因為短期落後就改權重；做過的試驗越多，越容易選到只是運氣好的設定（多重檢定）。
"""


HEALTH_SCHEMA = 2                                                    # 因子健康表的結構版本：1＝3.49.9 以前（近一年欄位會貼錯列）、2＝3.50.0 起依因子名對齊、3.51.0 起附指紋


def health_print(df: pd.DataFrame) -> str:
    """因子健康表的結構指紋：期間、因子代號與排列次序、欄位名稱（v3.51.0，RC17 8.2）。欄位或列被搬動過就對不上。"""
    import hashlib
    key = "期間" if "期間" in df else "h"
    t = "|".join(map(str, df.columns)) + "\n" + "\n".join(f"{a},{b}" for a, b in zip(df[key], df["factor"]))
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def health_row_print(df: pd.DataFrame) -> str:
    """每一列的內容指紋再合成一個：同一列的因子與它自己的數字綁在一起，單獨搬動某一欄也會對不上。"""
    import hashlib
    num = [c for c in ("ic_all", "t_all", "ic_dev", "t_dev", "ic_holdout", "ic_1y", "t_1y", "weight") if c in df]
    rows = sorted(f"{r['期間'] if '期間' in df else r['h']},{r['factor']}," + ",".join("" if r[c] != r[c] or r[c] is None else f"{float(r[c]):.5f}" for c in num) for r in df.to_dict("records"))
    return hashlib.sha256("\n".join(rows).encode("utf-8")).hexdigest()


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
        fe["excess"] = fe["ret"] - fe["bench"]                          # 扣成本前、等權；判斷輸贏看 excess_net_net（兩邊都扣成本、正式權重、每席同窗）
        S["前瞻明細"] = fe
    else:
        S["前瞻明細"] = pd.DataFrame()
    fs2, tl = inp.get("fwd_seats"), inp.get("fwd_tilt")                  # v3.49.8 RC15：逐席明細（可以由第三方重算）、同一批名單的三種斜率
    if isinstance(fs2, pd.DataFrame) and len(fs2):
        S["前瞻逐席"] = fs2.assign(date=fs2["date"].astype(str).str[:10])
    if tl:
        S["名次斜率對照"] = pd.DataFrame(tl)
    sc = inp.get("schedule") or {}
    if sc:                                                               # v3.49.2
        S["換股排程"] = pd.DataFrame([{"項目": "資料日", "內容": sc.get("data")}, {"項目": "名單（換股）日", "內容": sc.get("signal")},
                                      {"項目": "落後交易日", "內容": sc.get("lag")}, {"項目": "研究起點後第一個換股日", "內容": sc.get("first_signal")},
                                      {"項目": "換股日數", "內容": sc.get("n_signals")}]
                                     + [{"項目": f"事件 {e.get('type')}", "內容": f"{e.get('at', '')}：名單日 {e.get('run_signal_date')}，已公布最新 {e.get('newest_logged')}"}
                                        for e in sc.get("events") or []])
    r3 = inp.get("r349") or {}
    if r3:
        S["R2′影子線"] = pd.DataFrame([{"項目": "名單日", "內容": r3.get("asof")}, {"項目": "停發", "內容": r3.get("halt") or "否"},
                                     {"項目": "族權重狀態", "內容": f"{r3.get('weights_state')}（{r3.get('weights_why') or ''}）"}]
                                    + [{"項目": f"權重 {k}", "內容": v} for k, v in (r3.get("weights") or {}).items()]
                                    + [{"項目": f"契約 {c['item']}", "內容": ("通過 " if c["ok"] else "未過 ") + c["text"]} for c in r3.get("contract") or []]
                                    + [{"項目": "前瞻筆數／平均淨報酬", "內容": f"{(r3.get('forward') or {}).get('n')}／{(r3.get('forward') or {}).get('mean_net')}"}])
    fc = inp.get("formal_counts")
    if isinstance(fc, pd.DataFrame) and len(fc):                         # v3.49.5 RC12 p.4
        S["前瞻份數對帳"] = fc
    qm = inp.get("quote_metrics") or {}
    if qm.get("scheduled"):
        S["報價品質"] = pd.DataFrame([{"項目": "預定格數", "內容": qm.get("scheduled")}, {"項目": "可用率", "內容": qm.get("availability")},
                                     {"項目": "錯誤亮燈", "內容": qm.get("false_lit")}]
                                    + [{"項目": f"分類 {k}", "內容": v} for k, v in (qm.get("cats") or {}).items()]
                                    + [{"項目": f"{k} P50/P95/P99", "內容": f"{(v or {}).get('p50')}/{(v or {}).get('p95')}/{(v or {}).get('p99')}"}
                                       for k, v in (qm.get("latency") or {}).items()])
    lb = inp.get("loop") or {}
    if lb:
        S["實績閉環"] = pd.DataFrame([{"項目": "燈號", "內容": lb.get("light") or "尚未開始"}, {"項目": "封存鏈筆數", "內容": lb.get("chain_n")},
                                    {"項目": "封存身分", "內容": lb.get("role")}]
                                   + [{"項目": i.get("name"), "內容": f"{i.get('level')}：{i.get('text')}"} for i in lb.get("items") or []]
                                   + [{"項目": f"成績榜 {r.get('line')}", "內容": f"{r.get('role')}；紀錄 {r.get('records')}、獨立 {r.get('independent')}、平均超額 {r.get('mean_excess')}"}
                                      for r in (lb.get("board") or {}).get("rows") or []]
                                   + [{"項目": f"提案 {p.get('id')}", "內容": f"{p.get('kind')} {p.get('title')}（{'已簽核' if p.get('signed') else '待處理'}）"}
                                      for p in lb.get("proposals") or []])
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
    if fac:                                                              # v3.51.0（RC17 8.2）：附結構版本與指紋；匯入時做硬檢查，不再用「兩欄相關夠不夠高」猜有沒有貼錯
        h_ = S["因子健康"]
        S["資料結構"] = pd.DataFrame([{"表": "因子健康", "結構版本": HEALTH_SCHEMA, "列數": len(h_), "期間": "、".join(dict.fromkeys(map(str, h_["期間"]))), "因子數": h_["factor"].nunique(), "順序指紋": health_print(h_), "內容指紋": health_row_print(h_)}])
    ct = inp.get("crashes")
    S["股災表現"] = ct.copy() if ct is not None and len(ct) else pd.DataFrame()
    bw = inp.get("bench_windows")
    S["策略vs基準"] = bw.copy() if bw is not None and len(bw) else pd.DataFrame()
    S["影子模型"] = pd.DataFrame((inp.get("watch") or {}).get("rows") or [])
    S["回測摘要"] = pd.DataFrame([{"期間": HZ.get(h, h), **{k: x for k, x in v.items() if k != "gate_rows"}} for h, v in (inp.get("horizons") or {}).items()])
    pc = inp.get("coverage")
    S["因子覆蓋率"] = pc.drop(columns=["h"], errors="ignore") if pc is not None and len(pc) else pd.DataFrame()
    ent = inp.get("entry") or {}
    S["進場方式"] = pd.concat([d["table"].assign(期間=HZ.get(h, h)) for h, d in ent.items() if isinstance(d, dict) and isinstance(d.get("table"), pd.DataFrame)
                            and len(d["table"])], ignore_index=True) if any(isinstance(d, dict) and isinstance(d.get("table"), pd.DataFrame) for d in ent.values()) else pd.DataFrame()
    S["進場方式_區間"] = pd.concat([d["ci"].assign(期間=HZ.get(h, h)) for h, d in ent.items() if isinstance(d, dict) and isinstance(d.get("ci"), pd.DataFrame)
                               and len(d["ci"])], ignore_index=True) if any(isinstance(d, dict) and isinstance(d.get("ci"), pd.DataFrame) and len(d["ci"]) for d in ent.values()) else pd.DataFrame()
    lv = inp.get("live") or {}                                               # v3.42 上線以來真實驗效
    S["上線以來"] = pd.DataFrame([{"期間": HZ.get(h, h), **{k: v for k, v in ((lv.get("lists") or {}).get(h) or {}).items()},
                                **{f"nav_{k}": v for k, v in ((lv.get("nav") or {}).get(h) or {}).items()}}
                               for h in ("short", "mid", "long") if (lv.get("lists") or {}).get(h)])
    st_ = lv.get("_stocks")
    S["上線以來明細"] = st_.assign(date=pd.to_datetime(st_["date"]).dt.strftime("%Y-%m-%d")) if isinstance(st_, pd.DataFrame) and len(st_) else pd.DataFrame()
    fr = inp.get("factor_ref") or {}
    S["因子可參考性"] = pd.concat([df.assign(期間=HZ.get(h, h), 判讀=df["cat"].map(lambda c: CATS_ZH.get(c, c)))
                              for h, df in fr.items() if isinstance(df, pd.DataFrame) and len(df)], ignore_index=True) \
        if any(isinstance(df, pd.DataFrame) and len(df) for df in fr.values()) else pd.DataFrame()
    S["驗收閘門"] = pd.DataFrame([{"期間": HZ.get(h, h), **{k: x for k, x in r.items() if k != "fmt"}}
                              for h, v in (inp.get("horizons") or {}).items() for r in (v.get("gate_rows") or [])])
    S["資料檢查"] = pd.DataFrame(inp.get("checks") or [])
    lw = inp.get("lagwhy")
    S["落後原因"] = lw.assign(期間=lw["h"].map(lambda q: HZ.get(q, q))).drop(columns=["h"]) if isinstance(lw, pd.DataFrame) and len(lw) else pd.DataFrame()      # v3.52.0
    fp = inp.get("facet_proof") or {}
    fk = lambda h, k: (fp.get("rows") or {}).get(f"{h}|{k}") or {}                                         # noqa: E731
    fr_ = lambda h, x, nm, v, c: {"期間": HZ.get(h, h), "這一群": nm, "比同池多": v["mean"], "95%下": c.get("lo"), "95%上": c.get("hi"), "p": c.get("p"), "27項校正後p": c.get("holm"), "校正後成立": c.get("ok"), "換股日數": v["n"], "母池": x.get("pool")}      # noqa: E731
    S["五個面向歷史"] = pd.DataFrame([fr_(h, x, f"{k} 前 30%", v["hi"], fk(h, k)) for h, x in (fp.get("h") or {}).items() for k, v in (x.get("facets") or {}).items()]
                                    + [fr_(h, x, f"三面裡 {c['k']} 面在前 30%", c, fk(h, f"n{c['k']}")) for h, x in (fp.get("h") or {}).items() for c in x.get("count") or []])
    S["稽核摘要"] = pd.DataFrame([{"名稱": k, **v} for k, v in (inp.get("audit") or {}).items()])
    rb = inp.get("rebound") or {}
    S["反彈檢驗"] = pd.DataFrame([{"條件": k, "期間": hz, **v} for k, d in rb.items() if isinstance(d, dict) for hz, v in d.items() if isinstance(v, dict)])
    return S


def html_of(inp: dict, dx: list[dict]) -> str:
    vs = inp.get("vstatus") or {}
    col = {"green": "#12804a", "amber": "#8a5a00", "red": "#d3262f"}.get(vs.get("lamp"), "#5c667a")
    p = [f"<!DOCTYPE html><html lang='zh-Hant'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
         f"<title>KOSTO 驗證報告 {esc(inp.get('data_last'))}</title><style>{CSS}</style></head><body>",
         f"<h1>KOSTO 驗證報告</h1><div class='mut'>版本 {esc(inp.get('version'))}｜研究資料到 {esc(inp.get('data_last'))}｜產生於 {esc(inp.get('built_at'))}</div>"]
    if inp.get("synthetic"):
        p.append("<div class='banner'>示範模式（合成資料）：數字只用來展示報告格式，沒有投資意義。</div>")
    p.append(f"<div class='card' style='--c:{col}'><b>{esc(vs.get('title', ''))}</b><ul>" + "".join(f"<li>{esc(x)}</li>" for x in vs.get("lines") or []) + "</ul></div>")
    p.append("<h2>0. 模型修正參考（依固定規則自動整理，只給線索）</h2>")
    tagc = {"high": "#d3262f", "mid": "#8a5a00", "info": "#2552aa"}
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
        nn = lambda v: int(_f(v) or 0)                                                                  # noqa: E731
        p.append(table_html(["期間", "名單數", "已到期", "完整可比", "排除（原因）", "可比：等權超額", "可比：名次權重費後", "兩邊都扣成本", "費後勝率（分母）"],
                            [[HZ.get(h, h), nn(r["筆數"]), nn(r.get("原始已到期")), nn(r.get("完整可比")), f"{nn(r.get('排除'))}" + (f"（{r.get('排除原因')}）" if isinstance(r.get("排除原因"), str) else ""),
                              (pct(r.get("已到期平均超額"), 2), r.get("已到期平均超額")), (pct(r.get("到期費後超額（名次權重）"), 2), r.get("到期費後超額（名次權重）")), pct(r.get("到期費後超額（兩邊都扣成本）"), 2),
                              f"{_f(r.get('到期費後勝率')):.0%}（{nn(r.get('勝率分母'))}）" if _f(r.get("到期費後勝率")) is not None else "–"] for h, r in fs.iterrows()], left=(0, 4)))
        p.append("<div class='mut'>只有「到期、每一席都查得到、0050 同樣開盤對開盤」的名單進平均與勝率；還沒到期的不算。這是重播，不是券商成交。</div>")
        fe = inp.get("fwd_entries")
        if fe is not None and len(fe):
            last = fe.sort_values("date").tail(30)
            p.append("<h3>最近 30 份名單</h3>" + table_html(["日期", "期間", "到期", "報酬", "0050", "超額"],
                     [[str(r.get("date"))[:10], HZ.get(r.get("h"), r.get("h")), "是" if r.get("matured") else "否", (pct(r.get("ret"), 2), r.get("ret")),
                       pct(r.get("bench"), 2), (pct((_f(r.get("ret")) or 0) - (_f(r.get("bench")) or 0), 2), (_f(r.get("ret")) or 0) - (_f(r.get("bench")) or 0))]
                      for _, r in last.iterrows()]))
    else:
        p.append("<div class='mut'>前瞻紀錄剛開始累積。</div>")
    lv = inp.get("live") or {}
    if lv.get("lists"):                                                      # v3.42
        p.append("<h3>上線以來：已到期／持有中分開、照名單操作的淨值（v3.42）</h3>")
        rows = []
        for h in ("short", "mid", "long"):
            a, n = (lv.get("lists") or {}).get(h), (lv.get("nav") or {}).get(h) or {}
            if not a:
                continue
            rows.append([HZ.get(h, h), f"{a['n']}（到期 {a['matured']}）", (pct(a.get("m_ex"), 2), a.get("m_ex")) if a.get("comparable") else "–",
                         f"{a['m_win']:.0%}" if a.get("comparable") else "–", (pct(a.get("o_ex"), 2), a.get("o_ex")) if a.get("open") else "–",
                         (pct(n.get("ret_net", n.get("ret")), 1), n.get("ret_net", n.get("ret"))) if n else "–", pct(n.get("ret"), 1) if n else "–", pct(n.get("bench"), 1) if n else "–",
                         pct(n.get("mdd_net", n.get("mdd")), 1) if n else "–", f"{n['beta']:.2f}" if _f(n.get("beta")) is not None else "–",
                         f"{a['eff_n']:.1f}"])
        p.append(table_html(["期間", "名單數", "已到期超額", "已到期勝率", "持有中超額", "照名單操作（扣成本）", "扣成本前", "0050", "回撤", "貝他", "獨立樣本"], rows))
        from .livecheck import verdict as _lv
        p.append("<ul>" + "".join(f"<li>{esc(x)}</li>" for x in _lv(lv)) + "</ul>")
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
    ct = inp.get("crashes")
    if ct is not None and len(ct):
        cs = crash_summary(ct)
        p.append("<h3>股災（0050 從前高跌 15% 以上）期間：同一組日期比較</h3>")
        if cs:
            p.append(f"<div class='mut'>中線模型在 {cs['n']} 次崩跌中有 {cs['worse']} 次比 0050 多跌 3 個百分點以上；最近 {cs['n_last3']} 次有 {cs['worse_last3']} 次。</div>")
        p.append(table_html(["崩跌（高點→低點）", "組合", "高點→低點", "0050 同期", "差", "期間最大回撤", "低點後報酬（天數）"],
                            [[r["崩跌"], r["組合"], (pct(r["高點→低點"]), r["高點→低點"]), pct(r["0050 跌幅"]),
                              (pct(r["高點→低點"] - r["0050 跌幅"]), r["高點→低點"] - r["0050 跌幅"]), pct(r["期間最大回撤"]),
                              f"{pct(r['低點後報酬'])}（{int(r['低點後天數'])}）"] for _, r in ct.iterrows()], left=(0, 1)))
    bw = inp.get("bench_windows")
    if bw is not None and len(bw):
        p.append("<h3>各策略 vs 自己的基準（台股 vs 0050、美股 ETF 配置 vs SPY；同一段日期）</h3>")
        ks = [("3m", "近 3 月"), ("1y", "近 1 年"), ("3y", "近 3 年"), ("all", "全期")]
        p.append(table_html(["策略", "基準"] + [z for _, z in ks] + ["近 1 年回撤（策略／基準）"],
                            [[r["策略"], r["基準"]] + [(f"{pct(r.get(f'{k}_策略'))}／{pct(r.get(f'{k}_基準'))}",
                                                       (_f(r.get(f"{k}_策略")) or 0) - (_f(r.get(f"{k}_基準")) or 0)) for k, _ in ks]
                             + [f"{pct(r.get('1y_策略回撤'))}／{pct(r.get('1y_基準回撤'))}"] for _, r in bw.iterrows()], left=(0, 1)))
    p.append("<h2>4. 因子健康（權重與 IC；⚠️＝權重方向和近一年 IC 相反、⚠️⚠️＝連續兩季都反向、⤵＝歷史留出期已反向、＋＝沒權重但近一年很強）</h2>")
    for h, df in (inp.get("factors") or {}).items():
        if df is None or not len(df):
            continue
        d = df[(df["weight"] != 0) | df["unused_strong"]].head(30)
        p.append(f"<h3>{HZ.get(h, h)}</h3>" + table_html(["因子", "權重", "IC 全期", "IC 開發期", "IC 歷史留出期", "IC 近一年", "一季前", "t 近一年", "旗標"],
                 [[r["中文"], pct(r["weight"], 0), num(r["ic_all"], 3), num(r["ic_dev"], 3), num(r["ic_holdout"], 3), (num(r["ic_1y"], 3), r["ic_1y"]),
                   num(r.get("ic_prev"), 3), num(r["t_1y"], 1),
                   ("⚠️⚠️" if r.get("reverse2") else "⚠️" if r["reverse"] else "") + ("⤵" if r["fading"] else "") + ("＋" if r["unused_strong"] else "")]
                  for _, r in d.iterrows()]))
    w = inp.get("watch") or {}
    p.append(f"<h2>5. 影子模型（觀察名單）前瞻追蹤（{esc(w.get('since', ''))} 起，滿 {esc(w.get('need', 120))} 個交易日只算「初篩」）</h2>")
    if w.get("rows"):
        p.append(table_html(["候選", "期間", "前瞻天數", "候選報酬", "現行模型", "差", "回撤差", "狀態"],
                            [[f"{r.get('key')} {r.get('name')}", HZ.get(r.get("h"), r.get("h")), r.get("days"), pct(r.get("ret_var")), pct(r.get("ret_base")),
                              (pct(r.get("d_ret")), r.get("d_ret")), pct(r.get("d_mdd")), r.get("status_zh")] for r in w["rows"]], left=(0, 7)))
    else:
        p.append("<div class='mut'>（下次每日研究後提供）</div>")
    hz = inp.get("horizons") or {}
    if hz:
        p.append("<h2>6. 每個期間的回測摘要（每日研究用全部資料重算）</h2>")
        p.append(table_html(["期間", "母池", "模型", "樣本外年化", "歷史留出年化", "樣本外回撤", "驗收閘門", "模型監控"],
                            [[HZ.get(h, h), v.get("pool"), v.get("variant"), pct(v.get("oos_cagr")), pct(v.get("hold_cagr")), pct(v.get("oos_mdd")), v.get("gates"), v.get("monitor")]
                             for h, v in hz.items()], left=(0, 1, 2, 7)))
        for h, v in hz.items():
            gr = v.get("gate_rows") or []
            if gr:
                p.append(f"<h3>{HZ.get(h, h)}：驗收閘門明細</h3>" + table_html(["閘門", "數值", "門檻", "通過"],
                         [[r.get("閘門"), pct(r.get("數值")) if r.get("fmt") == "pct" else num(r.get("數值")),
                           pct(r.get("門檻")) if r.get("fmt") == "pct" else num(r.get("門檻")), "○" if r.get("通過") else "×"] for r in gr]))
    au = inp.get("audit") or {}
    if au:
        p.append("<h2>7. 隨機進場稽核（任一天進場、持有 O 日，相對基準；BH 校正）</h2>")
        p.append(table_html(["名稱", "顯著勝出", "勝出", "落後", "格數"], [[k, v.get("sig"), v.get("pos"), v.get("neg"), v.get("cells")] for k, v in au.items()]))
    rb = inp.get("rebound") or {}
    if rb:
        p.append("<h2>8. 跌深反彈績優股規則檢驗（只顯示、不進模型）</h2>")
        vd = rb.get("verdict") or ("", "")
        p.append(f"<div class='mut'>{esc(vd[1] if isinstance(vd, (list, tuple)) and len(vd) > 1 else vd)}</div>")
    ent = inp.get("entry") or {}
    if any(isinstance(d, dict) and isinstance(d.get("table"), pd.DataFrame) and len(d["table"]) for d in ent.values()):
        p.append("<h2>9. 進場方式檢驗（v3.39；等拉回 vs 開盤買，同一個賣出點）</h2>")
        for h, d in ent.items():
            if not (isinstance(d, dict) and isinstance(d.get("table"), pd.DataFrame) and len(d["table"])):
                continue
            ci = d.get("ci") if isinstance(d.get("ci"), pd.DataFrame) else pd.DataFrame()
            cmap = ci.set_index("rule") if len(ci) else pd.DataFrame()
            p.append(f"<h3>{HZ.get(h, h)}：{esc((d.get('decision') or {}).get('why', ''))}</h3>")
            p.append(table_html(["進場方式", "買到", "每個名額費後平均（期滿沒買到改買 0050）", "比現行多", "90% 區間", "名單較好比例", "前半", "後半"],
                                [[f"{r['rule']} {r['zh']}", f"{r['fill']:.0%}", (pct(r['avg_0050'], 2), r['avg_0050']),
                                  pct(cmap.loc[r['rule'], 'diff'], 2) if r['rule'] in cmap.index else "–",
                                  f"{pct(cmap.loc[r['rule'], 'lo'], 2)}～{pct(cmap.loc[r['rule'], 'hi'], 2)}" if r['rule'] in cmap.index else "–",
                                  f"{cmap.loc[r['rule'], 'win_lists']:.0%}" if r['rule'] in cmap.index else "–",
                                  pct(r['h1'], 2), pct(r['h2'], 2)] for _, r in d["table"].iterrows()]))
    pc = inp.get("coverage")
    if pc is not None and len(pc):
        p.append("<h2>10. 有權重的因子在模型母池裡的覆蓋率（最近 50 個換股日）</h2>")
        p.append(table_html(["期間", "因子", "權重", "母池", "上市", "上櫃", "全市場"],
                            [[r["期間"], r["中文"], pct(r["weight"], 0), f"{r['pool']:.0%}" if _f(r["pool"]) is not None else "–",
                              f"{r['上市']:.0%}" if _f(r.get("上市")) is not None else "–", f"{r['上櫃']:.0%}" if _f(r.get("上櫃")) is not None else "–",
                              f"{r['all']:.0%}" if _f(r.get("all")) is not None else "–"] for _, r in pc.iterrows()], left=(0, 1)))
    sc = inp.get("schedule") or {}
    if sc:                                                               # v3.49.2
        p.append("<h2>11. 資料日與換股日（3.49.2）</h2>")
        p.append(f"<p>資料到 {esc(sc.get('data'))}；名單是 {esc(sc.get('signal'))} 換股日算的（落後 {sc.get('lag')} 個交易日；"
                 "每 5 個交易日換股一次，落後 0～4 天屬正常，不代表研究停了）。</p>")
        if sc.get("events"):
            p.append(table_html(["事件", "時間", "這次名單日", "已公布最新"],
                                [[esc(e.get("type")), esc(e.get("at", "")), esc(e.get("run_signal_date")), esc(e.get("newest_logged"))] for e in sc["events"]]))
    r3 = inp.get("r349") or {}
    lb = inp.get("loop") or {}
    if r3 or lb:
        p.append("<h2>12. R2′ 影子線與實績閉環（3.49.x）</h2>")
        if r3:
            p.append(f"<p>R2′ 名單日 {esc(r3.get('asof'))}；{'停發：' + esc(r3.get('halt')) if r3.get('halt') else '資料契約通過'}；"
                     f"族權重 {esc(r3.get('weights_state'))}。</p>")
            if r3.get("weights"):
                p.append(table_html(["族", "權重"], [[esc(k), pct(v, 1) if _f(v) is not None else esc(v)] for k, v in r3["weights"].items()], left=(0,)))
        if lb:
            p.append(f"<p>閉環燈號：{esc(lb.get('light') or '尚未開始')}；封存鏈 {lb.get('chain_n')} 筆。</p>")
            if lb.get("items"):
                p.append(table_html(["項目", "燈", "說明"], [[esc(i.get("name")), esc(i.get("level")), esc(i.get("text"))] for i in lb["items"]], left=(0, 2)))
    p.append("<hr><div class='mut'>僅供研究參考，非投資建議。報告內容全部來自 App 已計算的結果；改動模型前請依 README 的原則進行。</div></body></html>")
    return "".join(p)


def json_of(inp: dict, dx: list[dict]) -> dict:
    vs = inp.get("vstatus") or {}
    fs = inp.get("fwd_summary")
    fac = {}
    for h, df in (inp.get("factors") or {}).items():
        if df is not None and len(df):
            fac[h] = {"weighted": [{"factor": r["factor"], "zh": r["中文"], "weight": _f(r["weight"]), "ic_all": _f(r["ic_all"]), "ic_holdout": _f(r["ic_holdout"]),
                                    "ic_1y": _f(r["ic_1y"]), "ic_prev": _f(r.get("ic_prev")), "reverse": bool(r["reverse"]),
                                    "reverse2": bool(r.get("reverse2", False)), "fading": bool(r["fading"])} for _, r in df[df["weight"] != 0].iterrows()],
                      "unused_strong": [str(x) for x in df.loc[df["unused_strong"], "factor"]]}
    return _jsonable({"version": inp.get("version"), "data_last": inp.get("data_last"), "built_at": inp.get("built_at"), "synthetic": bool(inp.get("synthetic")),
                      "status": {"lamp": vs.get("lamp"), "title": vs.get("title"), "research": vs.get("research"), "forward": vs.get("forward"), "recent": vs.get("recent")},
                      "forward_summary": fs.reset_index().to_dict("records") if fs is not None and len(fs) else [],
                      "windows": inp.get("wins") or {}, "portfolio_pick": {k: v for k, v in (inp.get("pick") or {}).items() if k != "weights"},
                      "factors": fac, "shadow_models": (inp.get("watch") or {}).get("rows") or [], "horizons": inp.get("horizons") or {},
                      "live": {k: v for k, v in (inp.get("live") or {}).items() if not k.startswith("_")},
                      "factor_ref": {h: df[["factor", "weight", "t_all", "t_1y"] + [c for c in ("ic_3m", "n_3m", "ic_live", "n_live") if c in df]
                                           + ["cat"]].to_dict("records") for h, df in (inp.get("factor_ref") or {}).items()
                                     if isinstance(df, pd.DataFrame) and len(df)},
                      "crashes": {"summary": crash_summary(inp.get("crashes")),
                                  "rows": inp["crashes"].drop(columns=["高點", "低點", "回到前高"], errors="ignore").to_dict("records")
                                  if inp.get("crashes") is not None and len(inp["crashes"]) else []},
                      "strategy_vs_bench": inp["bench_windows"].to_dict("records") if inp.get("bench_windows") is not None and len(inp["bench_windows"]) else [],
                      "coverage_in_pool": inp["coverage"].to_dict("records") if inp.get("coverage") is not None and len(inp["coverage"]) else [],
                      "entry": {h: {"decision": d.get("decision"), "table": d["table"].to_dict("records"),
                                    "ci": d["ci"].to_dict("records") if isinstance(d.get("ci"), pd.DataFrame) else [],
                                    "forward_lists": (d.get("forward") or {}).get("n_lists")}
                                for h, d in (inp.get("entry") or {}).items() if isinstance(d, dict) and isinstance(d.get("table"), pd.DataFrame)},
                      "schedule": inp.get("schedule") or {}, "r349": inp.get("r349") or {}, "loop": inp.get("loop") or {},
                      "formal_counts": inp["formal_counts"].to_dict("records") if isinstance(inp.get("formal_counts"), pd.DataFrame) else [],
                      "quote_metrics": inp.get("quote_metrics") or {},
                      "diagnostics": dx, "rules": "改動模型前：預先宣告規則 → 未用過期間檢驗 → 影子模型前瞻 ≥120 個交易日 → 通過門檻"})


# ------------------------------------------------------------------------------------------ v3.49.2 換股排程與 3.49.x 摘要
def schedule_info(B, ds: dict | None = None, events: list | None = None) -> dict:
    """資料日與換股（訊號）日分開列：換股日每 5 個交易日一次，落後資料日 0～4 天屬正常；超過 4 天或倒退才是問題。"""
    from .loop import trading_days
    data = str(pd.Timestamp(B.days[-1]).date())
    sig = str(pd.Timestamp(B.sig_dates[-1]).date())
    try:
        lag = max(0, len(trading_days(sig, data)) - 1)
    except Exception:  # noqa: BLE001
        lag = int(np.busday_count(sig, data))
    now = (ds or {}).get("signal_regress")
    ev = [{**e, **({"resolved": not now and sig > str(e.get("newest_logged") or "")} if e.get("type") == "regress" else {})} for e in (events or [])][-10:]      # v3.52.0 之後又正常出過更新的名單，就不再算「優先處理」
    return {"data": data, "signal": sig, "lag": int(lag), "ok": bool(lag <= 4), "events": ev, "regress_now": now, "first_signal": str(pd.Timestamp(B.sig_dates[0]).date()),
            "n_signals": int(len(B.sig_dates))}


def r349_brief(r: dict) -> dict:
    """R2′ 影子線（3.49.x）：資料契約、族權重、月度 IC、前瞻成績。只摘要，不重算。"""
    if not r:
        return {}
    con = [{"item": c.get("name", c.get("item", "")), "ok": bool(c.get("ok")), "text": str(c.get("text", ""))[:160]} for c in r.get("contract") or []]
    wt = r.get("weights") or {}
    fs = r.get("forward_stats") or {}
    return {"asof": r.get("asof"), "halt": r.get("halt"), "contract": con, "weights_state": wt.get("state"),
            "weights": wt.get("weights") or {}, "weights_why": wt.get("why"), "ic_monthly": list(r.get("ic_monthly") or [])[-12:],
            "picks": [x.get("ticker") for x in r.get("picks") or []],
            "weight_diag": {k: v for k, v in __import__("kosto.r349", fromlist=["weight_diag"]).weight_diag(r.get("weights_history")).items()
                            if k != "rows"},
            "forward": {"n": fs.get("n"), "mean_net": fs.get("mean_net")}}


def loop_brief(lp: dict, chain: list | None = None) -> dict:
    """實績閉環（3.49.1 起）：燈號、封存鏈、成績榜、提案。"""
    if not lp:
        return {"chain_n": len(chain or [])}
    hb = lp.get("heartbeat") or {}
    bd = lp.get("board") or {}
    return {"light": hb.get("light"), "items": hb.get("items") or [], "stale": {k: v for k, v in (hb.get("stale") or {}).items() if k != "first"},
            "chain_n": len(chain or []), "role": lp.get("role"), "seal": lp.get("seal") or {},
            "board": {"rows": bd.get("rows") or [], "r2_nav": bd.get("r2_nav"), "b0_nav": bd.get("b0_nav"), "diff_days": len(bd.get("diff") or [])},
            "proposals": [{k: x.get(k) for k in ("id", "kind", "title", "why", "signed")} for x in lp.get("proposals") or []],
            "registry": lp.get("registry") or {}}


# ------------------------------------------------------------------------------------------ v3.41 母池內的因子覆蓋率
def pool_coverage(B, pools: dict, weights: dict, n_sig: int = 50) -> pd.DataFrame:
    """pools＝{h: (rule, size)}、weights＝{h: {因子: 權重}} → 每個期間「有權重的因子」在模型母池裡最近 n_sig 個換股日的覆蓋率（上市／上櫃分開）。
    資料包的 coverage 是全市場（含很小、很冷門的股票）；模型只在母池裡選股，母池內的覆蓋率才影響名單。"""
    U, RK = B.a.get("U"), B.a.get("RANKS")
    if U is None or RK is None:
        return pd.DataFrame()
    fs = list(B.factors)
    rules = list(B.meta.get("rules") or [])
    boards = np.array([str(x).upper() for x in (B.meta.get("boards") or [""] * U.shape[1])])
    cov_all = B.meta.get("coverage") or {}
    zh = dict(zip(fs, B.meta.get("factor_zh") or fs))
    S = U.shape[0]
    ks = np.arange(max(0, S - n_sig), S)
    rows = []
    for h, (rule, size) in pools.items():
        if rule not in rules:
            continue
        rk = RK[rules.index(rule)]
        mem = (rk[ks] >= 1) & (rk[ks] <= int(size))                           # [k, N]
        for f, w in sorted((weights.get(h) or {}).items(), key=lambda x: -abs(x[1])):
            if f not in fs or abs(w) < 1e-6:
                continue
            ok = U[ks, :, fs.index(f)] > 0
            r = {"期間": HZ.get(h, h), "h": h, "factor": f, "中文": zh.get(f, f), "weight": float(w),
                 "pool": float(ok[mem].mean()) if mem.any() else np.nan, "all": _f(cov_all.get(f))}
            for b_, lab in (("TWSE", "上市"), ("TPEX", "上櫃")):
                m = mem & (boards == b_)[None, :]
                r[lab] = float(ok[m].mean()) if m.any() else np.nan
            rows.append(r)
    return pd.DataFrame(rows)
