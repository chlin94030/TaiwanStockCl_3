"""v3.49.9 研究短評：每一檔名單寫成分析師看得懂的四段——為什麼選它、支持的數字、反方怎麼說、什麼情況算看錯。
全部由資料包裡的數字依規則產生，沒有引用外部觀點，也不給目標價。缺資料就不寫那一句，不用形容詞補。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .plates import family_of, ok


def _last(a) -> float:
    a = np.asarray(a, float)
    k = np.flatnonzero(np.isfinite(a))
    return float(a[k[-1]]) if len(k) else float("nan")


def _pos(a) -> float:
    """最新值在自己過去兩年裡的位置（0～1）。"""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    return float((a <= a[-1]).mean()) if len(a) >= 120 else float("nan")


def numbers(B, j: int) -> dict:
    """一檔股票的底稿數字。"""
    a, o = B.a, {}
    c = pd.Series(np.asarray(a["Q_C"][:, j], float) * 1.0)
    from .ta import adjust_factor
    k = adjust_factor(c.to_numpy(float), np.asarray(a["Q_RF"][:, j], float)) if "Q_RF" in a else np.ones(len(c))        # v3.50.0 更正：Q_RF 是參考價，不是還原係數。3.49.9 把價格乘上參考價＝價格的平方，漲幅、離均線、離高點、波動全部錯
    adj = (c * k).ffill()                                                                                                 # 最新一天的係數是 1，所以均線就是今天看得到的價位
    o["close"] = _last(c)
    for n in (20, 60, 240):
        m = adj.rolling(n, min_periods=int(n * .8)).mean().iloc[-1]
        o[f"ma{n}"], o[f"d{n}"] = float(m), float(adj.iloc[-1] / m - 1) if ok(m) and m > 0 else float("nan")
    o["r20"] = float(adj.iloc[-1] / adj.iloc[-21] - 1) if len(adj) > 21 else float("nan")
    o["r120"] = float(adj.iloc[-1] / adj.iloc[-121] - 1) if len(adj) > 121 else float("nan")
    o["high"] = float(adj.iloc[-1] / adj.iloc[-252:].max() - 1)
    r = adj.pct_change(fill_method=None).iloc[-60:]
    o["vol"] = float(r.std() * np.sqrt(245))
    if "REV_M" in a:
        v = np.asarray(a["REV_M"][:, j], float)
        yy = np.array([v[k] / v[k - 12] - 1 if k >= 12 and ok(v[k]) and ok(v[k - 12]) and v[k - 12] > 0 else np.nan for k in range(len(v))])
        k = np.flatnonzero(np.isfinite(yy))
        if len(k):
            o["ym"], o["yoy"] = int(B.meta["rev_ym"][k[-1]]), float(yy[k[-1]])
            e = k[-1]
            if e >= 14 and np.isfinite(v[e - 2: e + 1]).all() and np.isfinite(v[e - 14: e - 11]).all() and v[e - 14: e - 11].sum() > 0:
                o["yoy3"] = float(v[e - 2: e + 1].sum() / v[e - 14: e - 11].sum() - 1)
            n = 0
            while e - n >= 0 and ok(yy[e - n]) and yy[e - n] > 0:
                n += 1
            o["streak"] = n
            o["yoy_hist"] = [(int(B.meta["rev_ym"][q]), float(yy[q])) for q in k[-12:]]
    for nm, k in (("pe", "Q_PE"), ("pb", "Q_PB"), ("dy", "Q_DY")):
        if k in a:
            x = np.asarray(a[k][:, j], float)
            x = np.where(x > 0, x, np.nan)
            o[nm], o[nm + "_pos"] = _last(x[-5:]), _pos(x)
    vol = np.asarray(a["Q_V"][:, j], float)
    v20 = np.nansum(vol[-20:])
    for nm, k in (("fi", "Q_FI"), ("tr", "Q_TR")):
        if k in a and v20 > 0:
            o[nm] = float(np.nansum(np.asarray(a[k][-20:, j], float)) / v20)
    if "Q_MB" in a:
        mb = np.asarray(a["Q_MB"][:, j], float)
        if ok(_last(mb[-3:])) and ok(mb[-21]) and mb[-21] > 0:
            o["mb"] = float(_last(mb[-3:]) / mb[-21] - 1)
    if "DAY_AMT" in a:
        q = np.asarray(a["DAY_AMT"][-20:, j], float)
        o["amt"] = float(q[np.isfinite(q)].mean()) if np.isfinite(q).any() else float("nan")             # 停牌或下市：沒有成交就不寫，不能跳警告
    o["spark"] = adj.iloc[-120:].to_numpy(float)
    o["ma60s"] = adj.rolling(60, min_periods=48).mean().iloc[-120:].to_numpy(float)
    return o


p0 = lambda x: f"{x:+.0%}".replace("+0%", "0%").replace("-0%", "0%")                                      # noqa: E731
_u = lambda x: f"{abs(x):.0%}"                                                                            # noqa: E731


def next_events(B, day: pd.Timestamp, ticker: str) -> dict:
    """下一個月營收與下一次財報的最晚公布日（用法定期限；公司可以更早公布）。"""
    from .extra import report_due
    from .sources.official import INSURERS, revenue_due
    day = pd.Timestamp(day).normalize()
    last = max((int(x) for x in B.meta.get("rev_ym") or []), default=0)
    m = pd.Period(year=last // 100, month=last % 100, freq="M") + 1 if last else day.to_period("M") - 1
    while revenue_due(m.year * 100 + m.month, ticker in INSURERS) < day:
        m += 1
    i = next((k for k, t in enumerate(B.tickers) if str(t) == ticker), None)
    nm, sec = (str((B.meta.get(n) or [""] * len(B.tickers))[i]) if i is not None else "" for n in ("names", "sectors"))
    who = "金控" if ticker.startswith("288") or ticker in ("2890", "2891", "2892", "5880") else "金融或KY" if "金融" in sec or "KY" in nm else "一般"
    roll = pd.offsets.BDay(0).rollforward                                                               # 期限遇週末順延到週一（證交所公告的實際截止日就是這樣）
    q = [(roll(report_due(y, s)[who]), y, s) for y in (day.year - 1, day.year) for s in (1, 2, 3, 4) if roll(report_due(y, s)[who]) >= day]
    d, y, s = min(q)
    return {"rev_ym": m.year * 100 + m.month, "rev_due": roll(revenue_due(m.year * 100 + m.month, ticker in INSURERS)), "rep": f"{y} 年第 {s} 季財報" if s < 4 else f"{y} 年報", "rep_due": d}


def write(x: dict, ex: dict, k: int, hold: int, ev: dict | None = None) -> dict:
    """x＝numbers()；ex＝frontpage.explain() 的一列；k＝名單檔數；hold＝續抱門檻名次。"""
    fam: dict[str, float] = {}
    for d in ex["detail"]:
        fam[family_of(d["factor"])] = fam.get(family_of(d["factor"]), 0.0) + float(d["contrib"])
    top = [n for n, v in sorted(fam.items(), key=lambda q: -q[1]) if v > 0][:2]
    bits = []
    for n in top:
        if n == "營收":
            if ok(x.get("yoy3")) and x["yoy3"] > 0:
                bits.append(f"近三個月營收比去年同期多 {_u(x['yoy3'])}" + (f"，已連續 {x['streak']} 個月成長" if x.get("streak", 0) >= 3 else ""))
            elif ok(x.get("yoy")):
                bits.append(f"{x['ym'] % 100} 月營收年增 {p0(x['yoy'])}，在同業裡排前面")
        elif n == "動能":
            if ok(x.get("high")) and x["high"] >= -.03:
                bits.append("股價就在一年高點附近" + (f"，半年漲了 {_u(x['r120'])}" if ok(x.get("r120")) and x["r120"] > .05 else ""))
            elif ok(x.get("r120")):
                bits.append(f"半年{'漲' if x['r120'] >= 0 else '跌'}了 {_u(x['r120'])}，比多數同池股票強")
        elif n == "估值獲利" and ok(x.get("pe")):
            bits.append(f"本益比 {x['pe']:.1f} 倍" + (f"，落在自己兩年來的{'低' if x['pe_pos'] <= .35 else '中間' if x['pe_pos'] <= .7 else '高'}檔" if ok(x.get("pe_pos")) else ""))
        elif n == "籌碼":
            f = max((("外資", x.get("fi")), ("投信", x.get("tr"))), key=lambda q: q[1] if ok(q[1]) else -9)
            bits.append(f"{f[0]}近 20 日買超占成交量 {_u(f[1])}" if ok(f[1]) and f[1] > .01 else "融資與籌碼的條件比同池乾淨")
        elif n == "規模與波動":
            bits.append("規模大、走勢相對穩" if ok(x.get("vol")) and x["vol"] < .45 else "規模與波動的條件在同池偏前")
    th = ("模型選它，主要看" + "和".join(top) + "：" + "；".join(bits) + "。") if top and bits else "沒有哪一族特別突出，是幾項條件都不差湊出來的名次。"
    num = []
    if ok(x.get("yoy")):
        num.append(f"{x['ym'] // 100}/{x['ym'] % 100:02d} 營收年增 {p0(x['yoy'])}" + (f"（三個月合計 {p0(x['yoy3'])}）" if ok(x.get("yoy3")) else ""))
    if ok(x.get("pe")):
        num.append(f"本益比 {x['pe']:.1f} 倍" + (f"、股價淨值比 {x['pb']:.1f} 倍" if ok(x.get("pb")) else ""))
    if ok(x.get("d60")):
        num.append(f"離季線 {p0(x['d60'])}" + (f"、離年線 {p0(x['d240'])}" if ok(x.get("d240")) else ""))
    fl = [f"{z}{'買' if x[q] > 0 else '賣'}超 {_u(x[q])}" for q, z in (("fi", "外資"), ("tr", "投信")) if ok(x.get(q)) and abs(x[q]) >= .01]
    if fl:
        num.append("20 日" + "、".join(fl) + "（占成交量）")
    con = []
    if ok(x.get("pe_pos")) and x["pe_pos"] >= .85:
        con.append((3, f"本益比比自己過去兩年 {x['pe_pos']:.0%} 的日子都高，好消息可能已經在價格裡"))
    if ok(x.get("d240")) and x["d240"] >= .4:
        con.append((3, f"離年線 {p0(x['d240'])}，跑得太前面，回檔通常也深"))
    if ok(x.get("yoy")) and ok(x.get("yoy3")) and 0 <= x["yoy"] < x["yoy3"] - .1:
        con.append((2.6, f"最近一個月營收年增掉到 {p0(x['yoy'])}，比三個月平均慢"))
    if ok(x.get("yoy")) and x["yoy"] < 0:
        con.append((3.2, f"最近一個月營收比去年同期少 {_u(x['yoy'])}"))
    if ok(x.get("r20")) and x["r20"] >= .25:
        con.append((2.4, f"一個月已經漲了 {_u(x['r20'])}，現在買是追價"))
    if ok(x.get("mb")) and x["mb"] >= .15:
        con.append((2.2, f"融資 20 天增加 {_u(x['mb'])}，短線客變多"))
    if ok(x.get("fi")) and x["fi"] <= -.08:
        con.append((2.3, f"外資近 20 日賣超占成交量 {_u(x['fi'])}"))
    if ok(x.get("vol")) and x["vol"] >= .55:
        con.append((2, f"年化波動 {x['vol']:.0%}" + (f"，是 0050 的 {x['vol'] / x['bvol']:.1f} 倍" if ok(x.get("bvol")) and x["bvol"] > 0 else "") + "，部位要小"))
    if ok(x.get("amt")) and x["amt"] < 5e7:
        con.append((2.1, f"20 日均成交只有 {x['amt'] / 1e8:.2f} 億元，進出都會推動價格"))
    if not con and ex.get("minus"):
        con.append((1, f"分數裡扣最多的是「{ex['minus']['zh'].split('(')[0].split('（')[0]}」"))
    con = [t for _, t in sorted(con, key=lambda q: -q[0])[:2]] or ["目前沒有明顯的反向訊號，但這不代表風險小"]
    bad = [f"模型名次跌出前 {hold} 名（換股日檢查）"]
    if ok(x.get("ma60")) and ok(x.get("d60")):
        bad.append(f"收盤跌破季線 {x['ma60']:,.1f} 元" if x["d60"] > 0 else f"三週內站不回季線 {x['ma60']:,.1f} 元")
    if ev:
        bad.append(f"{ev['rev_ym'] % 100} 月營收年增{'轉負' if not ok(x.get('yoy')) or x['yoy'] > 0 else '繼續為負'}（最晚 {ev['rev_due']:%m/%d} 公布）")
    if ex.get("state") == "未入選":                                                                       # 名單以外的股票：說明為什麼沒選、什麼情況會改看法
        low = [n for n, v in sorted(fam.items(), key=lambda q: q[1]) if v < 0][:2]
        if ex.get("why"):
            th = f"模型這次不排它的名次，因為：{ex['why']}。條件解除以後才會重新評分。"
        elif not ex.get("rank"):
            th = "它不在模型的股票池裡（規模或成交量不夠），模型沒有評分；下面只列公開數字。"
        else:
            th = f"模型排第 {ex['rank']} 名，名單只收前 {k} 名，所以沒有選它。" + (f"拿到分數的是{'和'.join(top)}" + (f"：{'；'.join(bits)}" if bits else "") + "。" if top else "") + (f"拉低名次的是{'和'.join(low)}。" if low else "")
        bad = [f"模型名次進到前 {k} 名（換股日檢查）"] if ex.get("rank") else [f"風控條件解除（{ex['why']}）"] if ex.get("why") else ["進到模型的股票池（規模與 20 日均成交達標）"]
        if ok(x.get("ma60")) and ok(x.get("d60")):
            bad.append(f"收盤站回季線 {x['ma60']:,.1f} 元" if x["d60"] <= 0 else f"拉回時守住季線 {x['ma60']:,.1f} 元")
        if ev and ok(x.get("yoy")):
            bad.append(f"{ev['rev_ym'] % 100} 月營收年增{'轉正' if x['yoy'] <= 0 else '沒有放慢'}（最晚 {ev['rev_due']:%m/%d} 公布）")
    return {"thesis": th, "numbers": num, "con": con, "wrong": bad, "families": fam, "next": f"{ev['rev_ym'] % 100} 月營收最晚 {ev['rev_due']:%m/%d}；{ev['rep']}最晚 {ev['rep_due']:%Y/%m/%d}" if ev else ""}
