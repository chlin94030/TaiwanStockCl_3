"""v3.49.8 研究用候選因子（RC15 第 3、7、9 頁；3.49.8 規格 2.3）。另外存（X1_U），不放進正式模型的因子表，B0 選不到；只給已登錄的探索線與對照實驗用。

集保大戶（週資料）
  資料日是每週最後一個營業日，集保所在週末公布 → 資料日＋3 個日曆日之後的第一個交易日才可用（KOSTO 自己從 2026-12-24 起另記真正收到的時間）。
  限制：持股級距只看得到「多少張以上的帳戶」，分不出是公司派、外資保管帳戶、ETF、還是公司庫藏；配股、減資會讓帳戶跨級距。所以叫「集中度」，不叫「主力」。
同業內估值  益本比、淨值比、殖利率減掉同一官方產業當天的中位數；虧損（財報佐證）與負淨值排最後，未報、原因不明＝缺值。
獲利品質    毛利率、營業利益率比去年同季的變化；最近兩季營業利益和淨利有多接近（本業賺的才算）。金融業沒有毛利 → 缺值。資料庫沒有現金流量表，所以沒有現金流因子。
零成本候選  v3.50.0（另一份審查第 2.2 節 M04～M08）：只用現有的開高低收、成交額、月營收。方向在看到結果之前寫死；只做「扣掉既有因子之後還剩多少」的檢定，不進 B0。
投信擁擠    投信 60 日買超占股本，扣掉動能能解釋的部分；前一成＝擁擠旗標（尾端風險，不是加分）。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NAMES = {"h_big1000_4w": "千張以上持股比例 4 週變化", "h_big400_4w": "四百張以上持股比例 4 週變化", "h_retail_4w": "五十張以下持股比例 4 週下降", "h_holders_4w": "股東人數 4 週減少率",
         "h_conc": "持股集中度變化（四項平均）", "h_conc_res": "持股集中度變化（扣掉動能、法人、規模）", "v_ep_ind": "益本比（同業內）", "v_bp_ind": "淨值股價比（同業內）", "v_dy_ind": "殖利率（同業內）",
         "q_gm_yoy": "毛利率年變化", "q_om_yoy": "營業利益率年變化", "q_core": "本業獲利接近度（兩季）", "x_crowd": "投信擁擠（扣掉動能）",
         "n_smooth": "上漲夠不夠連續（資訊離散度，已改正跌勢的方向）", "n_overnight": "隔夜報酬 20 日（反向）", "n_intraday": "日內報酬 20 日", "n_illiq": "成交衝擊（Amihud 非流動性 60 日）", "n_turncv": "週轉率忽高忽低（60 日變異係數，反向）",
         "n_accel_ind": "營收加速減同業中位數", "n_surp_calm": "營收驚喜 × 沒有暴漲"}
NEW_350 = ("n_smooth", "n_overnight", "n_intraday", "n_illiq", "n_turncv", "n_accel_ind", "n_surp_calm")
LAG_DAYS, WEEKS, STALE = 3, 4, 14
MIN_COVER = 0.60                                                      # 覆蓋不到六成的期別不產生排名


def pct_rows(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    from .universe import _pct
    return _pct(x, m)


def weekly(P) -> dict:
    """集保週資料 → 每個交易日「當時已公布」的本週值與四週前的值。沒有資料＝全部缺值。
    v3.54.0（RC20 6.1）：同一週同一檔有兩版時，過去看到的是第一版；後來的修訂只從「收到的下一個交易日」起生效，不回頭改掉以前的快照。
    庫裡沒有收到時間的舊資料照資料日加 LAG_DAYS；同一鍵重複而且沒有時間 → 用最早那一筆（最後一筆是哪天來的沒有證據）。"""
    f = getattr(P, "holders_raw", None)
    D, N = len(P.dates), len(P.tickers)
    cols = ("big1000", "big400", "retail50", "holders")
    out = {c: (np.full((D, N), np.nan), np.full((D, N), np.nan)) for c in cols}
    weeks, n_rev = pd.DatetimeIndex([]), 0
    if f is not None and len(f):
        dates, tix = pd.DatetimeIndex(P.dates), {str(t): j for j, t in enumerate(P.tickers)}
        base = f.drop_duplicates(["date", "ticker"], keep="first").copy()
        ver = getattr(P, "holders_ver", None)
        first, revs = None, []
        if ver is not None and len(ver):
            ver = ver.assign(date=pd.to_datetime(ver["date"]), ticker=ver["ticker"].astype(str)).sort_values("version", kind="stable")
            two = ver[ver.duplicated(["date", "ticker"], keep=False)]                                          # 只有真的被改過的那幾筆才需要還原初版
            first = two.drop_duplicates(["date", "ticker"], keep="first").set_index(["date", "ticker"])
            base = base.assign(date=pd.to_datetime(base["date"]), ticker=base["ticker"].astype(str)).set_index(["date", "ticker"])
            both = base.index.intersection(first.index)
            for c in cols:                                                                                  # 庫裡那一份可能已經被改成新版：初版照第一次收到的內容
                if c in first and c in base:
                    base.loc[both, c] = first.loc[both, c].to_numpy(float)
            base = base.reset_index()
            again = ver[ver.duplicated(["date", "ticker"], keep="first") & (ver["first_seen"].astype(str) != "")]
            seen = pd.to_datetime(again["first_seen"], utc=True, errors="coerce").dt.tz_convert("Asia/Taipei").dt.tz_localize(None).dt.normalize()
            revs = [(d, t, s, r) for d, t, s, r in zip(again["date"], again["ticker"], seen, again.to_dict("records")) if pd.notna(s) and t in tix]
        w0 = {c: base.pivot(index="date", columns="ticker", values=c).reindex(columns=[str(t) for t in P.tickers]).sort_index() for c in cols if c in base}
        weeks = pd.DatetimeIndex(next(iter(w0.values())).index)
        use = np.searchsorted(weeks + pd.Timedelta(days=LAG_DAYS), dates, side="right") - 1                  # 當時已公布的最近一週
        k = np.clip(use, 0, None)
        ok = (use >= 0) & (np.where(use >= 0, (dates - weeks[k]).days, 10**6) <= STALE)
        old = np.searchsorted(weeks, weeks[k] - pd.Timedelta(days=7 * WEEKS - 3), side="right") - 1
        g = ok & (old >= 0) & ((weeks[k] - weeks[np.clip(old, 0, None)]).days <= 7 * WEEKS + 10)
        for c, w in w0.items():
            v = w.to_numpy(float)
            out[c][0][ok], out[c][1][g] = v[use[ok]], v[old[g]]
        wk = {d: i for i, d in enumerate(weeks)}
        for d, t, s, r in revs:                                                                             # 依版次由舊到新；每一版只蓋掉「收到之後」的交易日
            i, a0 = wk.get(pd.Timestamp(d)), int(np.searchsorted(dates, s, side="right"))
            if i is None or a0 >= D:
                continue
            n_rev += 1
            for c in cols:
                if c in r and pd.notna(r[c]):
                    for slot, idx, m in ((0, use, ok), (1, old, g)):
                        z = np.where(m[a0:] & (idx[a0:] == i))[0] + a0
                        out[c][slot][z, tix[t]] = float(r[c])
    return {"v": out, "weeks": weeks, "revisions": n_rev}


def residual(y: np.ndarray, X: list, m: np.ndarray) -> np.ndarray:
    """每一期的橫斷面：y 對 X（都先轉百分位）做迴歸取殘差。只在 y 與 X 都有值的股票上估。"""
    out = np.full(y.shape, np.nan)
    for i in range(len(y)):
        ok = m[i] & np.isfinite(y[i])
        for x in X:
            ok &= np.isfinite(x[i])
        if ok.sum() < 30:
            continue
        A = np.column_stack([np.ones(ok.sum())] + [x[i, ok] for x in X])
        b, *_ = np.linalg.lstsq(A, y[i, ok], rcond=None)
        out[i, ok] = y[i, ok] - A @ b
    return out


def industry_rel(x: np.ndarray, sector: np.ndarray, m: np.ndarray, min_n: int = 5) -> np.ndarray:
    """減掉同產業當天的中位數（至少 min_n 檔有值；產業不明＝缺值）。"""
    out = np.full(x.shape, np.nan)
    for s in pd.unique(sector):
        if s in ("NA", "", "nan"):
            continue
        j = np.flatnonzero(sector == s)
        g = np.where(m[:, j], x[:, j], np.nan)
        n = np.isfinite(g).sum(1)
        med = pd.DataFrame(g).median(axis=1).to_numpy()
        out[:, j] = np.where(n[:, None] >= min_n, g - med[:, None], np.nan)
    return out


def report_due(y: int, s: int) -> dict:
    """財報期限。一般公司 5/15、8/14、11/14、次年 3/31；金控 5/30、8/31、11/29；其他金融保險業與第一上市（KY）只有第二季不同（8/31）。
    https://money.udn.com/money/story/5607/9668302　https://wantrich.chinatimes.com/news/20261102900497-420101"""
    g = {1: f"{y}-05-15", 2: f"{y}-08-14", 3: f"{y}-11-14", 4: f"{y + 1}-03-31"}[s]
    h = {1: f"{y}-05-30", 2: f"{y}-08-31", 3: f"{y}-11-29", 4: f"{y + 1}-03-31"}[s]
    late = f"{y}-08-31" if s == 2 else g
    return {"一般": pd.Timestamp(g), "金控": pd.Timestamp(h), "金融或KY": pd.Timestamp(late)}


def company_kind(P) -> np.ndarray:
    tk = np.array([str(t) for t in P.tickers])
    if getattr(P, "info", None) is None:
        return np.array(["一般"] * len(tk), dtype=object)
    nm = P.info["name"].astype(str).reindex(P.tickers).fillna("").to_numpy() if "name" in P.info else np.array([""] * len(tk))
    sec = P.info["sector"].astype(str).reindex(P.tickers).fillna("").to_numpy() if "sector" in P.info else np.array([""] * len(tk))
    hold = np.array([t.startswith("288") or t in ("2890", "2891", "2892", "5880") for t in tk])
    return np.where(hold, "金控", np.where(np.array(["金融" in s or "KY" in n for s, n in zip(sec, nm)]), "金融或KY", "一般"))


def quarterly(P, sig_idx) -> dict:
    """單季毛利率、營業利益率、本業占比（最近兩季合計）及其年變化；依法定申報期限後才可用。"""
    S, N = len(sig_idx), len(P.tickers)
    none = {k: np.full((S, N), np.nan) for k in ("q_gm_yoy", "q_om_yoy", "q_core")}
    f = getattr(P, "fin", None)
    if f is None or f.empty:
        return none
    tk = [str(t) for t in P.tickers]
    q = {}
    for c in ("revenue", "gross", "op", "net"):
        if c not in f:
            return none
        w = f.drop_duplicates(["ticker", "yq"], keep="last").pivot(index="yq", columns="ticker", values=c).reindex(columns=tk).sort_index().astype(float)
        d = w.copy()
        for k in w.index:
            if k % 10 > 1:
                d.loc[k] = w.loc[k] - w.loc[k - 1] if (k - 1) in w.index else np.nan
        q[c] = d
    ix = q["revenue"].index
    rev = q["revenue"].where(q["revenue"] > 0)
    gm, om = q["gross"] / rev, q["op"] / rev
    prev = lambda t: pd.DataFrame({k: t.loc[k - 10] if (k - 10) in t.index else pd.Series(np.nan, index=t.columns) for k in t.index}).T                       # noqa: E731
    seq = np.array([k // 10 * 4 + k % 10 for k in ix])
    two = np.r_[False, np.diff(seq) == 1] if len(ix) else np.zeros(0, bool)                                                                                  # v3.50.0：兩季要連續，中間缺一季就不算（RC16 P0-08）
    net2, op2 = (q[c].rolling(2, min_periods=2).sum().mul(np.where(two, 1.0, np.nan), axis=0) for c in ("net", "op"))
    core = (op2 / net2.where(net2 > 0)).clip(-1, 1.5)
    core = 1 - (core - 1).abs()                                                                                                                              # 本業獲利≈淨利最好；靠業外或本業虧損都扣分
    tab = {"q_gm_yoy": gm - prev(gm), "q_om_yoy": om - prev(om), "q_core": core}
    out = {k: v.copy() for k, v in none.items()}
    day = P.dates[np.asarray(sig_idx)]
    kind = company_kind(P)
    from .panel import day_after_deadline
    for k in ix:
        y, s = divmod(int(k), 10)
        for who, due in report_due(y, s).items():                                                # v3.49.9：金控、金融保險業、第一上市（KY）的期限比較晚
            m = kind == who
            if not m.any():
                continue
            ok = day_after_deadline(P.dates, due)
            r = np.flatnonzero((day >= ok) & (day <= due + pd.Timedelta(days=200)))
            for nm, t in tab.items():
                v = np.where(m, t.loc[k].to_numpy(float), np.nan)
                out[nm][r] = np.where(np.isfinite(v), v, out[nm][r])
    return out


def cheap(P, ctx, q, elig, sec) -> dict:
    """v3.50.0 零新增資料的候選（方向寫死，數值越大越好）。
    n_smooth    120 日到 20 日前這段，上漲天數比例 − 下跌天數比例。審查文件寫 −sign(報酬)×(跌%−漲%)，對下跌的股票會把「連續小跌」給高分；這裡改成有方向的連續性，漲得平順最高、跌得平順最低（Da、Gurun、Warachka 2014）。
    n_overnight −Σln(1＋隔夜報酬)，20 日；n_intraday Σln(1＋日內報酬)，20 日。還原參考價的跳空，除權息不算；任何一天沒有成交就少算那一天，至少 18 天。
    n_illiq     mean(|日報酬| ÷ 成交額)，60 日，至少 50 天；取自然對數。方向＋（Amihud 2002 的流動性溢酬），和規模一起看。
    n_turncv    −(週轉率標準差 ÷ 平均)，60 日，至少 50 天。
    n_accel_ind 營收加速（近 3 月年增 − 近 12 月年增）減同官方產業中位數（≥5 檔，產業用今天的分類 → 歷史有前視）。
    n_surp_calm 營收驚喜百分位 × 近 20 日沒有暴漲百分位（檢定時另外扣掉兩個單項）。"""
    from .factors import REGISTRY
    trad = P["tradable"].to_numpy(bool)
    ret = np.where(trad, P["ret"].to_numpy(float), np.nan)
    nan0 = lambda x: pd.DataFrame(x)                                                                                                                         # noqa: E731
    f = {}
    up = nan0(np.where(np.isfinite(ret), np.sign(ret), np.nan)).shift(20).rolling(100, min_periods=80).mean()
    f["n_smooth"] = up.to_numpy()[q]
    with np.errstate(invalid="ignore", divide="ignore"):
        on, dy = (np.log1p(np.where(trad & (np.abs(P[k].to_numpy(float)) < .5), P[k].to_numpy(float), np.nan)) for k in ("gap", "oc"))
        roll = lambda x: (nan0(x).rolling(20, min_periods=18).mean() * 20).to_numpy()[q]                                                                      # noqa: E731
        f["n_overnight"], f["n_intraday"] = -roll(on), roll(dy)
        amt = P["amount"].to_numpy(float)
        ill = nan0(np.where(trad & (amt > 0), np.abs(ret) / np.where(amt > 0, amt, np.nan) * 1e8, np.nan)).rolling(60, min_periods=50).mean().to_numpy()[q]
        f["n_illiq"] = np.log(np.where(ill > 0, ill, np.nan))
        sh = P["shares"].to_numpy(float)
        to = nan0(np.where(trad & (sh > 0), P["volume"].to_numpy(float) / np.where(sh > 0, sh, np.nan), np.nan)).rolling(60, min_periods=50)
        f["n_turncv"] = -(to.std(ddof=1) / to.mean()).to_numpy()[q]
    import copy

    from .factors import Ctx
    P2 = copy.copy(P)
    P2.rev_exact = True                                                                                                                                      # 用真正的申報期限
    c2 = Ctx(P2)
    g = lambda k: REGISTRY[k].func(c2).replace([np.inf, -np.inf], np.nan).to_numpy(float)[q]                                                                  # noqa: E731
    f["n_accel_ind"] = industry_rel(g("f_rev_accel"), sec, elig)
    f["n_surp_calm"] = pct_rows(g("f_rev_surprise"), elig) * pct_rows(g("t_max20"), elig)
    return f


def panel_arrays(P, ctx, sig_idx, elig, vstate, pe, pb) -> tuple[dict, dict]:
    """回傳 ({因子: [期, 檔]}, 說明)。elig＝母池資格；vstate＝b1c.value_state。"""
    from .b1c import LOSS, NEG, share_factor, worst_last
    q = np.asarray(sig_idx)
    W = weekly(P)
    f, v = {}, {k: (a[q], b[q]) for k, (a, b) in W["v"].items()}
    F, unk = share_factor(P)
    corp = (pd.DataFrame((np.diff(F, axis=0, prepend=F[:1]) != 0) | unk).rolling(5 * WEEKS + 10, min_periods=1).max().to_numpy() > 0)[q]                        # 期間內有配股或不明的公司行動：級距會位移，不比
    with np.errstate(invalid="ignore", divide="ignore"):
        f["h_big1000_4w"], f["h_big400_4w"] = (np.where(corp, np.nan, v[k][0] - v[k][1]) for k in ("big1000", "big400"))
        f["h_retail_4w"] = np.where(corp, np.nan, v["retail50"][1] - v["retail50"][0])
        f["h_holders_4w"] = np.where(corp, np.nan, 1 - v["holders"][0] / np.where(v["holders"][1] > 0, v["holders"][1], np.nan))
    pc = np.stack([pct_rows(f[k], elig) for k in ("h_big1000_4w", "h_big400_4w", "h_retail_4w", "h_holders_4w")])
    n = np.isfinite(pc).sum(0)
    h_n = n
    f["h_conc"] = np.where(n >= 3, np.nansum(np.nan_to_num(pc), axis=0) / np.maximum(n, 1), np.nan)
    g = lambda x: pct_rows(x.to_numpy(float)[q], elig)                                                                                                       # noqa: E731
    mom = [g(ctx.mom(20)), g(ctx.mom(120, 20))]
    size = g(P["mcap"].astype(float))
    inst = g(ctx.rsum("total", 60) / ctx.shares)
    f["h_conc_res"] = residual(f["h_conc"], [*mom, inst, size], elig)
    f["x_crowd"] = residual(g(ctx.rsum("trust", 60) / ctx.shares), mom, elig)
    sec = P.info["sector"].astype(str).reindex(P.tickers).fillna("NA").to_numpy() if P.info is not None else np.array(["NA"] * len(P.tickers))
    with np.errstate(invalid="ignore", divide="ignore"):
        ep, bp = np.where(vstate == 0, 1 / pe, np.nan), np.where(pb > 0, 1 / np.where(pb > 0, pb, np.nan), np.nan)
    f["v_ep_ind"] = worst_last(industry_rel(ep, sec, elig), vstate == LOSS)
    f["v_bp_ind"] = worst_last(industry_rel(bp, sec, elig), vstate == NEG)
    f["v_dy_ind"] = industry_rel(P["dy"].to_numpy(float)[q], sec, elig)
    f |= quarterly(P, q)
    f |= cheap(P, ctx, q, elig, sec)
    cov = {k: [float((np.isfinite(x[i]) & elig[i]).sum() / max(elig[i].sum(), 1)) for i in range(len(q))] for k, x in f.items()}
    for k, x in f.items():
        x[np.array(cov[k]) < MIN_COVER] = np.nan
    meta = {"names": NAMES, "holder_weeks": int(len(W["weeks"])), "holder_first": str(W["weeks"][0].date()) if len(W["weeks"]) else None, "holder_last": str(W["weeks"][-1].date()) if len(W["weeks"]) else None,
            "lag_days": LAG_DAYS, "conc_parts": {str(k): int(((h_n[-1] == k) & elig[-1]).sum()) for k in range(5)} if len(q) else {}, "cover_last": {k: c[-1] for k, c in cov.items()}, "cover_dates": {k: int((np.array(c) >= MIN_COVER).sum()) for k, c in cov.items()}, "dates": int(len(q)),
            "no_data": ["現金流量表（資料庫沒有）", "持有人身分（集保只公布級距）"]}
    return f, meta


def add_column(R, view, parts: list):
    """在母池檢視後面加一欄：parts＝[(研究因子名, 比重)]，每一項在母池內重新排名、缺值＝0（中性），加權平均。沒有任何可用期別 → None。"""
    from .optimize import PoolView
    from .r349 import rowpct
    B = R.B
    names = list(B.meta.get("x1_factors") or [])
    if "X1_U" not in B.a or any(p not in names for p, _ in parts):
        return None
    U, Z, live = B.a["X1_U"], [], 0
    tot = sum(w for _, w in parts)
    for i, z in enumerate(view.Z):
        c = np.zeros(len(z))
        for p, w in parts:
            u = U[i, view.members[i], names.index(p)].astype(float)
            m = u > 0
            if m.sum() >= 12:
                c += w / tot * np.where(m, np.nan_to_num(rowpct(np.where(m, u, np.nan), m), nan=.5) - .5, 0.0)
                live += 1
        Z.append(np.c_[z, c.astype(np.float32)])
    return PoolView(view.members, Z) if live else None
