"""v3.54.0 重新競爭的場地（RC20 第 4、5、7 節）：同一份資料、同一個母池、同一個逐單帳本，換的只有「怎麼打分數、什麼時候不買、投入多少、錢怎麼分」。

資料：修正基準 B1c 的輸入（缺檔＝未知、真正漲跌停、真正申報期限、延後賣出的標籤）＋集保與同業估值＋新訊號。B0 原來的資料包一個位元都不動。
標籤：開盤買到開盤賣的報酬，減去預估來回成本；還沒結清、或結清後不到一個換股週期（5 日）的，不准拿來估權重。
對照：B0R＝現行 B0 的權重在修正資料與這個帳本上重跑；CORE＝審查者的十因子核心；0050＝同一筆錢第一天買進。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import rc20_ledger as L
from . import rc20_weights as W
from .signals20 import HINDSIGHT, MACRO, SPEC, THEMES, theme_of

HK = {"short": 0, "mid": 1, "long": 2}
EMBARGO, REFIT = 5, 13
OVERLAY = ("OPEN.LEAGUE", "OPEN.FREE", "OPEN.ENS", "RC20.C1K1X0N0", "B0R")
HOLD = {"short": 2.5, "mid": 2.0, "long": 2.5}                        # 續抱門檻：前 20／16／20 名（和 B0 相同）


class Arena:
    def __init__(self, B, cfg: dict, res: dict, log=lambda *_: None, capital: float | None = None, cost: L.Cost = L.Cost()):
        from . import b1c
        from .research import Research
        from .tournament import base_params, variant_of
        self.fixed = b1c.available(B)
        self.B = B1 = b1c.make(B) if self.fixed else B
        self.R = Research(B1, cfg)
        self.R.max_views = 1
        self.cfg, self.log, self.cost = cfg, log, cost
        self.capital = float(capital or cfg["research"]["capital"])
        self.M = L.Market.of(B1)
        self.S, self.pos = self.R.S, self.M.pos
        self.start = self.R.first_oos
        self.K, self.step = int(cfg["research"]["top_k"]), int(cfg["research"]["signal_step"])
        self.H = {h: int(cfg["horizons"][h]["days"]) for h in W.HZ}
        self.pool = {h: (res["horizons"][h]["chosen_pool"]["rule"], int(res["horizons"][h]["chosen_pool"]["size"])) for h in W.HZ if h in res["horizons"]}
        self.var = {h: variant_of(self.R, h, base_params(cfg, h)) for h in self.pool}
        x1, n2 = list(B1.meta.get("x1_factors") or []), list(B1.meta.get("n20_factors") or [])
        self.cols = [*B1.factors, *x1, *n2, "X_postopen"]
        self.ix = {f: j for j, f in enumerate(self.cols)}
        self.nB = len(B1.factors)
        self.blocks = [B1.a["U"], *([B1.a["X1_U"]] if x1 and "X1_U" in B1.a else []), *([B1.a["N20_U"]] if n2 else [])]
        self.xs = {h: x_postopen(B1, self.M, self.H[h]) for h in self.pool if h != "long"}
        self.theme = np.array([theme_of(f) for f in self.cols])
        d = dict(zip(B1.factors, B1.meta["directions"]))
        self.prior = np.array([d.get(f, 1) for f in self.cols], float)
        for f, s in (("x_crowd", -1), ("f_size", 0)):
            if f in self.ix:
                self.prior[self.ix[f]] = s
        self.macro = np.asarray(B1.a["N20_MACRO"], float) if n2 else np.full((self.S, len(MACRO)), np.nan)
        self._z: dict = {}
        self._ic: dict = {}
        self._dtop = np.asarray(B1.a["DTOP"], bool)
        self.sector = np.asarray(B1.a["SECTOR"]) if "SECTOR" in B1.a else np.unique(np.array([str(s) for s in B1.meta["sectors"]]), return_inverse=True)[1]
        from .chain import cap_group
        g = [cap_group(t, s) for t, s in zip(B1.tickers, B1.meta["sectors"])]                            # v3.57.0 同產業上限（只有 R22 用到）：官方產業別把一大半電子股都寫成「電子工業」，改用產業鏈位置
        self.cap_ix = np.unique(np.array(g), return_inverse=True)[1]
        self.breaker_log: list = []

    # -------------------------------------------------------------- 資料
    def members(self, rule: str, size: int) -> list:
        rk = np.asarray(self.B.a["RANKS"][self.B.meta["rules"].index(rule)])
        tr = np.asarray(self.B.a["TRADE"], bool)
        return [np.flatnonzero((rk[i] >= 1) & (rk[i] <= size) & tr[i]) for i in range(self.S)]

    def Z(self, h: str, pool: tuple | None = None) -> tuple[list, list]:
        """（成員, 池內名次 −0.5～0.5）；缺值＝0。只留最近用的一個母池（全市場一個約 130 MB）。"""
        from .optimize import avg_rank_cols
        pool = pool or self.pool[h]
        key = (pool, "short" if h == "short" else "mid" if h == "mid" else "x")
        if self._z.get("key") != key:
            if self._z.get("pool") != pool:
                mem, Z, miss = self.members(*pool), [], []
                for i, m in enumerate(mem):
                    u = np.concatenate([np.asarray(b[i][m], np.float64) for b in self.blocks] + [np.zeros((len(m), 1))], axis=1)
                    q = u == 0
                    if len(m) < 3:
                        Z.append(np.zeros(u.shape, np.float32))
                    else:
                        Z.append(np.where(q, 0.0, (avg_rank_cols(np.where(q, np.inf, u)) + .5) / np.maximum((~q).sum(0), 1) - .5).astype(np.float32))
                    miss.append(q.mean(0) if len(m) else np.ones(u.shape[1]))
                self._z = {"pool": pool, "mem": mem, "Z": Z, "miss": np.array(miss)}
            j = self.ix["X_postopen"]
            x = self.xs.get(h)
            for i, m in enumerate(self._z["mem"]):
                v = x[i, m] if x is not None else np.full(len(m), np.nan)
                ok = np.isfinite(v)
                z = np.zeros(len(m), np.float32)
                if ok.sum() >= 30 and np.ptp(v[ok]) > 0:
                    z[ok] = (avg_rank_cols(v[ok][:, None])[:, 0] + .5) / ok.sum() - .5
                self._z["Z"][i][:, j] = z
                self._z["miss"][i, j] = 1 - ok.mean() if len(m) else 1.0
            self._z["key"] = key
        return self._z["mem"], self._z["Z"]

    def net_label(self, h: str) -> np.ndarray:
        """[期, 檔] 開盤到開盤的報酬減預估來回成本；延後超過 5 天才賣掉的不當標籤。"""
        a = self.B.a
        f = np.asarray(a["FWD"][HK[h]], float)
        if "FWD_KNOWN" in a:
            k = np.asarray(a["FWD_KNOWN"][HK[h]])
            f = np.where((k >= 0) & (k <= self.pos[:, None] + self.H[h] + 1 + EMBARGO), f, np.nan)
        seat = self.capital / max(1, self.H[h] // self.step) / self.K
        c, p = self.cost, np.where(self.M.px > 0, self.M.px, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            half = np.maximum(c.floor, c.ticks * L.tick(np.nan_to_num(p, nan=1.0)) / p)
            imp = c.impact * self.M.vol * np.sqrt(seat / np.where(self.M.adv > 0, self.M.adv, np.nan))
        return f - (2 * max(c.fee, c.min_fee / seat) + c.tax + 2 * np.nan_to_num(half + imp, nan=.01))

    def known(self, i: int, h: str) -> np.ndarray:
        """第 i 期決策時可以用的訓練期別。v3.55.0（RC21 P0-6）：不看名義出場日，看那一期每一檔真正結清的那天；最晚結清的再過 5 個交易日才能用。"""
        cut = self.pos[i] if i < self.S else self.pos[-1] + 5
        return np.flatnonzero(self.settled(h) + EMBARGO <= cut)

    def settled(self, h: str) -> np.ndarray:
        """[期] 那一期當標籤用的股票，最晚哪一個交易日結清（延賣算實際賣掉那天）。沒有逐檔紀錄就用名義出場日＋5（延賣超過 5 天的本來就不當標籤）。"""
        if not hasattr(self, "_set"):
            self._set = {}
        if h not in self._set:
            base = np.asarray(self.pos) + self.H[h] + 1
            k = np.asarray(self.B.a["FWD_KNOWN"][HK[h]]) if "FWD_KNOWN" in self.B.a else None
            if k is None:
                self._set[h] = base + EMBARGO
            else:
                use = (k >= 0) & (k <= base[:, None] + EMBARGO) & np.isfinite(np.asarray(self.B.a["FWD"][HK[h]], float))
                self._set[h] = np.maximum(base, np.where(use, k, -1).max(axis=1))
        return self._set[h]

    def IC(self, h: str, pool: tuple | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """（每期每因子的淨報酬名次相關, 因子彼此相關的累加, 每期有沒有）；缺值超過一半的因子那一期不算。"""
        key = (h, pool or self.pool[h])
        if key not in self._ic:
            mem, Z = self.Z(h, pool)
            y0, F = self.net_label(h), len(self.cols)
            ic, C = np.full((self.S, F), np.nan), np.zeros((self.S, F, F), np.float32)
            for i, m in enumerate(mem):
                z = Z[i].astype(np.float64)
                if len(m) < 30:
                    continue
                zc = z - z.mean(0)
                sd = np.sqrt((zc ** 2).sum(0))
                zn = zc / np.where(sd > 1e-9, sd, np.inf)
                C[i] = zn.T @ zn
                y = y0[i, m]
                ok = np.isfinite(y)
                if ok.sum() < 30:
                    continue
                r = np.argsort(np.argsort(y[ok], kind="stable"), kind="stable").astype(float)
                r -= r.mean()
                zz = z[ok] - z[ok].mean(0)
                s2 = np.sqrt((zz ** 2).sum(0) * (r ** 2).sum())
                ic[i] = np.where((s2 > 1e-9) & (self._z["miss"][i] <= .5), (r @ zz) / np.where(s2 > 1e-9, s2, 1.0), np.nan)
            self._ic[key] = (ic, np.cumsum(C, axis=0, dtype=np.float64) if self.S * F * F < 4e7 else C, y0)
        return self._ic[key]

    def corr(self, rows: np.ndarray, h: str) -> np.ndarray:
        C = self.IC(h)[1]
        if C.dtype == np.float64:                                      # 累加過：前綴相減
            a, b = int(rows[0]), int(rows[-1])
            m = (C[b] - (C[a - 1] if a else 0)) / (b - a + 1)
        else:
            m = C[rows].mean(0, dtype=np.float64)
        np.fill_diagonal(m, 1.0)
        return m

    # -------------------------------------------------------------- 決定買誰
    def plan(self, h: str, scores: list, mem: list, *, K: int | None = None, hold: float | None = None, no_new=None, drop=None, expo=None, alloc="rank", residual: str | None = None, edge=None, max_sector: int | None = None, corr: tuple | None = None, group_cap: float | None = None, dtop: bool = True, seat_score: list | None = None) -> tuple[list, list]:
        """scores[i]＝成員的分數（None＝這一期不選）。回傳（帳本要的計畫, 名單）。先定名單、每席預算，成交在帳本裡處理。
        no_new[i, 檔]＝不新買；drop[i, 檔]＝持有也不續抱；expo[i]＝個股投入比例；edge＝（每 1 分預期多賺, 換一檔的成本, 倍數）：新的要比舊的多賺夠多才換。"""
        K, nt = K or self.K, max(1, self.H[h] // self.step)
        hold = hold or HOLD[h]
        rs = residual or self.cfg["horizons"][h].get("residual", "cash")
        cap_ok = self.M.adv * float(self.cfg["research"]["max_participation"]) >= self.capital / K                                       # 流動性門檻和 B0 相同（整筆資金除以檔數，比真正一席的金額嚴）
        w0 = np.linspace(1.5, .5, K) / K
        plans, picks, prev = [None] * self.S, [None] * self.S, [[] for _ in range(nt)]
        for i in range(self.start, self.S):
            s, idx, sl = scores[i], mem[i], (i - self.start) % nt
            if s is None or len(idx) == 0:
                prev[sl] = []
                continue
            ok = cap_ok[i, idx].copy()
            if dtop:
                ok &= ~self._dtop[i, idx]
            od = np.argsort(-np.where(ok, s, -np.inf), kind="stable")
            od = idx[od[: int(ok.sum())]]
            sm = dict(zip(idx.tolist(), s.tolist()))
            buf = set(od[: max(K, int(round(K * hold)))].tolist())
            keep = sorted([j for j in prev[sl] if j in buf and not (drop is not None and drop[i, j])], key=lambda j: -sm[j])[:K]
            new = [j for j in od[: 60 + K].tolist() if j not in keep and not (no_new is not None and no_new[i, j])]
            if edge is not None and len(prev[sl]):
                a, cst, k = edge
                old = [j for j in prev[sl] if j in sm and ok[np.searchsorted(idx, j)] and j not in keep]
                keep = keep + old                                                                       # 先假設全部留著，再看哪幾檔值得換
                keep = sorted(keep, key=lambda j: -sm[j])[:K]
                while new and keep:
                    w = min(keep, key=lambda j: sm[j])
                    if len(keep) >= K and a[i] * (sm[new[0]] - sm[w]) <= k * cst[i, new[0]]:
                        break
                    if len(keep) >= K:
                        keep.remove(w)
                    keep.append(new.pop(0))
                pk = keep[:K]
            elif max_sector or corr:
                pk = self.take(i, keep + new, K, max_sector, corr)
            else:
                pk = keep + new[: K - len(keep)]
            pk = sorted(pk, key=lambda j: -sm[j])
            x = 1.0 if expo is None else float(np.clip(np.nan_to_num(expo[i], nan=1.0), 0, 1))
            if alloc == "equal":
                w = np.full(len(pk), 1 / K)
            elif alloc == "half":
                w = (.5 * w0 + .5 / K)[: len(pk)]
            elif alloc == "seat" and seat_score is not None:                                          # 同一批股票，換一種分錢的依據
                q = dict(zip(idx.tolist(), seat_score[i].tolist()))
                r = np.argsort(np.argsort([-q[j] for j in pk], kind="stable"), kind="stable")
                w = w0[r]
            else:
                w = w0[: len(pk)]
            if group_cap and len(pk):                                                                  # 同一產業的錢有上限：超過的部分變現金，不重新分配
                g = self.cap_ix[pk]
                t = np.array([w[g == q].sum() for q in g])
                w = w * np.minimum(1.0, group_cap / np.maximum(t, 1e-12))
            w = w * x
            plans[i] = (np.array(pk, int), w, 0.0 if rs == "cash" else max(0.0, 1 - float(w.sum())))      # 減碼與空出來的席位：照期間設定放 0050 或現金；買不到的一律現金
            picks[i] = prev[sl] = pk
        return plans, picks

    def resid_corr(self, i: int, js: list, n: int = 120) -> np.ndarray | None:
        """截至名單日（含）近 n 個交易日，扣掉 0050 之後的日報酬兩兩相關。只用過去的報酬，不靠今天的產業分類。歷史不到 n 天回 None。"""
        t = int(self.pos[i])
        if t + 1 < n:
            return None
        r, b = np.nan_to_num(self.M.R[t + 1 - n: t + 1][:, js]), np.nan_to_num(self.M.br[t + 1 - n: t + 1])
        r, b = r - r.mean(0), b - b.mean()
        e = r - np.outer(b, (b @ r) / max(float(b @ b), 1e-12))
        s = np.sqrt((e ** 2).sum(0))
        return (e.T @ e) / np.outer(np.where(s > 0, s, np.inf), np.where(s > 0, s, np.inf))

    def take(self, i: int, order: list, K: int, max_sector: int | None = None, corr: tuple | None = None) -> list:
        """由高分往下挑 K 檔。max_sector＝同一產業最多幾檔；corr＝(相關門檻, 最多幾檔一起動)：和已選的股票相關達門檻的，合起來不超過這個檔數。
        歷史不夠算相關時退回產業上限。"""
        js = list(dict.fromkeys(int(j) for j in order))
        C = self.resid_corr(i, js) if corr else None
        lim = max_sector if not corr else (corr[1] if C is None else None)
        cnt, pk, at = {}, [], []
        for a, j in enumerate(js):
            if lim:
                g = int(self.cap_ix[j])
                if cnt.get(g, 0) >= lim:
                    continue
                cnt[g] = cnt.get(g, 0) + 1
            if C is not None and int((C[a, at] >= corr[0]).sum()) >= corr[1]:
                continue
            pk.append(j)
            at.append(a)
            if len(pk) >= K:
                break
        return pk

    def play(self, h: str, plans: list, **kw) -> dict:
        return L.simulate(self.M, plans, self.H[h], self.step, self.start, self.capital, kw.pop("cost", self.cost), **kw)

    # -------------------------------------------------------------- 各種打分方法
    def linear(self, h: str, w, mem=None) -> list:
        """w＝{因子: 權重}，或 [期] 的權重向量（None＝這一期不選）。"""
        _, Z = self.Z(h)
        if isinstance(w, dict):
            js, v = [self.ix[f] for f in w], np.array(list(w.values()))
            return [None if i < self.start else Z[i][:, js] @ v for i in range(self.S)]
        return [None if x is None else Z[i] @ x for i, x in enumerate(w)]

    def b0r(self, h: str) -> tuple[list, list, np.ndarray]:
        """B0 的權重（照登錄的方法，用修正後的資料每半年重估）＋缺件閘門。"""
        from . import b1c
        rule, size = self.pool[h]
        Wt, _ = self.R.schedule(rule, size, h, self.var[h])
        self.R.trim()
        full = [None if w is None else np.concatenate([np.asarray(w, float), np.zeros(len(self.cols) - self.nB)]) for w in Wt]
        return self.linear(h, full), full, b1c.gate(self.B, Wt) if self.fixed else np.zeros((self.S, self.M.R.shape[1]), bool)

    def b0_expo(self, h: str) -> np.ndarray:
        """B0 原本就有的大盤階段水位（長線 soft；短中線都是 100%）。"""
        from .backtest import market_stage
        ex = self.R.spec(h, self.var[h]).exposure
        return np.array([float(ex.get(market_stage(self.B, i), 1.0)) for i in range(self.S)])

    def learned(self, h: str, kind: str, ban: tuple = ()) -> list:
        """LEAGUE／FREE：每季重估一次的權重向量。ban＝整個主題拿掉（消融用）。"""
        off = np.isin(self.theme, ban) | (np.array(self.cols) == "X_postopen")                              # 美股衝擊是早上 08:25 的資料，晚上封存的線不能用來學
        ic, _, _ = self.IC(h)
        ov, out, cur = max(1.0, self.H[h] / self.step), [None] * self.S, None
        core = self.vec(dict(W.designs(h))[W.ZERO]["coeff"])
        hist = []
        for i in range(self.start, self.S):
            if (i - self.start) % REFIT == 0:
                rows = self.known(i, h)
                m, t, _ = W.ic_summary(ic[rows], ov)
                m, t = np.where(off, 0.0, m), np.where(off, 0.0, t)
                c = self.corr(rows, h)
                w = W.league(m, t, c, self.theme, self.prior) if kind == "LEAGUE" else W.free(m, t, c)
                cur = w if np.abs(w).sum() > 0 else core                                                  # 沒有任何因子過門檻：退回審查者的核心，並記下來
                hist.append({"i": i, "rows": len(rows), "fallback": bool(np.abs(w).sum() == 0)})
            out[i] = cur
        self.last_fit = hist
        return out

    def vec(self, w: dict) -> np.ndarray:
        v = np.zeros(len(self.cols))
        for f, x in w.items():
            if f in self.ix:
                v[self.ix[f]] = x
        return v

    def themes(self, h: str) -> list:
        """[期] (成員 × 9) 九個主題的組合分數，池內名次化到 −0.5～0.5。"""
        from .optimize import avg_rank_cols
        g = W.nine(h)
        Wm = np.stack([self.vec({f: s / len(g[t]) for f, s in g[t]}) for t in THEMES], axis=1)
        _, Z = self.Z(h)
        out = []
        for z in Z:
            x = z @ Wm
            out.append(((avg_rank_cols(x) + .5) / max(len(x), 1) - .5) if len(x) >= 3 else np.zeros_like(x))
        return out

    def theme_net(self, h: str, T: list, mem: list, q: float = .1) -> np.ndarray:
        """[期, 9] 每個主題最前面一成的平均淨報酬，減全池平均淨報酬（MV9、SEARCH 用；只在訓練期別上看）。"""
        y0 = self.IC(h)[2]
        out = np.full((self.S, len(THEMES)), np.nan)
        for i, m in enumerate(mem):
            y = y0[i, m]
            ok = np.isfinite(y)
            if ok.sum() < 50:
                continue
            for k in range(len(THEMES)):
                s = T[i][ok, k]
                n = max(5, int(ok.sum() * q))
                out[i, k] = y[ok][np.argsort(-s, kind="stable")[:n]].mean() - y[ok].mean()
        return out

    def mv9(self, h: str, T: list, mem: list) -> list:
        x = self.theme_net(h, T, mem)
        out, cur = [None] * self.S, None
        for i in range(self.start, self.S):
            if (i - self.start) % REFIT == 0:
                r = x[self.known(i, h)]
                r = r[np.isfinite(r).all(1)]
                ne = len(r) / max(1.0, self.H[h] / self.step)
                mu = r.mean(0) * (ne / (ne + 12)) if len(r) >= 20 else np.zeros(len(THEMES))                # 樣本少就往 0 收
                w = W.nnls_mv(mu, np.cov(r.T)) if len(r) >= 20 else np.zeros(len(THEMES))
                cur = w if w.sum() > 0 else np.full(len(THEMES), 1 / len(THEMES))
            out[i] = cur
        return out

    def quick(self, h: str, T: list, mem: list, w: np.ndarray, rows: np.ndarray) -> float:
        """SEARCH 的快速評分：訓練期別裡，每次買前八名的平均淨報酬（標籤已扣來回成本），減去換手較低者的成本優惠。"""
        y0, tot, prev, n = self.IC(h)[2], 0.0, set(), 0
        for i in rows:
            y = y0[i, mem[i]]
            s = np.where(np.isfinite(y), T[i] @ w, -np.inf)
            if np.isfinite(y).sum() < 50:
                continue
            p = np.argpartition(-s, self.K)[: self.K]
            now = set(mem[i][p].tolist())
            tot += float(y[p].mean()) + .006 * len(now & prev) / self.K                                     # 留著沒換的那幾檔不用付來回成本
            prev, n = now, n + 1
        return tot / max(n, 1)

    def search(self, h: str, T: list, mem: list, start: np.ndarray, rounds: int = 2, move: float = .10) -> tuple[list, int]:
        """每年重估一次；每次移 10 個百分點，連續兩輪沒有進步就停。回傳（權重, 總共試了幾組）。"""
        out, cur, tried = [None] * self.S, None, 0
        for i in range(self.start, self.S):
            if (i - self.start) % (4 * REFIT) == 0:
                rows = self.known(i, h)[:: max(1, self.H[h] // self.step // 2)]                             # 重疊的期別抽稀，省時間也少重複
                best, w = self.quick(h, T, mem, start, rows), start.copy()
                for _ in range(rounds):
                    moved = False
                    for a in range(len(w)):
                        for b in range(len(w)):
                            if a == b or w[a] < move - 1e-9 or w[b] > .35:
                                continue
                            v = w.copy()
                            v[a] -= move
                            v[b] += move
                            tried += 1
                            q = self.quick(h, T, mem, v, rows)
                            if q > best + 1e-6:
                                best, w, moved = q, v, True
                    if not moved:
                        break
                cur = w
            out[i] = cur
        return out, tried

    def tree(self, h: str) -> tuple[list, dict]:
        """每年重估一次的兩層樹；特徵只用涵蓋率過半的。"""
        mem, Z = self.Z(h)
        y0 = self.IC(h)[2]
        out, pairs, imp, model, fs = [None] * self.S, {}, np.zeros(len(self.cols)), None, None
        for i in range(self.start, self.S):
            if (i - self.start) % (4 * REFIT) == 0:
                rows = self.known(i, h)
                rows = rows[:: max(1, self.H[h] // self.step // 2)]
                fs = np.flatnonzero((self._z["miss"][rows].mean(0) <= .3) & (np.array(self.cols) != "X_postopen"))
                X, Y = [], []
                for r in rows:
                    y = y0[r, mem[r]]
                    ok = np.isfinite(y)
                    if ok.sum() >= 50:
                        X.append(W.Tree.codes(Z[r][ok][:, fs]))
                        q = np.argsort(np.argsort(y[ok], kind="stable"), kind="stable")
                        Y.append(q / (ok.sum() - 1) - .5)
                if len(X) >= 10:
                    X, Y = np.concatenate(X), np.concatenate(Y)
                    if len(Y) > 60000:                                                                      # 固定種子抽樣，時間不會跟著歷史無限變長
                        k = np.sort(np.random.default_rng(353020).choice(len(Y), 60000, replace=False))
                        X, Y = X[k], Y[k]
                    model = W.Tree(rounds=60, min_leaf=max(200, len(Y) // 100)).fit(X, Y)
                    imp = np.zeros(len(self.cols))
                    imp[fs] = model.importance(len(fs))
                    pairs = {(self.cols[fs[a]], self.cols[fs[b]]): n for (a, b), n in list(model.pairs().items())[:20]}
            if model is not None:
                out[i] = model.predict(W.Tree.codes(Z[i][:, fs]))
        return out, {"importance": imp, "pairs": pairs}

    def ortho(self, h: str, breaker: bool = False) -> tuple[list, list, np.ndarray, list]:
        """多週期規格書：五類正交化後的分數、每期權重、每 1 分的預期淨報酬（給不交易區用）。breaker＝規格書第 4.3 節的黃燈與橙燈（kosto/breaker.py）。"""
        from .breaker import factor_state
        spec = W.SLEEVE[h]
        g = {k: [(f, s) for f, s in v[3] if f in self.ix] for k, v in spec.items()}
        p, lo, hi = (np.array([v[k] for v in spec.values()]) for k in range(3))
        Wm = np.stack([self.vec({f: s / max(len(x), 1) for f, s in x}) for x in g.values()], axis=1)
        mem, Z = self.Z(h)
        Q = [W.symmetric_orth(z @ Wm) if len(z) >= 30 else np.zeros((len(z), len(g))) for z in Z]
        y0, F = self.IC(h)[2], len(g)
        ic, to, slope = np.full((self.S, F), np.nan), np.full((self.S, F), np.nan), np.full((self.S, F), np.nan)
        last: list = [None] * F
        for i, m in enumerate(mem):
            y = y0[i, m]
            ok = np.isfinite(y)
            for k in range(F):
                if len(m) >= 30:
                    top = set(m[np.argsort(-Q[i][:, k], kind="stable")[: max(5, len(m) // 10)]].tolist())
                    if last[k]:
                        to[i, k] = 1 - len(top & last[k]) / max(len(top), 1)
                    last[k] = top
                if ok.sum() >= 30 and Q[i][ok, k].std() > 0:
                    r = np.argsort(np.argsort(y[ok], kind="stable"), kind="stable")
                    ic[i, k] = np.corrcoef(Q[i][ok, k], r)[0, 1]
                    slope[i, k] = np.polyfit(Q[i][ok, k], y[ok], 1)[0]
        w, out, hist, edge = p, [None] * self.S, [None] * self.S, np.zeros(self.S)
        lam = .97 ** np.arange(self.S)[::-1]
        for i in range(self.start, self.S):
            if (i - self.start) % REFIT == 0:
                r = self.known(i, h)
                v = np.isfinite(ic[r]).all(1)
                r = r[v]
                if len(r) >= 26:
                    q = lam[-len(r):] / lam[-len(r):].sum()                                                 # 指數衰減：半年前的份量約一半
                    m = q @ ic[r]
                    sd = np.sqrt(q @ (ic[r] - m) ** 2)
                    w = W.update_factor_weights(p, m / np.where(sd > 0, sd, np.inf), np.nan_to_num(np.nanmean(to[r], axis=0)), W.TAU[h], W.STEP, lo, hi, w)
                    edge_ = float(np.clip((w * np.maximum(np.nanmean(slope[r], axis=0), 0)).sum() / max((w ** 2).sum() ** .5, 1e-9), 0, None))
                else:
                    edge_ = 0.0
                use = w
                if breaker:
                    st = [factor_state(ic[r, k], np.nanmean(to[r[-13:], k]) if len(r) >= 13 else np.nan, slope[r, k], h, self.H[h] / self.step) for k in range(F)]
                    m_ = np.array([.5 if x == 1 else 0.0 if x == 2 else 1.0 for x in st])                    # 黃燈減半；橙燈鎖在下限
                    use = np.maximum(w * m_, np.where(np.array(st) == 2, lo, 0.0))
                    use = use / use.sum() if use.sum() > 0 else p
                    self.breaker_log.append({"i": i, "h": h, "state": st})
            out[i], hist[i], edge[i] = Q[i] @ use, use, edge_
        return out, hist, edge, list(g)

    # -------------------------------------------------------------- 大盤風險
    def macro_bad(self, k: int, q: float = .2, need: int = 52) -> np.ndarray:
        """[期] 第 k 個大盤指標是不是落在自己過去最差的兩成（只用當天以前；不到一年不判斷）。"""
        v, out = self.macro[:, k], np.zeros(self.S, bool)
        for i in range(self.S):
            x = v[: i + 1][np.isfinite(v[: i + 1])]
            if len(x) > need and np.isfinite(v[i]):
                out[i] = v[i] <= np.quantile(x[:-1], q)
        return out

    def down60(self, n: int = 60, lim: float = -.05) -> np.ndarray:
        """[期] 0050 近 60 個交易日（到名單日收盤為止）的含息報酬有沒有低於 −5%。"""
        c = np.r_[0.0, np.cumsum(np.log1p(np.nan_to_num(self.M.br)))]
        p = np.asarray(self.pos) + 1
        return np.expm1(c[p] - c[np.maximum(p - n, 0)]) < lim

    def risk_expo(self) -> np.ndarray:
        """九個指標裡有幾個落在最差兩成：0～2 個照常、3～4 個七成、5 個以上四成。事先寫死。"""
        n = np.sum([self.macro_bad(k) for k in range(self.macro.shape[1])], axis=0)
        return np.where(n >= 5, .4, np.where(n >= 3, .7, 1.0))


# ------------------------------------------------------------------ 美股衝擊在台股「可以成交之後」還剩多少（RC20 5.2 的 X）
def shocks(B) -> np.ndarray | None:
    """[D, 2] 台股第 d 天開盤前已收盤的那一場：費半扣掉那斯達克的部分、輝達扣掉兩者的部分。每天只用之前 120 個有效日估係數。"""
    k = [str(x) for x in B.meta.get("world_keys") or []]
    if not {"SOX", "NVDA", "IXIC"} <= set(k):
        return None
    w = pd.DataFrame(np.asarray(B.a["WORLD"], float), columns=k)
    r = np.log(w[["SOX", "NVDA", "IXIC"]] / w[["SOX", "NVDA", "IXIC"]].shift(1)).to_numpy()
    r[(np.abs(r) == 0).all(axis=1)] = np.nan                                                                # 美股休市＝三個都沿用前一場的收盤；只有一個剛好平盤是真的零，要留著（RC21 P1）
    D, out = len(r), np.full((len(r), 2), np.nan)
    good = np.isfinite(r).all(1)
    ids = np.flatnonzero(good)
    for q, d in enumerate(ids):
        p = ids[max(0, q - 120): q]
        if len(p) < 120:
            continue
        A = np.column_stack([np.ones(len(p)), r[p, 2]])
        b, *_ = np.linalg.lstsq(A, r[p, 0], rcond=None)
        e = r[d, 0] - b @ [1, r[d, 2]]
        A2 = np.column_stack([A, r[p, 0]])
        b2, *_ = np.linalg.lstsq(A2, r[p, 1], rcond=None)
        out[d] = e, r[d, 1] - b2 @ [1, r[d, 2], r[d, 0]]
    assert len(out) == D
    return out


def x_postopen(B, M: L.Market, H: int, lam: float = .1, win: int = 252, need: int = 120) -> np.ndarray | None:
    """[期, 檔] β費半×衝擊1 ＋ β輝達×衝擊2。標籤＝開盤買、H 日後開盤賣，減同窗 0050；係數每月凍結一次，只用已經出場的日子。
    用的是第 t+1 天開盤前才收盤的那場美股，所以這是「早上 08:25 才封存」的盤前線；晚上 23 點封存的正式名單拿不到。"""
    e = shocks(B)
    if e is None:
        return None
    D, N = M.R.shape
    lo = np.log1p(np.maximum(M.GAP, -.99))
    lc = np.cumsum(np.log1p(np.maximum(M.R, -.99)), axis=0)
    op = np.vstack([np.zeros((1, N)), lc[:-1]]) + lo
    real = np.asarray(M.buy, bool)                                                                          # 進場那天買得到、出場那天賣得掉，才是一個配對；停牌的零報酬不算
    lb = np.cumsum(np.log1p(M.br))
    ob = np.r_[0.0, lb[:-1]] + np.log1p(M.bgap)
    y = np.full((D, N), np.nan)
    y[: D - H] = np.exp(op[H:] - op[:-H]) - np.exp(ob[H:] - ob[:-H])[:, None]
    pair = np.zeros((D, N), bool)
    pair[: D - H] = real[: D - H] & np.asarray(M.sell, bool)[H:] & np.isfinite(y[: D - H])
    ok = np.isfinite(e).all(1)
    out, cur, month = np.full((len(M.pos), N), np.nan), None, None
    for i, t in enumerate(M.pos):
        d = int(t) + 1
        if d >= D:
            continue
        mk = M.days[t].to_period("M")
        if mk != month:
            r = np.flatnonzero(ok[: max(0, t - H)])[-win:]                                                   # 進場日＋H ≤ 今天，才算已經知道結果
            r = r[r + H <= t]
            month = mk
            if len(r) >= need:
                X = e[r]
                mu, sd = X.mean(0), X.std(0)
                Xs = np.column_stack([np.ones(len(r)), (X - mu) / np.where(sd > 0, sd, 1.0)])
                W_ = pair[r].astype(float)                                                                  # 每一檔只用自己真的有的配對；不到 need 筆的不給分
                Y = np.where(W_ > 0, np.clip(np.nan_to_num(y[r]), -.5, .5), 0.0)
                n_ = np.maximum(W_.sum(0), 1.0)
                A = np.einsum("rj,ra,rb->jab", W_, Xs, Xs) / n_[:, None, None] + lam * np.diag([0.0, 1.0, 1.0])
                A[:, 0, 0] = np.maximum(A[:, 0, 0], 1e-9)
                b_ = np.linalg.solve(A, (np.einsum("ra,rj->ja", Xs, W_ * Y) / n_[:, None])[:, :, None])[:, 1:, 0].T
                cur = (np.where(W_.sum(0) >= need, b_, np.nan), mu, sd)
        if cur is not None and ok[d]:
            b, mu, sd = cur
            out[i] = ((e[d] - mu) / np.where(sd > 0, sd, 1.0)) @ b
    return out


def hindsight_share(w: dict) -> float:
    """權重裡有多少比例用到「今天整理的產業分類」。"""
    s = sum(abs(v) for v in w.values()) or 1.0
    return sum(abs(v) for f, v in w.items() if f in HINDSIGHT) / s


__all__ = ["Arena", "x_postopen", "shocks", "hindsight_share", "SPEC"]
