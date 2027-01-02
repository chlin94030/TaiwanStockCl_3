"""v3.55.0 歷史逐日盲走（RC21 第 4 節）：站在過去每一個交易日，只用那天以前已經公布的資料選八檔，再看之後 1、3、5、10、20、40、60 個交易日真的漲跌多少。

兩種帳分開（混在一起就會把重疊的日子算成很多份獨立的證據）：
  A 帳  「今天新買一籃」：每個交易日一筆獨立的錢，前八名各一席、隔天開盤買、H 個交易日後的開盤賣，扣掉全部成本。回答「選得準不準」。
        彼此大量重疊，只能比平均，不可以連乘成年報酬。
  B 帳  一筆錢連續操作：續抱、分批、現金、買不到、賣不掉都照規則（kosto/rc20_ledger.py）。只有它能講年化報酬和最大回撤。
每 5 個交易日換一次股，所以五個起點（offset 0～4）各跑一套，合起來剛好每一個交易日都有一份名單。

資料：每一欄都是那一天收盤後已經公布的（kosto/panel.py 用公布日對齊；修正後的資料見 kosto/b1c.py）；母池是那一天當時的成員，後來下市的也在裡面。
沒有做到的：市場共識（等有合法快照）；更正前的原始財報版本（只有第一次公布的時間，沒有逐版內容）。
"""
from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from . import rc20_ledger as L
from . import rc20_weights as W
from . import rc21_stats as T

HS = (1, 3, 5, 10, 20, 40, 60)
SEED = 20261230
STATES = ("上漲・平靜", "上漲・震盪", "盤整・平靜", "盤整・震盪", "下跌・平靜", "下跌・震盪")
SIMPLE = {"MOM": {"t_mom120x20": 1.0}, "LOWVOL": {"t_lowvol": 1.0}}
NAMES = {"MOM": "只看動能", "LOWVOL": "只看低波動"}
MAIN = ("B0R", "CORE", "RC20.C1K0X0N0", "RC20.C0K1X0N0", "RC20.C1K1X0N0", "FIX.EW9", "FIX.DEV", "OPEN.LEAGUE", "SPEC.ORTHO", "MOM", "LOWVOL",
        "B0R.C2", "FIX.R22S", "FIX.R22SM", "FIX.R22M", "FIX.R22L", "FIX.R22LP", "FIX.R23M")                                                    # v3.57.0 分工與同產業上限；分工線只在自己的期間出現


def states(br: np.ndarray, at: np.ndarray) -> np.ndarray:
    """每個決策日的市場狀態（0～5，看 STATES；−1＝歷史不夠）。只用那天以前的 0050：
    近 60 日含息報酬 > +5%、< −5%、其他；近 20 日波動有沒有高過「前三年的第 75 百分位」。"""
    r = pd.Series(np.nan_to_num(np.asarray(br, float)))
    m60 = np.expm1(np.log1p(r).rolling(60).sum()).to_numpy()
    v = r.rolling(20).std(ddof=1)
    q = v.shift(1).rolling(750, min_periods=250).quantile(.75).to_numpy()
    v = v.to_numpy()
    at = np.asarray(at, int)
    ok = np.isfinite(m60[at]) & np.isfinite(q[at])
    up = np.where(m60[at] > .05, 0, np.where(m60[at] < -.05, 2, 1))
    return np.where(ok, 2 * up + (v[at] > q[at]), -1).astype(int)


def events(days: pd.DatetimeIndex, br: np.ndarray, at: np.ndarray, after: int = 5) -> dict[str, np.ndarray]:
    """決策日前 after 個交易日內發生過的事（都是當時就知道的）。同一件事在這幾天裡只代表一次，彙總時用 event_id 去重。
    前三種由行情直接看得到；名稱裡寫「日期是代理」的三種只是照日曆猜的月份或星期，不是公司或交易所公告的真實時間，不能當事件研究（RC23-16）。"""
    days, br, at = pd.DatetimeIndex(days), np.nan_to_num(np.asarray(br, float)), np.asarray(at, int)
    gap = np.r_[0, np.diff(days.values).astype("timedelta64[D]").astype(int)]
    cum5 = np.expm1(pd.Series(np.log1p(br)).rolling(5).sum().to_numpy())
    third = np.array([(d.month % 3 == 0) and d.weekday() == 4 and 15 <= d.day <= 21 for d in days])
    tsmc = np.array([d.month in (1, 4, 7, 10) and 13 <= d.day <= 21 for d in days])
    exdiv = np.array([d.month in (6, 7, 8) for d in days])
    raw = {"單日急跌 3% 以上": br <= -.03, "五日跌 7% 以上": np.nan_to_num(cum5) <= -.07, "連假後開市": gap >= 6, "1、4、7、10 月中旬（台積電法說常在這時，日期是代理）": tsmc, "6～8 月（除息旺季，日期是代理）": exdiv, "季度第三個星期五（指數調整，日期是代理）": third}
    out = {}
    for k, z in raw.items():
        if k in ("6～8 月（除息旺季，日期是代理）", "1、4、7、10 月中旬（台積電法說常在這時，日期是代理）"):                                                    # 一整段算一件事：編號＝這一段的第一天
            head = np.where(z & ~np.r_[False, z[:-1]], np.arange(len(days)), np.nan)
            out[k] = np.where(z[at], pd.Series(head).ffill().to_numpy()[at], np.nan)
            continue
        last = pd.Series(np.where(z, np.arange(len(days)), np.nan)).ffill().to_numpy()
        out[k] = np.where(np.isfinite(last[at]) & (at - last[at] <= after), last[at], np.nan)
    return out


PENDING, SOLD, LATE, CASH, STUCK, GONE = range(6)                             # 還沒到期｜原定日賣掉｜延後賣掉｜沒買到（現金）｜到期還賣不掉｜下市
STATE_ZH = ("還沒到期", "已結清", "延後賣出", "未成交", "賣不掉", "下市前最後一天賣出")
GONE_DAYS, GONE_CUT = 20, .30                                                  # 連續這麼多天沒有任何成交、之後也沒有＝下市；最後一天開盤跌停賣不掉的，最後價再打七折


class Fwd:
    """每個決策日 i、每一檔股票，隔天開盤買、H 個交易日後第一個能賣的開盤賣：未扣成本與扣成本後的報酬。
    v3.58.0（RC23-01、02、10）：
    · 到期卻還沒賣掉的席位沒有「報酬」，只有估值（mark），不進平均、不進排名相關、不進校準；整籃也算還沒結清。
    · 0050 對齊到每一席真正賣掉的那個開盤（sbench），不再固定停在原訂出場日；固定期限的 0050 另外放 bench。
    · 整張情境用隔天真正的開盤價算買不買得起；沒有價格就是買不到。
    · 下市的股票不能當成「還沒結清」丟掉（會變成倖存者偏差）：停止交易以前都有公告，所以算在最後一個交易日賣掉，那天賣不掉的再打七折。"""

    def __init__(self, M: L.Market, capital: float, K: int = 8, cost: L.Cost = L.Cost(), hs=HS):
        R, G = np.nan_to_num(M.R), np.nan_to_num(M.GAP)
        D, N = R.shape
        C = np.cumprod(1 + R, axis=0)
        O = np.vstack([np.ones((1, N)), C[:-1]]) * (1 + G)                                   # 開盤的含息指數
        nxt = np.full((D + 1, N), D)
        for t in range(D - 1, -1, -1):
            nxt[t] = np.where(M.sell[t], t, nxt[t + 1])
        bc = np.cumprod(1 + np.nan_to_num(M.br))
        bo = np.r_[1.0, bc[:-1]] * (1 + np.nan_to_num(M.bgap))
        act = np.asarray(M.sell, bool) | np.asarray(M.buy, bool) | (R != 0)
        lt = np.where(act.any(0), D - 1 - act[::-1].argmax(0), -1)                             # 最後一個有交易的日子
        gone = (lt >= 0) & (lt < D - 1 - GONE_DAYS)
        lastpx = C[np.maximum(lt, 0), np.arange(N)] * np.where(np.asarray(M.sell, bool)[np.maximum(lt, 0), np.arange(N)], 1.0, 1 - GONE_CUT)
        S = len(M.pos)
        e = M.pos + 1
        good = e < D
        ee = np.minimum(e, D - 1)
        self.hs, self.K, self.cost, self.D = tuple(hs), K, cost, D
        self.entry = np.where(good, e, -1)
        amt = capital / K
        px, adv, vol = np.asarray(M.px, float), M.adv, M.vol
        with np.errstate(invalid="ignore"):
            opx = px * (1 + G[ee])                                                             # 隔天開盤價（還原口徑；除息日會略高估，偏保守）
            have = np.isfinite(px) & (px > 0)
        self.fill = np.asarray(M.buy, bool)[ee] & good[:, None] & have
        self.fill &= adv * cost.participation >= amt
        wide = cost.odd if cost.lot == 1 else 1.0
        with np.errstate(invalid="ignore", divide="ignore"):
            sp = wide * np.maximum(cost.floor, np.where(px > 0, cost.ticks * L.tick(np.nan_to_num(px)) / px, cost.floor) if cost.ticks else 0.0)
            im = np.where(adv > 0, cost.impact * vol * np.sqrt(amt / np.where(adv > 0, adv, 1)), 0.0)
        fee = max(cost.fee, cost.min_fee / amt)
        self.cin = np.nan_to_num(fee + sp + im, nan=.01)
        self.cout = self.cin + cost.tax
        with np.errstate(invalid="ignore", divide="ignore"):                                   # 買進成本也要從同一席的錢出
            self.fill &= np.floor(np.where(have, amt / (opx * (1 + self.cin)), 0) / cost.lot) >= 1
        n = len(self.hs)
        self.gross = np.full((n, S, N), np.nan, np.float32)
        self.mark = np.full((n, S, N), np.nan, np.float32)
        self.exit = np.full((n, S, N), -1, np.int32)
        self.state = np.full((n, S, N), PENDING, np.int8)
        self.bench = np.full((n, S), np.nan)
        self.bgross = np.full((n, S), np.nan)
        self.sbench = np.full((n, S, N), np.nan, np.float32)
        self.matured = np.zeros((n, S), bool)
        base = O[ee]
        f0 = max(cost.fee, cost.min_fee / capital)
        keep = (1 - f0 - cost.etf_tax - cost.etf_slip) / (1 + f0 + cost.etf_slip)
        for q, H in enumerate(self.hs):
            x = np.minimum(e + H, D)
            u = nxt[x]                                                                         # 真正賣掉那一天；D＝到資料結束都賣不掉
            m = good & (e + H < D)
            un = np.minimum(u, D - 1)
            dead = m[:, None] & (u >= D) & gone & (lt >= e[:, None])
            sold = m[:, None] & (u < D) | dead
            px1 = np.where(u < D, O[un, np.arange(N)], lastpx)
            u = np.where(dead, np.minimum(lt + 1, D - 1), u)
            un = np.minimum(u, D - 1)
            self.matured[q] = m
            self.gross[q] = np.where(sold, px1 / base, np.nan)
            self.mark[q] = np.where(m[:, None], np.where(sold, px1, C[D - 1]) / base, np.nan)
            self.exit[q] = np.where(sold, u, -1)
            self.state[q] = np.where(~m[:, None], PENDING, np.where(~self.fill, CASH, np.where(dead, GONE, np.where(u >= D, STUCK, np.where(u > x[:, None], LATE, SOLD)))))
            bg = np.where(m, bo[np.minimum(e + H, D - 1)] / bo[ee], np.nan)
            self.bgross[q] = bg - 1
            self.bench[q] = bg * keep - 1
            end = np.where(self.fill, un, np.minimum(x, D - 1)[:, None])                       # 沒買到的那一席：現金放到原訂出場日，0050 也算到那天
            self.sbench[q] = np.where(m[:, None] & (self.state[q] != STUCK), bo[end] / bo[ee][:, None] * keep - 1, np.nan)
        self.net = (self.gross * (1 - self.cout) / (1 + self.cin) - 1).astype(np.float32)
        self.seat = np.where(self.matured[:, :, None] & ~self.fill[None], 0.0, self.net).astype(np.float32)             # 買不到那一席是現金；賣不掉＝NaN

    def weights(self, n: int, how: str = "equal") -> np.ndarray:
        """equal＝每席 1／K；rank＝正式名單的名次權重。不足 K 檔時，空的席次是現金，不重新分配。"""
        return np.full(n, 1 / self.K) if how == "equal" else (np.linspace(1.5, .5, self.K) / self.K)[:n]

    def _sum(self, V: np.ndarray, i: int, idx: np.ndarray, w: np.ndarray, rest: np.ndarray) -> np.ndarray:
        v = V[:, i, idx] @ np.asarray(w, float) if len(idx) else np.zeros(len(self.hs))
        return np.where(self.matured[:, i], v + (1 - float(np.sum(w))) * rest, np.nan)

    def basket(self, i: int, idx: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """一籃在每個期限的費後報酬；不足 K 檔的席次是現金。還沒到期、或有任何一席還賣不掉 → NaN（還沒結清）。"""
        w = self.weights(len(idx)) if w is None else w
        return self._sum(self.seat, i, idx, w, np.zeros(len(self.hs)))

    def basket_bench(self, i: int, idx: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
        """同一籃、同一段時間的 0050（費後）：每一席對到自己真正賣掉的那個開盤，再用同樣的權重加起來；空的席次用原訂期限。"""
        w = self.weights(len(idx)) if w is None else w
        return self._sum(self.sbench, i, idx, w, np.nan_to_num(self.bench[:, i]))

    def last_exit(self, i: int, idx: np.ndarray) -> np.ndarray:
        """每個期限：這一籃最後一席真正賣掉是第幾天（沒買到的算原訂出場日）；還沒結清＝−1。"""
        out = np.full(len(self.hs), -1)
        for q, H in enumerate(self.hs):
            if self.matured[q, i]:
                x = np.where(self.fill[i, idx], self.exit[q, i, idx], self.entry[i] + H) if len(idx) else np.array([self.entry[i] + H])
                out[q] = -1 if (x < 0).any() else max(int(x.max()), int(self.entry[i] + H))
        return out


_pct = T.ranks                                                                                 # 同值平均秩（RC23-06）


def buckets(idx: np.ndarray, ok: np.ndarray, sector: np.ndarray, size: np.ndarray, liq: np.ndarray, near: int = 12, need: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """每一檔股票的「同類」：同產業、規模和流動性最接近的 near 檔（不含自己）。同產業不到 need 檔就放寬成全母池最接近的。
    回傳（[n, near] 的池內位置，不足的補 −1；有沒有放寬）。v3.58.0：不再拿最近的那一檔重複填滿（RC23-07）。"""
    n = len(idx)
    a, b = _pct(np.nan_to_num(size)), _pct(np.nan_to_num(liq))
    d = np.abs(a[:, None] - a) + np.abs(b[:, None] - b)
    np.fill_diagonal(d, 9.0)
    d[:, ~ok] = 9.0
    same = sector[idx][:, None] == sector[idx][None, :]
    loose = (same & (d < 9)).sum(1) < need
    z = np.where(same | loose[:, None], d, 9.0)
    k = min(near, n)
    o = np.argsort(z, axis=1, kind="stable")[:, :k]
    o = np.where(np.take_along_axis(z, o, 1) < 9, o, -1)
    return (np.concatenate([o, np.full((n, near - k), -1)], 1) if k < near else o), loose


def peers(at: np.ndarray, idx: np.ndarray, ok: np.ndarray, sector: np.ndarray, size: np.ndarray, liq: np.ndarray, near: int = 12, need: int = 5) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """主對照用：每一席的同類，先把整份名單拿掉再找。同產業剩下的不到 need 檔、或不夠這個產業的席次分，就放寬成全母池規模與流動性最接近的。
    回傳（[席, near] 位置（−1＝沒有）, 有沒有放寬, 平均配對距離 0～2）。"""
    a, b = _pct(np.nan_to_num(size)), _pct(np.nan_to_num(liq))
    free = np.asarray(ok, bool).copy()
    free[at] = False
    sec = sector[idx]
    out, lo, gap = np.full((len(at), near), -1), np.zeros(len(at), bool), np.full(len(at), np.nan)
    for s, j in enumerate(at):
        d = np.abs(a - a[j]) + np.abs(b - b[j])
        c = np.flatnonzero(free & (sec == sec[j]))
        if len(c) < max(need, int((sec[at] == sec[j]).sum())):
            lo[s], c = True, np.flatnonzero(free)
        c = c[np.argsort(d[c], kind="stable")[:near]]
        out[s, : len(c)] = c
        gap[s] = float(d[c].mean()) if len(c) else np.nan
    return out, lo, gap


def draws(rng, bucket: np.ndarray, n: int, ban: np.ndarray | None = None) -> np.ndarray:
    """n 組對照籃，同一籃一定不重複。bucket＝[席, near] 的池內位置（−1＝沒有）；ban＝不能抽的位置（正選名單本身）。
    候選最少的席次先抽；真的抽不出不重複的一組就回傳比較少的列數，不補、不假裝（呼叫端要看列數）。"""
    k, m = bucket.shape
    ok = bucket >= 0
    if ban is not None and len(ban):
        ok &= ~np.isin(bucket, ban)
    if not ok.any(1).all():
        return np.zeros((0, k), int)
    out = np.zeros((0, k), int)
    order = np.argsort(ok.sum(1), kind="stable")
    for _ in range(8):
        r = n - len(out)
        if r <= 0:
            break
        z = np.full((r, k), -1)
        alive = np.ones(r, bool)
        for s in order:
            free = ok[s][None] & ~(bucket[s][None, :, None] == z[:, None, :]).any(2)           # [r, m] 這一席還沒被別席用掉的候選
            key = np.where(free, rng.random((r, m)), -1.0)
            j = key.argmax(1)
            alive &= key[np.arange(r), j] >= 0
            z[:, s] = np.where(alive, bucket[s][j], -2 - s)
        out = np.concatenate([out, z[alive]])
    return out[:n]


def eligible(A, scores: list, mem: list, i: int, no_new=None) -> np.ndarray:
    """這一天可以新買的股票，照分數由高到低（全市場編號）。流動性、雙頂、缺件閘門都在這裡擋，正選和對照用同一套（RC23-08）。"""
    s, idx = scores[i], mem[i]
    if s is None or not len(idx):
        return np.zeros(0, int)
    ok = (A.M.adv[i, idx] * float(A.cfg["research"]["max_participation"]) >= A.capital / A.K) & ~A._dtop[i, idx]
    if no_new is not None:
        ok &= ~no_new[i, idx]
    return idx[np.argsort(-np.where(ok, s, -np.inf), kind="stable")[: int(ok.sum())]]


def pick(A, order: np.ndarray, n: int, max_sector: int | None = None, used: dict | None = None) -> np.ndarray:
    """由高到低挑 n 檔；同一組最多 max_sector 檔。"""
    if not max_sector:
        return np.asarray(order[:n], int)
    cnt, pk = dict(used or {}), []
    for j in np.asarray(order).tolist():
        g = int(A.cap_ix[j])
        if cnt.get(g, 0) < max_sector:
            cnt[g] = cnt.get(g, 0) + 1
            pk.append(j)
        if len(pk) >= n:
            break
    return np.array(pk, int)


def fresh(A, h: str, scores: list, mem: list, i: int, no_new=None, max_sector: int | None = None, K: int | None = None, corr: tuple | None = None) -> np.ndarray:
    """A 帳：這一天從零開始買的前八名（不看手上有什麼）。流動性與漲停後不追的規則和正式名單相同。max_sector＝同一個產業最多幾檔（分組見 kosto/chain.cap_group；從高分往下挑，滿了就跳過）。"""
    od = eligible(A, scores, mem, i, no_new)
    return np.array(A.take(i, od[:400].tolist(), K or A.K, max_sector, corr), int) if corr else pick(A, od, K or A.K, max_sector)


def lineup(A, h: str, ids=MAIN, first: int | None = None) -> dict:
    """參加盲走的模型。固定權重的從母池一開始就能跑（first）；要學習的（B0R、LEAGUE、ORTHO）要等兩年訓練資料。
    acc＝B 帳用的分數：所有模型同一天開始，才能互相比。"""
    from .rc20 import entrants
    if not ids:
        return {}
    E = {k: v for k, v in entrants(A, h, light=True).items() if k in ids}
    for k, w in SIMPLE.items():
        if k in ids and set(w) <= set(A.ix):
            E[k] = {"scores": A.linear(h, w), "w": w}
    st = A.start
    for k, e in E.items():
        e["acc"] = e["scores"]
        if isinstance(e.get("w"), dict) and first is not None and first < st:
            try:
                A.start = first
                e["scores"] = A.linear(h, e["w"])
            finally:
                A.start = st
    return {k: E[k] for k in ids if k in E}


def _seed(phase: int, h: str, i: int, model: str) -> np.random.Generator:
    """亂數由「起點、期間、日期、模型名稱」決定：多放或少放一個模型、調換順序，別的模型的對照籃都不會變。"""
    return np.random.default_rng([SEED, phase, W.HZ.index(h), i, zlib.crc32(model.encode())])


def run(A, phase: int = 0, n_ctrl: int = 1000, ids=MAIN, hs=HS, log=lambda *_: None, cost: L.Cost | None = None, keep_pool: bool = True, lines: dict | None = None) -> dict:
    """一個換股起點的完整盲走。回傳 {cohort, seats, pool, deciles, nav, stats}。

    cohort 每一列是一份名單，同一段時間四種算法分開放（RC23-09，不可以混著接）：
      ret＝fresh_equal  當天從零開始買前八名、每席一樣多（登錄的 A 帳主口徑）；b＝同一籃同一段時間的 0050
      rr ＝fresh_rank   同一籃、照名次權重；rb＝它的 0050
      rp ＝rebalance_rank  續抱規則之下那一天真正持有的名單、照名次權重；pb＝它的 0050
      連續資金 continuous 是 nav（B 帳）
    ew＝同母池等權；cm＝同產業同規模同流動性、排除正選的對照籃平均；cr＝不排除正選的隨機政策；n9＝通過同樣資格、正選之後的下一批 16 檔。
    lines＝額外的參賽者 {名稱: {"scores", "kw"}}（給研究腳本用）。"""
    M, F = A.M, None
    rows, pool, dec, navs, stat = [], [], [], {}, []
    col: dict = {}
    F = Fwd(M, A.capital, A.K, cost or A.cost, hs)
    FK = {A.K: F}                                                                                     # 檔數不同，一席的錢、買不買得起都不同：各算一份
    days, sig = M.days, pd.DatetimeIndex(A.B.sig_dates)
    st = states(M.br, A.pos)
    size = np.log(np.where(np.nan_to_num(np.asarray(A.B.a["MCAP"], float)) > 0, np.asarray(A.B.a["MCAP"], float), np.nan)) if "MCAP" in A.B.a else M.adv
    nh = len(hs)
    for h in A.pool:
        mem, _ = A.Z(h)
        first = next((i for i, m in enumerate(mem) if len(m) >= 30), A.S)
        E = {**lineup(A, h, ids, first), **{k: {"acc": v["scores"], **v} for k, v in ((lines or {}).get(h) or {}).items()}}
        plans = {k: A.plan(h, e["acc"], mem, **(e.get("kw") or {}))[0] for k, e in E.items()}
        for i in range(first, A.S):
            idx = mem[i]
            if F.entry[i] < 0 or len(idx) < 30:
                continue
            ok = (M.adv[i, idx] * float(A.cfg["research"]["max_participation"]) >= A.capital / A.K) & ~A._dtop[i, idx]
            bk, loose = buckets(idx, ok, A.sector, size[i, idx], M.adv[i, idx])
            F = FK[A.K]
            V = F.seat[:, i][:, idx]                                                              # [H, 池]；沒買到＝0、還賣不掉＝NaN
            done = F.matured[:, i]
            n_ok = np.isfinite(V).sum(1)
            ew = np.where(done & (n_ok > 0), np.nansum(V, axis=1) / np.maximum(n_ok, 1), np.nan)
            g = np.where(F.fill[i, idx], F.gross[:, i][:, idx] - 1, np.nan)
            nt = np.where(F.fill[i, idx], F.net[:, i][:, idx], np.nan)
            rk = np.stack([_pct(g[q]) if done[q] else np.full(len(idx), np.nan) for q in range(nh)])
            P = {"phase": phase, "date": sig[i], "h": h, "j": idx, "ok": ok, "relaxed": loose, "buyable": F.fill[i, idx], **{f"net{H}": F.net[q, i, idx] for q, H in enumerate(hs)}}
            for k, e in E.items():
                s = e["scores"][i]
                if s is None:
                    continue
                kw = e.get("kw") or {}
                K_ = int(kw.get("K") or A.K)
                if K_ not in FK:
                    FK[K_] = Fwd(M, A.capital, K_, cost or A.cost, hs)
                F = FK[K_]
                V = F.seat[:, i][:, idx]
                od = eligible(A, e["scores"], mem, i, kw.get("no_new"))
                pk = np.array(A.take(i, od[:400].tolist(), K_, kw.get("max_sector"), kw.get("corr")), int) if kw.get("corr") else pick(A, od, K_, kw.get("max_sector"))
                at = np.searchsorted(idx, pk)
                wr = F.weights(len(pk), "rank")
                b, bb, br_, bbr = F.basket(i, pk), F.basket_bench(i, pk), F.basket(i, pk, wr), F.basket_bench(i, pk, wr)
                pl = plans[k][i]
                pj, pw = (pl[0], pl[1]) if pl is not None else (np.zeros(0, int), np.zeros(0))
                rp, pb = (F.basket(i, pj, pw), F.basket_bench(i, pj, pw)) if pl is not None else (np.full(nh, np.nan),) * 2
                r = {"phase": phase, "i": i, "date": sig[i], "entry": days[F.entry[i]], "state": int(st[i]), "h": h, "model": k, "n": len(pk), "filled": int(F.fill[i, pk].sum()), "relaxed": int(loose[at].sum()) if len(pk) else 0, "turn": float(1 - len(np.intersect1d(pj, pk)) / max(1, K_))}
                cm = cp = cr = np.full(nh, np.nan)
                nc = 0
                if len(pk):
                    rng = _seed(phase, h, i, k)
                    pb_, lo_, gp_ = peers(at, idx, ok, A.sector, size[i, idx], M.adv[i, idx])
                    z1, z2 = draws(rng, pb_, n_ctrl, at), draws(rng, bk[at], n_ctrl)
                    nc = len(z1)
                    r |= {"relaxed": int(lo_.sum()), "match_gap": float(np.nanmean(gp_)) if np.isfinite(gp_).any() else np.nan}
                    if nc >= n_ctrl:                                                              # 湊不滿就不比，不縮小分母
                        z = V[:, z1].sum(2) / K_
                        with np.errstate(invalid="ignore"):
                            f = np.isfinite(z)
                            cm = np.where(f.mean(1) >= .9, np.nansum(z, 1) / np.maximum(f.sum(1), 1), np.nan)
                            cp = np.where(f.mean(1) >= .9, ((z < b[:, None]) & f).sum(1) / np.maximum(f.sum(1), 1) + .5 * ((z == b[:, None]) & f).sum(1) / np.maximum(f.sum(1), 1), np.nan)
                    if len(z2) >= n_ctrl:
                        z = V[:, z2].sum(2) / K_
                        f = np.isfinite(z)
                        cr = np.where(f.mean(1) >= .9, np.nansum(z, 1) / np.maximum(f.sum(1), 1), np.nan)
                r["controls"] = nc
                sr = _pct(s)
                P[f"s|{k}"] = sr.astype(np.float32)
                n16 = np.searchsorted(idx, pick(A, od[~np.isin(od, pk)], 16, kw.get("max_sector"), None))
                r["next"] = len(n16)
                net9 = V[:, n16]
                ends = F.last_exit(i, pk)
                for q, H in enumerate(hs):
                    if not done[q]:
                        r |= {f"ret{H}": np.nan}
                        continue
                    top = rk[q] >= .9
                    r |= {f"ret{H}": float(b[q]), f"b{H}": float(bb[q]), f"rr{H}": float(br_[q]), f"rb{H}": float(bbr[q]), f"rp{H}": float(rp[q]), f"pb{H}": float(pb[q]), f"ew{H}": float(ew[q]), f"cm{H}": float(cm[q]), f"cr{H}": float(cr[q]), f"cp{H}": float(cp[q]), f"ic{H}": T.rank_ic(s, g[q]), f"icn{H}": T.rank_ic(s, nt[q]), f"end{H}": int(ends[q]), f"open{H}": int((F.state[q, i, pk] == STUCK).sum()),
                          f"n9_{H}": float(np.nanmean(net9[q])) if np.isfinite(net9[q]).any() else np.nan, f"hit{H}": float(top[at].mean()) if len(pk) else np.nan, f"base{H}": float(top.sum() / max(1, np.isfinite(rk[q]).sum()))}
                    if H == A.H[h]:
                        d10 = np.minimum((sr * 10).astype(int), 9)
                        dec.append({"phase": phase, "date": sig[i], "h": h, "model": k, **{f"d{c}": float(np.nanmean(V[q][d10 == c]) - F.bench[q, i]) if ((d10 == c) & np.isfinite(V[q])).any() else np.nan for c in range(10)}})
                rows.append(r)
                n = len(pk)
                if n:
                    c = {"phase": np.full(n, phase), "i": np.full(n, i), "h": np.full(n, h), "model": np.full(n, k), "slot": np.arange(1, n + 1), "j": pk, "score": s[at].astype(float), "pct": sr[at], "filled": F.fill[i, pk]}
                    for q, H in enumerate(hs):
                        c |= {f"net{H}": np.where(F.fill[i, pk], F.net[q, i, pk], np.nan).astype(np.float32), f"b{H}": F.sbench[q, i, pk], f"x{H}": F.exit[q, i, pk], f"st{H}": F.state[q, i, pk]}
                    for m, v in c.items():
                        col.setdefault(m, []).append(v)
            if keep_pool:
                pool.append(pd.DataFrame(P))
        F = FK[A.K]
        for k, e in E.items():                                                                    # B 帳：連續資金
            x = A.play(h, plans[k] + [None] * (len(A.pos) - len(plans[k])))                       # 名單日只取前面一段時（研究用），後面當作不再下單
            nm = f"{h}|{k}|{phase}"
            navs[nm] = pd.Series(x["nav"], index=x["days"])
            stat.append({"phase": phase, "h": h, "model": k, "from": str(x["days"][0].date()), **L.stats(x), "min_cash": x["min_cash"]})
        b = L.buy_hold(M, A.start, A.capital, A.cost)
        navs[f"{h}|0050|{phase}"] = pd.Series(b["nav"], index=b["days"])
        stat.append({"phase": phase, "h": h, "model": "0050", "from": str(b["days"][0].date()), **L.stats(b), "min_cash": 0.0})
        log(f"  盲走 起點 {phase} {h}：{sum(1 for r in rows if r['h'] == h)} 筆（{len(E)} 個模型 × 交易日）")
    S = pd.DataFrame({m: np.concatenate(v) for m, v in col.items()})
    if len(S):
        S["ticker"] = np.array(M.tickers)[S["j"].to_numpy()]
        S["date"], S["entry"] = sig[S["i"].to_numpy()], days[F.entry[S["i"].to_numpy()]]
        for H in hs:
            x = S[f"x{H}"].to_numpy()
            S[f"exit{H}"] = pd.to_datetime(np.where(x >= 0, days.values[np.maximum(x, 0)], np.datetime64("NaT")))
            S[f"late{H}"] = np.where(x >= 0, x - (F.entry[S["i"].to_numpy()] + H), -1)
        S = S.drop(columns=[f"x{H}" for H in hs])
    P = pd.concat(pool, ignore_index=True) if pool else pd.DataFrame()
    if len(P):
        P["ticker"] = np.array(M.tickers)[P["j"].to_numpy()]
    return {"cohort": pd.DataFrame(rows), "seats": S, "pool": P, "deciles": pd.DataFrame(dec), "nav": navs, "stats": pd.DataFrame(stat), "days": days}
