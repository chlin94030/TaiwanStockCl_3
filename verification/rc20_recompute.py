"""獨立重算（只用 numpy、pandas，不匯入 kosto）：讀 rc20_pack.npz，從因子百分位、母池成員、行情，一天一天重做選股、下單、成交、費用、淨值，
再和 App 寫的 evidence/rc20/nav_<期間>.csv 比。算法照 docs/v3.54.0_protocol.md 第 3、4 節寫，和專案的程式是兩份不同的實作。

    python verification/rc20_recompute.py [rc20_pack.npz] [nav 所在資料夾，或 rc20_evidence.zip] [--all]
預設讀 artifacts/；沒有 --all 時每個期間只算三組：核心、核心＋籌碼＋KOSTO 半額、開發期重選（寫死），約一分鐘。
"""
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def tick(p):
    return .01 if p < 10 else .05 if p < 50 else .1 if p < 100 else .5 if p < 500 else 1.0 if p < 1000 else 5.0


def pool_rank(u):
    """同一天、同一個母池裡的平均名次，(名次＋0.5)÷有效檔數−0.5；0＝缺值，給中性 0。"""
    out = np.zeros(u.shape)
    for j in range(u.shape[1]):
        ok = u[:, j] > 0
        if ok.any():
            out[ok, j] = (pd.Series(u[ok, j].astype(float)).rank(method="average").to_numpy() - 1 + .5) / ok.sum() - .5
    return out


def load(path):
    z = np.load(path, allow_pickle=False)
    m = json.loads(str(z["meta"]))
    shp = z["R"].shape
    bits = lambda k, s: np.unpackbits(z[k])[: s[0] * s[1]].reshape(s).astype(bool)      # noqa: E731
    d = {k: z[k].astype(float) for k in ("R", "OC", "GAP", "px", "adv", "vol", "br", "boc", "bgap")}
    d |= {"buy": bits("buy", shp), "sell": bits("sell", shp), "dtop": bits("dtop", z["px"].shape), "pos": z["pos"].astype(int), "days": z["days"], "tickers": z["tickers"], "U": z["U"]}
    d["mem"] = {h: np.split(z[f"mem_{h}"].astype(int), np.cumsum(z[f"len_{h}"])[:-1]) for h in m["pool"]}
    return d, m


def choose(d, m, h, coeff):
    """每一期的名單與權重：扣掉流動性不足與 M 頭，前 8 名；已持有的在前 20／16／20 名就續抱。"""
    K, nt, S = m["K"], max(1, m["H"][h] // m["step"]), len(d["pos"])
    js, w = [m["factors"].index(f) for f in coeff], np.array(list(coeff.values()))
    prev, plan, w0 = [[] for _ in range(nt)], [None] * S, np.linspace(1.5, .5, K) / K
    for i in range(m["start"], S):
        idx, sl = d["mem"][h][i], (i - m["start"]) % nt
        if not len(idx):
            prev[sl] = []
            continue
        s = pool_rank(d["U"][i][idx][:, js]).astype(np.float32) @ w
        ok = (d["adv"][i, idx] * m["max_participation"] >= m["capital"] / K) & ~d["dtop"][i, idx]
        order = [int(idx[q]) for q in np.argsort(-np.where(ok, s, -np.inf), kind="stable")[: int(ok.sum())]]
        sc = dict(zip(idx.tolist(), s.tolist()))
        near = set(order[: max(K, int(round(K * m["hold"][h])))])
        keep = sorted([j for j in prev[sl] if j in near], key=lambda j: -sc[j])[:K]
        pick = sorted(keep + [j for j in order if j not in keep][: K - len(keep)], key=lambda j: -sc[j])
        prev[sl] = pick
        x = w0[: len(pick)]
        plan[i] = (pick, x, 0.0 if m["residual"][h] == "cash" else max(0.0, 1 - float(x.sum())))
    return plan


def account(d, m, h, plan):
    """逐日帳：先賣後買、預算先定、買不到留現金、賣不掉天天再試、整股、有低消。回傳每天收盤淨值（起始＝1）。"""
    c, cap, D, S = m["cost"], m["capital"], len(d["br"]), len(d["pos"])
    nt = max(1, m["H"][h] // m["step"])
    e0 = d["pos"][m["start"]] + 1
    op, cl = np.ones_like(d["R"]), np.ones_like(d["R"])
    eo, ec = np.ones(D), np.ones(D)
    for t in range(1, D):
        op[t], eo[t] = cl[t - 1] * (1 + d["GAP"][t]), ec[t - 1] * (1 + d["bgap"][t])
        cl[t], ec[t] = op[t] * (1 + d["OC"][t]), eo[t] * (1 + d["boc"][t])
        cl[t] = cl[t - 1] * (1 + d["R"][t])                                       # 收盤用當天總報酬，避免開盤缺值時走樣
        ec[t] = ec[t - 1] * (1 + d["br"][t])

    def fee(i, j, a, sell):
        f = max(np.floor(a * c["fee"]), c["min_fee"])
        if j is None:
            return f + (a * c["etf_tax"] if sell else 0) + a * c["etf_slip"]
        p = d["px"][i, j]
        return f + (a * c["tax"] if sell else 0) + a * max(c["floor"], c["ticks"] * tick(p) / p) + (a * c["impact"] * d["vol"][i, j] * (a / d["adv"][i, j]) ** .5 if d["adv"][i, j] > 0 else 0)
    nav = np.zeros(D)
    for k in range(nt):
        cash, unit, eu, late = cap / nt, {}, 0.0, {}
        turn = {d["pos"][i] + 1: i for i in range(m["start"] + k, S, nt)}
        for t in range(e0, D):
            if t in turn:
                i, late = turn[t], {}
                pick, w, we = plan[i] or ([], [], 0.0)
                V = cash + sum(u * op[t, j] for j, u in unit.items()) + eu * eo[t]
                want = {j: float(x) * V for j, x in zip(pick, w)}
                for j in list(unit):
                    v, g = unit[j] * op[t, j], want.get(j, 0.0)
                    if v - g > 1e-9:
                        if d["sell"][t, j]:
                            cash += v - g - fee(i, j, v - g, True)
                            unit[j] = g / op[t, j]
                            if g == 0:
                                del unit[j]
                        elif g == 0:
                            late[j] = i
                ev, ew = eu * eo[t], we * V
                if ev - ew > 1:
                    cash += ev - ew - fee(i, None, ev - ew, True)
                    eu = ew / eo[t]
                buys, miss = [], 0.0
                for j, g in want.items():
                    a = g - unit.get(j, 0.0) * op[t, j]
                    if a <= 1e-9:
                        continue
                    p = d["px"][i, j] * (1 + d["GAP"][t, j])
                    q = np.floor(min(a, c["participation"] * d["adv"][i, j]) / p) * p
                    if d["buy"][t, j] and q > 0:
                        buys.append((j, q, p))
                    else:
                        miss += a
                eb = max(0.0, ew - eu * eo[t])
                eb = eb if eb > 1 else 0.0
                need = (sum(q for _, q, _ in buys) + miss + eb) * (1 + c["fee"] + max(c["floor"], .002)) + c["min_fee"] * (len(want) + 1)
                f = min(1.0, max(0.0, cash) / need) if need > 0 else 1.0
                for j, q, p in buys:
                    q = np.floor((q * f if f < 1 else q) / p + 1e-9) * p
                    if q > 0:
                        cash -= q + fee(i, j, q, False)
                        unit[j] = unit.get(j, 0.0) + q / op[t, j]
                if eb * f > 1:
                    cash -= eb * f + fee(i, None, eb * f, False)
                    eu += eb * f / eo[t]
            else:
                for j, i in list(late.items()):
                    if d["sell"][t, j]:
                        a = unit.pop(j) * op[t, j]
                        cash += a - fee(i, j, a, True)
                        del late[j]
            nav[t] += cash + sum(u * cl[t, j] for j, u in unit.items()) + eu * ec[t]
    return nav[e0:] / cap


def main() -> int:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    p = Path(args[0]) if args else ROOT / "artifacts" / "rc20_pack.npz"
    folder = Path(args[1]) if len(args) > 1 else ROOT / "artifacts" / "evidence" / "rc20"
    d, m = load(p)
    print(f"{'合成資料，不是績效' if m['synthetic'] else '真實資料的歷史重播'}｜{d['R'].shape[1]} 檔、{d['days'][0]}～{d['days'][-1]}")
    worst, rows = 0.0, []
    for h in m["pool"]:
        ref = pd.read_csv(io.BytesIO(zipfile.ZipFile(folder).read(f"nav_{h}.csv")) if folder.suffix == ".zip" else folder / f"nav_{h}.csv", encoding="utf-8-sig")
        ks = list(m["designs"][h]) if "--all" in sys.argv else ["C0K0X0N0", "C1K1X0N0", "DEV"]
        for k in ks:
            mine = account(d, m, h, choose(d, m, h, m["designs"][h][k]))
            col = "CORE" if k == "C0K0X0N0" else "FIX.DEV" if k == "DEV" else f"RC20.{k}"
            gap = float(np.abs(mine - ref[col].to_numpy()).max())
            worst = max(worst, gap)
            rows.append({"期間": h, "模型": col, "我算的期末": round(float(mine[-1]), 6), "App 的期末": round(float(ref[col].iloc[-1]), 6), "逐日最大差": f"{gap:.1e}"})
    print(pd.DataFrame(rows).to_string(index=False))
    ok = worst < 1e-5                                                          # 資料包用 32 位元存行情，累乘兩千天的捨入差
    print(f"{'一致' if ok else '不一致'}：逐日最大差 {worst:.1e}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
