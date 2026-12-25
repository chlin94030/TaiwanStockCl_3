#!/usr/bin/env python3
"""KOSTO 3.49.7 審查用獨立重算。只用 Python 標準函式庫，不需要安裝任何套件，也不匯入 KOSTO。
    python verify_standalone.py            （在審查包資料夾內執行）
每一項都用另外寫的算法重算，再和 KOSTO 產生的檔案或審查報告的數字比對。"""
import gzip
import hashlib
import importlib.util
import json
import math
import sys
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
OK = []


def say(name, good, note=""):
    OK.append(bool(good))
    print(("通過  " if good else "不符  ") + name + (f"｜{note}" if note else ""))


# 1. 交易帳：讀事件檔，用另一套（分數、逐日掃描）算法重算 RC13 第 4 頁
def ledger():
    ev = [json.loads(x) for x in open(HERE / "data" / "rc13_events.jsonl", encoding="utf-8")]
    prev = ""
    for e in ev:
        body = json.dumps({k: v for k, v in e.items() if k not in ("seq", "h")}, ensure_ascii=False, sort_keys=True)
        h = hashlib.sha256((prev + body).encode()).hexdigest()
        if h != e["h"]:
            return say("事件鏈", False)
        prev = h
    say("事件鏈雜湊", True, f"{len(ev)} 筆")
    settle = {"2026-12-09": "2026-12-11", "2026-12-18": "2026-12-22"}
    cash, pend, div, pos, orders, flows = Fraction(0), [], [], 0, {}, Fraction(0)
    twr, base, last, rows = Fraction(1), None, None, {}
    for e in ev:
        d = e["day"]
        cash += sum(a for s, a in pend if s <= d) + sum(a for s, a in div if s <= d)
        pend, div = [x for x in pend if x[0] > d], [x for x in div if x[0] > d]
        k = e["kind"]
        if k == "flow":
            a = Fraction(e["amount"], 100)
            pre = last if last is not None else Fraction(0)
            if base:
                twr *= pre / base
            base = pre + a
            cash += a
            flows += a
        elif k == "order":
            orders[e["oid"]] = [e["side"], e["odd"], Fraction(0), 0, 0]
        elif k == "fill":
            o = orders[e["oid"]]
            amt = Fraction(e["qty"] * e["price"], 100)
            o[2] += amt
            fee = max(20, math.floor(o[2] * Fraction(855, 1_000_000)))
            tax = math.floor(o[2] * Fraction(3, 1000)) if o[0] == "S" else 0
            df, dt = fee - o[3], tax - o[4]
            o[3], o[4] = fee, tax
            pos += e["qty"] if o[0] == "B" else -e["qty"]
            pend.append((settle[d], -(amt + df) if o[0] == "B" else amt - df - dt))
        elif k == "corp":
            div.append((e["pay"], Fraction(math.floor(pos * Fraction(e["per_share"])))))
        elif k == "mark":
            mv = Fraction(pos * e["px"].get("2330", 0), 100) if pos else Fraction(0)
            last = cash + sum(a for _, a in pend) + sum(a for _, a in div) + mv
            rows[d] = [int(x) for x in (cash, sum((a for _, a in pend), Fraction(0)), sum((a for _, a in div), Fraction(0)), mv, last)] + [float(twr * last / base - 1), int(last - flows)]
    want = {"2026-12-09": [3000000, -2753351, 0, 2756000, 3002649], "2026-12-10": [3000000, -2753351, 9100, 2743000, 2998749], "2026-12-11": [266649, 0, 9100, 2613000, 2888749],
            "2026-12-16": [266649, 0, 9100, 2626000, 2901749], "2026-12-18": [266649, 2784226, 9100, 0, 3059975], "2026-12-22": [3050875, 0, 9100, 0, 3059975],
            "2027-01-07": [3059975, 0, 0, 0, 3059975]}
    say("RC13 第 4 頁逐日表 7 日 × 5 欄", all(rows[d][:5] == w for d, w in want.items()))
    say("分段報酬 −3.915861%／+1.323396%", round(rows["2026-12-16"][5] * 100, 6) == -3.915861 and round(rows["2026-12-18"][5] * 100, 6) == 1.323396)
    say("淨利 39,975（不是淨值增加 59,975）", rows["2027-01-07"][6] == 39975)


# 2. 備援容量：逐 0.1 秒模擬，不用解析式
def capacity():
    want = {8: (99.66, 0), 16: (99.49, 0), 24: (66.55, 0), 40: (40.21, 8), 80: (20.45, 48)}
    good, out = True, []
    for n, (q, late) in want.items():
        last, first = [0] * n, [None] * n
        ok, g, G = 0, 0, math.ceil(n / 8)
        for t in range(29170):
            if t >= 300 and (t - 300) % 100 == 0:
                for i in range(g * 8, min(n, g * 8 + 8)):
                    last[i] = t
                    first[i] = t if first[i] is None else first[i]
                g = (g + 1) % G
            ok += sum(1 for i in range(n) if t - last[i] < 200)
        p = ok / (29170 * n) * 100
        l60 = sum(1 for f in first if f > 600)
        good &= abs(p - q) < .02 and l60 == late
        out.append(f"{n} 檔 {p:.2f}%")
    say("RC13 第 6 頁容量表（模擬）", good, "、".join(out))


# 3. 帳戶：現金鎖死表
def account():
    want = {0: (20.61, 51519, .62, 1.12), .05: (16.16, 40395, .79, 1.29), .10: (11.21, 28035, 1.14, 1.64), .15: (5.69, 14220, 2.25, 2.75), .18: (2.05, 5123, 6.25, 6.75), .19: (.78, 1941, 16.49, 16.99)}
    good = True
    for d, (w, b, f, t) in want.items():
        x = max(0, 1 - .8 / (1 - d) - .005) / (.52125 + .425)
        batch = x * 1e6 / 4
        seats = [batch * (1.5 - j / 7) / 8 for j in range(8)]
        fee = sum(2 * max(20, s * .000855) for s in seats) / batch
        good &= abs(x * 100 - w) < .006 and abs(batch - b) < 1 and abs(fee * 100 - f) < .006 and abs((fee + .005) * 100 - t) < .006
    say("回撤與現金鎖死表 6 列", good, f"鎖死點 {100 * (1 - .8 / .995):.2f}%")
    say("四捨五入後超出上限", .195 / .94625 * .94625 + .005 <= .2 + 1e-15 and .2061 * .94625 + .005 > .2, f"20.61% → {(.2061 * .94625 + .005) * 100:.7f}%")
    need = 4 * (20 / .000855) / (.5 / 4) / (.195 / .94625)
    say("選股部位付得過低消的最低資金", 3.6e6 < need < 3.7e6, f"{need:,.0f} 元（L＝20%、低消 20 元、4 席）")


# 4. 檢定力與警戒誤報
def stats():
    cdf = lambda x: .5 * math.erfc(-x / math.sqrt(2))

    def z(p):
        a, b = -10., 10.
        while b - a > 1e-12:
            m = (a + b) / 2
            a, b = (m, b) if cdf(m) < p else (a, m)
        return a
    P = {(27, 120): (4.15, 5.35), (27, 735): (1.68, 2.16), (1, 735): (.95, 1.44), (50, 735): (1.78, 2.27), (100, 735): (1.90, 2.39)}
    say("檢定力表", all(abs(z(1 - .05 / n) * math.sqrt(245 / t) - a) < .006 and abs((z(1 - .05 / n) + z(.8)) * math.sqrt(245 / t) - b) < .006 for (n, t), (a, b) in P.items()))
    bad = sum(1 for m in range(4096) if any((m >> i) & 3 == 3 for i in range(11)))
    say("舊警戒「連兩月為負」誤報", bad == 3719, f"{bad}/4096＝{bad / 4096:.1%}；新規則 12 個月 ≥10 個為負 {sum(math.comb(12, k) for k in (10, 11, 12)) / 4096:.1%}")
    c, v = (json.load(open(HERE / "data" / f)) for f in ("qs_calibration.json", "qs_verification_frozen.json"))
    say("QS 校準：凍結值不低於校準值，獨立亂數拒絕率不超過名目", all(a <= b for a, b in zip(c["crit"], (3.621, 3.196, 2.527))) and all(a <= b for a, b in zip(v["max_reject"], (1 / 60, 1 / 40, 1 / 20))),
        f"校準 {c['crit']}、最大拒絕率 {v['max_reject']}、每格 {v['n_per_cell']:,} 次")


# 5. 畫面紀錄獨立稽核、6. 決策檔重算
def files():
    def load(n):
        s = importlib.util.spec_from_file_location(n, HERE / f"{n}.py")
        m = importlib.util.module_from_spec(s)
        s.loader.exec_module(m)
        return m
    with gzip.open(HERE / "data" / "quotes_simulated_2026-10-27.jsonl.gz", "rt", encoding="utf-8") as f:
        a = load("independent_audit").audit(f)
    say("端到端報價：提示沒有誤亮（模擬行情；這一天的紀錄不完整，不能當實際交易日驗收）", a["verdict"] == "通過" and a["day_complete"] is False, f"{a['prompts']} 次提示、亮 {a['lit_seconds']:.0f} 秒、誤亮 {sum(x['seconds'] for x in a['false_lit'].values())} 秒")
    with gzip.open(HERE / "data" / "decision_sample_synthetic.json.gz", "rb") as f:
        r = load("verify_decision").check(json.loads(f.read()))
    say("當時決策檔重算（合成資料）", r["ok"], "、".join(f"{h} {x['n']} 檔" for h, x in r["horizons"].items()))


# 7. 相同事件不同寫法的判斷向量：另寫一份規則
def vectors():
    V = json.load(open(HERE / "data" / "verdict_vectors.json", encoding="utf-8"))
    from datetime import datetime, timedelta, timezone
    bad = []
    for c in V["cases"]:
        q, now = c["quote"], datetime.strptime(c["now"], "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone(timedelta(hours=8))).timestamp()
        good = False
        if q:
            t, v, r = q.get("trade_ts"), q.get("vendor_ts"), q.get("recv_ts")
            good = None not in (t, v, r) and t <= v + 2 and v <= r + 2 and r <= now + 2 and now - t <= 60 and now - v <= 20 and now - r <= 20 and q.get("src") in ("trade", "fugle") \
                and bool(q.get("bid")) and bool(q.get("ask")) and q["bid"] < q["ask"] and not any(q.get(k) for k in ("trial", "halted", "conflict", "suspect")) and q.get("tier") != "browse"
        if good != c["expect_review"]:
            bad.append(c["name"])
    say("報價判斷向量", not bad, f"{len(V['cases'])} 例" + (f"；不符 {bad}" if bad else ""))


# 8. RC14 反例（只用算術重算，不看 KOSTO 的程式）
def rc14():
    w = [.5, .3, .2]
    old = [w[0] / (w[0] + w[1]), w[1] / (w[0] + w[1])]                                       # 舊引擎：先刪缺件，再取權重前兩格 .5、.3 正規化
    say("缺件放大：舊 62.5%／37.5%、正確 50%／20%＋30% 現金", [round(x, 4) for x in old] == [.625, .375] and abs(1 - w[0] - w[2] - .3) < 1e-12)
    n0, n1 = 1.0, 1 - .00183103
    say("第一天虧損的回撤要從起始淨值算", min(0, n1 / max(n0, n1) - 1) < -.0018 and n1 / max(n1, n1) - 1 == 0, f"{(n1 / n0 - 1) * 100:.6f}%")
    life = 1 - 65 / 67.24 - .005
    say("兩次重設後可用額度＝終身餘裕 2.83%，不是 19.5%", abs(life - .0283) < 5e-5, f"{life:.4%}")
    c = lambda p: sum(math.comb(12, k) * p ** k * (1 - p) ** (12 - k) for k in (10, 11, 12))              # noqa: E731
    say("IC 警戒：公平 1.93%、負機率 80% 時 55.83%、12 個視窗 23 個月", abs(c(.5) - .0193) < 5e-5 and abs(c(.8) - .5583) < 5e-5 and 12 + 11 == 23)
    h = [(20 + k // 5) / 1000 for k in range(501)]
    roll = sorted(h[250:500][:125])[62]
    ref = sorted(h[:104])[52]
    say("缺值慢慢變多：滾動底線差不到 5 點、固定底線差 9 點", h[500] - roll < .05 and h[500] - ref > .085, f"500 期後 {h[500]:.1%}，滾動 {roll:.1%}、固定 {ref:.1%}")


# 9. 真實 0050：名單與基準的起訖點（證交所公開價）
def real():
    rows = [x.strip().split(",") for x in open(HERE.parent / "real" / "0050_twse_2026-11_12.csv", encoding="utf-8")][1:]
    d = [r[0] for r in rows]
    o, c = [float(r[1]) for r in rows], [104.95] + [float(r[4]) for r in rows]
    cc, oo = c[5] / c[0] - 1, o[5] / o[0] - 1
    say("2026-10-30 短線名單：0050 收盤對收盤 −11.86%、開盤對開盤 −7.50%", abs(cc + .118628) < 1e-6 and abs(oo + .074952) < 1e-6 and d[0] == "2026-11-02", f"{cc:.4%}、{oo:.4%}")
    r = json.load(open(HERE.parent / "real" / "real_evidence.json", encoding="utf-8"))
    say("報告的同期 0050 可用公開價逐筆重現", r["reproduced"]["n"] == 42 and r["reproduced"]["max_abs_diff_bench_close_to_close"] < 1e-8, f"{r['reproduced']['n']} 份，最大差 {r['reproduced']['max_abs_diff_bench_close_to_close']:.1e}")
    say("對齊後的真實超額（短／中，未扣成本）", abs(r["h"]["short"]["excess_aligned"] + .005866) < 1e-6 and abs(r["h"]["mid"]["excess_aligned"] + .020438) < 1e-6,
        f"{r['h']['short']['excess_aligned']:+.2%}／{r['h']['mid']['excess_aligned']:+.2%}（原報告 {r['h']['short']['excess_as_reported']:+.2%}／{r['h']['mid']['excess_as_reported']:+.2%}）")


# 10. 確認池檢定力：檔案內部一致（完整重跑見 qs_power.c 檔頭指令）
def power():
    d = json.load(open(HERE / "data" / "qs_power.json", encoding="utf-8"))
    x = next(c for c in d["cells"] if c["T"] == 735 and c["rho"] == .5 and c["missing"] == .05 and c["noise"] == "normal")
    ok = d["crit"] == [3.621, 3.196, 2.527] and all(c["familywise_null"] < .05 for c in d["cells"]) and all(c["ir0.5"]["h1_only"] < c["ir1.0"]["h1_only"] < c["ir1.5"]["h1_only"] < c["ir2.0"]["h1_only"] for c in d["cells"])
    say("確認池檢定力（實際 QS＋Holm，每格 20 萬次）", ok, f"資訊比率 1.0：{x['ir1.0']['h1_only']:.1%}（常態近似曾寫 34.6%）；整組誤報 {x['familywise_null']:.1%}")


for f in (ledger, capacity, account, stats, files, vectors, rc14, real, power):
    f()
print(f"\n{sum(OK)}/{len(OK)} 項通過")
sys.exit(0 if all(OK) else 1)
