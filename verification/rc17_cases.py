"""RC17 與另一份審查的反例，在同一支程式裡重放：只用兩個版本都有的入口，不改任何一邊的程式。
    python verification/rc17_cases.py                          # 跑現在這一版，和審查者要的答案比；全對離開碼 0
    python verification/rc17_cases.py --old <3.50.0 的資料夾>   # 兩版都跑，寫 docs/v3510/cases.csv
反例是人工設計的資料，用來查程式會不會發生那個行為；不是歷史損失，也不回扣舊績效。"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import inspect
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

HERE = Path(__file__).resolve().parents[1]


def run(root: Path) -> list[dict]:
    sys.path.insert(0, str(root))
    import contextlib
    import io

    import numpy as np
    import pandas as pd

    from kosto import catalog as C, forward as F, gauges as G, shadow as SH, tournament as T, verdicts as V
    new = importlib.util.find_spec("kosto.capgate") is not None
    D = 16
    out: list[dict] = []

    def rec(k, what, want, fn):
        try:
            v = fn()
        except Exception as e:  # noqa: BLE001
            v = f"{type(e).__name__}: {str(e)[:80]}"
        out.append({"工單": k, "反例": what, "應該": want, "得到": v})

    def world(late=True, n=1):
        days = pd.bdate_range("2026-01-05", periods=D)
        b = NS(days=days, tickers=list("ABCDEFGH"[:n]), meta={"etf_tickers": ["0050"], "etf_days": days},
               a={"R": np.zeros((D, n)), "OC": np.zeros((D, n)), "X_SELL": np.ones((D, n), bool), "BENCH": np.zeros(D), "ETF_OPEN": np.full((D, 1), 100.0), "ETF_CLOSE": np.full((D, 1), 100.0)})
        if late:                                                                            # 第 6～10 天賣不掉，第 11 天才賣掉；整段兩邊都漲 5%
            b.a["X_SELL"][6:11] = False
            b.a["R"][11, 0] = b.a["BENCH"][11] = .05
            b.a["ETF_OPEN"][11:] = b.a["ETF_CLOSE"][11:] = 105
        return b

    lst = lambda b, t, picks=("A",), w=(1.0,), h="short", days=5: {"date": str(b.days[t].date()), "h": h, "days": days, "picks": list(picks), "sealed": True, "w": list(w)}      # noqa: E731
    pp = lambda x: f"{100 * float(x):+.3f} 個百分點"                                                                                                                       # noqa: E731

    # ---------------------------------------------------------------- 01 封存截止（P0-A）
    res = {"protocol": {"last_date": "2026-12-29"}, "data_status": {"final": True}, "horizons": {"short": {"days": 5, "latest": {"picks": [{"ticker": "A", "w": 1.0}]}}}, "meta": {"built": "x"}}
    kx = {"date": "2026-12-29", "rows": {"KX": {"since": "2026-12-29", "short": {"picks": ["A"], "w": [1.0], "days": 5}}}}
    flag = lambda now: "正式" if T.log_picks({}, res, now=now)["picks_log"][0].get("sealed") else "不算"                                                                      # noqa: E731
    rec("01", "資料日 12/29，隔天上午 10 點才補寫的正式名單", "不算", lambda: flag("2026-12-30 10:00"))
    rec("01", "同一個時間補寫的影子線", "不算", lambda: "正式" if SH.seal({}, kx, res, now="2026-12-30 10:00")["KX"]["short"][0].get("sealed") else "不算")
    rec("01", "12/29 22:59（還沒到 23:00）", "不算", lambda: flag("2026-12-29 22:59"))
    rec("01", "12/29 23:00（資料定版、隔天開盤前）", "正式", lambda: flag("2026-12-29 23:00"))
    rec("01", "開盤集合競價開始收單的 08:30", "不算", lambda: flag("2026-12-30 08:30"))

    # ---------------------------------------------------------------- 02 逐席時鐘（P0-B）
    def late():
        b = world()
        e = F.entry_returns(b, [lst(b, 0)]).iloc[0]
        return pp(e["net_w"] - e["bench_net"])
    rec("02", "延賣五天、同一段兩邊都漲 5%：費後贏 0050 多少", "-0.300 個百分點", late)

    def ind():
        b = world()
        return f"{len(F.independent(b, F.entry_returns(b, [lst(b, 0), lst(b, 6)]), 'net_w')['short'])} 份"
    rec("02", "第一份還鎖在手上時發的第二份，算幾份獨立", "1 份", ind)

    # ---------------------------------------------------------------- 03 封存權重
    def sealed_w(w):
        b = world(late=False, n=2)
        b.a["R"][3] = [.10, -.10]
        return f"{100 * float(F.entry_returns(b, [lst(b, 0, ('A', 'B'), w)]).iloc[0]['ret_w']):+.1f}%"
    rec("03", "兩席 +10%、−10%，封存 90／10", "+8.0%", lambda: sealed_w((.9, .1)))
    rec("03", "兩席 +10%、−10%，封存 10／90", "-8.0%", lambda: sealed_w((.1, .9)))

    # ---------------------------------------------------------------- 04 上限一致（P0-C）
    ctx = {"stale": False, "final": True, "signoff": [], "today": "2027-06-01", "fills": {}}

    def cap(net, kill=None, h="mid", opt=False):
        """這一版畫面上的「此刻可新增」。3.50.0＝verdicts.pilot_cap；3.51.0＝capgate.gate（沒有任何授權）。"""
        if new:
            from kosto import capgate as CG
            return f"{CG.gate(h, CG.evidence(np.asarray(net, float), h) if len(net) else {'n': 0, 'need': 12, 'cap': 0.0, 'why': ''}, {'state': kill} if kill else None, ctx)['addable']:.0%}"
        return f"{V.pilot_cap(net, {'short': 5, 'mid': 20, 'long': 60}[h], h, killed=kill in ('停用', '退回基準'), pilot_opt_in=opt)['cap']:.0%}"
    rec("04", "開了成本試行開關、一份名單都沒有、沒有帳戶授權", "0%", lambda: cap([], opt=True))
    rec("04", "12 份交替 −0.8%、+3.2%（後驗正值機率約 81%），沒有授權", "0%", lambda: cap([-.008, .032] * 6))

    def both():
        """12 個月排序相關都是負的，同時 12 份交替 −1%、+5%：狀態與上限要一致。"""
        if new:
            return "人工檢視＋" + cap([-.01, .05] * 6, kill="人工檢視")
        k = V.kill("mid", np.array([-.01, .05] * 6), 20, monthly_ic=[-.03] * 12)
        return f"{k.get('state')}＋{cap([-.01, .05] * 6, kill=k.get('state'))}"
    rec("04", "排序能力 12 個月全負（人工檢視），同時 12 份 −1%、+5%", "人工檢視＋0%", both)

    # ---------------------------------------------------------------- 05 美股鎖名（P0-D）
    def us(miss):
        sys.path.insert(0, str(root / "scripts"))
        sp = importlib.util.spec_from_file_location("us6", root / "scripts" / "us_round6.py")
        m = importlib.util.module_from_spec(sp)
        sp.loader.exec_module(m)
        m.REP = {k: ("2016-01-01", None) for k in ("a", "b", "c", "全期")}
        TT, N, S0 = 71, 120, 5
        d = pd.bdate_range("2017-01-02", periods=TT)
        px = np.full((TT, N), 100.0)
        px[S0 + 61, 12] = 130.0                                                             # 第 13 名 60 天後漲 30%
        if miss:
            px[S0 + 1, 0] = np.nan                                                          # 只拿掉第 1 名隔天的開盤價
        cols = [f"S{i}" for i in range(N)]
        pool = pd.DataFrame(np.zeros((TT, N), bool), d, cols)
        pool.iloc[S0] = True
        X = np.tile(-np.arange(N, dtype=float), (TT, 1))
        ctl = [pd.DataFrame(np.random.default_rng(1).normal(size=(TT, N)), d, cols)]
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), np.errstate(all="ignore"):
            r = m.study({"SMOOTH": X}, ctl, pool, px, np.where(np.isfinite(px), px, 100.0), 0)
        return f"{100 * r[-1]['全期']['top']:+.3f}%"
    rec("05", "120 檔、第 13 名漲 30%：前一成減母池（價格完整）", "-0.250%", lambda: us(False))
    rec("05", "同上，只把第 1 名隔天開盤改成缺值", "-0.250%", lambda: us(True))

    # ---------------------------------------------------------------- 06 收益口徑（P0-E）
    def sh():
        b = world(late=False)
        r = SH.compare(b, {"KX": {"short": [lst(b, 0)]}}, [lst(b, 0)])[0]
        return pp(r.get("excess_net_net", r.get("vs_0050")))
    rec("06", "影子線和 0050 走勢完全相同：主要比較欄", "-0.300 個百分點", sh)

    # ---------------------------------------------------------------- 07 08 分族與登錄
    def fam():
        from kosto import plates as P
        return P.family_of("t_rmom240")
    rec("07", "殘差動能（t_rmom240）歸在哪一族", "動能", fam)

    def gate(w):
        from kosto import lines350 as L
        if new:
            from kosto import gatekeeper as K
            return {"ok": "放行", "blocked": "擋下"}.get(K.check({"variant_id": "ZZ", "weights": w, "preregistered_at": "2027-01-04", "kind": "line", "counts_toward_N": True}).get("state"), "擋下")
        return "擋下" if L.check_cap("ZZ", w) else "放行"
    rec("08", "跨市場沒重現的因子占 16%，其中一個換成改版名稱（t_lowidio_rc11）", "擋下", lambda: gate({"t_high252": .10, "t_lowidio_rc11": .06, "f_ep": .84}))

    # ---------------------------------------------------------------- 09 評分器
    full = {"ic_dev": .05, "t_dev": 3.1, "t_all": 3.1, "ic_holdout": .04, "ic_1y": .04, "coverage": .99, "asof": "2026-12-15", "file": "x"}
    best = {"pool": {"上市": .99, "上櫃": .97}, "front": True, "inc": True, "friction": True, "fwd": {"n": 12, "need": 12, "net_ok": True, "fills_ok": True}}
    rec("09", "全部證據都通過的因子拿幾分（滿分 10）", "10", lambda: f"{C.grade3('t_rs120', full, 1, best)[0]:g}" if hasattr(C, "grade3") else f"{C.grade2('t_rs120', full, 1, True, True)[0]:g}")

    # ---------------------------------------------------------------- 另一份審查
    rec("二-1", "模型已停用，系統狀態頁的模型信心寫什麼", "停用", lambda: G.mc({"n": 12, "cap": {"cap": 0.0, "need": 12}, "kill": {"state": "停用"}})["text"])

    def split():
        from kosto import ta as TA
        f = TA.adjust_factor
        n = len(inspect.signature(f).parameters)
        x = f(np.array([100.0, 10.0]), np.array([np.nan, 10.0])) if n == 2 else f(np.array([100.0, 10.0]))
        return f"{float(np.asarray(x, float).ravel()[0]):g}"
    rec("二-5", "一股拆十股：昨天的價格要乘多少", "0.1", split)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(HERE))
    ap.add_argument("--old", default="")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    if a.json:
        print("JSON" + json.dumps(run(Path(a.root)), ensure_ascii=False))
        return 0

    def sub(root):
        r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--json", "--root", str(root)], capture_output=True, text=True, cwd=str(root))
        if "JSON" not in r.stdout:
            raise RuntimeError(r.stderr[-800:])
        return json.loads(r.stdout.split("JSON", 1)[1])
    now = sub(HERE)
    old = {x["反例"]: x["得到"] for x in sub(Path(a.old))} if a.old else {}
    p = HERE / "docs" / "v3510" / "cases.csv"
    if not old and p.is_file():                                                             # 沒有舊版資料夾時，舊版那一欄沿用已存的紀錄
        old = {r["反例"]: r["3.50.0"] for r in csv.DictReader(p.open(encoding="utf-8-sig"))}
    bad = 0
    rows = []
    for x in now:
        ok = str(x["得到"]).replace("−", "-") == str(x["應該"]).replace("−", "-")
        bad += not ok
        rows.append({"工單": x["工單"], "反例": x["反例"], "應該": x["應該"], "3.50.0": old.get(x["反例"], ""), "3.51.0": x["得到"], "這一版": "對" if ok else "不對"})
        print(f"{'對　' if ok else '不對'} {x['工單']:<5}{x['反例']}｜應該 {x['應該']}｜3.50.0 {old.get(x['反例'], '')}｜現在 {x['得到']}")
    if a.old:
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"{len(rows)} 個反例，{len(rows) - bad} 個照審查者要的答案，{bad} 個不對")
    return int(bad > 0)


if __name__ == "__main__":
    raise SystemExit(main())
