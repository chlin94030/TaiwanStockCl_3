#!/usr/bin/env python3
"""審查者一鍵重現（3.51.0）。在解開的完整審查包根目錄執行：
    python -m venv .venv && . .venv/bin/activate && pip install -r requirements-lock.txt
    python verification/reproduce.py            # 約 2 分鐘：檔案雜湊、獨立重算、反例測試、決策檔、真實前瞻紀錄、B1b／B1c
    python verification/reproduce.py --full     # 另加全部測試（約 8 分鐘）
每一步印出通過或不符；任何一步不符，離開碼為 1。不連外部網路。"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENV = {k: v for k, v in os.environ.items() if not k.startswith("KOSTO_")}  # 審查者自己設過的 KOSTO_* 開關不影響結果
ROWS = []


def step(name, fn):
    t = time.time()
    try:
        ok, note = fn()
    except Exception as e:  # noqa: BLE001
        ok, note = False, f"{type(e).__name__}: {e}"
    ROWS.append((name, ok, note))
    print(f"{'通過' if ok else '不符'}  {name}（{time.time() - t:.0f} 秒）｜{note}", flush=True)


def sums():
    """逐檔核對雜湊。精簡審查包拿掉的檔寫在「審查包說明.md」，只有寫在那裡而且真的不存在的才不算；內容不同、或沒列出來卻不見，都算不符。"""
    note = ROOT / "審查包說明.md"
    gone = {x[2:].strip() for x in note.read_text(encoding="utf-8").split("拿掉的檔", 1)[-1].splitlines() if x.startswith("- ")} if note.is_file() else set()
    same, bad, cut = 0, [], 0
    for line in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        h, p = line.split("  ", 1)
        f = ROOT / p
        if f.is_file():
            ok = hashlib.sha256(f.read_bytes()).hexdigest() == h
            same += ok
            bad += [] if ok else [p]
        elif p in gone:
            cut += 1
        else:
            bad.append(p)
    return not bad and same > 0, f"{same} 個檔案相符，{len(bad)} 個不符" + (f"：{bad[:3]}" if bad else "") + (f"；{cut} 個舊截圖與 PDF 不在精簡包（清單在 審查包說明.md）" if cut else "")


def py(*a, tail=1, timeout=1800):
    r = subprocess.run([sys.executable, *a], cwd=ROOT, capture_output=True, text=True, timeout=timeout, env=ENV)
    out = [x for x in (r.stdout + r.stderr).splitlines() if x.strip()]
    return r.returncode == 0, " ".join(out[-tail:])[:300]


def tests(*pat):
    fs = sorted(x for p in pat for x in glob.glob(str(ROOT / p)))
    return py("-W", "error", "-m", "pytest", "-W", "error", "-q", "-p", "no:cacheprovider", *fs)


def decisions():
    fs = sorted((ROOT / "artifacts" / "decisions").glob("decision_*.json.gz"))
    if not fs:
        return False, "沒有決策檔"
    ok = True
    for f in fs:
        a, _ = py("-I", "verification/verify_decision.py", str(f))
        ok &= a
    return ok, f"{len(fs)} 份決策檔：分數、名次、順序、比重、合格池分差"


def evidence():
    code = ("import pickle,json;res=pickle.load(open('artifacts/results.pkl','rb'))['res'];e=res['evidence'];b=res['b1b'];"
            "print(json.dumps({'errors':e['errors'],'blocks':[k for k in ('mhead','simple','deciles','decay','pools','attribution') if e.get(k)],'b1b':list(b['h']),'today':e['mhead']['mid']['today']},ensure_ascii=False))")
    ok, s = py("-c", code)
    j = json.loads(s) if ok else {}
    return ok and not j["errors"] and len(j["blocks"]) == 6 and len(j["b1b"]) == 3, s


def evidence98():
    code = ("import pickle,json;res=pickle.load(open('artifacts/results.pkl','rb'))['res'];e=res['evidence2'];b=res['b1c'];v=res['verdicts']['rows'];"
            "print(json.dumps({'errors':e['errors'],'blocks':[k for k in ('tilts','caps','increments','chips','matched','horizons') if e.get(k)],'waterfall':len(b['waterfall']['rows']),'cap':[x['cap']['cap'] for x in v.values()],"
            "'multi':sorted(res['watch']['multi']),'openday':len(res['openday']['rows']),'lines':len(res['auto']['lines'])},ensure_ascii=False))")
    ok, s = py("-c", code)
    j = json.loads(s) if ok else {}
    return ok and not j["errors"] and len(j["blocks"]) == 6 and j["waterfall"] == 9 and j["cap"] == [0.0] * 3 and len(j["multi"]) == 3 and j["openday"] == 6, s


def real_lists():
    """公開的 42 份到期名單：由逐席明細＋證交所 0050 開盤價重算逐份費後與三種斜率，和隨附摘要一致。"""
    import numpy as np
    import pandas as pd
    d = ROOT / "docs" / "v3498" / "real"
    s, n = pd.read_csv(d / "seats.csv", dtype={"ticker": str}, encoding="utf-8-sig"), pd.read_csv(d / "lists.csv", encoding="utf-8-sig")
    p = pd.read_csv(ROOT / "docs" / "v3497" / "real" / "0050_twse_2026-11_12.csv", parse_dates=["date"])
    days, op = pd.DatetimeIndex([pd.Timestamp("2026-10-30"), *p["date"]]), np.r_[np.nan, p["open"]]
    c, worst, k = 2 * (0.001425 * 0.6 + 0.001) + 0.003, 0.0, 0
    for (dt, h), g in s[s["in_formal"]].groupby(["date", "h"]):
        r = n[(n["date"] == dt) & (n["h"] == h)].iloc[0]
        t = days.get_loc(pd.Timestamp(dt))
        worst = max(worst, abs(op[t + int(r["days"]) + 1] / op[t + 1] - 1 - r["bench_open_to_open"]), *(abs(float((g["ret_gross"] * g[w]).sum()) - c - r[x]) for w, x in (("w_equal", "net_eq"), ("w_half", "net_half"), ("w_current", "net_full"))))
        k += 1
    return k == 42 and worst < 5e-6, f"{k} 份到期名單，最大差 {worst:.1e}"


def catalog():
    import csv
    with open(ROOT / "docs" / "v3550" / "factors" / "catalog.csv", encoding="utf-8-sig") as f:
        t = list(csv.DictReader(f))
    ids = {r["id"] for r in t}
    sys.path.insert(0, str(ROOT))
    from kosto import catalog as C
    his = [json.loads(x) for x in (ROOT / "config" / "history_variants.jsonl").read_text(encoding="utf-8").splitlines() if x.strip() and not x.startswith("#")]
    miss = [h["id"] for h in his if C.history_to_id(h["version"], h["id"]) not in ids]
    return len(t) >= 430 and len(ids) == len(t) and not miss, f"{len(t)} 項，代號不重複；{len(his)} 個登錄版本全部對得到"


def composite():
    """真實單因子資料 → 八組權重的整體排序推估與實際影響力：重算一次，和隨附的兩個檔逐位元相同。"""
    fs = [*(ROOT / "docs" / "v3510" / "real" / n for n in ("composite_ic.csv", "influence_est.csv")), ROOT / "docs" / "v3510" / "family_bridge.csv", ROOT / "kosto" / "data" / "composite_ic.csv"]
    old = [f.read_bytes() for f in fs]
    ok, _ = py("verification/composite_ic.py")
    same = [a == f.read_bytes() for a, f in zip(old, fs)]
    for a, f in zip(old, fs):
        f.write_bytes(a)
    return ok and all(same), "composite_ic.csv、influence_est.csv、family_bridge.csv 重算相同" if all(same) else "重算結果不同"


def influence():
    code = ("import pickle,json;x=pickle.load(open('artifacts/results.pkl','rb'))['res']['influence'];"
            "g=[(h,k,sum(p['avg']['nominal']),sum(p['avg']['actual'])) for h,ls in x['h'].items() for k,p in ls.items()];"
            "print(json.dumps({'errors':x['errors'],'lines':len(g),'worst':max(max(abs(a-1),abs(b-1)) for _,_,a,b in g)}))")
    ok, s = py("-c", code)
    j = json.loads(s) if ok else {}
    return ok and not j["errors"] and j["lines"] == 27 and j["worst"] < 2e-3, s


def real_rc20():
    d, k = ROOT / "docs" / "v3540" / "real", ROOT / "kosto" / "data"
    fs = [*sorted(d.glob("rc20_*.csv")), *sorted(k.glob("rc20_real_*.csv"))]
    old = {f: f.read_bytes() for f in fs}
    ok, _ = py("verification/real_rc20.py")
    bad = [f.name for f in fs if f.read_bytes() != old[f]]
    return ok and len(fs) >= 9 and not bad, f"{len(fs)} 個檔重算相同" if not bad else f"不同：{bad}"


def rc20_pack():
    d = ROOT / "docs" / "v3550" / "pack"
    if not (d / "rc20_pack.npz").is_file():
        return True, "隨附資料包只放在《審查包》，這裡沒有；改看下一步"
    return py("-I", "verification/rc20_recompute.py", str(d / "rc20_pack.npz"), str(d), "--all")


def rc20_here():
    if not (ROOT / "artifacts" / "rc20_pack.npz").is_file():
        return False, "示範流程沒有產生 rc20_pack.npz"
    return py("-I", "verification/rc20_recompute.py")


def relay():
    """守候接力整晚模擬：固定亂數、只用標準函式庫，重算要和隨附的表一字不差。"""
    f = ROOT / "docs" / "v3580" / "relay.csv"                                 # v3.58.0 守候規則改了（60／150 分鐘），對的是新表；3.56.0 的舊表留在 docs/v3560/ 當紀錄
    old = f.read_bytes()
    ok, _ = py("verification/relay_sim.py", "600", str(f))
    same = f.read_bytes() == old
    f.write_bytes(old)
    return ok and same, f"{len(old.decode('utf-8-sig').splitlines()) - 1} 列重算相同" if same else "重算結果不同"


def pack():
    """交付檔案索引裡寫的每一個檔都真的在。"""
    d = ROOT / "docs" / "v3510"
    fs = [x.split("`")[1] for x in (d / "pack" / "INDEX.md").read_text(encoding="utf-8").splitlines() if x.startswith("| `")]
    miss = [f for f in fs if not (d / f).exists()]
    return len(fs) >= 25 and not miss, f"{len(fs)} 個檔" + (f"，缺 {miss}" if miss else "都在")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    print(f"Python {sys.version.split()[0]}｜{ROOT}")
    step("檔案雜湊 SHA256SUMS", sums)
    if not (ROOT / "artifacts" / "bundle.npz").is_file():
        step("產生示範資料並跑完一次每日研究（約 5～8 分鐘，只有第一次）", lambda: py("cli.py", "demo", "--stocks", "300", "--seed", "7"))
    step("真實因子表推估各組權重（12/24 報告），重算與隨附檔相同", real_rc20)
    step("3.58.0 新測試（RC23 反例、凍結與沒看過的段、整戶風險、應跑台帳、首頁）", lambda: tests("tests/test_v3580.py"))
    step("審查者的 16 個檢查（contracts23.py，原檔沒有改）", lambda: py("verification/contracts23.py", str(ROOT)))
    step("3.57.0 新測試（減字、有刻度的圖、分工與產業上限、美股龍頭、簡報、產業鏈、資料怎麼說）", lambda: tests("tests/test_v3570.py"))
    step("使用者 12/31 報告：名單有多像、航運有沒有比較強、追漲與拉回（不讀 App 的程式）", lambda: py("-I", "verification/real_1231.py"))
    step("3.56.0 新測試（守候接力、滿分 100、名單與圖）", lambda: tests("tests/test_v3560.py"))
    step("守候接力整晚模擬（正式程式、假時鐘；合成的公布時間）", relay)
    step("真實逐席：分數高的後來有沒有比較好", lambda: py("-I", "verification/seat_real.py"))
    step("滿分 100 的換算與母池分布", lambda: py("-I", "verification/score_map.py", tail=2))
    step("3.55.0 新測試（六項缺陷、逐日盲走、自動驗效）", lambda: tests("tests/test_v3550_*.py"))
    step("真實歷史報告：不匯入本專案重算", lambda: py("-I", "verification/rc21_real.py"))
    step("3.54.0 新測試（缺陷反例、帳本、權重、檢定、未來不變性、每日流程）", lambda: tests("tests/test_v3540_*.py"))
    step("不匯入本專案重做選股、成交、費用、淨值（隨附的合成資料包，全部 192 組設計）", rc20_pack)
    step("同一支重算程式，這台電腦剛產生的示範結果", rc20_here)
    step("RC18：席數、日曆、三個 0050、11/23、摩擦、權重橋、影子線（真實 12/24）", lambda: py("verification/real_rc18.py"))
    step("RC18：T01～T12 反例與 3.53.0 新測試", lambda: tests("tests/test_v3530_*.py"))
    step("RC18 指定的檔案（合成，驗格式與對帳）", lambda: py("verification/rc18_pack.py"))
    step("三個期間合計的誤放率（60,000 組）", lambda: py("verification/family_size.py"))
    step("兩份審查的 20 個反例，答案和審查者要的一樣", lambda: py("verification/rc17_cases.py"))
    step("RC17 第 4 節的 20 個數字，用真實名單重算", lambda: py("verification/real_lists.py"))
    step("使用者 12/24 報告的 49 份到期名單，不讀 App 的程式重算", lambda: py("verification/real_1224.py"))
    step("3.52.0 新測試（封存排程、誤報、五個面向、落後拆解、畫面）", lambda: tests("tests/test_v3520_*.py"))
    step("3.51.0 新測試（封存、時鐘、上限、治理、畫面、更新檢查）", lambda: tests("tests/test_v3510_*.py", "tests/test_v3501_release.py"))
    step("放行規則的誤放率（換一批亂數驗收，R＝8,000）", lambda: py("verification/decision_size.py", "--check", "--R", "8000"))
    step("不依賴本專案的重算 verify_standalone", lambda: py("-I", "docs/v3497/review/verify_standalone.py"))
    step("RC15 反例與 3.49.8 新測試", lambda: tests("tests/test_v3498_*.py"))
    step("真實前瞻名單逐席重算", real_lists)
    step("完整因子總表", catalog)
    step("3.49.9 新測試（損益帳、時點、統計、故障、美股、版面與短評）", lambda: tests("tests/test_v3499_*.py"))
    step("3.50.0 新測試（審查反例、四個自查錯誤、單一上限、跨頁一致、版面、照片）", lambda: tests("tests/test_v3500_*.py"))
    step("真實資料重算：整體排序推估與實際影響力", composite)
    step("各條線的影響力（合成資料，只驗流程）", influence)
    step("交付檔案索引", pack)
    step("RC14 反例與 3.49.7 測試", lambda: tests("tests/test_v3497_*.py"))
    step("帳本恆等式與報價規則（3.49.6）", lambda: tests("tests/test_v3496*.py"))
    step("當時決策檔", decisions)
    step("研究證據與 B1b（合成資料，只驗流程）", evidence)
    step("B1c、增量、停用線、多重試驗、開盤後（合成資料，只驗流程）", evidence98)
    if a.full:
        step("全部測試，任何警告都算失敗", lambda: tests("tests/test_*.py", "verification/test_*.py"))
    bad = [n for n, ok, _ in ROWS if not ok]
    print("\n全部通過" if not bad else "\n不符：" + "、".join(bad))
    sys.exit(1 if bad else 0)
