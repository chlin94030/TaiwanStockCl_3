"""3.58.0 守候接力的整晚模擬（給審查者重跑；只用標準函式庫，不連網）。

用的是正式程式 scripts/fresh_check.py 的 decide()（3.55.0 起就在用的判斷）與 wait()／tally()／pending()（3.56.0 新增），只換掉時鐘、證交所與 GitHub。
假設（不是量到的）：每一個定時觸發各自有 p 的機會真的被 GitHub 執行，晚到 0～60 分鐘；收盤價 14:40～15:10、法人 15:50～16:30、融資券 21:00～21:40 公布；每跑一輪 25 分鐘。
GitHub 不公布漏掉的比例，所以列出一整排 p，讓審查者自己選相信哪一個。
用法：python verification/relay_sim.py [天數] [輸出.csv]"""
import csv
import datetime as dt
import importlib.util
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
s_ = importlib.util.spec_from_file_location("fc", ROOT / "scripts" / "fresh_check.py")
FC = importlib.util.module_from_spec(s_)
s_.loader.exec_module(FC)
DAY, YST = dt.date(2026, 12, 30), "2026-12-29"
HOL = FC.local_holidays(2026) | FC.local_holidays(2027)
RUN = 25
M = lambda m: dt.datetime(2026, 12, 30, tzinfo=FC.TPE) + dt.timedelta(minutes=m)                      # noqa: E731


def crons(name: str) -> list[float]:
    """流程檔裡真正的定時觸發（UTC），換成台北 12/30 中午到 12/31 07:50 的分鐘數。"""
    out = []
    for mi, hh in re.findall(r'cron: "(\S+) (\S+) \* \* \S+"', (ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")):
        hs = [h for x in hh.split(",") for h in (range(int(x.split("-")[0]), int(x.split("-")[1]) + 1) if "-" in x else [int(x)])]
        out += [(h + 8) * 60 + int(m) for h in hs for m in mi.split(",")]
    return sorted(x for x in out if 12 * 60 <= x < 24 * 60 + 470)


PIPE, AUTO = crons("pipeline.yml"), crons("autopilot.yml")


WIDE = {k: 1e9 for k in FC.NEAR}                                       # 3.56.0、3.57.0：整段空檔都守
SAVE = dict(FC.NEAR)                                                   # 3.58.0 的正式設定


def night(rng: random.Random, p: float, relay: bool, auto: bool, near: dict = WIDE, longest: float = 320 * 60) -> dict:
    """一個交易日：回傳每一樣東西進到 App 的時間、守候占用的分鐘數、跑了幾輪。near＝離公布還有幾分鐘以內才守（3.56.0 沒有這個限制；3.58.0 有）。"""
    FC.NEAR, FC.WAIT_MAX = near, longest
    soon = lambda m: (lambda q: q is not None and (q[3] - M(m)).total_seconds() / 60 <= near.get(q[0], 60))(FC.pending(st, M(m), HOL))      # noqa: E731
    late = lambda xs: [x + rng.uniform(0, 60) for x in xs if rng.random() < p]                         # noqa: E731
    trig = sorted([(x, "schedule") for x in late(PIPE)] + ([(x, "feed") for x in late(AUTO)] if auto else []))
    pub = {"price": rng.uniform(880, 910), "institutional": rng.uniform(950, 990), "margin": rng.uniform(1260, 1300), "seal": 23 * 60.0}
    st = {"complete": True, "research": {"data_date": YST}, "latest": {"institutional": YST, "margin": YST}, "seal": {"official": YST}, "relay": None}
    got, idle, n, free = {}, 0.0, 0, 0.0
    while trig:
        t, ev = trig.pop(0)
        if t < free or t >= 24 * 60 + 470:                                                              # 有人在跑或在守：這次馬上結束
            continue
        now = [M(t)]
        if (ev == "feed" and FC.pending(st, now[0], HOL) is None) or (relay and not soon(t)):
            continue
        if relay:
            slept = lambda s: now.__setitem__(0, now[0] + dt.timedelta(seconds=s))                      # noqa: E731
            skip, _ = FC.wait(lambda: st, lambda: now[0], slept, "schedule" if ev == "schedule" else "workflow_dispatch", HOL,
                              lambda k, d: now[0] >= M(pub[k]), lambda: 0, lambda: trig.insert(0, (((now[0] - M(0)).total_seconds() / 60) + 1, "handoff")) or True, lambda *_: None)
            e = (now[0] - M(0)).total_seconds() / 60
            idle += e - t
        else:
            skip, e = FC.decide(st, now[0], HOL)[0], t
        free = e + 1
        if skip:
            trig.sort()
            continue
        n, end = n + 1, e + RUN
        for k, f in (("price", lambda v: st["research"].__setitem__("data_date", v)), ("institutional", lambda v: st["latest"].__setitem__("institutional", v)), ("margin", lambda v: st["latest"].__setitem__("margin", v))):
            if e >= pub[k] and k not in got:
                f(str(DAY))
                got[k] = end
        if e >= pub["seal"] and "margin" in got and "price" in got and "seal" not in got:
            st["seal"]["official"], got["seal"] = str(DAY), end
        free = end
        if relay:
            st["relay"] = FC.tally(st, st.get("relay"), M(end), HOL)
            if FC.pending(st, M(end), HOL) and soon(end) and int((st["relay"] or {}).get("n") or 0) < FC.TRIES:
                trig.append((end + 1, "handoff"))
        trig.sort()
    return {"got": got, "idle": idle, "n": n}


PLANS = (("3.55.0：每次看一眼", False, False, WIDE, 320 * 60), ("3.57.0：整段空檔都守＋autopilot.yml", True, True, WIDE, 320 * 60), ("只守最後 60 分鐘", True, True, dict.fromkeys(SAVE, 60), 150 * 60), ("3.58.0：最後 60 分鐘，封存放寬到 110 分鐘", True, True, SAVE, 150 * 60),
         ("最後 120 分鐘，封存 150 分鐘", True, True, {**dict.fromkeys(SAVE, 120), "seal": 150}, 180 * 60))


def main(days: int = 2000, out: str = "") -> list[dict]:
    rows = []
    for p in (.03, .05, .10, .20, .30, .50, 1.0):
        for zh, relay, auto, near, lim in PLANS:
            r = [night(random.Random(1000 * int(p * 100) + i), p, relay, auto, near, lim) for i in range(days)]
            have = lambda k, by: round(100 * sum(x["got"].get(k, 9e9) <= by for x in r) / days, 1)       # noqa: E731
            med = lambda k: (lambda v: f"{int(v) // 60 % 24:02d}:{int(v) % 60:02d}{'（隔天）' if v >= 1440 else ''}" if v < 9e8 else "一半以上的日子沒有")(sorted(x["got"].get(k, 9e9) for x in r)[days // 2])      # noqa: E731
            rows.append({"定時觸發真的執行的機會": f"{p:.0%}", "做法": zh, "18:00 前有今天的收盤價（%）": have("price", 1080), "18:00 前有今天的法人（%）": have("institutional", 1080), "24:00 前正式封存（%）": have("seal", 1440),
                         "隔天 07:50 前正式封存（%）": have("seal", 1440 + 470), "收盤價進 App（中位）": med("price"), "封存完成（中位）": med("seal"), "每天跑幾輪": round(sum(x["n"] for x in r) / days, 1), "每天占用機器空等（小時）": round(sum(x["idle"] for x in r) / days / 60, 1)})
    if out:
        with open(out, "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    return rows


if __name__ == "__main__":
    R = main(int(sys.argv[1]) if len(sys.argv) > 1 else 2000, sys.argv[2] if len(sys.argv) > 2 else "")
    print("｜".join(R[0]))
    for x in R:
        print("｜".join(str(v) for v in x.values()))
