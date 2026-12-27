#!/usr/bin/env python3
"""獨立稽核：從原始封包與畫面紀錄重算「誤亮」。只用 Python 標準函式庫，不匯入 kosto 任何模組（規則與解析各寫一份）。

    python verification/independent_audit.py logs/quotes/quotes_2026-12-23.jsonl [--out audit.json]

重算內容
1. 雜湊鏈：任何一行被刪改，後面全部對不上。
2. 預定清單：是否在 09:00 前封存；清單之後有沒有被換。
3. 每一次提示亮起 [t0, t0+ttl]：逐秒檢查當下是否仍合格（成交 ≤60、快照 ≤20、收件 ≤20 秒，時間順序合理，非集合競價時段，兩邊都有報價），
   用的是「t0 之前已收到」的原始封包，自己解析、自己推定成交時間。不合格的秒數＝誤亮秒數。
4. 畫面價格是否等於封包裡的成交價。
5. 心跳缺口與來源失聯時段。
沒有任何提示、或沒有原始封包可對 → 結論是「無法判定」，不是 0 誤亮。
v3.49.7（RC14 第 14 頁）：「提示有沒有誤亮」和「這一天的紀錄完不完整」分成兩個結論。verdict 只管前者；day_complete＝False 時，這一天不能算進「五個完整交易日」。
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timedelta, timezone

TPE = timezone(timedelta(hours=8))
SNAP, TRADE, SKEW = 20.0, 60.0, 2.0


def f(x):
    try:
        v = float(str(x).split("_")[0])
        return v if v > 0 else None
    except (TypeError, ValueError):
        return None


def first_pos(x):
    for s in str(x or "").split("_"):
        try:
            if float(s) > 0:
                return float(s)
        except ValueError:
            pass
    return None


def epoch(x):
    v = float(x)
    while v > 1e11:
        v /= 1000.0
    return v


def mis_rows(body):
    for m in json.loads(body).get("msgArray") or []:
        try:
            yield {"code": m["c"], "z": f(m.get("z")), "vol": float(m["v"]), "vt": epoch(m["tlong"]), "bid": first_pos(m.get("b")), "ask": first_pos(m.get("a")), "day": m.get("d")}
        except (KeyError, ValueError, TypeError):
            continue


def fugle_row(body):
    j = json.loads(body)
    t = j.get("lastTrade") or {}
    halt = j.get("tradingHalt") or {}
    return {"code": str(j.get("symbol")), "px": t.get("price"), "tt": epoch(t["time"]) if t.get("time") else None, "vt": epoch(j["lastUpdated"]) if j.get("lastUpdated") else None,
            "bid": next((x["price"] for x in j.get("bids") or [] if x.get("price")), None), "ask": next((x["price"] for x in j.get("asks") or [] if x.get("price")), None),
            "bad": bool(j.get("isTrial") or halt.get("isHalted") or j.get("isLimitUpHalt") or j.get("isLimitDownHalt") or j.get("isDelayedOpen") or j.get("isDelayedClose"))}


class Book:
    """每檔、每來源的最新狀態；證交所成交時間＝累計量增加的前一次快照時間（保守）。"""

    def __init__(self):
        self.tw, self.fg = {}, {}

    def feed(self, e):
        if e["status"] != 200:
            return
        try:
            if e["src"] == "twse":
                for r in mis_rows(e["body"]):
                    p = self.tw.get(r["code"])
                    if p is None or p["day"] != r["day"] or r["vol"] < p["vol"]:
                        self.tw[r["code"]] = {**r, "tt": None, "px": r["z"], "recv": e["mono"]}
                    elif r["vt"] >= p["vt"]:
                        if r["vol"] > p["vol"]:
                            p["tt"], p["px"] = p["vt"], r["z"]
                        elif p["px"] is None:
                            p["px"] = r["z"]
                        p.update(vol=r["vol"], vt=r["vt"], bid=r["bid"], ask=r["ask"], recv=e["mono"])
                    else:
                        p["recv"] = e["mono"]
            elif e["src"] == "fugle":
                r = fugle_row(e["body"])
                self.fg[r["code"]] = {**r, "recv": e["mono"]}
        except (ValueError, KeyError, TypeError, AttributeError):
            return

    def get(self, code, feed):
        return (self.tw if feed == "twse" else self.fg).get(code)


def bad(r, wall, mono):
    """這一秒為什麼不合格；空字串＝合格。"""
    if r is None:
        return "沒有原始封包"
    if r.get("bad"):
        return "試撮或暫停"
    if r["tt"] is None:
        return "成交時間未明"
    if r["bid"] is None or r["ask"] is None or r["bid"] >= r["ask"]:
        return "沒有雙邊報價"
    m = datetime.fromtimestamp(wall, TPE)
    k = m.hour * 60 + m.minute
    if not 540 <= k < 805:
        return "非連續交易時段"
    a_t, a_v, a_r = wall - r["tt"], (wall - r["vt"]) if r["vt"] is not None else None, mono - r["recv"]
    if a_v is None:
        return "沒有快照時間"
    if a_t < -SKEW or a_v < -SKEW or r["tt"] > r["vt"] + SKEW:
        return "時間順序不合理"
    if a_t > TRADE + 0.05:
        return "成交逾時"
    if a_v > SNAP + 0.05 or a_r > SNAP + 0.05:
        return "快照或收件逾時"
    return ""


def audit(lines):
    prev, chain_bad, book = "", None, Book()
    plans, lit, beats, fails, n_raw = [], [], set(), [], 0
    viol, price_bad, unmatched, lit_sec = {}, [], 0, 0.0
    for i, line in enumerate(lines):
        e = json.loads(line)
        h = e.pop("h")
        if hashlib.sha256((prev + json.dumps(e, ensure_ascii=False, sort_keys=True)).encode()).hexdigest() != h or e["i"] != i:
            chain_bad = i if chain_bad is None else chain_bad
        prev = h
        k = e["kind"]
        if k == "raw":
            n_raw += 1
            book.feed(e)
        elif k == "plan":
            plans.append(e)
        elif k == "beat":
            beats.add(int(e["wall"] // 60))
        elif k == "fail":
            fails.append(e)
        elif k == "screen":
            r = book.get(e["ticker"], e.get("feed"))
            lit.append(e)
            if r is None:
                unmatched += 1
                continue
            if r["px"] is None or abs(float(e["px"]) - float(r["px"])) > 1e-6:
                price_bad.append({"i": e["i"], "ticker": e["ticker"], "screen": e["px"], "raw": r["px"]})
            ttl = float(e.get("ttl") or 0)
            t = 0.0
            while t < ttl or t == 0.0:                       # 逐秒，含最後一刻
                step = min(1.0, ttl - t) if ttl > t else 0.0
                why = bad(r, e["wall"] + t, e["mono"] + t) or (bad(r, e["wall"] + ttl, e["mono"] + ttl) if ttl - t <= 1.0 else "")
                lit_sec += step
                if why:
                    v = viol.setdefault(why, {"seconds": 0.0, "events": set(), "sample": e["i"]})
                    v["seconds"] += step
                    v["events"].add(e["i"])
                if ttl - t <= 1.0:
                    break
                t += 1.0
    v = {k: {"seconds": round(x["seconds"], 1), "events": len(x["events"]), "sample": x["sample"]} for k, x in viol.items()}
    gaps = 0
    if beats:
        d0 = datetime.fromtimestamp(min(beats) * 60, TPE).replace(hour=9, minute=0, second=0)
        want = [int((d0 + timedelta(minutes=m)).timestamp() // 60) for m in range(270)]
        gaps = sum(1 for m in want if m not in beats and m <= max(beats))
    whole = 270 if not beats else sum(1 for m in want if m not in beats)
    why_not = []
    if not plans:
        why_not.append("沒有預定清單")
    elif not plans[0]["ontime"]:
        why_not.append("預定清單沒有在 09:00 前封存")
    if len({p["hash"] for p in plans}) > 1:
        why_not.append("預定清單中途被更換")
    if whole > 2:
        why_not.append(f"09:00–13:30 有 {whole} 分鐘沒有心跳")
    if unmatched:
        why_not.append(f"{unmatched} 次提示沒有原始封包")
    judged = len(lit) - unmatched
    verdict = "紀錄被改動" if chain_bad is not None else "無法判定（沒有可對照的提示）" if judged <= 0 else "通過" if not v and not price_bad else "發現誤亮"
    return {"verdict": verdict, "chain_ok": chain_bad is None, "first_bad_line": chain_bad, "raw_packets": n_raw, "prompts": len(lit), "prompts_without_packet": unmatched,
            "lit_seconds": round(lit_sec, 1), "false_lit": v, "price_mismatch": price_bad[:20], "price_mismatch_n": len(price_bad),
            "plan": [{"day": p["day"], "ontime": p["ontime"], "n": len(p["targets"])} for p in plans], "plan_changed": len({p["hash"] for p in plans}) > 1,
            "beat_gap_minutes": gaps, "beat_gap_whole_day": whole, "source_failures": len(fails), "day_complete": not why_not and chain_bad is None, "day_incomplete_why": why_not,
            "minutes_with_prompt": len({int(e["wall"] // 60) for e in lit})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--out")
    a = ap.parse_args()
    with open(a.file, encoding="utf-8") as fh:
        r = audit(fh)
    s = json.dumps(r, ensure_ascii=False, indent=2)
    print(s)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            fh.write(s)
    return 0 if r["verdict"] == "通過" else 1


if __name__ == "__main__":
    sys.exit(main())
