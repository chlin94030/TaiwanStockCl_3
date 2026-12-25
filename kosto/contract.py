"""v3.49.6 資料契約：停發與監看分成兩個輸出（RC13 第 11 頁 P0.2、另一份審查第 3 點）。

停發（R2′ 規格已預先登錄，規則不改，實作在 r349.contract）：任一條不過 → 當天不發新名單。包含
  缺值率 ＞ 前 60 期 99 百分位＋1 個百分點；突發缺值（前一期有值、這一期沒有）＞ 1%；覆蓋率 ＜ 50% 或低於前 20 期中位數 5 個百分點以上；家數超出 ±3%。
  （3.49.5 文件把第一條寫成「只記錄」，是寫錯：程式一直是停發。）
監看（本模組，只提醒，不停發）：補上停發規則看不到的兩種情況
  溫水煮青蛙：缺值每週多一點，60 期的 99 百分位也跟著上升，停發規則永遠不會觸發 → 用更長的 250 期前段當固定底線。
  小樣本誤報：99 百分位只用 60 個點估，本身誤差很大（常態下平均只有 2.095 個標準差，不是 2.326）→ 附二項信賴區間，分得出「真的變多」與「檔數太少」。

v3.49.7（RC14 第 14 頁）再補一層：滾動 250 期的底線自己也會跟著變差（1,000 檔每 5 期多缺一檔，500 期後 2%→12% 卻沒有任何警示）。
  凍結參考期：REF 期間的缺值率中位數寫成固定底線並存檔（含雜湊），之後不隨時間滾動；高 5 個百分點＝監看，高 10 個百分點＝「僅觀察」。
  來源中斷隔離：單期缺值突然比前 20 期中位數高 10 個百分點以上＝來源中斷，那一期不進歷史分布，免得把門檻撐大。
  人工解除：「僅觀察」只能用 config/contract_release.jsonl 的紀錄（誰、何時、理由、到期日）解除，最多 60 期；底線不因解除而改變。
  R2′ 預先登錄的停發規則一個字都不改。
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

HALT = (("缺值率", "now ＞ p99(前 60 期)＋1 個百分點", "停發"), ("突發缺值", "前一期有值、本期缺值 ＞ 1%", "停發"), ("覆蓋率", "＜ 50% 或低於前 20 期中位數 5 個百分點以上", "停發"),
        ("家數", "超出前 20 期中位數 ±3%", "停發"), ("單一市場", "上市或上櫃（≥30 檔）任一覆蓋率 ＜ 50%", "停發"),
        ("長期底線", "缺值率比 250 期前段中位數高 5 個百分點以上", "監看"), ("統計顯著", "缺值率的 95% 區間下緣仍高於 p99(前 60 期)", "監看"),
        ("凍結底線", "缺值率比參考期（固定，不滾動）中位數高 5 個百分點以上", "監看"), ("凍結底線", "高 10 個百分點以上", "僅觀察，需人工解除"),
        ("來源中斷", "單期缺值比前 20 期中位數高 10 個百分點以上", "該期隔離，不進歷史分布"))
REF = ("2023-01-01", "2024-12-31")                # 凍結參考期：真實資料起訖都涵蓋、早於本規則訂定日
FROZEN_WATCH, FROZEN_HOLD, OUTAGE = 0.05, 0.10, 0.10
RELEASES = Path(__file__).resolve().parents[1] / "config" / "contract_release.jsonl"


def outages(hist, jump: float = OUTAGE, look: int = 20) -> np.ndarray:
    """每一期是不是來源中斷（只用當期與以前的資料；被隔離的期不參與後面的中位數）。"""
    x, out = [], np.zeros(len(hist), bool)
    for k, v in enumerate(hist):
        m = float(np.median(x[-look:])) if len(x) >= 3 else None
        if m is not None and v - m > jump:
            out[k] = True
        else:
            x.append(float(v))
    return out


def freeze(name: str, dates, rates, ref=REF, min_n: int = 24) -> dict:
    """參考期的底線（排除來源中斷）。資料不涵蓋參考期 → provisional：用最前面 min_n 期，標明暫定。"""
    d, r = [str(x)[:10] for x in dates], np.asarray(rates, float)
    ok = np.array([ref[0] <= x <= ref[1] for x in d]) & ~outages(r)
    prov = int(ok.sum()) < min_n
    if prov:
        ok = np.zeros(len(r), bool)
        ok[: min(min_n, len(r))] = True
        ok &= ~outages(r)
    use = r[ok]
    b = {"factor": name, "ref": list(ref), "provisional": prov, "n": int(ok.sum()), "from": next((x for x, k in zip(d, ok) if k), None), "to": next((x for x, k in zip(d[::-1], ok[::-1]) if k), None),
         "median": round(float(np.median(use)), 6) if len(use) else None, "p99": round(float(np.quantile(use, .99)), 6) if len(use) else None}
    b["sha256"] = hashlib.sha256(json.dumps(b, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return b


def baseline_ok(b: dict) -> bool:
    return bool(b) and b.get("sha256") == hashlib.sha256(json.dumps({k: v for k, v in b.items() if k != "sha256"}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def load_releases(path=None) -> list[dict]:
    p = Path(path or RELEASES)
    out = []
    if p.exists():
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                r = json.loads(line)
                if not {"factor", "from", "until", "by", "why"} <= set(r) or not str(r["why"]).strip():
                    raise ValueError(f"解除紀錄第 {n} 行缺欄位")
                if (np.datetime64(r["until"]) - np.datetime64(r["from"])).astype(int) > 430:           # 60 期 × 每期約 7 個日曆日
                    raise ValueError(f"解除紀錄第 {n} 行超過 60 期")
                out.append(r)
    return out


def against_frozen(name: str, date: str, rate: float, base: dict | None, releases=()) -> dict:
    """與凍結底線比：ok／watch／hold／released。底線缺件或雜湊不符 → hold（不能確認就不放行）。"""
    if not baseline_ok(base) or base.get("median") is None:
        return {"state": "hold", "text": "凍結底線缺件或被改動"}
    gap = rate - base["median"]
    r = next((x for x in releases if x["factor"] == name and x["from"] <= date <= x["until"]), None)
    if gap >= FROZEN_HOLD - 1e-12:
        t = f"缺值率 {rate:.2%} 比凍結底線 {base['median']:.2%} 高 {gap * 100:.1f} 個百分點"
        return {"state": "released", "text": f"{t}；{r['by']} 於 {r['from']} 人工解除到 {r['until']}：{r['why']}"} if r else {"state": "hold", "text": t + "，僅觀察，需人工解除"}
    if gap >= FROZEN_WATCH - 1e-12:
        return {"state": "watch", "text": f"缺值率 {rate:.2%} 比凍結底線 {base['median']:.2%} 高 {gap * 100:.1f} 個百分點（慢慢變差）"}
    return {"state": "ok", "text": ""}


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def judge(prev_missing: set, now_missing: set, n: int, hist: list[float], sudden: float = 0.01, long_floor: float = 0.05, frozen: dict | None = None, name: str = "", date: str = "",
          releases=()) -> dict:
    """單一因子的判定。hist＝以前各期缺值率（越後面越新）。回傳停發原因、監看原因與逐檔的新增／恢復。
    frozen 有給時另外和凍結底線比（監看或僅觀察）；來源中斷的期先隔離再算 p99 與長期底線（停發門檻只會更嚴，不會放寬）。"""
    raw = [float(x) for x in hist]
    iso = outages(raw)
    if iso.any():
        hist = [x for x, k in zip(raw, iso) if not k]
    rate = len(now_missing) / n if n else 1.0
    new, back = sorted(now_missing - prev_missing), sorted(prev_missing - now_missing)
    was = n - len(prev_missing)
    sud = len(new) / was if was > 0 else 1.0
    h60 = [float(x) for x in hist[-60:]]
    p99 = float(np.quantile(h60, 0.99)) if h60 else 0.0
    halt, watch = [], []
    if rate > p99 + 0.01:
        halt.append(f"缺值率 {rate:.2%} ＞ 上限 {p99 + 0.01:.2%}")
    if sud > sudden:
        halt.append(f"突發缺值 {sud:.2%} ＞ {sudden:.0%}")
    lo, hi = wilson(len(now_missing), n)
    if lo > p99:
        watch.append(f"缺值率 95% 區間 {lo:.2%}–{hi:.2%} 整段高於 p99 {p99:.2%}")
    if len(hist) >= 120:
        base = float(np.median(hist[-250:][: max(60, len(hist[-250:]) // 2)]))
        if rate - base >= long_floor:
            watch.append(f"比長期底線 {base:.2%} 高 {(rate - base) * 100:.1f} 個百分點（慢慢變差）")
    fz = against_frozen(name, date, rate, frozen, releases) if frozen is not None else {"state": "ok", "text": ""}
    if fz["state"] in ("watch", "hold", "released"):
        watch.append(fz["text"])
    return {"frozen": fz["state"], "isolated": int(iso.sum()), "rate": rate, "delta": rate - (len(prev_missing) / n if n else 0.0), "new": new, "recovered": back, "sudden": sud, "p99": p99, "ci": (lo, hi), "halt": halt, "watch": watch}


def watch(B, i: int, p: dict | None = None, baselines: dict | None = None, releases=None) -> list[dict]:
    """R2′ 每個必要因子的監看結果（不停發 R2′；「僅觀察」會反映在首頁的使用狀態）。baselines＝之前存好的凍結底線，沒有的現在建立並回傳給呼叫端保存。"""
    rel = load_releases() if releases is None else releases
    dates = [str(np.datetime64(d, "D")) if not hasattr(d, "date") else str(d.date()) for d in B.sig_dates]
    from . import r349 as R
    p = p or R.params(B)
    U, F = B.a["U"], list(B.factors)
    k0 = max(0, i - 250)
    els = {k: R.eligible_row(B, k, p) for k in range(0, i + 1)}
    tk = np.asarray([str(t) for t in B.tickers], object)
    out = []
    for f in R.REQUIRED:
        if f not in F:
            continue
        j = F.index(f)
        miss = {k: np.asarray(U[k, :, j]) == 0 for k in range(0, i + 1)}
        base = (baselines or {}).get(f)
        if base is None:
            ks = [k for k in range(0, i + 1) if els[k].any()]
            base = freeze(f, [dates[k] for k in ks], [float(miss[k][els[k]].mean()) for k in ks])
        hist = [float(miss[k][els[k]].mean()) for k in range(k0, i) if els[k].any()]
        both = els[i] & els[i - 1] if i else els[i]
        r = judge(set(tk[both & miss[i - 1]]) if i else set(), set(tk[both & miss[i]]), int(both.sum()), hist, float(p.get("sudden_missing", 0.01)), frozen=base, name=f, date=dates[i], releases=rel)
        out.append({"factor": f, "baseline": base, **{k: r[k] for k in ("rate", "delta", "sudden", "p99", "watch", "frozen", "isolated")}, "new_n": len(r["new"]), "new": r["new"][:20], "ci": list(r["ci"])})
    return out
