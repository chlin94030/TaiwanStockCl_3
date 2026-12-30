"""v3.55.0 長歷史（RC21 4.4、第 5 節）：另外一個資料夾、另外一個 Release（kosto-history），從 2013 年開始。

為什麼：嚴格的滾動驗證要「三年訓練＋三年比較＋一年驗」。正式資料從 2017 年起，到 2026 年只湊得到一個完整的驗證年；補到 2013 年可以有四到五個（2021～2025）。
做法：第一次先把正式資料整份複製過來，只補 2013～2016 年缺的交易日，之後每次重播前再補最近幾天。所以大約一個晚上就補得完，也不會動到正式資料與 B0。
不能假裝有的：各來源最早到哪一年、欄位有沒有變，先抽 8 天試抓（probe），結果寫在 source_probe.json；抓不到的年份，用到它的模型在那幾年就不算。"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd

DAYS = ("2013-01-15", "2013-07-16", "2014-01-15", "2014-12-16", "2015-07-15", "2016-01-14", "2016-07-15", "2016-12-15")
QUARTERS = ((2013, 2), (2014, 4), (2016, 3), (2019, 2), (2025, 4), (2026, 3))
BIG = ("2330", "2317", "2454", "2412", "1301", "2882", "2881", "2002", "1216", "3008", "2308", "2303", "2603", "1101", "5871", "6488", "8069", "5483", "3105", "6547", "8299", "5274")      # 抽核名單：大中小型、金融與一般、上市與上櫃


def config(cfg: dict, rc: dict) -> dict:
    c = copy.deepcopy(cfg)
    lg = rc["long"]
    c["data"] |= {"dir": lg["dir"], "start": lg["start"], "end": None, "fin_years": 14, "fin_max_quarters": 12, "etf_minutes": 0, "mkt_minutes": 0}
    c["research"]["start"] = lg["signals"]
    return c


def _say(f, need: list) -> dict:
    if f is None or not len(f):
        return {"ok": False, "rows": 0, "why": "沒有資料（假日、來源太早或格式改變）"}
    miss = {c: round(float(pd.to_numeric(f[c], errors="coerce").isna().mean()), 3) for c in need if c in f}
    gone = [c for c in need if c not in f]
    bad = gone or [c for c, v in miss.items() if v > .5]
    return {"ok": not bad, "rows": int(len(f)), "missing": miss, "why": f"欄位抓不到：{bad}" if bad else ""}


def probe(off, log=print, days=DAYS, quarters=QUARTERS) -> dict:
    """每一種日資料抽 8 天、財報抽 6 季各試一次。回傳可以寫成 source_probe.json 的內容。"""
    from .sources.official import DAILY_DATASETS
    need = {"price": ["open", "close", "volume", "amount"], "institutional": ["foreign", "trust", "dealer"], "margin": ["margin_balance"], "valuation": ["pe", "pb"]}
    out = {"at": str(pd.Timestamp.now(tz="Asia/Taipei").floor("s")), "daily": [], "statements": [], "earliest": {}}
    for ds, (a, b) in DAILY_DATASETS.items():
        for board, m in (("TWSE", a), ("TPEX", b)):
            if not m:
                continue
            fails = 0
            for d in days:
                try:
                    f = getattr(off, m)(pd.Timestamp(d))
                    r = _say(f, [c for c in need.get(ds, []) if f is None or not len(f) or c in f.columns])
                    fails = 0
                except Exception as e:  # noqa: BLE001
                    r, fails = {"ok": False, "rows": 0, "why": f"{type(e).__name__}: {str(e)[:120]}"}, fails + 1
                out["daily"].append({"dataset": ds, "board": board, "date": d, **r})
                if fails >= 2:                                                       # 來源擋住了就換下一種，不要一直打
                    break
            ok = [x["date"] for x in out["daily"] if x["dataset"] == ds and x["board"] == board and x["ok"]]
            out["earliest"][f"{ds}:{board}"] = min(ok) if ok else None
            log(f"  {ds}:{board} 最早抓得到 {min(ok) if ok else '—'}")
    for y, q in quarters:
        for nm, fn in (("綜合損益", off.income), ("資產負債＋現金流量", off.balance)):
            try:
                f = fn(y, q)
                r = _say(f, [c for c in f.columns if c not in ("ticker", "yq", "name")]) if len(f) else _say(f, [])
                r |= {"sample": int(f["ticker"].astype(str).isin(BIG).sum()) if len(f) else 0, "of": len(BIG)} | (balance_check(f) if nm != "綜合損益" and len(f) else {})
            except Exception as e:  # noqa: BLE001
                r = {"ok": False, "rows": 0, "why": f"{type(e).__name__}: {str(e)[:120]}"}
            out["statements"].append({"quarter": f"{y}Q{q}", "table": nm, **r})
            log(f"  {y}Q{q} {nm}：{r['rows']} 家 {r['why']}")
    return out


def balance_check(f: pd.DataFrame) -> dict:
    """資產＝負債＋權益（容許 0.5% 的捨入）；金融業沒有流動資產這些欄位，另外數，不當成錯。"""
    g = lambda *k: next((pd.to_numeric(f[c], errors="coerce") for c in k if c in f), None)                      # noqa: E731
    a, l, e = g("assets", "total_assets"), g("liab", "liabilities", "total_liabilities"), g("equity", "total_equity")
    if a is None or l is None or e is None:
        return {"identity": None}
    ok = (a - l - e).abs() <= .005 * a.abs()
    n = a.notna() & l.notna() & e.notna()
    return {"identity": round(float(ok[n].mean()), 4) if n.any() else None, "identity_n": int(n.sum())}


def seed(src: Path, dst: Path, log=print) -> bool:
    """長歷史第一次建立：從正式資料整份複製（只複製，不移動）。已經有資料就不動。"""
    import shutil
    src, dst = Path(src), Path(dst)
    if (dst / "raw" / "price").is_dir() or not (src / "raw" / "price").is_dir():
        return False
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src / "raw", dst / "raw", dirs_exist_ok=True)
    for p in src.glob("state_*.json"):
        shutil.copy2(p, dst / p.name)
    log(f"長歷史從正式資料複製起步：{src} → {dst}")
    return True


def coverage(root: Path) -> pd.DataFrame:
    """每一年、每一種資料有幾天、每天中位幾檔（availability_by_year 的原始資料版）。"""
    rows = []
    for d in sorted((Path(root) / "raw").glob("*")):
        for f in sorted(d.glob("*.parquet")):
            try:
                t = pd.read_parquet(f, columns=["date", "ticker"])
            except Exception:  # noqa: BLE001
                continue
            if not len(t):
                continue
            n = t.groupby("date")["ticker"].nunique()
            for y, g in n.groupby(pd.DatetimeIndex(n.index).year):
                rows.append({"資料": d.name, "年": int(y), "天數": int(len(g)), "每天檔數中位數": int(np.median(g)), "最少": int(g.min()), "第一天": str(pd.Timestamp(g.index.min()).date())})
    return pd.DataFrame(rows)


def write_probe(p: dict, out: Path) -> None:
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(p, ensure_ascii=False, indent=1), encoding="utf-8")
