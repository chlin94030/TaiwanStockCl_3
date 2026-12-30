"""v3.49.9 前瞻證據保全（第四次檢視自查）。

封存紀錄（每日名單、影子線、雜湊鏈、快照……）是唯一能證明模型有沒有用的東西，要累積好幾年；3.49.8 以前只放在 results.pkl 裡，每天「下載昨天的 → 接上今天的 → 覆蓋上傳」。
三個會讓它整份消失而且沒有人發現的情況：① 下載昨天的結果剛好失敗 → 當成第一次執行，從空白開始再覆蓋；② 上傳先刪舊檔、傳新檔時斷線；③ 手動選 quick 模式。
現在：
· 另外存一份純文字備份 evidence_log.json.gz（和每月一份 evidence_log_YYYYMM.json.gz），帶內容雜湊；先傳備份、再傳結果。
· 讀昨天的紀錄：重試四次；分得清「真的沒有」和「讀不到」。讀不到就停下來，保留網站上昨天的結果，不拿空白覆蓋。
· 兩份都讀得到時，逐項取筆數多的那一份；存檔前檢查今天的紀錄有沒有比昨天短，短了就補回來並亮警告。
"""
from __future__ import annotations

import gzip
import hashlib
import json
import pickle
import time
from pathlib import Path

NAME = "evidence_log.json.gz"
SCHEMA = "KOSTO-VAULT/1"
LISTS = ("picks_log", "seals", "snapshots", "composite_log", "decide_log", "r349_log", "registry_seen", "overnight_log", "sector_log", "rc20_proposals")      # 只增不減的清單
BOXES = ("lines", "daylines")                                                   # {線: {期間: [封存]}}
SUBLOG = ("b1b", "b1c")                                              # 自己帶 picks_log 的修正基準


class Unreadable(RuntimeError):
    """讀不到昨天的紀錄，而且不能證明是第一次執行。"""


def counts(auto: dict | None) -> dict[str, int]:
    a = auto or {}
    out = {k: len(a.get(k) or []) for k in LISTS}
    for b in BOXES:
        for k, hs in (a.get(b) or {}).items():
            for h, x in hs.items():
                if isinstance(x, list):
                    out[f"{b}/{k}/{h}"] = len(x)
    for s in SUBLOG:
        out[f"{s}/picks_log"] = len((a.get(s) or {}).get("picks_log") or [])
    return {k: n for k, n in out.items() if n}


def _get(a: dict, path: str) -> list:
    for p in path.split("/"):
        a = (a or {}).get(p) or {}
    return a if isinstance(a, list) else []


def _put(a: dict, path: str, v: list) -> None:
    *ks, z = path.split("/")
    for p in ks:
        a[p] = dict(a.get(p) or {})
        a = a[p]
    a[z] = v


def _alias(a: dict, path: str) -> None:
    """修正基準的 log 是 picks_log 的別名，兩個要一起換。"""
    s = path.split("/")[0]
    if s in SUBLOG:
        a[s]["log"] = a[s]["picks_log"]


def merge(a: dict | None, b: dict | None) -> tuple[dict, list[str]]:
    """以 a 為主；a 比 b 短的清單改用 b 的。回傳（合併結果, 補回來的項目）。"""
    a, b = dict(a or {}), b or {}
    ca, fixed = counts(a), []
    for k, n in counts(b).items():
        if n > ca.get(k, 0):
            _put(a, k, _get(b, k))
            _alias(a, k)
            fixed.append(f"{k}（{ca.get(k, 0)}→{n} 筆）")
    for k, v in b.items():
        if k not in a:
            a[k] = v
    return a, fixed


def keep(new: dict, old: dict | None, limit: dict[str, int] | None = None) -> tuple[dict, list[str]]:
    """存檔前：今天的紀錄不可以比昨天短（已經到上限、從最舊的開始捨去的不算）。短了＝把昨天的接回來，再加上今天新增的那幾筆。"""
    lim, bad = limit or {}, []
    cn = counts(new)
    for k, n in counts(old).items():
        m = cn.get(k, 0)
        if m >= n or (lim.get(k.split("/")[0]) and m >= lim[k.split("/")[0]]):
            continue
        o, x = _get(old, k), _get(new, k)
        seen = {json.dumps(q, sort_keys=True, ensure_ascii=False, default=str) for q in o}
        _put(new, k, o + [q for q in x if json.dumps(q, sort_keys=True, ensure_ascii=False, default=str) not in seen])
        _alias(new, k)
        bad.append(f"{k}（{n}→{m} 筆）")
    return new, bad


def pack(auto: dict, asof: str, version: str) -> bytes:
    body = json.dumps({"auto": auto}, ensure_ascii=False, sort_keys=True, default=str)
    head = {"schema": SCHEMA, "asof": str(asof), "version": version, "saved": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "counts": counts(auto), "sha256": hashlib.sha256(body.encode()).hexdigest()}
    return gzip.compress(json.dumps({"head": head, "body": body}, ensure_ascii=False).encode("utf-8"), mtime=0)


def unpack(raw: bytes) -> tuple[dict, dict]:
    d = json.loads(gzip.decompress(raw).decode("utf-8"))
    if (d.get("head") or {}).get("schema") != SCHEMA or hashlib.sha256(d["body"].encode()).hexdigest() != d["head"]["sha256"]:
        raise ValueError("備份內容和雜湊不符")
    return json.loads(d["body"])["auto"], d["head"]


def save(folder: Path, auto: dict, asof: str, version: str) -> list[Path]:
    """最新一份＋當月一份（同月覆蓋，跨月留存）。先寫暫存檔再換名，不會留下半個檔。"""
    raw = pack(auto, asof, version)
    out = [Path(folder) / NAME, Path(folder) / f"evidence_log_{str(asof)[:7].replace('-', '')}.json.gz"]
    for p in out:
        t = p.with_suffix(".tmp")
        t.write_bytes(raw)
        t.replace(p)
    return out


def missing(e: Exception) -> bool:
    """真的沒有這個檔（或這個發布）＝第一次執行；其他錯誤都是「讀不到」。"""
    return isinstance(e, FileNotFoundError) or getattr(getattr(e, "response", None), "status_code", None) == 404


def bring(name: str, load, log=lambda *_: None, tries: int = 4, sleep=None, fetch=None):
    """問 GitHub 要一個檔。回傳（內容, 狀態）；狀態＝有／沒有／讀不到的原因。"""
    import os
    if fetch is None:
        repo = os.getenv("GITHUB_REPOSITORY")
        if not repo:
            return None, "沒有"
        from .remote import RESEARCH_TAG, fetch_asset, token_from_env
        fetch = lambda n: fetch_asset(repo, RESEARCH_TAG, n, token_from_env())                          # noqa: E731
    err = None
    for k in range(tries):
        try:
            return load(fetch(name)), "有"
        except Exception as e:  # noqa: BLE001
            err = e
            if missing(e):
                return None, "沒有"
            if k < tries - 1:
                (sleep or time.sleep)(3 * 3 ** k)
    return None, f"{type(err).__name__}: {str(err)[:120]}"


def carry(path, name: str, log=lambda *_: None, tries: int = 4, sleep=None, fetch=None) -> list:
    """清晨流程的累積檔（開盤前預測封存、日報歷史）：先用流程已下載的；沒有就自己再問一次 GitHub。確定沒有＝空清單；讀不到＝Unreadable（呼叫端就不要寫、不要覆蓋）。"""
    p = Path(path) if path else None
    if p and p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    x, why = bring(name, lambda b: json.loads(b.decode("utf-8")), log, tries, sleep, fetch)
    if why not in ("有", "沒有"):
        raise Unreadable(f"{name}：{why}")
    return x or []


def recover(fetch, log=lambda *_: None, tries: int = 4, sleep=None) -> dict:
    """fetch(檔名) → bytes。回傳昨天的完整結果 res（至少有 auto）。結果與備份都確定不存在才回空的；有一份讀不到而另一份沒有、或都讀不到 → Unreadable。"""
    def get(name, load):
        return bring(name, load, log, tries, sleep, fetch)
    res, e1 = get("results.pkl", lambda b: pickle.loads(b).get("res") or {})
    bak, e2 = get(NAME, unpack)
    if bak is None:                                                       # 最新那份不在（上傳時先刪舊檔就斷線）→ 用本月或上月那一份
        now = time.gmtime(time.time() + 8 * 3600)
        for ym in (now.tm_year * 100 + now.tm_mon, now.tm_year * 100 + now.tm_mon - 1 if now.tm_mon > 1 else (now.tm_year - 1) * 100 + 12):
            bak, e3 = get(f"evidence_log_{ym}.json.gz", unpack)
            if bak is not None:
                break
            e2 = e2 if e3 == "沒有" else e3
    if res is None and bak is None:
        if e1 == e2 == "沒有":
            return {}
        raise Unreadable(f"結果檔：{e1}；備份：{e2}")
    if res is None:
        log(f"⚠ 昨天的結果檔不能用（{e1}），前瞻紀錄改用備份（{bak[1]['asof']}，{sum(bak[1]['counts'].values())} 筆）")
        return {"auto": bak[0], "vault": {"source": "備份", "why": e1, "asof": bak[1]["asof"]}}
    if bak is None:
        if e2 != "沒有":
            log(f"前瞻紀錄備份讀不到（{e2}），用結果檔裡的")
        return res
    a, fixed = merge(res.get("auto"), bak[0])
    if fixed:
        log("⚠ 結果檔裡的前瞻紀錄比備份短，已補回：" + "、".join(fixed[:6]))
        res["vault"] = {"source": "結果檔＋備份", "restored": fixed}
    res["auto"] = a
    return res
