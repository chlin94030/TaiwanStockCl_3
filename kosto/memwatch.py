"""v3.40 記憶體看門狗（Streamlit Community Cloud：保證約 690 MB、最多約 2.7 GB；超過就當機，要按 Reboot）。

* rss_mb／peak_mb：這個程序現在／最高用了多少記憶體（讀 /proc/self/status，不用額外套件）。
* limit_mb：容器的記憶體上限（cgroup v2 memory.max 或 v1 memory.limit_in_bytes；讀不到＝None）。
* should_clean：超過「上限的 70%」或「1,600 MB」（讀不到上限時）就清掉計算快取、回收記憶體——
  只清可以重算的結果（st.cache_data），已下載的研究資料（st.cache_resource）保留，不必重新下載。
"""
from __future__ import annotations

import gc
import time
from pathlib import Path

SOFT_FRAC = 0.70
ABS_MB = 1600.0
COOLDOWN = 300.0
STATE = {"cleaned": 0, "last": 0.0, "last_rss": None, "freed": None, "bid": None, "bid_changes": 0}


def _kb(field: str, path: str = "/proc/self/status") -> float | None:
    try:
        for line in Path(path).read_text().splitlines():
            if line.startswith(field + ":"):
                return float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def rss_mb() -> float | None:
    v = _kb("VmRSS")
    return v / 1024 if v is not None else None


def peak_mb() -> float | None:
    v = _kb("VmHWM")
    return v / 1024 if v is not None else None


def limit_mb(paths=("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")) -> float | None:
    for p in paths:
        try:
            s = Path(p).read_text().strip()
        except OSError:
            continue
        if s and s != "max":
            try:
                v = float(s) / 1024 / 1024
            except ValueError:
                continue
            if 0 < v < 1e6:                       # 沒設上限時 v1 會給一個超大的數字
                return v
    return None


def threshold_mb(limit: float | None) -> float:
    return min(ABS_MB, SOFT_FRAC * limit) if limit else ABS_MB


def should_clean(rss: float | None, limit: float | None, now: float | None = None, state: dict = STATE) -> bool:
    if rss is None:
        return False
    now = now if now is not None else time.time()
    return rss >= threshold_mb(limit) and now - state.get("last", 0.0) >= COOLDOWN


def release() -> None:
    """垃圾回收＋把 Python 已經不用的記憶體還給系統（glibc malloc_trim；Linux 才有，其他系統略過）。"""
    gc.collect()
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except Exception:  # noqa: BLE001
        pass


def steady() -> bool:
    """v3.51.0 每日研究一開始呼叫：大矩陣用完就直接還給系統。glibc 預設會把用過的大塊記憶體留著，全市場資料會多占 1 GB 以上，
    GitHub 的小型機器（8 GB）可能因此中斷。只影響記憶體，不影響數值；不是 Linux 就略過。"""
    try:
        import ctypes
        return bool(ctypes.CDLL("libc.so.6").mallopt(-3, 1 << 20))          # M_MMAP_THRESHOLD＝1 MB，固定下來不再自動放大
    except Exception:  # noqa: BLE001
        return False


def clean(clear_fn, state: dict = STATE, now: float | None = None) -> float | None:
    """清快取＋垃圾回收；回傳釋放了多少 MB（讀不到就 None）。"""
    before = rss_mb()
    try:
        clear_fn()
    finally:
        release()
    after = rss_mb()
    state.update(cleaned=state.get("cleaned", 0) + 1, last=now if now is not None else time.time(), last_rss=before,
                 freed=(before - after) if before is not None and after is not None else None)
    return state["freed"]


def bundle_changed(bid: str, kind: str = "real", state: dict = STATE) -> bool:
    """研究資料換了一份（每天會換幾次）→ True；第一次看到不算。kind 分開記（有人看示範、有人看正式資料時不會互相清來清去）。"""
    seen = state.setdefault("bids", {})
    old = seen.get(kind)
    seen[kind] = bid
    state["bid"] = bid
    if old is not None and old != bid:
        state["bid_changes"] = state.get("bid_changes", 0) + 1
        return True
    return False


def snapshot() -> dict:
    lim = limit_mb()
    return {"rss": rss_mb(), "peak": peak_mb(), "limit": lim, "threshold": threshold_mb(lim),
            **{k: v for k, v in STATE.items() if k != "bids"}}


# ---------------------------------------------------------------------------------------------- 換資料時退休舊的那一份
GEN: dict = {}            # kind → 目前這一份的物件（Bundle, 研究結果, 研究物件）
PENDING: list = []        # [(時間, kind, 舊物件)]：等一下再退休（讓正在算的頁面先算完）
RETIRE_DELAY = 90.0


def adopt(kind: str, objs: tuple, now: float | None = None, gen: dict = GEN, pending: list = PENDING) -> bool:
    """登記目前使用的資料物件；Bundle 換了一個（不是同一個物件）→ 舊的排進退休名單，回傳 True。"""
    now = now if now is not None else time.time()
    cur = gen.get(kind)
    gen[kind] = objs
    if cur is None or cur[0] is objs[0]:
        return False
    old = tuple(o if all(o is not n for n in objs) else None for o in cur)   # 新的一份還在用的物件不要退休
    pending.append((now, kind, old))
    return True


def retire_due(retire_fn, now: float | None = None, delay: float = RETIRE_DELAY, pending: list = PENDING) -> int:
    """排隊超過 delay 秒的舊資料：清空內容（還開著舊頁面的分頁下一次更新時會自動重新整理）。回傳退休了幾份。"""
    now = now if now is not None else time.time()
    keep, n = [], 0
    for item in pending:
        if now - item[0] >= delay:
            try:
                retire_fn(item[2])
            except Exception:  # noqa: BLE001
                pass
            n += 1
        else:
            keep.append(item)
    pending[:] = keep
    if n:
        release()
    return n
