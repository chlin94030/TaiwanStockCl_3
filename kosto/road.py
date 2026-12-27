"""v3.51.0 六道柵欄：因模型新增部位要過的六關，拍成一條路。

七張停格照片（scripts/studio/pages.py 的 road）：停在第 1～6 道，或六道都開了。放哪一張、寫什麼字，都由 kosto.capgate.gate() 的結果決定；
圖上柵欄開了幾道，就是真的過了幾關，不是裝飾。照片沒有上傳時退回 plates.gate_row 的向量版。"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from . import plates as PL

DIR = Path(__file__).resolve().parent.parent / "static" / "road"
URL = "app/static/road/"
ZH = {"short": "短線", "mid": "中線", "long": "長線"}
# 停在第幾道 → 手機裁切時要對準的水平位置（主角在畫面裡的位置）
FOCUS = (4, 18, 34, 50, 66, 82, 100)
esc = PL.esc


def stop_of(g: dict) -> int:
    """第一道還沒開的門（0–5）；6＝全開。"""
    return next((i for i, x in enumerate(g["steps"]) if not x["ok"]), len(g["steps"]))


@functools.lru_cache(maxsize=1)
def index() -> dict:
    """static/road/index.json：每張照片左緣的顏色，版面比照片寬的時候接得出去。七張少一張就當沒有。"""
    try:
        x = json.loads((DIR / "index.json").read_text(encoding="utf-8"))
        return x if all(f"gate{i}" in x and (DIR / f"gate{i}.webp").is_file() for i in range(7)) else {}
    except (OSError, ValueError):
        return {}


def ready() -> bool:
    return bool(index())


def bg(k: int) -> str:
    st = index()[f"gate{k}"]
    return "--g:linear-gradient(180deg," + ",".join(f"{c} {100 * i / (len(st) - 1):.1f}%" for i, c in enumerate(st)) + ")"


def alt(g: dict, zh: str) -> str:
    k = stop_of(g)
    return (f"{zh}：六道柵欄都開了，老先生和狗走到金蛋前面" if k == 6 else f"{zh}：六道柵欄開了 {k} 道，狗坐在第 {k + 1} 道「{g['stop']}」前面等")


def frames(g: dict, zh: str, motion: bool = True) -> str:
    """停格動畫：從第一道走到現在這一道，停住。系統要求減少動態時只顯示最後一張（CSS 處理）。"""
    k = stop_of(g)
    seq = list(range(k + 1)) if motion else [k]
    n = len(seq)
    im = "".join(f"<img src='{URL}gate{i}.webp' width='1600' height='900' decoding='async' alt='{esc(alt(g, zh)) if i == k else ''}'{'' if i == k else ' aria-hidden=true'} class='{'z' if i == k else 'f'}' style='--i:{j};--n:{n}'>" for j, i in enumerate(seq))
    return f"<div class='sh{' mv' if motion and n > 1 else ''}' style='--fx:{FOCUS[k]}%'>{im}</div>"


def steps(g: dict) -> str:
    """六關的名字與狀態：過了、停在這一道、還沒輪到。停下來之後的關卡就算條件已經符合，也畫成還沒輪到，小字照寫檢查結果。"""
    k = stop_of(g)
    li = "".join(f"<li class='{'ok' if i < k else 'at' if i == k else 'wt'}'><i>{i + 1}</i><b>{esc(x['zh'])}</b><small>{esc(x['why'])}</small></li>" for i, x in enumerate(g["steps"]))
    return f"<ol class='kq-steps'>{li}</ol>"


def plate(gates: dict, h: str = "mid", motion: bool = True, head: str = "") -> str:
    """一整塊：左邊是可以新增多少、停在哪一道；右邊是那條路；下面是六關。"""
    g = gates.get(h)
    if not g:
        return ""
    zh, k = ZH.get(h, h), stop_of(g)
    if not ready():
        return PL.gate_plate(gates)
    others = [(ZH[o], x) for o, x in gates.items() if o != h]
    same = [z for z, x in others if stop_of(x) == k and x["addable"] == g["addable"]]
    diff = "、".join(f"{z}停在第 {stop_of(x) + 1} 道「{x['stop']}」" if x["stop"] else f"{z}可以新增 {x['addable']:.0%}" for z, x in others if z not in same)
    rest = "。".join(q for q in ((f"{'、'.join(same)}也停在這一道" if same else ""), diff) if q)
    tx = (f"<p class='k'>{esc(head or f'{zh}此刻因為模型，可以新增')}</p><div class='v'>{g['addable']:.0%}</div>"
          + (f"<h2>停在第 {k + 1} 道<br>{esc(g['stop'])}</h2><p class='ld'>{esc(g['gap'])}。</p>" if g["stop"] else f"<h2>六道都開了</h2><p class='ld'>來源：{esc(g['source'])}；受限於{esc(g['binding'])}。</p>")
          + (f"<p class='o'>{esc(rest)}。</p>" if rest else ""))
    return f"<section class='kq-road' role='group' aria-label='{esc(alt(g, zh))}' style='{bg(k)}'>{frames(g, zh, motion)}<div class='tx'>{tx}</div></section>{steps(g)}"


def answer(cells: list[tuple], stop: bool = False) -> str:
    """第一眼的三格：今天幾檔、可以新增多少、卡在哪一關（資料過期時改成資料截至、暫停排名、下次檢查）。cells＝[(小字, 大字, 連結, 色)]。"""
    return (f"<div class='kq-ans{' stop' if stop else ''}' role='status'>" + "".join(
        f"<a class='{c}' href='{u}' target='_self'><span>{esc(a)}</span><b>{esc(b)}</b></a>" for a, b, u, c in cells) + "</div>")
