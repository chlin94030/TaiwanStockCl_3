"""拍照：/tmp/bv/bin/python scripts/studio/shoot.py <輸出資料夾> [--pct 100] [--spp 56] [場景,場景…]
需要另一個環境裝 bpy（pip install bpy）；App 執行時不需要。"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import kit  # noqa: E402
import pages  # noqa: E402
import sectors  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("names", nargs="?", default="")
ap.add_argument("--pct", type=int, default=100)
ap.add_argument("--spp", type=int, default=56)
a = ap.parse_args()
S = {**{f"s_{k}": v for k, v in sectors.S.items()}, **{f"p_{k}": v for k, v in pages.S.items()}}
SPRITE = dict(alpha=True, size=(1000, 1000), cam=(0, -12.6, 3.0), look=(0, 0, 1.32), lens=118, shift=0)
S.update({f"x_{k}": ("cream", getattr(pages, f"sprite_{k}"), SPRITE) for k in ("man", "dog", "run", "cloud", "dark", "sun", "moon", "drop", "bolt", "bow")})         # 去背玩偶
Path(a.out).mkdir(parents=True, exist_ok=True)
for n in a.names.split(",") if a.names else S:
    if (Path(a.out) / f"{n}.png").exists():
        continue
    bg, fn, k = S[n]
    t = time.time()
    kit.clear()
    kit.stage(bg, **k)
    fn()
    if n.startswith("x_"):                                                              # 去背玩偶不帶影子，影子由版面畫
        kit.bpy.data.objects["catch"].hide_render = True
    kit.shoot(str(Path(a.out) / f"{n}.png"), a.spp, a.pct)
    print(f"[ok] {n} {time.time() - t:.0f}s", flush=True)
