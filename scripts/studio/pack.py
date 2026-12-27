"""PNG → static/art/*.webp ＋ index.json（字色、左緣漸層、去背玩偶的牽繩位置）。
python scripts/studio/pack.py <PNG 資料夾> static/art"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
idx = json.loads((dst / "index.json").read_text(encoding="utf-8")) if (dst / "index.json").exists() else {}


def lum(c):
    f = lambda v: v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4                                # noqa: E731
    return sum(k * f(x / 255) for k, x in zip((.2126, .7152, .0722), c))


def join_left(im, st, part=.2):
    """左邊兩成慢慢接到漸層底色：版面把底色接出去時看不到接縫。在這裡先算好，不用瀏覽器遮罩（遮罩在淺色會出現直紋）。"""
    a = np.asarray(im, np.float64)
    h, w = a.shape[:2]
    c = np.array([[int(s[i:i + 2], 16) for i in (1, 3, 5)] for s in st], float)
    y = np.linspace(0, len(st) - 1, h)
    g = np.stack([np.interp(y, range(len(st)), c[:, k]) for k in range(3)], 1)[:, None]
    t = np.clip(np.arange(w) / (w * part), 0, 1)
    t = (t * t * (3 - 2 * t))[None, :, None]
    q = g * (1 - t) + a * t + np.random.default_rng(1).uniform(-.5, .5, (h, w, 1)) * (t < 1)
    return Image.fromarray(np.clip(np.rint(q), 0, 255).astype(np.uint8))


def centre(im):
    """主體的水平中心：只看輪廓（背景紙和影子都很平滑，不會被算進去）。"""
    from PIL import ImageChops, ImageFilter
    g = im.convert("L").resize((400, 225), Image.BOX)
    e = ImageChops.difference(g, g.filter(ImageFilter.GaussianBlur(3))).point(lambda v: 255 if v > 9 else 0)
    c = list(e.resize((400, 1), Image.BOX).tobytes())
    x = [i for i, v in enumerate(c) if v >= 3]
    return (x[0] + x[-1] + 1) / 800 if x else .68


road: dict = {}
for f in sorted(src.glob("*.png")):
    im, n = Image.open(f), f.stem
    if n.startswith("x_"):                                                                # 去背玩偶：裁到有東西的範圍，記住腳底
        im = im.convert("RGBA")
        a = im.getchannel("A").point(lambda v: 255 if v > 200 else 0).getbbox()           # 只看本體，不看影子
        box = im.getchannel("A").point(lambda v: 255 if v > 6 else 0).getbbox()
        im.crop(box).save(dst / f"{n}.webp", quality=88, method=6)
        idx[n] = {"w": box[2] - box[0], "h": box[3] - box[1], "body": [a[0] - box[0], a[1] - box[1], a[2] - box[0], a[3] - box[1]]}
        continue
    im = im.convert("RGB")
    w, h = im.size
    st = ["#%02x%02x%02x" % im.crop((0, max(0, int(h * i / 8) - 6), 10, min(h, int(h * i / 8) + 7))).resize((1, 1), Image.BOX).getpixel((0, 0)) for i in range(9)]
    if n.startswith("p_gate"):                                                           # 六道柵欄（v3.51.0）另放 static/road/：老先生可能站在很左邊，只接最邊緣
        (dst.parent / "road").mkdir(exist_ok=True)
        join_left(im, st, .06).save(dst.parent / "road" / f"{n[2:]}.webp", quality=90, method=6)
        road[n[2:]] = st
        continue
    join_left(im, st).save(dst / f"{n}.webp", quality=90, method=6)
    c = im.crop((0, int(h * .1), int(w * .36), int(h * .9))).resize((1, 1), Image.BOX).getpixel((0, 0))
    L = lum(c)
    q = centre(im)
    p1, p2 = (round(100 * min(1, max(0, (q * 1600 - z / 2) / (1600 - z)))) for z in (900, 1200))           # 方形、4：3 裁切的水平位置
    idx[n] = {"p1": p1, "p2": p2, "st": st, "ink": "k" if (L + .05) / (lum((22, 23, 27)) + .05) >= 1.05 / (L + .05) else "w"}
if road:
    (dst.parent / "road" / "index.json").write_text(json.dumps(road, separators=(",", ":"), sort_keys=True), encoding="utf-8")
(dst / "index.json").write_text(json.dumps(idx, ensure_ascii=False, separators=(",", ":"), sort_keys=True), encoding="utf-8")
print(len(idx), "張", sum(p.stat().st_size for p in dst.glob("*.webp")) // 1024, "KB")
