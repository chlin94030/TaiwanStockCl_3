"""v3.57.0 每日短影片：把開盤報的投影片畫成直式 720×1280 的 MP4，約 40 秒，字幕版、沒有聲音，可以直接轉傳。

每天由盤前日報那一步順便產生（cli.py morning），不需要任何雲端影音服務，也不用付費：Pillow 畫圖、imageio-ffmpeg 內附的 ffmpeg 壓成 H.264。
只講市場：不放個股名單、不寫買賣動作（kosto/slides.build(market_only=True)）。產生失敗只會少一支影片，不影響日報。
字型是 Noto Sans／Serif CJK TC 的子集（kosto/data/font，SIL OFL 1.1）。"""
from __future__ import annotations

import base64
import re
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

W, H, FPS, SS = 720, 1280, 24, 2
HOLD, FADE, ANIM = 5.4, .34, 1.05                                      # 每張停幾秒、換場幾秒、進場動畫幾秒
FONT = Path(__file__).resolve().parent / "data" / "font"
FILES = {"sans": "NotoSansTC-Medium-subset.otf", "bold": "NotoSansTC-Bold-subset.otf", "serif": "NotoSerifTC-Bold-subset.otf"}
UP, DN, WARN, BLUE, WHITE = (255, 138, 134), (95, 208, 166), (240, 195, 106), (157, 185, 245), (255, 255, 255)
MAX_BYTES = 1_800_000                                                    # 影片放在 morning.json 裡，太大就不放


@lru_cache(maxsize=64)
def font(kind: str, size: int):
    from PIL import ImageFont
    return ImageFont.truetype(str(FONT / FILES[kind]), size * SS)


@lru_cache(maxsize=16384)
def has(kind: str, c: str) -> bool:
    """字型裡有沒有這個字（和缺字方框比對）。"""
    f = font(kind, 20)
    a, b = f.getmask(c), f.getmask("\uffff")
    return c == " " or c == "\u3000" or a.size != b.size or bytes(a) != bytes(b)


def kind_for(s: str, want: str) -> str:
    return want if all(has(want, c) for c in s) else "sans"


def clean(s: str) -> str:
    return "".join(c for c in str(s) if has("sans", c) or c.isspace())


def wrap(s: str, kind: str, size: int, w: int, lines: int = 3) -> list[str]:
    """依寬度換行；數字和英文不拆開，標點不放行首。"""
    f, out, cur = font(kind, size), [], ""
    for tk in re.findall(r"[A-Za-z0-9+\-−.,%:/～]+|\s|.", s):
        if cur and f.getlength(cur + tk) > w * SS and tk not in "，。、；：！？）」』%":
            out.append(cur.rstrip())
            cur = tk.lstrip()
        else:
            cur += tk
    out = [x for x in [*out, cur.rstrip()] if x]
    if len(out) > lines:
        out = out[:lines]
        out[-1] = out[-1][:-1] + "…"
    return out


@lru_cache(maxsize=1)
def backdrop() -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    t = (x / W * .3 + y / H * .7)[..., None]
    a, b, c = np.array([11, 20, 48], np.float32), np.array([16, 29, 66], np.float32), np.array([21, 42, 92], np.float32)
    im = np.where(t < .6, a + (b - a) * t / .6, b + (c - b) * (t - .6) / .4)
    r = np.sqrt(((x - W * .92) / (W * 1.05)) ** 2 + ((y - H * .04) / (H * .5)) ** 2)[..., None]
    im += np.clip(1 - r, 0, 1) * (np.array([46, 82, 152], np.float32) - im) * .9
    im[14, 14:-14], im[-15, 14:-14], im[14:-14, 14], im[14:-14, -15] = [im[q] * .86 + 255 * .14 for q in (np.s_[14, 14:-14], np.s_[-15, 14:-14], np.s_[14:-14, 14], np.s_[14:-14, -15])]
    return np.clip(im, 0, 255).astype(np.uint8)


def ease(t: float) -> float:
    t = min(1.0, max(0.0, t))
    return 1 - (1 - t) ** 3


class Pen:
    """在 2 倍大的透明圖層上畫，最後縮回 1 倍，線條才平滑。座標都用 1 倍。"""

    def __init__(self):
        from PIL import Image, ImageDraw
        self.im = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
        self.d = ImageDraw.Draw(self.im)

    def text(self, x, y, s, size, kind="sans", fill=WHITE, a=1.0, anchor="la"):
        if a > .01 and s:
            self.d.text((x * SS, y * SS), s, font=font(kind_for(s, kind), size), fill=(*fill, int(255 * min(1, a))), anchor=anchor)

    def box(self, x0, y0, x1, y1, fill=WHITE, a=1.0, r=0):
        if x1 > x0 and y1 > y0 and a > .003:
            self.d.rounded_rectangle((x0 * SS, y0 * SS, x1 * SS, y1 * SS), r * SS, fill=(*fill, int(255 * a)))

    def dot(self, x, y, r, fill=WHITE, a=1.0):
        self.d.ellipse(((x - r) * SS, (y - r) * SS, (x + r) * SS, (y + r) * SS), fill=(*fill, int(255 * a)))

    def line(self, pts, w, fill=WHITE, a=1.0):
        if len(pts) > 1:
            self.d.line([(x * SS, y * SS) for x, y in pts], fill=(*fill, int(255 * a)), width=int(w * SS), joint="curve")

    def poly(self, pts, fill, a):
        self.d.polygon([(x * SS, y * SS) for x, y in pts], fill=(*fill, int(255 * a)))

    def onto(self, bg: np.ndarray) -> np.ndarray:
        from PIL import Image
        q = np.asarray(self.im.resize((W, H), Image.LANCZOS), np.float32)
        a = q[..., 3:] / 255
        return np.clip(bg * (1 - a) + q[..., :3] * a, 0, 255).astype(np.uint8)


def col(t: str):
    return {"up": UP, "dn": DN, "warn": WARN}.get(t, WHITE)


def pc(x: float, d: int = 1) -> str:
    return f"{100 * x:+.{d}f}%".replace("-", "−")


def viz(p: Pen, v: dict | None, y0: float, y1: float, t: float) -> None:
    if not v:
        return
    k, L, R = v["type"], 48, W - 48
    if k == "tiles":
        g, w = 18, (R - L - 18) / 2
        h = min(150, (y1 - y0 - g) / 2)
        for i, (a, b, c) in enumerate(v["rows"][:4]):
            e = ease((t - .08 * i) / .6)
            x, y = L + (i % 2) * (w + g), y0 + (i // 2) * (h + g) + 14 * (1 - e)
            p.box(x, y, x + w, y + h, a=.09 * e, r=16)
            p.text(x + 24, y + 22, clean(a), 25, a=.72 * e)
            p.text(x + 24, y + 60, b, 52, "bold", col(c), e)
    elif k == "bars":
        rs = v["rows"][:6]
        mx, one = max((abs(a) for _, a in rs), default=.01) or .01, all(a >= 0 for _, a in rs) or all(a <= 0 for _, a in rs)
        st, x0, x1 = min(70, (y1 - y0) / max(1, len(rs))), L + 190, R - 116
        base = x0 if one else (x0 + x1) / 2
        p.box(base - 1, y0, base + 1, y0 + st * len(rs) - 14, a=.35)
        for i, (n, a) in enumerate(rs):
            e, y = ease((t - .07 * i) / .7), y0 + st * i
            ln = (x1 - x0) * (1 if one else .5) * abs(a) / mx * e
            c = UP if a >= 0 else DN
            p.text(L, y + 8, clean(n)[:7], 29, a=min(1, 2 * e))
            p.box(*((base, y + 12, base + ln, y + 42) if a >= 0 or one else (base - ln, y + 12, base, y + 42)), fill=c, r=5)
            p.text(R, y + 8, pc(a), 29, "bold", a=min(1, 2 * e), anchor="ra")
    elif k == "range":
        g = v.get("gap") or 0.0
        lo, hi = v.get("lo") if v.get("lo") is not None else g, v.get("hi") if v.get("hi") is not None else g
        m = .02 if max(abs(lo), abs(hi)) <= .019 else .04 if max(abs(lo), abs(hi)) <= .038 else .1
        X = lambda q: (L + R) / 2 + (R - L - 40) / 2 * max(-1, min(1, q / m))                                  # noqa: E731
        y, e = y0 + 120, ease(t / .8)
        p.box(L, y, R, y + 22, a=.13, r=11)
        for q in (-1, -.5, 0, .5, 1):
            p.box(X(q * m) - 1, y - 9, X(q * m) + 1, y + 31, a=.35)
            p.text(X(q * m), y + 46, "0" if q == 0 else pc(q * m, 0), 25, a=.68, anchor="ma")
        c = X(g)
        p.box(c + (X(lo) - c) * e, y, c + (X(hi) - c) * e, y + 22, fill=BLUE, a=.6, r=11)
        p.dot(c, y + 11, 20, (16, 29, 66))
        p.dot(c, y + 11, 15, UP if g >= 0 else DN)
        p.text(c, y - 84, pc(g), 50, "bold", UP if g > .0005 else DN if g < -.0005 else WHITE, e, "ma")
        p.text(W / 2, y + 118, "亮色帶是預估區間，圓點是中間值", 25, a=.62 * e, anchor="ma")
    elif k == "line":
        y = np.asarray(v["y"], float)
        lo, hi = float(y.min()), float(y.max())
        yb = y1 - 76
        P = [(L + (R - L - 10) * i / (len(y) - 1), y0 + 8 + (yb - y0 - 20) * (hi - a) / ((hi - lo) or 1)) for i, a in enumerate(y)]
        r, e = y[-1] / y[0] - 1, ease(t / .95)
        c, n = UP if r >= 0 else DN, max(2, int(len(P) * e))
        p.poly([*P[:n], (P[n - 1][0], yb), (P[0][0], yb)], c, .15)
        p.line(P[:n], 4, c)
        p.dot(*P[n - 1], 8, c)
        p.text(L, y1 - 58, pc(r), 40, "bold", c, e)
        p.text(L + 160, y1 - 48, f"近 {len(y)} 個交易日　{lo:,.0f}～{hi:,.0f}", 25, a=.7 * e)
    elif k in ("list", "times"):
        rs = v["rows"][:4 if k == "times" else 3]
        x, fs, lh = (L + 156, 38, 54) if k == "times" else (L + 58, 40, 58)
        txt = [wrap(clean(b if k == "times" else a), "sans", fs, R - x, 2 if k == "times" else 3) for a, b in rs]
        used = sum(lh * len(q) for q in txt)
        pad = min(62.0 if k == "times" else 44.0, max(18.0, (y1 - y0 - used) / (2 * max(1, len(rs)))))                                   # 內容少就把行距拉開，不要擠在上半部
        y = y0
        for i, ((a, _), ls) in enumerate(zip(rs, txt)):
            e = ease((t - .12 * i) / .6)
            if i:
                p.box(L, y, R, y + 1.5, a=.2 * e)
            y += pad
            p.text(L, y - (3 if k == "times" else 1), a if k == "times" else str(i + 1), 44 if k == "times" else 42, "bold", BLUE, e)
            for j, ln in enumerate(ls):
                p.text(x, y + j * lh + 10 * (1 - e), ln, fs, a=e)
            y += lh * len(ls) + pad


def frame(s: dict, t: float) -> np.ndarray:
    """一張投影片在進場後 t（0～1）的樣子。"""
    p, y, e = Pen(), 112, ease(t / .5)
    p.text(48, y, clean(s["kick"]), 29, a=.74)
    y += 52
    for ln in wrap(clean(s["title"]), kind_for(clean(s["title"]), "serif"), 58, W - 96, 2):
        p.text(48, y + 10 * (1 - e), ln, 58, "serif", a=e)
        y += 82
    if s.get("big"):
        p.text(48, y - 8, s["big"], 116, "bold", col(s.get("tone", "")), e)
        y += 150
    y += 18
    for i, b in enumerate(s.get("pts") or []):
        q = ease((t - .1 - .1 * i) / .6)
        for j, ln in enumerate(wrap(clean(b), "sans", 34, W - 130, 2)):
            if not j:
                p.dot(56, y + 27, 5.5, BLUE, q)
            p.text(78, y + 4 + 8 * (1 - q), ln, 34, a=.94 * q)
            y += 54
    v = s.get("viz") or {}
    top = max(y + 34, 560 if v.get("type") in ("tiles", "bars", "line", "range") else y + 20)
    viz(p, v, top, 1040, t)
    return p.onto(backdrop())


def captions(say: str, w: int = W - 150) -> list[str]:
    """旁白切成一行一行的字幕：照句號切，太長再照逗號切。"""
    out = []
    for q in re.findall(r"[^。！？]+[。！？]?", clean(say)):
        q = q.strip("。 ")
        if not q:
            continue
        cur = ""
        for x in re.findall(r"[^，；、]+[，；、]?", q):
            if cur and font("sans", 31).getlength(cur + x) > w * SS:
                out.append(cur.rstrip("，；、"))
                cur = x
            else:
                cur += x
        out.append(cur.rstrip("，；、"))
    return out[:4]


def overlay(im: np.ndarray, i: int, n: int, k: float, cap: str, foot: str) -> np.ndarray:
    """進度條與字幕（每一格都變，直接改像素）。"""
    out = im.copy()
    g, x0, x1 = 6, 40, W - 40
    w = (x1 - x0 - g * (n - 1)) / n
    for j in range(n):
        a = int(x0 + j * (w + g))
        b = int(a + w)
        out[58:62, a:b] = (out[58:62, a:b] * .78 + 255 * .22).astype(np.uint8)
        q = 1.0 if j < i else k if j == i else 0.0
        out[58:62, a: int(a + w * q)] = 255
    c = _cap(cap, foot)
    a = c[..., 3:].astype(np.float32) / 255
    out[1070:] = (out[1070:] * (1 - a) + c[..., :3] * a).astype(np.uint8)
    return out


@lru_cache(maxsize=64)
def _cap(cap: str, foot: str) -> np.ndarray:
    from PIL import Image
    p = Pen()
    if cap:
        w = min(W - 72, font("sans", 31).getlength(cap) / SS + 56)
        p.box((W - w) / 2, 1086, (W + w) / 2, 1150, (0, 0, 0), .42, 16)
        p.text(W / 2, 1117, cap, 31, anchor="mm")
    p.text(W / 2, 1212, foot, 22, a=.6, anchor="mm")
    return np.asarray(p.im.resize((W, H), Image.LANCZOS))[1070:]


def frames(slides: list[dict], date: str = ""):
    """逐格產生 RGB。"""
    n, prev = len(slides), None
    hold, anim, fade = int(HOLD * FPS), int(ANIM * FPS), int(FADE * FPS)
    foot = f"KOSTO　{date}開盤報　程式依公開資料整理，不是投資建議"
    for i, s in enumerate(slides):
        cs, still = captions(s.get("say") or ""), None
        for f in range(hold):
            if f <= anim:
                still = frame(s, f / anim)
            im = still
            if prev is not None and f < fade:
                a = (f + 1) / (fade + 1)
                im = (prev * (1 - a) + still * a).astype(np.uint8)
            c = cs[min(len(cs) - 1, int(f / hold * len(cs)))] if cs else ""
            yield overlay(im, i, n, (f + 1) / hold, c, foot)
        prev = still


def render(slides: list[dict], out: Path | str, date: str = "", crf: int = 27) -> dict:
    """寫成 MP4。回傳 {sec, bytes, frames, took}。"""
    import imageio_ffmpeg as F
    if not slides:
        raise ValueError("沒有投影片")
    t0, n = time.time(), 0
    wr = F.write_frames(str(out), (W, H), pix_fmt_in="rgb24", pix_fmt_out="yuv420p", fps=FPS, codec="libx264", quality=None, macro_block_size=16, output_params=["-crf", str(crf), "-preset", "medium", "-tune", "animation", "-movflags", "+faststart", "-g", str(FPS * 4)], ffmpeg_log_level="error")
    wr.send(None)
    try:
        for im in frames(slides, date):
            wr.send(np.ascontiguousarray(im))
            n += 1
    finally:
        wr.close()
    return {"sec": round(n / FPS, 1), "bytes": Path(out).stat().st_size, "frames": n, "took": round(time.time() - t0, 1)}


def attach(rep: dict, out: Path | str, log=lambda *_: None, put=None) -> dict:
    """盤前日報那一步呼叫：產生影片並放進日報（base64）。失敗就照實寫原因，日報照常發布。"""
    from . import slides as S
    try:
        d = str(rep.get("date") or "")
        x = render(S.build(rep, market_only=True), out, f"{int(d[5:7])}/{int(d[8:10])} " if len(d) == 10 else "")
        if x["bytes"] > MAX_BYTES:
            return {**x, "why": "檔案太大，沒有放進日報"}
        log(f"開盤報短影片：{x['sec']} 秒、{x['bytes'] / 1e6:.2f} MB（{x['took']} 秒畫完）")
        if put is not None:                                                     # v3.58.0（RC23-08）：能另外上傳就不塞進日報，日報從 1 MB 多降到 300 KB 以下
            try:
                put(out)
                return {**x, "mime": "video/mp4", "asset": Path(out).name}
            except Exception as e:  # noqa: BLE001
                log(f"短影片另外上傳沒成功，改放在日報裡：{type(e).__name__}: {str(e)[:80]}")
        return {**x, "mime": "video/mp4", "b64": base64.b64encode(Path(out).read_bytes()).decode("ascii")}
    except Exception as e:  # noqa: BLE001
        log(f"開盤報短影片沒做成（不影響日報）：{type(e).__name__}: {e}")
        return {"why": f"{type(e).__name__}: {str(e)[:120]}"}
