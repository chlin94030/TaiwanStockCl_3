"""頁面靜物：每一頁一張。主人和狗是木頭玩偶（科斯托蘭尼：經濟是主人，股價是狗）。"""
from kit import *  # noqa: F401,F403
from kit import _done as done, _mesh
from sectors import ALU, BLUSH, BRASS, CLAY, COPPER, CREAM, GOLD, INK, MARI, SKY, STEEL, ULTRA, WHITE, chip

S = {}


def scene(bg, **k):
    def deco(f):
        S[f.__name__] = (bg, f, k)
        return f
    return deco


# ------------------------------------------------------------------ 玩偶
def egg(x, y, z, r=.3, m=None, rot=(0, 0, 0), parent=None):
    P = []
    for i in range(25):
        t = math.pi * i / 24
        P.append((max(0, r * math.sin(t) * (1 - .13 * -math.cos(t))) if 0 < i < 24 else 0, -r * 1.28 * math.cos(t)))
    return lathe(P, m or mat("clay", "#fbf6ea", rough=.42), (x, y, z), rot, parent=parent, n=72)


def dog(p, pose="walk", col="#17191f", collar=MARI):
    """台灣犬玩偶：尖耳、捲尾、項圈。頭朝 +x，腳在 z=0。"""
    m = mat("clay", col, rough=.38)
    run = pose == "run"
    g = group((0, 0, .12 if run else 0), (0, -7 if run else 0, 0), 1, p)
    ball(.33, m, (.38, 0, .92), (1.18, .86, 1.05), parent=g)
    ball(.27, m, (-.5, 0, .9), (1.2, .86, 1.0), parent=g)
    lathe([(0, -.62), (.2, -.55), (.25, -.3), (.23, 0), (.28, .35), (.24, .6), (0, .72)], m, (-.05, 0, .92), (0, 90, 0), parent=g)
    lathe([(.25, 0), (.17, .3), (.155, .52), (0, .6)], m, (.55, 0, 1.02), (0, 34, 0), parent=g)
    ball(.23, m, (.93, 0, 1.5), (1.12, .9, .95), parent=g)
    lathe([(0, 0), (.15, 0), (.095, .3), (.06, .38), (0, .4)], m, (1.0, 0, 1.45), (0, 98, 0), parent=g)
    ball(.05, mat("gloss", "#050608", rough=.1), (1.41, 0, 1.42), parent=g, sub=3)
    for s in (-1, 1):
        lathe([(0, 0), (.095, 0), (.075, .14), (0, .36)], m, (.84, s * .13, 1.62), (s * -9, -6, 0), parent=g, n=40)
        ball(.032, mat("gloss", "#f6efe0"), (1.12, s * .155, 1.56), parent=g, sub=3)
    A = ((.52, 34), (.36, -14), (-.5, -36), (-.6, 20)) if run else ((.5, 7), (.38, -9), (-.52, 9), (-.62, -8))
    for i, (x, a) in enumerate(A):
        y = .15 if i % 2 else -.15
        lathe([(0, 0), (.075, .01), (.06, .12), (.075, .4), (.115, .82), (0, .92)], m, (x + math.sin(rad(a)) * -.86, y, .86 - .86 * math.cos(rad(a))), (0, a, 0), parent=g, n=40)
        ball(.085, m, (x + math.sin(rad(a)) * -.86 + .05, y, .9 - .86 * math.cos(rad(a))), (1.35, .9, .7), parent=g, sub=4)
    tube([(-.7, 0, 1.0), (-.98, 0, 1.2), (-1.02, 0, 1.52), (-.8, 0, 1.68), (-.62, 0, 1.54), (-.7, 0, 1.4)], .075, m, parent=g, radii=[1.2, 1.15, 1.0, .85, .65, .4])
    torus(.19, .035, mat("rubber", collar), (.72, 0, 1.25), (0, 34, 0), g, n=60, k=14)
    ball(.06, mat("metal", GOLD), (.87, 0, 1.08), parent=g, sub=4)
    return g


def man(p, hand=(.62, -.12, 1.15)):
    """老先生玩偶：圓帽、長大衣、圍巾。面朝 +x。"""
    coat, k, sk = mat("fabric", ULTRA, scale=70), mat("clay", INK, rough=.45), mat("wood", "#f0c79a", dark="#dfae7c")
    for y, a in ((-.13, 10), (.13, -12)):
        cyl(.085, .72, k, (math.sin(rad(a)) * -.3, y, .36), (0, a, 0), parent=p, bevel=.02, n=32)
        ball(.12, k, (math.sin(rad(a)) * -.62 + .07, y, .07), (1.6, .9, .62), parent=p, sub=4)
    lathe([(.0, .5), (.5, .5), (.52, .54), (.43, 1.05), (.36, 1.5), (.29, 1.82), (.16, 1.95), (0, 1.97)], coat, parent=p)
    for i in range(3):
        ball(.032, mat("metal", GOLD), (.505 - i * .055, 0, .85 + i * .28), parent=p, sub=3)
    torus(.19, .07, mat("fabric", MARI, scale=60), (0, 0, 1.97), parent=p, n=48, k=14)
    box(.09, .2, .5, mat("fabric", MARI, scale=60), (.36, .12, 1.72), (0, -13, 0), .03, p)
    ball(.27, sk, (.02, 0, 2.26), (1, .95, 1.1), parent=p)
    ball(.055, sk, (.31, 0, 2.24), (1.5, .9, .9), parent=p, sub=4)
    for s in (-1, 1):
        ball(.028, k, (.26, s * .1, 2.33), parent=p, sub=3)
        ball(.07, mat("clay", "#e9e4da"), (.25, s * .07, 2.13), (.6, 1.25, .5), parent=p, sub=4)
        ball(.05, sk, (0, s * .26, 2.25), parent=p, sub=3)
    lathe([(0, 0), (.44, 0), (.46, .02), (.44, .045), (.275, .06), (.265, .3), (.2, .38), (0, .4)], k, (0, 0, 2.43), (0, -5, 0), parent=p)
    cyl(.278, .07, mat("fabric", MARI), (0, 0, 2.53), (0, -5, 0), parent=p, bevel=.005)
    tube([(.05, -.3, 1.7), (.22, -.4, 1.35), hand], .1, coat, parent=p, radii=[1.1, 1.0, .85])
    ball(.095, sk, hand, parent=p, sub=4)
    tube([(.0, .3, 1.7), (-.12, .42, 1.3), (-.02, .4, .98)], .1, coat, parent=p, radii=[1.1, 1.0, .85])
    ball(.095, sk, (-.02, .4, .92), parent=p, sub=4)


# ------------------------------------------------------------------ 二十頁
@scene("marigold")
def daily():
    p, k = mat("paper", "#f4efe4"), mat("matte", "#2a2c33")
    g = group((.0, .35, 0), (0, 0, -17), 1.22)
    for i in range(7):
        box(2.35, 1.72, .035, p, (.01 * (i % 3), .008 * (i % 2), .025 + i * .036), (0, 0, (i % 3 - 1) * .7), .012, g)
    z = .283
    box(2.0, .2, .006, k, (0, .62, z), bevel=.001, parent=g)
    box(2.05, .015, .006, k, (0, .47, z), bevel=.001, parent=g)
    box(.98, .72, .006, mat("matte", ULTRA), (-.52, .06, z), bevel=.001, parent=g)
    prism([(-.95, -.24), (-.65, .06), (-.45, -.08), (-.1, .28), (-.1, -.24)], .009, mat("matte", MARI), (0, 0, z + .004), parent=g, bevel=.001)
    for c in range(2):
        for i in range(8):
            box(.42 if i % 4 != 3 else .26, .028, .005, mat("matte", "#7b7a76"), (.3 + c * .5 - (0 if i % 4 != 3 else .08), .36 - i * .088, z), bevel=.001, parent=g)
    for i in range(4):
        box(.95, .028, .005, mat("matte", "#7b7a76"), (-.52, -.42 - i * .088, z), bevel=.001, parent=g)
        box(.95, .028, .005, mat("matte", "#7b7a76"), (.53, -.42 - i * .088, z), bevel=.001, parent=g)
    q = group((1.15, 1.35, 0), scale=1.2)
    lathe([(0, .02), (.4, .02), (.62, .12), (.64, .15), (.4, .07), (0, .06)], mat("gloss", WHITE, rough=.12), parent=q, sub=1)
    lathe([(0, .08), (.26, .08), (.29, .14), (.42, .7), (.44, .84), (.4, .84), (.26, .16), (0, .14)], mat("gloss", WHITE, rough=.12), parent=q, sub=1)
    cyl(.385, .02, mat("gloss", "#4a2413", rough=.08), (0, 0, .74), parent=q, bevel=.002)
    torus(.2, .045, mat("gloss", WHITE, rough=.12), (.5, 0, .5), (90, 0, 0), q, n=48, k=14)
    e = group((-.95, -1.15, .36), (0, 0, 26), 1.12)
    for s in (-1, 1):
        torus(.27, .03, mat("gloss", INK, rough=.1), (s * .34, 0, 0), (68, 0, 0), e, n=60, k=12)
        lathe([(0, -.01), (.255, -.008), (.255, .008), (0, .01)], mat("glass", "#eef3ff"), (s * .34, 0, 0), (68, 0, 0), parent=e)
        tube([(s * .6, .03, .08), (s * .64, .5, .06), (s * .6, .95, -.2)], .024, mat("gloss", INK, rough=.1), parent=e)
    tube([(-.1, -.02, .08), (0, -.03, .13), (.1, -.02, .08)], .026, mat("gloss", INK, rough=.1), parent=e)


def _clock(x, y, s, c, h, m, a):
    g = group((x, y, 0), (0, 0, a), s)
    b = group((0, 0, 1.0), (90, 0, 0), 1, g)
    cyl(.82, .5, mat("gloss", c, rough=.15), parent=b, bevel=.1, n=120)
    cyl(.7, .52, mat("paper", "#fbf7ee"), parent=b, bevel=.01, n=120)
    for i in range(12):
        t = rad(i * 30)
        box(.035 if i % 3 else .06, .1 if i % 3 else .16, .012, mat("matte", INK), (.56 * math.sin(t), .56 * math.cos(t), .265), (0, 0, -i * 30), .004, b)
    for t, L, w in ((h * 30 + m / 2, .34, .065), (m * 6, .5, .045)):
        box(w, L, .02, mat("matte", INK), ((L / 2 - .05) * math.sin(rad(t)), (L / 2 - .05) * math.cos(rad(t)), .285), (0, 0, -t), .008, b)
    cyl(.055, .06, mat("metal", GOLD), (0, 0, .29), parent=b)
    for q in (-1, 1):
        lathe([(.3, 0), (.31, .03), (.22, .2), (0, .27)], mat("metal", GOLD, rough=.18), (q * .42, 0, 1.76), (0, q * 24, 0), parent=g)
        cyl(.05, .4, mat("metal", STEEL), (q * .5, 0, .16), (0, q * -22, 0), parent=g)
    torus(.2, .03, mat("metal", STEEL), (0, 0, 2.05), (90, 0, 0), g, n=40, k=10)
    box(.05, .07, .2, mat("metal", STEEL), (0, 0, 1.92), parent=g)


@scene("lilac")
def sync():
    _clock(-.75, .15, .98, ULTRA, 9, 30, 14)
    _clock(1.0, .75, 1.22, MARI, 21, 30, -14)
    tube([(-.3, -.75, .05), (.3, -1.35, .05), (1.1, -1.0, .05), (.6, -.6, .05), (.1, -1.0, .05), (.9, -1.55, .05), (1.7, -1.25, .05)], .045, mat("rubber", INK))


@scene("ultra")
def flash():
    g = group((.35, .4, 1.35), (0, 0, -154))
    q = group(rot=(0, 72, 0), parent=g)
    lathe([(.2, -.75), (.23, -.75), (.3, -.2), (.5, .45), (.92, 1.1), (1.0, 1.16), (.95, 1.2), (.86, 1.12), (.45, .5), (.24, -.2), (.16, -.7)], mat("gloss", MARI, rough=.16), parent=q, sub=1)
    cyl(.27, .42, mat("gloss", INK, rough=.2), (0, 0, -.9), parent=q, bevel=.06)
    torus(.97, .05, mat("gloss", WHITE, rough=.2), (0, 0, 1.15), parent=q)
    cyl(.1, .8, mat("rubber", INK), (-.2, 0, -.72), (0, 12, 0), parent=g, bevel=.04)
    for x, y, z, s, a in ((-1.35, -.35, 1.05, 1.0, 12), (1.35, -1.1, .55, .56, -22)):
        prism([(.14 * s, .95 * s), (-.42 * s, -.05 * s), (-.04 * s, -.05 * s), (-.2 * s, -.95 * s), (.44 * s, .18 * s), (.06 * s, .18 * s)], .2 * s, mat("gloss", WHITE if s == 1 else MARI, rough=.15), (x, y, z), (88, 0, a), .035 * s)


@scene("clay")
def live():
    g = group((.35, .5, 1.42), (80, 0, -16))
    cyl(1.25, .34, mat("brushed", STEEL), parent=g, bevel=.09, n=150)
    cyl(1.08, .36, mat("paper", "#fbf7ee"), parent=g, bevel=.01, n=150)
    for i in range(60):
        t = rad(i * 6)
        L = .15 if i % 5 == 0 else .07
        box(.034 if i % 5 == 0 else .014, L, .01, mat("matte", INK), ((.98 - L / 2) * math.sin(t), (.98 - L / 2) * math.cos(t), .186), (0, 0, -i * 6), .002, g)
    P = [(0, 0)] + [(.82 * math.sin(rad(a)), .82 * math.cos(rad(a))) for a in range(0, 73, 4)]
    prism(P, .012, mat("matte", MARI), (0, 0, .19), parent=g, bevel=.001)
    box(.03, 1.15, .016, mat("gloss", ULTRA), (.4 * math.sin(rad(72)), .4 * math.cos(rad(72)), .2), (0, 0, -72), .006, g)
    cyl(.08, .05, mat("metal", INK), (0, 0, .2), parent=g)
    cyl(.16, .24, mat("brushed", STEEL), (0, 1.36, 0), (90, 0, 0), parent=g, bevel=.03)
    cyl(.24, .2, mat("gloss", ULTRA, rough=.2), (0, 1.55, 0), (90, 0, 0), parent=g, bevel=.05)
    cyl(.1, .3, mat("brushed", STEEL), (.95, .95, 0), (90, 0, -45), parent=g, bevel=.03)
    tube([(-.5, .55, .12), (-1.35, -.25, .08), (-1.75, -1.05, .06), (-.9, -1.55, .06), (.2, -1.25, .06), (1.2, -1.6, .06)], .055, mat("fabric", INK, scale=90))


@scene("sky")
def insight():
    g = group((.3, .55, 0), (0, 14, -10))
    n, R, H = 8, 1.72, .78
    for i in range(n):                                                                  # 傘面：八片，中間鼓、邊緣內凹
        bm, V = bmesh.new(), []
        for a in range(9):
            t = a / 8
            row = []
            for b in range(9):
                u = b / 8
                th = 2 * math.pi * (i + u) / n
                sag = 1 - .085 * math.sin(math.pi * u) * t
                r = R * math.sin(t * math.pi / 2 * .97) * sag
                row.append(bm.verts.new((r * math.cos(th), r * math.sin(th), 2.35 + H * math.cos(t * math.pi / 2 * .97) - .05 * math.sin(math.pi * u) * t)))
            V.append(row)
        for a in range(8):
            for b in range(8):
                bm.faces.new((V[a][b], V[a + 1][b], V[a + 1][b + 1], V[a][b + 1]))
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=.0005)
        o = _mesh("gore", bm)
        done(o, mat("fabric", MARI if i % 2 else "#f7cf5b", scale=120), parent=g)
        q = o.modifiers.new("s", "SOLIDIFY")
        q.thickness = .015
    cyl(.035, 2.75, mat("metal", STEEL), (0, 0, 1.8), parent=g, n=24)
    lathe([(0, 0), (.05, .02), (.02, .2), (0, .24)], mat("gloss", INK), (0, 0, 3.12), parent=g)
    tube([(0, 0, .5), (0, 0, .2), (.02, 0, .05), (.2, 0, 0), (.36, 0, .08), (.38, 0, .25)], .06, mat("wood", "#8a5230"), parent=g)
    w = mat("glass", "#dfe9ff")
    r = random.Random(6)
    for i in range(26):
        x, y, z = r.uniform(-2.1, 2.1), r.uniform(-1.6, .3), r.uniform(.5, 3.2)
        if abs(x - .2) < 1.5 and z < 2.6:
            continue
        lathe([(0, 0), (.05, .03), (.06, .08), (.03, .17), (0, .24)], w, (x, y, z), (0, 0, 0), n=28)
    for x, y, a, b in ((-1.1, -.95, .62, .3), (1.05, -1.25, .5, .22), (.0, -1.5, .3, .13)):
        ball(1, mat("gloss", "#5f79d8", rough=.02), (x, y, .0), (a, b, .02))
    d = group((.95, -.45, 0), (0, 0, 195), .62)
    dog(d)


@scene("ultra")
def market():
    H = (.55, .8, .62, 1.0, 1.25, 1.05, 1.4, 1.75)
    for i, h in enumerate(H):
        c = (WHITE, "#c9d3f7", MARI, "#8ea0ff", WHITE, "#c9d3f7", "#8ea0ff", MARI)[i]
        box(.5, .95, h, mat("concrete", c, dark=c), (-1.85 + i * .52, .55, h / 2), bevel=.02)
    m = group((-.28, .5, 1.02), (0, 0, -6), .5)
    man(m)
    d = group((1.32, .5, 1.75), (0, 0, -6), .5)
    dog(d, "run")
    tube([(.03, .42, 1.6), (.5, .4, 1.72), (1.0, .42, 2.1), (1.66, .47, 2.38)], .012, mat("rubber", WHITE))
    for i, h in enumerate((.22, .36, .3, .5, .42)):
        box(.34, .34, h, mat("gloss", INK if i % 2 else "#8ea0ff", rough=.25), (-1.35 + i * .62, -.85, h / 2), bevel=.02)


@scene("teal")
def world():
    b = mat("metal", BRASS, rough=.2)
    g = group((.3, .5, 1.72), (0, 23, 12))
    ball(.62, mat("gloss", ULTRA, rough=.1), parent=g)
    for i in range(6):
        torus(1.22, .02 if i else .035, b, (0, 0, 0), (90, i * 30, 0), g, n=140, k=12)
    for z in (-.9, -.5, 0, .5, .9):
        torus(math.sqrt(1.22 ** 2 - z * z), .03 if z == 0 else .016, b, (0, 0, z), parent=g, n=140, k=12)
    cyl(.022, 3.0, b, parent=g, n=20)
    torus(1.38, .06, b, (.3, .5, 1.72), (90, 0, 12), n=140, k=16)
    lathe([(0, 0), (.62, 0), (.66, .06), (.3, .16), (.12, .24), (.09, .36), (0, .38)], mat("wood", "#7a4528"), (.3, .5, 0))
    for x, y, r, c in ((-1.25, -.65, .3, MARI), (-.65, -1.15, .18, WHITE), (1.55, -.9, .24, "#e8795a")):
        ball(r, mat("gloss", c, rough=.12), (x, y, r))


@scene("lilac")
def chain():
    def link(x, y, z, rot, c):
        q = []
        for i in range(48):
            t = 2 * math.pi * i / 48
            q.append((.34 * math.cos(t) + (.32 if math.cos(t) > 0 else -.32), .36 * math.sin(t), 0))
        tube(q, .13, c, (x, y, z), rot, closed=True, res=14)
    ch, y = mat("chrome", "#dfe3ec"), mat("gloss", MARI, rough=.12)
    k = [(-1.75, -.35, .16), (-.98, -.08, .42), (-.2, .15, .3), (.58, .4, .62), (1.32, .55, 1.05), (1.72, .6, 1.85), (1.8, .62, 2.72)]
    for i, (a, b, c) in enumerate(k):
        d = Vector(k[min(i + 1, len(k) - 1)]) - Vector(k[max(i - 1, 0)])
        az, el = math.degrees(math.atan2(d.y, d.x)), math.degrees(math.atan2(d.z, math.hypot(d.x, d.y)))
        m = Matrix.Rotation(rad(az), 3, "Z") @ Matrix.Rotation(rad(-el), 3, "Y") @ Matrix.Rotation(rad(90 * (i % 2)), 3, "X")
        link(a, b, c, tuple(math.degrees(v) for v in m.to_euler()), y if i == 3 else ch)
    chip(None, -.55, -1.15, 0, .8, 16)
    chip(None, .75, -1.05, 0, .55, -20, lid=False)


@scene("ultra")
def picks():
    g = group((.15, .25, 0), (0, 0, -20))
    p = mat("concrete", "#cfc6b6", dark="#bdb3a2")
    box(3.5, 1.85, .3, p, (0, 0, .2), bevel=.1, parent=g, seg=6)
    r = random.Random(8)
    for i in range(4):
        for j in range(2):
            x, y = -1.29 + i * .86, -.43 + j * .86
            lathe([(.22, 0), (.36, .3), (.415, .34), (.4, .3), (.24, .06)], p, (x, y, .28), parent=g)
            egg(x, y, .74, .34, mat("metal", "#eab544", rough=.2) if (i, j) == (1, 0) else mat("clay", r.choice(("#fbf6ea", "#f1dcc0", "#fbf6ea", "#e8c7a0")), rough=.42), (r.uniform(-6, 6), r.uniform(-6, 6), 0), g)
    for i in range(3):
        for j in range(3):
            lathe([(.17, 0), (.05, .36), (0, .37)], p, (-.86 + i * .86, -.86 + j * .86, .3), parent=g, n=40)
    box(3.5, .08, 1.5, p, (0, 1.05, .92), (-16, 0, 0), .04, g)
    egg(1.15, -1.45, .32, .3, mat("clay", "#f1dcc0", rough=.42), (90, 0, 62))


@scene("blush")
def score():
    w = mat("concrete", "#f3eee4", dark="#e2dacb")
    for x, h in ((-.05, 1.25), (-1.2, .85), (1.1, .6)):
        box(1.12, 1.1, h, w, (x, .55, h / 2), bevel=.02)
    def cup(x, z, s, c):
        m = mat("metal", c, rough=.16)
        g = group((x, .55, z), (0, 0, 0), s)
        lathe([(0, 0), (.36, 0), (.36, .12), (.1, .2), (.07, .48), (.2, .6), (.42, .85), (.5, 1.35), (.46, 1.35), (.37, .88), (0, .68)], m, parent=g)
        for q in (-1, 1):
            torus(.23, .035, m, (q * .55, 0, 1.08), (90, 0, 0), g, n=48, k=12)
    cup(-.05, 1.25, 1.0, "#eab544")
    cup(-1.2, .85, .82, "#d9dde6")
    cup(1.1, .6, .75, COPPER)
    r = random.Random(4)
    for i in range(46):
        x, y = r.uniform(-1.9, 1.9), r.uniform(-1.6, -.3)
        box(.09, .05, .008, mat("gloss", r.choice((ULTRA, MARI, WHITE, "#e8795a"))), (x, y, .012 + r.random() * .02), (r.uniform(-16, 16), r.uniform(-16, 16), r.uniform(0, 180)), .001)


@scene("clay")
def screens():
    D = ((-1.55, .5, .95, INK), (-.95, .55, 1.45, WHITE), (-.35, .5, 1.15, WHITE), (.25, .55, 1.95, WHITE), (.85, .5, 1.6, INK), (1.45, .55, 2.25, WHITE))
    for i, (x, y, h, c) in enumerate(D):
        cyl(.215, h, mat("wax", c), (x, y, h / 2 + .05), bevel=.025)
        lathe([(0, 0), (.33, 0), (.35, .05), (.24, .05), (.23, .1), (0, .1)], mat("metal", BRASS, rough=.2), (x, y, 0))
        cyl(.014, .2, mat("matte", INK), (x, y, h + .13), n=10, bevel=.001)
        lathe([(0, 0), (.055, .06), (.065, .13), (.03, .26), (0, .36)], mat("emit", "#ffc35a", power=11), (x, y, h + .17), n=32)
    box(4.2, .9, .045, mat("wood", "#8a5230", dark="#5f3519", dir=(.12, 1.2, 1.2)), (0, .52, -.0), bevel=.015)
    g = group((-.6, -1.0, .15), (0, 0, 22))
    box(.62, .4, .2, mat("paper", ULTRA), (0, 0, 0), bevel=.01, parent=g)
    for i in range(4):
        cyl(.022, .75, mat("wood", "#e8c79a"), (.95 + i * .1, .05 + i * .06, -.11), (0, 90, 16 * i - 20), n=10, bevel=.001)


@scene("marigold")
def rebound():
    for i, h in enumerate((1.7, 1.15, .6)):
        box(.95, 1.5, h, mat("concrete", "#f3eee4", dark="#e2dacb"), (-1.55 + i * .95, .6, h / 2), bevel=.02)
    c = Vector((0, 0, 0))
    P = [(-1.55, 2.35), (-.95, 2.62), (-.6, 1.62), (-.2, 2.0), (.15, 1.75), (.35, 1.02), (.7, 1.5), (1.05, 1.62), (1.4, 1.25), (1.62, .36)]
    for i, (x, z) in enumerate(P):
        last = i == len(P) - 1
        ball(.3 if last else .3, mat("gloss", ULTRA, rough=.12) if last else mat("gloss", ULTRA, rough=.2, alpha=.12 + .06 * i), (x, .15, z - (.06 if last else 0)))
    pts = [(.33 * math.cos(t * .42), .33 * math.sin(t * .42), .07 + t * .0125) for t in range(105)]
    tube(pts, .055, mat("chrome", "#dfe3ec"), (-.65, -1.05, 0), res=8)
    del c


@scene("sand")
def stock():
    chip(None, .15, .15, 0, 2.05, 18)
    g = group((.55, -.35, 1.32), (52, 0, -22))
    torus(.98, .1, mat("brushed", STEEL), parent=g)
    torus(.98, .06, mat("metal", GOLD), (0, 0, .09), parent=g)
    lathe([(0, -.13), (.5, -.1), (.92, 0), (.5, .1), (0, .13)], mat("glass", "#ffffff"), parent=g)
    cyl(.08, .4, mat("metal", STEEL), (.82, -.82, 0), (90, 0, 45), parent=g)
    lathe([(0, 0), (.1, 0), (.15, .15), (.13, .8), (.17, 1.2), (.1, 1.32), (0, 1.33)], mat("wood", "#8a5230"), (.95, -.95, 0), (90, 0, 45), parent=g)
    for x, y, c in ((-1.55, -.6, MARI), (-1.2, -1.05, ULTRA)):
        cyl(.3, .1, mat("gloss", c, rough=.2), (x, y, .05), bevel=.025)


@scene("cobalt", fill=.55)
def us():
    c = mat("concrete", "#e9e3d6", dark="#d5cdbd")
    def tower(x, y, T, m, glow=True):
        z = 0
        for w, h in T:
            box(w, w, h, m, (x, y, z + h / 2), bevel=.01)
            n = max(2, int(w / .17))
            for f in range(max(1, int(h / .19))):
                for i in range(n):
                    q = (i - (n - 1) / 2) * w / n * .92
                    lit = (f * 7 + i * 3 + int(x * 10)) % 5 != 0
                    e = mat("emit", "#ffd98a", power=1.5) if lit and glow else mat("gloss", "#1a2348", rough=.06)
                    box(.055, .01, .1, e, (x + q, y - w / 2 - .003, z + .12 + f * .19), bevel=.001)
                    box(.01, .055, .1, mat("gloss", "#1a2348", rough=.06), (x + w / 2 + .003, y + q, z + .12 + f * .19), bevel=.001)
            z += h
        return z
    z = tower(.35, .65, ((1.05, 1.05), (.8, .8), (.55, .5), (.32, .25)), c)
    lathe([(.1, 0), (.02, .5), (0, .55)], mat("metal", GOLD), (.35, .65, z))
    tower(-.75, .85, ((.8, 1.35), (.55, .5)), mat("matte", CLAY))
    tower(1.35, .35, ((.75, 1.5), (.5, .25)), mat("matte", "#9fb0f4"))
    tower(-1.5, .35, ((.6, .75),), mat("matte", MARI))
    tower(.95, -.45, ((.5, .6),), mat("matte", "#e8795a"))
    for i, x in enumerate((-.9, -.1, 1.7)):
        g = group((x, -1.15 - (i % 2) * .2, 0), (0, 0, 6))
        box(.52, .24, .11, mat("gloss", MARI, rough=.15), (0, 0, .11), bevel=.04, parent=g)
        box(.28, .21, .1, mat("gloss", INK, rough=.05), (-.02, 0, .2), bevel=.035, parent=g)
        for a in (-.16, .16):
            for b in (-.11, .11):
                cyl(.055, .04, mat("rubber", INK), (a, b, .055), (90, 0, 0), parent=g, n=24)


@scene("sky")
def etf():
    g = group((.25, .35, 0), (0, 0, 12))
    a, b = mat("wood", "#c98f52", dark="#9c6530"), mat("wood", "#dcab70", dark="#b8803f")
    for k in range(9):
        R = .88 + k * .052
        z = .1 + k * .125
        q = [((R + .035 * math.sin(i * math.pi / 2 + k * math.pi)) * math.cos(2 * math.pi * i / 72), (R + .035 * math.sin(i * math.pi / 2 + k * math.pi)) * math.sin(2 * math.pi * i / 72), z) for i in range(72)]
        tube(q, .062, a if k % 2 else b, closed=True, parent=g, res=5)
    torus(1.36, .095, a, (0, 0, 1.22), parent=g)
    cyl(.86, .08, b, (0, 0, .06), parent=g)
    tube([(-1.32, 0, 1.2), (-1.3, 0, 2.0), (-.75, 0, 2.75), (0, 0, 2.95), (.75, 0, 2.75), (1.3, 0, 2.0), (1.32, 0, 1.2)], .075, a, parent=g)
    r = random.Random(12)
    for x, y, z in ((-.72, -.35, 1.12), (-.12, -.68, 1.12), (.55, -.5, 1.14), (.85, .1, 1.12), (.3, .1, 1.34), (-.35, .15, 1.32), (-.85, .4, 1.1), (.1, .7, 1.14), (.65, .65, 1.1)):
        egg(x, y, z, .34, mat("clay", r.choice(("#fbf6ea", "#f1dcc0", "#fbf6ea", "#e8c7a0")), rough=.42), (r.uniform(-50, 50), r.uniform(-50, 50), 0), g)
    egg(-1.25, -1.05, .32, .31, mat("metal", "#eab544", rough=.2), (90, 0, 40))


@scene("lilac")
def alloc():
    prism([(-.62, 0), (.62, 0), (0, .95)], .9, mat("gloss", ULTRA, rough=.18), (.15, .4, 0), (90, 0, 0), .04)
    g = group((.15, .4, 1.02), (0, 9, 0))
    box(4.0, .8, .1, mat("wood", "#dba36c", dir=(.12, 1.2, 1.2)), bevel=.02, parent=g)
    c = mat("metal", "#eab544", rough=.2)
    for k, (x, n) in enumerate(((1.6, 9), (1.05, 6))):
        for i in range(n):
            cyl(.27, .08, c, (x + (i % 3) * .012, 0, .1 + i * .088), parent=g, bevel=.016)
    egg(-1.6, 0, .43, .3, parent=g)
    egg(-1.0, .05, .4, .27, mat("clay", "#f1dcc0", rough=.42), parent=g)
    for i in range(4):
        cyl(.27, .08, c, (-.85 + (i % 2) * .02, -1.05, .045 + i * .088), bevel=.016)
    ball(.2, mat("gloss", MARI, rough=.12), (1.2, -1.0, .2))


@scene("butter")
def validate():
    g = group((.2, .45, 0), (0, 0, -14))
    p = mat("gloss", ULTRA, rough=.18)
    prism([(-1.0, 0), (1.0, 0), (.72, 1.5), (-.72, 1.5)], 1.15, p, (0, .55, 0), (90, 0, 0), .1, g)
    f = group((0, -.1, .76), (90, 0, 0), 1, g)
    cyl(.6, .06, mat("metal", STEEL), parent=f, n=120)
    cyl(.54, .08, mat("paper", "#fbf7ee"), parent=f, bevel=.004, n=120)
    for i in range(40):
        a = rad(-225 + i * 270 / 39)
        L = .1 if i % 5 == 0 else .05
        box(L, .016, .008, mat("matte", INK), ((.49 - L / 2) * math.cos(a), -(.49 - L / 2) * math.sin(a), .045), (0, 0, -math.degrees(a)), .001, f)
    box(.44, .03, .014, mat("gloss", "#c2512e"), (.13 * math.cos(rad(125)), .13 * math.sin(rad(125)), .055), (0, 0, 125), .005, f)
    cyl(.05, .04, mat("metal", INK), (0, 0, .06), parent=f)
    cyl(.3, .16, mat("metal", STEEL), (0, 0, 1.58), parent=g)
    lathe([(0, 0), (.9, 0), (1.12, .16), (1.14, .2), (1.08, .2), (.88, .05), (0, .05)], mat("brushed", ALU), (0, 0, 1.66), parent=g)
    egg(-.28, 0, 2.12, .32, parent=g, rot=(8, -10, 0))
    egg(.42, .08, 2.08, .29, mat("clay", "#f1dcc0", rough=.42), (-14, 16, 0), g)
    for i, (r, h) in enumerate(((.24, .5), (.19, .38), (.145, .28))):
        cyl(r, h, mat("metal", BRASS, rough=.2), (1.35 - i * .05 + i * .32, -.85 - i * .15, h / 2), bevel=.03)
        cyl(r * .42, .1, mat("metal", BRASS, rough=.2), (1.35 - i * .05 + i * .32, -.85 - i * .15, h + .06), bevel=.03)


@scene("blush")
def arena():
    """頒獎台上的三顆蛋：同一把尺、同一個台子；最高的那顆多一圈金環。"""
    g = group((.55, .5, 0), (0, 0, -13), 1.14)
    p, w = mat("gloss", ULTRA, rough=.2), mat("paper", "#fbf7ee")
    for x, h, r, c, k in ((0, 1.36, .4, None, 1), (-1.13, .94, .335, mat("clay", "#f1dcc0", rough=.42), 2), (1.13, .62, .31, mat("clay", "#d9b48c", rough=.42), 3)):
        box(1.08, 1.12, h, p, (x, 0, h / 2), bevel=.05, parent=g)
        cyl(.2, .03, w, (x, -.565, h - .32), (90, 0, 0), parent=g, bevel=.004)
        for i in range(k):
            box(.036, .012, .17, mat("matte", INK), (x + (i - (k - 1) / 2) * .072, -.586, h - .32), bevel=.003, parent=g)
        cyl(.17, .05, mat("metal", BRASS, rough=.2), (x, 0, h + .025), parent=g, bevel=.02)
        egg(x, 0, h + .05 + r * 1.24, r, c, (0, (0, -5, 7)[k - 1], 0), g)
    torus(.405, .035, mat("metal", BRASS, rough=.18), (0, 0, 1.36 + .05 + .4 * 1.24), parent=g)


@scene("mist")
def history():
    """一排高低不同的短棒，一根是一天；高的是藍、低的是銅。蛋站在最高的那一天。"""
    import math
    g = group((.42, .4, 0), (0, 0, -11), .86)
    box(4.9, 1.05, .2, mat("gloss", INK, rough=.25), (0, 0, .1), bevel=.05, parent=g)
    b, c = mat("gloss", ULTRA, rough=.22), mat("metal", BRASS, rough=.22)
    hs = [.5 + .42 * math.sin(i * .62) + .3 * math.sin(i * 1.71 + .8) for i in range(19)]
    top = max(range(19), key=lambda i: hs[i] - .02 * abs(i - 12))
    for i, h in enumerate(hs):
        x = -2.2 + i * .245
        H = .28 + max(.06, h) * 1.25
        cyl(.075, H, b if h > .42 else c, (x, 0, .2 + H / 2), parent=g, bevel=.03, n=40)
        ball(.105, b if h > .42 else c, (x, 0, .2 + H), parent=g, sub=4)
        if i == top:
            egg(x, 0, .2 + H + .07 + .36 * 1.24, .36, mat("clay", "#f1dcc0", rough=.42), (0, 5, 0), g)


@scene("blush")
def autopilot():
    """鐘、兩個咬在一起的齒輪，和一顆在旁邊休息的蛋：沒有人在，它也自己走。"""
    g = group((.35, .55, 0), (0, 0, -10), 1.0)
    w, k = mat("gloss", ULTRA, rough=.2), mat("metal", BRASS, rough=.2)
    cyl(1.12, .34, w, (-.75, .1, 1.3), (90, 0, 0), parent=g, bevel=.08)
    cyl(.95, .05, mat("paper", "#fbf7ee"), (-.75, -.09, 1.3), (90, 0, 0), parent=g, bevel=.01)
    import math
    for i in range(12):
        a = math.radians(30 * i)
        box(.045 if i % 3 else .07, .02, .13 if i % 3 else .2, mat("matte", INK), (-.75 + .78 * math.sin(a), -.125, 1.3 + .78 * math.cos(a)), (0, 30 * i, 0), bevel=.004, parent=g)
    for ln, wd, an in ((.44, .075, 312), (.66, .05, 60)):
        a = math.radians(an)
        box(wd, .025, ln, mat("matte", INK), (-.75 + ln / 2 * math.sin(a), -.15, 1.3 + ln / 2 * math.cos(a)), (0, an, 0), bevel=.01, parent=g)
    cyl(.07, .06, k, (-.75, -.16, 1.3), (90, 0, 0), parent=g, bevel=.015)
    for x in (-1.35, -.15):
        ball(.13, mat("rubber", INK), (x, .1, .13), parent=g, sub=4)
    gear(.62, 14, .2, k, loc=(1.0, .1, 1.72), rot=(90, 8, 0), parent=g)
    gear(.42, 10, .2, mat("gloss", MARI, rough=.25), loc=(1.62, .1, .93), rot=(90, 0, 0), parent=g)
    egg(1.0, -.75, .33 * .95, .33, mat("clay", "#f1dcc0", rough=.42), (0, 78, 20), g)


@scene("mist")
def health():
    k, m = mat("rubber", ULTRA), mat("chrome", "#dfe3ec")
    tube([(-.75, .75, 2.65), (-.95, .72, 2.2), (-.75, .7, 1.7), (-.3, .65, 1.4)], .045, m)
    tube([(.35, .75, 2.65), (.55, .72, 2.2), (.35, .7, 1.7), (-.1, .65, 1.4)], .045, m)
    for x in (-.72, .32):
        ball(.085, mat("rubber", INK), (x, .75, 2.7), (1, 1, 1.2))
    tube([(-.3, .65, 1.42), (-.22, .62, 1.2), (-.2, .6, .95)], .085, k)
    tube([(-.1, .65, 1.42), (-.18, .62, 1.2), (-.2, .6, .95)], .085, k)
    tube([(-.2, .6, 1.0), (-.2, .45, .35), (.0, .1, .1), (.8, -.1, .09), (1.7, .3, .09), (1.5, .95, .09), (.7, .85, .09), (.3, .1, .1), (.1, -.7, .1), (-.35, -1.05, .16)], .085, k)
    g = group((-.72, -1.15, .2), (-16, 0, 12))
    cyl(.42, .16, m, parent=g, bevel=.04)
    cyl(.35, .18, mat("plastic", WHITE), parent=g, bevel=.01)
    s = group((1.35, -.95, 0), (0, 0, -18))
    box(1.05, .8, .24, mat("plastic", INK), (0, 0, .13), bevel=.04, parent=s)
    for i in range(3):
        ball(.035, mat("emit", "#7fa2ff" if i else "#ffc93c", power=9), (-.32 + i * .15, -.41, .14), parent=s, sub=3)


@scene("blush")
def lab():
    gl = mat("glass", "#f6f9ff")
    def flask(x, y, s, c, lv):
        lathe([(0, .03), (.3, .03), (.62, .22), (.72, .55), (.6, .88), (.22, 1.08), (.2, 1.65), (.25, 1.7), (.22, 1.7), (.17, 1.64), (.19, 1.06), (.56, .85), (.67, .55), (.58, .25), (.28, .08), (0, .08)], gl, (x, y, 0))
        lathe([(0, .09), (.28, .09), (.57, .26), (.655, .55), (.62, lv), (0, lv)], mat("gloss", c, rough=.04), (x, y, 0))
        del s
    flask(.55, .65, 1, ULTRA, .66)
    lathe([(0, .03), (.52, .03), (.54, .08), (.17, .95), (.17, 1.35), (.21, 1.38), (.14, 1.38), (.14, .95), (.5, .1), (0, .07)], gl, (-.85, .35, 0))
    lathe([(0, .08), (.485, .11), (.33, .48), (0, .48)], mat("gloss", MARI, rough=.04), (-.85, .35, 0))
    lathe([(0, .02), (.2, .02), (.21, .06), (.21, 1.9), (.24, 1.93), (.18, 1.93), (.18, .08), (0, .06)], gl, (1.55, .35, 0))
    cyl(.175, .95, mat("gloss", "#e8795a", rough=.04), (1.55, .35, .56), bevel=.005)
    for i in range(9):
        box(.12, .012, .012, mat("matte", INK), (1.55, .14, .3 + i * .17), bevel=.001)
    lathe([(0, 0), (.42, .02), (.46, .1), (.43, .1), (.39, .05), (0, .04)], gl, (-.15, -1.05, 0))
    ball(.17, mat("gloss", ULTRA, rough=.05), (-.05, -1.05, .12), (1.3, 1.1, .5))
    r = random.Random(3)
    for i in range(9):
        ball(r.uniform(.05, .11), mat("gloss", r.choice((ULTRA, MARI, "#e8795a")), rough=.06), (.55 + r.uniform(-.35, .35), .65 + r.uniform(-.2, .2), 1.95 + i * .12))
    cyl(.035, 1.6, gl, (.95, -1.05, .05), (0, 90, 18))


@scene("clay")
def guide():
    p = mat("paper", "#f4ecd9")
    for i in range(7):                                                                  # 摺起來的地圖
        box(.62, 2.3, .015, p, (-1.75 + i * .595, -.2, .07), (0, 11 if i % 2 else -11, 0), .002)
    q = mat("matte", ULTRA)
    tube([(-1.7, -1.05, .15), (-1.2, -.7, .15), (-.7, -1.1, .15), (-.1, -.85, .15), (.6, -1.1, .15), (1.4, -.8, .15)], .022, q)
    for x, y in ((-1.7, -1.05), (1.4, -.8)):
        ball(.09, mat("gloss", MARI), (x, y, .2), sub=4)
    g = group((.45, .1, 1.02), (52, 0, -18), 1.12)
    b = mat("metal", BRASS, rough=.18)
    lathe([(0, -.16), (.95, -.16), (1.02, -.08), (1.02, .1), (.92, .14), (.9, .06), (0, .06)], b, parent=g, n=140)
    cyl(.895, .02, mat("paper", "#fbf7ee"), (0, 0, .07), parent=g, bevel=.002, n=140)
    for i in range(72):
        a, L = rad(i * 5), .13 if i % 18 == 0 else .08 if i % 6 == 0 else .04
        box(L, .012 if i % 18 else .028, .006, mat("matte", INK), ((.86 - L / 2) * math.cos(a), (.86 - L / 2) * math.sin(a), .083), (0, 0, i * 5), .001, g)
    for a, c in ((62, "#c2512e"), (242, INK)):
        prism([(0, -.085), (.68, 0), (0, .085)], .03, mat("gloss", c, rough=.2), (0, 0, .13), (0, 0, a), .006, g)
    cyl(.06, .06, b, (0, 0, .15), parent=g)
    cyl(.1, .16, b, (0, 1.12, 0), (90, 0, 0), parent=g)
    torus(.19, .035, b, (0, 1.36, 0), parent=g, n=48, k=12)
    box(1.1, .5, .16, mat("wood", "#8a5230"), (.45, .15, .1), (0, 0, -18), .03)


@scene("marigold")
def cover():
    """資料不足時的備用封面：主人與狗。"""
    m = group((-.7, .3, 0), (0, 0, -16), 1.08)
    man(m)
    d = group((1.05, .15, 0), (0, 0, -16), .98)
    dog(d)
    tube([(-.02, -.05, 1.24), (.5, -.25, .82), (1.1, -.2, .95), (1.72, -.05, 1.24)], .022, mat("rubber", WHITE))


# ------------------------------------------------------------------ 去背玩偶（疊在走勢圖上）
def sprite_man():
    man(group((0, 0, 0), (0, 0, -14), 1.0))


def sprite_dog():
    dog(group((0, 0, 0), (0, 0, -14), 1.0))


def sprite_run():
    dog(group((0, 0, 0), (0, 0, -14), 1.0), "run")


# ------------------------------------------------------------------ 六關（v3.51.0：因模型新增部位要過的六道關卡）
def dog_sit(p, col="#17191f", collar=MARI):
    """坐著等的狗：臀部著地、前腳直立、抬頭看柵欄。頭朝 +x。"""
    m = mat("clay", col, rough=.38)
    ball(.36, m, (-.42, 0, .4), (1.12, .95, 1.02), parent=p)
    lathe([(0, -.62), (.23, -.5), (.29, -.2), (.27, .12), (.23, .45), (0, .62)], m, (-.12, 0, .82), (0, 38, 0), parent=p)
    ball(.27, m, (.16, 0, 1.12), (1.0, .92, 1.12), parent=p)
    lathe([(.23, 0), (.165, .28), (.15, .5), (0, .58)], m, (.2, 0, 1.24), (0, 20, 0), parent=p)
    g = group((.42, 0, 1.78), (0, -14, 0), 1, p)
    ball(.23, m, (0, 0, 0), (1.12, .9, .95), parent=g)
    lathe([(0, 0), (.15, 0), (.095, .3), (.06, .38), (0, .4)], m, (.07, 0, -.05), (0, 98, 0), parent=g)
    ball(.05, mat("gloss", "#050608", rough=.1), (.48, 0, -.08), parent=g, sub=3)
    for s in (-1, 1):
        lathe([(0, 0), (.095, 0), (.075, .14), (0, .36)], m, (-.09, s * .13, .12), (s * -9, -6, 0), parent=g, n=40)
        ball(.032, mat("gloss", "#f6efe0"), (.19, s * .155, .06), parent=g, sub=3)
        lathe([(0, 0), (.08, .01), (.064, .12), (.078, .45), (.12, .95), (0, 1.06)], m, (.36, s * .14, .04), (0, -5, 0), parent=p, n=40)          # 前腳
        ball(.09, m, (.42, s * .14, .07), (1.35, .9, .7), parent=p, sub=4)
        ball(.23, m, (-.3, s * .25, .3), (1.3, .62, 1.0), parent=p, sub=4)                                                                         # 後腿收在身側
        tube([(-.34, s * .3, .14), (-.12, s * .31, .1), (.1, s * .3, .085)], .082, m, parent=p, radii=[1.1, 1.0, .95])
        ball(.088, m, (.13, s * .3, .08), (1.35, .95, .85), parent=p, sub=4)
    tube([(-.72, 0, .22), (-1.02, .04, .16), (-1.26, .02, .3), (-1.24, 0, .52)], .072, m, parent=p, radii=[1.2, 1.1, .9, .5])
    torus(.185, .035, mat("rubber", collar), (.3, 0, 1.52), (0, 20, 0), p, n=60, k=14)
    ball(.06, mat("metal", GOLD), (.48, 0, 1.42), parent=p, sub=4)


def gate(p, up: bool, lamp: str, ang: float = 0):
    """一道柵欄：柱子在路的遠側，桿子橫過路面。燈：黃＝過了，紫＝卡在這裡，白＝還沒輪到（不用紅綠，紅綠只給漲跌）。"""
    k, y = mat("clay", INK, rough=.42), mat("gloss", MARI, rough=.22)
    box(.62, .5, .14, k, (0, 0, .07), bevel=.05, parent=p)
    box(.4, .34, 1.02, mat("clay", WHITE, rough=.4), (0, 0, .62), bevel=.07, parent=p)
    box(.42, .36, .1, k, (0, 0, 1.17), bevel=.04, parent=p)
    ball(.12, mat("gloss", lamp, rough=.12), (0, 0, 1.31), (1, 1, .9), parent=p, sub=4)
    g = group((0, -.24, .98), (0, -80 if up else 0, 0), 1, p)
    cyl(.15, .12, mat("metal", STEEL), (0, 0, 0), (90, 0, 0), parent=g, bevel=.02, n=48)
    L, n = 2.55, 7
    for i in range(n):
        box(L / n + .004, .085, .19, (y if i % 2 == 0 else k), (.2 + L * (i + .5) / n, 0, 0), bevel=.012 if 0 < i < n - 1 else .03, parent=g)
    box(.34, .1, .26, k, (-.27, 0, 0), bevel=.04, parent=g)


def road(stop: int):
    """六道柵欄。stop＝第一道還沒開的（0–5）；6＝全開。桿子的開關、老先生和狗的位置，全由 kosto.capgate 的實際狀態決定，網頁只是挑對的那一張。"""
    th, st, W = 34, 2.0, 2.3                                                                                  # 路的方向、柵欄間距、路寬
    p = group((.35, -.55, 0), (0, 0, th))                                                                    # 區域座標：+x 沿路往前，−y 靠近鏡頭
    L0, L1 = -5.85, 7.75
    box(L1 - L0, W, .06, mat("paper", "#23262f"), ((L0 + L1) / 2, 0, .03), bevel=.02, parent=p)
    for s in (-1, 1):
        box(L1 - L0, .05, .012, mat("paper", "#ffffff"), ((L0 + L1) / 2, s * (W / 2 - .09), .064), bevel=0, parent=p)
    F = bpy.data.fonts.load(FONT)
    X = [(i - 2.5) * st for i in range(6)]
    for i, x in enumerate(X):
        up = i < stop
        gate(group((x + .55, W / 2 + .28, 0), (0, 0, -90), 1, p), up, MARI if up else "#a3246f" if i == stop else "#f2efe6")
        c = bpy.data.curves.new("n", "FONT")
        c.body, c.font, c.size, c.align_x, c.align_y, c.extrude = str(i + 1), F, .98, "CENTER", "CENTER", .004
        o = bpy.data.objects.new("n", c)
        bpy.context.collection.objects.link(o)
        o.parent, o.location, o.rotation_euler = p, (x - .28, -.56, .068), (0, 0, 0)
        o.data.materials.append(mat("paper", "#ffffff" if i >= stop else MARI))
    for x, y in ((6.85, 0),):                                                                                  # 路的盡頭：一顆金蛋
        cyl(.52, .3, mat("clay", WHITE), (x, y, .2), parent=p, bevel=.05)
        egg(x, y, .86, .42, mat("metal", GOLD, rough=.2), (0, 0, 0), p)
    x = (X[stop] if stop < 6 else X[5] + 1.5)
    k, dx, mx, y = .92, (-.95 if stop < 6 else -1.15), (-2.7 if 0 < stop < 6 else -2.2 if stop == 0 else -2.9), .28
    (dog_sit if stop < 6 else dog)(group((x + dx, y, .06), (0, 0, 0), k, p))
    man(group((x + mx, y + .1, .06 if stop else 0), (0, 0, 0), k, p))                                         # 第一道就沒過：老先生還站在路外面
    a, b = Vector((x + mx + .62 * k, y + .1 - .12 * k, .06 + 1.15 * k)), Vector((x + dx + (.2 if stop < 6 else .62) * k, y, .06 + (1.46 if stop < 6 else 1.3) * k))
    tube([tuple(a), tuple((a * .6 + b * .4) + Vector((0, 0, -.3))), tuple((a * .25 + b * .75) + Vector((0, 0, -.2))), tuple(b)], .034, mat("rubber", MARI), parent=p)


FONT = "/usr/share/fonts/truetype/google-fonts/ofl/archivoblack/ArchivoBlack-Regular.ttf"                      # 路面號碼；SIL OFL 字型
for _k in range(7):
    S[f"gate{_k}"] = ("sky", (lambda k=_k: road(k)), dict(cam=(0, -19.5, 11.2), look=(0, .2, .55), lens=50.5, shift=-.088, back=9))


# ------------------------------------------------------------------ 天氣（開盤報封面）
def _cloudy(c, z=1.35):
    w = mat("clay", c, rough=.62)
    for x, y, h, r in ((0, .1, .55, .66), (-.78, .1, .25, .5), (.8, .1, .28, .54), (.34, -.2, .2, .52), (-.34, -.22, .16, .5), (1.3, .12, .06, .33), (-1.26, .12, .04, .31), (0, -.05, .05, .5)):
        ball(r, w, (x, y, z + h - .3))


def sprite_cloud():
    _cloudy("#ffffff")


def sprite_dark():
    _cloudy("#5b6fd6")


def sprite_sun():
    m = mat("gloss", MARI, rough=.16)
    ball(.72, m, (0, 0, 1.32))
    for i in range(12):
        a = rad(i * 30 + 15)
        L = .42 if i % 2 else .28
        tube([(.94 * math.cos(a), 0, 1.32 + .94 * math.sin(a)), ((.94 + L) * math.cos(a), 0, 1.32 + (.94 + L) * math.sin(a))], .085, m, poly=True)
        ball(.085, m, ((.94 + L) * math.cos(a), 0, 1.32 + (.94 + L) * math.sin(a)), sub=4)
        ball(.085, m, (.94 * math.cos(a), 0, 1.32 + .94 * math.sin(a)), sub=4)


def sprite_moon():
    m = mat("gloss", "#ffe08a", rough=.2)
    P = [(math.cos(rad(a)), math.sin(rad(a))) for a in range(50, 311, 6)]
    Q = [(.42 + .82 * math.cos(rad(a)), .82 * math.sin(rad(a))) for a in range(274, 85, -6)]
    prism(P + Q, .42, m, (0, 0, 1.32), (90, -18, 0), .06)


def sprite_drop():
    lathe([(0, 0), (.3, .06), (.5, .3), (.5, .58), (.34, 1.05), (.13, 1.6), (0, 2.0)], mat("gloss", "#8ea3ff", rough=.05), (0, 0, .3), n=96, sub=1)


def sprite_bolt():
    prism([(.26, 1.25), (-.62, -.1), (-.06, -.1), (-.3, -1.25), (.62, .2), (.08, .2)], .34, mat("gloss", MARI, rough=.14), (0, 0, 1.4), (90, 0, -14), .07)


def sprite_bow():
    for i, c in enumerate(("#e2543a", MARI, "#7fc3a2", "#8ea3ff", ULTRA)):
        tube([((1.5 - i * .2) * math.cos(rad(a)), 0, .25 + (1.5 - i * .2) * math.sin(rad(a))) for a in range(0, 181, 10)], .1, mat("clay", c, rough=.4), poly=True, res=12)
    w = mat("clay", "#ffffff", rough=.62)
    for s in (-1, 1):
        for x, z, r in ((0, .22, .34), (-.32, .14, .25), (.33, .14, .26)):
            ball(r, w, (s * 1.1 + x, -.22, z + .06))
