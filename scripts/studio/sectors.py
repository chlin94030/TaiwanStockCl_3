"""族群靜物：每個族群一組實物。座標：x 向右、y 向裡、z 向上；主體留在 x −2～2、z 0～3。"""
from kit import *  # noqa: F401,F403
from kit import _done, _mesh

INK, MARI, ULTRA, WHITE, CREAM, BLUSH, CLAY, SKY = "#1c1f27", "#f4b51e", "#2b45d4", "#f4f2ec", "#efe6d3", "#efbfb4", "#c9703f", "#aebff2"
STEEL, GOLD, COPPER, ALU, BRASS = "#c9ced8", "#e2b04a", "#c9764a", "#dfe2e8", "#c99a3d"
S = {}


def scene(bg, **k):
    def deco(f):
        S[f.__name__] = (bg, f, k)
        return f
    return deco


def chip(p, x, y, z, w=1.0, rot=0, lid=True, pins=True, body=INK):
    g = group((x, y, z), (0, 0, rot), 1, p)
    box(w, w, .11, mat("plastic", body), (0, 0, .1), bevel=.018, parent=g)
    if lid:
        box(w * .58, w * .58, .05, mat("brushed", ALU), (0, 0, .175), bevel=.015, parent=g)
    if pins:
        n = 9
        for i in range(n):
            for s in (-1, 1):
                q = (i - (n - 1) / 2) * w * .1
                box(.045 * w, .13 * w, .025, mat("metal", GOLD), (q, s * w * .55, .055), bevel=.004, parent=g)
                box(.13 * w, .045 * w, .025, mat("metal", GOLD), (s * w * .55, q, .055), bevel=.004, parent=g)
    return g


@scene("ultra")
def semi():
    card((-4.0, -6.9, 3.9), (.15, .75, 1.52), 46, 4.2)
    cyl(1.42, .04, mat("wafer"), (.15, .75, 1.52), (76, 0, -14), bevel=.008, n=200)
    box(1.3, .5, .2, mat("wood", "#dba36c"), (.13, .52, .1), (0, 0, -14), .04)
    chip(None, -1.1, -.95, 0, 1.15, 22)
    chip(None, -1.16, -.95, .24, .95, -12)
    chip(None, .75, -1.15, 0, .8, 38, lid=False)
    for i, (x, y) in enumerate(((1.65, -.55), (1.95, -.95), (1.5, -1.15))):
        ball(.13, mat("metal", GOLD), (x, y, .13))


@scene("butter")
def server():
    g = group((.35, .35, 0), (0, 0, 24))
    f = mat("plastic", "#23262f", rough=.45)
    for x in (-.92, .92):
        for y in (-.75, .75):
            box(.09, .09, 2.95, f, (x, y, 1.5), bevel=.015, parent=g)
    for z in (.06, 2.95):
        box(1.95, 1.62, .09, f, (0, 0, z), bevel=.02, parent=g)
    for i in range(8):
        z, out = .3 + i * .325, (.62 if i == 4 else 0)
        box(1.7, 1.45, .25, mat("brushed", "#aeb4c0") if i % 3 else mat("plastic", ULTRA, rough=.4), (0, -out, z), bevel=.02, parent=g)
        for j in range(11):
            box(.075, .02, .13, mat("plastic", "#15171d"), (-.62 + j * .1, -.735 - out, z), bevel=.006, parent=g)
        for j in range(3):
            ball(.026, mat("emit", "#ffc93c" if j else "#7fa2ff", power=9), (.58 + j * .1, -.735 - out, z + .02), parent=g, sub=3)
    for k in range(5):
        x = -.55 + k * .22
        tube([(x, -.8, 2.55 - k * .1), (x - .15, -1.25, 2.1), (x - .5 + k * .1, -1.2, 1.1), (-1.15 - k * .06, -1.05, .5), (-1.5 - k * .12, -1.25 - k * .1, .06), (-2.1, -1.5 - k * .12, .05)], .035, mat("rubber", [MARI, ULTRA, WHITE, CLAY, MARI][k]), parent=g)
    chip(None, -1.55, -.35, 0, .72, 12)


@scene("blush")
def pcb():
    def board(p, col, seed, w=2.6, d=1.75):
        r = random.Random(seed)
        box(w, d, .07, mat("plastic", col, rough=.38), (0, 0, 0), bevel=.012, parent=p)
        gold = mat("metal", GOLD)
        for i in range(17):                                              # 走線
            x, y = r.uniform(-w / 2 + .1, w / 2 - .6), r.uniform(-d / 2 + .08, d / 2 - .08)
            a = r.uniform(.25, .7)
            tube([(x, y, .037), (x + a, y, .037), (x + a + .12, y + r.choice((-.12, .12)), .037), (min(x + a + .5, w / 2 - .05), y + r.choice((-.12, .12)), .037)], .011, gold, parent=p, poly=True, res=2)
        for i in range(24):
            box(.055, .16, .078, gold, (-w / 2 + .3 + i * .083, -d / 2 + .09, 0), bevel=.003, parent=p)
        chip(p, -.45, .15, .0, .72, 0)
        chip(p, .62, .32, .0, .42, 0, lid=False)
        for x, y, h in ((.35, -.35, .34), (.62, -.35, .34), (.89, -.35, .34), (1.05, .2, .26)):
            cyl(.105, h, mat("metal", STEEL), (x, y, h / 2 + .03), bevel=.02, parent=p)
            cyl(.107, h * .5, mat("plastic", INK), (x, y, h * .3 + .03), bevel=.01, parent=p)
        torus(.15, .062, mat("metal", COPPER), (-1.05, .5, .11), parent=p, n=48, k=16)
        for i in range(15):
            box(.09, .045, .045, mat("plastic", r.choice((CREAM, "#8a6b52", INK))), (r.uniform(-1.15, 1.15), r.uniform(-.55, .72), .058), (0, 0, r.choice((0, 90))), .006, p)
    board(group((.25, .75, .98), (68, 0, -16)), "#1f3fbf", 3)
    box(1.7, .42, .16, mat("wood", "#dba36c"), (.33, 1.02, .08), (0, 0, -16), .03)
    board(group((-.35, -.85, .06), (0, 0, 20), .82), "#1b1f2a", 8)
    for i, (x, y) in enumerate(((1.55, -.7), (1.85, -.35), (1.75, -1.1))):
        cyl(.13, .42, mat("metal", STEEL), (x, y, .21), bevel=.02)
        cyl(.133, .24, mat("plastic", [ULTRA, INK, MARI][i]), (x, y, .15), bevel=.01)


@scene("lilac")
def network():
    g = group((.2, .45, 0), (0, 0, -14))
    for i, c in enumerate((INK, "#e9e6df")):
        z = .28 + i * .5
        box(2.9, 1.5, .42, mat("plastic", c, rough=.4), (0, 0, z), bevel=.035, parent=g)
        for j in range(12):
            for k in (0, 1):
                box(.15, .05, .11, mat("plastic", "#0f1116"), (-1.18 + j * .19, -.745, z + .08 - k * .16), bevel=.01, parent=g)
        ball(.03, mat("emit", "#7fa2ff", power=10), (1.26, -.755, z + .08), parent=g, sub=3)
    cols = (MARI, ULTRA, "#e8795a", WHITE, MARI, ULTRA)
    for k in range(6):
        x = -1.09 + k * .38
        box(.11, .3, .09, mat("plastic", cols[k]), (x, -.86, .86), bevel=.015, parent=g)
        tube([(x, -1.0, .86), (x, -1.45, .95), (x + .2, -1.8, .5), (x * .6 + .2, -1.75 - k * .07, .06), (x * .5 - .5, -2.0 - k * .05, .05), (-1.5 - k * .1, -1.6 - k * .09, .05)], .032, mat("rubber", cols[k]), parent=g)
    for x in (-1.15, 1.15):
        cyl(.045, 1.75, mat("plastic", INK), (x, .5, 1.85), (0, -9 if x < 0 else 9, 0), bevel=.02, parent=g)
    lathe([(0, 0), (.34, .05), (.62, .2), (.78, .42), (.76, .43), (.6, .24), (.33, .1), (0, .06)], mat("plastic", WHITE), (.1, .35, 1.32), (52, 0, -20))
    cyl(.05, .5, mat("metal", STEEL), (.1, .5, 1.15))


@scene("sky")
def lens():
    for i, (x, y, r, c) in enumerate(((-1.15, -.2, .78, BRASS), (.15, .35, 1.08, "#2b2f3a"), (1.45, -.05, .66, BRASS))):
        g = group((x, y, r + .12), (86, 0, -24 + i * 9))
        torus(r, .085, mat("metal", c), parent=g)
        lathe([(0, -.16), (r * .5, -.125), (r * .97, 0), (r * .5, .125), (0, .16)], mat("glass", ["#dfe8ff", "#ffe3a8", "#ffffff"][i]), parent=g)
        cyl(.05, .3, mat("metal", c), (x, y, .08))
        cyl(.3, .06, mat("metal", c), (x, y, .03))
    prism([(-.5, -.3), (.5, -.3), (0, .56)], .95, mat("glass", "#ffffff"), (-.35, -1.25, .3), (90, 0, 28), .01)
    ball(.17, mat("emit", MARI, power=5), (.75, -1.15, .17))


def _screen():
    """螢幕畫面：一片會發光的漸層（不放任何文字或介面）。"""
    m = bpy.data.materials.new("screen")
    m.use_nodes = True
    N, L = m.node_tree.nodes, m.node_tree.links
    b = next(n for n in N if n.type == "BSDF_PRINCIPLED")
    c, d, w = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeMapping"), N.new("ShaderNodeTexNoise")
    r = N.new("ShaderNodeValToRGB")
    w.inputs["Scale"].default_value, w.inputs["Detail"].default_value, w.inputs["Distortion"].default_value = .3, 0, .9
    e = r.color_ramp.elements
    e[0].position, e[0].color = .3, C("#2743d3")
    e[1].position, e[1].color = .74, C("#ffd21f")
    for p, h in ((.42, "#7d6cf0"), (.52, "#ff8fa0"), (.62, "#ff7a3c")):
        e.new(p).color = C(h)
    L.new(c.outputs["Object"], d.inputs["Vector"])
    L.new(d.outputs[0], w.inputs["Vector"])
    L.new(w.outputs[0], r.inputs[0])
    L.new(r.outputs[0], b.inputs["Emission Color"])
    b.inputs["Emission Strength"].default_value, b.inputs["Roughness"].default_value = .95, .08
    b.inputs["Base Color"].default_value = (0, 0, 0, 1)
    return m


@scene("mist")
def panel():
    g = group((.35, .75, 1.32), (-7, 0, -13))
    box(3.05, .09, 1.95, mat("gloss", "#101218", rough=.14), (0, 0, 0), bevel=.035, parent=g)
    o = box(2.93, .012, 1.83, mat("emit", "#ffffff"), (0, -.049, 0), bevel=.004, parent=g)
    o.data.materials.clear()
    o.data.materials.append(_screen())
    box(1.5, .7, .07, mat("brushed", STEEL), (.42, .95, .035), (0, 0, -13), .03)
    cyl(.07, .5, mat("brushed", STEEL), (.4, .92, .25), (-7, 0, 0))
    for i, (c, x) in enumerate((("#ff5a3c", -1.55), ("#ffb300", -1.2), ("#2f55ff", -.85))):                 # 三片彩色濾光片
        box(.92, .04, 1.0, mat("gloss", c, alpha=.5, rough=.05), (x, -.62 - i * .2, .52), (0, 0, 28), .012)
    q = group((1.2, -.95, .04), (0, 0, -16))
    box(1.15, .8, .05, mat("gloss", "#14161d", rough=.2), bevel=.02, parent=q)
    for i in range(6):
        for k in range(2):
            box(.12, .3, .05, mat("emit", ("#ff5a3c", "#48c07a", "#3f66ff")[i % 3], power=1.5), (-.42 + i * .168, k * .36 - .18, .035), bevel=.015, parent=q)


@scene("sand")
def passive():
    def res(loc, rot, s, bands, body="#d9b48a"):
        g = group(loc, rot, s)
        lathe([(0, -.62), (.2, -.6), (.27, -.5), (.27, -.38), (.215, -.28), (.215, .28), (.27, .38), (.27, .5), (.2, .6), (0, .62)], mat("gloss", body, rough=.25), parent=g, sub=1)
        for z, c in zip((-.43, -.15, .02, .19, .43), bands):
            r = .283 if abs(z) > .3 else .228
            cyl(r, .075, mat("gloss", c, rough=.25), (0, 0, z), bevel=.004, parent=g)
        tube([(0, 0, -.6), (0, 0, -1.25)], .03, mat("metal", STEEL), parent=g)
        tube([(0, 0, .6), (0, 0, 1.25)], .03, mat("metal", STEEL), parent=g)
    res((.35, .55, 1.5), (18, 24, 0), 1.55, (INK, "#c2512e", MARI, ULTRA, GOLD))
    res((-1.35, -.85, .22), (90, 0, 62), .8, (ULTRA, INK, WHITE, "#c2512e", GOLD), "#a9c0dd")
    for x, y, h, c in ((1.6, -.2, 1.05, ULTRA), (1.95, -.75, .7, INK), (1.25, -.85, .55, CLAY)):
        cyl(.26, h, mat("gloss", c, rough=.2), (x, y, h / 2), bevel=.04)
        cyl(.235, .02, mat("brushed", ALU), (x, y, h + .003), bevel=.004)
        box(.02, .4, .012, mat("metal", "#8c919b"), (x, y, h + .012), bevel=.001)
        box(.4, .02, .012, mat("metal", "#8c919b"), (x, y, h + .012), bevel=.001)
    scatter(lambda i, x, y, r: box(.2, .11, .1, mat("plastic", r.choice((CREAM, "#7d5f48", "#cdb79a"))), (x, y, .055), (0, 0, r.uniform(0, 180)), .015), 22, 4, ((-1.4, 1.1), (-1.75, -1.0)), .24)


@scene("clay")
def electronics():
    g = group((.55, .55, 0), (0, 0, -12))
    box(1.9, .32, 1.9, mat("gloss", WHITE, rough=.3), (0, 0, .98), bevel=.12, parent=g)
    cyl(.62, .06, mat("plastic", "#e3dfd5"), (0, -.17, 1.0), (90, 0, 0), parent=g)
    for x in (-.24, .24):
        box(.11, .06, .34, mat("plastic", INK), (x, -.2, 1.04), bevel=.02, parent=g)
    cyl(.1, .06, mat("plastic", INK), (0, -.2, .68), (90, 0, 0), parent=g)
    p = group((-1.05, -.95, .42), (0, 0, 30))
    cyl(.4, .5, mat("rubber", INK), rot=(0, 90, 0), bevel=.08, parent=p)
    for y in (-.17, .17):
        box(.45, .05, .15, mat("metal", GOLD), (.45, y, .03), bevel=.015, parent=p)
    tube([(-.25, 0, 0), (-.8, 0, .02), (-1.1, .3, -.3), (-1.0, 1.0, -.36), (-.2, 1.5, -.36), (.8, 1.3, -.36), (1.6, 1.7, -.36)], .085, mat("rubber", INK), parent=p)
    s = group((1.35, -1.0, .0), (0, 0, 18))
    box(.95, .6, .22, mat("gloss", ULTRA, rough=.25), (0, 0, .11), bevel=.05, parent=s)
    box(.5, .34, .2, mat("gloss", MARI, rough=.2), (0, 0, .26), (0, 11, 0), .05, s)


@scene("mist")
def thermal():
    g = group((.15, .5, 0), (0, 0, 20))
    box(2.0, 1.35, .16, mat("metal", COPPER), (0, 0, .1), bevel=.03, parent=g)
    for i in range(24):
        box(.035, 1.3, 1.7, mat("brushed", ALU, dir=(1, 40, 6)), (-.95 + i * .0826, 0, 1.15), bevel=.004, parent=g)
    for y in (-.42, 0, .42):
        tube([(-1.35, y, .16), (-1.5, y, .7), (-1.42, y, 1.35), (0, y, 1.45), (1.42, y, 1.35), (1.5, y, .7), (1.35, y, .16)], .075, mat("metal", COPPER), parent=g)
    f = group((-.95, -1.25, .82), (78, 0, 12))
    prism(circle(.98, 4, a0=math.pi / 4) and [(-.8, -.8), (.8, -.8), (.8, .8), (-.8, .8)], .28, mat("plastic", INK), parent=f, holes=[circle(.72)], bevel=.03)
    cyl(.24, .26, mat("plastic", MARI), parent=f, bevel=.03)
    for i in range(9):
        a = i * 40
        box(.5, .25, .02, mat("plastic", MARI), (.46 * math.cos(rad(a)), .46 * math.sin(rad(a)), 0), (0, 32, a), .008, f)


@scene("blush")
def machinery():
    b, k, u = mat("brushed", BRASS), mat("brushed", STEEL), mat("metal", "#3a3f4c")
    gear(1.15, 20, .3, k, .4, (.35, .75, 1.25), (82, 0, -10), .17)
    gear(.7, 12, .3, b, .24, (-1.12, .35, .78), (82, 0, -10), .16)
    gear(.85, 15, .26, u, .3, (1.2, -.85, .15), (0, 0, 8), .16)
    gear(.5, 10, .22, b, .17, (1.25, -.85, .4), (0, 0, 20), .13)
    torus(.52, .13, k, (-.55, -1.15, .14))
    torus(.24, .08, k, (-.55, -1.15, .14))
    for i in range(9):
        a = rad(i * 40)
        ball(.105, mat("chrome", "#e8ebf0"), (-.55 + .37 * math.cos(a), -1.15 + .37 * math.sin(a), .15), sub=4)
    for x, y, r in ((.4, -1.25, 0), (-1.75, -.75, 30)):
        cyl(.17, .14, k, (x, y, .07), (0, 0, r), n=6, bevel=.02)
        cyl(.09, .55, k, (x, y, .4), bevel=.01)


@scene("teal")
def cable():
    def reel(x, y, r, w, rot, c):
        g = group((x, y, r + .02), (90, 0, rot))
        for z in (-w / 2, w / 2):
            cyl(r, .1, mat("wood", "#d9a56c", dir=(1, .15, 1)), (0, 0, z), bevel=.015, parent=g)
            cyl(.14, .13, mat("metal", "#3a3f4c"), (0, 0, z), bevel=.01, parent=g)
        n = int(w / .095)
        for j in range(3):
            for i in range(n - 1):
                torus(r * .52 + j * .085, .046, mat("metal" if c == COPPER else "rubber", c), (0, 0, -w / 2 + .11 + i * .093), parent=g, n=72, k=10)
    reel(.35, .55, 1.3, 1.15, 28, COPPER)
    reel(-1.25, -.75, .72, .75, -22, MARI)
    tube([(1.3, .0, .2), (1.6, -.9, .06), (.9, -1.5, .06), (.1, -1.35, .06), (-.1, -1.0, .06), (.4, -.85, .07), (.9, -1.15, .06), (1.9, -1.35, .06)], .06, mat("metal", COPPER))
    g = group((1.65, -.35, .16), (0, 74, 30))
    for i in range(7):
        a = rad(i * 60)
        cyl(.075 if i else .075, 1.0, mat("metal", COPPER), ((.15 * math.cos(a), .15 * math.sin(a), 0) if i < 6 else (0, 0, 0)), parent=g, bevel=.005, n=20)
    cyl(.27, .62, mat("rubber", INK), (0, 0, -.3), parent=g)


@scene("lilac")
def memory():
    g = group((.1, .2, 0), (0, 0, 30))
    box(1.95, 2.6, .12, mat("plastic", INK), (0, 0, .06), bevel=.02, parent=g)
    for i, c in enumerate((ULTRA, INK, MARI, INK, WHITE, ULTRA)):
        y = -1.05 + i * .42
        box(1.95, .07, 1.5, mat("plastic", c, rough=.35), (0, y, .93), bevel=.012, parent=g)
        for j in range(4):
            box(.34, .05, .5, mat("plastic", "#0f1116" if c != INK else "#2c303b"), (-.7 + j * .465, y - .055, 1.12), bevel=.012, parent=g)
        for j in range(20):
            box(.05, .078, .14, mat("metal", GOLD), (-.88 + j * .092, y, .26), bevel=.003, parent=g)
    chip(None, 1.55, -1.25, 0, .8, 18, lid=False)


@scene("marigold")
def auto():
    def tire(p, x, y, z, s=1.0):
        g = group((x, y, z), (90, 0, 0), s, p)
        torus(.36, .15, mat("rubber", "#1a1c22"), parent=g, scale=(1, 1, 1.15))
        cyl(.28, .2, mat("brushed", ALU), parent=g, bevel=.03)
        cyl(.1, .26, mat("metal", "#3a3f4c"), parent=g, bevel=.02)
        for i in range(5):
            a = rad(i * 72)
            cyl(.055, .24, mat("plastic", INK), (.18 * math.cos(a), .18 * math.sin(a), 0), parent=g, bevel=.005, n=20)
    g = group((.0, .2, 0), (0, 0, -27), 1.1)
    p, k = mat("gloss", ULTRA, rough=.12), mat("gloss", "#11141c", rough=.04)
    arc = lambda cx, r0: [(cx + r0 * math.cos(rad(a)), .36 + r0 * math.sin(rad(a))) for a in range(180, -1, -15)]     # noqa: E731
    side = [(-1.55, .36), *arc(-.93, .37), *arc(.95, .37), (1.6, .36), (1.66, .62), (1.55, .86), (1.02, .96), (.52, 1.42), (.3, 1.5), (-.62, 1.5), (-.9, 1.42), (-1.36, .98), (-1.6, .9), (-1.66, .6)]
    prism(side, 1.32, p, (0, 0, 0), (90, 0, 0), .07, g)
    for sg in (-1, 1):
        for w in ([(-1.16, 1.0), (-.82, 1.38), (-.18, 1.38), (-.18, 1.0)], [(-.06, 1.0), (-.06, 1.38), (.3, 1.38), (.74, 1.0)]):
            prism(w, .05, k, (0, sg * .655, 0), (90, 0, 0), .012, g)
        box(.16, .03, .035, mat("metal", STEEL), (-.32, sg * .69, .86), bevel=.01, parent=g)
        cyl(.13, .05, mat("emit", "#fff2cf", power=1.6), (1.62, sg * .42, .72), (0, 90, 0), parent=g)
        box(.05, .24, .12, mat("gloss", "#c2512e"), (-1.645, sg * .44, .74), bevel=.02, parent=g)
    for q, a in (((.79, 0, 1.21), 47), ((-1.13, 0, 1.22), -47)):
        box(.03, 1.08, .56, k, q, (0, a - 90 if a > 0 else a + 90, 0), .01, g)
    box(.08, 1.2, .1, mat("metal", STEEL), (1.68, 0, .44), bevel=.03, parent=g)
    for x in (-.93, .95):
        for y in (-.58, .58):
            tire(g, x, y, .36, .7)
    for x, y, k2 in ((1.72, -.75, 1.0),):                                # 交通錐
        c = group((x, y, 0), (0, 0, 14), k2)
        box(.52, .52, .06, mat("rubber", INK), (0, 0, .03), bevel=.02, parent=c)
        lathe([(0, .06), (.2, .06), (.055, .8), (.03, .82), (0, .82)], mat("plastic", "#ee6a2c"), parent=c)
        lathe([(.153, .32), (.108, .54), (.1, .54), (.14, .32)], mat("plastic", WHITE), parent=c)


@scene("blush")
def robot():
    w, o, k = mat("gloss", WHITE, rough=.25), mat("gloss", MARI, rough=.2), mat("plastic", INK)
    g = group((.6, .35, 0))
    cyl(.75, .22, k, (0, 0, .11), parent=g, bevel=.04)
    cyl(.52, .5, w, (0, 0, .45), parent=g, bevel=.08)
    def link(a, b, r, m):
        d = Vector(b) - Vector(a)
        o_ = cyl(r, d.length, m, tuple((Vector(a) + Vector(b)) / 2), parent=g, bevel=.05)
        o_.rotation_euler = d.to_track_quat("Z", "Y").to_euler()
    J = [(0, 0, .85), (.55, .1, 2.15), (-.95, -.25, 2.5), (-1.45, -.35, 1.75)]
    for a, b, r in zip(J, J[1:], (.26, .2, .14)):
        link(a, b, r, w)
    for q, r in zip(J, (.4, .36, .28, .17)):
        cyl(r, r * 1.75, o, q, (90, 0, 12), parent=g, bevel=.06)
        cyl(r * .5, r * 1.85, k, q, (90, 0, 12), parent=g, bevel=.03)
    for s in (-1, 1):
        box(.07, .16, .42, k, (-1.5 + s * .24, -.36, 1.38), (0, s * 10, 0), .02, g)
    box(.62, .2, .1, k, (-1.5, -.36, 1.6), bevel=.03, parent=g)
    ball(.23, mat("gloss", "#f7f1e4", rough=.3), (-.9, -.01, 1.24), (1, 1, 1.3))
    for i, c in enumerate((ULTRA, INK, MARI)):
        box(.52, .52, .52, mat("plastic", c), (-1.45 + i * .62, -1.25 + (i % 2) * .12, .26), (0, 0, 12 * i - 8), .04)


@scene("sky")
def shipping():
    cyl(2.75, .1, mat("gloss", "#2242c4", rough=.08), (-.1, .2, -.02), bevel=.03, n=160)
    g = group((-.12, .1, .1), (0, 0, -20), .93)
    P = [(-1.95, -.5), (1.35, -.5), (2.15, 0), (1.35, .5), (-1.95, .5)]
    prism(P, .5, mat("gloss", INK, rough=.25), (0, 0, .3), bevel=.03, parent=g)
    prism([(x * 1.0, y * 1.01) for x, y in P], .1, mat("gloss", "#c2512e", rough=.3), (0, 0, .08), bevel=.03, parent=g)
    cols = (MARI, ULTRA, CLAY, WHITE, "#7e8fd9", MARI, CREAM, CLAY)
    r = random.Random(5)
    for i in range(5):
        for j in range(2):
            for k in range(2 + ((i + j) % 3 != 0) + (i in (1, 2))):
                c = r.choice(cols)
                q = group((-1.0 + i * .5, -.24 + j * .48, .73 + k * .37), (0, 0, 0), 1, g)
                box(.46, .44, .34, mat("plastic", c, rough=.45), bevel=.012, parent=q)
                for t in range(6):
                    box(.03, .455, .27, mat("plastic", c, rough=.5), (-.18 + t * .072, 0, 0), bevel=.004, parent=q)
    box(.42, .88, 1.15, mat("gloss", WHITE, rough=.3), (-1.62, 0, 1.12), bevel=.04, parent=g)
    box(.3, .92, .16, mat("gloss", "#11141c", rough=.05), (-1.5, 0, 1.5), bevel=.02, parent=g)
    cyl(.12, .5, mat("gloss", MARI), (-1.72, 0, 1.9), parent=g)


@scene("mist")
def steel():
    k = mat("brushed", STEEL)
    for x, y, r, w, a in ((.5, .65, 1.05, 1.0, 26), (-1.1, .25, .72, .8, 14)):
        g = group((x, y, r), (90, 0, a))
        lathe([(r * .45, -w / 2), (r, -w / 2), (r, w / 2), (r * .45, w / 2), (r * .45, -w / 2)], k, parent=g)
        for i in range(9):
            torus(r * (.5 + i * .055), .006, mat("metal", "#7d838f"), (0, 0, w / 2), parent=g, n=64, k=6)
    def beam(loc, rot, L):
        prism([(-.26, -.3), (.26, -.3), (.26, -.21), (.045, -.21), (.045, .21), (.26, .21), (.26, .3), (-.26, .3), (-.26, .21), (-.045, .21), (-.045, -.21), (-.26, -.21)], L, mat("metal", "#5b6170", rough=.45), loc, rot, .008)
    beam((-.1, -1.05, .28), (90, 0, 78), 2.4)
    beam((1.35, -.75, .28), (90, 0, 40), 1.3)
    for i in range(7):
        a = rad(i * 60)
        cyl(.07, 1.7, k, (-1.6 + (.145 * math.cos(a) if i < 6 else 0), -1.45, .22 + (.145 * math.sin(a) if i < 6 else 0)), (0, 90, -8), bevel=.004, n=24)


@scene("cobalt", fill=.6)
def coins():
    m = mat("concrete", "#ece6da", dark="#d8cfbe")
    box(1.35, 1.35, .2, m, (.75, .65, .1), bevel=.03)
    box(1.1, 1.1, .14, m, (.75, .65, .27), bevel=.03)
    n = 20
    P = [((.42 + (.0 if i % 2 else .045)) * math.cos(math.pi * i / n), (.42 + (.0 if i % 2 else .045)) * math.sin(math.pi * i / n)) for i in range(2 * n)]
    prism(P, 1.9, m, (.75, .65, 1.3), bevel=.008)
    lathe([(0, 0), (.47, 0), (.52, .05), (.47, .1), (.62, .24), (0, .24)], m, (.75, .65, 2.24))
    box(1.25, 1.25, .18, m, (.75, .65, 2.57), bevel=.03)
    g = mat("metal", "#e8b13c", rough=.22)
    for x, y, h, s in ((-.55, -.35, 9, 1), (-1.25, -.75, 6, 2), (-.35, -1.25, 4, 3), (1.35, -.95, 5, 4), (-1.35, .15, 12, 5)):
        r = random.Random(s)
        for i in range(h):
            q = (x + r.uniform(-.03, .03), y + r.uniform(-.03, .03), .055 + i * .105)
            cyl(.36, .092, g, q, bevel=.018)
            torus(.29, .012, g, (q[0], q[1], q[2] + .046), n=64, k=8)
    cyl(.36, .092, g, (.72, -1.3, .36), (78, 0, 24), bevel=.018)


@scene("blush")
def biotech():
    gl = mat("glass", "#f4f8ff")
    lathe([(0, .03), (.78, .03), (.8, .1), (.24, 1.35), (.24, 1.85), (.3, 1.9), (.27, 1.9), (.2, 1.85), (.2, 1.36), (.74, .12), (.72, .08), (0, .08)], gl, (.65, .35, 0))
    lathe([(0, .1), (.7, .1), (.715, .14), (.47, .68), (0, .68)], mat("gloss", ULTRA, rough=.05), (.65, .35, 0))
    r = mat("wood", "#dba36c")
    box(1.5, .5, .1, r, (-1.05, .35, .72), bevel=.02)
    box(1.5, .5, .1, r, (-1.05, .35, .08), bevel=.02)
    for s in (-1, 1):
        box(.1, .5, .74, r, (-1.05 + s * .7, .35, .4), bevel=.02)
    for i, c in enumerate((MARI, "#e8795a", ULTRA, "#8f7be0")):
        x = -1.53 + i * .32
        lathe([(0, .02), (.1, .06), (.12, .14), (.12, 1.35), (.1, 1.35), (.1, .15), (0, .08)], gl, (x, .35, .1), n=40)
        lathe([(0, .08), (.095, .15), (.095, .55 + i * .12), (0, .55 + i * .12)], mat("gloss", c, rough=.08), (x, .35, .1), n=40)
    def cap(x, y, a, c, t=0):
        g = group((x, y, .17), (0, 90, a))
        cyl(.17, .34, mat("gloss", c, rough=.12), (0, 0, .17), parent=g, bevel=.001)
        ball(.17, mat("gloss", c, rough=.12), (0, 0, .34), parent=g, sub=4)
        cyl(.172, .34, mat("gloss", WHITE, rough=.12), (0, 0, -.17), parent=g, bevel=.001)
        ball(.172, mat("gloss", WHITE, rough=.12), (0, 0, -.34), parent=g, sub=4)
    for x, y, a, c in ((-.75, -.95, 25, ULTRA), (-.1, -1.3, -35, MARI), (.75, -1.15, 70, "#e8795a"), (1.45, -.75, 10, ULTRA)):
        cap(x, y, a, c)
    for i in range(6):
        cyl(.16, .1, mat("clay", WHITE), (-1.6 + (i % 3) * .3, -1.2 + (i // 3) * .32, .05), bevel=.03)


@scene("lilac")
def textile():
    for x, y, c, s in ((.55, .65, ULTRA, 1.15), (-.7, .75, MARI, 1.0), (1.55, .0, CLAY, .8)):
        g = group((x, y, 0), (0, 0, 0), s)
        lathe([(.3, 0), (.56, .02), (.6, .12), (.33, 1.75), (.27, 1.82), (.2, 1.82), (.2, 0)], mat("wood", "#e0b27e"), parent=g)
        pts = []
        for i in range(620):
            t = i / 619
            a, z = t * 2 * math.pi * 34, .16 + 1.5 * t
            r0 = .645 - .27 * (z - .16) / 1.5
            pts.append((r0 * math.cos(a), r0 * math.sin(a), z))
        tube(pts, .027, mat("fabric", c, scale=90), parent=g, res=3)
    for i, c in enumerate((WHITE, BLUSH, ULTRA, CREAM, MARI)):
        box(1.75 - i * .04, 1.05, .15, mat("fabric", c, scale=60), (-.75, -.95, .09 + i * .155), (0, 0, 8 + (i % 2) * 3), .065, seg=5)
    for x, y, c in ((1.05, -1.1, INK), (1.45, -1.35, MARI), (.75, -1.5, WHITE)):
        prism(circle(.17, 40), .06, mat("gloss", c), (x, y, .035), (0, 0, 20), .012, holes=[circle(.025, 12, .05, .05), circle(.025, 12, -.05, .05), circle(.025, 12, .05, -.05), circle(.025, 12, -.05, -.05)])


@scene("sky")
def construct():
    m, w, c = mat("concrete", "#d9d4ca", dark="#b9b2a5"), mat("concrete", "#f1ece1", dark="#ddd5c6"), mat("matte", CLAY)
    g = group((.2, .35, 0), (0, 0, 26))
    for i, (x, y, z, h, q) in enumerate(((0, 0, 1.3, 2.6, m), (-1.05, -.1, .85, 1.7, w), (.95, -.15, .6, 1.2, c))):
        box(.95, 1.1, h, q, (x, y, z), bevel=.012, parent=g)
        n = int(h / .36)
        for a in range(n):
            for b in range(3):
                box(.17, .05, .2, mat("gloss", "#222a45", rough=.08), (x - .29 + b * .29, y - .545, .24 + a * .36), bevel=.006, parent=g)
            for b in range(3):
                box(.05, .17, .2, mat("gloss", "#222a45", rough=.08), (x + .47, y - .33 + b * .33, .24 + a * .36), bevel=.006, parent=g)
    k = mat("plastic", MARI)
    for s in ((-.07, -.07), (.07, -.07), (.07, .07), (-.07, .07)):
        cyl(.018, 3.0, k, (-1.7 + s[0], .9 + s[1], 1.5), n=10, bevel=.001)
    for i in range(14):
        cyl(.012, .2, k, (-1.7, .83, .12 + i * .21), (0, 45 if i % 2 else -45, 0), n=8, bevel=.001)
    box(2.5, .1, .1, k, (-1.0, .9, 3.0), bevel=.01)
    tube([(-.1, .9, 2.95), (-.1, .9, 2.55)], .008, mat("metal", INK))
    box(.4, .3, .22, mat("matte", "#c2512e"), (-1.95, .9, 2.86), bevel=.02)
    for i, (x, y, z, a) in enumerate(((-1.35, -1.25, .11, 10), (-.95, -1.3, .11, 14), (-1.15, -1.27, .33, 6), (1.35, -1.15, .11, -22), (1.75, -.95, .11, -30))):
        box(.42, .22, .2, mat("concrete", "#c9703f", dark="#a85830"), (x, y, z), (0, 0, a), .02)


@scene("butter")
def food():
    lathe([(0, .02), (.36, .02), (.4, .08), (.4, 1.15), (.3, 1.45), (.17, 1.68), (.17, 1.95), (.21, 1.98), (.21, 2.08), (0, 2.08)], mat("glass", "#ffffff"), (.45, .75, 0))
    lathe([(0, .06), (.35, .08), (.355, 1.1), (.26, 1.4), (0, 1.4)], mat("gloss", "#fbf7ee", rough=.2), (.45, .75, 0))
    cyl(.215, .12, mat("metal", STEEL), (.45, .75, 2.12))
    for x, y, h, c in ((1.45, .45, 1.05, ULTRA), (1.75, -.3, .7, "#e8795a")):
        cyl(.42, h, mat("gloss", c, rough=.25), (x, y, h / 2 + .02), bevel=.02)
        for z in (.03, h + .02):
            torus(.41, .028, mat("metal", STEEL), (x, y, z))
        cyl(.39, .02, mat("brushed", ALU), (x, y, h + .012), bevel=.004)
        cyl(.425, h * .42, mat("paper", CREAM), (x, y, h * .5), bevel=.002)
    b = mat("gloss", WHITE, rough=.15)
    lathe([(0, .05), (.3, .05), (.33, 0), (.36, 0), (.38, .08), (.78, .5), (.86, .72), (.82, .72), (.72, .5), (.36, .15), (0, .13)], b, (-.75, -.2, 0), sub=1)
    lathe([(0, .52), (.6, .52), (.73, .5), (0, .3)], mat("gloss", "#c98436", rough=.12), (-.75, -.2, 0))
    r = random.Random(3)
    for i in range(26):
        a, q = r.uniform(0, 6.28), r.uniform(.05, .42)
        cx, cy, R = -.75 + q * math.cos(a), -.2 + q * math.sin(a), r.uniform(.12, .28)
        tube([(cx + R * math.cos(t), cy + R * .7 * math.sin(t), .56 + .03 * math.sin(3 * t + i)) for t in [k * .55 for k in range(12)]], .026, mat("gloss", "#f1cf86", rough=.3), res=5)
    for s in (0, .12):
        cyl(.028, 1.9, mat("wood", "#b06a3a"), (-.4, -.55 + s, .84), (0, 82, 24), bevel=.005, n=16)
    for x, y, q in ((.45, -1.1, .3), (1.05, -1.25, .27)):
        ball(q, mat("clay", "#ee8a2c", rough=.45), (x, y, q * .95), (1, 1, .94))
        ball(.03, mat("matte", "#4b5a33"), (x, y, q * 1.88), (1, 1, .5), sub=3)


@scene("marigold")
def travel():
    g = group((.35, .55, .12), (0, 0, -18))
    p = mat("gloss", ULTRA, rough=.25)
    box(1.75, .72, 2.15, p, (0, 0, 1.12), bevel=.17, parent=g, seg=8)
    for i in range(7):
        box(.09, .76, 1.85, p, (-.66 + i * .22, 0, 1.12), bevel=.04, parent=g)
    for x in (-.32, .32):
        cyl(.03, .7, mat("metal", STEEL), (x, .1, 2.45), parent=g)
    box(.8, .1, .1, mat("rubber", INK), (0, .1, 2.8), bevel=.04, parent=g)
    for x in (-.62, .62):
        for y in (-.22, .22):
            cyl(.1, .08, mat("rubber", INK), (x, y, -.02), (0, 90, 0), parent=g)
    lathe([(0, 0), (.44, 0), (.46, .04), (.44, .07), (0, .07)], mat("wood", "#8a5230"), (-1.35, -.75, 0))
    lathe([(.4, .09), (.41, .11), (.36, .3), (.22, .44), (.05, .49), (0, .49)], mat("metal", "#e8b13c", rough=.15), (-1.35, -.75, 0))
    cyl(.05, .1, mat("metal", STEEL), (-1.35, -.75, .53))
    k = group((1.0, -1.1, .035), (0, 0, 24))
    prism([(-.42, -.17), (.3, -.17), (.42, 0), (.3, .17), (-.42, .17)], .06, mat("gloss", "#e8795a"), parent=k, holes=[circle(.045, 16, .28, 0)])
    torus(.15, .016, mat("metal", STEEL), (.42, 0, .02), parent=k)
    tube([(.55, .02, 0), (1.0, .14, 0)], .035, mat("metal", BRASS), parent=k)
    for i in range(3):
        box(.09, .035, .04, mat("metal", BRASS), (.85 + i * .07, .16 + i * .012, 0), (0, 0, 15), .005, k)
    for i, c in enumerate((WHITE, "#c9d3f7")):
        box(.95, .6, .02, mat("paper", c), (-.25 + i * .12, -1.35 + i * .1, .02 + i * .025), (0, 0, 12 + i * 14), .004)


@scene("butter")
def chemical():
    A = [((0, 0, 0), .42, ULTRA), ((.95, .35, .4), .33, MARI), ((-.8, .1, .62), .33, WHITE), ((.1, -.1, 1.1), .33, MARI), ((1.55, .15, 1.15), .25, WHITE), ((-1.1, .05, 1.45), .25, "#e8795a"), ((-.55, -.1, -.62), .25, WHITE)]
    g = group((.5, .6, 1.05), (0, 0, -8))
    for q, r, c in A:
        ball(r, mat("gloss", c, rough=.12), q, parent=g)
    for a, b in ((0, 1), (0, 2), (0, 3), (1, 4), (2, 5), (0, 6)):
        P, Q = Vector(A[a][0]), Vector(A[b][0])
        o = cyl(.085, (Q - P).length, mat("metal", STEEL), tuple((P + Q) / 2), parent=g, bevel=.002, n=28)
        o.rotation_euler = (Q - P).to_track_quat("Z", "Y").to_euler()
    for x, y, h, c in ((-1.45, -.35, 1.15, INK), (1.75, -.55, .85, ULTRA)):
        cyl(.4, h, mat("gloss", c, rough=.3), (x, y, h / 2), bevel=.03)
        for z in (.02, h * .35, h * .67, h - .01):
            torus(.405, .025, mat("gloss", c, rough=.3), (x, y, z))
        cyl(.07, .04, mat("metal", STEEL), (x + .18, y, h + .02))
    lathe([(0, .02), (.42, .02), (.44, .08), (.15, .72), (.15, .98), (.19, 1.0), (.12, 1.0), (.12, .73), (.4, .1), (0, .06)], mat("glass", "#ffffff"), (-.45, -1.15, 0))
    lathe([(0, .07), (.385, .1), (.27, .4), (0, .4)], mat("gloss", MARI, rough=.05), (-.45, -1.15, 0))


@scene("sky")
def plastics():
    for i, (x, y, h, c) in enumerate(((.05, .75, 1.75, WHITE), (.9, .55, 1.4, MARI), (1.65, .15, 1.05, "#e8795a"))):
        lathe([(0, 0), (.38, 0), (.42, .06), (.42, h * .68), (.36, h * .82), (.15, h * .92), (.15, h)], mat("gloss", c, rough=.22), (x, y, 0), sub=1)
        cyl(.19, .22, mat("plastic", ULTRA if i != 2 else INK), (x, y, h + .08), bevel=.03)
    for i, c in enumerate((ULTRA, "#8f7be0", BLUSH, MARI)):
        lathe([(.3, 0), (.38, .55), (.42, .56), (.42, .6), (.36, .6), (.28, .04), (0, .04), (0, 0)], mat("plastic", c), (-1.1, .25, .04 + i * .22))
    r = random.Random(11)
    for i in range(150):
        a, q = r.uniform(0, 6.283), abs(r.gauss(0, .42))
        z = max(0, .42 - q * .52)
        ball(.075, mat("gloss", r.choice((ULTRA, ULTRA, WHITE, MARI, "#e8795a")), rough=.18), (-.25 + q * 1.5 * math.cos(a), -1.05 + q * .85 * math.sin(a), .06 + z * r.random()), (1, 1, .72), (r.uniform(0, 90), r.uniform(0, 90), 0), sub=3)


@scene("sand")
def ceramics():
    lathe([(0, 0), (.4, 0), (.42, .05), (.72, .55), (.76, .95), (.5, 1.45), (.24, 1.7), (.24, 2.05), (.36, 2.2), (.31, 2.2), (.18, 2.04), (.18, 1.7)], mat("gloss", ULTRA, rough=.08), (.45, .65, 0), sub=1)
    lathe([(0, 0), (.35, 0), (.5, .25), (.56, .65), (.42, 1.05), (.3, 1.2), (.34, 1.3), (.28, 1.3), (.24, 1.2)], mat("concrete", "#f0ebe0", dark="#dcd4c5"), (-.95, .45, 0), sub=1)
    lathe([(0, .03), (.42, .03), (.44, .1), (.5, 1.2), (.46, 1.2), (.4, .12), (0, .1)], mat("glass", "#ffe7b0"), (1.6, .05, 0))
    cyl(.55, .5, mat("concrete", "#b9b4aa", dark="#97918a"), (-.35, -1.0, .25), bevel=.02)
    lathe([(0, .02), (.2, .02), (.24, .0), (.46, .2), (.5, .3), (.46, .3), (.22, .06), (0, .06)], mat("gloss", CLAY, rough=.15), (-.35, -1.0, .5), sub=1)
    box(.62, .62, .62, mat("glass", "#cfe0ff"), (1.0, -1.05, .32), (0, 0, 28), .03)


@scene("clay")
def paper():
    p = mat("paper", "#f3ead8")
    for x, y, r, w, a in ((.65, .75, .95, 1.5, 30), (-1.0, .6, .62, 1.2, 12)):
        g = group((x, y, r), (90, 0, a))
        cyl(r, w, p, parent=g, bevel=.012, n=120)
        cyl(.17, w + .02, mat("paper", "#b98a58"), parent=g, bevel=.005)
        cyl(.13, w + .04, mat("matte", "#4a3423"), parent=g, bevel=.005)
        for i in range(10):
            torus(.2 + (r - .22) * i / 10, .004, mat("paper", "#cbbd9f"), (0, 0, w / 2 + .001), parent=g, n=64, k=6)
    b = mat("paper", "#c99a62")
    for x, y, z, s, a in ((-1.2, -.95, .33, .66, 14), (-.42, -1.2, .24, .48, -12), (-1.15, -.92, .88, .42, 32)):
        box(s * 1.25, s, s, b, (x, y, z), (0, 0, a), .012)
        q = group((x, y, z), (0, 0, a))
        box(s * 1.26, s * .16, s * 1.006, mat("paper", "#e7cf9e"), parent=q, bevel=.002)
    for i in range(14):
        box(1.05, .78, .035, mat("paper", WHITE if i % 4 else SKY), (1.15 + (i % 3) * .012, -1.0, .03 + i * .036), (0, 0, -16 + (i * 37 % 7) - 3), .003)


@scene("marigold")
def rubber():
    def ty(loc, rot, s=1):
        g = group(loc, rot, s)
        torus(.78, .3, mat("rubber", "#1d1f26"), parent=g, scale=(1, 1, 1.05))
        for i in range(44):
            a = 2 * math.pi * i / 44
            for z in (-.13, .13):
                box(.05, .085, .2, mat("rubber", "#121318"), (1.07 * math.cos(a + z * .3), 1.07 * math.sin(a + z * .3), z), (0, 0, math.degrees(a) + z * 120), .012, g)
        torus(.53, .045, mat("metal", STEEL), (0, 0, .2), parent=g)
    ty((-.75, .35, .33), (0, 0, 0), .95)
    ty((-.72, .32, .93), (0, 0, 12), .95)
    ty((-.77, .36, 1.53), (0, 0, 30), .95)
    ty((1.2, .1, 1.05), (82, 0, -26), .95)
    ball(.3, mat("rubber", ULTRA), (.35, -1.15, .3))


@scene("lilac")
def retail():
    def bag(x, y, a, w, h, c, hc):
        g = group((x, y, 0), (0, 0, a))
        box(w, w * .42, h, mat("paper", c), (0, 0, h / 2), bevel=.01, parent=g)
        box(w * .94, w * .36, .02, mat("matte", "#3a2f2a"), (0, 0, h), bevel=.001, parent=g)
        for s in (-1, 1):
            tube([(-w * .22, s * w * .2, h - .1), (-w * .22, s * w * .22, h + .32), (0, s * w * .22, h + .46), (w * .22, s * w * .22, h + .32), (w * .22, s * w * .2, h - .1)], .024, mat("fabric", hc), parent=g)
    bag(.6, .7, -16, 1.45, 1.9, ULTRA, MARI)
    bag(-.85, .45, 12, 1.05, 1.35, MARI, INK)
    def gift(x, y, s, a, c, r):
        g = group((x, y, 0), (0, 0, a))
        box(s, s, s * .72, mat("paper", c), (0, 0, s * .36), bevel=.012, parent=g)
        box(s * 1.05, s * 1.05, s * .17, mat("paper", c), (0, 0, s * .76), bevel=.012, parent=g)
        for d in ((s * .13, s * 1.06), (s * 1.06, s * .13)):
            box(d[0], d[1], s * .86, mat("fabric", r), (0, 0, s * .432), bevel=.003, parent=g)
        for q in (-1, 1):
            torus(s * .17, s * .035, mat("fabric", r), (q * s * .16, 0, s * .94), (90, 0, q * 14), g, n=40, k=12)
    gift(-1.35, -.95, .82, 20, WHITE, "#e8795a")
    gift(-.35, -1.25, .55, -14, "#8f7be0", WHITE)
    gift(1.5, -.75, .95, -24, INK, MARI)


@scene("sky")
def energy():
    w = mat("gloss", WHITE, rough=.3)
    for x, y, h, a in ((.75, .9, 2.35, 12), (-.95, 1.2, 1.7, 48)):
        lathe([(0, 0), (.13, 0), (.055, h), (0, h)], w, (x, y, 0))
        g = group((x, y - .14, h), (90, 0, 0))
        ball(.1, w, scale=(1, 1, 1.4), parent=g, sub=4)
        for i in range(3):
            t = a + i * 120
            prism([(0, -.035), (.25, -.08), (h * .42, -.012), (h * .42, .012), (.2, .055), (0, .035)], .03, w, (.06 * math.cos(rad(t)), .06 * math.sin(rad(t)), 0), (0, 0, t), .008, g)
    for x, y, a in ((-.7, -.45, 14), (.75, -.75, 14)):
        g = group((x, y, .55), (38, 0, a))
        box(1.35, .95, .06, mat("metal", ALU), bevel=.01, parent=g)
        for i in range(4):
            for j in range(3):
                box(.3, .275, .02, mat("gloss", "#17256e", rough=.05), (-.48 + i * .32, -.3 + j * .3, .035), bevel=.004, parent=g)
        cyl(.045, .6, mat("metal", STEEL), (x, y + .12, .28))
    for i, c in enumerate((MARI, INK)):
        cyl(.27, .78, mat("gloss", c, rough=.2), (1.65 + i * .15, .15 - i * .75, .4), bevel=.03)
        cyl(.1, .1, mat("metal", STEEL), (1.65 + i * .15, .15 - i * .75, .83))


@scene("clay")
def oilgas():
    for x, y, z, c, r in ((-.95, .45, 0, ULTRA, 0), (.1, .75, 0, INK, 0), (-.45, .6, 1.42, MARI, 0)):
        cyl(.5, 1.36, mat("gloss", c, rough=.28), (x, y, z + .69), bevel=.03)
        for h in (.03, .47, .92, 1.36):
            torus(.505, .03, mat("gloss", c, rough=.28), (x, y, z + h))
        cyl(.08, .05, mat("metal", STEEL), (x + .22, y - .1, z + 1.4))
    p = mat("metal", "#d9dce3", rough=.3)
    tube([(.75, -.35, .32), (1.35, -.35, .32), (1.62, -.35, .42), (1.7, -.35, .8), (1.7, -.35, 1.9)], .17, p)
    for q, a in (((.95, -.35, .32), (0, 90, 0)), ((1.7, -.35, 1.05), (0, 0, 0)), ((1.7, -.35, 1.85), (0, 0, 0))):
        cyl(.28, .1, p, q, a, bevel=.015)
    torus(.33, .04, mat("gloss", "#c2512e"), (1.7, -.72, 1.45), (90, 0, 0))
    for i in range(4):
        cyl(.022, .64, mat("gloss", "#c2512e"), (1.7, -.72, 1.45), (0, i * 45, 0), n=12, bevel=.001)
    cyl(.05, .4, p, (1.7, -.55, 1.45), (90, 0, 0))
    lathe([(0, 0), (.24, .06), (.3, .26), (.2, .5), (.06, .78), (0, .86)], mat("gloss", INK, rough=.04), (-.6, -1.1, .0), sub=1)
    ball(.14, mat("gloss", INK, rough=.04), (0, -1.35, .1), (1.3, 1.1, .7))


@scene("lilac")
def software():
    w = mat("clay", "#ffffff", rough=.6)
    for x, y, z, r in ((0, .7, 1.95, .62), (-.72, .7, 1.68, .47), (.74, .7, 1.7, .5), (.32, .55, 1.6, .5), (-.3, .52, 1.58, .5), (1.15, .75, 1.52, .32), (-1.15, .75, 1.5, .3)):
        ball(r, w, (x, y, z))
    def key(x, y, s, c, h=.42):
        lathe_ = [(-s / 2, -s / 2), (s / 2, -s / 2), (s / 2, s / 2), (-s / 2, s / 2)]
        bm = bmesh.new()
        lo = [bm.verts.new((a, b, 0)) for a, b in lathe_]
        hi = [bm.verts.new((a * .72, b * .72 + .02, h)) for a, b in lathe_]
        bm.faces.new(lo[::-1])
        bm.faces.new(hi)
        for i in range(4):
            bm.faces.new((lo[i], lo[(i + 1) % 4], hi[(i + 1) % 4], hi[i]))
        o = _mesh("key", bm)
        return _done(o, mat("plastic", c, rough=.42), True, .06, 5, (x, y, .05))
    g = [(-1.35, -.35, WHITE), (-.6, -.35, WHITE), (.15, -.35, ULTRA), (.9, -.35, WHITE), (1.65, -.35, INK), (-1.15, -1.1, INK), (-.4, -1.1, MARI), (.35, -1.1, WHITE), (1.1, -1.1, WHITE)]
    for x, y, c in g:
        key(x, y, .68, c)
    for i in range(3):
        cyl(.022, .55 - i * .1, mat("emit", MARI, power=3), (-.45 + i * .45, .55, .95), n=14, bevel=.001)


@scene("marigold")
def culture():
    k = mat("gloss", "#15161b", rough=.18)
    g = group((.55, .85, 1.35), (80, 0, -14))
    cyl(1.32, .05, k, parent=g, bevel=.012, n=160)
    for i in range(16):
        torus(.55 + i * .047, .006, mat("gloss", "#2a2c34", rough=.2), (0, 0, .028), parent=g, n=128, k=6)
    cyl(.45, .056, mat("paper", MARI), parent=g, bevel=.004)
    cyl(.05, .07, k, parent=g, bevel=.002)
    f = group((-1.05, -.15, .78), (82, 0, 18))
    holes = [circle(.2, 40, .42 * math.cos(rad(a)), .42 * math.sin(rad(a))) for a in range(18, 378, 72)] + [circle(.07, 24)]
    for z in (-.13, .13):
        prism(circle(.76, 90), .05, mat("brushed", STEEL), (0, 0, z), bevel=.01, parent=f, holes=holes)
    cyl(.58, .2, mat("gloss", "#2a2230", rough=.2), parent=f)
    tube([(-1.75, -.3, .2), (-1.9, -.9, .1), (-1.2, -1.35, .06), (-.4, -1.2, .06), (.2, -1.5, .06)], .05, mat("gloss", "#2a2230"))
    h = group((1.35, -.85, 0), (0, 0, -20))
    tube([(-.55, 0, .35), (-.62, 0, .95), (-.3, 0, 1.4), (.3, 0, 1.4), (.62, 0, .95), (.55, 0, .35)], .055, mat("rubber", ULTRA), parent=h)
    for s in (-1, 1):
        cyl(.32, .2, mat("rubber", ULTRA), (s * .52, 0, .36), (0, 90, 0), parent=h, bevel=.06)
        cyl(.27, .12, mat("fabric", WHITE), (s * .4, 0, .36), (0, 90, 0), parent=h, bevel=.05)


@scene("ultra")
def sport():
    k = mat("rubber", INK)
    g = group((-.65, -.75, .42), (0, 0, 24))
    cyl(.07, 1.7, mat("brushed", STEEL), rot=(0, 90, 0), parent=g)
    for x, r in ((-.62, .42), (-.8, .34), (.62, .42), (.8, .34)):
        cyl(r, .16, k, (x, 0, 0), (0, 90, 0), parent=g, bevel=.03)
    b = mat("rubber", "#ee8a2c")
    c = (.75, .55, .95)
    ball(.95, b, c)
    for a in ((0, 0, 0), (90, 0, 0), (90, 0, 90)):
        torus(.945, .014, k, c, a, n=128, k=8)
    ball(.23, mat("fabric", "#e6e46a"), (1.65, -.95, .23))
    ball(.23, mat("fabric", "#e6e46a"), (1.1, -1.3, .23))
    m = group((-1.25, .75, 0))
    lathe([(0, 0), (.42, 0), (.42, .1), (.12, .2), (.08, .6), (.2, .75), (.45, 1.0), (.55, 1.55), (.5, 1.55), (.4, 1.02), (0, .8)], mat("metal", "#e8b13c", rough=.18), parent=m)
    for s in (-1, 1):
        torus(.25, .04, mat("metal", "#e8b13c", rough=.18), (s * .62, 0, 1.25), (90, 0, 0), m, n=48, k=12)


@scene("sand")
def home():
    w = mat("wood", "#dba36c")
    g = group((.05, .5, 0), (0, 0, -28))
    box(1.25, 1.1, .16, mat("fabric", ULTRA, scale=40), (0, 0, .78), bevel=.07, parent=g, seg=5)
    box(1.25, .15, .95, mat("fabric", ULTRA, scale=40), (0, .52, 1.42), (-10, 0, 0), .07, g, 5)
    for x in (-.54, .54):
        for y in (-.45, .45):
            cyl(.045, .74, w, (x, y, .36), (0, 0, 0), r2=.055, parent=g, bevel=.005, n=24)
        cyl(.04, 1.0, w, (x, .5, 1.25), (-10, 0, 0), parent=g, bevel=.005, n=24)
    cyl(.32, .05, mat("metal", BRASS), (1.45, .6, .03))
    cyl(.025, 2.4, mat("metal", BRASS), (1.45, .6, 1.2), n=20)
    lathe([(.22, .5), (.5, 0), (.48, 0), (.2, .5)], mat("paper", CREAM), (1.45, .6, 2.2))
    ball(.12, mat("emit", "#ffe2a8", power=12), (1.45, .6, 2.35), sub=3)
    lathe([(0, 0), (.27, 0), (.36, .5), (.32, .5), (.25, .06)], mat("clay", WHITE), (-1.45, -.35, 0))
    cyl(.31, .04, mat("matte", "#4a3423"), (-1.45, -.35, .45))
    r = random.Random(2)
    for i in range(13):
        a, h = i * 2.4, r.uniform(.6, 1.15)
        L = group((-1.45, -.35, .45), (0, 0, math.degrees(a)))
        lean = r.uniform(.2, .6)
        tube([(0, 0, 0), (lean * .3, 0, h * .6), (lean, 0, h)], .016, mat("matte", "#3f5a3c"), parent=L, res=3)
        ball(.17, mat("clay", "#5f7f55", rough=.5), (lean + .05, 0, h + .02), (1.15, .62, .1), (0, 25, 0), L, 4)
    box(1.5, .9, .05, mat("fabric", CREAM), (.45, -1.2, .03), (0, 0, 10), .02)


@scene("butter")
def agri():
    r = random.Random(7)
    for x, y, s, c in ((.55, .65, 1.25, CLAY), (-.85, .55, .95, "#c9703f"), (1.6, -.15, .8, WHITE), (-1.55, -.55, .7, ULTRA)):
        lathe([(0, 0), (.3 * s, 0), (.42 * s, .62 * s), (.47 * s, .62 * s), (.47 * s, .76 * s), (.41 * s, .76 * s), (.39 * s, .6 * s), (0, .6 * s)], mat("clay", c), (x, y, 0))
        cyl(.39 * s, .03, mat("concrete", "#4a3423", dark="#2d1f15"), (x, y, .67 * s), bevel=.005)
        for i in range(5 if s > 1 else 3):
            a, h = i * 1.9 + x, s * r.uniform(.7, 1.25)
            L = group((x + .1 * math.cos(a) * s, y + .1 * math.sin(a) * s, .66 * s), (0, 0, math.degrees(a)))
            tube([(0, 0, 0), (.03, 0, h * .5), (.12 * s, 0, h)], .022 * s, mat("matte", "#6d8a4d"), parent=L, res=4)
            for q in (-1, 1):
                ball(.2 * s, mat("clay", "#7fa05a", rough=.45), (.12 * s + q * .15 * s, 0, h + .05 * s), (1.1, .55, .12), (0, -q * 28, 0), L, 4)
    g = group((.2, -1.15, .06), (0, 0, 14))
    cyl(.05, 1.3, mat("wood", "#dba36c"), (-.5, 0, .02), (0, 90, 0), parent=g, bevel=.02, n=24)
    prism([(0, -.18), (.5, -.15), (.72, 0), (.5, .15), (0, .18)], .03, mat("brushed", STEEL), (.15, 0, .02), parent=g, bevel=.008)
    scatter(lambda i, x, y, q: ball(.045, mat("matte", "#e9d6a4"), (x, y, .04), (1, .7, .7), (0, 0, q.uniform(0, 180)), sub=3), 16, 9, ((-.9, .9), (-1.75, -1.4)), .12)


@scene("ultra")
def boxes():
    b, t = mat("paper", "#c99a62"), mat("paper", "#ead9b4")
    w = mat("wood", "#c98f5a")
    for i in range(5):
        box(2.9, .28, .07, w, (.1, -.35 + i * .4, .34), bevel=.008)
    for y in (-.3, .45, 1.2):
        box(2.9, .12, .24, w, (.1, y, .15), bevel=.008)
    for x, y, z, sx, s, a in ((-.62, .5, .92, 1.25, 1.05, 0), (.8, .5, .92, 1.3, 1.05, 2), (-.3, .5, 1.88, 1.15, .85, -5), (.95, .48, 1.75, .8, .6, 12)):
        g = group((x, y, z), (0, 0, a))
        box(sx, 1.05, s, b, bevel=.012, parent=g)
        box(sx * 1.003, .13, s * 1.004, t, bevel=.002, parent=g)
    box(.62, .62, .5, mat("paper", ULTRA), (-1.55, -1.05, .26), (0, 0, 18), .012)
    g = group((1.35, -1.15, .32), (90, 0, -24))
    prism(circle(.32, 60), .2, mat("gloss", "#d9b27a", rough=.2), parent=g, holes=[circle(.2, 40)])
    prism(circle(.205, 40), .21, mat("paper", WHITE), parent=g, holes=[circle(.17, 40)], bevel=.004)


@scene("teal")
def heavy():
    g = group((.1, .55, 0), (0, 0, 16))
    m = mat("matte", "#5f6b8f")
    box(2.35, 1.15, 1.25, m, (0, 0, .82), bevel=.05, parent=g)
    box(2.55, 1.3, .1, m, (0, 0, 1.48), bevel=.02, parent=g)
    box(2.5, 1.25, .12, mat("matte", INK), (0, 0, .12), bevel=.02, parent=g)
    for i in range(13):
        box(.05, .3, 1.05, m, (-1.02 + i * .17, -.7, .8), bevel=.01, parent=g)
    for x in (-.75, 0, .75):
        P = [(0, 0), (.12, 0)]
        for i in range(7):
            P += [(.21 - i * .012, .06 + i * .13), (.21 - i * .012, .09 + i * .13), (.1, .12 + i * .13)]
        lathe(P + [(.06, 1.02), (.06, 1.15), (0, 1.15)], mat("gloss", "#a8502c", rough=.12), (x, 0, 1.52), parent=g)
        ball(.07, mat("metal", STEEL), (x, 0, 2.7), parent=g, sub=4)
    for x in (-.75, 0, .75):
        tube([(x, 0, 2.7), (x - .3, -.5, 2.5), (x - 1.3, -1.3, 2.75), (x - 2.6, -2.0, 3.6)], .018, mat("metal", INK), parent=g)
    c = group((1.45, -1.0, 0))
    for i in range(9):
        torus(.34, .042, mat("metal", COPPER), (0, 0, .06 + i * .083), parent=c, n=60, k=12)
    cyl(.27, .84, mat("matte", INK), (0, 0, .42), parent=c, bevel=.01)
    prism([(.1, .62), (-.3, -.02), (-.02, -.02), (-.12, -.62), (.32, .1), (.04, .1)], .12, mat("gloss", MARI, rough=.2), (-1.15, -1.15, .62), (86, 0, 14), .02)


@scene("mist")
def solids():
    ball(.72, mat("gloss", ULTRA, rough=.15), (.75, .75, .72))
    lathe([(0, 0), (.68, 0), (.7, .03), (0, 1.75)], mat("wood", "#dba36c"), (-.75, .75, 0))
    box(.95, .95, .95, mat("concrete", "#e7e1d5", dark="#cfc7b8"), (-.15, -.55, .48), (0, 0, 28), .02)
    cyl(.38, 1.35, mat("brushed", BRASS), (1.65, -.15, .68), bevel=.03)
    torus(.42, .16, mat("rubber", INK), (1.05, -1.2, .16))
    ball(.26, mat("gloss", MARI, rough=.1), (-1.4, -.95, .26))


@scene("marigold")
def chip_design():
    """IC 設計：掀開上蓋的大晶片，裡面是一格一格的電路區塊。"""
    g = group((.22, .55, 1.5), (64, 0, -20), 1.0)
    box(2.5, 2.5, .2, mat("gloss", "#14161e", rough=.3), (0, 0, 0), bevel=.05, parent=g)
    for i in range(16):
        q = (i - 7.5) * .148
        for a, b, x, y in ((.28, .07, 1.36, q), (.28, .07, -1.36, q), (.07, .28, q, 1.36), (.07, .28, q, -1.36)):
            box(a, b, .05, mat("metal", GOLD), (x, y, -.03), bevel=.012, parent=g)
    box(1.92, 1.92, .05, mat("metal", "#c9a24a", rough=.24), (0, 0, .11), bevel=.02, parent=g)
    box(1.72, 1.72, .04, mat("gloss", "#1b2a86", rough=.12), (0, 0, .15), bevel=.01, parent=g)
    R = ((-.55, .52, .5, .56, ULTRA), (.0, .62, .46, .36, SKY), (.52, .52, .44, .56, "#ff8a5c"), (.0, .2, .46, .36, WHITE), (-.55, -.08, .5, .5, MARI), (.27, -.2, .96, .28, ULTRA), (-.55, -.6, .5, .4, SKY), (.02, -.58, .42, .36, "#ff8a5c"), (.52, -.58, .44, .36, WHITE))
    for x, y, a, b, c in R:
        box(a, b, .035, mat("gloss", c, rough=.14), (x, y, .18), bevel=.01, parent=g)
        n = max(2, int(a / .1))
        for k in range(n):
            box(.03, b * .72, .012, mat("gloss", "#101632", rough=.2), (x + (k - (n - 1) / 2) * a / n * .86, y, .2), bevel=.002, parent=g)
    box(1.9, .55, .16, mat("wood", "#dba36c"), (.2, .62, .08), (0, 0, -20), .03)
    h = group((-1.35, -.95, .08), (0, 0, 24))
    box(1.0, 1.0, .1, mat("brushed", STEEL), bevel=.04, parent=h)
    chip(None, 1.35, -1.15, 0, .62, -18, lid=False)
    ball(.12, mat("metal", GOLD), (.45, -1.35, .12))


@scene("teal")
def tray():
    """封裝測試：一盤晶片，鑷子夾起其中一顆。"""
    g = group((.12, .1, .42), (24, 0, -17))
    k = mat("plastic", "#17191f", rough=.45)
    box(3.7, 2.5, .16, k, (0, 0, 0), bevel=.05, parent=g)
    for i in range(6):
        box(.07, 2.44, .12, k, (-1.8 + i * .72, 0, .12), bevel=.015, parent=g)
    for j in range(5):
        box(3.66, .07, .12, k, (0, -1.2 + j * .6, .12), bevel=.015, parent=g)
    for i in range(5):
        for j in range(4):
            if (i, j) == (3, 2):
                continue
            x, y = -1.44 + i * .72, -.9 + j * .6
            box(.54, .44, .08, mat("gloss", "#22293f", rough=.28), (x, y, .12), bevel=.012, parent=g)
            box(.34, .27, .03, mat("brushed", STEEL) if (i + j) % 3 else mat("metal", GOLD), (x, y, .175), bevel=.008, parent=g)
    h = group((.78, .55, 1.62), (30, 12, -30))
    box(.66, .54, .09, mat("gloss", "#22293f", rough=.28), bevel=.014, parent=h)
    box(.42, .33, .035, mat("metal", GOLD), (0, 0, .055), bevel=.008, parent=h)
    m = mat("brushed", STEEL)
    for s in (-1, 1):
        tube([(1.1, .78 + s * .29, 1.68), (1.22, .86 + s * .24, 1.95), (1.55, 1.0 + s * .16, 2.45), (2.05, 1.2, 3.15)], .055, m, radii=[.45, .8, 1.25, 1.5])
