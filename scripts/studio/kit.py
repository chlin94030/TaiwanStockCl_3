"""KOSTO 攝影棚：用 Blender（pip install bpy）把族群與頁面拍成靜物照。
規矩：同一盞低角度的太陽、同一台相機、彩色無縫背景；主體放在畫面 68% 的位置，左邊留給標題。物件全部自己用基本形體做，沒有外部模型、商標或文字。
"""
from __future__ import annotations

import math
import random

import bpy  # noqa: I001  （bpy 要先載入，bmesh 與 mathutils 才找得到）
import bmesh
from mathutils import Euler, Matrix, Vector

BG = {"marigold": "#f4b51e", "ultra": "#2b45d4", "sky": "#aebff2", "sand": "#e6d8c1", "blush": "#efbfb4", "lilac": "#bfb2ec", "clay": "#d07f52", "mist": "#d5dce0", "ink": "#1c1f27", "teal": "#1f6f78", "butter": "#f6dc8b", "cobalt": "#16246e"}
rad = math.radians
C = lambda h: tuple(((int(h[i:i + 2], 16) / 255) / 12.92 if int(h[i:i + 2], 16) / 255 <= .04045 else ((int(h[i:i + 2], 16) / 255 + .055) / 1.055) ** 2.4) for i in (1, 3, 5)) + (1.0,)
_mat: dict = {}


# ------------------------------------------------------------------ 材質
def _new(name):
    m = bpy.data.materials.new(name)
    try:
        m.use_nodes = True
    except Exception:  # noqa: BLE001
        pass
    return m, m.node_tree, next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")


def mat(kind: str, color: str = "#ffffff", **k):
    key = (kind, color, tuple(sorted(k.items())))
    if key in _mat:
        return _mat[key]
    m, t, b = _new(f"{kind}{len(_mat)}")
    s = lambda n, v: b.inputs[n].__setattr__("default_value", v) if n in b.inputs else None                 # noqa: E731
    s("Base Color", C(color))
    N, L = t.nodes, t.links

    def bump(tex, strength, dist=.02, out=0):
        q = N.new("ShaderNodeBump")
        q.inputs["Strength"].default_value, q.inputs["Distance"].default_value = strength, dist
        L.new(tex.outputs[out], q.inputs["Height"])
        L.new(q.outputs[0], b.inputs["Normal"])

    def noise(scale, detail=6.0, rough=.6, stretch=None):
        n = N.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        if stretch:
            g, mp = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeMapping")
            mp.inputs["Scale"].default_value = stretch
            L.new(g.outputs["Object"], mp.inputs[0])
            L.new(mp.outputs[0], n.inputs["Vector"])
        else:
            g = N.new("ShaderNodeTexCoord")
            L.new(g.outputs["Object"], n.inputs["Vector"])
        return n

    def vary(n, a, z, lo=.35, hi=.65):
        r = N.new("ShaderNodeValToRGB")
        r.color_ramp.elements[0].color, r.color_ramp.elements[1].color = C(a), C(z)
        r.color_ramp.elements[0].position, r.color_ramp.elements[1].position = lo, hi
        L.new(n.outputs[0], r.inputs[0])
        L.new(r.outputs[0], b.inputs["Base Color"])

    s("Roughness", k.get("rough", {"matte": .75, "paper": .95, "plastic": .32, "gloss": .1, "metal": .28, "chrome": .06, "brushed": .34, "rubber": .62, "wood": .5, "fabric": .95, "concrete": .92, "glass": .02, "liquid": .02, "wax": .38, "clay": .55, "emit": .5, "wafer": .1}.get(kind, .5)))
    if kind in ("metal", "chrome", "brushed"):
        s("Metallic", 1.0)
        if kind == "brushed":
            bump(noise(38, 3, .5, k.get("dir", (1, 40, 40))), .12)
    elif kind in ("glass", "liquid"):
        s("Transmission Weight", 1.0)
        s("IOR", 1.45 if kind == "glass" else 1.33)
    elif kind == "paper":
        bump(noise(k.get("scale", 60), 8), .08, .01)
    elif kind == "concrete":
        n = noise(7, 10, .7)
        bump(noise(26, 10, .75), .45, .03)
        vary(n, k.get("dark", "#9a958c"), color, .3, .7)
    elif kind == "fabric":
        s("Sheen Weight", .6)
        w = N.new("ShaderNodeTexWave")
        w.inputs["Scale"].default_value = k.get("scale", 34)
        w.inputs["Distortion"].default_value = 1.2
        g = N.new("ShaderNodeTexCoord")
        L.new(g.outputs["Object"], w.inputs["Vector"])
        bump(w, .35, .02)
    elif kind == "wood":
        n = noise(3.2, 8, .62, k.get("dir", (1.2, 1.2, .12)))
        vary(n, k.get("dark", "#a86b38"), color, .36, .66)
        bump(noise(22, 6, .6, tuple(x * 3 for x in k.get("dir", (1.2, 1.2, .12)))), .1, .01)
        s("Coat Weight", .25)
        s("Coat Roughness", .3)
    elif kind in ("plastic", "gloss"):
        s("Coat Weight", .35 if kind == "gloss" else 0)
    elif kind == "wax":
        s("Subsurface Weight", .35)
        s("Subsurface Radius", (.6, .4, .25))
    elif kind == "rubber":
        bump(noise(90, 4), .06, .01)
    elif kind == "emit":
        s("Emission Color", C(color))
        s("Emission Strength", k.get("power", 3.0))
    elif kind == "wafer":                                                              # 晶圓：鏡面＋晶粒格線＋薄膜干涉的虹彩
        s("Metallic", 1.0)
        s("Base Color", C("#c9cede"))
        s("Thin Film Thickness", 420.0)
        s("Thin Film IOR", 1.6)
        g, br = N.new("ShaderNodeTexCoord"), N.new("ShaderNodeTexBrick")
        br.offset = 0
        br.inputs["Scale"].default_value = 1.0
        for z, v in (("Mortar Size", .012), ("Brick Width", .2), ("Row Height", .2), ("Mortar Smooth", .1)):
            br.inputs[z].default_value = v
        L.new(g.outputs["Object"], br.inputs["Vector"])
        mx = N.new("ShaderNodeValToRGB")
        mx.color_ramp.elements[0].color, mx.color_ramp.elements[1].color = C("#eef0fa"), C("#4a5070")
        L.new(br.outputs["Fac"], mx.inputs[0])
        n = noise(.62, 1, .3)
        ir, mu = N.new("ShaderNodeValToRGB"), N.new("ShaderNodeMix")                      # 虹彩底色：繞射的顏色比薄膜濃
        q = ir.color_ramp.elements
        q[0].position, q[0].color, q[1].position, q[1].color = .08, C("#8a7bff"), .95, C("#ff8fc4")
        for z, h in ((.26, "#5fc8ff"), (.42, "#a9f3e2"), (.56, "#fff3c4"), (.7, "#ffc98a"), (.82, "#ff9aa0")):
            q.new(z).color = C(h)
        mp, gr, ad = N.new("ShaderNodeMapping"), N.new("ShaderNodeTexGradient"), N.new("ShaderNodeMath")
        mp.inputs["Rotation"].default_value[2] = rad(-38)
        mp.inputs["Scale"].default_value, mp.inputs["Location"].default_value[0] = (.4, .4, .4), .28
        ad.operation, ad.inputs[1].default_value = "MULTIPLY_ADD", .42                     # 斜向漸層＋一點擾動＝整片掃過去的彩光
        L.new(g.outputs["Object"], mp.inputs[0])
        L.new(mp.outputs[0], gr.inputs[0])
        L.new(n.outputs[0], ad.inputs[0])
        L.new(gr.outputs[0], ad.inputs[2])
        L.new(ad.outputs[0], ir.inputs[0])
        mu.data_type, mu.blend_type = "RGBA", "MULTIPLY"
        mu.inputs[0].default_value = .9
        L.new(mx.outputs[0], mu.inputs[6])
        L.new(ir.outputs[0], mu.inputs[7])
        L.new(mu.outputs[2], b.inputs["Base Color"])
        ma = N.new("ShaderNodeMapRange")
        ma.inputs["To Min"].default_value, ma.inputs["To Max"].default_value = 90, 130
        L.new(n.outputs[0], ma.inputs[0])
        L.new(ma.outputs[0], b.inputs["Thin Film Thickness"])
    if k.get("alpha"):
        s("Alpha", k["alpha"])
    _mat[key] = m
    return m


# ------------------------------------------------------------------ 形體
def _done(o, m=None, smooth=True, bevel=0.0, seg=3, loc=(0, 0, 0), rot=(0, 0, 0), parent=None):
    if m:
        o.data.materials.clear()
        o.data.materials.append(m)
        if m.name.startswith("glass"):                                                    # 玻璃不擋光：裡面的液體才亮得起來
            o.visible_shadow = False
    o.location, o.rotation_euler = loc, tuple(rad(x) for x in rot)
    if bevel:
        q = o.modifiers.new("b", "BEVEL")
        q.width, q.segments, q.limit_method, q.angle_limit = bevel, seg, "ANGLE", rad(35)
    if smooth and hasattr(o.data, "polygons"):
        for p in o.data.polygons:
            p.use_smooth = True
        if bevel:
            w = o.modifiers.new("w", "WEIGHTED_NORMAL")
            w.keep_sharp = True
    if parent:
        o.parent = parent
    return o


def _mesh(name, bm):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    o = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(o)
    return o


def box(x, y, z, m, loc=(0, 0, 0), rot=(0, 0, 0), bevel=.03, parent=None, seg=3):
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1)
    bmesh.ops.scale(bm, vec=(x, y, z), verts=bm.verts)
    return _done(_mesh("box", bm), m, True, min(bevel, min(x, y, z) * .45), seg, loc, rot, parent)


def cyl(r, h, m, loc=(0, 0, 0), rot=(0, 0, 0), r2=None, bevel=.02, n=72, parent=None):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=n, radius1=r, radius2=r if r2 is None else r2, depth=h)
    return _done(_mesh("cyl", bm), m, True, min(bevel, h * .45, r * .45), 3, loc, rot, parent)


def ball(r, m, loc=(0, 0, 0), scale=(1, 1, 1), rot=(0, 0, 0), parent=None, sub=5):
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=sub, radius=r)
    bmesh.ops.scale(bm, vec=scale, verts=bm.verts)
    return _done(_mesh("ball", bm), m, True, 0, 0, loc, rot, parent)


def lathe(prof, m, loc=(0, 0, 0), rot=(0, 0, 0), n=96, parent=None, sub=0):
    """旋轉體：prof＝[(半徑, 高度)…]，由下往上。"""
    bm = bmesh.new()
    rings = []
    for r, z in prof:
        if r < 1e-5:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)) for i in range(n)])
    for a, b in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            if len(a) == 1 and len(b) == 1:
                continue
            f = (a[0], b[j], b[i]) if len(a) == 1 else (a[i], a[j], b[0]) if len(b) == 1 else (a[i], a[j], b[j], b[i])
            bm.faces.new(f)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    o = _done(_mesh("lathe", bm), m, True, 0, 0, loc, rot, parent)
    q = o.modifiers.new("e", "EDGE_SPLIT")
    q.split_angle = rad(40)
    if sub:
        z = o.modifiers.new("s", "SUBSURF")
        z.levels = z.render_levels = sub
    return o


def torus(R, r, m, loc=(0, 0, 0), rot=(0, 0, 0), parent=None, scale=(1, 1, 1), n=96, k=32):
    bm = bmesh.new()
    V = [[bm.verts.new(((R + r * math.cos(2 * math.pi * j / k)) * math.cos(2 * math.pi * i / n) * scale[0], (R + r * math.cos(2 * math.pi * j / k)) * math.sin(2 * math.pi * i / n) * scale[1], r * math.sin(2 * math.pi * j / k) * scale[2])) for j in range(k)] for i in range(n)]
    for i in range(n):
        for j in range(k):
            bm.faces.new((V[i][j], V[(i + 1) % n][j], V[(i + 1) % n][(j + 1) % k], V[i][(j + 1) % k]))
    return _done(_mesh("torus", bm), m, True, 0, 0, loc, rot, parent)


def tube(pts, r, m, loc=(0, 0, 0), rot=(0, 0, 0), closed=False, parent=None, radii=None, res=10, poly=False):
    cu = bpy.data.curves.new("tube", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.resolution_u, cu.use_fill_caps = "3D", r, res, 16, True
    sp = cu.splines.new("POLY" if poly else "NURBS")
    sp.points.add(len(pts) - 1)
    for i, (p, q) in enumerate(zip(sp.points, pts)):
        p.co = (*q, 1)
        p.radius = radii[i] if radii else 1
    if not poly:
        sp.order_u, sp.use_endpoint_u = min(4, len(pts)), True
    sp.use_cyclic_u = closed
    o = bpy.data.objects.new("tube", cu)
    bpy.context.collection.objects.link(o)
    cu.materials.append(m)
    o.location, o.rotation_euler = loc, tuple(rad(x) for x in rot)
    if parent:
        o.parent = parent
    return o


def prism(poly, h, m, loc=(0, 0, 0), rot=(0, 0, 0), bevel=.02, parent=None, holes=()):
    """平面多邊形拉出厚度（z 方向）；holes＝內孔多邊形。"""
    cu = bpy.data.curves.new("p", "CURVE")
    cu.dimensions, cu.fill_mode, cu.extrude, cu.bevel_depth, cu.bevel_resolution = "2D", "BOTH", h / 2 - bevel, bevel, 3
    for q in (poly, *holes):
        sp = cu.splines.new("POLY")
        sp.points.add(len(q) - 1)
        for a, b in zip(sp.points, q):
            a.co = (b[0], b[1], 0, 1)
        sp.use_cyclic_u = True
    o = bpy.data.objects.new("prism", cu)
    bpy.context.collection.objects.link(o)
    cu.materials.append(m)
    o.location, o.rotation_euler = loc, tuple(rad(x) for x in rot)
    if parent:
        o.parent = parent
    return o


def circle(r, n=64, cx=0, cy=0, a0=0):
    return [(cx + r * math.cos(a0 + 2 * math.pi * i / n), cy + r * math.sin(a0 + 2 * math.pi * i / n)) for i in range(n)]


def gear(r, teeth, h, m, hole=.25, loc=(0, 0, 0), rot=(0, 0, 0), depth=.16, parent=None):
    P = []
    for i in range(teeth):
        for f, q in ((0, r - depth), (.22, r - depth), (.32, r), (.68, r), (.78, r - depth)):
            a = 2 * math.pi * (i + f) / teeth
            P.append((q * math.cos(a), q * math.sin(a)))
    return prism(P, h, m, loc, rot, .015, parent, [circle(hole)])


def group(loc=(0, 0, 0), rot=(0, 0, 0), scale=1.0, parent=None):
    e = bpy.data.objects.new("g", None)
    bpy.context.collection.objects.link(e)
    e.location, e.rotation_euler, e.scale = loc, tuple(rad(x) for x in rot), (scale,) * 3
    if parent:
        e.parent = parent
    return e


def scatter(fn, n, seed, box_, minr=0.0, tries=60):
    """不重疊地撒 n 個：fn(i, x, y, 亂數)。"""
    g, P = random.Random(seed), []
    for i in range(n):
        for _ in range(tries):
            x, y = g.uniform(*box_[0]), g.uniform(*box_[1])
            if all((x - a) ** 2 + (y - b) ** 2 >= minr ** 2 for a, b in P):
                P.append((x, y))
                fn(i, x, y, g)
                break


# ------------------------------------------------------------------ 棚
def card(loc, look=(0, 0, 1.3), energy=300, size=5, color=(1, 1, 1)):
    """只給鏡面反射看的柔光板（不改變整張的明暗）。"""
    a = bpy.data.lights.new("card", "AREA")
    a.energy, a.size, a.color = energy, size, color
    o = bpy.data.objects.new("card", a)
    o.location = loc
    o.rotation_euler = (Vector(look) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
    o.visible_diffuse = False
    bpy.context.collection.objects.link(o)
    return o


def clear():
    _mat.clear()
    bpy.ops.wm.read_factory_settings(use_empty=True)


def stage(bg="marigold", floor=None, sun=(52, 0, -72), power=4.0, fill=.36, cam=(0, -12.6, 4.4), look=(0, 0, 1.28), lens=64, shift=-.145, size=(1600, 900), exposure=0.0, alpha=False, angle=1.6, back=5):
    s = bpy.context.scene
    h = BG.get(bg, bg)
    if not alpha:                                                                        # 無縫背景紙：地面往上彎成牆，沒有接縫
        bm, w, prof = bmesh.new(), 40, [(-20, 0)] + [(back + 5 * math.sin(rad(a)), 5 - 5 * math.cos(rad(a))) for a in range(0, 91, 6)] + [(back + 5, 24)]
        V = [[bm.verts.new((x, y, z)) for y, z in prof] for x in (-w, w)]
        for i in range(len(prof) - 1):
            bm.faces.new((V[0][i], V[1][i], V[1][i + 1], V[0][i + 1]))
        _done(_mesh("cyc", bm), mat("paper", floor or h, scale=22), True)
    else:
        bm = bmesh.new()
        bmesh.ops.create_grid(bm, x_segments=1, y_segments=1, size=30)
        o = _done(_mesh("catch", bm), mat("paper", "#ffffff"), True)
        o.is_shadow_catcher = True
        s.render.film_transparent = True
    ld = bpy.data.lights.new("sun", "SUN")
    ld.energy, ld.angle, ld.color = power, rad(angle), (1, .955, .88)
    lo = bpy.data.objects.new("sun", ld)
    lo.rotation_euler = tuple(rad(a) for a in sun)
    s.collection.objects.link(lo)
    wd = bpy.data.worlds.new("w")
    s.world = wd
    try:
        wd.use_nodes = True
    except Exception:  # noqa: BLE001
        pass
    g = wd.node_tree.nodes.get("Background") or wd.node_tree.nodes.new("ShaderNodeBackground")
    out = next((n for n in wd.node_tree.nodes if n.type == "OUTPUT_WORLD"), None) or wd.node_tree.nodes.new("ShaderNodeOutputWorld")
    wd.node_tree.links.new(g.outputs[0], out.inputs[0])
    g.inputs[0].default_value, g.inputs[1].default_value = (.82, .88, 1, 1), fill
    for (x, y, z), e, sz in (((-7, -5, 7), 260, 5), ((8, -2, 6), 90, 4)):                 # 兩片柔光板：給金屬和玻璃有東西可以反射
        a = bpy.data.lights.new("soft", "AREA")
        a.energy, a.size, a.shape = e, sz, "SQUARE"
        o = bpy.data.objects.new("soft", a)
        o.location = (x, y, z)
        o.rotation_euler = (Vector((0, 0, 1)) - Vector((x, y, z))).to_track_quat("-Z", "Y").to_euler()
        s.collection.objects.link(o)
    cd = bpy.data.cameras.new("c")
    cd.lens, cd.shift_x = lens, shift
    cd.dof.use_dof, cd.dof.focus_distance, cd.dof.aperture_fstop = not alpha, (Vector(look) - Vector(cam)).length - .5, 1.1
    co = bpy.data.objects.new("c", cd)
    co.location = cam
    co.rotation_euler = (Vector(look) - Vector(cam)).to_track_quat("-Z", "Y").to_euler()
    s.collection.objects.link(co)
    s.camera = co
    s.render.engine = "CYCLES"
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = *size, 100
    s.view_settings.view_transform, s.view_settings.look, s.view_settings.exposure = "Khronos PBR Neutral", "None", exposure
    return s


def shoot(path, spp=48, pct=100):
    s = bpy.context.scene
    y = s.cycles
    y.device, y.samples, y.use_adaptive_sampling, y.adaptive_threshold, y.use_denoising = "CPU", spp, True, .03, True
    try:
        y.denoiser = "OPENIMAGEDENOISE"
    except Exception:  # noqa: BLE001
        pass
    y.max_bounces, y.diffuse_bounces, y.glossy_bounces, y.transmission_bounces, y.transparent_max_bounces = 10, 3, 4, 8, 8
    y.caustics_reflective = y.caustics_refractive = False
    s.render.resolution_percentage = pct
    s.render.image_settings.file_format, s.render.image_settings.color_mode = "PNG", "RGBA" if s.render.film_transparent else "RGB"
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
