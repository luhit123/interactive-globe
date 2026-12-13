"""Build Interactive_Globe.blend.

    blender -b --factory-startup --python src/build_globe.py

Needs build/ from preprocess.py and the raw images in data/.
"""
import json
import math
import os
import sys

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
BUILD = os.path.join(ROOT, "build")
SRC = os.path.join(ROOT, "src")
OUT = os.path.join(ROOT, "Interactive_Globe.blend")

NLON, NLAT = 1024, 512           # terrain grid (≈0.35° per quad)

# ---------------------------------------------------------------------------
# clean slate
# ---------------------------------------------------------------------------
for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
for coll in (bpy.data.meshes, bpy.data.materials, bpy.data.cameras, bpy.data.lights, bpy.data.curves):
    for b in list(coll):
        coll.remove(b)
scene = bpy.context.scene
scene.name = "Globe"
for c in list(scene.collection.children):
    scene.collection.children.unlink(c)
    bpy.data.collections.remove(c)

# ---------------------------------------------------------------------------
# images + text datablocks
# ---------------------------------------------------------------------------

def load_img(path, name, cs):
    img = bpy.data.images.load(path, check_existing=False)
    img.name = name
    img.colorspace_settings.name = cs
    img.pack()
    return img


IMG = {
    "sat": load_img(os.path.join(DATA, "earth-blue-marble.jpg"), "earth-blue-marble.jpg", "sRGB"),
    "topo": load_img(os.path.join(DATA, "earth-topology.png"), "earth-topology.png", "Non-Color"),
    "pol": load_img(os.path.join(BUILD, "political.png"), "political.png", "sRGB"),
    "lines": load_img(os.path.join(BUILD, "lines.png"), "lines.png", "Non-Color"),
    "ids": load_img(os.path.join(BUILD, "ids.png"), "ids.png", "Non-Color"),
}

for t in list(bpy.data.texts):
    bpy.data.texts.remove(t)
txt_data = bpy.data.texts.new("globe_data.json")
with open(os.path.join(BUILD, "globe_data.json"), encoding="utf-8") as fh:
    txt_data.write(fh.read())
txt_ui = bpy.data.texts.new("globe_ui.py")
with open(os.path.join(SRC, "globe_ui.py"), encoding="utf-8") as fh:
    txt_ui.write(fh.read())
txt_ui.use_module = True
G = txt_ui.as_module()            # runs register()
R = G.R
D = G.data()

# ---------------------------------------------------------------------------
# collections + root
# ---------------------------------------------------------------------------

def new_coll(name, parent=None):
    c = bpy.data.collections.new(name)
    (parent or scene.collection).children.link(c)
    return c


C_GLOBE = new_coll("Globe")
C_LABELS = new_coll("Labels")
C_COUNTRY = new_coll("Country Names", C_LABELS)
C_CAPITAL = new_coll("Capitals", C_LABELS)
C_MOUNT = new_coll("Mountains", C_LABELS)
C_OCEAN = new_coll("Oceans & Seas", C_LABELS)
C_SEL = new_coll("Selection")
C_RIG = new_coll("Camera & Light")

root = bpy.data.objects.new("Globe", None)
root.empty_display_size = 0.5
C_GLOBE.objects.link(root)


def add(ob, coll, parent=True, select=False, shadow=True):
    coll.objects.link(ob)
    if parent:
        ob.parent = root
        ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.hide_select = not select
    if not shadow:
        ob.visible_shadow = False
    return ob


# ---------------------------------------------------------------------------
# materials
# ---------------------------------------------------------------------------

class NB:
    def __init__(self, mat):
        self.nt = mat.node_tree
        self.nt.nodes.clear()

    def node(self, t, x, y, **kw):
        n = self.nt.nodes.new(t)
        n.location = (x, y)
        for k, v in kw.items():
            setattr(n, k, v)
        return n

    def put(self, sock, v):
        if isinstance(v, bpy.types.NodeSocket):
            self.nt.links.new(v, sock)
        else:
            sock.default_value = v

    def val(self, name, v, x, y):
        n = self.node("ShaderNodeValue", x, y)
        n.name = n.label = name
        n.outputs[0].default_value = v
        return n.outputs[0]

    def math(self, op, a, b=None, x=0, y=0, clamp=False):
        n = self.node("ShaderNodeMath", x, y, operation=op, use_clamp=clamp)
        self.put(n.inputs[0], a)
        if b is not None:
            self.put(n.inputs[1], b)
        return n.outputs[0]

    def mix(self, fac, a, b, x=0, y=0):
        n = self.node("ShaderNodeMix", x, y)
        n.data_type = "RGBA"
        n.clamp_factor = True
        self.put(n.inputs[0], fac)
        self.put(n.inputs[6], a if not isinstance(a, tuple) or len(a) == 4 else (*a, 1.0))
        self.put(n.inputs[7], b if not isinstance(b, tuple) or len(b) == 4 else (*b, 1.0))
        return n.outputs[2]

    def maprange(self, v, a, b, x=0, y=0, smooth=True):
        n = self.node("ShaderNodeMapRange", x, y)
        if smooth:
            n.interpolation_type = "SMOOTHSTEP"
        n.clamp = True
        self.put(n.inputs["Value"], v)
        n.inputs["From Min"].default_value = a
        n.inputs["From Max"].default_value = b
        return n.outputs["Result"]

    def sep(self, color, x, y):
        n = self.node("ShaderNodeSeparateColor", x, y)
        self.put(n.inputs[0], color)
        return n.outputs


def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m


def emission_mat(name, color, strength=1.0):
    m = new_mat(name)
    nb = NB(m)
    em = nb.node("ShaderNodeEmission", 0, 0)
    em.name = "Emission"
    em.inputs["Color"].default_value = (*color, 1.0)
    em.inputs["Strength"].default_value = strength
    out = nb.node("ShaderNodeOutputMaterial", 250, 0)
    nb.put(out.inputs["Surface"], em.outputs[0])
    return m


def build_earth_material():
    m = new_mat("Earth")
    nb = NB(m)
    X = -2400
    tc = nb.node("ShaderNodeTexCoord", X, 0)
    uv = tc.outputs["UV"]

    def tex(img, y, interp="Linear"):
        n = nb.node("ShaderNodeTexImage", X + 250, y, image=img, interpolation=interp, extension="REPEAT")
        nb.put(n.inputs["Vector"], uv)
        return n.outputs["Color"]

    sat = tex(IMG["sat"], 600)
    pol = tex(IMG["pol"], 300)
    lines = nb.sep(tex(IMG["lines"], 0), X + 550, 0)
    ids = nb.sep(tex(IMG["ids"], -300, "Closest"), X + 550, -300)
    topo = nb.sep(tex(IMG["topo"], -600), X + 550, -600)
    satc = nb.sep(sat, X + 550, 800)
    elev = topo["Red"]

    s_pol = nb.val("STYLE_POL", 0.0, X + 500, 1200)
    s_ter = nb.val("STYLE_TERR", 0.0, X + 500, 1100)
    borders = nb.val("BORDERS", 1.0, X + 500, 1000)
    grat = nb.val("GRATICULE", 0.0, X + 500, 900)
    sel_a = nb.val("SEL_A", -10.0, X + 500, -900)
    sel_b = nb.val("SEL_B", -10.0, X + 500, -1000)
    hover = nb.val("HOVER", -10.0, X + 500, -1100)
    bump_s = nb.val("BUMP", 0.5, X + 500, -1200)

    x = X + 800
    styl = nb.math("ADD", s_pol, s_ter, x, 1150, clamp=True)
    id255 = nb.math("MULTIPLY", ids["Red"], 255.0, x, -300)
    ocean = nb.math("LESS_THAN", id255, 0.5, x + 180, -300)
    lake = lines["Blue"]

    # terrain colours: elevation ramp + real snow/ice from the satellite image
    ramp = nb.node("ShaderNodeValToRGB", x, -650)
    nb.put(ramp.inputs[0], elev)
    els = ramp.color_ramp.elements
    els[0].position, els[0].color = 0.0, (0.16, 0.36, 0.12, 1)
    els[1].position, els[1].color = 0.12, (0.36, 0.52, 0.20, 1)
    for pos, col in ((0.30, (0.72, 0.66, 0.34, 1)), (0.48, (0.55, 0.36, 0.18, 1)),
                     (0.66, (0.42, 0.30, 0.22, 1)), (0.82, (0.62, 0.58, 0.56, 1)), (0.93, (0.96, 0.96, 0.98, 1))):
        e = els.new(pos)
        e.color = col
    snow = nb.maprange(satc["Blue"], 0.33, 0.62, x, -900)
    terr = nb.mix(snow, ramp.outputs["Color"], (0.93, 0.95, 0.98, 1), x + 250, -700)

    xx = x + 500
    land = nb.mix(s_pol, sat, pol, xx, 500)
    land = nb.mix(s_ter, land, terr, xx + 200, 400)
    land = nb.mix(nb.math("MULTIPLY", lake, s_ter, xx + 200, 150), land, (0.28, 0.5, 0.72, 1), xx + 400, 350)

    lum = nb.node("ShaderNodeRGBToBW", xx, 0)
    nb.put(lum.inputs[0], sat)
    shelf = nb.maprange(lum.outputs[0], 0.004, 0.06, xx + 150, 0)
    oc_pol = nb.mix(shelf, (0.44, 0.64, 0.84, 1), (0.58, 0.77, 0.91, 1), xx + 350, 50)
    oc_ter = nb.mix(shelf, (0.02, 0.09, 0.26, 1), (0.10, 0.36, 0.56, 1), xx + 350, -150)
    oc = nb.mix(s_pol, sat, oc_pol, xx + 550, 0)
    oc = nb.mix(s_ter, oc, oc_ter, xx + 750, 0)
    base = nb.mix(ocean, land, oc, xx + 950, 250)

    # borders + coasts
    xb = xx + 1150
    bcol = nb.mix(styl, (0.97, 0.97, 0.97, 1), (0.20, 0.17, 0.17, 1), xb, 600)
    balpha = nb.math("MULTIPLY", nb.math("MULTIPLY", lines["Red"], borders, xb, 450), 0.85, xb + 180, 450)
    base = nb.mix(balpha, base, bcol, xb + 360, 300)
    calpha = nb.math("MULTIPLY", nb.math("MULTIPLY", lines["Green"], styl, xb, 200),
                     nb.math("MULTIPLY", borders, 0.6, xb, 100), xb + 180, 150)
    base = nb.mix(calpha, base, (0.13, 0.24, 0.38, 1), xb + 540, 250)

    # graticule every 15°
    sxyz = nb.node("ShaderNodeSeparateXYZ", xb, -250)
    nb.put(sxyz.inputs[0], uv)
    lu = nb.maprange(nb.math("ABSOLUTE", nb.math("SUBTRACT", nb.math("FRACT", nb.math(
        "MULTIPLY", sxyz.outputs["X"], 24.0, xb, -200), None, xb + 150, -200), 0.5, xb + 300, -200), None,
        xb + 450, -200), 0.488, 0.4975, xb + 600, -200)
    lv = nb.maprange(nb.math("ABSOLUTE", nb.math("SUBTRACT", nb.math("FRACT", nb.math(
        "MULTIPLY", sxyz.outputs["Y"], 12.0, xb, -400), None, xb + 150, -400), 0.5, xb + 300, -400), None,
        xb + 450, -400), 0.488, 0.4975, xb + 600, -400)
    g = nb.math("MULTIPLY", nb.math("MAXIMUM", lu, lv, xb + 780, -300), nb.math("MULTIPLY", grat, 0.6, xb + 780, -450),
                xb + 950, -300)
    gcol = nb.mix(styl, (0.85, 0.92, 1.0, 1), (0.22, 0.32, 0.48, 1), xb + 950, -500)
    base = nb.mix(g, base, gcol, xb + 1150, 100)

    # selection / hover highlight
    def is_id(v, y):
        return nb.math("LESS_THAN", nb.math("ABSOLUTE", nb.math("SUBTRACT", id255, v, xb, y), None, xb + 150, y), 0.5,
                       xb + 300, y)
    isA, isB, isH = is_id(sel_a, -700), is_id(sel_b, -850), is_id(hover, -1000)
    gold, cyan = (1.0, 0.55, 0.02, 1), (0.10, 0.72, 1.0, 1)
    # spotlight: when something is selected, dim the other countries a little
    anysel = nb.math("MAXIMUM", nb.math("GREATER_THAN", sel_a, 0.5, xb, -1600),
                     nb.math("GREATER_THAN", sel_b, 0.5, xb, -1700), xb + 150, -1650)
    notsel = nb.math("SUBTRACT", 1.0, nb.math("MAXIMUM", isA, isB, xb + 150, -1750), xb + 300, -1700, clamp=True)
    spot = nb.math("MULTIPLY", nb.math("MULTIPLY", anysel, notsel, xb + 450, -1650),
                   nb.math("MULTIPLY", nb.math("SUBTRACT", 1.0, ocean, xb + 300, -1850), 0.38, xb + 450, -1850),
                   xb + 600, -1700)
    dim = nb.node("ShaderNodeMix", xb + 1250, -200)
    dim.data_type = "RGBA"
    dim.blend_type = "MULTIPLY"
    dim.clamp_factor = True
    nb.put(dim.inputs[0], spot)
    nb.put(dim.inputs[6], base)
    dim.inputs[7].default_value = (0.45, 0.45, 0.5, 1)
    base = dim.outputs[2]
    base = nb.mix(nb.math("MULTIPLY", isA, 0.55, xb + 500, -700), base, gold, xb + 1350, 0)
    base = nb.mix(nb.math("MULTIPLY", isB, 0.5, xb + 500, -850), base, cyan, xb + 1550, 0)
    base = nb.mix(nb.math("MULTIPLY", isH, 0.25, xb + 500, -1000), base, (1, 1, 1, 1), xb + 1750, 0)
    emc = nb.mix(isB, gold, cyan, xb + 1550, -300)
    ems = nb.math("MULTIPLY", nb.math("ADD", isA, isB, xb + 1350, -450), 0.18, xb + 1550, -450)

    water = nb.math("MAXIMUM", ocean, lake, xb, -1200)
    rough = nb.math("SUBTRACT", 0.88, nb.math("MULTIPLY", water, 0.45, xb + 150, -1200), xb + 300, -1200)
    wspec = nb.math("MULTIPLY", water, nb.math("SUBTRACT", 0.45, nb.math("MULTIPLY", styl, 0.33, xb, -1450),
                                               xb + 150, -1450), xb + 150, -1350)
    spec = nb.math("ADD", 0.2, wspec, xb + 300, -1350)

    bump = nb.node("ShaderNodeBump", xb + 500, -1500)
    nb.put(bump.inputs["Strength"], bump_s)
    bump.inputs["Distance"].default_value = 0.03
    nb.put(bump.inputs["Height"], elev)

    bsdf = nb.node("ShaderNodeBsdfPrincipled", xb + 1950, -200)
    nb.put(bsdf.inputs["Base Color"], base)
    nb.put(bsdf.inputs["Roughness"], rough)
    nb.put(bsdf.inputs["Specular IOR Level"], spec)
    nb.put(bsdf.inputs["Normal"], bump.outputs["Normal"])
    nb.put(bsdf.inputs["Emission Color"], emc)
    nb.put(bsdf.inputs["Emission Strength"], ems)
    out = nb.node("ShaderNodeOutputMaterial", xb + 2250, -200)
    nb.put(out.inputs["Surface"], bsdf.outputs[0])
    return m


def build_atmosphere_material():
    m = new_mat("Atmosphere")
    nb = NB(m)
    lw = nb.node("ShaderNodeLayerWeight", -600, 0)
    lw.inputs["Blend"].default_value = 0.5
    rim = nb.math("POWER", lw.outputs["Facing"], 5.0, -400, 0)
    alpha = nb.math("MULTIPLY", rim, 0.95, -200, 0, clamp=True)
    em = nb.node("ShaderNodeEmission", -200, -200)
    em.inputs["Color"].default_value = (0.35, 0.62, 1.0, 1)
    em.inputs["Strength"].default_value = 1.7
    tr = nb.node("ShaderNodeBsdfTransparent", -200, 200)
    mx = nb.node("ShaderNodeMixShader", 50, 0)
    nb.put(mx.inputs[0], alpha)
    nb.put(mx.inputs[1], tr.outputs[0])
    nb.put(mx.inputs[2], em.outputs[0])
    out = nb.node("ShaderNodeOutputMaterial", 250, 0)
    nb.put(out.inputs["Surface"], mx.outputs[0])
    if hasattr(m, "surface_render_method"):
        m.surface_render_method = "BLENDED"
    else:
        m.blend_method = "BLEND"
    m.use_backface_culling = True
    return m


def build_world():
    w = bpy.data.worlds.new("Space")
    w.use_nodes = True
    nb = NB(w)
    tc = nb.node("ShaderNodeTexCoord", -1200, 0)
    vor = nb.node("ShaderNodeTexVoronoi", -950, 0)
    vor.voronoi_dimensions = "3D"
    vor.inputs["Scale"].default_value = 260.0
    nb.put(vor.inputs["Vector"], tc.outputs["Generated"])
    star = nb.maprange(vor.outputs["Distance"], 0.07, 0.0, -700, 0)
    bright = nb.math("POWER", nb.sep(vor.outputs["Color"], -700, -250)["Red"], 6.0, -500, -250)
    stars = nb.math("MULTIPLY", star, nb.math("MULTIPLY", bright, 3.0, -350, -250), -300, 0)
    space = nb.mix(stars, (0.0015, 0.0022, 0.0060, 1), (1.0, 0.97, 0.92, 1), -100, 0)
    lp = nb.node("ShaderNodeLightPath", -300, 300)
    col = nb.mix(lp.outputs["Is Camera Ray"], (0.50, 0.53, 0.58, 1), space, 100, 100)
    bg = nb.node("ShaderNodeBackground", 300, 100)
    nb.put(bg.inputs["Color"], col)
    bg.inputs["Strength"].default_value = 1.0
    out = nb.node("ShaderNodeOutputWorld", 500, 100)
    nb.put(out.inputs["Surface"], bg.outputs[0])
    return w


MAT_EARTH = build_earth_material()
MAT_ATM = build_atmosphere_material()
MAT_LBL = {k: emission_mat(k, c) for k, c in G.STYLE_LABEL_COLORS["SATELLITE"].items()}
MAT_SEL_A = emission_mat("Sel.A", (1.0, 0.72, 0.12), 3.0)
MAT_SEL_B = emission_mat("Sel.B", (0.15, 0.75, 1.0), 3.0)
MAT_ARC = emission_mat("Sel.Arc", (1.0, 0.28, 0.04), 2.5)
MAT_NEAR = emission_mat("Sel.Nearest", (1.0, 0.22, 0.62), 2.0)
MAT_ARCLBL = MAT_LBL["Label.Arc"]
MAT_CAPDOT = emission_mat("Marker.Capital", (1.0, 0.22, 0.16), 1.5)
MAT_PEAK = emission_mat("Marker.Peak", (1.0, 0.62, 0.30), 1.2)
scene.world = build_world()

# ---------------------------------------------------------------------------
# Earth mesh (lat/long grid with exact equirectangular UVs + per-vertex height)
# ---------------------------------------------------------------------------
print("building Earth mesh …")
rows = NLAT - 1
lat = 90.0 - np.arange(1, NLAT) * 180.0 / NLAT
lon = -180.0 + np.arange(NLON) * 360.0 / NLON
LA, LO = np.meshgrid(lat, lon, indexing="ij")
la, lo = np.radians(LA.ravel()), np.radians(LO.ravel())
dirs = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)
dirs = np.vstack([dirs, [[0, 0, 1], [0, 0, -1]]])
NP, SP = rows * NLON, rows * NLON + 1
H = np.concatenate([G.height01(LA.ravel(), LO.ravel()),
                    [G.height01(np.full(64, 89.6), np.linspace(-180, 180, 64)).mean(),
                     G.height01(np.full(64, -89.6), np.linspace(-180, 180, 64)).mean()]]).astype(np.float32)

I, J = np.meshgrid(np.arange(rows - 1), np.arange(NLON), indexing="ij")
I, J = I.ravel(), J.ravel()
J1 = (J + 1) % NLON
quads = np.stack([I * NLON + J, (I + 1) * NLON + J, (I + 1) * NLON + J1, I * NLON + J1], 1)
v_of = lambda i: (lat[i] + 90.0) / 180.0
qu = np.stack([J, J, J + 1, J + 1], 1) / NLON
qv = np.stack([v_of(I), v_of(I + 1), v_of(I + 1), v_of(I)], 1)

j = np.arange(NLON)
ntri = np.stack([np.full(NLON, NP), j, (j + 1) % NLON], 1)
stri = np.stack([np.full(NLON, SP), (rows - 1) * NLON + (j + 1) % NLON, (rows - 1) * NLON + j], 1)
ntu = np.stack([(j + 0.5) / NLON, j / NLON, (j + 1) / NLON], 1)
ntv = np.stack([np.ones(NLON), np.full(NLON, v_of(0)), np.full(NLON, v_of(0))], 1)
stu = np.stack([(j + 0.5) / NLON, (j + 1) / NLON, j / NLON], 1)
stv = np.stack([np.zeros(NLON), np.full(NLON, v_of(rows - 1)), np.full(NLON, v_of(rows - 1))], 1)

loops = np.concatenate([quads.ravel(), ntri.ravel(), stri.ravel()]).astype(np.int32)
sizes = np.concatenate([np.full(len(quads), 4), np.full(NLON * 2, 3)])
starts = np.concatenate([[0], np.cumsum(sizes)[:-1]]).astype(np.int32)
uvs = np.stack([np.concatenate([qu.ravel(), ntu.ravel(), stu.ravel()]),
                np.concatenate([qv.ravel(), ntv.ravel(), stv.ravel()])], 1).astype(np.float32)

me = bpy.data.meshes.new("Earth")
me.vertices.add(len(dirs))
me.vertices.foreach_set("co", (dirs * R).astype(np.float32).ravel())
me.loops.add(len(loops))
me.loops.foreach_set("vertex_index", loops)
me.polygons.add(len(sizes))
me.polygons.foreach_set("loop_start", starts)
try:
    me.polygons.foreach_set("loop_total", sizes.astype(np.int32))
except Exception:
    pass
me.update(calc_edges=True)
uvl = me.uv_layers.new(name="UVMap")
uvl.data.foreach_set("uv", uvs.ravel())
me.attributes.new("height", "FLOAT", "POINT").data.foreach_set("value", H)
if hasattr(me, "shade_smooth"):
    me.shade_smooth()
else:
    me.polygons.foreach_set("use_smooth", np.ones(len(sizes), bool))
me.materials.append(MAT_EARTH)
bad = me.validate(verbose=False)
print("Earth mesh:", len(me.vertices), "verts", len(me.polygons), "faces", "validate fixed:", bad)
earth = add(bpy.data.objects.new("Earth", me), C_GLOBE)

# atmosphere shell
bm = bmesh.new()
bmesh.ops.create_uvsphere(bm, u_segments=128, v_segments=64, radius=R * 1.028)
am = bpy.data.meshes.new("Atmosphere")
bm.to_mesh(am)
bm.free()
if hasattr(am, "shade_smooth"):
    am.shade_smooth()
am.materials.append(MAT_ATM)
add(bpy.data.objects.new("Atmosphere", am), C_GLOBE, shadow=False)

# ---------------------------------------------------------------------------
# labels
# ---------------------------------------------------------------------------
DEG = math.pi / 180 * R          # Blender units per degree of arc


def make_text(name, body, size, coll, mat, kind, lat, lon, rank, angle=0.0, lift=0.03,
              align="CENTER", shear=0.0, spacing=1.0, offset_x=0.0):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.align_x = align
    cu.align_y = "CENTER"
    cu.shear = shear
    cu.space_character = spacing
    cu.offset_x = offset_x
    cu.materials.append(mat)
    ob = add(bpy.data.objects.new(name, cu), coll, shadow=False)
    half_w = (0.56 * size * len(body) * spacing + abs(offset_x)) / 2 / DEG
    if align == "LEFT":
        half_w *= 2
    ob["g_kind"] = kind
    ob["g_lat"] = float(lat)
    ob["g_lon"] = float(lon)
    ob["g_rank"] = int(rank)
    ob["g_angle"] = float(angle)
    ob["g_lift"] = float(lift)
    ob["g_h"] = G.height_max(lat, lon, min(6.0, max(0.25, half_w)))
    return ob


def country_rank(c):
    ml = c["min_label"]
    return 0 if ml <= 3 else 1 if ml <= 4 else 2 if ml <= 5 else 3 if ml <= 6 else 4


print("labels …")
for c in D["countries"]:
    lat_, lon_ = c["label"]
    x0, y0, x1, y1 = c["bbox_main"]
    wid = max(0.3, (x1 - x0)) * max(0.2, math.cos(math.radians(lat_))) * DEG
    hei = max(0.3, (y1 - y0)) * DEG
    nm = c["name"]
    size = min(wid * 1.1 / (0.56 * len(nm)), hei * 0.5)
    rank = country_rank(c)
    size = max(0.05 if rank >= 3 else 0.07, min(0.58, size))
    if rank == 0:
        size = max(size, 0.2)
    make_text(f"L.C.{c['id']}", nm, size, C_COUNTRY, MAT_LBL["Label.Country"], "country", lat_, lon_, rank)

    if c["capital"]:
        clat, clon = c["capital_ll"]
        csize = 0.085 if rank <= 1 else 0.068
        make_text(f"L.K.{c['id']}", c["capital"], csize, C_CAPITAL, MAT_LBL["Label.Capital"], "capital",
                  clat, clon, min(4, rank + 1), align="LEFT", offset_x=0.05)

for i, p in enumerate(D["peaks"]):
    make_text(f"L.P.{i}", f'{p["name"]} {p["elev"]:,} m', 0.075 if p["rank"] == 1 else 0.062, C_MOUNT,
              MAT_LBL["Label.Mountain"], "peak", p["ll"][0], p["ll"][1], 2 if p["rank"] == 1 else 3,
              align="LEFT", offset_x=0.06, lift=0.05)
for i, r in enumerate(D["ranges"]):
    make_text(f"L.R.{i}", r["name"], r["size"], C_MOUNT, MAT_LBL["Label.Mountain"], "range",
              r["lat"], r["lon"], min(4, r["rank"] + 1), angle=r["angle"], shear=0.2, spacing=1.15, lift=0.06)
for i, o in enumerate(D["oceans"]):
    make_text(f"L.O.{i}", o["name"], o["size"], C_OCEAN, MAT_LBL["Label.Ocean"], "ocean",
              o["lat"], o["lon"], o["rank"], angle=o["angle"], shear=0.22, spacing=1.25 if o["rank"] == 0 else 1.05,
              lift=0.02)

# markers (rebuilt by the UI whenever the terrain height changes)
for name, coll, mat in (("Capital Markers", C_CAPITAL, MAT_CAPDOT), ("Peak Markers", C_MOUNT, MAT_PEAK)):
    m = bpy.data.meshes.new(name)
    m.materials.append(mat)
    add(bpy.data.objects.new(name, m), coll, shadow=False)

# ---------------------------------------------------------------------------
# selection helpers (outlines, pins, arcs, labels)
# ---------------------------------------------------------------------------

def make_curve(name, mat, bevel):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = bevel
    cu.bevel_resolution = 2
    cu.use_fill_caps = True
    cu.materials.append(mat)
    ob = add(bpy.data.objects.new(name, cu), C_SEL, shadow=False)
    ob.hide_viewport = ob.hide_render = True
    return ob


make_curve("Sel.OutlineA", MAT_SEL_A, 0.014)
make_curve("Sel.OutlineB", MAT_SEL_B, 0.014)
make_curve("Sel.Arc", MAT_ARC, 0.022)
make_curve("Sel.Nearest", MAT_NEAR, 0.008)


def make_pin(name, mat):
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, segments=16, radius1=0.0, radius2=0.035, depth=0.32,
                          matrix=Matrix.Translation((0, 0, 0.16)))
    bmesh.ops.create_uvsphere(bm, u_segments=24, v_segments=12, radius=0.075,
                              matrix=Matrix.Translation((0, 0, 0.36)))
    m = bpy.data.meshes.new(name)
    bm.to_mesh(m)
    bm.free()
    if hasattr(m, "shade_smooth"):
        m.shade_smooth()
    m.materials.append(mat)
    ob = add(bpy.data.objects.new(name, m), C_SEL, shadow=False)
    ob.hide_viewport = ob.hide_render = True


make_pin("Sel.PinA", MAT_SEL_A)
make_pin("Sel.PinB", MAT_SEL_B)


def make_free_text(name, mat):
    cu = bpy.data.curves.new(name, "FONT")
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.materials.append(mat)
    ob = add(bpy.data.objects.new(name, cu), C_SEL, shadow=False)
    ob.hide_viewport = ob.hide_render = True


make_free_text("Sel.ArcLabel", MAT_ARCLBL)
for i in range(12):
    make_free_text(f"Sel.Near.{i}", MAT_ARCLBL)

# ---------------------------------------------------------------------------
# light, camera, render settings
# ---------------------------------------------------------------------------
sun_data = bpy.data.lights.new("Sun", "SUN")
sun_data.energy = 3.4
sun_data.angle = math.radians(2.5)
sun_data.color = (1.0, 0.97, 0.92)
sun = bpy.data.objects.new("Sun", sun_data)
add(sun, C_RIG, parent=False)

cam_data = bpy.data.cameras.new("Camera")
cam_data.lens = 50
cam_data.clip_start = 0.1
cam_data.clip_end = 500
cam = bpy.data.objects.new("Camera", cam_data)
add(cam, C_RIG, parent=False)
scene.camera = cam

HOME_DIST = 37.0
home_dir = G.ll2vec(22.0, 25.0)
home_q = G.view_rotation_for(home_dir)
cam.rotation_mode = "QUATERNION"
cam.rotation_quaternion = home_q
cam.location = home_dir * HOME_DIST
sun.rotation_mode = "QUATERNION"
sun.rotation_quaternion = home_q @ Vector((-0.45, 0.55, 0.75)).normalized().to_track_quat("Z", "Y")

scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 1920
scene.render.resolution_y = 1080
scene.eevee.taa_render_samples = 32
scene.eevee.use_shadows = True
try:
    scene.view_settings.view_transform = "Standard"
except TypeError:
    print("could not set Standard view transform")
scene.render.film_transparent = False

# ---------------------------------------------------------------------------
# initial state via the UI module
# ---------------------------------------------------------------------------
G._ensure_country_list(scene)
scene.globe_map_style = "SATELLITE"
scene.globe_terrain = 14.0
G.apply_style(scene)
G.apply_layers(scene)
G.apply_terrain(scene)
G.apply_lod(scene, G.lod_level_for_distance(HOME_DIST))
G.apply_zoom(scene, HOME_DIST - R, force=True)

# ---------------------------------------------------------------------------
# viewport set-up
# ---------------------------------------------------------------------------
for scr in bpy.data.screens:
    for area in scr.areas:
        if area.type != "VIEW_3D":
            continue
        sp = area.spaces.active
        sh = sp.shading
        sh.type = "MATERIAL"
        sh.use_scene_world = True
        sh.use_scene_lights = True
        ov = sp.overlay
        for attr in ("show_floor", "show_axis_x", "show_axis_y", "show_axis_z", "show_cursor", "show_text",
                     "show_extras", "show_relationship_lines", "show_outline_selected", "show_object_origins",
                     "show_stats"):
            if hasattr(ov, attr):
                setattr(ov, attr, False)
        sp.show_region_ui = True
        sp.show_region_toolbar = False
        sp.clip_start = 0.05
        sp.clip_end = 1000
        sp.lens = 50
        rv = sp.region_3d
        rv.view_perspective = "PERSP"
        rv.view_location = (0, 0, 0)
        rv.view_rotation = home_q
        rv.view_distance = HOME_DIST

# keep only the Layout workspace tidy: nothing else needs changing
bpy.ops.wm.save_as_mainfile(filepath=OUT, compress=True)
print("SAVED", OUT, os.path.getsize(OUT) // 1024, "KB")
