# Interactive Globe — runtime UI for Blender 4.2+ / 5.x
#
# This script is stored inside Interactive_Globe.blend (Text editor → "globe_ui.py",
# "Register" ticked) so it runs when the file opens with Python auto-run allowed.
#
#   • Click a country  → Country A (gold)          • Shift+click → Country B (cyan)
#   • Drag             → rotate the globe           • Scroll       → zoom
#   • M  map style     • F fly to selection         • C clear      • Esc  leave globe mode
#   • Sidebar (N) → "Globe" tab: search, distances, layers, terrain height, spin …

import json
import math
import time

import bpy
import blf
import gpu
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import (BoolProperty, CollectionProperty, EnumProperty, FloatProperty,
                       IntProperty, StringProperty)
from bpy_extras import view3d_utils
from bpy_extras.io_utils import ExportHelper
from gpu_extras.batch import batch_for_shader
from mathutils import Matrix, Quaternion, Vector

R = 10.0                                   # globe radius in Blender units
EARTH_KM = 6371.0088
REAL_K = (8.848 / EARTH_KM) * R / 0.95     # units per topology unit at 1× (Everest ≈ 0.95)
NS = bpy.app.driver_namespace              # survives module re-execution
_cache = {}

STYLE_LABEL_COLORS = {
    "SATELLITE": {"Label.Country": (0.97, 0.97, 0.97), "Label.Capital": (1.0, 0.86, 0.45),
                  "Label.Mountain": (1.0, 0.86, 0.68), "Label.Ocean": (0.62, 0.82, 1.0),
                  "Label.Arc": (1.0, 0.93, 0.80)},
    "POLITICAL": {"Label.Country": (0.05, 0.05, 0.07), "Label.Capital": (0.42, 0.03, 0.03),
                  "Label.Mountain": (0.33, 0.18, 0.06), "Label.Ocean": (0.08, 0.22, 0.45),
                  "Label.Arc": (0.42, 0.04, 0.0)},
    "TERRAIN":   {"Label.Country": (0.04, 0.04, 0.05), "Label.Capital": (0.45, 0.02, 0.02),
                  "Label.Mountain": (0.28, 0.12, 0.02), "Label.Ocean": (0.82, 0.92, 1.0),
                  "Label.Arc": (0.36, 0.02, 0.0)},
}


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def data():
    d = _cache.get("data")
    if d is None:
        txt = bpy.data.texts.get("globe_data.json")
        if txt is None:
            return None
        d = json.loads(txt.as_string())
        d["by_id"] = {c["id"]: c for c in d["countries"]}
        d["by_long"] = {c["long"]: c for c in d["countries"]}
        d["with_cap"] = [c for c in d["countries"] if c["capital"]]
        _cache["data"] = d
    return d


def country(name):
    d = data()
    return d["by_long"].get(name) if (d and name) else None


def topo():
    t = _cache.get("topo")
    if t is None:
        img = bpy.data.images.get("earth-topology.png")
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        t = px.reshape(h, w, 4)[:, :, 0].copy()
        _cache["topo"] = t
    return t


def ids_map():
    a = _cache.get("ids")
    if a is None:
        img = bpy.data.images.get("ids.png")
        w, h = img.size
        px = np.empty(w * h * 4, np.float32)
        img.pixels.foreach_get(px)
        a = np.rint(px.reshape(h, w, 4)[:, :, 0] * 255).astype(np.uint8)
        _cache["ids"] = a
    return a


def height01(lat, lon):
    """Bilinear topology sample (0..1). Accepts scalars or numpy arrays."""
    t = topo()
    h, w = t.shape
    lat = np.asarray(lat, np.float64)
    lon = np.asarray(lon, np.float64)
    x = (lon + 180.0) / 360.0 * w - 0.5
    y = np.clip((lat + 90.0) / 180.0 * h - 0.5, 0, h - 1.0001)
    x0 = np.floor(x).astype(np.int64)
    y0 = np.floor(y).astype(np.int64)
    fx, fy = x - x0, y - y0
    x0 %= w
    x1 = (x0 + 1) % w
    y1 = np.minimum(y0 + 1, h - 1)
    v = (t[y0, x0] * (1 - fx) * (1 - fy) + t[y0, x1] * fx * (1 - fy) +
         t[y1, x0] * (1 - fx) * fy + t[y1, x1] * fx * fy)
    return v if v.ndim else float(v)


def height_max(lat, lon, rad_deg):
    """Highest terrain within rad_deg of a point — keeps flat labels above mountains."""
    k = np.linspace(-1, 1, 7)
    la = lat + k[:, None] * rad_deg + 0 * k[None, :]
    lo = lon + k[None, :] * rad_deg / max(0.2, math.cos(math.radians(lat))) + 0 * k[:, None]
    return float(np.max(height01(np.clip(la, -90, 90), lo)))


def exag_units(scene):
    return scene.globe_terrain * REAL_K


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def ll2vec(lat, lon):
    la, lo = math.radians(lat), math.radians(lon)
    return Vector((math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)))


def vec2ll(v):
    v = v.normalized()
    return math.degrees(math.asin(max(-1.0, min(1.0, v.z)))), math.degrees(math.atan2(v.y, v.x))


def tangent_frame(lat, lon, angle_deg=0.0):
    n = ll2vec(lat, lon)
    lo = math.radians(lon)
    e = Vector((-math.sin(lo), math.cos(lo), 0.0))
    north = n.cross(e)
    a = math.radians(angle_deg)
    X = e * math.cos(a) + north * math.sin(a)
    Y = -e * math.sin(a) + north * math.cos(a)
    return n, X, Y


def frame_matrix(lat, lon, radius, angle_deg=0.0, scale=1.0):
    n, X, Y = tangent_frame(lat, lon, angle_deg)
    p = n * radius
    X, Y, Z = X * scale, Y * scale, n * scale
    return Matrix(((X.x, Y.x, Z.x, p.x), (X.y, Y.y, Z.y, p.y), (X.z, Y.z, Z.z, p.z), (0, 0, 0, 1)))


def haversine_km(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    h = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_KM * math.asin(min(1.0, math.sqrt(h)))


def bearing_deg(a, b):
    p1, p2 = math.radians(a[0]), math.radians(b[0])
    dl = math.radians(b[1] - a[1])
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360) % 360


def compass(b):
    return ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"][int((b + 11.25) // 22.5) % 16]


def slerp_points(a_ll, b_ll, n):
    a, b = ll2vec(*a_ll), ll2vec(*b_ll)
    om = math.acos(max(-1.0, min(1.0, a.dot(b))))
    pts = []
    for i in range(n + 1):
        t = i / n
        if om < 1e-6:
            v = a.copy()
        else:
            v = (a * math.sin((1 - t) * om) + b * math.sin(t * om)) / math.sin(om)
        pts.append(v.normalized())
    return pts, om


def set_curve(cu, polylines, cyclic=False):
    cu.splines.clear()
    for pts in polylines:
        if len(pts) < 2:
            continue
        sp = cu.splines.new("POLY")
        sp.points.add(len(pts) - 1)
        flat = []
        for p in pts:
            flat.extend((p[0], p[1], p[2], 1.0))
        sp.points.foreach_set("co", flat)
        sp.use_cyclic_u = cyclic


def fmt_int(n):
    return f"{int(round(n)):,}"


def fmt_pop(n):
    if not n:
        return "—"
    if n >= 1e9:
        return f"{n / 1e9:.2f} billion"
    if n >= 1e6:
        return f"{n / 1e6:.1f} million"
    if n >= 1e3:
        return f"{n / 1e3:.0f} thousand"
    return str(int(n))


def fmt_gdp(musd):
    if not musd or musd <= 0:
        return "—"
    if musd >= 1e6:
        return f"${musd / 1e6:.2f} trillion"
    if musd >= 1e3:
        return f"${musd / 1e3:.1f} billion"
    return f"${musd:.0f} million"


def flight_time(km):
    hrs = km / 850.0 + 0.5
    h = int(hrs)
    m = int(round((hrs - h) * 60 / 5) * 5)
    if m == 60:
        h, m = h + 1, 0
    return f"{h} h {m:02d} min"


# ---------------------------------------------------------------------------
# scene updates
# ---------------------------------------------------------------------------

def earth_mat():
    return bpy.data.materials.get("Earth")


def set_node_value(name, value):
    m = earth_mat()
    if m and m.node_tree:
        nd = m.node_tree.nodes.get(name)
        if nd and abs(nd.outputs[0].default_value - value) > 1e-6:
            nd.outputs[0].default_value = value


def redraw_views():
    wm = bpy.context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type in {"VIEW_3D"}:
                area.tag_redraw()


def apply_terrain(scene):
    ob = bpy.data.objects.get("Earth")
    if ob is None:
        return
    me = ob.data
    n = len(me.vertices)
    co = np.empty(n * 3, np.float32)
    me.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3)
    dirs = co / np.linalg.norm(co, axis=1)[:, None]
    h = np.empty(n, np.float32)
    me.attributes["height"].data.foreach_get("value", h)
    co = dirs * (R + h * exag_units(scene))[:, None]
    me.vertices.foreach_set("co", co.ravel())
    me.update()
    set_node_value("BUMP", 0.15 + min(0.6, scene.globe_terrain / 40.0))
    place_all_labels(scene)
    rebuild_markers(scene)
    refresh_selection(scene, fly=None)


def zoom_cap():
    """Largest text size (world units) that still looks sensible at the current zoom."""
    return _cache.get("zoom_cap", 10.0)


def label_factor(ob, lscale, cap):
    size = ob.data.size if ob.type == "FONT" else 1.0
    return lscale * min(1.0, cap / max(size, 1e-4))


def place_label(ob, exu, lscale):
    lat, lon = ob["g_lat"], ob["g_lon"]
    r = R + ob.get("g_h", 0.0) * exu + ob.get("g_lift", 0.03) + exu * 0.04
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = frame_matrix(lat, lon, r, ob.get("g_angle", 0.0), label_factor(ob, lscale, zoom_cap()))


SEL_TEXTS = ["Sel.ArcLabel"] + [f"Sel.Near.{i}" for i in range(12)]
SEL_CURVES = (("Sel.OutlineA", 0.0014, 0.003, 0.05), ("Sel.OutlineB", 0.0014, 0.003, 0.05),
              ("Sel.Arc", 0.0022, 0.005, 0.07), ("Sel.Nearest", 0.0009, 0.002, 0.03))


def pin_scale():
    return _cache.get("pin_scale", 1.0)


def apply_zoom(scene, alt, force=False):
    """Shrink big labels, outlines and pins as you zoom in (like an online map)."""
    alt = max(0.3, alt)
    key = round(math.log(alt) * 14)
    if not force and _cache.get("zoom_key") == key:
        return
    _cache["zoom_key"] = key
    cap = max(0.05, 0.05 * alt)
    _cache["zoom_cap"] = cap
    _cache["alt"] = alt
    _cache["pin_scale"] = min(1.1, max(0.2, alt / 9.0))
    ls = scene.globe_label_scale
    for ob in label_objects():
        f = label_factor(ob, ls, cap)
        ob.scale = (f, f, f)
    for name in SEL_TEXTS:
        ob = bpy.data.objects.get(name)
        if ob and ob.data.size > 0:
            f = min(1.0, cap / ob.data.size)
            ob.scale = (f, f, f)
    for name, k, lo, hi in SEL_CURVES:
        ob = bpy.data.objects.get(name)
        if ob:
            ob.data.bevel_depth = min(hi, max(lo, k * alt))
    for name in ("Sel.PinA", "Sel.PinB"):
        ob = bpy.data.objects.get(name)
        if ob:
            p = pin_scale()
            ob.scale = (p, p, p)


def label_objects():
    return [o for o in bpy.data.objects if "g_kind" in o]


def place_all_labels(scene):
    exu = exag_units(scene)
    s = scene.globe_label_scale
    for ob in label_objects():
        place_label(ob, exu, s)


def _marker_mesh(me, pts, shape, size, exu, lift):
    """pts: list of (lat, lon). shape: 'dot' (flat 10-gon disc) or 'peak' (pyramid)."""
    verts, faces = [], []
    if pts:
        lats = np.array([p[0] for p in pts])
        lons = np.array([p[1] for p in pts])
        hs = np.atleast_1d(height01(lats, lons))
    for i, (lat, lon) in enumerate(pts):
        n, X, Y = tangent_frame(lat, lon)
        base = n * (R + hs[i] * exu + lift + exu * 0.03)
        b = len(verts)
        if shape == "dot":
            k = 10
            verts.append(base + n * 0.002)
            for j in range(k):
                a = 2 * math.pi * j / k
                verts.append(base + (X * math.cos(a) + Y * math.sin(a)) * size)
            for j in range(k):
                faces.append((b, b + 1 + j, b + 1 + (j + 1) % k))
        else:
            k = 3
            verts.append(base + n * size * 2.2)
            for j in range(k):
                a = 2 * math.pi * j / k + math.pi / 2
                verts.append(base + (X * math.cos(a) + Y * math.sin(a)) * size)
            for j in range(k):
                faces.append((b, b + 1 + j, b + 1 + (j + 1) % k))
            faces.append((b + 3, b + 2, b + 1))
    me.clear_geometry()
    me.from_pydata([tuple(v) for v in verts], [], faces)
    me.update()


def rebuild_markers(scene):
    d = data()
    exu = exag_units(scene)
    ob = bpy.data.objects.get("Capital Markers")
    if ob:
        _marker_mesh(ob.data, [tuple(c["capital_ll"]) for c in d["with_cap"]], "dot", 0.03, exu, 0.02)
    ob = bpy.data.objects.get("Peak Markers")
    if ob:
        _marker_mesh(ob.data, [tuple(p["ll"]) for p in d["peaks"]], "peak", 0.035, exu, 0.0)


# ---- selection -------------------------------------------------------------

def _outline_polylines(c, exu):
    d = data()
    rings = d["outlines"].get(str(c["id"]), [])
    out = []
    for ring in rings:
        pts = []
        for k in range(len(ring) - 1):
            lo0, la0 = ring[k]
            lo1, la1 = ring[k + 1]
            seg = max(abs(lo1 - lo0), abs(la1 - la0))
            steps = max(1, int(seg / 0.5))
            for s in range(steps):
                t = s / steps
                pts.append((la0 + (la1 - la0) * t, lo0 + (lo1 - lo0) * t))
        if len(pts) < 3:
            continue
        arr = np.array(pts)
        hs = height01(arr[:, 0], arr[:, 1])
        la = np.radians(arr[:, 0])
        lo = np.radians(arr[:, 1])
        rr = R + hs * exu + 0.025 + exu * 0.06
        xyz = np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1) * rr[:, None]
        out.append(xyz.tolist())
    return out


def _update_outline(obname, c, exu):
    ob = bpy.data.objects.get(obname)
    if ob is None:
        return
    if c is None:
        set_curve(ob.data, [])
        ob.hide_viewport = ob.hide_render = True
        return
    set_curve(ob.data, _outline_polylines(c, exu), cyclic=True)
    ob.hide_viewport = ob.hide_render = False


def _update_pin(obname, c, exu):
    ob = bpy.data.objects.get(obname)
    if ob is None:
        return
    if c is None or not c["capital_ll"]:
        ob.hide_viewport = ob.hide_render = True
        return
    lat, lon = c["capital_ll"]
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = frame_matrix(lat, lon, R + height01(lat, lon) * exu + exu * 0.03, 0, pin_scale())
    ob.hide_viewport = ob.hide_render = False


def _arc_points(a_ll, b_ll, exu, peak_scale=1.0, n=96):
    pts, om = slerp_points(a_ll, b_ll, n)
    ha = height01(*a_ll) * exu
    hb = height01(*b_ll) * exu
    peak = (0.12 + om * 1.15) * peak_scale
    out = []
    for i, v in enumerate(pts):
        t = i / n
        r = R + ha * (1 - t) + hb * t + 0.04 + exu * 0.04 + peak * math.sin(math.pi * t)
        out.append(tuple(v * r))
    return out, om, peak


def _place_arc_label(ob, text, a_ll, b_ll, om, peak, size, exu, horizontal=False):
    pts, _ = slerp_points(a_ll, b_ll, 2)
    mid = pts[1]
    lat, lon = vec2ll(mid)
    n, e, north = tangent_frame(lat, lon)
    travel = (pts[2] - pts[0])
    ang = math.degrees(math.atan2(travel.dot(north), travel.dot(e)))
    if ang > 90:
        ang -= 180
    elif ang < -90:
        ang += 180
    if horizontal:
        ang = 0.0
    ob.data.body = text
    ob.data.size = size
    r = R + peak + 0.06 + exu * 0.05 + size * 0.6
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_basis = frame_matrix(lat, lon, r, ang, min(1.0, zoom_cap() / size))
    ob.hide_viewport = ob.hide_render = False


def nearest_to(c, n):
    d = data()
    if not c or not c["capital_ll"]:
        return []
    res = []
    for o in d["with_cap"]:
        if o["id"] == c["id"]:
            continue
        res.append((haversine_km(c["capital_ll"], o["capital_ll"]), o))
    res.sort(key=lambda t: t[0])
    return res[:n]


def selection_info(scene):
    A, B = country(scene.globe_country_a), country(scene.globe_country_b)
    info = {"A": A, "B": B}
    if A and B:
        if A["capital_ll"] and B["capital_ll"]:
            km = haversine_km(A["capital_ll"], B["capital_ll"])
            br = bearing_deg(A["capital_ll"], B["capital_ll"])
            info["cap_km"] = km
            info["bearing"] = br
        info["ctr_km"] = haversine_km(A["center"], B["center"])
        info["neighbours"] = B["long"] in A.get("neighbours", [])
    return info


def refresh_selection(scene, fly=None):
    d = data()
    if d is None:
        return
    exu = exag_units(scene)
    A, B = country(scene.globe_country_a), country(scene.globe_country_b)
    set_node_value("SEL_A", A["id"] if A else -10)
    set_node_value("SEL_B", B["id"] if B else -10)
    _update_outline("Sel.OutlineA", A, exu)
    _update_outline("Sel.OutlineB", B, exu)
    _update_pin("Sel.PinA", A, exu)
    _update_pin("Sel.PinB", B, exu)

    arc = bpy.data.objects.get("Sel.Arc")
    lab = bpy.data.objects.get("Sel.ArcLabel")
    if arc and lab:
        if A and B and A["capital_ll"] and B["capital_ll"] and A["id"] != B["id"]:
            pts, om, peak = _arc_points(A["capital_ll"], B["capital_ll"], exu)
            set_curve(arc.data, [pts])
            arc.hide_viewport = arc.hide_render = False
            km = haversine_km(A["capital_ll"], B["capital_ll"])
            size = max(0.08, min(0.3, 0.07 + om * 0.18))
            _place_arc_label(lab, f'{A["capital"]} – {B["capital"]}:  {fmt_int(km)} km  ({fmt_int(km * 0.621371)} mi)',
                             A["capital_ll"], B["capital_ll"], om, peak, size, exu)
        else:
            set_curve(arc.data, [])
            arc.hide_viewport = arc.hide_render = True
            lab.hide_viewport = lab.hide_render = True

    # arcs to the N nearest capitals
    near_ob = bpy.data.objects.get("Sel.Nearest")
    nn = scene.globe_nearest_n if A else 0
    near = nearest_to(A, nn) if nn else []
    if near_ob:
        lines = []
        for i, (km, o) in enumerate(near):
            pts, om, peak = _arc_points(A["capital_ll"], o["capital_ll"], exu, 0.6, 48)
            lines.append(pts)
            lab_i = bpy.data.objects.get(f"Sel.Near.{i}")
            if lab_i:
                _place_arc_label(lab_i, f'{o["name"]} {fmt_int(km)} km', A["capital_ll"], o["capital_ll"],
                                 om, peak * 0.6, max(0.09, min(0.2, 0.07 + om * 0.25)), exu, horizontal=True)
        set_curve(near_ob.data, lines)
        near_ob.hide_viewport = near_ob.hide_render = not lines
    for i in range(len(near), 12):
        lab_i = bpy.data.objects.get(f"Sel.Near.{i}")
        if lab_i:
            lab_i.hide_viewport = lab_i.hide_render = True

    _cache["info"] = selection_info(scene)
    redraw_views()
    if fly == "A" and A:
        fly_to_country(A)
    elif fly == "B" and B:
        if A and A["capital_ll"] and B["capital_ll"]:
            fly_to_pair(A, B)
        else:
            fly_to_country(B)


# ---- styles / layers ---------------------------------------------------------

def apply_style(scene):
    st = scene.globe_map_style
    set_node_value("STYLE_POL", 1.0 if st == "POLITICAL" else 0.0)
    set_node_value("STYLE_TERR", 1.0 if st == "TERRAIN" else 0.0)
    for mname, col in STYLE_LABEL_COLORS[st].items():
        m = bpy.data.materials.get(mname)
        if m and m.node_tree:
            em = m.node_tree.nodes.get("Emission")
            if em:
                em.inputs["Color"].default_value = (*col, 1.0)
    redraw_views()


LAYER_COLLECTIONS = {
    "globe_show_country_labels": "Country Names",
    "globe_show_capitals": "Capitals",
    "globe_show_mountains": "Mountains",
    "globe_show_oceans": "Oceans & Seas",
}


def apply_layers(scene):
    for prop, cname in LAYER_COLLECTIONS.items():
        col = bpy.data.collections.get(cname)
        if col:
            hide = not getattr(scene, prop)
            col.hide_viewport = hide
            col.hide_render = hide
    set_node_value("BORDERS", 1.0 if scene.globe_show_borders else 0.0)
    set_node_value("GRATICULE", 1.0 if scene.globe_show_graticule else 0.0)
    atm = bpy.data.objects.get("Atmosphere")
    if atm:
        atm.hide_viewport = atm.hide_render = not scene.globe_show_atmosphere
    redraw_views()


def lod_level_for_distance(dist):
    alt = dist - R
    if alt > 20:
        return 0
    if alt > 13:
        return 1
    if alt > 8:
        return 2
    if alt > 4.5:
        return 3
    return 4


def apply_lod(scene, level):
    if not scene.globe_auto_lod:
        level = 99
    if _cache.get("lod") == level:
        return
    _cache["lod"] = level
    for ob in label_objects():
        hide = ob["g_rank"] > level
        if ob.hide_viewport != hide:
            ob.hide_viewport = hide
            ob.hide_render = hide


# ---------------------------------------------------------------------------
# view helpers: main 3D view, fly-to animation, orbit
# ---------------------------------------------------------------------------

def main_view():
    best = None
    wm = bpy.context.window_manager
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                sz = area.width * area.height
                if best is None or sz > best[0]:
                    best = (sz, area)
    if best is None:
        return None, None
    area = best[1]
    return area, area.spaces.active.region_3d


def globe_root():
    return bpy.data.objects.get("Globe")


def view_rotation_for(dir_world, prev=None):
    z = dir_world.normalized()
    up = Vector((0, 0, 1))
    y = up - z * z.dot(up)
    if y.length < 1e-4:
        y = (prev @ Vector((0, 1, 0))) if prev else Vector((0, 1, 0))
        y = y - z * z.dot(y)
    y.normalize()
    x = y.cross(z)
    return Matrix((x, y, z)).transposed().to_quaternion()


def fly_to(dir_local, altitude, duration=1.2):
    area, rv3d = main_view()
    root = globe_root()
    if rv3d is None or root is None:
        return
    dir_world = (root.matrix_world.to_3x3() @ dir_local).normalized()
    if rv3d.view_perspective == "CAMERA":
        rv3d.view_perspective = "PERSP"
    NS["globe_anim"] = {
        "t0": time.time(), "dur": duration,
        "q0": rv3d.view_rotation.copy(), "q1": view_rotation_for(dir_world, rv3d.view_rotation),
        "d0": rv3d.view_distance, "d1": R + altitude,
        "l0": rv3d.view_location.copy(), "l1": root.matrix_world.translation.copy(),
    }


def fly_to_country(c):
    if not c:
        return
    span = math.sqrt(max(c["area_km2"], 1)) / 111.0          # ≈ degrees across
    alt = max(3.2, min(26.0, 2.2 + span * 0.55))
    fly_to(ll2vec(*c["center"]), alt)


def fly_to_pair(a, b):
    pts, om = slerp_points(a["capital_ll"], b["capital_ll"], 2)
    alt = max(4.0, min(28.0, 3.0 + math.degrees(om) * 0.3))
    fly_to(pts[1], alt)


def _anim_step(rv3d):
    an = NS.get("globe_anim")
    if not an:
        return False
    t = (time.time() - an["t0"]) / an["dur"]
    done = t >= 1.0
    t = min(1.0, t)
    s = t * t * (3 - 2 * t)
    rv3d.view_rotation = an["q0"].slerp(an["q1"], s)
    lift = math.sin(math.pi * s) * min(8.0, an["q0"].rotation_difference(an["q1"]).angle * 4.0)
    rv3d.view_distance = an["d0"] + (an["d1"] - an["d0"]) * s + lift
    rv3d.view_location = an["l0"].lerp(an["l1"], s)
    if done:
        NS["globe_anim"] = None
    return True


def orbit(rv3d, dx, dy):
    alt = max(0.5, rv3d.view_distance - R)
    s = 0.0055 * min(1.0, alt / 18.0) + 0.0004
    q = rv3d.view_rotation
    rz = Quaternion((0, 0, 1), -dx * s)
    rx = Quaternion((1, 0, 0), dy * s)
    rv3d.view_rotation = (rz @ q @ rx).normalized()


# ---------------------------------------------------------------------------
# picking
# ---------------------------------------------------------------------------

def latlon_under(region, rv3d, co):
    root = globe_root()
    if root is None:
        return None
    o = view3d_utils.region_2d_to_origin_3d(region, rv3d, co)
    d = view3d_utils.region_2d_to_vector_3d(region, rv3d, co)
    inv = root.matrix_world.inverted()
    o = inv @ o
    d = (inv.to_3x3() @ d).normalized()
    r = R + 0.03
    b = o.dot(d)
    c = o.dot(o) - r * r
    disc = b * b - c
    if disc < 0:
        return None
    t = -b - math.sqrt(disc)
    if t < 0:
        t = -b + math.sqrt(disc)
        if t < 0:
            return None
    return vec2ll(o + d * t)


def country_at(lat, lon):
    d = data()
    a = ids_map()
    h, w = a.shape
    x = int((lon + 180.0) / 360.0 * w) % w
    y = min(h - 1, max(0, int((lat + 90.0) / 180.0 * h)))
    cid = int(a[y, x])
    if cid:
        return d["by_id"].get(cid)
    # tiny island nations: snap to a capital / label point close by
    p = ll2vec(lat, lon)
    best, best_ang = None, math.radians(1.3)
    for c in d["countries"]:
        for ll in (c["capital_ll"], c["label"]):
            if ll:
                ang = p.angle(ll2vec(*ll))
                if ang < best_ang:
                    best, best_ang = c, ang
    return best


def water_name_at(lat, lon):
    d = data()
    p = ll2vec(lat, lon)
    best, best_ang = None, math.radians(30)
    for o in d["oceans"]:
        ang = p.angle(ll2vec(o["lat"], o["lon"])) * (1.0 if o["rank"] == 0 else 0.55)
        if ang < best_ang:
            best, best_ang = o, ang
    return best["name"].title() if best else "Ocean"


# ---------------------------------------------------------------------------
# HUD (2D overlay in the viewport)
# ---------------------------------------------------------------------------

def _rect(x, y, w, h, col):
    sh = gpu.shader.from_builtin("UNIFORM_COLOR")
    batch = batch_for_shader(sh, "TRIS", {"pos": [(x, y), (x + w, y), (x + w, y + h), (x, y + h)]},
                             indices=[(0, 1, 2), (0, 2, 3)])
    sh.bind()
    sh.uniform_float("color", col)
    batch.draw(sh)


def hud_lines(scene):
    info = _cache.get("info")
    if info is None:
        info = _cache["info"] = selection_info(scene)
    A, B = info.get("A"), info.get("B")
    L = []
    gold, cyan, grey, white = (1.0, 0.78, 0.2, 1), (0.3, 0.85, 1.0, 1), (0.78, 0.8, 0.84, 1), (1, 1, 1, 1)
    for c, col, tag in ((A, gold, "A"), (B, cyan, "B")):
        if c:
            L.append((f'{tag}  {c["long"]}' + (f'   ·   capital {c["capital"]}' if c["capital"] else ""), col, 17))
            L.append((f'     {c["continent"]} · {c["subregion"]} · pop {fmt_pop(c["pop"])} · {fmt_int(c["area_km2"])} km²',
                      grey, 13))
    if A and B and "cap_km" in info:
        km = info["cap_km"]
        L.append((f'{A["capital"]}  →  {B["capital"]}:   {fmt_int(km)} km   ({fmt_int(km * 0.621371)} mi)',
                  white, 19))
        L.append((f'     heading {info["bearing"]:.0f}° {compass(info["bearing"])}  ·  ≈ {flight_time(km)} by plane  ·  '
                  f'centre-to-centre {fmt_int(info["ctr_km"])} km' + ("  ·  share a border" if info.get("neighbours") else ""),
                  grey, 13))
    hov = NS.get("globe_hover_text")
    if hov:
        L.append((hov, (0.92, 0.95, 1.0, 1), 14))
    if NS.get("globe_modal_running"):
        L.append(("click = country A   ·   shift+click = B   ·   drag = rotate   ·   scroll = zoom   ·   "
                  "M map style   ·   F fly   ·   C clear   ·   Esc exit", (0.7, 0.72, 0.76, 1), 12))
    else:
        L.append(("Globe mode is off — sidebar (N) › Globe › “Start globe mode” to click countries",
                  (0.95, 0.7, 0.5, 1), 12))
    return L


def draw_hud():
    if globe_root() is None or data() is None:
        return
    ctx = bpy.context
    scene = ctx.scene
    if not getattr(scene, "globe_show_hud", True):
        return
    region = ctx.region
    ui = ctx.preferences.system.ui_scale
    lines = hud_lines(scene)
    font = 0
    x = int(60 * ui)
    pad = int(10 * ui)
    widths, heights = [], []
    for text, col, size in lines:
        blf.size(font, size * ui)
        w, h = blf.dimensions(font, text)
        widths.append(w)
        heights.append(size * ui * 1.45)
    box_w = max(widths) + 2 * pad
    box_h = sum(heights) + 2 * pad
    top_off = 0
    area = ctx.area
    if area is not None:
        for r in area.regions:
            if r.type in {"HEADER", "TOOL_HEADER"} and r.height > 1 and getattr(r, "alignment", "TOP") == "TOP":
                top_off += r.height
    top = region.height - top_off - int(12 * ui)
    gpu.state.blend_set("ALPHA")
    _rect(x - pad, top - box_h, box_w, box_h, (0.02, 0.03, 0.06, 0.62))
    gpu.state.blend_set("NONE")
    y = top - pad
    for (text, col, size), hh in zip(lines, heights):
        y -= hh
        blf.size(font, size * ui)
        blf.color(font, *col)
        blf.position(font, x, y + hh * 0.28, 0)
        blf.draw(font, text)


# ---------------------------------------------------------------------------
# timer: spin, headlight, label density, fly animation
# ---------------------------------------------------------------------------

def _tick():
    try:
        scene = bpy.context.scene
        root = globe_root()
        if root is None or not hasattr(scene, "globe_spin"):
            return 0.5
        now = time.time()
        dt = min(0.1, now - NS.get("globe_last_tick", now))
        NS["globe_last_tick"] = now
        area, rv3d = main_view()
        if scene.globe_spin and not NS.get("globe_dragging"):
            root.rotation_euler.z += math.radians(scene.globe_spin_speed) * dt
        if rv3d is not None:
            if _anim_step(rv3d):
                area.tag_redraw()
            if scene.globe_headlight:
                sun = bpy.data.objects.get("Sun")
                q = rv3d.view_rotation
                if sun and NS.get("globe_last_q") != tuple(q):
                    NS["globe_last_q"] = tuple(q)
                    sun.rotation_mode = "QUATERNION"
                    sun.rotation_quaternion = q @ Vector((-0.45, 0.55, 0.75)).normalized().to_track_quat("Z", "Y")
            dist = rv3d.view_distance
            if rv3d.view_perspective == "CAMERA" and scene.camera:
                dist = (scene.camera.matrix_world.translation - root.matrix_world.translation).length
            apply_lod(scene, lod_level_for_distance(dist))
            apply_zoom(scene, dist - R)
        busy = scene.globe_spin or NS.get("globe_anim") or NS.get("globe_dragging")
        return 1 / 30 if busy else 1 / 12
    except Exception as exc:  # never let the timer die silently
        print("globe tick:", exc)
        return 0.5


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------

def _view_under_mouse(win, x, y):
    for area in win.screen.areas:
        if area.type != "VIEW_3D":
            continue
        if not (area.x <= x < area.x + area.width and area.y <= y < area.y + area.height):
            continue
        space = area.spaces.active
        shown = {"UI": space.show_region_ui, "TOOLS": space.show_region_toolbar,
                 "HEADER": space.show_region_header, "TOOL_HEADER": space.show_region_tool_header}
        winreg = None
        ui_w = 0
        for r in area.regions:
            if r.type == "WINDOW":
                winreg = r
                continue
            if r.width <= 1 or r.height <= 1 or not shown.get(r.type, True):
                continue
            if r.type == "UI":
                ui_w = r.width
            if r.x <= x < r.x + r.width and r.y <= y < r.y + r.height:
                return None          # over a toolbar / sidebar / header
        if winreg is None:
            return None
        return area, winreg, space.region_3d, ui_w
    return None


class GLOBE_OT_interact(bpy.types.Operator):
    """Globe mode: click countries to select them, drag to rotate"""
    bl_idname = "globe.interact"
    bl_label = "Start Globe Mode"

    def invoke(self, context, event):
        if NS.get("globe_modal_running"):
            return {"CANCELLED"}
        if data() is None:
            self.report({"ERROR"}, "No globe in this file")
            return {"CANCELLED"}
        self._press = None
        self._last = None
        self._moved = 0.0
        self._last_hover = 0.0
        NS["globe_modal_running"] = True
        NS["globe_modal_stop"] = False
        context.window_manager.modal_handler_add(self)
        redraw_views()
        return {"RUNNING_MODAL"}

    def _finish(self):
        NS["globe_modal_running"] = False
        NS["globe_dragging"] = False
        NS["globe_hover_text"] = None
        set_node_value("HOVER", -10)
        redraw_views()
        return {"FINISHED"}

    def _hover(self, region, rv3d, co):
        ll = latlon_under(region, rv3d, co)
        txt, hid = None, -10
        if ll:
            c = country_at(*ll)
            if c:
                hid = c["id"]
                txt = f'▸ {c["long"]}' + (f' — {c["capital"]}' if c["capital"] else "") + \
                      f'   ({ll[0]:.1f}°, {ll[1]:.1f}°)'
            else:
                txt = f'▸ {water_name_at(*ll)}   ({ll[0]:.1f}°, {ll[1]:.1f}°)'
        if txt != NS.get("globe_hover_text"):
            NS["globe_hover_text"] = txt
            set_node_value("HOVER", hid)
            redraw_views()

    def modal(self, context, event):
        if NS.get("globe_modal_stop") or globe_root() is None:
            return self._finish()
        hit = _view_under_mouse(context.window, event.mouse_x, event.mouse_y)

        # finishing a drag that left the viewport
        if hit is None:
            if event.type == "LEFTMOUSE" and event.value == "RELEASE" and self._press:
                self._press = None
                NS["globe_dragging"] = False
                return {"RUNNING_MODAL"}
            if self._press and event.type == "MOUSEMOVE":
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}

        area, region, rv3d, ui_w = hit
        co = (event.mouse_x - region.x, event.mouse_y - region.y)

        if event.type in {"MOUSEMOVE", "INBETWEEN_MOUSEMOVE"}:
            if self._press:
                dx = event.mouse_x - self._last[0]
                dy = event.mouse_y - self._last[1]
                self._moved += abs(dx) + abs(dy)
                self._last = (event.mouse_x, event.mouse_y)
                if self._moved > 4:
                    NS["globe_dragging"] = True
                    NS["globe_anim"] = None
                    orbit(rv3d, dx, dy)
                    area.tag_redraw()
                return {"RUNNING_MODAL"}
            now = time.time()
            if now - self._last_hover > 0.05:
                self._last_hover = now
                self._hover(region, rv3d, co)
            return {"PASS_THROUGH"}

        if event.type == "LEFTMOUSE":
            if event.value in {"PRESS", "DOUBLE_CLICK"}:
                in_gizmo = co[0] > region.width - ui_w - 110 * context.preferences.system.ui_scale and \
                    co[1] > region.height - 330 * context.preferences.system.ui_scale
                if in_gizmo or event.alt or event.ctrl or event.oskey:
                    return {"PASS_THROUGH"}
                self._press = self._last = (event.mouse_x, event.mouse_y)
                self._moved = 0.0
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE" and self._press:
                was_click = self._moved <= 4
                self._press = None
                NS["globe_dragging"] = False
                if was_click:
                    ll = latlon_under(region, rv3d, co)
                    c = country_at(*ll) if ll else None
                    if c:
                        NS["globe_no_fly"] = True
                        try:
                            if event.shift:
                                context.scene.globe_country_b = c["long"]
                            else:
                                context.scene.globe_country_a = c["long"]
                        finally:
                            NS["globe_no_fly"] = False
                return {"RUNNING_MODAL"}
            # CLICK / CLICK_DRAG that follow our own press/release: swallow them so
            # Blender's click-select doesn't also run
            return {"PASS_THROUGH"} if self._press is None and event.value == "RELEASE" else {"RUNNING_MODAL"}

        if event.value == "PRESS" and not (event.ctrl or event.alt or event.oskey):
            if event.type == "ESC":
                return self._finish()
            if event.type == "M":
                order = ["SATELLITE", "POLITICAL", "TERRAIN"]
                sc = context.scene
                sc.globe_map_style = order[(order.index(sc.globe_map_style) + 1) % 3]
                return {"RUNNING_MODAL"}
            if event.type == "F":
                bpy.ops.globe.fly("INVOKE_DEFAULT")
                return {"RUNNING_MODAL"}
            if event.type == "C":
                bpy.ops.globe.clear()
                return {"RUNNING_MODAL"}
        return {"PASS_THROUGH"}


class GLOBE_OT_stop(bpy.types.Operator):
    """Leave globe mode (normal Blender clicking/selection)"""
    bl_idname = "globe.stop"
    bl_label = "Stop Globe Mode"

    def execute(self, context):
        NS["globe_modal_stop"] = True
        redraw_views()
        return {"FINISHED"}


class GLOBE_OT_fly(bpy.types.Operator):
    """Fly the view to the selected country (or to show both A and B)"""
    bl_idname = "globe.fly"
    bl_label = "Fly to Selection"
    target: EnumProperty(items=[("AUTO", "Auto", ""), ("A", "A", ""), ("B", "B", "")], default="AUTO")

    def execute(self, context):
        sc = context.scene
        A, B = country(sc.globe_country_a), country(sc.globe_country_b)
        if self.target == "A" and A:
            fly_to_country(A)
        elif self.target == "B" and B:
            fly_to_country(B)
        elif A and B and A["capital_ll"] and B["capital_ll"]:
            fly_to_pair(A, B)
        elif A or B:
            fly_to_country(A or B)
        else:
            fly_to(ll2vec(22.0, 25.0), 27.0)
        return {"FINISHED"}


class GLOBE_OT_clear(bpy.types.Operator):
    """Clear country A and B"""
    bl_idname = "globe.clear"
    bl_label = "Clear Selection"

    def execute(self, context):
        NS["globe_no_fly"] = True
        try:
            context.scene.globe_country_a = ""
            context.scene.globe_country_b = ""
        finally:
            NS["globe_no_fly"] = False
        return {"FINISHED"}


class GLOBE_OT_swap(bpy.types.Operator):
    """Swap country A and B"""
    bl_idname = "globe.swap"
    bl_label = "Swap A and B"

    def execute(self, context):
        sc = context.scene
        NS["globe_no_fly"] = True
        try:
            a, b = sc.globe_country_a, sc.globe_country_b
            sc.globe_country_a, sc.globe_country_b = b, a
        finally:
            NS["globe_no_fly"] = False
        return {"FINISHED"}


class GLOBE_OT_pick_b(bpy.types.Operator):
    """Make this country B"""
    bl_idname = "globe.set_b"
    bl_label = "Set as B"
    name: StringProperty()

    def execute(self, context):
        context.scene.globe_country_b = self.name
        return {"FINISHED"}


class GLOBE_OT_reset_view(bpy.types.Operator):
    """Show the whole globe"""
    bl_idname = "globe.reset_view"
    bl_label = "Whole Globe"

    def execute(self, context):
        fly_to(ll2vec(22.0, 25.0), 27.0)
        return {"FINISHED"}


class GLOBE_OT_export_csv(bpy.types.Operator, ExportHelper):
    """Save the distance between every pair of capitals as a CSV table"""
    bl_idname = "globe.export_csv"
    bl_label = "Export Distance Table"
    filename_ext = ".csv"
    filter_glob: StringProperty(default="*.csv", options={"HIDDEN"})

    def execute(self, context):
        import csv
        d = data()
        caps = sorted(d["with_cap"], key=lambda c: c["long"])
        with open(self.filepath, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Country (capital)"] + [f'{c["long"]} ({c["capital"]})' for c in caps])
            for a in caps:
                w.writerow([f'{a["long"]} ({a["capital"]})'] +
                           [round(haversine_km(a["capital_ll"], b["capital_ll"])) for b in caps])
        self.report({"INFO"}, f"Saved {len(caps)}×{len(caps)} distances to {self.filepath}")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# properties
# ---------------------------------------------------------------------------

class GlobeCountryItem(bpy.types.PropertyGroup):
    pass


def _upd_a(self, context):
    refresh_selection(self, fly=None if NS.get("globe_no_fly") or not self.globe_auto_fly else "A")


def _upd_b(self, context):
    refresh_selection(self, fly=None if NS.get("globe_no_fly") or not self.globe_auto_fly else "B")


def _upd_style(self, context):
    apply_style(self)


def _upd_layers(self, context):
    apply_layers(self)


def _upd_terrain(self, context):
    apply_terrain(self)


def _upd_labels(self, context):
    apply_zoom(self, _cache.get("alt", 20.0), force=True)


def _upd_lod(self, context):
    _cache.pop("lod", None)
    if not self.globe_auto_lod:
        apply_lod(self, 99)


def _upd_nearest(self, context):
    refresh_selection(self, fly=None)


PROPS = {
    "globe_countries": CollectionProperty(type=GlobeCountryItem),
    "globe_country_a": StringProperty(name="Country A", update=_upd_a,
                                      description="First country (gold). Type to search"),
    "globe_country_b": StringProperty(name="Country B", update=_upd_b,
                                      description="Second country (cyan) — distance is measured A → B"),
    "globe_map_style": EnumProperty(name="Map style", update=_upd_style, default="SATELLITE", items=[
        ("SATELLITE", "Satellite", "NASA Blue Marble imagery", "WORLD", 0),
        ("POLITICAL", "Political", "Every country in its own colour", "COLOR", 1),
        ("TERRAIN", "Terrain", "Elevation colours: lowlands → mountains → snow", "RNDCURVE", 2)]),
    "globe_terrain": FloatProperty(name="Mountain height", default=14.0, min=0.0, max=60.0, soft_max=40.0,
                                   update=_upd_terrain, description="Vertical exaggeration of real terrain (×)"),
    "globe_label_scale": FloatProperty(name="Label size", default=1.0, min=0.3, max=3.0, update=_upd_labels),
    "globe_auto_lod": BoolProperty(name="Auto label density", default=True, update=_upd_lod,
                                   description="Show more names as you zoom in"),
    "globe_show_borders": BoolProperty(name="Borders", default=True, update=_upd_layers),
    "globe_show_graticule": BoolProperty(name="Lat/long grid", default=False, update=_upd_layers),
    "globe_show_country_labels": BoolProperty(name="Country names", default=True, update=_upd_layers),
    "globe_show_capitals": BoolProperty(name="Capitals", default=True, update=_upd_layers),
    "globe_show_mountains": BoolProperty(name="Mountains", default=True, update=_upd_layers),
    "globe_show_oceans": BoolProperty(name="Oceans & seas", default=True, update=_upd_layers),
    "globe_show_atmosphere": BoolProperty(name="Atmosphere", default=True, update=_upd_layers),
    "globe_show_hud": BoolProperty(name="Info overlay", default=True,
                                   update=lambda s, c: redraw_views()),
    "globe_spin": BoolProperty(name="Spin globe", default=False),
    "globe_spin_speed": FloatProperty(name="Speed", default=6.0, min=-90, max=90, subtype="NONE",
                                      description="Degrees per second"),
    "globe_headlight": BoolProperty(name="Light follows view", default=True,
                                    description="Keep the sun behind your shoulder so the side you look at is lit"),
    "globe_auto_fly": BoolProperty(name="Fly to searched country", default=True),
    "globe_nearest_n": IntProperty(name="Arcs to nearest capitals", default=0, min=0, max=12,
                                   update=_upd_nearest),
}


# ---------------------------------------------------------------------------
# panels
# ---------------------------------------------------------------------------

class _GlobePanel:
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Globe"

    @classmethod
    def poll(cls, context):
        return globe_root() is not None and hasattr(context.scene, "globe_country_a")


class GLOBE_PT_main(_GlobePanel, bpy.types.Panel):
    bl_label = "Globe Explorer"

    def draw(self, context):
        sc = context.scene
        col = self.layout.column(align=True)
        if NS.get("globe_modal_running"):
            col.operator("globe.stop", icon="PAUSE", text="Stop Globe Mode (Esc)")
        else:
            col.operator("globe.interact", icon="HAND", text="Start Globe Mode — click countries")
        col.separator()
        row = col.row(align=True)
        row.label(text="", icon="KEYTYPE_KEYFRAME_VEC")
        row.prop_search(sc, "globe_country_a", sc, "globe_countries", text="A")
        row = col.row(align=True)
        row.label(text="", icon="KEYTYPE_BREAKDOWN_VEC")
        row.prop_search(sc, "globe_country_b", sc, "globe_countries", text="B")
        row = col.row(align=True)
        row.operator("globe.fly", icon="VIEW_CAMERA", text="Fly to")
        row.operator("globe.swap", icon="ARROW_LEFTRIGHT", text="Swap")
        row.operator("globe.clear", icon="X", text="Clear")
        col.prop(sc, "globe_auto_fly")


def _wrap(layout, text, width=38):
    words, line = text.split(), ""
    for w in words:
        if len(line) + len(w) + 1 > width:
            layout.label(text=line)
            line = w
        else:
            line = (line + " " + w).strip()
    if line:
        layout.label(text=line)


def _country_box(layout, c, tag):
    box = layout.box()
    box.label(text=f'{tag}: {c["long"]}', icon="WORLD")
    col = box.column(align=True)
    if c["formal"] and c["formal"] != c["long"]:
        _wrap(col, c["formal"])
    if c["type"] != "Sovereign country":
        col.label(text=f'{c["type"]} · {c["sovereign"]}')
    if c["capital"]:
        col.label(text=f'Capital: {c["capital"]}', icon="PINNED")
        if c["capital_note"]:
            _wrap(col, c["capital_note"])
    col.label(text=f'{c["continent"]} · {c["subregion"]}')
    col.label(text=f'Population: {fmt_pop(c["pop"])} ({c["pop_year"]})')
    col.label(text=f'Area: {fmt_int(c["area_km2"])} km²')
    col.label(text=f'GDP: {fmt_gdp(c["gdp_musd"])}')
    if c["capital_ll"]:
        la, lo = c["capital_ll"]
        col.label(text=f'Capital at {abs(la):.2f}°{"N" if la >= 0 else "S"}, {abs(lo):.2f}°{"E" if lo >= 0 else "W"}')
    if c.get("neighbours"):
        col.separator()
        col.label(text=f'Land borders ({len(c["neighbours"])}):')
        _wrap(col, ", ".join(c["neighbours"]))


class GLOBE_PT_info(_GlobePanel, bpy.types.Panel):
    bl_label = "Country Info"
    bl_parent_id = "GLOBE_PT_main"

    def draw(self, context):
        sc = context.scene
        A, B = country(sc.globe_country_a), country(sc.globe_country_b)
        if not A and not B:
            self.layout.label(text="Pick or search a country above", icon="INFO")
        if A:
            _country_box(self.layout, A, "A")
        if B:
            _country_box(self.layout, B, "B")


class GLOBE_PT_distance(_GlobePanel, bpy.types.Panel):
    bl_label = "Distance"
    bl_parent_id = "GLOBE_PT_main"

    def draw(self, context):
        sc = context.scene
        lay = self.layout
        info = selection_info(sc)
        A, B = info["A"], info["B"]
        if A and B:
            box = lay.box()
            if "cap_km" in info:
                km = info["cap_km"]
                box.label(text=f'{A["capital"]} → {B["capital"]}', icon="TRACKING")
                col = box.column(align=True)
                col.label(text=f'{fmt_int(km)} km   ·   {fmt_int(km * 0.621371)} mi   ·   {fmt_int(km * 0.539957)} nmi')
                col.label(text=f'Heading {info["bearing"]:.0f}° ({compass(info["bearing"])})')
                col.label(text=f'Flight ≈ {flight_time(km)}')
            col = box.column(align=True)
            col.label(text=f'Country centres: {fmt_int(info["ctr_km"])} km')
            if info.get("neighbours"):
                col.label(text="They share a land border", icon="CHECKMARK")
            col.label(text="Great-circle distance on a sphere", icon="INFO")
        else:
            lay.label(text="Choose two countries (A and B)", icon="INFO")

        lay.prop(sc, "globe_nearest_n")
        if A and A["capital_ll"]:
            box = lay.box()
            box.label(text=f'Closest capitals to {A["capital"]}:')
            col = box.column(align=True)
            for km, o in nearest_to(A, 8):
                row = col.row(align=True)
                row.label(text=f'{o["long"]} — {o["capital"]}')
                row.label(text=f'{fmt_int(km)} km')
                op = row.operator("globe.set_b", text="", icon="FORWARD")
                op.name = o["long"]
        lay.operator("globe.export_csv", icon="SPREADSHEET", text="Export all distances (CSV)")


class GLOBE_PT_layers(_GlobePanel, bpy.types.Panel):
    bl_label = "Map & Layers"

    def draw(self, context):
        sc = context.scene
        lay = self.layout
        lay.row().prop(sc, "globe_map_style", expand=True)
        lay.prop(sc, "globe_terrain", slider=True)
        grid = lay.grid_flow(columns=2, even_columns=True, align=True)
        for p in ("globe_show_borders", "globe_show_country_labels", "globe_show_capitals",
                  "globe_show_mountains", "globe_show_oceans", "globe_show_graticule",
                  "globe_show_atmosphere", "globe_show_hud"):
            grid.prop(sc, p, toggle=True)
        lay.prop(sc, "globe_label_scale", slider=True)
        lay.prop(sc, "globe_auto_lod")


class GLOBE_PT_view(_GlobePanel, bpy.types.Panel):
    bl_label = "View & Motion"

    def draw(self, context):
        sc = context.scene
        lay = self.layout
        row = lay.row(align=True)
        row.prop(sc, "globe_spin", toggle=True, icon="FILE_REFRESH")
        row.prop(sc, "globe_spin_speed")
        lay.prop(sc, "globe_headlight")
        lay.operator("globe.reset_view", icon="WORLD")
        lay.label(text="Render a picture: F12 (uses the camera)", icon="RENDER_STILL")


CLASSES = (GlobeCountryItem, GLOBE_OT_interact, GLOBE_OT_stop, GLOBE_OT_fly, GLOBE_OT_clear, GLOBE_OT_swap,
           GLOBE_OT_pick_b, GLOBE_OT_reset_view, GLOBE_OT_export_csv,
           GLOBE_PT_main, GLOBE_PT_info, GLOBE_PT_distance, GLOBE_PT_layers, GLOBE_PT_view)


# ---------------------------------------------------------------------------
# start-up
# ---------------------------------------------------------------------------

def _auto_start():
    """Start globe mode in the biggest 3D view once the window is up."""
    if NS.get("globe_modal_running") or globe_root() is None:
        return None
    wm = bpy.context.window_manager
    if not wm.windows:
        return 0.5
    for win in wm.windows:
        for area in win.screen.areas:
            if area.type == "VIEW_3D":
                region = next((r for r in area.regions if r.type == "WINDOW"), None)
                if region is None:
                    continue
                try:
                    with bpy.context.temp_override(window=win, area=area, region=region):
                        bpy.ops.globe.interact("INVOKE_DEFAULT")
                except Exception as exc:
                    print("globe: could not start globe mode:", exc)
                return None
    return 0.5


def _ensure_country_list(scene):
    d = data()
    if d and len(scene.globe_countries) != len(d["countries"]):
        scene.globe_countries.clear()
        for c in sorted(d["countries"], key=lambda c: c["long"]):
            scene.globe_countries.add().name = c["long"]


@persistent
def _on_load(_dummy):
    _cache.clear()
    NS["globe_modal_running"] = False
    NS["globe_anim"] = None
    NS["globe_hover_text"] = None
    if globe_root() is not None and not bpy.app.background:
        bpy.app.timers.register(_auto_start, first_interval=0.6)


def register():
    prev = NS.get("globe_ui_unregister")
    if prev:
        try:
            prev()
        except Exception as exc:
            print("globe: previous unregister failed:", exc)
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    for k, v in PROPS.items():
        setattr(bpy.types.Scene, k, v)
    NS["globe_hud_handle"] = bpy.types.SpaceView3D.draw_handler_add(draw_hud, (), "WINDOW", "POST_PIXEL")
    NS["globe_tick"] = _tick
    if not bpy.app.background:
        bpy.app.timers.register(_tick, first_interval=0.3, persistent=True)
        bpy.app.timers.register(_auto_start, first_interval=0.8)
    bpy.app.handlers.load_post.append(_on_load)
    NS["globe_ui_unregister"] = unregister
    NS["globe_modal_running"] = NS.get("globe_modal_running", False)
    _cache.clear()


def unregister():
    NS["globe_modal_stop"] = True
    h = NS.pop("globe_hud_handle", None)
    if h is not None:
        bpy.types.SpaceView3D.draw_handler_remove(h, "WINDOW")
    tick = NS.pop("globe_tick", None)
    if tick and bpy.app.timers.is_registered(tick):
        bpy.app.timers.unregister(tick)
    for fn in list(bpy.app.handlers.load_post):
        if getattr(fn, "__name__", "") == "_on_load" and getattr(fn, "__module__", "") == __name__:
            bpy.app.handlers.load_post.remove(fn)
    for k in PROPS:
        if hasattr(bpy.types.Scene, k):
            delattr(bpy.types.Scene, k)
    for cls in reversed(CLASSES):
        try:
            bpy.utils.unregister_class(cls)
        except RuntimeError:
            pass
    NS["globe_ui_unregister"] = None


register()
