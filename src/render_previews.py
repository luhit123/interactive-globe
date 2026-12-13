"""Render preview images of the globe (does not modify the .blend).

    blender -b -y Interactive_Globe.blend --python src/render_previews.py [-- shot_name ...]
"""
import os
import sys
import time

import bpy
from mathutils import Vector

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTDIR = os.path.join(ROOT, "previews")
os.makedirs(OUTDIR, exist_ok=True)

G = sys.modules.get("globe_ui") or bpy.data.texts["globe_ui.py"].as_module()
scene = bpy.context.scene
cam = bpy.data.objects["Camera"]
sun = bpy.data.objects["Sun"]
scene.render.resolution_x = 1600
scene.render.resolution_y = 1000
scene.eevee.taa_render_samples = 24

SHOTS = {
    "1_world_satellite": dict(lat=22, lon=25, dist=42, style="SATELLITE"),
    "2_asia_political_distance": dict(lat=30, lon=108, dist=25, style="POLITICAL", A="Nepal", B="Japan"),
    "3_andes_terrain": dict(lat=-17, lon=-66, dist=21, style="TERRAIN", terrain=24),
    "4_europe_political_nearest": dict(lat=48.5, lon=12, dist=15.8, style="POLITICAL", A="Germany", nearest=6),
    "5_himalaya_satellite": dict(lat=30.5, lon=84, dist=13.6, style="SATELLITE", terrain=22, A="Nepal"),
}


def shoot(name, lat, lon, dist, style, A="", B="", terrain=14.0, nearest=0):
    t0 = time.time()
    G.NS["globe_no_fly"] = True
    scene.globe_map_style = style
    if abs(scene.globe_terrain - terrain) > 1e-6:
        scene.globe_terrain = terrain
    scene.globe_country_a = A
    scene.globe_country_b = B
    scene.globe_nearest_n = nearest
    d = G.ll2vec(lat, lon)
    q = G.view_rotation_for(d)
    cam.rotation_mode = "QUATERNION"
    cam.rotation_quaternion = q
    cam.location = d * dist
    sun.rotation_mode = "QUATERNION"
    sun.rotation_quaternion = q @ Vector((-0.45, 0.55, 0.75)).normalized().to_track_quat("Z", "Y")
    G._cache.pop("lod", None)
    G.apply_lod(scene, G.lod_level_for_distance(dist))
    G.apply_zoom(scene, dist - G.R, force=True)
    G.refresh_selection(scene)
    scene.render.filepath = os.path.join(OUTDIR, name + ".png")
    bpy.ops.render.render(write_still=True)
    print(f"RENDERED {name} in {time.time() - t0:.1f}s")


wanted = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else list(SHOTS)
for n in wanted:
    shoot(n, **SHOTS[n])
