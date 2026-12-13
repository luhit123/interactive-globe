"""Drive the real Blender UI with simulated input and take screenshots.

    blender --enable-event-simulate -y Interactive_Globe.blend --python src/gui_test.py -- OUTDIR [--save-tab]
"""
import os
import sys
import time

import bpy

args = sys.argv[sys.argv.index("--") + 1:]
OUT = args[0]
SAVE_TAB = "--save-tab" in args
os.makedirs(OUT, exist_ok=True)


def log(*a):
    print("GUITEST", *a, flush=True)


class _Mod:
    def __getattr__(self, k):
        return bpy.app.driver_namespace["globe_ui_unregister"].__globals__[k]


def G():
    return _Mod()


def ctx():
    win = bpy.context.window_manager.windows[0]
    area = max((a for a in win.screen.areas if a.type == "VIEW_3D"), key=lambda a: a.width * a.height)
    reg = next(r for r in area.regions if r.type == "WINDOW")
    ui = next(r for r in area.regions if r.type == "UI")
    return win, area, reg, ui


def shot(name):
    win, area, reg, ui = ctx()
    with bpy.context.temp_override(window=win):
        bpy.ops.screen.screenshot(filepath=os.path.join(OUT, name + ".png"))
    log("shot", name)


def ev(type_, value, x=None, y=None, **kw):
    win, area, reg, ui = ctx()
    if x is None:
        x, y = reg.x + reg.width // 2, reg.y + reg.height // 2
    win.event_simulate(type_, value, x=int(x), y=int(y), **kw)


def center():
    win, area, reg, ui = ctx()
    return reg.x + reg.width * 0.45, reg.y + reg.height * 0.5


def s_start():
    sc = bpy.context.scene
    win, area, reg, ui = ctx()
    log("modal running:", G().NS.get("globe_modal_running"), "tab:", ui.active_panel_category,
        "ui width", ui.width, "window", win.width, win.height)
    return 0.3


def s_tab_cycle():
    # switch the sidebar to the Globe tab by clicking down the tab strip on its right edge
    win, area, reg, ui = ctx()
    n = _st.get("tabs", 0)
    if ui.active_panel_category == "Globe" or n > 60:
        log("tab clicks:", n)
        return None
    _st["tabs"] = n + 1
    x = ui.x + ui.width - 14
    y = ui.y + ui.height - 30 - n * 16
    win.event_simulate("MOUSEMOVE", "NOTHING", x=x, y=y)
    win.event_simulate("LEFTMOUSE", "PRESS", x=x, y=y)
    win.event_simulate("LEFTMOUSE", "RELEASE", x=x, y=y)
    SEQ.insert(0, (s_tab_cycle, 0.12))
    return 0.12


def s_tab_check():
    win, area, reg, ui = ctx()
    log("tab after cycling:", ui.active_panel_category)
    if SAVE_TAB and ui.active_panel_category == "Globe":
        bpy.ops.wm.save_mainfile()
        log("saved file with Globe tab active")
    shot("01_start")


def s_hover():
    x, y = center()
    ev("MOUSEMOVE", "NOTHING", x, y)


def s_hover_check():
    log("hover:", G().NS.get("globe_hover_text"))


def s_click():
    x, y = center()
    ev("LEFTMOUSE", "PRESS", x, y)
    ev("LEFTMOUSE", "RELEASE", x, y)


def s_click_check():
    log("A after click:", repr(bpy.context.scene.globe_country_a))


def s_shift_click():
    x, y = center()
    win, area, reg, ui = ctx()
    x2, y2 = x + reg.width * 0.12, y + reg.height * 0.2
    ev("MOUSEMOVE", "NOTHING", x2, y2)
    ev("LEFTMOUSE", "PRESS", x2, y2, shift=True)
    ev("LEFTMOUSE", "RELEASE", x2, y2, shift=True)


def s_panel_shot():
    shot("02b_panel")


def s_shift_check():
    sc = bpy.context.scene
    info = G().selection_info(sc)
    log("B after shift-click:", repr(sc.globe_country_b), "cap km:", round(info.get("cap_km", -1)))
    log("arc visible:", not bpy.data.objects["Sel.Arc"].hide_viewport,
        "arc label:", bpy.data.objects["Sel.ArcLabel"].data.body)
    shot("02_click_A_shift_click_B")


def s_drag():
    win, area, reg, ui = ctx()
    _st["q0"] = tuple(area.spaces.active.region_3d.view_rotation)
    x, y = center()
    ev("MOUSEMOVE", "NOTHING", x, y)
    ev("LEFTMOUSE", "PRESS", x, y)
    for i in range(1, 16):
        ev("MOUSEMOVE", "NOTHING", x + i * 14, y + i * 3)
    ev("LEFTMOUSE", "RELEASE", x + 15 * 14, y + 45)


def s_drag_check():
    win, area, reg, ui = ctx()
    q1 = tuple(area.spaces.active.region_3d.view_rotation)
    log("drag rotated view:", _st["q0"] != q1, "A unchanged:", repr(bpy.context.scene.globe_country_a))


def s_key_m():
    ev("M", "PRESS")
    ev("M", "RELEASE")


def s_key_m_check():
    log("style after M:", bpy.context.scene.globe_map_style)


def s_search():
    bpy.context.scene.globe_country_a = "Brazil"      # like choosing in the search field → auto-fly


def s_perf():
    win, area, reg, ui = ctx()
    t = time.time()
    with bpy.context.temp_override(window=win, area=area, region=reg):
        bpy.ops.wm.redraw_timer(type="DRAW", iterations=20)
    log(f"viewport redraw: {(time.time() - t) / 20 * 1000:.1f} ms/frame")


def s_fly_sample():
    win, area, reg, ui = ctx()
    _st.setdefault("fly", []).append(round(area.spaces.active.region_3d.view_distance, 2))
    if len(_st["fly"]) < 8:
        SEQ.insert(0, (s_fly_sample, 0.25))
    else:
        log("fly distance samples every 0.25s:", _st["fly"])


def s_search_check():
    win, area, reg, ui = ctx()
    rv = area.spaces.active.region_3d
    log("after search fly: dist", round(rv.view_distance, 2), "anim done:", G().NS.get("globe_anim") is None)
    shot("03_political_search_brazil_fly")


def s_terrain():
    t = time.time()
    bpy.context.scene.globe_map_style = "TERRAIN"
    bpy.context.scene.globe_terrain = 30.0
    log(f"terrain update took {time.time() - t:.2f}s")
    bpy.context.scene.globe_nearest_n = 5


def s_terrain_check():
    shot("04_terrain_nearest")


def s_zoom_out():
    bpy.ops.globe.clear()
    bpy.context.scene.globe_terrain = 14.0
    bpy.context.scene.globe_nearest_n = 0
    bpy.context.scene.globe_map_style = "SATELLITE"
    with bpy.context.temp_override(window=ctx()[0], area=ctx()[1], region=ctx()[2]):
        bpy.ops.globe.reset_view()


def s_zoom_out_check():
    win, area, reg, ui = ctx()
    log("lod level:", G()._cache.get("lod"), "dist", round(area.spaces.active.region_3d.view_distance, 1))
    shot("05_reset_view")


def s_toggles():
    sc = bpy.context.scene
    for p in ("globe_show_borders", "globe_show_country_labels", "globe_show_capitals", "globe_show_mountains",
              "globe_show_oceans", "globe_show_atmosphere", "globe_show_graticule", "globe_auto_lod"):
        setattr(sc, p, not getattr(sc, p))
    log("toggled off: countries coll hidden =", bpy.data.collections["Country Names"].hide_viewport,
        "atmosphere hidden =", bpy.data.objects["Atmosphere"].hide_viewport)
    for p in ("globe_show_borders", "globe_show_country_labels", "globe_show_capitals", "globe_show_mountains",
              "globe_show_oceans", "globe_show_atmosphere", "globe_auto_lod"):
        setattr(sc, p, not getattr(sc, p))
    sc.globe_label_scale = 1.4
    _st["rot0"] = bpy.data.objects["Globe"].rotation_euler.z
    sc.globe_spin = True
    sc.globe_spin_speed = 30


def s_toggles_check():
    sc = bpy.context.scene
    rot = bpy.data.objects["Globe"].rotation_euler.z - _st["rot0"]
    log(f"spun {rot * 57.2958:.1f} degrees in ~1 s; graticule on:", sc.globe_show_graticule,
        "label scale 1.4 applied:", round(bpy.data.objects["L.C.1"].scale[0], 3))
    shot("07_spin_grid_bigger_labels")
    sc.globe_spin = False
    sc.globe_label_scale = 1.0
    sc.globe_show_graticule = False
    bpy.data.objects["Globe"].rotation_euler.z = 0


def s_esc():
    ev("ESC", "PRESS")
    ev("ESC", "RELEASE")


def s_esc_check():
    log("modal running after Esc:", G().NS.get("globe_modal_running"))
    shot("06_after_esc")


def s_quit():
    log("done")
    bpy.ops.wm.quit_blender()


_st = {}
SEQ = [(s_start, 2.5), (s_tab_cycle, 0.3), (s_tab_check, 0.4), (s_hover, 0.6), (s_hover_check, 0.1), (s_click, 0.3),
       (s_click_check, 0.1), (s_shift_click, 0.5), (s_shift_check, 0.6), (s_panel_shot, 0.2), (s_drag, 0.4), (s_drag_check, 0.1),
       (s_key_m, 0.5), (s_key_m_check, 0.1), (s_search, 0.25), (s_fly_sample, 0.25), (s_search_check, 0.3), (s_perf, 0.2), (s_terrain, 1.0),
       (s_terrain_check, 0.2), (s_zoom_out, 2.0), (s_zoom_out_check, 0.3), (s_toggles, 0.2), (s_toggles_check, 1.0),
       (s_esc, 0.5), (s_esc_check, 0.5),
       (s_quit, 0.1)]


def runner():
    if not SEQ:
        return None
    fn, _ = SEQ.pop(0)
    try:
        r = fn()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        log("STEP FAILED", fn.__name__, exc)
        r = None
    nxt = SEQ[0][1] if SEQ else 0.1
    return r if isinstance(r, float) else nxt


bpy.app.timers.register(runner, first_interval=SEQ[0][1])
