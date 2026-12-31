"""Blender scene: sample paths on the floor, exact density slices above them.

    blender -b --factory-startup -P scripts/render_fokker_planck_scene.py -- OUT_DIR [--preview | --movie]

Writes scene.png (transparent) and anchors.json (projected label positions).
With --movie, writes movie_###.png instead: a density curtain sweeps through time and
the paths grow behind it.
generate_fokker_planck_figures.py calls this, then typesets the labels in LaTeX.
"""

import json
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fokker_planck_model as model

OUT = Path(sys.argv[sys.argv.index("--") + 1])
PREVIEW = "--preview" in sys.argv
MOVIE = "--movie" in sys.argv
FRAMES = 41
RES = (1000, 500) if PREVIEW else (1440, 720) if MOVIE else (2000, 1000)
SAMPLES = 12 if PREVIEW else 40 if MOVIE else 128
SLICES = (0.0, 0.3, 0.8, 1.5)
X_MAX = 3.1
TX, HZ = 7.2, 4.4          # scene units per unit time / density


def srgb(h, a=1.0):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (a,)


def material(name, color, alpha=1.0, rough=0.45, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Emission Color"].default_value = srgb(color)
    b.inputs["Emission Strength"].default_value = emit
    return m


def tube(points, radius, mat):
    cu = bpy.data.curves.new("tube", "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = 4
    cu.use_fill_caps = True
    s = cu.splines.new("POLY")
    s.points.add(len(points) - 1)
    s.points.foreach_set("co", np.c_[points, np.ones(len(points))].ravel())
    cu.materials.append(mat)
    ob = bpy.data.objects.new("tube", cu)
    bpy.context.collection.objects.link(ob)
    return ob


def curtain(xs, hs, X, mat):
    n = len(xs)
    verts = [(X, y, 0.0) for y in xs] + [(X, y, h) for y, h in zip(xs, hs)]
    me = bpy.data.meshes.new("slice")
    me.from_pydata(verts, [], [(i, i + 1, n + i + 1, n + i) for i in range(n - 1)])
    me.materials.append(mat)
    ob = bpy.data.objects.new("slice", me)
    bpy.context.collection.objects.link(ob)
    return ob


def slice_at(t):
    h = HZ * model.density(xs, t)
    return [curtain(xs, h, TX * t, fill),
            tube(np.c_[np.full_like(xs, TX * t), xs, h + 0.012], 0.018, edge),
            tube(np.array([(TX * t, -X_MAX, 0.012), (TX * t, X_MAX, 0.012)]), 0.010, edge)]


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()

# -- densities: x runs into depth (Y), time runs along X
fill = material("fill", "#7A53EC", alpha=0.34, rough=0.6, emit=0.12)
edge = material("edge", "#5B3A8C", rough=0.35)
xs = np.linspace(-X_MAX, X_MAX, 360)
slices = {t: slice_at(t) for t in SLICES}

# -- sample paths, colored by the mode they start in
rng = np.random.default_rng(4)
times = np.linspace(0, model.T_END, 241)
x0 = np.r_[-1.7 + 0.3 * rng.standard_normal(12), 1.7 + 0.3 * rng.standard_normal(12)]
paths = model.simulate_sde(x0, times, rng)
mats = [material("pathA", "#2E1C86", rough=0.8, emit=0.25), material("pathB", "#B79BF2", rough=0.8, emit=0.25)]
threads = []
for i, p in enumerate(paths.T):
    p = np.clip(p, -X_MAX, X_MAX)
    z = np.full_like(times, 0.03 + 0.004 * i)
    threads.append(tube(np.c_[TX * times, p, z], 0.012, mats[int(i >= 12)]))

# -- floor catches shadows only, so the page background shows through
bpy.ops.mesh.primitive_plane_add(size=60, location=(4, 0, 0))
bpy.context.object.is_shadow_catcher = True

# -- light and camera
sun = bpy.data.lights.new("key", "AREA")
sun.energy, sun.size = 1500, 7
ob = bpy.data.objects.new("key", sun)
ob.location = (-1, -7, 11)
ob.rotation_euler = (Vector((5, 0, 0)) - ob.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(ob)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.75

cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
cam.ortho_scale = 13.6
camo = bpy.data.objects.new("cam", cam)
target = Vector((TX * model.T_END / 2 - 0.05, 0, 0.55))
camo.location = target + Vector((-0.74, -1.0, 0.60)) * 16
camo.rotation_euler = (target - camo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 24
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.device = "GPU"
except TypeError:
    pass                     # CPU fallback off macOS
sc.render.resolution_x, sc.render.resolution_y = RES
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
sc.render.filepath = str(OUT / "scene.png")
bpy.context.view_layer.update()


def proj(p):
    v = world_to_camera_view(sc, camo, Vector(p))
    return [v.x, v.y]


peak = HZ * float(model.density(np.array(1.7), 0.0))
anchors = {
    "res": RES,
    "slices": [{"t": t, "front": proj((TX * t, -X_MAX, 0)), "back": proj((TX * t, X_MAX, 0)),
                "top": proj((TX * t, 0, HZ * float(model.density(np.array(0.0), t))))} for t in SLICES],
    "peak0": proj((0, 1.7, peak)),
    "axis_t": [proj((0, -X_MAX - .55, 0)), proj((TX * model.T_END + .5, -X_MAX - .55, 0))],
    "axis_x": [proj((-.55, -X_MAX, 0)), proj((-.55, X_MAX, 0))],
    "path": proj((TX * 0.4, float(np.interp(0.4, times, paths[:, 2])), 0)),
}
(OUT / "anchors.json").write_text(json.dumps(anchors, indent=1))
if not MOVIE:
    bpy.ops.render.render(write_still=True)
else:
    sc.render.use_persistent_data = True
    for f in range(FRAMES):
        t = model.T_END * f / (FRAMES - 1)
        for s, obs in slices.items():
            for ob in obs:
                ob.hide_render = s > t - 1e-6
        for ob in threads:
            ob.data.bevel_factor_end = max(t / model.T_END, 1e-4)
        sweep = slice_at(t)
        sc.render.filepath = str(OUT / f"movie_{f:03d}.png")
        bpy.ops.render.render(write_still=True)
        for ob in sweep:
            bpy.data.objects.remove(ob)
