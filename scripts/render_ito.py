"""Render the 3D scenes of the Ito calculus post.

    blender -b --factory-startup -P scripts/render_ito.py -- OUT_DIR bowl [FIRST END]
    blender -b --factory-startup -P scripts/render_ito.py -- OUT_DIR surfaces

bowl writes bowl_###.png: beads kicked horizontally inside a bowl, with a ring at their
mean height. surfaces writes surface_{bowl,saddle,hill}.png: a point, eight kicks of equal
length around it, and an arrow from the point to the mean height of the kicked points.
generate_ito_figures.py composes both and typesets the labels in LaTeX.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ito_model as model

args = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND = Path(args[0]), args[1]
OUT.mkdir(parents=True, exist_ok=True)


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


def material(name, color, alpha=1.0, rough=0.3, emit=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    b.inputs["Emission Color"].default_value = srgb(color)
    b.inputs["Emission Strength"].default_value = emit
    return m


def link(ob):
    bpy.context.collection.objects.link(ob)
    return ob


def tube(points, radius, mat, closed=False):
    cu = bpy.data.curves.new("tube", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution, cu.use_fill_caps = "3D", radius, 4, True
    s = cu.splines.new("POLY")
    s.points.add(len(points) - 1)
    s.points.foreach_set("co", np.c_[points, np.ones(len(points))].ravel())
    s.use_cyclic_u = closed
    cu.materials.append(mat)
    return link(bpy.data.objects.new("tube", cu))


def ball(location, radius, mat):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=32, ring_count=16, location=location)
    ob = bpy.context.object
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    return ob


def circle(r, height, n=160):
    a = 2 * np.pi * np.arange(n) / n
    x, y = r * np.cos(a), r * np.sin(a)
    return np.c_[x, y, height(x, y)]


def patch(height, radius, mat):
    nr, na = 60, 160
    r = np.linspace(0, radius, nr + 1)
    a = 2 * np.pi * np.arange(na) / na
    X, Y = (r[:, None] * np.cos(a)).ravel(), (r[:, None] * np.sin(a)).ravel()
    i, j = np.meshgrid(np.arange(nr), np.arange(na), indexing="ij")
    k = (j + 1) % na
    faces = np.stack([i * na + j, i * na + k, (i + 1) * na + k, (i + 1) * na + j], -1).reshape(-1, 4)
    me = bpy.data.meshes.new("patch")
    me.from_pydata(np.c_[X, Y, height(X, Y)].tolist(), [], faces.tolist())
    me.shade_smooth()
    me.materials.append(mat)
    return link(bpy.data.objects.new("patch", me))


def aim(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def stage(light_at, target, view, scale, res, samples=48):
    light = bpy.data.lights.new("key", "AREA")
    light.energy, light.size = 1100, 6
    lo = link(bpy.data.objects.new("key", light))
    lo.location = light_at
    aim(lo, (0, 0, 0))
    world = bpy.data.worlds.new("w")
    bpy.context.scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.75
    cam = bpy.data.cameras.new("cam")
    cam.type, cam.ortho_scale = "ORTHO", scale
    camo = link(bpy.data.objects.new("cam", cam))
    camo.location = Vector(target) + Vector(view) * 18
    aim(camo, target)
    sc = bpy.context.scene
    sc.camera = camo
    sc.render.engine = "CYCLES"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.cycles.transparent_max_bounces = 16
    sc.render.use_persistent_data = True
    prefs = bpy.context.preferences.addons["cycles"].preferences
    try:
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for d in prefs.devices:
            d.use = True
        sc.cycles.device = "GPU"
        sc.cycles.denoising_use_gpu = True
    except TypeError:
        pass                 # CPU fallback off macOS
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"
    return sc


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
shell = material("shell", "#A98BF3", alpha=0.36, rough=0.18, emit=0.10)
rim = material("rim", "#5B3A8C")
thin = material("thin", "#7A53EC", rough=0.4)

if KIND == "bowl":
    c, R, bead = model.HEIGHT, model.RADIUS, 0.062
    z = lambda x, y: c * (x * x + y * y)
    patch(z, R, shell)
    tube(circle(R, z), 0.03, rim, closed=True)
    teal, amber = material("bead", "#16877F", rough=0.22, emit=0.06), material("level", "#D08A1E", emit=0.25)
    paths = model.bead_paths()
    beads = [ball((0, 0, 0), bead, teal)]
    beads += [link(bpy.data.objects.new("bead", beads[0].data)) for _ in range(model.BEADS - 1)]  # one shared mesh
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, -0.03))
    bpy.context.object.is_shadow_catcher = True
    sc = stage((-3, -6, 11), (0, 0, 1.28), (0, -1.0, 0.80), 6.0, (900, 720), samples=20)
    frames = range(*map(int, args[2:4])) if len(args) > 2 else range(model.FRAMES)
    for f in frames:
        for ob, (x, y) in zip(beads, paths[f]):
            g = 2 * c * np.array([x, y])            # sit on the surface, along its normal
            n = np.array([-g[0], -g[1], 1.0]) / np.sqrt(1 + g @ g)
            ob.location = np.array([x, y, z(x, y)]) + bead * n
        mean = model.mean_height(paths[f:f + 1])[0]
        level = tube(circle(max(np.sqrt(mean), 0.02), z), 0.032, amber, closed=True)
        sc.render.filepath = str(OUT / f"bowl_{f:03d}.png")
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(level)
else:
    R, sigma, k, lift = 1.7, 1.15, 0.40, 1.5
    shapes = {"bowl": lambda x, y: lift - 0.9 + k * (x * x + y * y),
              "saddle": lambda x, y: lift + k * (x * x - y * y),
              "hill": lambda x, y: lift + 0.9 - k * (x * x + y * y)}
    dark = material("center", "#231533", rough=0.25)
    up, down = material("up", "#16877F", emit=0.1), material("down", "#C7506B", emit=0.1)
    bpy.ops.mesh.primitive_plane_add(size=60, location=(0, 0, 0))
    bpy.context.object.is_shadow_catcher = True
    sc = stage((-4, -5, 11), (0, 0, lift), (0.42, -1.0, 0.62), 4.4, (900, 860), samples=64)
    keep = set(bpy.data.objects)
    for name, z in shapes.items():
        patch(z, R, shell)
        tube(circle(R, z), 0.026, rim, closed=True)
        tube(circle(sigma, z), 0.012, thin, closed=True)
        for a in (0, np.pi / 2):                    # the two principal directions
            s = np.linspace(-R, R, 80)
            x, y = s * np.cos(a), s * np.sin(a)
            tube(np.c_[x, y, z(x, y)], 0.009, thin)
        z0 = float(z(0.0, 0.0))
        ends = circle(sigma, z, 8)
        for p in ends:
            d = p[2] - z0
            ball(p, 0.085, up if d > 1e-9 else down if d < -1e-9 else thin)
        ball((0, 0, z0), 0.105, dark)
        change = ends[:, 2].mean() - z0
        print(name, "mean change", change, "expected", {"bowl": k, "saddle": 0, "hill": -k}[name] * sigma**2)
        if abs(change) > 1e-9:
            mat, sign = (up, 1) if change > 0 else (down, -1)
            tip = z0 + change
            tube(np.array([(0, 0, z0), (0, 0, tip - 0.2 * sign)]), 0.035, mat)
            bpy.ops.mesh.primitive_cone_add(radius1=0.1, depth=0.22, location=(0, 0, tip - 0.11 * sign),
                                            rotation=(0 if sign > 0 else np.pi, 0, 0))
            bpy.context.object.data.materials.append(mat)
        sc.render.filepath = str(OUT / f"surface_{name}.png")
        bpy.ops.render.render(write_still=True)
        for ob in [o for o in bpy.data.objects if o not in keep]:
            bpy.data.objects.remove(ob)
