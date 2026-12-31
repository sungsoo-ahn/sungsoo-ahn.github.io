"""Render the 3D scenes of the adsorption post.

    blender -b --factory-startup -P scripts/render_adsorption.py -- DATA_DIR mof [FRAME ...]
    blender -b --factory-startup -P scripts/render_adsorption.py -- DATA_DIR tube [FRAME ...]
    blender -b --factory-startup -P scripts/render_adsorption.py -- DATA_DIR routes [FRAME ...]

`mof` reads movie.npz (methane in one MOF-5 cell while the pressure rises), `tube` reads
tube.npz (Monte Carlo moves of hard beads in a tube), and `routes` reads routes.npz (the same cell
at 65 bar: the Monte Carlo snapshots, then the empty framework with its depth map).
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND = Path(args[0]), args[1]


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


def material(name, color, alpha=1.0, rough=0.3):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    return m


def ball(radius, mat, segments=24):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=segments, ring_count=segments // 2)
    bpy.ops.object.shade_smooth()
    ob = bpy.context.object
    ob.data.materials.append(mat)
    return ob


def copies(ob, count):
    out = [ob]
    for _ in range(count - 1):
        c = ob.copy()
        bpy.context.collection.objects.link(c)
        out.append(c)
    return out


def rod(a, b, radius, mat):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=(b - a).length, vertices=16, location=(a + b) / 2)
    ob = bpy.context.object
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (b - a).to_track_quat("Z", "Y")
    bpy.ops.object.shade_smooth()
    ob.data.materials.append(mat)
    return ob


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
light = bpy.data.lights.new("key", "AREA")
lo = bpy.data.objects.new("key", light)
bpy.context.collection.objects.link(lo)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
background = world.node_tree.nodes["Background"].inputs
background[0].default_value = (1, 1, 1, 1)
cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
camo = bpy.data.objects.new("cam", cam)
bpy.context.collection.objects.link(camo)
sc = bpy.context.scene


def aim(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


if KIND in ("mof", "routes"):
    d = np.load(OUT / ("movie.npz" if KIND == "mof" else "routes.npz"))
    a, atoms, kinds, pos = float(d["a"]), d["atoms"], [str(k) for k in d["kinds"]], d["pos"]
    frames = len(pos)
    parent = bpy.data.objects.new("cell", None)
    bpy.context.collection.objects.link(parent)
    mats = {"Zn": material("Zn", "#7A53EC"), "O": material("O", "#D9577A"), "C": material("C", "#8C83A3"),
            "H": material("H", "#F1EEF8")}
    if KIND == "routes":        # a quiet framework: here color says which method a density comes from
        mats = {"Zn": material("Zn", "#6F6880"), "O": material("O", "#ABA4BA"), "C": material("C", "#9890A9"),
                "H": material("H", "#EDEAF2")}
    size = {"Zn": 0.85, "O": 0.5, "C": 0.45, "H": 0.28}
    proto = {k: ball(size[k], mats[k]) for k in mats}
    for k, r in zip(kinds, atoms - a / 2):
        c = proto[k[0] if k != "Zn" else "Zn"].copy()
        c.location, c.parent = r, parent
        bpy.context.collection.objects.link(c)
    for p in proto.values():
        p.hide_render = True
    stick = material("stick", "#A79DBE")
    x = atoms - a / 2
    for i in range(len(x)):
        for j in range(i):
            pair, dist = {kinds[i][0], kinds[j][0]}, np.linalg.norm(x[i] - x[j])
            limit = 1.2 if "H" in pair else 2.1 if "Z" in pair and "O" in pair else 0 if "Z" in pair else 1.65
            if dist < limit and pair != {"H"} and pair != {"O"}:
                rod(x[i], x[j], 0.17, stick).parent = parent
    gas = copies(ball(1.3, material("methane", "#F0A32B", rough=0.25), 32), pos.shape[1])
    for g in gas:
        g.parent = parent
    light.energy, light.size = 60000, 40
    lo.location = (-35, -45, 60)
    aim(lo, (0, 0, 0))
    background[1].default_value = 0.75
    cam.ortho_scale = 41
    camo.location = Vector((0, -1, 0.42)) * 120
    aim(camo, (0, 0, 0))
    sc.render.resolution_x = sc.render.resolution_y = 640

    def update(f):
        turn = 14 + 26 * f / (frames - 1) if KIND == "mof" else 14
        parent.rotation_euler = (0, 0, np.radians(turn))
        for g, r in zip(gas, pos[f] if f < frames else np.full((len(gas), 3), np.nan)):
            g.hide_render = bool(np.isnan(r[0]))
            if not g.hide_render:
                g.location = r - a / 2
else:
    d = np.load(OUT / "tube.npz")
    inside, mark, extra = d["inside"], d["mark"], d["extra"]       # beads, color of each bead, bead above
    frames, length = len(inside), float(d["length"])
    colors = [material("bead", "#7A53EC", rough=0.22), material("yes", "#1E9E8F", rough=0.22),
              material("no", "#D23F63", rough=0.22)]
    sets = [copies(ball(0.49, m, 48), inside.shape[1] + 1) for m in colors]
    glass = material("glass", "#B9A6F2", alpha=0.20, rough=0.05)
    rod((-0.5, 0, 0), (length + 0.5, 0, 0), 0.60, glass)
    cap = material("cap", "#E0962A", rough=0.35)
    for s in (-0.62, length + 0.62):
        rod((s - 0.12, 0, 0), (s + 0.12, 0, 0), 0.72, cap)
    light.energy, light.size = 1300, 8
    lo.location = (length / 2 - 4, -8, 9)
    aim(lo, (length / 2, 0, 0))
    background[1].default_value = 0.85
    cam.ortho_scale = length + 2.0
    target = Vector((length / 2, 0, 0.55))
    camo.location = target + Vector((0, -1, 0.10)) * 30
    aim(camo, target)
    sc.render.resolution_x, sc.render.resolution_y = 1000, 260

    def update(f):
        for s in sets:
            for ob in s:
                ob.hide_render = True
        for i, x in enumerate(inside[f]):
            if x >= 0:
                ob = sets[mark[f, i]][i]
                ob.hide_render, ob.location = False, (x, 0, 0)
        if extra[f, 0] >= 0:
            ob = sets[int(extra[f, 1])][-1]
            ob.hide_render, ob.location = False, (extra[f, 0], 0, 1.25)

sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 20
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 16
sc.render.use_persistent_data = True
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = True
    sc.cycles.device = "GPU"
except TypeError:
    pass
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
for f in ([int(v) for v in args[2:]] or range(frames + (KIND == "routes"))):
    update(f)
    sc.render.filepath = str(OUT / f"{KIND}_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
if KIND == "routes" and f == frames:        # distance from the camera, so that the density can go behind atoms
    sc.view_layers[0].use_pass_z = True
    sc.render.image_settings.media_type = "MULTI_LAYER_IMAGE"
    sc.render.image_settings.file_format = "OPEN_EXR_MULTILAYER"
    sc.render.image_settings.color_depth = "32"
    sc.cycles.samples = 1
    sc.render.filepath = str(OUT / "routes_depth.exr")
    bpy.ops.render.render(write_still=True)
