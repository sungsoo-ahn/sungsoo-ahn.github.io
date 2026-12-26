"""Render the atom boxes and the energy columns of the ensembles post.

    blender -b --factory-startup -P scripts/render_ensembles.py -- DATA_DIR KIND [FRAME ...]

KIND is kicks, nve, nvt, npt, muvt, or quanta; the data come from ensemble_model.py.
Atom color shows kinetic energy, from purple (slow) to amber (fast).
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND = Path(args[0]), args[1]
data = np.load(OUT / f"{KIND}.npz")
SIDE = 5.5


def linear(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


COLD, HOT = linear("#6A45E0"), linear("#F0A020")


def ramp(u):
    u = np.clip(u, 0, 1)[..., None]
    return (1 - u) * COLD + u * HOT


def material(name, color=None, alpha=1.0, rough=0.35, emit=0.0):
    """With color=None, color and alpha come from each object's own color."""
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    if color is None:
        info = m.node_tree.nodes.new("ShaderNodeObjectInfo")
        m.node_tree.links.new(info.outputs["Color"], b.inputs["Base Color"])
        m.node_tree.links.new(info.outputs["Alpha"], b.inputs["Alpha"])
    else:
        rgba = (*linear(color), 1)
        b.inputs["Base Color"].default_value = rgba
        b.inputs["Alpha"].default_value = alpha
        b.inputs["Emission Color"].default_value = rgba
        b.inputs["Emission Strength"].default_value = emit
    return m


def block(lo, hi, mat):
    bpy.ops.mesh.primitive_cube_add(size=1, location=[(a + b) / 2 for a, b in zip(lo, hi)])
    ob = bpy.context.object
    ob.scale = [b - a for a, b in zip(lo, hi)]
    ob.data.materials.append(mat)
    return ob


def rod(a, b, radius, mat):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=(b - a).length, location=(a + b) / 2, vertices=16)
    ob = bpy.context.object
    ob.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
S = SIDE
center, scale, res = (S / 2, S / 2, S / 2), 10.6, (544, 476)
update = lambda f: None

if KIND == "quanta":
    e = data["energy"]
    frames, side = len(e), int(np.sqrt(e.shape[1]))
    mat = material("column", rough=0.4)
    cols = [block((i, j, 0), (i + 0.78, j + 0.78, 1), mat) for i in range(side) for j in range(side)]
    block((-0.4, -0.4, -0.25), (side + 0.2, side + 0.2, 0), material("base", "#E9E2F8", rough=0.6))
    center, scale, res = (side / 2, side / 2, 2.0), 22.5, (900, 640)

    def update(f):
        for ob, q, c in zip(cols, e[f], ramp(e[f] / 14)):
            z = 0.5 * q + 0.06
            ob.scale[2], ob.location[2] = z, z / 2
            ob.color = (*c, 1)
else:
    pos, kin, alpha, height = (data[k] for k in ("pos", "kin", "alpha", "height"))
    frames, radius = len(pos), 0.17 if KIND == "kicks" else 0.46
    mat = material("atom", rough=0.25)
    atoms = []
    for _ in range(pos.shape[1]):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=32, ring_count=16)
        bpy.context.object.data.materials.append(mat)
        bpy.ops.object.shade_smooth()
        atoms.append(bpy.context.object)
    top = 7.4 if KIND == "npt" else S
    heavy = KIND == "nve"
    edge = material("edge", "#4A3F5C" if heavy else "#5B3A8C", rough=0.4)
    glass = material("glass", "#B9A3F5", alpha=0.10, rough=0.1)
    r = 0.13 if heavy else 0.05
    for a in (0, S):
        for b in (0, S):
            rod((a, b, 0), (a, b, top), r, edge)
            for z in (0, top):
                rod((a, 0, z), (a, S, z), r, edge) if b == 0 else None
                rod((0, a, z), (S, a, z), r, edge) if b == 0 else None
    block((0, S, 0), (S, S + 0.02, top), glass)
    if KIND != "muvt":
        block((-0.02, 0, 0), (0, S, top), glass)
        if KIND != "kicks":
            block((S, 0, 0), (S + 0.02, S, top), glass)
    if KIND == "kicks":
        block((S, 0, 0), (S + 0.14, S, S), material("sensor", "#16877F", alpha=0.45, emit=0.1))
    if KIND in ("nvt", "npt", "muvt"):
        block((-0.1, -0.1, -0.35), (S + 0.1, S + 0.1, -0.06), material("bath", "#F0A020", rough=0.5, emit=0.45))
    if KIND == "npt":
        lid = block((0.06, 0.06, 0), (S - 0.06, S - 0.06, 0.3), material("lid", "#16877F", alpha=0.75))
    if KIND == "muvt":
        scale = 12.6
    elif KIND == "npt":
        center = (S / 2, S / 2, 3.5)
        scale = 12.0
    elif KIND == "kicks":
        scale = 9.6

    def update(f):
        colors = ramp(kin[f] / 4.5)
        for ob, p, c, a in zip(atoms, pos[f], colors, alpha[f]):
            ob.location = p
            outside = max(-p[0], p[0] - S, 0)
            shown = 1.0 if a else float(np.clip(0.42 * (1 - outside / 2.6), 0, 1))
            ob.color = (*c, shown)
            ob.hide_render = shown < 0.02
        if KIND == "npt":
            lid.location[2] = height[f] + 0.15

bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 0, -0.36))
bpy.context.object.is_shadow_catcher = True
c = Vector(center)
light = bpy.data.lights.new("key", "AREA")
light.energy, light.size = 1500 * (scale / 10.6) ** 2, 7
ob = bpy.data.objects.new("key", light)
ob.location = c + Vector((-0.5, -0.75, 1.1)) * scale
ob.rotation_euler = (c - ob.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(ob)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", scale
camo = bpy.data.objects.new("cam", cam)
view = (-0.42, -1.0, 0.42) if KIND != "quanta" else (-0.7, -1.0, 0.85)
camo.location = c + Vector(view) * 30
camo.rotation_euler = (c - camo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 22
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 24
sc.render.use_persistent_data = True
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.device = "GPU"
except TypeError:
    pass
sc.render.resolution_x, sc.render.resolution_y = res
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
for f in [int(a) for a in args[2:]] or range(frames):
    update(f)
    sc.render.filepath = str(OUT / f"{KIND}_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
