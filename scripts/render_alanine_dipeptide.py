"""Render the simulated alanine dipeptide as balls and sticks.

    blender -b --factory-startup -P scripts/render_alanine_dipeptide.py -- DATA_DIR [--routes | --straight] [FRAME ...]

Reads DATA_DIR/ala_movie.npz (aligned snapshots of a metadynamics run), or with --routes
DATA_DIR/ala_routes.npz (two ways to change the shape, from alanine_routes.py). --straight renders
only the first route, without coloring the two bonds. The two rotatable
backbone bonds are colored: teal for phi, amber for psi.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(args.pop(0))
NAME = "route" if "--routes" in args else "straight" if "--straight" in args else "ala"
args = [a for a in args if not a.startswith("--")]
d = np.load(OUT / ("ala_movie.npz" if NAME == "ala" else "ala_routes.npz"))
XYZ, BONDS, EL = d["xyz"], d["bonds"], d["elements"]
if NAME == "straight":
    XYZ = XYZ[:len(XYZ) // 2]
PHI, PSI = tuple(sorted(d["iphi"][1:3])), tuple(sorted(d["ipsi"][1:3]))


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


def material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Roughness"].default_value = 0.28
    return m


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
mats = {"C": material("C", "#5D5470"), "N": material("N", "#4F63E0"), "O": material("O", "#D23F63"),
        "H": material("H", "#F1EEF8")}
size = {"C": 0.36, "N": 0.36, "O": 0.36, "H": 0.23}
grey, teal, amber = material("bond", "#BDB4D2"), material("phi", "#16877F"), material("psi", "#E0962A")
balls, sticks = [], []
for e in EL:
    bpy.ops.mesh.primitive_uv_sphere_add(radius=size[str(e)], segments=40, ring_count=20)
    bpy.ops.object.shade_smooth()
    bpy.context.object.data.materials.append(mats[str(e)])
    balls.append(bpy.context.object)
for i, j in BONDS:
    key = tuple(sorted((i, j)))
    colored = NAME != "straight" and key in (PHI, PSI)
    r = 0.19 if colored else 0.11
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=1, vertices=32)
    bpy.ops.object.shade_smooth()
    ob = bpy.context.object
    ob.data.materials.append((teal if key == PHI else amber) if colored else grey)
    ob.rotation_mode = "QUATERNION"
    sticks.append(ob)

low = XYZ[..., 2].min() - 0.5
bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, low))
bpy.context.object.is_shadow_catcher = True
light = bpy.data.lights.new("key", "AREA")
light.energy, light.size = 1300, 7
lo = bpy.data.objects.new("key", light)
lo.location = (-5, -7, 10)
lo.rotation_euler = (Vector((0, 0, 0)) - lo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(lo)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8

cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", 11.0
camo = bpy.data.objects.new("cam", cam)
target = Vector((0, 0, -0.2))
camo.location = target + Vector((0, -1.0, 0.35)) * 25
camo.rotation_euler = (target - camo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 20
sc.cycles.use_denoising = True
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
sc.render.resolution_x, sc.render.resolution_y = 560, 520
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"

for f in ([int(a) for a in args] or range(len(XYZ))):
    x = XYZ[f]
    for ob, p in zip(balls, x):
        ob.location = p
    for ob, (i, j) in zip(sticks, BONDS):
        v = Vector(x[j] - x[i])
        ob.location, ob.scale = (x[i] + x[j]) / 2, (1, 1, v.length)
        ob.rotation_quaternion = v.to_track_quat("Z", "Y")
    sc.render.filepath = str(OUT / f"{NAME}_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
