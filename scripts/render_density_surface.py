"""Render the planar density of the Fokker-Planck post as a surface changing in time.

    blender -b --factory-startup -P scripts/render_density_surface.py -- OUT_DIR [FRAME]

Height is the exact density. Color is the exact dp/dt: rose where it falls, blue where
it rises, lavender where nothing changes.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fokker_planck_model as model

args = sys.argv[sys.argv.index("--") + 1:]
OUT = Path(args[0])
FRAMES, FIRST = 41, 5                    # earlier frames are too tall for the camera
TIMES = 1.5 * np.linspace(0, 1, FRAMES) ** 1.7
RADIUS, HEIGHT, SCALE = 4.6, 6.4, 0.5      # SCALE: |dp/dt| with full color


def linear(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


ROSE, MID, BLUE = linear("#D23F63"), linear("#E3DAFB"), linear("#3F55DC")

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()

nr, na = 150, 240
r = np.linspace(0, RADIUS, nr + 1)
a = 2 * np.pi * np.arange(na) / na
X, Y = (r[:, None] * np.cos(a)).ravel(), (r[:, None] * np.sin(a)).ravel()
i, j = np.meshgrid(np.arange(nr), np.arange(na), indexing="ij")
k = (j + 1) % na
faces = np.stack([i * na + j, (i + 1) * na + j, (i + 1) * na + k, i * na + k], -1).reshape(-1, 4)
me = bpy.data.meshes.new("density")
me.from_pydata(np.c_[X, Y, 0 * X].tolist(), [], faces.tolist())
me.shade_smooth()
lines = me.attributes.new("line", "FLOAT", "POINT")
edge = np.clip((RADIUS - np.hypot(X, Y)) / 2.2, 0, 1) ** 2
colors = me.color_attributes.new("rate", "FLOAT_COLOR", "POINT")
ob = bpy.data.objects.new("density", me)
bpy.context.collection.objects.link(ob)

mat = bpy.data.materials.new("surface")
mat.use_nodes = True
nodes, links = mat.node_tree.nodes, mat.node_tree.links
b = nodes["Principled BSDF"]
b.inputs["Roughness"].default_value = 0.55
attr = nodes.new("ShaderNodeVertexColor")
attr.layer_name = "rate"
# Thin contour lines at equal heights.
geo, sep = nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeSeparateXYZ")
wave, near, mix = nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMix")
wave.operation, wave.inputs[1].default_value = "PINGPONG", 0.055
near.operation = "LESS_THAN"
width = nodes.new("ShaderNodeAttribute")          # wider in height where steep: even width on the page
width.attribute_name = "line"
links.new(width.outputs["Fac"], near.inputs[1])
floor, both = nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath")
floor.operation, floor.inputs[1].default_value = "GREATER_THAN", 0.05
both.operation = "MULTIPLY"
mix.data_type = "RGBA"
links.new(geo.outputs["Position"], sep.inputs[0])
links.new(sep.outputs["Z"], wave.inputs[0])
links.new(sep.outputs["Z"], floor.inputs[0])
links.new(wave.outputs[0], near.inputs[0])
links.new(near.outputs[0], both.inputs[0])
links.new(floor.outputs[0], both.inputs[1])
links.new(both.outputs[0], mix.inputs["Factor"])
links.new(attr.outputs["Color"], mix.inputs[6])
links.new(attr.outputs["Alpha"], b.inputs["Alpha"])   # the sheet fades out instead of ending in a rim
mix.inputs[7].default_value = (*linear("#5B3A8C"), 1)
links.new(mix.outputs[2], b.inputs["Base Color"])
me.materials.append(mat)

light = bpy.data.lights.new("key", "AREA")
light.energy, light.size = 1100, 4
lo = bpy.data.objects.new("key", light)
lo.location = (-7, -4, 9)
lo.rotation_euler = (Vector((0, 0, 0)) - lo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(lo)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.6

cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", 10.2
camo = bpy.data.objects.new("cam", cam)
target = Vector((0, 0, 0.45))
camo.location = target + Vector((0.25, -1.0, 0.62)) * 18
camo.rotation_euler = (target - camo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 40
sc.cycles.use_denoising = True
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
sc.render.resolution_x, sc.render.resolution_y = 1200, 640
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"

for f in ([int(args[1])] if len(args) > 1 else range(FIRST, FRAMES)):
    t = TIMES[f]
    p, px, py = model.density_and_gradient_2d(X, Y, t)
    lines.data.foreach_set("value", np.minimum(0.011 * HEIGHT * np.hypot(px, py), 0.02))
    c = np.clip(model.rate_2d(X, Y, t) / SCALE, -1, 1)
    c = np.sign(c) * np.sqrt(np.abs(c))
    w = np.abs(c)[:, None]
    rgb = (1 - w) * MID + w * np.where(c[:, None] < 0, ROSE, BLUE)
    me.vertices.foreach_set("co", np.c_[X, Y, HEIGHT * p].ravel())
    colors.data.foreach_set("color", np.c_[rgb, edge].ravel())
    me.update()
    sc.render.filepath = str(OUT / f"surface_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
