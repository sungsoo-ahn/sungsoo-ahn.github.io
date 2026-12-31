"""Render the two-valley landscape, the bead, and the bias that fills the valleys.

    blender -b --factory-startup -P scripts/render_enhanced_sampling.py -- DATA_DIR KIND [FRAME ...]

KIND is stuck, fill, wrong, or round (hills in both coordinates); the input is DATA_DIR/KIND.npz. Height is U + V in kT; the sheet ends where U = CAP.
Purple is the bare landscape and amber is the bias that has been added.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND = Path(args[0]), args[1]
data = np.load(OUT / f"{KIND}.npz")
H, TILT, K, A = 8.0, 1.0, 2.0, 0.5            # as in enhanced_sampling_model.py
CAP, ZS, XS, BEAD = 11.5, 0.19, 2.2, 0.17      # kT, height per kT, stretch along x, bead radius
AXIS = int(KIND == "wrong")


def linear(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


LOW, HIGH, SAND, BEADC = linear("#8E6BF0"), linear("#E4DAFD"), linear("#F0A32B"), linear("#D23F63")


def potential(x, y):
    return H * (x * x - 1) ** 2 + TILT * x + 0.5 * K * (y - A * x) ** 2 + 1.0


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
nx, ny = 260, 200
# Stretch each row to the energy cap, so the sheet ends in a smooth curve.
fine = np.linspace(-1.8, 1.8, 20001)
inside = fine[potential(fine, A * fine) < CAP]
gx = inside[0] + (inside[-1] - inside[0]) * (1 - np.cos(np.linspace(0, np.pi, nx))) / 2
half = np.sqrt(np.maximum(2 * (CAP - potential(gx, A * gx)) / K, 0))
half = 2.7 * np.tanh(half / 2.7)
X = np.repeat(gx, ny)
Y = (A * gx[:, None] + half[:, None] * np.linspace(-1, 1, ny)).ravel()
U = potential(X, Y)
i, j = (g.ravel() for g in np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing="ij"))
faces = np.stack([i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1], -1)
me = bpy.data.meshes.new("landscape")
me.from_pydata(np.c_[X, Y, 0 * X].tolist(), [], faces.tolist())
me.shade_smooth()
colors = me.color_attributes.new("tone", "FLOAT_COLOR", "POINT")
ob = bpy.data.objects.new("landscape", me)
bpy.context.collection.objects.link(ob)

mat = bpy.data.materials.new("surface")
mat.use_nodes = True
nodes, links = mat.node_tree.nodes, mat.node_tree.links
b = nodes["Principled BSDF"]
b.inputs["Roughness"].default_value = 0.38
attr = nodes.new("ShaderNodeVertexColor")
attr.layer_name = "tone"
geo, sep = nodes.new("ShaderNodeNewGeometry"), nodes.new("ShaderNodeSeparateXYZ")
wave, near, mix = nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMath"), nodes.new("ShaderNodeMix")
wave.operation, wave.inputs[1].default_value = "PINGPONG", ZS     # one contour line every 2 kT
near.operation, near.inputs[1].default_value = "LESS_THAN", 0.012
mix.data_type = "RGBA"
links.new(geo.outputs["Position"], sep.inputs[0])
links.new(sep.outputs["Z"], wave.inputs[0])
links.new(wave.outputs[0], near.inputs[0])
links.new(near.outputs[0], mix.inputs["Factor"])
# Scale the line threshold with the slope, so lines stay thin where the surface is flat.
split, dot, flat, thin = (nodes.new(k) for k in ("ShaderNodeSeparateXYZ", "ShaderNodeMath", "ShaderNodeMath", "ShaderNodeMath"))
dot.operation, flat.operation, thin.operation = "ARCCOSINE", "MULTIPLY", "MINIMUM"
flat.inputs[1].default_value, thin.inputs[1].default_value = 0.024, 0.014
links.new(geo.outputs["Normal"], split.inputs[0])
links.new(split.outputs["Z"], dot.inputs[0])
links.new(dot.outputs[0], flat.inputs[0])
links.new(flat.outputs[0], thin.inputs[0])
links.new(thin.outputs[0], near.inputs[1])
links.new(attr.outputs["Color"], mix.inputs[6])
mix.inputs[7].default_value = (*linear("#5B3A8C"), 1)
links.new(mix.outputs[2], b.inputs["Base Color"])
me.materials.append(mat)

bpy.ops.mesh.primitive_uv_sphere_add(radius=BEAD, segments=48, ring_count=24)
bead = bpy.context.object
bpy.ops.object.shade_smooth()
bm = bpy.data.materials.new("bead")
bm.use_nodes = True
p = bm.node_tree.nodes["Principled BSDF"]
p.inputs["Base Color"].default_value = (*BEADC, 1)
p.inputs["Roughness"].default_value = 0.2
bead.data.materials.append(bm)

bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -0.02))
bpy.context.object.is_shadow_catcher = True
light = bpy.data.lights.new("key", "AREA")
light.energy, light.size = 1300, 11
lo = bpy.data.objects.new("key", light)
lo.location = (-7, -5, 10)
lo.rotation_euler = (Vector((0, 0, 0)) - lo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(lo)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8

cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", 9.0 if KIND in ("fill", "round") else 8.6
camo = bpy.data.objects.new("cam", cam)
target = Vector((0, 0, 1.95 if KIND in ("fill", "round") else 1.3))
camo.location = target + Vector((0.22, -1.0, 0.95)) * 18
camo.rotation_euler = (target - camo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 24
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
sc.render.resolution_x, sc.render.resolution_y = 720, 540
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"

for f in ([int(a) for a in args[2:]] or range(len(data["pos"]))):
    x, y = data["pos"][f]
    if "bias" in data:
        def bias(u, v):
            return np.interp(v if AXIS else u, data["grid"], data["bias"][f])
    elif "spots" in data:
        n = data["hills"][f]
        spots, high = data["spots"][:n], data["high"][:n]

        def bias(u, v):
            u, v = np.asarray(u, float), np.asarray(v, float)
            total = np.zeros(u.shape)
            for (a, b), h in zip(spots, high):
                total += h * np.exp(-((u - a) ** 2 + (v - b) ** 2) / (2 * float(data["width"]) ** 2))
            return total
    else:
        def bias(u, v):
            return 0.0 * np.asarray(u)
    V = bias(X, Y)

    def height(u, v):
        return ZS * (potential(u, v) + bias(u, v))

    w = np.clip(V / 6.0, 0, 1)[:, None] ** 0.7
    base = LOW + np.clip(U / CAP, 0, 1)[:, None] ** 0.8 * (HIGH - LOW)
    rgb = (1 - w) * base + w * SAND
    me.vertices.foreach_set("co", np.c_[XS * X, Y, height(X, Y)].ravel())
    colors.data.foreach_set("color", np.c_[rgb, np.ones(len(V))].ravel())
    me.update()
    e = 1e-3
    g = np.array([(height(x + e, y) - height(x - e, y)) / (2 * e * XS), (height(x, y + e) - height(x, y - e)) / (2 * e)])
    n = np.array([-g[0], -g[1], 1.0]) / np.sqrt(1 + g @ g)
    bead.location = np.array([XS * x, y, float(height(x, y))]) + BEAD * n
    sc.render.filepath = str(OUT / f"{KIND}_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
