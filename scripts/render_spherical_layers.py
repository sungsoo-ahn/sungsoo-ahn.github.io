"""Render one scene of the spherical equivariant layers post.

    blender -b --factory-startup -P scripts/render_spherical_layers.py -- DATA_DIR NAME [FRAME ...]

NAME.npz comes from spherical_layers_movies.py. Frames that already exist are kept.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

args = sys.argv[sys.argv.index("--") + 1:]
OUT, NAME = Path(args[0]), args[1]
d = np.load(OUT / f"{NAME}.npz")


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


def material(color=None, rough=0.28):
    m = bpy.data.materials.new("m")
    m.use_nodes = True
    nodes = m.node_tree.nodes
    b = nodes["Principled BSDF"]
    b.inputs["Roughness"].default_value = rough
    if color:
        b.inputs["Base Color"].default_value = srgb(color)
    else:
        tint = nodes.new("ShaderNodeVertexColor")
        tint.layer_name = "tone"
        m.node_tree.links.new(tint.outputs["Color"], b.inputs["Base Color"])
    return m


def add(kind, mat, **kw):
    getattr(bpy.ops.mesh, f"primitive_{kind}_add")(**kw)
    bpy.ops.object.shade_smooth()
    ob = bpy.context.object
    ob.data.materials.append(mat)
    ob.rotation_mode = "QUATERNION"
    return ob


def lay(ob, a, b, radius):
    """Stretch a unit cylinder (or cone) from a to b."""
    a, b = Vector(a), Vector(b)
    ob.location, ob.scale = (a + b) / 2, (radius, radius, max((b - a).length, 1e-4))
    ob.rotation_quaternion = (b - a).to_track_quat("Z", "Y") if (b - a).length > 1e-6 else ob.rotation_quaternion


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
sc = bpy.context.scene
rows, cols, grid = int(d["rows"]), int(d["cols"]), d["grid"]
frames = max(len(d[k]) for k in ("blob_radius", "arrow", "ball", "rod"))
faces = [(r * cols + c, (r + 1) * cols + c, (r + 1) * cols + (c + 1) % cols, r * cols + (c + 1) % cols)
         for r in range(rows - 1) for c in range(cols)]
tinted = material(rough=0.3)
blobs = []
for center in d["blob_center"]:
    mesh = bpy.data.meshes.new("blob")
    mesh.from_pydata(grid.tolist(), [], faces)
    mesh.color_attributes.new("tone", "FLOAT_COLOR", "POINT")
    mesh.materials.append(tinted)
    mesh.polygons.foreach_set("use_smooth", [True] * len(faces))
    ob = bpy.data.objects.new("blob", mesh)
    ob.location = center
    bpy.context.collection.objects.link(ob)
    blobs.append(ob)
paint = {}
def mat(color):
    return paint.setdefault(str(color), material(str(color)))
balls = [add("uv_sphere", mat(c), radius=float(s), segments=48, ring_count=24) for c, s in zip(d["ball_color"], d["ball_size"])]
rods = [add("cylinder", mat(c), radius=1, depth=1, vertices=24) for c in d["rod_color"]]
shafts = [add("cylinder", mat(c), radius=1, depth=1, vertices=32) for c in d["arrow_color"]]
heads = [add("cone", mat(c), radius1=1, radius2=0, depth=1, vertices=48) for c in d["arrow_color"]]
PLUS, ZERO, MINUS = (np.array(srgb(c)) for c in ("#7A53EC", "#DCD2F3", "#EFA02F"))


def update(f):
    for k, ob in enumerate(blobs):
        ob.data.vertices.foreach_set("co", (grid * d_radius[f][k][:, None]).astype(np.float32).ravel())
        t = np.clip(d_tone[f][k], -1, 1)[:, None]
        color = np.where(t > 0, ZERO + t * (PLUS - ZERO), ZERO - t * (MINUS - ZERO))
        ob.data.color_attributes["tone"].data.foreach_set("color", color.astype(np.float32).ravel())
        ob.data.update()
    for ob, p in zip(balls, d_ball[f % len(d_ball)]):
        ob.location = p
    for ob, p, w in zip(rods, d_rod[f % len(d_rod)], d["rod_width"]):
        lay(ob, p[:3], p[3:], float(w))
    for shaft, head, p, w in zip(shafts, heads, d_arrow[f % len(d_arrow)], d["arrow_width"]):
        a, b, w = p[:3], p[3:], float(w)
        length = np.linalg.norm(b - a)
        tip = min(5.2 * w, 0.6 * length)
        w = w * min(1, length / (6 * w))                                # short arrows stay arrows
        neck = b - (b - a) / max(length, 1e-9) * tip
        lay(shaft, a, neck, w)
        lay(head, neck, b, 2.5 * w)


d_radius, d_tone, d_ball, d_rod, d_arrow = (d[k] for k in ("blob_radius", "blob_tone", "ball", "rod", "arrow"))
view, width = Vector(d["view"]), float(d["width"])
cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", width
camo = bpy.data.objects.new("cam", cam)
camo.location = view * 40
camo.rotation_euler = (-view).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)
frame_axes = camo.rotation_euler.to_matrix()
for energy, size, spot in ((2600, 9, (-7, 9, 12)), (700, 12, (10, -3, 10))):    # key and fill, placed relative to the camera
    light = bpy.data.lights.new("light", "AREA")
    light.energy, light.size = energy, size
    ob = bpy.data.objects.new("light", light)
    ob.location = frame_axes @ Vector(spot)
    ob.rotation_euler = (-ob.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob)
world = bpy.data.worlds.new("w")
sc.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.62
sc.camera = camo
sc.render.engine = "BLENDER_EEVEE"                                     # light enough to run beside other work
sc.eevee.taa_render_samples = 32
sc.eevee.use_raytracing = False
sc.render.resolution_x, sc.render.resolution_y = (int(v) for v in d["res"])
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
for f in ([int(v) for v in args[2:]] or range(frames)):
    path = OUT / f"{NAME}_{f:03d}.png"
    if path.exists():
        continue
    update(f)
    sc.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
