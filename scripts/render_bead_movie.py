"""Render one bead movie: independent copies of a bead in a sliding bowl.

    blender -b --factory-startup -P scripts/render_bead_movie.py -- OUT_DIR KIND [FIRST LAST]

KIND is forward, reverse, control, or intro (a single bead, bowl at rest first). Frames are transparent PNGs; the bowl slides to
the right in every movie because the reverse protocol is stored in forward time.
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import path_measures_model as model

args = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND = Path(args[0]), args[1]
FRAMES = 31 if KIND != "intro" else model.INTRO_STILL + model.INTRO_MOVE + 1
first, last = (int(args[2]), int(args[3])) if len(args) > 2 else (0, FRAMES - 1)
OUT.mkdir(parents=True, exist_ok=True)
BEADS, SUB = (36, 20) if KIND != "intro" else (1, 20)
HEIGHT, RADIUS, BEAD = 0.14, 4.15, 0.18 if KIND != "intro" else 0.34
COLOR = {"forward": "#16877F", "reverse": "#D08A1E", "control": "#5F6ED8", "intro": "#16877F"}[KIND]

if KIND == "intro":
    bead, centers = model.intro_bead(SUB)
    paths = bead[:, None]
else:
    rng = np.random.default_rng(model.SEEDS[KIND])
    paths, _ = model.simulate(BEADS, model.FAST, (FRAMES - 1) * SUB, rng, reverse=KIND == "reverse",
                              control=model.L / model.FAST if KIND == "control" else 0.0, dim=2)
    paths = paths[::SUB]
    centers = model.center(np.linspace(0, model.FAST, FRAMES), model.FAST)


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


def ring(r, z, thickness, mat, parent):
    bpy.ops.mesh.primitive_torus_add(major_radius=r, minor_radius=thickness, major_segments=128,
                                     minor_segments=12, location=(0, 0, z))
    ob = bpy.context.object
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    ob.parent = parent


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
bowl = bpy.data.objects.new("bowl", None)
bpy.context.collection.objects.link(bowl)
nr, na = 40, 128
verts, faces = [], []
for i in range(nr + 1):
    r = RADIUS * i / nr
    for j in range(na):
        a = 2 * np.pi * j / na
        verts.append((r * np.cos(a), r * np.sin(a), HEIGHT * r * r))
for i in range(nr):
    for j in range(na):
        k = (j + 1) % na
        faces.append((i * na + j, i * na + k, (i + 1) * na + k, (i + 1) * na + j))
me = bpy.data.meshes.new("surface")
me.from_pydata(verts, [], faces)
me.shade_smooth()
me.materials.append(material("shell", "#A98BF3", alpha=0.36, rough=0.18, emit=0.10))
shell = bpy.data.objects.new("surface", me)
bpy.context.collection.objects.link(shell)
shell.parent = bowl
rim = material("rim", "#5B3A8C", rough=0.3)
ring(RADIUS, HEIGHT * RADIUS**2, 0.045, rim, bowl)
thin = material("thin", "#7A53EC", rough=0.4)
for r in (1.35, 2.7):
    ring(r, HEIGHT * r * r, 0.014, thin, bowl)

bead_mat = material("bead", COLOR, rough=0.22, emit=0.06)
beads = []
for _ in range(BEADS):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=BEAD, segments=32, ring_count=16)
    ob = bpy.context.object
    ob.data.materials.append(bead_mat)
    bpy.ops.object.shade_smooth()
    beads.append(ob)

bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -0.03))
bpy.context.object.is_shadow_catcher = True

light = bpy.data.lights.new("key", "AREA")
light.energy, light.size = 1500, 6
ob = bpy.data.objects.new("key", light)
ob.location = (-3, -6, 11)
ob.rotation_euler = (Vector((1.5, 0, 0)) - ob.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(ob)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8

cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale = "ORTHO", 12.2
camo = bpy.data.objects.new("cam", cam)
target = Vector((model.L / 2, 0, 1.25))
camo.location = target + Vector((0, -1.0, 0.62)) * 18
camo.rotation_euler = (target - camo.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 40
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
except TypeError:
    pass
sc.render.resolution_x, sc.render.resolution_y = 720, 470
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"

for f in range(first, last + 1):
    c = float(centers[f])
    bowl.location.x = c
    for ob, (x, y) in zip(beads, paths[f]):
        # Sit on the paraboloid: offset the bead by its radius along the surface normal.
        g = 2 * HEIGHT * np.array([x - c, y])
        n = np.array([-g[0], -g[1], 1.0]) / np.sqrt(1 + g @ g)
        ob.location = np.array([x, y, HEIGHT * ((x - c) ** 2 + y * y)]) + BEAD * n
    sc.render.filepath = str(OUT / f"{KIND}_{f:03d}.png")
    bpy.ops.render.render(write_still=True)
