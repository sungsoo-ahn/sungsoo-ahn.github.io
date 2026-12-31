"""Render the opening scene of the ensembles post: a protein in water, with and without the outside.

    blender -b --factory-startup -P scripts/render_ensemble_separation.py -- DATA_DIR {all|inside} [WIDTH] [SAMPLES]

DATA_DIR holds 1PGB.cif (protein G, RCSB PDB, CC0) and receives separation_all.png and
separation_inside.png. Water positions are random points that avoid the protein, not a simulation,
and only a fraction of the water is drawn.
"""

from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protein_geometry as pg  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
OUT, SCENE = Path(args[0]), args[1]
WIDTH, SAMPLES = (int(a) for a in (args[2:] + ["1300", "40"][len(args) - 2:]))
HALF, SCALE = 21.0, 122.0                                  # half side of the box and image width, in angstrom
VIEW = Vector((-0.42, -1.0, 0.42)).normalized()


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


def material(color, alpha=1.0, rough=0.3):
    m = bpy.data.materials.new(color)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = srgb(color)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    return m


def spheres(points, radius, mat):
    """One sphere on every point, by vertex instancing."""
    me = bpy.data.meshes.new("points")
    me.from_pydata([tuple(map(float, p)) for p in points], [], [])
    holder = bpy.data.objects.new("points", me)
    bpy.context.collection.objects.link(holder)
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=24, ring_count=12)
    ball = bpy.context.object
    ball.data.materials.append(mat)
    bpy.ops.object.shade_smooth()
    ball.parent = holder
    holder.instance_type = "VERTS"
    holder.show_instancer_for_render = False


def rod(a, b, radius, mat):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(radius=radius, depth=(b - a).length, location=(a + b) / 2, vertices=20)
    ob = bpy.context.object
    ob.rotation_euler = (b - a).to_track_quat("Z", "Y").to_euler()
    ob.data.materials.append(mat)
    bpy.ops.object.shade_smooth()


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
rng = np.random.default_rng(4)
chain = next(iter(pg.read_chains(OUT / "1PGB.cif").values()))
protein = np.array([p for r in chain for p in r.atoms.values()])
protein -= (protein.max(0) + protein.min(0)) / 2
quat = VIEW.to_track_quat("Z", "Y")
right, up, back = (np.array(quat @ Vector(v)) for v in ((1, 0, 0), (0, 1, 0), (0, 0, -1)))

ratio = 0.56
u = rng.uniform(-1, 1, (26000, 3)) * [SCALE * 0.54, SCALE * ratio * 0.56, 38] + [0, 0, 20]
field = u[:, :1] * right + u[:, 1:2] * up + u[:, 2:] * back
box = rng.uniform(-HALF + 1.6, HALF - 1.6, (3000, 3))
keep = []
for group, count in ((field, 6500), (box, 300)):
    kept = np.empty((0, 3))
    for p in group:
        if len(kept) == count:
            break
        if group is field and np.abs(p).max() < HALF + 1.6:
            continue
        if np.linalg.norm(protein - p, axis=1).min() > 3.1 and (len(kept) == 0 or np.linalg.norm(kept - p, axis=1).min() > 2.7):
            kept = np.vstack([kept, p])
    keep.append(kept)
outside, inside = keep
print("waters outside, inside, protein atoms:", len(outside), len(inside), len(protein))


def water(points, oxygen, hydrogen):
    a = pg.unit(rng.standard_normal(points.shape))
    b = pg.unit(np.cross(a, rng.standard_normal(points.shape)))
    spheres(points, 1.15, oxygen)
    spheres(np.vstack([points + 1.0 * (np.cos(0.91) * a + s * np.sin(0.91) * b) for s in (1, -1)]), 0.62, hydrogen)


white = material("#F3EFFA")
spheres(protein, 1.55, material("#6A45E0"))
water(inside, material("#BCAAF5"), white)
if SCENE == "all":
    water(outside, material("#C6BED6"), white)
else:
    edge, glass = material("#5B3A8C"), material("#B9A3F5", alpha=0.08, rough=0.1)
    H = HALF
    for a in (-H, H):
        for b in (-H, H):
            rod((a, b, -H), (a, b, H), 0.38, edge)
            rod((a, -H, b), (a, H, b), 0.38, edge)
            rod((-H, a, b), (H, a, b), 0.38, edge)
            for c in (-H, H):
                bpy.ops.mesh.primitive_uv_sphere_add(radius=0.38, location=(a, b, c))
                bpy.context.object.data.materials.append(edge)
    bpy.ops.mesh.primitive_cube_add(size=2 * H)
    bpy.context.object.data.materials.append(glass)

light = bpy.data.lights.new("key", "AREA")
light.energy, light.size = 1500 * (SCALE / 10.6) ** 2, 70
ob = bpy.data.objects.new("key", light)
ob.location = Vector((-0.5, -0.75, 1.1)) * SCALE
ob.rotation_euler = (-ob.location).to_track_quat("-Z", "Y").to_euler()
bpy.context.collection.objects.link(ob)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
world.node_tree.nodes["Background"].inputs[1].default_value = 0.8
cam = bpy.data.cameras.new("cam")
cam.type, cam.ortho_scale, cam.clip_end = "ORTHO", SCALE, 1000
camo = bpy.data.objects.new("cam", cam)
camo.location = VIEW * 250
camo.rotation_euler = quat.to_euler()
bpy.context.collection.objects.link(camo)

sc = bpy.context.scene
sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = SAMPLES
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 16
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = True
    sc.cycles.device = "GPU"
except TypeError:
    pass
sc.render.resolution_x, sc.render.resolution_y = WIDTH, int(WIDTH * ratio)
sc.render.film_transparent = True
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
sc.render.filepath = str(OUT / f"separation_{SCENE}.png")
bpy.ops.render.render(write_still=True)
