"""Render the 3D scenes of the adsorption post. Every crystal comes from a CIF in scripts/cif.

    nice -n 19 blender -b --factory-startup -t 2 -P scripts/render_adsorption.py -- DATA_DIR KIND [FRAME ...]

KIND is `mof` (movie.npz: methane in one MOF-5 cell while the pressure rises), `routes` (routes.npz: the same cell at
65 bar, the Monte Carlo snapshots, then the empty framework with its depth map), `plane` (plane.npz: the plane of
the two-dimensional example), or `frameworks` (four crystals).
"""

import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import crystal  # noqa: E402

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


def network(kinds, xyz):
    """Atoms and bonds as one mesh per element, so that thousands of atoms stay cheap."""
    colors = {"O": ("#C58AA4", 0.5), "C": ("#8C88A3", 0.45), "H": ("#F1EEF8", 0.28)}
    metal = ("#4653C4", 0.85)
    made = []
    for k in sorted(set(kinds)):
        color, size = colors.get(k, metal)
        points = bpy.data.meshes.new(k)
        points.from_pydata([tuple(r) for r, q in zip(xyz, kinds) if q == k], [], [])
        holder = bpy.data.objects.new(k, points)
        bpy.context.collection.objects.link(holder)
        one = ball(size, material(k, color), 20)
        one.parent, holder.instance_type = holder, "VERTS"
        made += [holder, one]
    kinds, ring = np.array(kinds), np.linspace(0, 2 * np.pi, 10, endpoint=False)
    points, faces = [], []
    for i in range(len(xyz)):
        gap = np.linalg.norm(xyz[:i] - xyz[i], axis=1)
        for j in np.flatnonzero(gap < 2.6):
            pair = {kinds[i], kinds[j]}
            limit = 1.2 if "H" in pair else 1.65 if pair <= {"C", "O"} else 2.35 if "O" in pair else 0
            if gap[j] < limit and pair not in ({"H"}, {"O"}):
                along = (xyz[j] - xyz[i]) / gap[j]
                side = np.cross(along, np.eye(3)[np.abs(along).argmin()])
                side /= np.linalg.norm(side)
                circle = 0.17 * (np.cos(ring)[:, None] * side + np.sin(ring)[:, None] * np.cross(along, side))
                at = len(points)
                points += [*(xyz[i] + circle), *(xyz[j] + circle)]
                faces += [(at + k, at + (k + 1) % 10, at + 10 + (k + 1) % 10, at + 10 + k) for k in range(10)]
    mesh = bpy.data.meshes.new("bonds")
    mesh.from_pydata([tuple(q) for q in points], [], faces)
    mesh.shade_smooth()
    mesh.materials.append(material("stick", "#A7A3BC"))
    bonds = bpy.data.objects.new("bonds", mesh)
    bpy.context.collection.objects.link(bonds)
    return made + [bonds]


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
    mats = {"Zn": material("Zn", "#4653C4"), "O": material("O", "#C58AA4"), "C": material("C", "#8C88A3"),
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
elif KIND == "plane":
    d = np.load(OUT / "plane.npz")
    labels, kinds, atoms, cell = crystal.read("1516287")
    a, frames = float(cell[0, 0]), 1
    level = 5 * a / 8                           # the plane z = a/8, after moving the crystal by (a/2, 0, a/2)
    atoms = (atoms + np.array([a / 2, 0, a / 2])) % a
    low = atoms[:, 2] < level + 0.2
    network([k for k, q in zip(kinds, low) if q], atoms[low] - a / 2)
    v = d["v"].T
    depth = np.clip(-v / 5.2, 0, 1)[..., None]
    white, deep = np.array(srgb("#EEF0FF")[:3]), np.array(srgb("#27318F")[:3])
    rgb = 0.78 * (white + depth**0.7 * (deep - white))
    open_ = np.clip(1 - (v - 1) / 3, 0, 1)[..., None]
    grey = np.array(srgb("#C9C4D8")[:3])
    pixels = np.concatenate([rgb * open_ + grey * (1 - open_), 0.45 + 0.50 * open_], -1).astype(np.float32)
    image = bpy.data.images.new("energy", *v.shape, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Linear Rec.709"
    image.pixels.foreach_set(pixels.ravel())
    bpy.ops.mesh.primitive_plane_add(size=a, location=(0, 0, level - a / 2))
    m = material("sheet", "#FFFFFF", rough=0.6)
    tex = m.node_tree.nodes.new("ShaderNodeTexImage")
    tex.image = image
    b = m.node_tree.nodes["Principled BSDF"]
    m.node_tree.links.new(tex.outputs["Color"], b.inputs["Base Color"])
    m.node_tree.links.new(tex.outputs["Alpha"], b.inputs["Alpha"])
    bpy.context.object.data.materials.append(m)
    gas = material("methane", "#F0A32B", rough=0.25)
    for r in d["shots"][int(d["shown"][0]), int(d["shown"][1])]:
        if np.isfinite(r[0]):
            ball(1.86, gas, 48).location = (r[0] - a / 2, r[1] - a / 2, level - a / 2)
    light.energy, light.size = 60000, 40
    lo.location = (-35, -45, 60)
    aim(lo, (0, 0, 0))
    background[1].default_value = 0.75
    cam.ortho_scale = 36
    direction = Vector((-0.42, -1, 0.95)).normalized()
    camo.location = Vector((-0.5, 0, -3.5)) + direction * 120
    aim(camo, (-0.5, 0, -3.5))
    sc.render.resolution_x = sc.render.resolution_y = 1000

    def update(f):
        pass
else:
    skip = {"1517475": ("O2b", "C2a", "O2a"), "4132633": ("O2", "H2")}        # adsorbed CO2; one of two half-filled sites
    scenes = []
    for name in ("1516287", "1546786", "1517475", "4132633"):
        labels, kinds, atoms, cell = crystal.read(name, skip.get(name, ()))
        many = (3, 3, 2) if name == "1517475" else (2, 2, 2)
        shifts = np.stack(np.meshgrid(*[np.arange(-q, q + 1) for q in many], indexing="ij"), -1).reshape(-1, 3) @ cell
        middle = np.zeros(3) if name == "1517475" else np.diag(cell) / 2
        every = (atoms[:, None] + shifts[None]).reshape(-1, 3) - middle
        names = np.repeat(kinds, len(shifts))
        half = np.array([20.0, 20.0, 9.0 if name == "1517475" else np.diag(cell)[2] / 2 + 0.2])
        near = (np.abs(every) < half).all(1)
        scenes.append(network(list(names[near]), every[near]))
    frames = len(scenes)
    light.energy, light.size = 60000, 40
    lo.location = (-30, 40, 70)
    aim(lo, (0, 0, 0))
    background[1].default_value = 0.8
    cam.type = "PERSP"
    cam.angle = np.radians(17)
    camo.location = (0, 0, 125)
    aim(camo, (0, 0, 0))
    cam.clip_end = 400
    sc.render.resolution_x = sc.render.resolution_y = 700

    def update(f):
        for i, objects in enumerate(scenes):
            for ob in objects:
                ob.hide_render = i != f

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
