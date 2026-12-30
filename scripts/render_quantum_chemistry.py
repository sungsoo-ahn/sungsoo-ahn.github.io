"""Render the 3D scenes of the quantum chemistry post.

    blender -b --factory-startup -P scripts/render_quantum_chemistry.py -- DATA_DIR KIND [FRAME ...]

KIND is bond (density of H2 as shells), atom (hydrogen cloud squeezed), pair_hf, pair_same, pair_exact
(density of electron 2 given electron 1), box (two electrons in a box), scf (density while the SCF loop runs), or sphere (all states of the
two-site molecule). bond, pair, and scf read files written by quantum_chemistry_model.py; the rest is analytic.
"""

import json
import os
import sys
from pathlib import Path

import bpy
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import two_site_model as two

args = sys.argv[sys.argv.index("--") + 1:]
OUT, KIND = Path(args[0]), args[1]


def linear(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


PURPLE, PALE, MID = linear("#7A53EC"), linear("#DDD0FC"), linear("#CDBBFA")
ROSE, BLUE, AMBER, TEAL, INK = (linear(c) for c in ("#D23F63", "#3F55DC", "#F0A32B", "#1E9E8F", "#5B3A8C"))


def material(name, color, alpha=1.0, rough=0.3):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Alpha"].default_value = alpha
    return m


def film(name, color, face, edge):
    """Glassy shell: clear when seen face on, denser toward its outline."""
    m = material(name, color, rough=0.12)
    nodes, links = m.node_tree.nodes, m.node_tree.links
    lw, ramp = nodes.new("ShaderNodeLayerWeight"), nodes.new("ShaderNodeMapRange")
    lw.inputs["Blend"].default_value = 0.35
    ramp.inputs["To Min"].default_value, ramp.inputs["To Max"].default_value = face, edge
    links.new(lw.outputs["Facing"], ramp.inputs["Value"])
    links.new(ramp.outputs[0], nodes["Principled BSDF"].inputs["Alpha"])
    return m


def ball(radius, mat, segments=48):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=radius, segments=segments, ring_count=segments // 2)
    bpy.ops.object.shade_smooth()
    ob = bpy.context.object
    ob.data.materials.append(mat)
    return ob


def tube(radius, mat):
    curve = bpy.data.curves.new("tube", "CURVE")
    curve.dimensions, curve.bevel_depth, curve.bevel_resolution = "3D", radius, 5
    ob = bpy.data.objects.new("tube", curve)
    ob.data.materials.append(mat)
    bpy.context.collection.objects.link(ob)
    return ob


def bend(ob, points):
    ob.data.splines.clear()
    if len(points) < 2:
        return
    s = ob.data.splines.new("POLY")
    s.points.add(len(points) - 1)
    s.points.foreach_set("co", np.c_[points, np.ones(len(points))].ravel())


def mesh(name, verts, faces, mat):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], np.asarray(faces).tolist())
    me.shade_smooth()
    me.materials.append(mat)
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def painted(contour=None, width=0.011, rough=0.34, signed=False):
    """Material that shows the vertex color, with thin lines at equal heights."""
    mat = material("painted", MID, rough=rough)
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    b = nodes["Principled BSDF"]
    attr = nodes.new("ShaderNodeVertexColor")
    attr.layer_name = "tone"
    if contour is None:
        links.new(attr.outputs["Color"], b.inputs["Base Color"])
        return mat
    kinds = "NewGeometry SeparateXYZ Math Math Math Math Mix SeparateXYZ Math Math Math".split()
    geo, sep, wave, near, floor, both, mix, split, slope, flat, thin = (nodes.new("ShaderNode" + k) for k in kinds)
    wave.operation, wave.inputs[1].default_value = "PINGPONG", contour / 2
    near.operation = "LESS_THAN"
    floor.operation, floor.inputs[1].default_value = "GREATER_THAN", -100 if signed else contour / 2
    both.operation, mix.data_type = "MULTIPLY", "RGBA"
    slope.operation, flat.operation, thin.operation = "ARCCOSINE", "MULTIPLY", "MINIMUM"
    flat.inputs[1].default_value, thin.inputs[1].default_value = 2.2 * width, width
    links.new(geo.outputs["Position"], sep.inputs[0])
    links.new(sep.outputs["Z"], wave.inputs[0])
    links.new(sep.outputs["Z"], floor.inputs[0])
    links.new(geo.outputs["Normal"], split.inputs[0])
    links.new(split.outputs["Z"], slope.inputs[0])
    links.new(slope.outputs[0], flat.inputs[0])
    links.new(flat.outputs[0], thin.inputs[0])
    links.new(thin.outputs[0], near.inputs[1])
    links.new(wave.outputs[0], near.inputs[0])
    links.new(near.outputs[0], both.inputs[0])
    links.new(floor.outputs[0], both.inputs[1])
    links.new(both.outputs[0], mix.inputs["Factor"])
    links.new(attr.outputs["Color"], mix.inputs[6])
    mix.inputs[7].default_value = (*INK, 1)
    links.new(mix.outputs[2], b.inputs["Base Color"])
    return mat


def sheet(x, y, mat):
    """An elliptical sheet over the plane; returns its object, base points, and a painter."""
    rr, aa = np.linspace(0, 1, 150), 2 * np.pi * np.arange(260) / 260
    X, Y = (rr[:, None] * np.cos(aa) * x).ravel(), (rr[:, None] * np.sin(aa) * y).ravel()
    i, j = (g.ravel() for g in np.meshgrid(np.arange(149), np.arange(260), indexing="ij"))
    k = (j + 1) % 260
    ob = mesh("sheet", np.c_[X, Y, 0 * X], np.stack([i * 260 + j, (i + 1) * 260 + j, (i + 1) * 260 + k, i * 260 + k], -1), mat)
    tone = ob.data.color_attributes.new("tone", "FLOAT_COLOR", "POINT")

    def put(z, rgb):
        ob.data.vertices.foreach_set("co", np.c_[X, Y, z].ravel())
        tone.data.foreach_set("color", np.c_[rgb, np.ones(len(X))].ravel())
        ob.data.update()
    return X, Y, put


def sampler(x, y, X, Y):
    """Bilinear interpolation from the grid (x, y) to the sheet points."""
    fx, fy = (X - x[0]) / (x[1] - x[0]), (Y - y[0]) / (y[1] - y[0])
    i, j = np.clip(fx.astype(int), 0, len(x) - 2), np.clip(fy.astype(int), 0, len(y) - 2)
    u, v = fx - i, fy - j
    return lambda g: ((1 - u) * (1 - v) * g[i, j] + u * (1 - v) * g[i + 1, j]
                      + (1 - u) * v * g[i, j + 1] + u * v * g[i + 1, j + 1])


bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete()
light = bpy.data.lights.new("key", "AREA")
lo = bpy.data.objects.new("key", light)
bpy.context.collection.objects.link(lo)
world = bpy.data.worlds.new("w")
bpy.context.scene.world = world
world.use_nodes = True
back = world.node_tree.nodes["Background"].inputs
back[0].default_value, back[1].default_value = (1, 1, 1, 1), 0.7
cam = bpy.data.cameras.new("cam")
cam.type = "ORTHO"
camo = bpy.data.objects.new("cam", cam)
bpy.context.collection.objects.link(camo)
sc = bpy.context.scene


def aim(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def view(target, direction, scale, size, energy=1200, soft=7, sun=(-7, -5, 10)):
    camo.location = Vector(target) + Vector(direction) * 20
    aim(camo, target)
    cam.ortho_scale = scale
    sc.render.resolution_x, sc.render.resolution_y = size
    light.energy, light.size = energy, soft
    lo.location = sun
    aim(lo, target)


anchors = {}

if KIND == "bond":
    d = np.load(OUT / "bond.npz")
    frames = len(d["R"])
    skins = [film("s0", linear("#A98BF7"), 0.05, 0.55), film("s1", linear("#7F55EE"), 0.12, 0.75),
             film("s2", linear("#5A32D0"), 0.22, 0.9)]
    nuclei = [ball(0.17, material("nucleus", ROSE, rough=0.2)) for _ in range(2)]
    shells = []
    view((0, 0, 0), (0.12, -1, 0.35), 13.2, (900, 520), 1500, 9)

    def update(f):
        for ob in shells:
            bpy.data.objects.remove(ob)
        shells.clear()
        for k, skin in enumerate(skins):
            shells.append(mesh(f"shell{k}", d[f"v{k}_{f}"], d[f"t{k}_{f}"], skin))
        for s, ob in zip((-1, 1), nuclei):
            ob.location = (s * d["R"][f] / 2, 0, 0)

elif KIND == "atom":
    zeta = two.ZETAS
    frames = len(zeta)
    rng = np.random.default_rng(4)
    n = 900
    r = rng.gamma(3, 0.5, n)                    # radial density 4 r^2 exp(-2r) of the 1s orbital
    u = rng.normal(size=(n, 3))
    pts = r[:, None] * u / np.linalg.norm(u, axis=1, keepdims=True)
    proto = ball(0.075, material("dot", PURPLE, rough=0.25), 16)
    dots = [proto]
    for _ in range(n - 1):
        c = proto.copy()
        bpy.context.collection.objects.link(c)
        dots.append(c)
    ball(0.16, material("nucleus", ROSE, rough=0.2))
    view((0, 0, 0), (0.1, -1, 0.3), 9.4, (620, 620), 1500, 9)

    def update(f):
        for ob, p in zip(dots, pts):
            ob.location = p / zeta[f]

elif KIND.startswith("pair"):
    d = np.load(OUT / "pair.npz")
    first, field = d["first"], d[KIND.split("_")[1]]
    frames = len(first)
    X, Y, put = sheet(4.1, 2.5, painted(0.22))
    read = sampler(d["x"], d["y"], X, Y)
    bead = ball(0.17, material("bead", ROSE, rough=0.2))
    view((0, 0, 0.45), (0.12, -1.0, 0.75), 8.9, (640, 470), 1100, 6)
    HEIGHT = 11.0

    def height(p):
        return HEIGHT * p

    def update(f):
        p = read(field[f])
        z = height(p)
        w = np.clip(z / 1.9, 0, 1)[:, None] ** 0.75
        put(z, (1 - w) * PALE + w * PURPLE)
        here = np.argmin((X - first[f, 0]) ** 2 + (Y - first[f, 1]) ** 2)
        bead.location = (first[f, 0], first[f, 1], z[here] + 0.17)

elif KIND == "box":
    # Psi(x1, x2) over the square of configurations: the product of the two lowest states, then its antisymmetric part.
    MORPH, SWING, m = 18, 26, 161
    frames = MORPH + SWING
    g = np.linspace(0, 1, m)
    X1, X2 = (c.ravel() for c in np.meshgrid(g, g, indexing="ij"))
    i, j = (c.ravel() for c in np.meshgrid(np.arange(m - 1), np.arange(m - 1), indexing="ij"))
    SIDE, TALL = 5.0, 0.62
    flat = np.c_[(X1 - 0.5) * SIDE, (X2 - 0.5) * SIDE]
    ob = mesh("psi", np.c_[flat, 0 * X1], np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1], -1),
              painted(0.25, signed=True))
    tone = ob.data.color_attributes.new("tone", "FLOAT_COLOR", "POINT")
    diagonal = tube(0.035, material("diagonal", linear("#2A1745")))
    rim = tube(0.02, material("rim", INK))
    h = SIDE / 2
    bend(rim, [(-h, -h, 0), (h, -h, 0), (h, h, 0), (-h, h, 0), (-h, -h, 0)])

    def psi(a, b, w):
        one, two_ = (lambda x: np.sqrt(2) * np.sin(np.pi * x)), (lambda x: np.sqrt(2) * np.sin(2 * np.pi * x))
        return (one(a) * two_(b) - w * two_(a) * one(b)) / np.sqrt(1 + w * w)

    def update(f):
        u = min(f / (MORPH - 1), 1)
        w = u * u * (3 - 2 * u)
        turn = 0.42 * np.sin(2 * np.pi * max(f - MORPH + 1, 0) / SWING)
        view((0, 0, 0), (np.sin(0.42 + turn), -np.cos(0.42 + turn), 0.72), 7.9, (720, 560), 1200, 7)
        z = psi(X1, X2, w)
        c = np.clip(z / 1.7, -1, 1)
        k = (np.abs(c) ** 0.7)[:, None]
        ob.data.vertices.foreach_set("co", np.c_[flat, TALL * z].ravel())
        tone.data.foreach_set("color", np.c_[(1 - k) * PALE + k * np.where(c[:, None] > 0, ROSE, BLUE), np.ones(len(z))].ravel())
        ob.data.update()
        bend(diagonal, np.c_[(g - 0.5) * SIDE, (g - 0.5) * SIDE, TALL * psi(g, g, w) + 0.02])
        bpy.context.view_layer.update()
        for name, p in dict(x1=(0, -h - 0.42, 0), x2=(h + 0.42, 0, 0), start=(-h, -h, 0), stop=(h, h, 0)).items():
            v = world_to_camera_view(sc, camo, Vector(p))
            anchors[f"{name}_{f}"] = (v.x, v.y)

elif KIND == "scf":
    d = np.load(OUT / "scf.npz")
    STEPS, TWEEN = 6, 6
    frames = STEPS * TWEEN + 1
    X, Y, put = sheet(3.3, 2.5, painted(0.24))
    read = sampler(d["x"], d["y"], X, Y)
    ref = read(d["ref"])
    view((0, 0, 0.75), (0.15, -1.0, 0.62), 7.4, (720, 540), 1100, 6)

    def update(f):
        k, u = divmod(f, TWEEN)
        u = u / TWEEN
        u = u * u * (3 - 2 * u)
        a = d["plain_rho"][k]
        rho = read(a if u == 0 else (1 - u) * a + u * d["plain_rho"][k + 1])
        c = np.clip((rho - ref) / 0.025, -1, 1)
        w = (np.abs(c) ** 0.7)[:, None]
        put(5.2 * rho, (1 - w) * MID + w * np.where(c[:, None] > 0, ROSE, BLUE))

elif KIND == "sphere":
    # The sign of a state is irrelevant, so half of the sphere shows every state once.
    path = two.movie()
    frames = len(path)
    th, ph = np.linspace(0, np.pi, 181), np.linspace(0, 2 * np.pi, 361)
    T, P = np.meshgrid(th, ph, indexing="ij")
    # right = (b - a)/sqrt 2, up = (a + b)/sqrt 2, front = c, so the density difference grows from left to right
    nrm = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    a, b, c = (nrm[:, 2] - nrm[:, 0]) / 2 ** 0.5, (nrm[:, 2] + nrm[:, 0]) / 2 ** 0.5, -nrm[:, 1]
    e = two.inner(a, b, c)
    w = ((e - e.min()) / np.ptp(e))[:, None]
    stops = np.array([linear(h) for h in ("#5B3AD6", "#9C7CF4", "#DCCFFC", "#FBE3BD", "#F0A32B")])
    tone = np.stack([np.interp(w[:, 0], np.linspace(0, 1, 5), stops[:, k]) for k in range(3)], -1)
    i, j = (g.ravel() for g in np.meshgrid(np.arange(180), np.arange(360), indexing="ij"))
    quads = np.stack([i * 361 + j, (i + 1) * 361 + j, (i + 1) * 361 + j + 1, i * 361 + j + 1], -1)
    ob = mesh("sphere", nrm, quads, painted(rough=0.42))
    ob.data.color_attributes.new("tone", "FLOAT_COLOR", "POINT").data.foreach_set("color", np.c_[tone, np.ones(len(tone))].ravel())

    def at(state, lift=1.0):
        s = np.atleast_2d(state)
        return lift * np.c_[(s[:, 1] - s[:, 0]) / 2 ** 0.5, -s[:, 2], (s[:, 0] + s[:, 1]) / 2 ** 0.5]

    faint = material("faint", INK, 0.35)
    for q in np.linspace(-1.6, 1.6, 9):
        for piece in two.level(q):
            if len(piece) > 1:
                bend(tube(0.0035, faint), at(piece, 1.001))
    dark = material("ring", linear("#2A1745"))
    rings, trail = [tube(0.011, dark), tube(0.011, dark)], tube(0.016, material("trail", TEAL))
    bead = ball(0.05, material("bead", ROSE, rough=0.2))
    view((0, 0, 0), (0, -1, 0.42), 2.35, (640, 640), 900, 7)

    def update(f):
        q, state, done, _ = path[f]
        for ring, branch in zip(rings, two.level(q)):
            bend(ring, at(branch, 1.003))
        bend(trail, at(two.best(done), 1.004) if len(done) > 1 else [])
        bead.location = at(state, 1.02)[0]
    bpy.context.view_layer.update()
    for name, p in dict(left=(1, 0, 0), right=(0, 1, 0), cov=(0, 0, 1)).items():
        v = world_to_camera_view(sc, camo, Vector(at(p, 1.0)[0]))
        anchors[name] = (v.x, v.y)

if KIND in ("scf",) or KIND.startswith("pair"):
    bpy.ops.mesh.primitive_plane_add(size=80, location=(0, 0, -0.02))
    bpy.context.object.is_shadow_catcher = True

sc.camera = camo
sc.render.engine = "CYCLES"
sc.cycles.samples = 64 if KIND == "bond" else 28
sc.cycles.use_denoising = True
sc.cycles.transparent_max_bounces = 24
sc.render.use_persistent_data = True
prefs = bpy.context.preferences.addons["cycles"].preferences
try:
    if os.environ.get("CPU"):                      # for a GPU that other jobs are using
        raise TypeError
    prefs.compute_device_type = "METAL"
    prefs.get_devices()
    for dev in prefs.devices:
        dev.use = True
    sc.cycles.device = "GPU"
except TypeError:
    pass
sc.render.film_transparent = KIND != "bond"
if KIND == "bond":
    # Render glass on white, so that the denoiser also cleans the soft shells.
    nodes, links = world.node_tree.nodes, world.node_tree.links
    ray, power = nodes.new("ShaderNodeLightPath"), nodes.new("ShaderNodeMapRange")
    power.inputs["To Min"].default_value, power.inputs["To Max"].default_value = 0.7, 1.0
    links.new(ray.outputs["Is Camera Ray"], power.inputs["Value"])
    links.new(power.outputs[0], back[1])
sc.render.image_settings.file_format = "PNG"
sc.render.image_settings.color_mode = "RGBA"
sc.view_settings.view_transform = "Standard"
for f in ([int(v) for v in args[2:]] or range(frames)):
    sc.render.filepath = str(OUT / f"{KIND}_{f:03d}.png")
    update(f)
    if len(args) == 2 and Path(sc.render.filepath).exists():
        continue                                   # a full run resumes where it stopped
    bpy.ops.render.render(write_still=True)
if anchors and len(args) == 2:
    (OUT / f"{KIND}_anchors.json").write_text(json.dumps(anchors))
