"""Render the protein structures of the protein design post.

    blender -b --factory-startup -P scripts/render_proteins.py -- DATA_DIR SCENE [FRAME ...]

DATA_DIR holds the mmCIF files (see generate_protein_structure_figures.py) and receives the PNG files.
Colors: purple is the protein in focus, pale lavender is everything around it, teal is a beta strand,
amber is a hydrophobic side chain, rose is a contact with another molecule.
"""

import os
from pathlib import Path
import sys

import bpy
import numpy as np
from mathutils import Vector

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protein_geometry as pg  # noqa: E402

args = sys.argv[sys.argv.index("--") + 1:]
OUT, SCENE, FRAMES = Path(args[0]), args[1], [int(a) for a in args[2:]]
PURPLE, PALE, TEAL, AMBER, ROSE = "#7A53EC", "#B4A6D2", "#16877F", "#E0962A", "#D4456A"
INK, STICK = "#3B2C52", "#A79BBE"
ELEMENT = {"C": "#6A6080", "N": "#4F63E0", "O": "#D23F63", "S": "#E0B02A"}
MATS = {}


def srgb(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return tuple(v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in c) + (1.0,)


def material(color, alpha=1.0, rough=0.32):
    key = (color, alpha, rough)
    if key not in MATS:
        m = bpy.data.materials.new(str(key))
        m.use_nodes = True
        b = m.node_tree.nodes["Principled BSDF"]
        b.inputs["Base Color"].default_value = srgb(color)
        b.inputs["Roughness"].default_value = rough
        b.inputs["Alpha"].default_value = alpha
        MATS[key] = m
    return MATS[key]


def mesh(name, verts, faces, mats, index=None):
    me = bpy.data.meshes.new(name)
    faces = [tuple(int(i) for i in (f[:3] if len(f) == 4 and f[2] == f[3] else f)) for f in faces]
    me.from_pydata([tuple(map(float, v)) for v in verts], [], faces)
    for m in mats:
        me.materials.append(m)
    if index is not None:
        me.polygons.foreach_set("material_index", np.asarray(index, dtype=np.int32))
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), dtype=bool))
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def ribbon(residues, color, alpha=1.0, **kw):
    """`color` is one hex code or a function (index, residue, secondary structure) -> hex code."""
    ss = kw.pop("ss", None) or pg.secondary_structure(residues)
    v, f, r = pg.ribbon(residues, ss, sides=24, steps=12, **kw)
    each = [color if isinstance(color, str) else color(i, x, ss[i]) for i, x in enumerate(residues)]
    names = sorted(set(each))
    return mesh("ribbon", v, f, [material(c, alpha) for c in names], [names.index(each[i]) for i in r])


BALL = {}


def ball(p, r, color, alpha=1.0):
    if "b" not in BALL:
        bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=4, radius=1)
        BALL["b"] = bpy.context.object.data
        bpy.ops.object.shade_smooth()
        bpy.data.objects.remove(bpy.context.object)
    ob = bpy.data.objects.new("ball", BALL["b"].copy())
    ob.data.materials.clear()
    ob.data.materials.append(material(color, alpha))
    ob.location, ob.scale = p, (r, r, r)
    bpy.context.collection.objects.link(ob)
    return ob


def stick(a, b, r, color, alpha=1.0):
    a, b = Vector(a), Vector(b)
    bpy.ops.mesh.primitive_cylinder_add(radius=r, depth=(b - a).length, vertices=24, location=(a + b) / 2)
    ob = bpy.context.object
    bpy.ops.object.shade_smooth()
    ob.rotation_mode = "QUATERNION"
    ob.rotation_quaternion = (b - a).to_track_quat("Z", "Y")
    ob.data.materials.append(material(color, alpha))
    return ob


def dashes(a, b, r=0.09, color=INK, n=5):
    a, b = np.asarray(a), np.asarray(b)
    return [stick(a + (b - a) * (k + 0.2) / n, a + (b - a) * (k + 0.8) / n, r, color) for k in range(n)]


def atoms(residue, names=None, carbon=None, r=0.32, bond=0.15):
    """Balls and sticks; bonds are split in the middle to carry the color of each end."""
    names = [n for n in residue.atoms if names is None or n in names]
    xyz = np.array([residue.atoms[n] for n in names])
    col = [carbon if carbon and residue.elements[n] == "C" else ELEMENT[residue.elements[n]] for n in names]
    obs = [ball(p, r, c) for p, c in zip(xyz, col)]
    for i, j in pg.bonded(xyz):
        m = (xyz[i] + xyz[j]) / 2
        obs += [stick(xyz[i], m, bond, col[i]), stick(m, xyz[j], bond, col[j])]
    return obs


def backbone(residues, carbon=None, r=0.26, bond=0.13):
    names, xyz, col = [], [], []
    for x in residues:
        for a in pg.BACKBONE:
            xyz.append(x.atoms[a])
            col.append(carbon if carbon and a in ("CA", "C") else ELEMENT[x.elements[a]])
    xyz = np.array(xyz)
    for p, c in zip(xyz, col):
        ball(p, r, c)
    for i, j in pg.bonded(xyz):
        m = (xyz[i] + xyz[j]) / 2
        stick(xyz[i], m, bond, col[i]), stick(m, xyz[j], bond, col[j])


def moved(chains, R, c):
    for residues in chains:
        for x in residues:
            x.atoms = {k: R @ (v - c) for k, v in x.atoms.items()}


def axes(points):
    """Rotation that puts the longest direction on x, the next on z, and the thinnest toward the camera."""
    _, _, vt = np.linalg.svd(points - points.mean(0), full_matrices=False)
    R = np.array([vt[0], vt[2], vt[1]])
    return R * np.array([[1], [np.sign(np.linalg.det(R))], [1]])


def turn(axis, deg):
    a, u = np.radians(deg), np.eye(3)["xyz".index(axis)]
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def cas(residues):
    return np.array([x.atoms["CA"] for x in residues])


def load(name):
    return pg.read_chains(OUT / f"{name}.cif")


def studio(width, res=(900, 900), floor=None, tilt=0.10, center=(0, 0, 0), samples=48):
    sc, target = bpy.context.scene, Vector(center)
    cam = bpy.data.cameras.new("cam")
    cam.type, cam.ortho_scale = "ORTHO", width
    cam.clip_end = 1000
    ob = bpy.data.objects.new("cam", cam)
    ob.location = target + Vector((0, -1, tilt)).normalized() * 200
    ob.rotation_euler = (target - ob.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.collection.objects.link(ob)
    sc.camera = ob
    for loc, power, size in (((-0.7, -1.2, 1.5), 1.0, 0.9), ((1.4, -0.8, 0.3), 0.22, 1.2)):
        light = bpy.data.lights.new("key", "AREA")
        d = Vector(loc) * width
        light.energy, light.size = 11 * power * d.length**2, size * width
        lo = bpy.data.objects.new("key", light)
        lo.location = target + d
        lo.rotation_euler = (-d).to_track_quat("-Z", "Y").to_euler()
        bpy.context.collection.objects.link(lo)
    if floor is not None:
        bpy.ops.mesh.primitive_plane_add(size=width * 12, location=(0, 0, floor))
        bpy.context.object.is_shadow_catcher = True
    world = bpy.data.worlds.new("w")
    sc.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    sc.render.engine = "CYCLES"
    draft = bool(os.environ.get("PROTEIN_DRAFT"))
    sc.cycles.samples, sc.cycles.use_denoising = 8 if draft else samples, True
    sc.render.resolution_percentage = 50 if draft else 100
    sc.cycles.transparent_max_bounces = 24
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
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.film_transparent = True
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGBA"
    sc.view_settings.view_transform = "Standard"


def shoot(name):
    bpy.context.scene.render.filepath = str(OUT / f"{name}.png")
    bpy.ops.render.render(write_still=True)


# ---------------------------------------------------------------- the scenes

HELIX = range(53, 72)      # helix E of the alpha chain of hemoglobin


def levels(part):
    """Hemoglobin: a helix, then the chain that holds it, then the four chains together."""
    chains = load("4HHB")
    every = np.vstack([cas(c) for c in chains.values()])
    R = turn("x", 0) @ axes(every)
    moved(chains.values(), R, every.mean(0))
    a = chains["A"]
    if part == "helix":
        piece = [x for x in a if x.number in HELIX]
        p = cas(piece)
        moved([piece], turn("y", 90) @ axes(p), p.mean(0))
        ribbon(piece, PURPLE, ss="H" * len(piece))
        studio(36, (700, 900))
    elif part == "chain":
        p = cas(a)
        moved([a], np.eye(3), p.mean(0))
        ribbon(a, lambda i, x, s: PURPLE if x.number in HELIX else PALE)
        studio(50)
    else:
        for name, c in chains.items():
            ribbon(c, PURPLE if name == "A" else PALE)
        studio(76)
    shoot(f"levels_{part}")


def secondary(part):
    """The helix and a two-strand sheet of protein G, with the hydrogen bonds of the backbone."""
    a = load("1PGB")["A"]
    bonds, ss = pg.hydrogen_bonds(a), pg.secondary_structure(a)
    keep = range(22, 37) if part == "helix" else range(0, 20)
    piece = [a[i] for i in keep]
    p = cas(piece)
    moved([piece], (turn("y", 90) if part == "helix" else turn("x", 0)) @ axes(p), p.mean(0))
    ribbon(piece, PURPLE if part == "helix" else lambda i, x, s: TEAL if s == "E" else PALE, 0.32,
           ss="H" * len(piece) if part == "helix" else "".join(ss[i] for i in keep))
    backbone(piece)
    count, reach = 0, lambda d, c: np.linalg.norm(a[d].atoms["N"] - a[c].atoms["O"])
    for d, c in bonds:             # the shortest bond of each N-H group
        nearest = c == min((k for j, k in bonds if j == d), key=lambda k: reach(d, k))
        if d in keep and c in keep and (nearest and reach(d, c) < 3.3 if part == "sheet" else d - c == 4):
            dashes(a[d].atoms["N"], a[c].atoms["O"])
            count += 1
    print("hydrogen bonds drawn:", part, count)
    studio(27 if part == "helix" else 33, (640, 900) if part == "helix" else (1100, 800), tilt=0.05)
    shoot(f"secondary_{part}")


def binder(chains):
    """LCB1 on the spike domain: the target below, the designed protein on top."""
    a, b = chains["A"], chains["B"]
    ca, cb = cas(a), cas(b)
    z = pg.unit(ca.mean(0) - cb.mean(0))
    x = np.linalg.svd(ca - ca.mean(0), full_matrices=False)[2][0]
    x = pg.unit(x - (x @ z) * z)
    R = np.array([x, np.cross(z, x), z])
    moved([a, b], R, ca.mean(0))
    return a, b


def core(frames):
    """LCB1 with its hydrophobic side chains as filled atoms. One full turn."""
    a, b = binder(load("7JZU"))
    side = [(x, n) for x in a if x.name in pg.HYDROPHOBIC for n in x.atoms if n not in pg.BACKBONE]
    pivot = bpy.data.objects.new("pivot", None)
    bpy.context.collection.objects.link(pivot)
    obs = [ribbon(a, PURPLE, 1.0)]
    obs += [ball(x.atoms[n], 1.45, AMBER) for x, n in side]
    for x in a:
        if x.name not in pg.HYDROPHOBIC and x.name != "GLY":
            obs += atoms(x, [n for n in x.atoms if n not in ("N", "C", "O")], STICK, 0.24, 0.13)
    for ob in obs:
        ob.parent = pivot
    studio(43, (760, 590), tilt=0.18, samples=28)
    n = 48
    for f in frames or range(n):
        pivot.rotation_euler = (0, 0, 2 * np.pi * f / n)
        shoot(f"core_{f:03d}")


def interface(frames):
    """The binder leaves the target, turns to show its contact face, and comes back."""
    a, b = binder(load("7JZU"))
    d = np.load(OUT / "rbd_surface.npz")
    ca = cas(load("7JZU")["A"])
    raw = load("7JZU")
    P, Q = cas(raw["A"]), cas(a)      # recover the rigid motion that `binder` applied
    U, _, Vt = np.linalg.svd((P - P.mean(0)).T @ (Q - Q.mean(0)))
    R = (U @ Vt).T
    v = (R @ (d["v"] - P.mean(0)).T).T + Q.mean(0)
    face = d["touch"][d["f"]].mean(1) > 0.5
    ground = mesh("target", v, d["f"], [material(PALE, rough=0.55), material(ROSE, rough=0.5)], face.astype(int))
    pivot = bpy.data.objects.new("pivot", None)
    bpy.context.collection.objects.link(pivot)
    obs = [ribbon(a, PURPLE)]
    tb = np.array([p for x in b for p in x.atoms.values()])
    for x in a:
        s = [n for n in x.atoms if n not in pg.BACKBONE]
        if s and min(np.linalg.norm(tb - x.atoms[n], axis=1).min() for n in s) < 4.5:
            obs += atoms(x, s + ["CA"], ROSE, 0.36, 0.2)
    for ob in obs:
        ob.parent = pivot
    studio(76, (760, 590), tilt=0.42, center=(0, 0, 6), samples=28)      # the far end of the target is cropped
    n = 48
    for f in frames or range(n // 2 + 1):      # the way back is the same frames in reverse
        s = 0.5 - 0.5 * np.cos(2 * np.pi * f / n)
        pivot.location = (0, 0, 21 * s)
        pivot.rotation_euler = (-1.25 * s, 0, 0)
        shoot(f"interface_{f:03d}")


CDR = {"L": [(24, 34), (50, 56), (89, 97)], "H": [(31, 35), (50, 65), (95, 102)]}   # Kabat numbering


def antibody():
    """A complete antibody: two heavy chains, two light chains, and the loops that bind."""
    chains = load("1IGT")
    p = np.vstack([cas(c) for c in chains.values()])
    fc = np.vstack([cas([x for x in chains[c] if x.number > 260]) for c in "BD"]).mean(0)
    fab = np.vstack([cas([x for x in chains[c] if x.number < 100]) for c in "ABCD"]).mean(0)
    z = pg.unit(fab - fc)
    tips = [cas([x for x in chains[c] if x.number < 100]).mean(0) for c in "BD"]
    x = tips[1] - tips[0]
    x = pg.unit(x - (x @ z) * z)
    moved(chains.values(), np.array([x, np.cross(z, x), z]), p.mean(0))
    for name, c in chains.items():
        kind = "H" if name in "BD" else "L"
        tone = PURPLE if kind == "H" else PALE
        ribbon(c, lambda i, r, s: ROSE if any(u <= r.number <= w for u, w in CDR[kind]) else tone,
               tube=0.55, strand=(1.5, 0.4), helix=(1.5, 0.4))
    q = np.vstack([cas(c) for c in chains.values()])
    mid = (q.max(0) + q.min(0)) / 2
    studio(1.12 * np.ptp(q[:, 0]), (1200, 950), floor=q[:, 2].min() - 5, tilt=0.12, center=(mid[0], 0, mid[2]))
    shoot("antibody")


def interactions(part):
    """Four contacts, cut out of real structures."""
    if part == "packing":
        a, _ = binder(load("7JZU"))
        p = cas(a)
        ribbon(a, PURPLE, 0.35)
        inside = np.array([sum(np.linalg.norm(p - q, axis=1) < 10) for q in p])
        for x, n in zip(a, inside):
            if x.name in pg.HYDROPHOBIC and n >= 17:
                for k, q in x.atoms.items():
                    if k not in pg.BACKBONE:
                        ball(q, 1.65, AMBER)
        c, w = (0, 0, 0), 27
    elif part == "hbond":
        a = load("1PGB")["A"]
        d, e = max(((d, e) for d, e in pg.hydrogen_bonds(a) if d < 20 and e < 20),
                   key=lambda t: -abs(np.linalg.norm(a[t[0]].atoms["N"] - a[t[1]].atoms["O"]) - 2.85))
        pair = a[max(d - 1, 0):d + 2] + a[max(e - 1, 0):e + 2]
        p = np.vstack([[x.atoms[k] for k in pg.BACKBONE] for x in pair])
        moved([a], turn("y", 90) @ axes(p), (a[d].atoms["N"] + a[e].atoms["O"]) / 2)
        backbone(pair, r=0.34, bond=0.17)
        dashes(a[d].atoms["N"], a[e].atoms["O"], 0.1)
        print("hbond", a[d].name, a[d].number, a[e].name, a[e].number,
              np.linalg.norm(a[d].atoms["N"] - a[e].atoms["O"]).round(2))
        c, w = (0, 0, 0), 13
    elif part == "salt":
        ch = load("7JZU")
        d = next(x for x in ch["A"] if x.number == 30)
        k = next(x for x in ch["B"] if x.number == 417)
        o = min(("OD1", "OD2"), key=lambda n: np.linalg.norm(d.atoms[n] - k.atoms["NZ"]))
        mid = (d.atoms[o] + k.atoms["NZ"]) / 2
        near = [x for x in ch["A"] if 25 <= x.number <= 35], [x for x in ch["B"] if 414 <= x.number <= 420]
        p = np.vstack([list(d.atoms.values()), list(k.atoms.values())])
        moved([ch["A"], ch["B"]], turn("x", 150) @ axes(p), mid)
        ribbon(near[0], PURPLE, ss="H" * len(near[0]))
        ribbon(near[1], PALE, ss="C" * len(near[1]))
        for x in (d, k):
            atoms(x, [n for n in x.atoms if n not in ("N", "C", "O")], r=0.38, bond=0.19)
        dashes(d.atoms[o], k.atoms["NZ"], 0.1)
        print("salt", d.name, k.name, np.linalg.norm(d.atoms[o] - k.atoms["NZ"]).round(2))
        c, w = (0, 0, 0), 18
    else:
        a = load("1IGT")["A"]
        x, y = (next(r for r in a if r.number == n) for n in (23, 88))
        near = [r for r in a if 19 <= r.number <= 27], [r for r in a if 84 <= r.number <= 92]
        p = np.vstack([cas(near[0]), cas(near[1])])
        moved([a], axes(p), (x.atoms["SG"] + y.atoms["SG"]) / 2)
        for n in near:
            ribbon(n, PURPLE, ss="E" * len(n), smooth=0)
        for r in (x, y):
            atoms(r, ["CA", "CB", "SG"], r=0.42, bond=0.2)
        stick(x.atoms["SG"], y.atoms["SG"], 0.24, ELEMENT["S"])
        print("disulfide", np.linalg.norm(x.atoms["SG"] - y.atoms["SG"]).round(2))
        c, w = (0, 0, 0), 20
    studio(w, (800, 640), center=c, tilt=0.12)
    shoot(f"interaction_{part}")


ROWS = ["GLY ALA PRO VAL LEU ILE MET PHE TRP", "SER THR CYS ASN GLN TYR", "LYS ARG HIS - ASP GLU"]


def amino():
    """One residue of each type, taken from the antibody and set side by side in the same pose."""
    chains = load("1IGT")
    order = [(n, i, j) for i, row in enumerate(ROWS) for j, n in enumerate(row.split()) if n != "-"]
    full = dict(GLY=4, ALA=5, VAL=7, LEU=8, ILE=8, MET=8, PRO=7, PHE=11, TRP=14, SER=6, THR=7, CYS=6, ASN=8,
                GLN=9, TYR=12, LYS=9, ARG=11, HIS=10, ASP=8, GLU=9)
    for name, i, j in order:
        best = max((x for c in chains.values() for x in c if x.name == name and len(x.atoms) == full[name]),
                   key=lambda x: np.linalg.norm(max(x.atoms.values(), key=lambda q: np.linalg.norm(q - x.atoms["CA"]))
                                                - x.atoms["CA"]))
        N, A, C = (best.atoms[a] for a in ("N", "CA", "C"))
        side = [v for a, v in best.atoms.items() if a not in pg.BACKBONE]
        tip = max(side, key=lambda v: np.linalg.norm(v - A)) if side else 3 * A - N - C
        x = pg.unit(C - N)
        z = tip - A
        z = pg.unit(z - (z @ x) * x)
        best.atoms = {a: np.array([x, np.cross(z, x), z]) @ (v - A) for a, v in best.atoms.items()}
        at = np.array([j * (6.6 if i == 0 else 8.6), 0, -i * 13.0])
        for a in best.atoms:
            best.atoms[a] = best.atoms[a] + at
        atoms(best, r=0.42, bond=0.2)
        for a in ("N", "CA", "C", "O"):
            ball(best.atoms[a], 0.44, PALE)
    studio(60, (2000, 1400), center=(26.4, 0, -11.0), tilt=0.10)
    shoot("amino")


def funnel(frames):
    """Conformations rolling down a rugged funnel."""
    d = np.load(OUT / "funnel.npz")
    X, Y, Z, path = d["X"], d["Y"], d["Z"], d["path"]
    n = len(X)
    v = np.stack([X, Y, Z], -1).reshape(-1, 3)
    r = np.hypot(X, Y)
    i, j = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    keep = ((r[:-1, :-1] < 5.0) & (Y[:-1, :-1] >= 0)).reshape(-1)      # cut open to show the well
    f = np.stack([i * n + j, (i + 1) * n + j, (i + 1) * n + j + 1, i * n + j + 1], -1).reshape(-1, 4)[keep]
    ob = mesh("funnel", v, f, [])
    m = bpy.data.materials.new("height")
    m.use_nodes = True
    nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    geo, sep = nt.nodes.new("ShaderNodeNewGeometry"), nt.nodes.new("ShaderNodeSeparateXYZ")
    span, ramp = nt.nodes.new("ShaderNodeMapRange"), nt.nodes.new("ShaderNodeValToRGB")
    span.inputs[1].default_value, span.inputs[2].default_value = float(Z.min()), 0.4
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = srgb("#5F36DC"), srgb("#C3B3F3")
    ramp.color_ramp.elements.new(0.5).color = srgb("#9478EE")
    nt.links.new(geo.outputs["Position"], sep.inputs[0])
    nt.links.new(sep.outputs["Z"], span.inputs[0])
    nt.links.new(span.outputs[0], ramp.inputs[0])
    nt.links.new(ramp.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = 0.4
    ob.data.materials.append(m)
    c = n // 2
    rim = [(X[k, c], Y[k, c], Z[k, c]) for k in range(n) if abs(X[k, c]) < 4.98]
    curve = bpy.data.curves.new("cut", "CURVE")
    curve.dimensions, curve.bevel_depth = "3D", 0.045
    line = curve.splines.new("POLY")
    line.points.add(len(rim) - 1)
    for q, p in zip(line.points, rim):
        q.co = (*p, 1)
    curve.materials.append(material("#4A2A9C"))
    bpy.context.collection.objects.link(bpy.data.objects.new("cut", curve))
    beads = [ball((0, 0, 0), 0.19, INK) for _ in range(path.shape[1])]
    studio(11.4, (760, 620), tilt=0.42, center=(0, 0, -2.2), samples=28)
    for k in frames or range(len(path)):
        for q, p in zip(beads, path[k]):
            q.location = p
        shoot(f"funnel_{k:03d}")


for ob in list(bpy.data.objects):
    bpy.data.objects.remove(ob)
name, _, part = SCENE.partition("-")
{"levels": levels, "secondary": secondary, "interactions": interactions}.get(name, lambda p: globals()[name](*(
    [FRAMES] if name in ("core", "interface", "funnel") else [])))(part)
