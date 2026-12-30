"""Read protein structures and turn them into ribbon and surface meshes. Needs only numpy.

Secondary structure comes from backbone hydrogen bonds (the energy rule of Kabsch and Sander, 1983),
so one rule covers every structure and the dashed bonds in the figures are the ones it finds.
"""

from dataclasses import dataclass, field
import shlex

import numpy as np

HYDROPHOBIC = {"ALA", "VAL", "LEU", "ILE", "MET", "PHE", "TRP", "PRO", "TYR"}
BACKBONE = ("N", "CA", "C", "O")
ONE = dict(ALA="A", ARG="R", ASN="N", ASP="D", CYS="C", GLN="Q", GLU="E", GLY="G", HIS="H", ILE="I",
           LEU="L", LYS="K", MET="M", PHE="F", PRO="P", SER="S", THR="T", TRP="W", TYR="Y", VAL="V")


@dataclass
class Residue:
    name: str
    number: int
    atoms: dict = field(default_factory=dict)
    elements: dict = field(default_factory=dict)


def read_chains(path):
    """{chain: [Residue]} for the protein atoms of the first model, by author chain and number."""
    keys, chains = [], {}
    for line in open(path):
        if line.startswith("_atom_site."):
            keys.append(line.strip().split(".")[1])
        elif line.startswith("ATOM") and keys:
            r = dict(zip(keys, shlex.split(line) if '"' in line else line.split()))
            if r["label_alt_id"] not in (".", "A") or r["type_symbol"] == "H" or r["pdbx_PDB_model_num"] != "1":
                continue
            chain = chains.setdefault(r["auth_asym_id"], {})
            res = chain.setdefault(r["label_seq_id"], Residue(r["label_comp_id"], int(r["auth_seq_id"])))
            if res.name == r["label_comp_id"]:
                res.atoms[r["label_atom_id"]] = np.array([float(r["Cartn_" + a]) for a in "xyz"])
                res.elements[r["label_atom_id"]] = r["type_symbol"]
    return {k: [r for r in v.values() if all(a in r.atoms for a in BACKBONE)] for k, v in chains.items()}


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def hydrogen_bonds(residues):
    """Pairs (donor, acceptor) of residue indices with N-H...O=C energy below -0.5 kcal/mol."""
    N, CA, C, O = (np.array([r.atoms[a] for r in residues]) for a in BACKBONE)
    linked = np.r_[False, np.linalg.norm(N[1:] - C[:-1], axis=1) < 1.6]
    H = N + unit(unit(N - np.roll(C, 1, 0)) + unit(N - CA)) * 1.01
    dist = lambda a, b: np.linalg.norm(a[:, None] - b[None], axis=-1)
    e = 27.9 * (1 / dist(N, O) + 1 / dist(H, C) - 1 / dist(H, O) - 1 / dist(N, C))
    proline = np.array([r.name == "PRO" for r in residues])
    e[~linked | proline] = 0
    i, j = np.where((e < -0.5) & (dist(CA, CA) < 9))
    return {(int(a), int(b)) for a, b in zip(i, j) if abs(a - b) > 1}


def secondary_structure(residues, bonds=None):
    """One letter for each residue: H (alpha helix), E (beta strand), or C (everything else)."""
    bonds = hydrogen_bonds(residues) if bonds is None else bonds
    n, ss = len(residues), ["C"] * len(residues)
    b = lambda d, a: (d, a) in bonds
    for i in range(1, n - 1):
        for j in range(i + 3, n - 1):
            parallel = (b(j, i - 1) and b(i + 1, j)) or (b(i, j - 1) and b(j + 1, i))
            anti = (b(i, j) and b(j, i)) or (b(j + 1, i - 1) and b(i + 1, j - 1))
            if parallel or anti:
                ss[i] = ss[j] = "E"
    for i in range(1, n - 1):
        if ss[i] == "C" and ss[i - 1] == ss[i + 1] == "E":
            ss[i] = "E"
    for i in range(1, n - 4):
        if b(i + 4, i) and b(i + 3, i - 1):
            ss[i:i + 4] = "HHHH"
    for run, a, z in runs(ss):
        if (run == "E" and z - a < 3) or (run == "H" and z - a < 4):
            ss[a:z] = "C" * (z - a)
    return "".join(ss)


def runs(ss):
    out, a = [], 0
    for i in range(1, len(ss) + 1):
        if i == len(ss) or ss[i] != ss[a]:
            out.append((ss[a], a, i))
            a = i
    return out


def ribbon(residues, ss=None, steps=10, sides=16, tube=0.30, helix=(1.25, 0.24), strand=(1.05, 0.24), smooth=2):
    """Vertices, quads, and the residue index of each quad for one chain. Breaks at missing residues."""
    ss = ss or secondary_structure(residues)
    CA = np.array([r.atoms["CA"] for r in residues])
    cuts = [0, *(np.where(np.linalg.norm(np.diff(CA, axis=0), axis=1) > 4.3)[0] + 1), len(CA)]
    V, F, R, base = [], [], [], 0
    for a, z in zip(cuts[:-1], cuts[1:]):
        if z - a < 3:
            continue
        v, f, r = _segment(residues[a:z], ss[a:z], steps, sides, tube, helix, strand, smooth)
        V.append(v), F.append(f + base), R.append(r + a)
        base += len(v)
    return np.vstack(V), np.vstack(F), np.concatenate(R)


def _segment(residues, ss, steps, sides, tube, helix, strand, smooth):
    n = len(residues)
    p = np.array([r.atoms["CA"] for r in residues])
    w = np.array([r.atoms["O"] - r.atoms["C"] for r in residues])
    for i in range(1, n):          # neighbouring C=O groups of a strand point to opposite sides
        if w[i] @ w[i - 1] < 0:
            w[i] = -w[i]
    is_e = np.array([c == "E" for c in ss])
    for _ in range(smooth):        # flatten the zigzag of strands
        q = p.copy()
        q[1:-1] = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
        p[is_e] = q[is_e]
        q = unit(w)
        q[1:-1] = unit(w)[:-2] + unit(w)[1:-1] + unit(w)[2:]
        w = unit(q)
    size = np.full((n, 2), tube)
    for i, c in enumerate(ss):
        if c != "C":
            size[i] = helix if c == "H" else strand
    t = np.linspace(0, n - 1, (n - 1) * steps + 1)
    k = np.clip(t.astype(int), 0, n - 2)
    u = (t - k)[:, None]
    P = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    a, b, c, d = P[k], P[k + 1], P[k + 2], P[k + 3]
    x = 0.5 * (2 * b + (c - a) * u + (2 * a - 5 * b + 4 * c - d) * u**2 + (3 * b - a - 3 * c + d) * u**3)
    s = u * u * (3 - 2 * u)
    side = unit(w[k] * (1 - s) + w[k + 1] * s)
    dims = size[k] * (1 - s) + size[k + 1] * s
    for kind, i, j in runs(ss):    # arrowhead over the last two residues of each strand
        if kind == "E":
            head = (t >= j - 2.6) & (t <= j - 1)
            g = (t[head] - (j - 2.6)) / 1.6
            dims[head, 0] = 1.95 * (1 - g) + tube * g
            dims[head, 1] = strand[1]
    tangent = unit(np.gradient(x, axis=0))
    side = unit(side - (side * tangent).sum(1, keepdims=True) * tangent)
    up = np.cross(tangent, side)
    th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    flat = np.clip(dims[:, :1] / dims[:, 1:] - 1, 0, 1)
    e = 1 - 0.45 * flat            # round tubes, flat ribbons with rounded edges
    co, si = np.cos(th)[None], np.sin(th)[None]
    cx, cy = np.sign(co) * np.abs(co) ** e, np.sign(si) * np.abs(si) ** e
    ring = x[:, None] + (cx * dims[:, :1])[..., None] * side[:, None] + (cy * dims[:, 1:])[..., None] * up[:, None]
    m = len(x)
    i, j = np.meshgrid(np.arange(m - 1), np.arange(sides), indexing="ij")
    q = np.stack([i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides,
                  (i + 1) * sides + j], -1).reshape(-1, 4)
    owner = np.clip(np.round((i.reshape(-1) + 0.5) / steps - 0.01).astype(int), 0, n - 1)
    caps_v = np.vstack([ring.reshape(-1, 3), x[:1], x[-1:]])
    c0, c1 = m * sides, m * sides + 1
    jj = np.arange(sides)
    cap0 = np.stack([np.full(sides, c0), (jj + 1) % sides, jj, jj], -1)
    cap1 = np.stack([np.full(sides, c1), (m - 1) * sides + jj, (m - 1) * sides + (jj + 1) % sides,
                     (m - 1) * sides + (jj + 1) % sides], -1)
    return caps_v, np.vstack([q, cap0, cap1]), np.r_[owner, np.zeros(sides, int), np.full(sides, n - 1)]


def bonded(coords):
    """Index pairs of heavy atoms closer than 1.95 A."""
    d = np.linalg.norm(coords[:, None] - coords[None], axis=-1)
    i, j = np.where(np.triu(d < 1.95, 1))
    return list(zip(i.tolist(), j.tolist()))


def surface(coords, spacing=0.6, radius=1.9, level=0.5):
    """Smooth molecular surface: a level set of summed Gaussians. Needs scikit-image."""
    from skimage.measure import marching_cubes
    lo = coords.min(0) - 5
    shape = np.ceil((coords.max(0) + 5 - lo) / spacing).astype(int)
    g = np.zeros(shape)
    reach = int(np.ceil(4.5 / spacing))
    off = np.stack(np.meshgrid(*[np.arange(-reach, reach + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    for c in coords:
        i = np.round((c - lo) / spacing).astype(int) + off
        i = i[((i >= 0) & (i < shape)).all(1)]
        r2 = ((i * spacing + lo - c) ** 2).sum(1)
        g[tuple(i.T)] += np.exp(-np.log(2) * (r2 / radius**2 * 1.4))
    v, f, *_ = marching_cubes(g, level)
    return v * spacing + lo, f[:, ::-1]
