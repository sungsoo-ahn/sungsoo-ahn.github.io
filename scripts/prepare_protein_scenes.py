"""Fetch the structures and compute the target surface and the toy funnel for render_proteins.py.

    uv run --with scikit-image python scripts/prepare_protein_scenes.py DATA_DIR {structures|surface|funnel}

Structures (RCSB PDB, CC0): 4HHB hemoglobin, 1PGB protein G, 1IGT antibody, 7JZU the designed
miniprotein LCB1 on the SARS-CoV-2 spike receptor-binding domain (Cao et al., 2020).
"""

from pathlib import Path
import sys
import urllib.request

import numpy as np

import protein_geometry as pg

OUT, JOB = Path(sys.argv[1]), sys.argv[2]


def structures():
    for name in ("4HHB", "1PGB", "1IGT", "7JZU"):
        path = OUT / f"{name}.cif"
        if not path.exists():
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{name}.cif", path)


def surface():
    chains = pg.read_chains(OUT / "7JZU.cif")
    target, binder = (np.array([p for x in chains[c] for p in x.atoms.values()]) for c in "BA")
    near = np.linalg.norm(target[:, None] - binder[None], axis=-1).min(1) < 4.5
    v, f = pg.surface(target)
    owner = np.concatenate([np.linalg.norm(b[:, None] - target[None], axis=-1).argmin(1)
                            for b in np.array_split(v, 1 + len(v) // 2000)])
    np.savez(OUT / "rbd_surface.npz", v=v, f=f, touch=near[owner].astype(float))
    print("surface", len(v), "vertices;", int(near.sum()), "target atoms within 4.5 A of the binder")


def height(x, y):
    """A funnel with bumps. A toy surface, not computed from a protein."""
    r2 = x * x + y * y
    bumps = 0.30 * np.cos(2.3 * x + 0.6) * np.cos(2.1 * y - 0.4) + 0.14 * np.cos(4.1 * x - 1.9 * y)
    return -4.2 * np.exp(-r2 / 4.2) - 1.1 * np.exp(-r2 / 0.35) + bumps * (1 - np.exp(-r2 / 1.2))


def funnel(beads=11, frames=54, sub=60, dt=0.0016):
    g = np.linspace(-5.1, 5.1, 221)
    X, Y = np.meshgrid(g, g, indexing="ij")
    rng = np.random.default_rng(3)
    a = np.linspace(0.12, np.pi - 0.12, beads)
    q = np.c_[np.cos(a), np.sin(a)] * rng.uniform(3.0, 4.5, (beads, 1))
    path, h = [], 1e-4
    for k in range(frames):
        path.append(np.c_[q, height(*q.T) + 0.15])
        for _ in range(sub):
            x, y = q.T
            grad = np.c_[height(x + h, y) - height(x - h, y), height(x, y + h) - height(x, y - h)] / (2 * h)
            d = q[:, None] - q[None]                       # soft repulsion keeps beads from overlapping
            r = np.linalg.norm(d, axis=-1) + np.eye(beads)
            push = (d / r[..., None] * (np.clip(0.34 - r, 0, None) * 260)[..., None]).sum(1)
            wall = -q * np.clip(np.linalg.norm(q, axis=1, keepdims=True) - 4.6, 0, None) * 40
            q = q + dt * (-grad * 2.2 + push + wall) + np.sqrt(2 * 0.55 * dt) * rng.normal(size=q.shape)
            q[:, 1] = np.maximum(np.abs(q[:, 1]), 0.12)          # the front half is cut away
    path = np.array(path)
    r = np.linalg.norm(path[-1, :, :2], axis=1)
    print("funnel: beads in the native well at the end", int((r < 1.2).sum()), "of", beads)
    np.savez(OUT / "funnel.npz", X=X, Y=Y, Z=height(X, Y), path=path)


globals()[JOB]()
