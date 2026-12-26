"""Pick the trajectories shown in the 3D animations of the enhanced sampling post.

    python scripts/enhanced_sampling_movies.py DATA_DIR      # writes stuck.npz, fill.npz, wrong.npz, ala_movie.npz

Each file holds, per movie frame, the bead position and the bias on the grid.
"""

from pathlib import Path
import sys

import numpy as np

import enhanced_sampling_model as m


def stuck(folder):
    """A long plain run in time lapse, with its first crossing in slow motion."""
    for seed in range(1, 400):
        path = m.run(-1, -m.A, 1500, m.ZERO, seed, every=4)
        t = m.DT * 4 * np.arange(1, len(path) + 1)
        over = np.argmax(path[:, 0] > 0.95)
        if not 700 < t[over] < 1000 or (path[over:over + 40000, 0] < 0).any():
            continue
        last = np.nonzero(path[:over, 0] < -0.95)[0][-1]
        if (over - last) * m.DT * 4 < 0.2:
            continue
        break
    before = np.linspace(0, last, 27, endpoint=False).astype(int)
    during = np.linspace(last, over, 15).astype(int)
    after = np.linspace(over, len(path) - 1, 13).astype(int)[1:]
    pick = np.r_[before, during, after]
    print(f"stuck: seed {seed}, waits {t[last]:.0f}, crosses in {t[over] - t[last]:.2f}")
    np.savez(folder / "stuck.npz", pos=path[pick], t=t[pick], slow=[27, 42], path=path[::50, 0], pt=t[::50])


def fill(folder, name, axis, hills, wanted):
    grid, width = (m.SY, m.WIDTH_Y) if axis else (m.S, m.WIDTH_X)
    for seed in range(1, 400):
        path, hist = m.metadynamics(-1.0, -m.A, hills[-1], grid, axis, width, m.HILL, m.GAMMA, 20, seed)
        per = len(path) // hills[-1]
        first = np.argmax(path[:, 0] > 0.8) // per if (path[:, 0] > 0.8).any() else None
        if wanted(first, hist):
            break
    bias = np.vstack([np.zeros(len(grid)), hist])
    pos = np.vstack([[-1.0, -m.A], path])
    print(f"{name}: seed {seed}, first in B after hill {first}, last bias {bias[-1].max():.1f} kT")
    np.savez(folder / f"{name}.npz", pos=pos[np.array(hills) * per], bias=bias[hills], hills=hills, grid=grid)


def alanine(folder, frames=60, nanoseconds=3.0):
    """Snapshots of a metadynamics run, with the central residue held in place."""
    d = np.load(folder / "ala_meta_1.npz")
    pick = np.linspace(0, nanoseconds * 1000 - 1, frames).astype(int)
    xyz = d["xyz"][pick]
    n, ca, c = d["ipsi"][:3]
    u = xyz[:, c] - xyz[:, n]
    u /= np.linalg.norm(u, axis=1, keepdims=True)
    up = xyz[:, ca] - (xyz[:, n] + xyz[:, c]) / 2
    up -= (up * u).sum(1, keepdims=True) * u
    up /= np.linalg.norm(up, axis=1, keepdims=True)
    axes = np.stack([u, np.cross(up, u), up], -1)
    xyz = np.einsum("fai,fij->faj", xyz - xyz[:, [ca]], axes)
    np.savez(folder / "ala_movie.npz", xyz=xyz, pick=pick, **{k: d[k] for k in ("bonds", "elements", "iphi", "ipsi")})


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if (out / "ala_meta_1.npz").exists():
        alanine(out)
    stuck(out)

    def good(first, hist):
        err = m.profile(m.S) + hist[-1] * m.GAMMA / (m.GAMMA - 1)
        err = err[np.abs(m.S) < 1.2]
        return first is not None and 45 < first < 75 and np.ptp(err) < 1.2

    fill(out, "fill", 0, [*range(0, 80, 2), *range(80, 201, 5)], good)
    fill(out, "wrong", 1, [*range(0, 60, 2), *range(60, 201, 28)], lambda first, hist: first is None)
