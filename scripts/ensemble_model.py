"""Simulations behind the ensembles post. Units: m = sigma = epsilon = k_B T = 1.

    python scripts/ensemble_model.py OUT_DIR      # writes one .npz per scene for Blender

Every scene stores pos (frames, atoms, 3), kin (kinetic energy per atom), alpha, and height
(box top), plus the macroscopic record that the figure plots.
"""

from pathlib import Path
import sys

import numpy as np

SIDE = 5.5
FRAMES = 49


def pair_forces(x, period=None):
    """Purely repulsive Lennard-Jones (WCA) forces and energy; `period` wraps the first axis."""
    d = x[:, None] - x[None]
    if period:
        d[..., 0] -= period * np.round(d[..., 0] / period)
    r2 = (d**2).sum(-1)
    np.fill_diagonal(r2, np.inf)
    s6 = np.where(r2 < 2 ** (1 / 3), 1 / np.maximum(r2, 0.5) ** 3, 0.0)
    near = s6 > 0
    f = ((48 * s6**2 - 24 * s6) / r2)[..., None] * d
    return f.sum(1), 0.5 * (4 * s6**2 - 4 * s6 + near).sum()


def wall(gap):
    """The same repulsion from a flat wall at distance `gap` from the atom center."""
    g = np.maximum(gap + 0.5, 0.75)          # the wall surface touches the atom, not its center
    s6 = np.where(g < 2 ** (1 / 6), 1 / g**6, 0.0)
    return (48 * s6**2 - 24 * s6) / g, (4 * s6**2 - 4 * s6 + (s6 > 0)).sum()


def forces(x, height, open_x=None):
    f, u = pair_forces(x, open_x)
    lid = 0.0
    for axis, top in enumerate((SIDE, SIDE, height)):
        if axis == 0 and open_x:
            continue
        lo, ulo = wall(x[:, axis])
        hi, uhi = wall(top - x[:, axis])
        f[:, axis] += lo - hi
        u += ulo + uhi
        if axis == 2:
            lid = hi.sum()
    return f, u, lid


def grid(n, dims, rng):
    m = np.ceil(np.array(dims) / 1.15).astype(int)
    pts = np.stack(np.meshgrid(*[(np.arange(k) + 0.5) * d / k for k, d in zip(m, dims)], indexing="ij"), -1)
    return pts.reshape(-1, 3)[rng.permutation(m.prod())[:n]]


def run(kind, n=40, seed=0, pressure=0.75, frame_time=0.18, frames=FRAMES,
        warm=30.0, dt=0.004, temp=1.0):
    """kind: nve, nvt, npt, muvt. Langevin (BAOAB) keeps the temperature in all but the production run of nve."""
    rng = np.random.default_rng(seed)
    length = 4 * SIDE if kind == "muvt" else None         # open box = a window in a larger one
    n = 4 * n if kind == "muvt" else n
    x = grid(n, (length or SIDE, SIDE, SIDE), rng)
    v = rng.standard_normal((n, 3))
    h, w, mass = SIDE, 0.0, 6.0                            # lid position, velocity, mass
    keep = np.exp(-0.6 * dt)
    out = {k: [] for k in ("pos", "kin", "alpha", "height", "energy", "volume", "count")}
    f, u, lid = forces(x, h, length)
    warm_steps, stride = int(warm / dt), int(round(frame_time / dt))
    for s in range(warm_steps + stride * (frames - 1) + 1):
        k = s - warm_steps
        if k >= 0 and k % stride == 0:
            pos = x.copy()
            inside = np.ones(n, bool)
            if length:
                pos[:, 0] = (pos[:, 0] % length) - 1.5 * SIDE
                inside = (pos[:, 0] > 0) & (pos[:, 0] < SIDE)
            out["pos"].append(pos)
            out["kin"].append(0.5 * (v**2).sum(1))
            out["alpha"].append(inside)
            out["height"].append(h)
            out["energy"].append(0.5 * (v**2).sum() + u)
            out["volume"].append(h * SIDE**2)
            out["count"].append(inside.sum())
        bath = kind != "nve" or k < 0
        push = lambda: lid - pressure * SIDE**2
        v += 0.5 * dt * f
        w += 0.5 * dt * push() / mass
        for half in range(2):
            x = x + 0.5 * dt * v
            if kind == "npt":
                h += 0.5 * dt * w
            if half == 0 and bath:
                v = keep * v + np.sqrt((1 - keep**2) * temp) * rng.standard_normal(v.shape)
                w = keep * w + np.sqrt((1 - keep**2) * temp / mass) * rng.standard_normal()
        f, u, lid = forces(x, h, length)
        v += 0.5 * dt * f
        w += 0.5 * dt * push() / mass
    return {k: np.array(val) for k, val in out.items()}


def kicks(n=150, frames=73, frame_time=0.11, seed=2):
    """Ideal gas in a sealed box: exact paths, and every momentum kick on the wall x = SIDE."""
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0, SIDE, (n, 3))
    v = rng.standard_normal((n, 3))
    v /= np.sqrt((v**2).mean(0))                          # so that sum(v_x^2) = n k_B T exactly
    t = np.arange(frames) * frame_time
    raw = x0 + v * t[:, None, None]
    pos = SIDE - np.abs(raw % (2 * SIDE) - SIDE)            # unfold the reflections
    hits = []
    for a in range(n):
        speed = abs(v[a, 0])
        first = ((SIDE - x0[a, 0]) if v[a, 0] > 0 else (SIDE + x0[a, 0])) / speed
        for when in np.arange(first, t[-1], 2 * SIDE / speed):
            hits.append((when, 2 * speed))
    return dict(pos=pos, kin=np.repeat(0.5 * (v**2).sum(1)[None], frames, 0), alpha=np.ones((frames, n), bool),
                height=np.full(frames, SIDE), hits=np.array(sorted(hits)), times=t, pressure=n / SIDE**3)


def quanta(side=14, mean=4, frames=49, seed=1):
    """Columns that hold energy units. One move: a random column gives a unit to another one."""
    rng = np.random.default_rng(seed)
    n = side * side
    e = np.full(n, mean)
    marks = (n * 60 * np.linspace(0, 1, frames) ** 2.6).astype(int)
    out = [e.copy()]
    for a, b in zip(marks[:-1], marks[1:]):
        for i, j in rng.integers(n, size=(b - a, 2)):
            if e[i] > 0:                                   # symmetric moves: all microstates equally likely
                e[i] -= 1
                e[j] += 1
        out.append(e.copy())
    return dict(energy=np.array(out), moves=marks)


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(folder / "kicks.npz", **kicks())
    np.savez(folder / "quanta.npz", **quanta())
    for kind in sys.argv[2:] or ("nve", "nvt", "npt", "muvt"):
        r = run(kind)
        np.savez(folder / f"{kind}.npz", **r)
        print(kind, {k: (round(float(r[k].mean()), 2), round(float(r[k].std()), 3)) for k in ("energy", "volume", "count")})
