"""Methane that can move only in one plane through MOF-5: Monte Carlo and classical DFT in two dimensions.

    python scripts/adsorption_plane.py DATA_DIR check
    python scripts/adsorption_plane.py DATA_DIR run         # isotherm, densities, movie of moves: plane.npz

The plane z = a/8 passes through the strongest adsorption sites next to the metal clusters. The energy of a
molecule in the plane is the real one, from every atom of the crystal (see adsorption_mof5.py). The plane
stands for a layer as thick as one molecule, so the activity per area is z * sigma.
Functional: hard disks (Roth, Mecke, Oettel, J. Chem. Phys. 136, 081101, 2012) and the average attraction.
Needs numpy, scipy, numba (numba is not in pyproject.toml).
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from numba import njit
from scipy import fft, special

import adsorption_mof5 as mof

A, T, CUT = mof.A, mof.T, mof.CUT
EPS, SIG = mof.METHANE[0] / T, mof.METHANE[1]
HEIGHT = A / 8
GRID = 128
H = A / GRID
CENTERS = (np.arange(GRID) + 0.5) * H
PRESSURES = (0.5, 1, 2, 3.5, 5, 7.5, 10, 15, 20, 27, 35, 50, 65, 80, 100)


def activity(p):
    return mof.peng_robinson(p)[0] * mof.BAR * SIG


def atoms():
    kinds, xyz = mof.framework()
    return xyz, *mof.mixed(kinds, mof.METHANE)


def potential():
    """Energy of one molecule on the grid of the plane, in kT; 200 where it does not fit."""
    x, y = np.meshgrid(CENTERS, CENTERS, indexing="ij")
    points = np.stack([x, y, np.full_like(x, HEIGHT)], -1).reshape(-1, 3)
    return mof.external(points, *atoms(), A).reshape(GRID, GRID)


@njit(cache=True)
def wall(x, y, xyz, e, s):
    r = np.array([x, y, HEIGHT])
    return mof.energy(r, xyz, e, s, A, -1, len(xyz))


@njit(cache=True)
def pairs(x, y, gas, n, skip):
    """Energy of a molecule at (x, y) with the n molecules in the plane except `skip`."""
    u, c6 = 0.0, (SIG / CUT) ** 6
    for i in range(n):
        if i == skip:
            continue
        dx, dy = abs(gas[i, 0] - x), abs(gas[i, 1] - y)
        dx, dy = min(dx, A - dx), min(dy, A - dy)
        d2 = dx * dx + dy * dy
        if d2 < 1.0:
            return 200.0
        if d2 < CUT * CUT:
            q = (SIG * SIG / d2) ** 3
            u += 4 * EPS * (q * q - q - c6 * c6 + c6)
    return u


@njit(cache=True)
def chain(z, moves, burn, every, seed, xyz, e, s, start, keep):
    """n and histogram every `every` moves, acceptance, and `keep` configurations evenly spread over the run."""
    np.random.seed(seed)
    gas = np.zeros((120, 2))
    n = len(start)
    gas[:n] = start
    za = z * A * A
    counts, hist = np.zeros((moves - burn) // every), np.zeros((GRID, GRID))
    tried, done = np.zeros(3), np.zeros(3)
    shots, gap = np.full((max(keep, 1), 120, 2), np.nan), max((moves - burn) // max(keep, 1), 1)
    for m in range(moves):
        q = np.random.random()
        kind = 0 if q < 0.4 else 1 if q < 0.7 else 2
        tried[kind] += 1
        if kind == 1:
            x, y = np.random.random() * A, np.random.random() * A
            u = wall(x, y, xyz, e, s) + pairs(x, y, gas, n, -1)
            if np.random.random() < za / (n + 1) * np.exp(-u):
                gas[n, 0], gas[n, 1] = x, y
                n += 1
                done[1] += 1
        elif n:
            i = np.random.randint(n)
            old = wall(gas[i, 0], gas[i, 1], xyz, e, s) + pairs(gas[i, 0], gas[i, 1], gas, n, i)
            if kind == 2:
                if np.random.random() < n / za * np.exp(old):
                    gas[i] = gas[n - 1]
                    n -= 1
                    done[2] += 1
            else:
                x = (gas[i, 0] + 3.0 * (np.random.random() - 0.5)) % A
                y = (gas[i, 1] + 3.0 * (np.random.random() - 0.5)) % A
                if np.random.random() < np.exp(old - wall(x, y, xyz, e, s) - pairs(x, y, gas, n, i)):
                    gas[i, 0], gas[i, 1] = x, y
                    done[0] += 1
        if m >= burn:
            k = m - burn
            if k % every == 0 and k // every < len(counts):
                counts[k // every] = n
                for i in range(n):
                    hist[int(gas[i, 0] / H) % GRID, int(gas[i, 1] / H) % GRID] += 1
            if keep and k % gap == 0 and k // gap < keep:
                shots[k // gap, :n] = gas[:n]
    return counts, hist, done / np.maximum(tried, 1), shots, gas[:n].copy()


def symmetrize(h):
    """Average over the symmetries that the energy in this plane has (checked in `check`)."""
    h = (h + np.roll(h, (GRID // 2, GRID // 2), (0, 1))) / 2
    h = (h + h.T) / 2
    h = (h + h[::-1, ::-1]) / 2
    return (h + h[::-1]) / 2


class Disks:
    """Free energy of hard disks plus the average Lennard-Jones attraction, and its derivative."""

    def __init__(self):
        t = 1 / EPS
        d = SIG * (1 + 0.2977 * t) / (1 + 0.33163 * t + 0.0010477 * t * t)        # Barker-Henderson diameter
        self.radius = r = d / 2
        kx, ky = np.meshgrid(2 * np.pi * np.fft.fftfreq(GRID, H), 2 * np.pi * np.fft.rfftfreq(GRID, H), indexing="ij")
        k = np.hypot(kx, ky)
        k[0, 0] = 1e-9
        ux, uy, x = kx / k, ky / k, k * r
        edge = 2 * np.pi * r
        self.area = edge * special.j1(x) / k
        self.rim = edge * special.j0(x)
        self.vector = [-1j * u * edge * special.j1(x) for u in (ux, uy)]
        b, j2 = special.j1(x) / x, special.jv(2, x)
        self.tensor = [edge * (b - ux * ux * j2), edge * (b - uy * uy * j2), -edge * ux * uy * j2]
        q = np.linspace(0, CUT, 6001)[1:]
        s6, c6 = (SIG / q) ** 6, (SIG / CUT) ** 6
        u = np.where(q < 2 ** (1 / 6) * SIG, -EPS, 4 * EPS * (s6 * s6 - s6)) - 4 * EPS * (c6 * c6 - c6)
        ks = np.linspace(0, k.max() * 1.001, 3000)
        self.attraction = np.interp(k, ks, [np.trapezoid(2 * np.pi * q * u * special.j0(w * q), q) for w in ks])

    def evaluate(self, rho):
        """Free energy in kT, and its derivative on the grid."""
        f = fft.rfft2
        b = lambda a: fft.irfft2(a, s=rho.shape)
        h = f(rho)
        n2, n1 = b(h * self.area), b(h * self.rim)
        v = [b(h * w) for w in self.vector]
        t = [b(h * w) for w in self.tensor]
        self.packing = n2.max()
        n2 = np.minimum(n2, 0.985)
        o, edge = 1 - n2, 2 * np.pi * self.radius
        square = 19 / 12 * n1**2 - 5 / 12 * (v[0]**2 + v[1]**2) - 7 / 6 * (t[0]**2 + t[1]**2 + 2 * t[2]**2)
        field = b(h * self.attraction)
        energy = (-n1 / edge * np.log(o) + square / (4 * np.pi * o) + rho * field / 2).sum() * H * H
        d2 = n1 / edge / o + square / (4 * np.pi * o * o)
        d1 = -np.log(o) / edge + 19 / 6 * n1 / (4 * np.pi * o)
        out = f(d2) * self.area + f(d1) * self.rim + h * self.attraction
        for w, a in zip(self.vector, v):
            out += np.conj(w) * f(-5 / 6 * a / (4 * np.pi * o))
        for w, a, c in zip(self.tensor, t, (1, 1, 2)):
            out += w * f(-7 / 3 * c * a / (4 * np.pi * o))
        return energy, b(out)


def solve(v, z, disks, rho=None, mix=0.1, record=False, tol=1e-4):
    """Picard iteration. Returns the density, or every density if `record`."""
    alone = np.log(z) - v
    rho = np.minimum(np.exp(alone), 0.02) if rho is None else rho
    kept = [rho]
    _, cost = disks.evaluate(rho)
    for _ in range(4000):
        new = np.exp(alone - cost)
        if np.abs(new - rho).max() < tol * rho.max():
            break
        while True:                                  # a smaller step if the disks would overlap
            trial = (1 - mix) * rho + mix * np.minimum(new, 50 * rho + 1e-3)
            c = disks.evaluate(trial)[1]
            if disks.packing < 0.97 or mix < 1e-4:
                break
            mix /= 2
        rho, cost = trial, c
        if record:
            kept.append(rho)
    return kept if record else rho


def job(args):
    p, seed, moves, keep = args
    xyz, e, s = atoms()
    counts, hist, acc, shots, _ = chain(activity(p), moves, moves // 10, 20, seed, xyz, e, s, np.zeros((0, 2)), keep)
    blocks = [b.mean() for b in np.array_split(counts, 8)]
    return counts, np.std(blocks, ddof=1) / 8**0.5, hist / len(counts) / H**2, acc, shots


def check():
    v = potential()
    for name, w in (("half shift", np.roll(v, (GRID // 2, GRID // 2), (0, 1))), ("swap", v.T), ("turn", v[::-1, ::-1]),
                    ("mirror", v[::-1])):
        print("symmetry", name, np.abs(np.exp(-w) - np.exp(-v)).max() / np.exp(-v).max())
    disks, rng = Disks(), np.random.default_rng(0)
    for rho in (0.005, 0.02, 0.04):
        eta = rho * np.pi * disks.radius**2
        f, c = disks.evaluate(np.full((GRID, GRID), rho))
        spt = rho * (-np.log(1 - eta) + eta / (1 - eta)) + rho**2 * disks.attraction[0, 0] / 2
        print(f"uniform {rho}: energy {f / A**2:.6f} expected {spt:.6f}; derivative spread {np.ptp(c):.1e}")
    rho = np.minimum(0.003 * np.exp(-v), 0.03)
    bump = rho * rng.random(rho.shape)
    d = 1e-4
    slope = (disks.evaluate(rho + d * bump)[0] - disks.evaluate(rho - d * bump)[0]) / (2 * d)
    print("derivative along a random change", (disks.evaluate(rho)[1] * bump).sum() * H * H, "finite difference", slope)
    xyz, e, s = atoms()
    z = 1e-6
    n = chain(z, 2_000_000, 1000, 20, 1, xyz, e, s, np.zeros((0, 2)), 0)[0].mean()
    print("very dilute: Monte Carlo", n, "formula", z * np.exp(-v).sum() * H * H)


def run(folder):
    v, disks = potential(), Disks()
    with ProcessPoolExecutor(4) as pool:
        res = list(pool.map(job, [(p, 1, 12_000_000, 400) for p in PRESSURES]))
    n = np.array([r[0].mean() for r in res])
    rho_mc = np.array([symmetrize(r[2]) for r in res])
    z = np.array([activity(p) for p in PRESSURES])
    rho, dft = None, []
    for q in z:
        rho = solve(v, q, disks, rho)
        dft.append(rho)
    dft = np.array(dft)
    for k, p in enumerate(PRESSURES):
        print(f"{p:5} bar  alone {z[k] * np.exp(-v).sum() * H * H:6.2f}  MC {n[k]:6.2f} +- {res[k][1]:.3f}  "
              f"DFT {dft[k].sum() * H * H:6.2f}  accepted {np.round(res[k][3], 3)}  "
              f"correlation {np.corrcoef(dft[k].ravel(), rho_mc[k].ravel())[0, 1]:.4f}", flush=True)
    np.savez_compressed(folder / "plane.npz", shown=(PRESSURES.index(10), 45), v=v, p=PRESSURES, z=z, n=n, err=[r[1] for r in res], rho_mc=rho_mc,
                        rho_dft=dft, acc=[r[3] for r in res], shots=[r[4] for r in res],
                        counts=[np.bincount(r[0].astype(int), minlength=60)[:60] / len(r[0]) for r in res])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    {"check": check, "run": lambda: run(out)}[sys.argv[2]]()
