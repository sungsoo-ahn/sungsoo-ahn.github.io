"""Methane in MOF-5: grand canonical Monte Carlo and classical DFT.

    python scripts/adsorption_mof5.py DATA_DIR check       # helium test and bulk methane test
    python scripts/adsorption_mof5.py DATA_DIR gcmc        # isotherm and density fields
    python scripts/adsorption_mof5.py DATA_DIR dft
    python scripts/adsorption_mof5.py DATA_DIR movie       # one chain with slowly rising pressure
    python scripts/adsorption_mof5.py DATA_DIR routes      # 65 bar: snapshots and DFT steps (needs the others)

Structure: Eddaoudi et al., Science 295, 469 (2002), space group Fm-3m, a = 25.832 A, rigid.
Force field: Lennard-Jones, Dubbeldam et al., Angew. Chem. Int. Ed. 46, 4496 (2007), with
Lorentz-Berthelot mixing, cut at 12 A and shifted. Methane is one bead. Pressure is converted
to fugacity and bulk density with the Peng-Robinson equation. Needs numpy, scipy, numba
(numba is not in pyproject.toml).
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from numba import njit

A, T, CUT = 25.832, 298.0, 12.0
SITES = {"Zn": (0.2934, 0.2066, 0.2066), "O1": (0.25, 0.25, 0.25), "O2": (0.2819, 0.2181, 0.1340),
         "C1": (0.25, 0.25, 0.1113), "C2": (0.25, 0.25, 0.0538), "C3": (0.2829, 0.2171, 0.0269),
         "H": (0.3049, 0.1951, 0.0448)}
LJ = {"Zn": (0.42, 2.7), "O1": (700.0, 2.98), "O2": (70.5, 3.11), "C1": (47.0, 3.74), "C2": (47.86, 3.47),
      "C3": (47.86, 3.47), "H": (7.65, 2.85)}
METHANE, HELIUM = (158.5, 3.72), (10.9, 2.64)
BAR = 1e5 / (1.380649e-23 * T) * 1e-30          # molecules per cubic angstrom in an ideal gas at 1 bar
STP = 1e24 / 6.02214e23 * 22414 / A**3           # molecules per cell to cm3(STP)/cm3
PRESSURES = (1, 2, 5, 10, 20, 35, 50, 65, 80, 100)
GRID = 96


def framework():
    """All atoms of the cubic cell: apply the 48 cube symmetries and the face centering."""
    kinds, xyz = [], []
    axes = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    signs = np.array(np.meshgrid([1, -1], [1, -1], [1, -1])).reshape(3, -1).T
    shifts = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    for name, r in SITES.items():
        pts = np.concatenate([(np.array(r)[list(p)] * signs)[:, None] + shifts for p in axes]).reshape(-1, 3) % 1
        pts = np.unique(np.round(pts, 6) % 1, axis=0)
        kinds += [name] * len(pts)
        xyz.append(pts)
    return kinds, np.concatenate(xyz) * A


def mixed(kinds, guest):
    e = np.array([np.sqrt(LJ[k][0] * guest[0]) for k in kinds]) / T
    s = np.array([(LJ[k][1] + guest[1]) / 2 for k in kinds])
    return e, s


def peng_robinson(p):
    """Fugacity and number density (per cubic angstrom) of methane at p bar."""
    tc, pc, w, k = 190.564, 45.992, 0.01142, 83.14463
    m = 0.37464 + 1.54226 * w - 0.26992 * w * w
    a = 0.45724 * (k * tc) ** 2 / pc * (1 + m * (1 - np.sqrt(T / tc))) ** 2
    b = 0.07780 * k * tc / pc
    x, y = a * p / (k * T) ** 2, b * p / (k * T)
    z = np.roots([1, y - 1, x - 3 * y * y - 2 * y, -(x * y - y * y - y**3)])
    z = z[np.abs(z.imag) < 1e-9].real.max()
    s = np.sqrt(2)
    phi = np.exp(z - 1 - np.log(z - y) - x / (2 * s * y) * np.log((z + (1 + s) * y) / (z + (1 - s) * y)))
    return phi * p, p * BAR / z


@njit(cache=True, fastmath=True)
def energy(r, atoms, e, s, box, skip, n):
    """Shifted Lennard-Jones energy of one bead with `n` atoms, in kT."""
    u = 0.0
    c2 = CUT * CUT
    for i in range(n):
        if i == skip:
            continue
        d2 = 0.0
        for k in range(3):
            d = abs(atoms[i, k] - r[k])
            if d > box / 2:
                d = box - d
            d2 += d * d
        if d2 < c2:
            s2 = s[i] * s[i]
            q = (s2 / d2) ** 3
            c = (s2 / c2) ** 3
            u += 4 * e[i] * (q * q - q - c * c + c)
            if u > 200:
                return 200.0
    return u


@njit(cache=True)
def gcmc(fug, moves, burn, every, seed, atoms, e, s, box, start, bins):
    """Returns N along the chain, the density histogram, acceptance counts, and the last positions."""
    np.random.seed(seed)
    room = 600
    x = np.zeros((room, 3))
    n = len(start)
    x[:n] = start
    ge, gs = np.full(room, METHANE[0] / T), np.full(room, METHANE[1])
    zv = fug * BAR * box**3
    counts = np.zeros(max((moves - burn) // every, 1))
    hist = np.zeros((bins, bins, bins))
    acc = np.zeros((3, 2))
    r = np.zeros(3)
    for m in range(moves):
        q = np.random.random()
        if q < 0.4:
            if n:
                i = np.random.randint(n)
                for k in range(3):
                    r[k] = (x[i, k] + 3.0 * (np.random.random() - 0.5)) % box
                du = (energy(r, atoms, e, s, box, -1, len(atoms)) + energy(r, x, ge, gs, box, i, n)
                      - energy(x[i], atoms, e, s, box, -1, len(atoms)) - energy(x[i], x, ge, gs, box, i, n))
                acc[0, 0] += 1
                if np.random.random() < np.exp(-du):
                    x[i] = r
                    acc[0, 1] += 1
        elif q < 0.7:
            for k in range(3):
                r[k] = np.random.random() * box
            u = energy(r, atoms, e, s, box, -1, len(atoms))
            if u < 100:
                u += energy(r, x, ge, gs, box, -1, n)
            acc[1, 0] += 1
            if np.random.random() < zv / (n + 1) * np.exp(-u):
                x[n] = r
                n += 1
                acc[1, 1] += 1
        elif n:
            i = np.random.randint(n)
            u = energy(x[i], atoms, e, s, box, -1, len(atoms)) + energy(x[i], x, ge, gs, box, i, n)
            acc[2, 0] += 1
            if np.random.random() < n / zv * np.exp(u):
                x[i] = x[n - 1]
                n -= 1
                acc[2, 1] += 1
        if m >= burn and (m - burn) % every == 0:
            j = (m - burn) // every
            if j < len(counts):
                counts[j] = n
                for i in range(n):
                    hist[int(x[i, 0] / box * bins) % bins, int(x[i, 1] / box * bins) % bins,
                         int(x[i, 2] / box * bins) % bins] += 1
    return counts, hist, acc, x[:n].copy()


def symmetrize(h):
    """Average a cell-centered grid over the 192 symmetries of the crystal."""
    half = GRID // 2
    out = sum(np.roll(h, s, (0, 1, 2)) for s in ((0, 0, 0), (0, half, half), (half, 0, half), (half, half, 0))) / 4
    for ax in range(3):
        out = (out + np.flip(out, ax)) / 2
    return sum(out.transpose(p) for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0))) / 6


@njit(cache=True, parallel=False)
def external(points, atoms, e, s, box):
    return np.array([energy(p, atoms, e, s, box, -1, len(atoms)) for p in points])


def run(job):
    p, seed, moves = job
    kinds, atoms = framework()
    e, s = mixed(kinds, METHANE)
    fug, _ = peng_robinson(p)
    counts, hist, acc, _ = gcmc(fug, moves, moves // 5, 200, seed, atoms, e, s, A, np.zeros((0, 3)), GRID)
    blocks = [b.mean() for b in np.array_split(counts, 8)]
    return counts.mean(), np.std(blocks, ddof=1) / np.sqrt(8), hist / len(counts), acc[:, 1] / acc[:, 0]


def isotherm(folder):
    with ProcessPoolExecutor(8) as pool:
        res = list(pool.map(run, [(p, 1, 12_000_000) for p in PRESSURES]))
    volume = (A / GRID) ** 3
    n, err = np.array([r[0] for r in res]), np.array([r[1] for r in res])
    acc = np.array([r[3] for r in res])
    np.savez_compressed(folder / "gcmc.npz", p=PRESSURES, n=n, err=err, acc=acc,
                        rho=np.array([symmetrize(r[2]) / volume for r in res], np.float32))
    for p, a, b, c in zip(PRESSURES, n, err, acc):
        print(f"{p:4d} bar  N {a:7.2f} +- {b:.2f}  {a * STP:6.1f} cm3/cm3  accepted move/insert/delete {np.round(c, 3)}")


def check():
    kinds, atoms = framework()
    print({k: kinds.count(k) for k in SITES}, len(kinds), "atoms")
    pts = np.random.default_rng(0).random((400_000, 3)) * A
    # RASPA's helium example uses another published parameter set, listed in its output file.
    he = {"Zn": (26.07971, 2.55077), "O1": (22.9112, 2.83657), "O2": (22.9112, 2.83657), "C1": (22.83928, 3.05649),
          "C2": (22.83928, 3.05649), "C3": (22.83928, 3.05649), "H": (9.1309, 2.74321)}
    e, s = (np.array([he[k][i] for k in kinds]) for i in (0, 1))
    print("helium void fraction", np.exp(-external(pts, atoms, e / T, s, A)).mean(), "RASPA 0.8035")
    print("with our parameters", np.exp(-external(pts, atoms, *mixed(kinds, HELIUM), A)).mean())
    boltz = np.exp(-external(pts, atoms, *mixed(kinds, METHANE), A))
    print("methane Henry factor", boltz.mean(), "+-", boltz.std() / len(boltz) ** 0.5)
    none = np.zeros((1, 3)), np.zeros(1), np.ones(1)
    for p in (35, 100):
        fug, rho = peng_robinson(p)
        counts, *_ = gcmc(fug, 3_000_000, 500_000, 200, 1, *none, 30.0, np.zeros((0, 3)), 8)
        print(f"bulk methane {p} bar: density {counts.mean() / 27000:.5f}, Peng-Robinson {rho:.5f}, ideal {p * BAR:.5f}")


def movie(folder, frames=64):
    """Positions along one chain while the pressure rises slowly, for the 3D animation."""
    kinds, atoms = framework()
    e, s = mixed(kinds, METHANE)
    x, pos, ps, ns = np.zeros((0, 3)), np.full((frames, 200, 3), np.nan), np.linspace(0, 100, frames), []
    for f, p in enumerate(ps):
        if p > 0:
            *_, x = gcmc(peng_robinson(p)[0], 250_000, 249_000, 200, f, atoms, e, s, A, x, 8)
        pos[f, :len(x)] = x
        ns.append(len(x))
    np.savez(folder / "movie.npz", pos=pos, p=ps, n=ns, atoms=atoms, kinds=kinds, a=A)
    print("movie: N", ns[::9])


def grid_external(guest=METHANE):
    kinds, atoms = framework()
    c = (np.arange(GRID) + 0.5) * A / GRID
    pts = np.stack(np.meshgrid(c, c, c, indexing="ij"), -1).reshape(-1, 3)
    return external(pts, atoms, *mixed(kinds, guest), A).reshape(GRID, GRID, GRID)


class Functional:
    """White Bear fundamental measure theory (antisymmetrized) plus mean-field attraction."""

    def __init__(self):
        from scipy import fft
        self.fft = fft
        eps, sig = METHANE[0] / T, METHANE[1]
        t = 1 / eps
        d = sig * (1 + 0.2977 * t) / (1 + 0.33163 * t + 0.0010477 * t * t)      # Barker-Henderson diameter
        self.radius = r = d / 2
        k1 = 2 * np.pi * np.fft.fftfreq(GRID, A / GRID)
        kz = 2 * np.pi * np.fft.rfftfreq(GRID, A / GRID)
        self.k = np.stack(np.meshgrid(k1, k1, kz, indexing="ij"))
        k = np.sqrt((self.k**2).sum(0))
        k[0, 0, 0] = 1
        w3 = 4 * np.pi * (np.sin(k * r) - k * r * np.cos(k * r)) / k**3
        w2 = 4 * np.pi * r * np.sin(k * r) / k
        w3[0, 0, 0], w2[0, 0, 0] = 4 / 3 * np.pi * r**3, 4 * np.pi * r * r
        self.w3, self.w2 = w3, w2
        # Attraction: constant inside the minimum of the potential, shifted Lennard-Jones outside.
        x = np.linspace(0, CUT, 6001)[1:]
        q = (sig / x) ** 6
        shift = 4 * eps * ((sig / CUT) ** 12 - (sig / CUT) ** 6)
        u = np.where(x < 2 ** (1 / 6) * sig, -eps, 4 * eps * (q * q - q)) - shift
        ks = np.linspace(0, k.max() * 1.001, 3000)
        table = np.array([np.trapezoid(4 * np.pi * x * x * u * np.sinc(q0 * x / np.pi), x) for q0 in ks])
        self.att = np.interp(k, ks, table)
        self.att[0, 0, 0] = self.a0 = table[0]

    def hard(self, n2, n3, vv):
        """Derivatives of the White Bear energy; n1, n0 are n2/(4 pi R), n2/(4 pi R^2)."""
        r = self.radius
        n0, n1 = n2 / (4 * np.pi * r * r), n2 / (4 * np.pi * r)
        o = 1 - n3
        lg = np.log(o)
        small = n3 < 1e-2
        m = np.where(small, 1e-2, n3)
        om, lm = 1 - m, np.log(1 - m)
        g = np.where(small, (1.5 + 8 / 3 * n3) / (36 * np.pi), (m + om**2 * lm) / (36 * np.pi * m**2 * om**2))
        dg = np.where(small, 8 / 3 / (36 * np.pi),
                      ((1 - 2 * om * lm - om) / (m**2 * om**2)
                       - (m + om**2 * lm) * (2 / (m**3 * om**2) - 2 / (m**2 * om**3))) / (36 * np.pi))
        # Antisymmetrized third term (n2 - v.v/n2)^3: stable where the density has sharp peaks.
        safe = np.maximum(n2, 1e-12)
        q = np.maximum(n2 - vv / safe, 0)
        cube = q**3
        d0, d1 = -lg, n2 / o
        d2 = n1 / o + 3 * q**2 * (1 + vv / safe**2) * g
        d3 = n0 / o + (n1 * n2 - vv / (4 * np.pi * r)) / o**2 + cube * dg
        dv = -2 / (4 * np.pi * r) / o - 6 * q**2 / safe * g          # factor in front of the vector density
        return d0 / (4 * np.pi * r * r) + d1 / (4 * np.pi * r) + d2, d3, dv

    def derivative(self, rho):
        """d(beta F_exc)/d rho on the grid."""
        f = lambda a: self.fft.rfftn(a, workers=4)
        b = lambda a: self.fft.irfftn(a, s=rho.shape, workers=4)
        h = f(rho)
        n2, n3 = b(h * self.w2), b(h * self.w3)
        self.packing = n3.max()
        n3 = np.minimum(n3, 0.98)
        v = np.stack([b(-1j * c * self.w3 * h) for c in self.k])
        s2, s3, sv = self.hard(np.maximum(n2, 0), np.maximum(n3, 0), (v**2).sum(0))
        out = f(s2) * self.w2 + f(s3) * self.w3 + h * self.att
        for c, vi in zip(self.k, v):
            out += 1j * c * self.w3 * f(sv * vi)
        return b(out)

    def bulk(self, rho):
        r = self.radius
        s2, s3, _ = self.hard(np.array(4 * np.pi * r * r * rho), np.array(4 / 3 * np.pi * r**3 * rho), 0.0)
        return float(s2 * 4 * np.pi * r * r + s3 * 4 / 3 * np.pi * r**3 + self.a0 * rho)


def dft(folder):
    """Isotherm from the density functional, and from the framework alone."""
    u, fun = grid_external(), Functional()
    boltz = np.exp(-u)
    volume = (A / GRID) ** 3
    rho, out, ideal, n, ni = None, [], [], [], []
    for p in PRESSURES:
        fug, rb = peng_robinson(p)
        ideal.append(fug * BAR * boltz)         # one molecule at a time, at the activity of the gas
        rho = np.minimum(rb * boltz, 0.01) if rho is None else rho
        mu, mix, good = fun.bulk(rb), 0.12, rho
        c = fun.derivative(rho)
        for it in range(600):
            step = np.log(rb) - u + mu - c - np.log(rho)
            size = (np.abs(step) * rho).max() / rho.max()
            if size < 1e-3:
                break
            trial = rho * np.exp(mix * np.clip(step, -2, 2))
            c_new = fun.derivative(trial)
            if fun.packing > 0.97:          # overlapping spheres: take a smaller step
                mix /= 2
                continue
            rho, c, mix = trial, c_new, min(mix * 1.03, 0.15)
        out.append(symmetrize(rho))
        n.append(rho.sum() * volume)
        ni.append(ideal[-1].sum() * volume)
        print(f"{p:4d} bar  DFT N {n[-1]:7.2f}  ideal N {ni[-1]:7.2f}  after {it + 1} steps, residual {size:.1e}", flush=True)
    np.savez_compressed(folder / "dft.npz", p=PRESSURES, n=n, ideal=ni, rho=np.array(out, np.float32),
                        rho_ideal=np.array(ideal, np.float32), u=u.astype(np.float32))


def snapshot(job):
    """One more configuration at the same pressure: continue the chain of the movie with another seed."""
    x, p, seed = job
    kinds, atoms = framework()
    e, s = mixed(kinds, METHANE)
    return gcmc(peng_robinson(p)[0], 600_000, 599_000, 200, seed, atoms, e, s, A, x, 8)[3]


def routes(folder, p=65, count=6):
    """Both methods at one pressure: separate snapshots, and the density after some steps of the solver."""
    d, g, m = np.load(folder / "dft.npz"), np.load(folder / "gcmc.npz"), np.load(folder / "movie.npz")
    x = m["pos"][np.abs(m["p"] - p).argmin()]
    x = x[~np.isnan(x[:, 0])]
    with ProcessPoolExecutor(3) as pool:
        shots = list(pool.map(snapshot, [(x, p, 100 + i) for i in range(count)]))
    pos = np.full((count, 200, 3), np.nan)
    for i, s in enumerate(shots):
        pos[i, :len(s)] = s
    u, fun, volume = d["u"].astype(float), Functional(), (A / GRID) ** 3
    rb = peng_robinson(p)[1]
    ideal = np.log(rb) + fun.bulk(rb) - u
    rho = np.minimum(np.exp(ideal), 0.01)
    c, mix, kept, n = fun.derivative(rho), 0.06, [rho], [rho.sum() * volume]
    for _ in range(400):
        step = ideal - c - np.log(rho)
        if (np.abs(step) * rho).max() / rho.max() < 1e-3:
            break
        trial = rho * np.exp(mix * np.clip(step, -2, 2))
        c_new = fun.derivative(trial)
        if fun.packing > 0.97:
            mix /= 2
            continue
        rho, c, mix = trial, c_new, min(mix * 1.03, 0.15)
        kept.append(rho)
        n.append(rho.sum() * volume)
    k, last = list(g["p"]).index(p), len(kept) - 1
    pick = sorted({0, *[i for i in (2, 5, 10, 15, 20, 30, 40, 60) if i < last], last})
    print("molecules in the snapshots", [len(s) for s in shots], "average of the full run", g["n"][k])
    print("steps", pick, "uptake", np.round([n[i] for i in pick], 1), "isotherm run", d["n"][k])
    np.savez_compressed(folder / "routes.npz", pos=pos, steps=pick, uptake=[n[i] for i in pick],
                        rho_steps=np.array([kept[i] for i in pick], np.float32), rho_gcmc=g["rho"][k], n_gcmc=g["n"][k],
                        atoms=m["atoms"], kinds=m["kinds"], a=A)


def test_functional():
    """The derivative must match a uniform fluid, and the hard-sphere part Carnahan-Starling."""
    fun = Functional()
    for rho in (0.001, 0.008, 0.015):
        x = fun.derivative(np.full((GRID,) * 3, rho))
        y = 4 / 3 * np.pi * fun.radius**3 * rho
        cs = (8 * y - 9 * y * y + 3 * y**3) / (1 - y) ** 3
        print(f"rho {rho}: grid {x.mean():.6f}  bulk {fun.bulk(rho):.6f}  hard part {fun.bulk(rho) - fun.a0 * rho:.6f}  "
              f"Carnahan-Starling {cs:.6f}")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    jobs = {"check": lambda: (check(), test_functional()), "gcmc": lambda: isotherm(out), "dft": lambda: dft(out),
            "movie": lambda: movie(out), "routes": lambda: routes(out)}
    jobs[sys.argv[2]]()
