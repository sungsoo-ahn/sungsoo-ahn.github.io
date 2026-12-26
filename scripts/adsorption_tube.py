"""Hard beads in a narrow tube: an adsorption problem with an exact answer.

Beads of diameter 1 move on a line inside a tube of length L with attractive ends, in contact
with a gas of beads at activity z. Energies are in kT. Percus' functional is exact for this
system, so classical DFT, Monte Carlo, and exact sums over N must all agree.
Needs numpy and numba (numba is not in pyproject.toml).
"""

from pathlib import Path
import sys

import numpy as np
from numba import njit

L, DEPTH, RANGE = 8.0, 2.5, 0.6         # space for bead centers is [0, L]
PER = 100                               # grid points per bead diameter
DX = 1.0 / PER
X = np.arange(int(L * PER) + 1) * DX


def wall(x, depth=DEPTH, reach=RANGE, length=L):
    return -depth * (np.exp(-x / reach) + np.exp(-(length - x) / reach))


WEIGHT = np.full(len(X), DX)            # trapezoidal rule
WEIGHT[[0, -1]] = DX / 2


def activity(bulk):
    """Activity of a uniform line of beads with number density `bulk` (exact)."""
    return bulk / (1 - bulk) * np.exp(bulk / (1 - bulk))


def pressure(bulk):
    return bulk / (1 - bulk)


def partition(v, nmax=9):
    """Configuration integrals Z_N over ordered bead positions, by recursion on the grid."""
    boltz = np.exp(-v) * WEIGHT
    g, z = boltz.copy(), [1.0, boltz.sum()]
    for _ in range(nmax - 1):
        c = np.cumsum(g)
        g = boltz * np.r_[np.zeros(PER), (c - g / 2)[:-PER]]
        z.append(g.sum())
    return np.array(z)


def exact_counts(v, z):
    w = partition(v) * z ** np.arange(10)
    return w / w.sum()


def excess_derivative(rho, kind):
    """dF_exc/drho in kT: 'exact' is Percus' functional, 'local' uses the bulk formula pointwise."""
    if kind == "local":
        return -np.log(1 - rho) + rho / (1 - rho)
    if kind == "none":
        return np.zeros_like(rho)
    mass = np.r_[0, np.cumsum((rho[1:] + rho[:-1]) / 2 * DX)]
    n = len(rho)
    behind = mass - mass[np.maximum(np.arange(n) - PER, 0)]
    # F_exc = - int rho(x) ln(1 - int_{x-1}^{x} rho), whose derivative has a local and a nonlocal part.
    ratio = rho / (1 - behind)
    total = np.r_[0, np.cumsum((ratio[1:] + ratio[:-1]) / 2 * DX)]
    return -np.log(1 - behind) + total[np.minimum(np.arange(n) + PER, n - 1)] - total


def solve(v, z, kind="exact", mix=0.1, steps=20000, record=False):
    """Damped fixed point of rho = z exp(-v - dF_exc/drho). The damping acts on ln(rho)."""
    rho = np.minimum(z * np.exp(-v), 0.5)
    seen = [z * np.exp(-v), rho]
    for _ in range(steps):
        new = np.log(z) - v - excess_derivative(rho, kind)
        step = new - np.log(rho)
        rho = np.exp(np.log(rho) + mix * np.clip(step, -1, 1))
        if record:
            seen.append(rho)
        if np.abs(step).max() < 1e-7:
            break
    return seen if record else rho


@njit(cache=True)
def gcmc(z, moves, every, seed, length, depth, reach):
    """Metropolis moves: half displacements, a quarter insertions, a quarter deletions."""
    np.random.seed(seed)
    x = np.zeros(32)
    n = 0
    log = np.zeros((moves, 4))          # kind, proposed position, accepted, N after the move
    states = np.full((moves // every, 12), -1.0)
    old = np.full((moves, 12), -1.0) if moves <= 20000 else np.full((1, 12), -1.0)

    def u(s):
        return -depth * (np.exp(-s / reach) + np.exp(-(length - s) / reach))

    for m in range(moves):
        if moves <= 20000:
            old[m, :n] = x[:n]
        r = np.random.random()
        ok, where, kind = False, 0.0, 0
        if r < 0.5:
            if n:
                i = np.random.randint(n)
                where = x[i] + 0.8 * (np.random.random() - 0.5)
                ok = 0 <= where <= length
                for j in range(n):
                    ok = ok and (j == i or abs(x[j] - where) >= 1)
                ok = ok and np.random.random() < np.exp(u(x[i]) - u(where))
                if ok:
                    x[i] = where
        elif r < 0.75:
            kind = 1
            where = length * np.random.random()
            ok = True
            for j in range(n):
                ok = ok and abs(x[j] - where) >= 1
            ok = ok and np.random.random() < z * length / (n + 1) * np.exp(-u(where))
            if ok:
                x[n] = where
                n += 1
        else:
            kind = 2
            if n:
                i = np.random.randint(n)
                where = x[i]
                ok = np.random.random() < n / (z * length) * np.exp(u(where))
                if ok:
                    x[i] = x[n - 1]
                    n -= 1
        log[m, 0], log[m, 1], log[m, 2], log[m, 3] = kind, where, 1.0 if ok else 0.0, n
        if (m + 1) % every == 0:
            states[m // every, :n] = x[:n]
    return log, states, old


def check():
    v = wall(X)
    for bulk in (0.05, 0.3, 0.6):
        z = activity(bulk)
        p = exact_counts(v, z)
        rho = solve(v, z)
        log, states, _ = gcmc(z, 4_000_000, 20, 1, L, DEPTH, RANGE)
        tries = log[log[:, 0] == 1]
        print(f"bulk {bulk}: N exact {p @ np.arange(10):.4f}  DFT {rho @ WEIGHT:.4f}  "
              f"GCMC {(states[1000:] >= 0).sum(1).mean():.4f}  local {solve(v, z, 'local') @ WEIGHT:.3f}  "
              f"ideal {(z * np.exp(-v)) @ WEIGHT:.2f}  insertions accepted {tries[:, 2].mean():.4f}")


def movie(folder, bulk=0.3, shown=20, lapse=34, seed=11):
    """Frames for the 3D animation: single moves first, then a time lapse of the same chain."""
    z = activity(bulk)
    log, _, old = gcmc(z, 20_000, 20, seed, L, DEPTH, RANGE)
    inside, mark, extra, label, step = [], [], [], [], []

    def add(beads, marks, top, text, m):
        inside.append(beads), mark.append(marks), extra.append(top), label.append(text), step.append(m)

    m, count = 400, 0
    while count < shown:
        kind, where, ok, _ = log[m]
        beads, after = old[m], old[m + 1]
        n = (beads >= 0).sum()
        if n == 0 and kind != 1:
            m += 1
            continue
        color = 1 if ok else 2
        marks, top = np.zeros(12, int), (-1.0, 0)
        name = ("move", "insert", "delete")[int(kind)]
        why = "accepted" if ok else "rejected"
        if kind == 1:
            top = (where, color)
            if not ok and (np.abs(beads[:n] - where) < 1).any():
                why = "rejected (no room)"
        elif kind == 2:
            marks[np.argmin(np.abs(beads - where))] = color
        else:
            top = (where, color) if 0 <= where <= L else top
        add(beads, marks, top, f"{name}: {why}", m)
        add(after, np.zeros(12, int), (-1.0, 0), f"{name}: {why}", m + 1)
        m += 1
        count += 1
    last = m
    for q in np.geomspace(30, 19_000 - last, lapse).astype(int):
        add(old[last + q], np.zeros(12, int), (-1.0, 0), "time lapse", last + q)
    np.savez(folder / "tube.npz", inside=inside, mark=mark, extra=extra, label=label, step=step, length=L,
             start=400, old=old, bulk=bulk)
    print(label[: 2 * shown: 2])


if __name__ == "__main__":
    check()
    if len(sys.argv) > 1:
        movie(Path(sys.argv[1]))
