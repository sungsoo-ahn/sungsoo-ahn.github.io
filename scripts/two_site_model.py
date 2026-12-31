"""Two exactly solvable toys of the quantum chemistry post, shared by Blender and Matplotlib.

1. Hydrogen atom with the trial orbital exp(-zeta r): E = zeta^2/2 - zeta.
2. The two-site molecule. A state is (a, b, c) with a^2 + b^2 + c^2 = 1: amplitudes for both electrons on the
   left atom, both on the right, and one on each. HOP moves one electron, REPEL is the cost of sharing an atom.
"""

import numpy as np

# Size 1/zeta of the cloud: too large, too small, then the best value 1.
_u = np.linspace(0, 1, 26)
_v = np.linspace(0, 1, 11)[1:]
SIZES = np.r_[2.0 + (0.42 - 2.0) * _u ** 2 * (3 - 2 * _u), 0.42 + 0.58 * _v ** 2 * (3 - 2 * _v)]
ZETAS = 1 / SIZES

HOP, REPEL = 0.5, 1.0


def inner(a, b, c):
    """Kinetic plus repulsion energy <T + V_ee>; the atoms' pull is left out because only the density sets it."""
    return -2 * np.sqrt(2) * HOP * c * (a + b) + REPEL * (a * a + b * b)


def level(q, n=241):
    """States with density difference n_right - n_left = 2 (b^2 - a^2) = q, on the front half (c >= 0)."""
    h = -q / 2
    major = np.sqrt(np.clip(np.linspace(0, 1, n) ** 1.0, 0, 1))
    big = np.sqrt(abs(h) + (1 - abs(h)) / 2 * major ** 2)          # the larger of |a|, |b|
    small = np.sqrt(np.maximum(big ** 2 - abs(h), 0))
    c = np.sqrt(np.maximum(1 - big ** 2 - small ** 2, 0))
    one = np.c_[np.r_[big[::-1], big[1:]], np.r_[small[::-1], -small[1:]], np.r_[c[::-1], c[1:]]]
    if h < 0:
        one = one[:, [1, 0, 2]]
    flip = one * [-1, -1, 1]
    return one, flip


def best(q):
    """The state with the lowest T + V_ee for each density difference q."""
    out = []
    for v in np.atleast_1d(q):
        s = np.vstack(level(v, 4001))
        out.append(s[inner(*s.T).argmin()])
    return np.array(out)


def movie():
    """Frames (q, state, densities finished so far, pull of the atoms).

    Slide to the best state on one line, repeat for every line, then minimize over the lines and tilt the atoms.
    """
    qs = np.linspace(-1.7, 1.7, 35)
    frames, done = [], []
    line = level(qs[0], 241)[0]
    e = inner(*line.T)
    start, stop = 25, int(e.argmin())
    for u in np.linspace(0, 1, 14):
        k = int(round(start + (stop - start) * u * u * (3 - 2 * u)))
        frames.append((qs[0], line[k], np.array([]), 0.0))
    for i, q in enumerate(qs):
        done.append(q)
        frames.append((q, best(q)[0], np.array(done), 0.0))
    for u in np.linspace(0, 1, 9)[1:]:
        q = qs[-1] * (1 - u * u * (3 - 2 * u))
        frames.append((q, best(q)[0], qs, 0.0))
    fine = np.linspace(-1.99, 1.99, 1991)
    F = universal(fine)
    for u in np.linspace(0, 1, 13)[1:]:
        pull = 1.0 * u * u * (3 - 2 * u)
        q = fine[np.argmin(F - pull * fine / 2)]
        frames.append((q, best(q)[0], qs, pull))
    return frames


def universal(q):
    return inner(*best(q).T)


if __name__ == "__main__":
    H = np.array([[REPEL, 0, -np.sqrt(2) * HOP], [0, REPEL, -np.sqrt(2) * HOP], [-np.sqrt(2) * HOP] * 2 + [0]])
    q = np.linspace(-1.99, 1.99, 399)
    F = universal(q)
    for pull in (0.0, 0.4, 1.0):
        # v_ext is +pull/2 on the left atom and -pull/2 on the right one.
        exact = np.linalg.eigh(H + np.diag([pull, -pull, 0]))
        a, b, _ = exact[1][:, 0]
        total = F - pull * q / 2
        print(f"pull {pull}: exact {exact[0][0]:.5f} at q={2 * (b * b - a * a):.3f}; "
              f"density search {total.min():.5f} at q={q[total.argmin()]:.3f}")


def climb():
    """Energies tried in the box movie, in units of E1, and the frames where the wave fits; it ends at the third one."""
    energies, holds = [], []
    for a, b, n in ((0.25, 1, 11), (1, 4, 17), (4, 9, 21)):
        u = np.linspace(0, 1, n)
        energies += list(a + (b - a) * u * u * (3 - 2 * u))[1 if energies else 0:]
        holds.append(len(energies) - 1)
    return energies, holds


def shot_counts():
    """How many measurements of H2 each movie frame shows: the first ones singly, then more and more, then all of them twice."""
    ramp = np.unique(np.round(np.geomspace(6, 400, 26)).astype(int))
    return np.r_[1, 2, 3, 4, ramp, 400, 400]


APART = 1.401                                      # distance of the protons in H2, in bohr
OVERLAP = np.exp(-APART) * (1 + APART + APART ** 2 / 3)


def shares(n=27):
    """Weight c of the right atom in the wave left + c * right, from equal to opposite signs."""
    return np.cos(np.linspace(0, np.pi, n))


def combined(x, y, c):
    """Normalized wave of one electron shared by two protons, and the density if the two probabilities were added instead."""
    left, right = (np.exp(-np.hypot(x - s * APART / 2, y)) / np.sqrt(np.pi) for s in (-1, 1))
    return (left + c * right) / np.sqrt(1 + c * c + 2 * c * OVERLAP), (left ** 2 + c * c * right ** 2) / (1 + c * c)


def guesses(n=26):
    """Mixing weights of the hydrogen movie, from the guess exp(-r^2) to the solution exp(-r)."""
    t = np.linspace(0, 1, n)
    return t * t * (3 - 2 * t)


def applied(r, u):
    """The wave exp(-(1-u) r^2 - u r) of one electron around a proton, and its kinetic and attraction parts, each divided by the wave."""
    slope = 2 * (1 - u) * r + u
    return np.exp(-(1 - u) * r ** 2 - u * r), (1 - u) + slope / r - slope ** 2 / 2, -1 / r
