"""Biases on both coordinates of the two-valley landscape: moving springs, a grid of springs, round hills.

    python scripts/enhanced_sampling_plane.py DATA_DIR

The landscape, units, and time step are those of enhanced_sampling_model.py. Springs are
    V(x, y) = SPRING/2 ((x - cx)^2 + (y - cy)^2)
and hills are round Gaussians. Writes plane_score.npz (P(B)/P(A) with the shared budget),
plane_pull.npz (error against pull duration), and the data of the figures.
Needs numpy, scipy, and numba.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from numba import njit

import enhanced_sampling_model as m
from enhanced_sampling_model import A, DT, H, K, TILT

SPRING = 100.0                                    # spring that is dragged or held along the line A-B
ENDS = np.array([[-1.0, -A], [1.0, A]])           # the two valley floors
STOPS = 11                                        # held positions along the line
GRID_SPRING = 50.0                                # softer springs that cover the plane
GX, GY = np.linspace(-1.4, 1.4, 11), np.linspace(-2.4, 2.4, 11)
HILL, ROUND, STRIDE = 1.0, 0.2, 0.25              # height (kT), width, and time between round hills
BX, BY = np.linspace(-2.0, 2.0, 101), np.linspace(-4.0, 4.0, 201)


@njit(cache=True)
def _force(x, y):
    d = y - A * x
    return -4 * H * x * (x * x - 1) - TILT + K * A * d, -K * d


@njit(cache=True)
def pull(pulls, time, every, seed, spring=SPRING):
    """Drag a spring from A to B in a straight line. Returns positions and the work so far."""
    np.random.seed(seed)
    steps, amp = int(round(time / DT)), np.sqrt(2 * DT)
    pos, work = np.empty((pulls, steps // every + 1, 2)), np.zeros((pulls, steps // every + 1))
    for p in range(pulls):
        x, y, w = -1.0, -A, 0.0
        for n in range(-1000, steps):
            c0, c1 = -1 + 2 * max(n, 0) / steps, -1 + 2 * max(n + 1, 0) / steps
            if n == 0:
                pos[p, 0] = x, y
            w += 0.5 * spring * ((x - c1) ** 2 + (y - A * c1) ** 2 - (x - c0) ** 2 - (y - A * c0) ** 2)
            fx, fy = _force(x, y)
            x += DT * (fx - spring * (x - c1)) + amp * np.random.normal()
            y += DT * (fy - spring * (y - A * c1)) + amp * np.random.normal()
            if n >= 0 and (n + 1) % every == 0:
                pos[p, (n + 1) // every] = x, y
                work[p, (n + 1) // every] = w
    return pos, work


@njit(cache=True)
def hold(centers, spring, steps, every, seed):
    """One run per static spring, started at its center; the first 200 steps are dropped."""
    np.random.seed(seed)
    amp = np.sqrt(2 * DT)
    out = np.empty((len(centers), steps // every, 2))
    for k in range(len(centers)):
        cx, cy = centers[k]
        x, y = cx, cy
        for n in range(-200, steps // every * every):
            fx, fy = _force(x, y)
            x += DT * (fx - spring * (x - cx)) + amp * np.random.normal()
            y += DT * (fy - spring * (y - cy)) + amp * np.random.normal()
            if n >= 0 and (n + 1) % every == 0:
                out[k, n // every] = x, y
    return out


def join(samples, centers, spring):
    """MBAR for equal sample counts: free energy of every window, and the weight of every sample."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    flat = samples.reshape(-1, 2)
    v = 0.5 * spring * ((flat[:, None] - centers) ** 2).sum(-1)            # samples by windows
    n = samples.shape[1]

    def loss(f):
        f = f - f[0]
        top = logsumexp(f - v, axis=1, keepdims=True)
        p = np.exp(f - v - top)
        g = p.sum(0) / n - 1
        return top.sum() / n - f.sum(), g

    f = minimize(loss, np.zeros(len(centers)), jac=True, method="L-BFGS-B", options=dict(maxiter=2000, ftol=1e-13, gtol=1e-5)).x
    f -= f[0]
    logw = -logsumexp(f - v, axis=1)
    return f, logw - logw.max()


def grid_centers():
    return np.stack(np.meshgrid(GX, GY, indexing="ij"), -1).reshape(-1, 2)


def grid_umbrella(seed, budget=m.BUDGET, every=80):
    c = grid_centers()
    s = hold(c, GRID_SPRING, int(budget / len(c) / DT) - 200, every, seed)
    f, logw = join(s, c, GRID_SPRING)
    return s, c, f, logw


def line_umbrella(seed, budget=m.BUDGET, every=80):
    t = np.linspace(0, 1, STOPS)[:, None]
    c = (1 - t) * ENDS[0] + t * ENDS[1]
    s = hold(c, SPRING, int(budget / STOPS / DT) - 200, every, seed)
    f, logw = join(s, c, SPRING)
    return s, c, f, logw


@njit(cache=True)
def _grid_bias(b, x, y):
    """Value and slopes of a bias tabulated on BX x BY, by bilinear interpolation."""
    hx, hy = BX[1] - BX[0], BY[1] - BY[0]
    i = min(max(int((x - BX[0]) / hx), 0), len(BX) - 2)
    j = min(max(int((y - BY[0]) / hy), 0), len(BY) - 2)
    u, v = (x - BX[i]) / hx, (y - BY[j]) / hy
    a, c, d, e = b[i, j], b[i + 1, j], b[i, j + 1], b[i + 1, j + 1]
    val = (1 - u) * (1 - v) * a + u * (1 - v) * c + (1 - u) * v * d + u * v * e
    return val, ((1 - v) * (c - a) + v * (e - d)) / hx, ((1 - u) * (d - a) + u * (e - c)) / hy


@njit(cache=True)
def hills(count, every, seed, height=HILL, gamma=m.GAMMA):
    """Well-tempered metadynamics with round hills. Returns path, hill centers, heights, final bias."""
    np.random.seed(seed)
    n_step, amp = int(round(STRIDE / DT)), np.sqrt(2 * DT)
    b = np.zeros((len(BX), len(BY)))
    path, spots, high = np.empty((count * n_step // every, 2)), np.empty((count, 2)), np.empty(count)
    value = np.empty(count * n_step // every)
    shift = np.empty(count)
    x, y, k = -1.0, -A, 0
    for q in range(count):
        # Growth of the whole bias, removed from the weights (Tiwary and Parrinello).
        top = b.max()
        shift[q] = top + np.log(np.exp(gamma * (b - top) / (gamma - 1)).sum() / np.exp((b - top) / (gamma - 1)).sum())
        for _ in range(n_step):
            val, gx, gy = _grid_bias(b, x, y)
            fx, fy = _force(x, y)
            x += DT * (fx - gx) + amp * np.random.normal()
            y += DT * (fy - gy) + amp * np.random.normal()
            k += 1
            if k % every == 0:
                path[k // every - 1] = x, y
                value[k // every - 1] = _grid_bias(b, x, y)[0]
        w = height * np.exp(-_grid_bias(b, x, y)[0] / (gamma - 1))
        spots[q], high[q] = (x, y), w
        ex, ey = np.exp(-0.5 * ((BX - x) / ROUND) ** 2), np.exp(-0.5 * ((BY - y) / ROUND) ** 2)
        b += w * np.outer(ex, ey)
    return path, value, shift, spots, high, b


def ratio(x, logw):
    w = np.exp(logw - logw.max())
    right = w[x > 0].sum()
    return -np.log(right / w[x < 0].sum()) if right > 0 else np.inf


def plane_meta(seed, budget=m.BUDGET, every=20):
    path, value, shift, *_ = hills(int(budget / STRIDE), every, seed)
    per = len(path) // len(shift)
    late = len(path) // 3
    return ratio(path[late:, 0], (value - np.repeat(shift, per))[late:])


def spring_exact():
    """Free energy difference between the two end positions of the spring."""
    x, y = np.linspace(-2, 2, 801)[:, None], np.linspace(-3, 3, 1201)
    z = [np.exp(-m.potential(x, y) - SPRING / 2 * ((x - a) ** 2 + (y - b) ** 2)).sum() for a, b in ENDS]
    return -np.log(z[1] / z[0])


def jarzynski(w):
    return -np.log(np.exp(-(w - w.min())).mean()) + w.min()


TIMES = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)          # duration of one pull; BUDGET / duration pulls per estimate


def estimate(job):
    kind, seed = job
    if kind == "grid":
        s, _, _, logw = grid_umbrella(seed)
        return ratio(s[..., 0].ravel(), logw)
    if kind == "hills":
        return plane_meta(seed)
    if kind == "line":
        return line_umbrella(seed)[2][-1]
    time = float(kind)
    _, w = pull(int(m.BUDGET / time), time, int(round(time / DT)), seed)
    return jarzynski(w[:, -1])


def main(folder, repeats=100):
    folder.mkdir(parents=True, exist_ok=True)
    kinds = ["grid", "hills", "line", *map(str, TIMES)]
    for k in kinds:
        estimate((k, 0))                          # compile once so the workers reuse the cache
    jobs = [(k, s) for k in kinds for s in range(1, repeats + 1)]
    with ProcessPoolExecutor(6) as pool:
        v = np.array(list(pool.map(estimate, jobs, chunksize=5))).reshape(len(kinds), -1)
    exact = [m.EXACT, m.EXACT] + [spring_exact()] * (len(kinds) - 2)
    for k, e, r in zip(kinds, exact, v):
        ok = np.isfinite(r)
        print(f"{k:6s} estimates {ok.sum():3d}  exact {e:.2f}  mean {r[ok].mean():.2f}  sd {r[ok].std():.2f}  rms error {np.sqrt(((r[ok] - e) ** 2).mean()):.2f}")
    np.savez(folder / "plane_score.npz", kinds=kinds, values=v, exact=exact, times=TIMES)


def hills_movie(folder, shown=(*range(0, 240, 8), *range(240, 801, 28))):
    """Pick a run of round hills whose first crossing falls in the middle of the movie."""
    from itertools import count
    for seed in count(1):
        path, _, _, spots, high, b = hills(shown[-1], 20, seed)
        per = len(path) // shown[-1]
        first = np.argmax(path[:, 0] > 0.8) // per if (path[:, 0] > 0.8).any() else 0
        if 100 < first < 170 and (path[(first + 5) * per:(first + 60) * per, 0] > 0).all():
            break
    x, y = np.meshgrid(BX, BY, indexing="ij")
    total = (m.potential(x, y) + b)[m.potential(x, y) - m.potential(-1, -A) < 7]
    print(f"round hills: seed {seed}, first in B after hill {first}, U + V below 7 kT has spread {total.std():.2f}")
    pos = np.vstack([[-1.0, -A], path])[np.array(shown) * per]
    np.savez(folder / "round.npz", pos=pos, hills=shown, spots=spots, high=high, width=ROUND)


if __name__ == "__main__":
    hills_movie(Path(sys.argv[1]))
    main(Path(sys.argv[1]))
