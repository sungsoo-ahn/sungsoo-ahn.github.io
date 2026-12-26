"""One landscape, one question, several sampling methods.

    python scripts/enhanced_sampling_model.py DATA_DIR

Energies are in units of kT and the diffusion constant is 1. The landscape is
    U(x, y) = H (x^2 - 1)^2 + TILT x + K/2 (y - A x)^2,
two valleys (A on the left, B on the right) that are long in y and separated by a barrier in x.
Integrating out y is a Gaussian integral that does not depend on x, so the free energy along x
is exactly H (x^2 - 1)^2 + TILT x. Every method below estimates
    dF = F_B - F_A = -log(P(x > 0) / P(x < 0)).
Needs numpy, scipy, and numba (not in pyproject.toml).
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from numba import njit

H, TILT, K, A = 8.0, 1.0, 2.0, 0.5
DT = 5e-4
BUDGET = 400.0                      # simulated time per estimate, the same for every method
S = np.linspace(-1.8, 1.8, 361)     # grid for biases and profiles along x
SY = np.linspace(-3.6, 3.6, 361)    # the same for y
GAMMA = 10.0                        # bias factor of well-tempered metadynamics
HILL, STRIDE = 0.6, 0.25            # height (kT) and time between hills
WIDTH_X, WIDTH_Y = 0.15, 0.30
KAPPA = 100.0                       # umbrella spring
CENTERS = np.linspace(-1.4, 1.4, 15)
PULL_K, PULL_T, PULL_ENDS = 200.0, 8.0, (-1.0, 1.0)


def potential(x, y):
    return H * (x * x - 1) ** 2 + TILT * x + 0.5 * K * (y - A * x) ** 2


def profile(x):
    return H * (x * x - 1) ** 2 + TILT * x


def difference(p, s=S):
    """dF from an unnormalized density on the grid."""
    left, right = p[s < 0].sum(), p[s > 0].sum()
    return np.inf if right <= 0 else -np.log(right / left)


EXACT = difference(np.exp(-profile(np.linspace(-2.5, 2.5, 100000))), np.linspace(-2.5, 2.5, 100000))


@njit(cache=True)
def _slope(table, lo, h, s):
    u = (s - lo) / h
    i = min(max(int(u), 0), len(table) - 2)
    return (table[i + 1] - table[i]) / h


@njit(cache=True)
def langevin(x, y, steps, every, table, lo, h, axis, seed):
    """Overdamped dynamics on U + V, where V is tabulated along x (axis 0) or y (axis 1)."""
    np.random.seed(seed)
    out = np.empty((steps // every, 2))
    amp = np.sqrt(2 * DT)
    for n in range(steps):
        d = y - A * x
        fx = -4 * H * x * (x * x - 1) - TILT + K * A * d
        fy = -K * d
        if axis == 0:
            fx -= _slope(table, lo, h, x)
        else:
            fy -= _slope(table, lo, h, y)
        x += DT * fx + amp * np.random.normal()
        y += DT * fy + amp * np.random.normal()
        if (n + 1) % every == 0:
            out[n // every] = x, y
    return out


@njit(cache=True)
def metadynamics(x, y, hills, grid, axis, width, height, gamma, every, seed):
    """Well-tempered metadynamics. Returns the path, the hills, and the bias after each hill."""
    np.random.seed(seed)
    n_step = int(round(STRIDE / DT))
    lo, h = grid[0], grid[1] - grid[0]
    bias = np.zeros(len(grid))
    history = np.empty((hills, len(grid)))
    path = np.empty((hills * n_step // every, 2))
    amp = np.sqrt(2 * DT)
    k = 0
    for m in range(hills):
        for n in range(n_step):
            d = y - A * x
            fx = -4 * H * x * (x * x - 1) - TILT + K * A * d
            fy = -K * d
            if axis == 0:
                fx -= _slope(bias, lo, h, x)
            else:
                fy -= _slope(bias, lo, h, y)
            x += DT * fx + amp * np.random.normal()
            y += DT * fy + amp * np.random.normal()
            k += 1
            if k % every == 0:
                path[k // every - 1] = x, y
        s = x if axis == 0 else y
        i = min(max(int((s - lo) / h + 0.5), 0), len(grid) - 1)
        w = height * np.exp(-bias[i] / (gamma - 1))
        bias += w * np.exp(-0.5 * ((grid - s) / width) ** 2)
        history[m] = bias
    return path, history


@njit(cache=True)
def pull(pulls, every, seed):
    """Drag a spring from A to B. Returns positions and the work done so far, per pull."""
    np.random.seed(seed)
    steps = int(round(PULL_T / DT))
    amp = np.sqrt(2 * DT)
    pos = np.empty((pulls, steps // every + 1, 2))
    work = np.zeros((pulls, steps // every + 1))
    a, b = PULL_ENDS
    for p in range(pulls):
        x, y, w = a, A * a, 0.0
        for n in range(-1000, steps):
            c0 = a + (b - a) * max(n, 0) / steps
            c1 = a + (b - a) * max(n + 1, 0) / steps
            if n == 0:
                pos[p, 0] = x, y
            w += 0.5 * PULL_K * ((x - c1) ** 2 - (x - c0) ** 2)
            d = y - A * x
            x += DT * (-4 * H * x * (x * x - 1) - TILT + K * A * d - PULL_K * (x - c1)) + amp * np.random.normal()
            y += DT * (-K * d) + amp * np.random.normal()
            if n >= 0 and (n + 1) % every == 0:
                pos[p, (n + 1) // every] = x, y
                work[p, (n + 1) // every] = w
    return pos, work


ZERO = np.zeros(len(S))
EDGES = np.append(S - 0.005, S[-1] + 0.005)
STATIC = -H * (S * S - 1) ** 2 * (np.abs(S) < 1)     # flattens the barrier, knows nothing of the tilt


def steps(time):
    return int(round(time / DT))


def run(x, y, time, table, seed, every=20, axis=0, grid=S):
    return langevin(x, y, steps(time), every, table, grid[0], grid[1] - grid[0], axis, seed)


def histogram(x, w=None):
    return np.histogram(x, EDGES, weights=w)[0].astype(float)


def wham(counts, biases, iterations=3000):
    """Combine windows: p(s) = sum_k n_k(s) / sum_k N_k exp(f_k - V_k(s))."""
    n = counts.sum(1)
    boltz = np.exp(-biases)
    f = np.zeros(len(n))
    for _ in range(iterations):
        p = counts.sum(0) / ((n * np.exp(f))[:, None] * boltz).sum(0)
        new = -np.log((boltz * p).sum(1))
        new -= new[0]
        if np.abs(new - f).max() < 1e-7:
            break
        f = new
    return p, f


def umbrella(seed, budget=BUDGET):
    each = budget / len(CENTERS)
    biases = 0.5 * KAPPA * (S - CENTERS[:, None]) ** 2
    counts = np.array([histogram(run(c, A * c, each, v, 1000 * seed + k)[int(0.05 * each / DT / 20):, 0])
                       for k, (c, v) in enumerate(zip(CENTERS, biases))])
    p, f = wham(counts, biases)
    return counts, biases, p, f


def hummer_szabo(pos, work, ends=PULL_ENDS, spring=PULL_K):
    """Profile along x from pulls: reweight every time slice by its work, then remove the spring."""
    centers = np.linspace(*ends, work.shape[1])
    num, den = np.zeros(len(S)), np.zeros(len(S))
    for i, c in enumerate(centers):
        w = np.exp(-(work[:, i] - work[:, i].min()))
        shift = np.exp(-work[:, i].min())
        z = w.mean() * shift
        num += histogram(pos[:, i, 0], w * shift) / len(w) / z
        den += np.exp(-0.5 * spring * (S - c) ** 2) / z
    return num / den


def estimate(job):
    kind, seed = job
    if kind == "plain":
        return difference(histogram(run(-1, -A, BUDGET, ZERO, seed)[:, 0]))
    if kind == "static":
        x = run(-1, -A, BUDGET, STATIC, seed)[:, 0]
        return difference(histogram(x, np.exp(np.interp(x, S, STATIC))))
    if kind == "umbrella":
        return difference(umbrella(seed)[2])
    if kind in ("meta", "wrong"):
        axis = int(kind == "wrong")
        grid, width = (SY, WIDTH_Y) if axis else (S, WIDTH_X)
        path, hist = metadynamics(-1.0, -A, int(BUDGET / STRIDE), grid, axis, width, HILL, GAMMA, 20, seed)
        # Average the late bias, then reweight all late samples with it (it hardly changes anymore).
        late = len(hist) // 3
        per = len(path) // len(hist)
        c = np.log(np.exp(-hist[late:] * -GAMMA / (GAMMA - 1)).sum(1) / np.exp(hist[late:] / (GAMMA - 1)).sum(1))
        use = path[late * per:]
        which = np.minimum(np.arange(len(use)) // per + late, len(hist) - 1)
        h = grid[1] - grid[0]
        j = np.clip(((use[:, axis] - grid[0]) / h + 0.5).astype(int), 0, len(grid) - 1)
        v = hist[np.maximum(which - 1, 0), j] - c[np.maximum(which - 1, 0) - late]
        return difference(histogram(use[:, 0], np.exp(v - v.max())))
    if kind == "pull":
        pos, work = pull(int(BUDGET / PULL_T), 20, seed)
        return difference(hummer_szabo(pos, work))
    raise ValueError(kind)


KINDS = ("plain", "static", "umbrella", "meta", "pull", "wrong")


def committor(n=181, m=161):
    """Probability of reaching B before A, from each point, by solving the backward equation."""
    from scipy.sparse import lil_matrix
    from scipy.sparse.linalg import spsolve
    x, y = np.linspace(-1.7, 1.7, n), np.linspace(-2.6, 2.6, m)
    X, Y = np.meshgrid(x, y, indexing="ij")
    U = potential(X, Y)
    hx, hy = x[1] - x[0], y[1] - y[0]
    M, rhs = lil_matrix((n * m, n * m)), np.zeros(n * m)
    a = ((X + 1.02) / 0.25) ** 2 + ((Y + A) / 0.6) ** 2 < 1
    b = ((X - 0.98) / 0.25) ** 2 + ((Y - A) / 0.6) ** 2 < 1
    for i in range(n):
        for j in range(m):
            k = i * m + j
            if a[i, j] or b[i, j]:
                M[k, k], rhs[k] = 1, b[i, j]
                continue
            for di, dj, h in ((1, 0, hx), (-1, 0, hx), (0, 1, hy), (0, -1, hy)):
                p, q = i + di, j + dj
                if 0 <= p < n and 0 <= q < m:
                    r = np.exp(-(U[p, q] - U[i, j]) / 2) / h**2
                    M[k, p * m + q] += r
                    M[k, k] -= r
    return x, y, spsolve(M.tocsr(), rhs).reshape(n, m)


def main(folder):
    folder.mkdir(parents=True, exist_ok=True)
    print("exact dF", EXACT)
    for k in KINDS:
        estimate((k, 0))          # compile once so the workers reuse the cache
    jobs = [(k, s) for k in KINDS for s in range(1, 101)]
    with ProcessPoolExecutor(8) as pool:
        values = np.array(list(pool.map(estimate, jobs, chunksize=5))).reshape(len(KINDS), -1)
    for k, v in zip(KINDS, values):
        ok = np.isfinite(v)
        print(f"{k:9s} saw B in {ok.sum():3d}/100  mean {v[ok].mean():6.2f}  sd {v[ok].std():5.2f}")
    np.savez(folder / "score.npz", values=values, exact=EXACT)
    long = run(-1, -A, 100000, ZERO, 5, every=20)[:, 0]
    side = np.where(long > 0.6, 1, np.where(long < -0.6, -1, 0))
    side = side[side != 0]
    print("plain MD, 100000 time units:", difference(histogram(long)), "crossings", (np.diff(side) != 0).sum())
    x, y, q = committor()
    np.savez(folder / "committor.npz", x=x, y=y, q=q)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
