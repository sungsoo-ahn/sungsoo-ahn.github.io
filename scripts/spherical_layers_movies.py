"""Compute the 3D scenes of the spherical equivariant layers post.

    uv run --with scikit-learn python scripts/spherical_layers_movies.py DATA_DIR [name ...]

Every scene is one npz file of surfaces, arrows, balls and rods, drawn by
render_spherical_layers.py. Surfaces are given by a signed function on the sphere.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from spherical_layers_model import XYZ_TO_ONE, fibonacci, full_basis, harmonics, wigner

PURPLE, AMBER, TEAL, ROSE = "#7A53EC", "#EFA02F", "#17A398", "#D9486B"
GREY, INK = "#B4A9C4", "#3A2E4D"      # purple and amber always mean positive and negative
AZIMUTH, ELEVATION = np.radians(-62), np.radians(20)
VIEW = np.array([np.cos(ELEVATION) * np.cos(AZIMUTH), np.cos(ELEVATION) * np.sin(AZIMUTH), np.sin(ELEVATION)])
RIGHT = np.array([-np.sin(AZIMUTH), np.cos(AZIMUTH), 0.0])
UP = np.cross(VIEW, RIGHT)
ROWS, COLS = 65, 128
theta, phi = np.meshgrid(np.linspace(0, np.pi, ROWS), np.linspace(0, 2 * np.pi, COLS, endpoint=False), indexing="ij")
GRID = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], -1).reshape(-1, 3)
BASIS = [harmonics(l, GRID) for l in range(7)]


def place(across, up=0.0):
    """A point of the picture plane, in scene units."""
    return across * RIGHT + up * UP


def turn(axis, angle):
    return Rotation.from_rotvec(np.asarray(axis, float) / np.linalg.norm(axis) * angle).as_matrix()


def scene(folder, name, res, width, **parts):
    empty = dict(blob_center=np.zeros((0, 3)), blob_radius=np.zeros((1, 0, 1)), blob_tone=np.zeros((1, 0, 1)),
                 arrow=np.zeros((1, 0, 6)), arrow_color=[], arrow_width=[], ball=np.zeros((1, 0, 3)),
                 ball_color=[], ball_size=[], rod=np.zeros((1, 0, 6)), rod_color=[], rod_width=[])
    data = {**empty, **parts}
    for key in ("blob_radius", "blob_tone"):
        data[key] = np.asarray(data[key], np.float32)
    np.savez(Path(folder) / f"{name}.npz", res=res, width=width, view=VIEW, grid=GRID, rows=ROWS, cols=COLS, **data)
    print(name, "frames", max(len(data[k]) for k in ("blob_radius", "arrow", "ball", "rod")))


def lobes(values, size):
    """Radius and color of a signed function."""
    return size * np.abs(values), np.sign(values)


def pyramid(folder, frames=72):
    """All real harmonics up to degree three, turning about the vertical axis."""
    centers, radius, tone = [], [], []
    for l in range(4):
        for m in range(-l, l + 1):
            centers.append(place(1.5 * m, -1.52 * l))
            radius.append([]), tone.append([])
            for f in range(frames):
                spin = turn([0, 0, 1], 2 * np.pi * f / frames)
                y = harmonics(l, GRID @ spin)[:, m + l]              # the shape turned by `spin`
                a, b = lobes(y / np.abs(BASIS[l][:, m + l]).max(), 0.66)
                radius[-1].append(a), tone[-1].append(b)
    centers = np.array(centers) + place(0, 2.28)
    scene(folder, "pyramid", (1240, 740), 10.6, blob_center=centers, blob_radius=np.swapaxes(radius, 0, 1),
          blob_tone=np.swapaxes(tone, 0, 1))


ADD, TUMBLE = 9, 60                                                    # frames per added term, then for one turn


def mix(folder):
    """Add five stretches to a sphere one by one until it becomes a turned Y_2^0, then turn everything."""
    grid = fibonacci(4000)                                              # a tilt that uses all five terms and faces the viewer
    seen = np.abs(grid @ VIEW) < 0.45
    pole = max(grid[seen & (grid[:, 2] > 0)], key=lambda n: np.abs(harmonics(2, n)).min())
    start = Rotation.align_vectors([pole], [[0, 0, 1]])[0].as_matrix()
    swing = VIEW + 0.55 * UP
    small = [place(2.3 * (k - 2), 2.05) for k in range(5)]
    large = [place(-2.75, -1.45), place(2.75, -1.45)]
    peak, radius, tone, rods, weights, done, matrix = BASIS[2][:, 2].max(), [], [], [], [], [], []
    for f in range(1 + 5 * ADD + TUMBLE):
        u = np.clip((f - np.arange(5) * ADD) / ADD, 0, 1)               # how much of each term has been added
        u = 3 * u ** 2 - 2 * u ** 3
        spin = turn(swing, 2 * np.pi * max(f - 5 * ADD, 0) / (TUMBLE + 1))
        matrix.append(wigner(2, spin @ start))
        c = matrix[-1][:, 2]
        # Rotate the z-axis in Y_2^0 directly, independently of the coefficient reconstruction.
        n = spin @ pole
        target = peak * (3 * (GRID @ n) ** 2 - 1) / 2
        assert np.allclose(BASIS[2] @ c, target, atol=1e-12, rtol=0)
        parts = [BASIS[2][:, k] * c[k] for k in range(5)] + [BASIS[2] @ (u * c), target]
        size = [0.72] * 5 + [1.12] * 2
        radius.append([r * (1 + 0.42 * v / peak) for r, v in zip(size, parts)])
        tone.append([1.25 * v / peak for v in parts])
        # A partial sum need not have the target's symmetry axis.
        rods.append([[*(p - 1.95 * n), *(p + 1.95 * n)] if i == 1 or np.all(u == 1)
                     else [*FAR, *FAR] for i, p in enumerate(large)])
        weights.append(c), done.append(u)
    print("coefficients at the start", weights[0].round(2), "sum of squares", np.sum(weights[0] ** 2).round(12))
    np.savez(Path(folder) / "mix_numbers.npz", weights=weights, done=done, matrix=matrix)
    scene(folder, "mix", (1440, 790), 12.0, blob_center=small + large, blob_radius=radius, blob_tone=tone,
          rod=rods, rod_color=[INK] * 2, rod_width=[0.03] * 2)


def upright(folder):
    """The shape of `mix` before it is turned."""
    v, n = BASIS[2][:, 2] / BASIS[2][:, 2].max(), np.array([0, 0, 1.95])
    scene(folder, "upright", (900, 900), 4.4, blob_center=[place(0)], blob_radius=[[1.12 * (1 + 0.42 * v)]], blob_tone=[[1.25 * v]],
          rod=[[[*-n, *n]]], rod_color=[INK], rod_width=[0.03])


def stretch(folder, frames=60):
    """A sphere deformed by each of the five degree-two harmonics."""
    radius, tone, swing = [], [], []
    for f in range(frames):
        a = np.sin(2 * np.pi * f / frames)
        bump = 0.34 * a * BASIS[2] / np.abs(BASIS[2]).max(0)
        radius.append(0.8 * (1 + bump).T), tone.append(bump.T / 0.34), swing.append(a)
    np.save(Path(folder) / "stretch_swing.npy", swing)
    centers = [place(2.35 * (k - 2)) for k in range(5)]
    scene(folder, "stretch", (1440, 330), 11.8, blob_center=centers, blob_radius=radius, blob_tone=tone)


COLUMNS = (0.135, 0.395, 0.635, 0.875)                                   # where the four tables of `pieces` sit
SIDES = (0.130, 0.800)                                                   # where the two arrows of `table` sit
STEP, AXIS = 1.42, 1.25                                                  # length of a unit vector in `table`, of an axis in `pieces`
FAR = np.array([0.0, 0.0, 900.0])


def split_table(table):
    """A 3x3 table of products as the sum of its parts of degree zero, one and two."""
    zero = np.trace(table) / 3 * np.eye(3)
    one = (table - table.T) / 2
    return zero, one, table - zero - one


def on_page(vector, center, width):
    """Where a vector drawn from the page position `center` ends, in units of the figure width."""
    return center[0] + vector @ RIGHT / width, center[1] + vector @ UP / width


def stairs(origin, vector):
    """Walk to the tip of a vector along axes 1, 2, 3: purple rods for positive steps, amber for negative ones."""
    corners = np.concatenate([[np.zeros(3)], np.cumsum(np.diag(vector), axis=0)])
    rods = []
    for sign in (1, -1):
        for k in range(3):
            real = sign * vector[k] > 1e-3
            rods.append([*(origin + corners[k]), *(origin + corners[k + 1])] if real else [*FAR, *(FAR + [0, 0, 0.01])])
    return rods


def two_vectors(frames):
    a, b = np.array([0.55, 0.45, 0.80]), np.array([0.90, -0.35, 0.45])
    a, b = a / np.linalg.norm(a), b / np.linalg.norm(b)
    spins = [turn((0.35, 0.2, 1.0), 2 * np.pi * f / frames) for f in range(frames)]
    return np.array([r @ a for r in spins]), np.array([r @ b for r in spins])


def axes_at(origin, length):
    return [[*origin, *(origin + length * e)] for e in np.eye(3)]


def table(folder, frames=72):
    """Two vectors with their coordinates drawn as steps along the axes."""
    xs, ys = two_vectors(frames)
    where = [place(12 * (c - 0.5), -0.15) for c in SIDES]
    arrows, rods = [], []
    for x, y in zip(xs, ys):
        arrows.append([[*o, *(o + STEP * v)] for o, v in zip(where, (x, y))])
        rods.append(axes_at(where[0], 1.55) + axes_at(where[1], 1.55) + stairs(where[0], STEP * x) + stairs(where[1], STEP * y))
    scene(folder, "table", (1440, 560), 12.0, arrow=arrows, arrow_color=[INK] * 2, arrow_width=[0.055] * 2, rod=rods,
          rod_color=[GREY] * 6 + ([PURPLE] * 3 + [AMBER] * 3) * 2, rod_width=[0.014] * 6 + [0.04] * 12)


def pieces(folder, frames=72):
    """The same two vectors, and the three parts of their table of products."""
    xs, ys = two_vectors(frames)
    where = [place(12 * (c - 0.5)) for c in COLUMNS]
    arrows, rods, radius, tone, sizes = [], [], [], [], []
    for x, y in zip(xs, ys):
        zero, one, two = split_table(np.outer(x, y))
        half = np.array([one[1, 2], one[2, 0], one[0, 1]])               # the outlined cells
        assert np.allclose(2 * half, np.cross(x, y)) and np.isclose(3 * zero[0, 0], x @ y)
        levels = [np.einsum("ni,ij,nj->n", GRID, t, GRID) for t in (zero, two)]    # along axis i this is the cell (i, i)
        assert np.allclose(BASIS[2] @ (np.linalg.pinv(BASIS[2]) @ levels[1]), levels[1])     # purely degree two
        arrows.append([[*where[0], *(where[0] + 1.15 * x)], [*where[0], *(where[0] + 1.15 * y)],
                       [*where[2], *(where[2] + 2.6 * half)]])
        rods.append(sum([axes_at(o, AXIS) for o in where], []) + stairs(where[2], 2.6 * half))
        radius.append([0.66 * (1 + 0.85 * v) for v in levels]), tone.append([v / 0.8 for v in levels])
        sizes.append([np.linalg.norm(t) for t in (zero, one, two)])
    print("sizes of the parts vary by", np.ptp(sizes, axis=0).round(12))
    np.savez(Path(folder) / "pieces_numbers.npz", x=xs, y=ys)
    scene(folder, "pieces", (1440, 370), 12.0, blob_center=[where[1], where[3]], blob_radius=radius, blob_tone=tone,
          arrow=arrows, arrow_color=[INK] * 3, arrow_width=[0.05] * 3, rod=rods,
          rod_color=[GREY] * 12 + [PURPLE] * 3 + [AMBER] * 3, rod_width=[0.013] * 12 + [0.035] * 6)


# The matrix C with its columns in the plain order x1y1, x1y2, ..., x3y3 (axes 1, 2, 3 are x, y, z).
CHANGE = full_basis(1, 1) @ np.kron(XYZ_TO_ONE, XYZ_TO_ONE)
DEGREES = (slice(0, 1), slice(1, 4), slice(4, 9))                        # which rows of C belong to degrees 0, 1 and 2
BASIS_FRAMES = 90


def basis_vectors(f):
    """The two vectors of `basis`, turned together."""
    spin = turn((0.55, 0.25, 1.0), 2 * np.pi * f / BASIS_FRAMES)
    a, b = np.array([0.55, 0.45, 0.80]), np.array([0.90, -0.35, 0.45])
    return spin, spin @ a / np.linalg.norm(a), spin @ b / np.linalg.norm(b)


def basis(folder):
    """One function on the sphere in two bases: the nine products weight mixed shapes, or C turns them into weights of harmonics."""
    pure, fine = np.concatenate(BASIS[:3], axis=1), fibonacci(20000)
    for name, values in (("harmonics", pure), ("mixed", pure @ CHANGE)):
        r, t = zip(*[lobes(v / np.abs(v).max(), 0.66) for v in values.T])
        scene(folder, f"basis_{name}", (1800, 200), 12.6, blob_center=[place(1.4 * (k - 4)) for k in range(9)],
              blob_radius=[r], blob_tone=[t])
    first = CHANGE @ np.kron(*basis_vectors(0)[1:])
    top = np.abs(np.concatenate([harmonics(l, fine) for l in range(3)], axis=1) @ first).max()
    radius, tone = [], []
    for f in range(BASIS_FRAMES):
        spin, a, b = basis_vectors(f)
        products = np.kron(a, b)
        whole, weights = (pure @ CHANGE) @ products, CHANGE @ products
        parts = [pure[:, rows] @ weights[rows] for rows in DEGREES]
        assert np.allclose(whole, sum(parts))                           # both bases give the same function
        assert np.allclose(whole, np.concatenate([harmonics(l, GRID @ spin) for l in range(3)], axis=1) @ first)    # it turns rigidly
        shapes = [lobes(v / top, 1.0) for v in (whole, *parts)]
        radius.append([s[0] for s in shapes]), tone.append([s[1] for s in shapes])
    scene(folder, "basis_shapes", (1600, 400), 9.6, blob_center=[place(2.4 * (k - 1.5)) for k in range(4)],
          blob_radius=radius, blob_tone=tone)


NEIGHBORS, NEIGHBOR_AXIS = [[1.0, 0.1, 0.35], [-0.55, 0.75, 0.55], [0.15, -0.1, -1.0]], (0.3, -0.25, 1.0)


def neighbors(folder, frames=90, cutoffs=(1, 2, 4)):
    """What an atom receives from its neighbors when the angular detail is cut at L."""
    atoms = np.array(NEIGHBORS)
    atoms /= np.linalg.norm(atoms, axis=1, keepdims=True)
    centers = [place(3.7 * (k - 1)) for k in range(3)]
    radius, tone, balls, rods = [], [], [], []
    for f in range(frames):
        now = atoms @ turn(NEIGHBOR_AXIS, 2 * np.pi * f / frames).T
        shapes = []
        for top in cutoffs:
            value = sum(BASIS[l] @ harmonics(l, now).sum(0) for l in range(top + 1))
            shapes.append(value)
        peaks = [np.abs(sum(BASIS[l] @ harmonics(l, atoms).sum(0) for l in range(top + 1))).max() for top in cutoffs]
        parts = [lobes(v / p, 1.12) for v, p in zip(shapes, peaks)]
        radius.append([p[0] for p in parts]), tone.append([p[1] for p in parts])
        balls.append([c + 1.45 * n for c in centers for n in now])
        rods.append([[*c, *(c + 1.45 * n)] for c in centers for n in now])
    n = len(centers) * len(atoms)
    scene(folder, "neighbors", (1440, 470), 11.4, blob_center=centers, blob_radius=radius, blob_tone=tone,
          ball=balls, ball_color=[TEAL] * n, ball_size=[0.17] * n, rod=rods, rod_color=[GREY] * n, rod_width=[0.022] * n)


def align(folder, frames=60):
    """An edge that turns onto the vertical axis, and its harmonics."""
    start = np.array([0.80, -0.30, 0.42])
    start /= np.linalg.norm(start)
    axis = np.cross(start, [0, 0, 1])
    full = np.arccos(start[2])
    edge, numbers = [], []
    for f in range(frames):
        u = np.clip((f - 4) / (frames - 14), 0, 1)
        e = turn(axis, full * (3 * u ** 2 - 2 * u ** 3)) @ start
        edge.append(e), numbers.append(np.concatenate([harmonics(l, e)[0] for l in range(4)]))
    np.save(Path(folder) / "align_numbers.npy", numbers)
    base = place(0, -0.55)
    edge = np.array(edge)
    scene(folder, "align", (560, 560), 3.6, arrow=[[[*base, *(base + 1.25 * e)]] for e in edge], arrow_color=[INK],
          arrow_width=[0.05], ball=[[base, base + 1.5 * e] for e in edge], ball_color=[GREY, TEAL], ball_size=[0.22, 0.2],
          rod=[[[*(base - [0, 0, 0.5]), *(base + [0, 0, 2.05])]]] * frames, rod_color=[GREY], rod_width=[0.016])


# --- a toy molecule: one stretched and one squeezed bond, held by springs
REST = np.array([[0.0, 0.0], [0.96, 0.0], [-0.24, 0.93]])
SPRINGS = {(0, 1): (1.0, 0.96), (0, 2): (1.0, 0.96), (1, 2): (0.45, 1.52)}


def spring_forces(x):
    out = np.zeros_like(x)
    for (i, j), (k, length) in SPRINGS.items():
        d = x[..., j, :] - x[..., i, :]
        r = np.linalg.norm(d, axis=-1, keepdims=True)
        pull = k * (r - length) * d / r
        out[..., i, :] += pull
        out[..., j, :] -= pull
    return out


def radial_features(x, count=8):
    """Sum over neighbors of W(r) Y1(direction) with W a sum of bumps: the post's layer, scalar in, vector out."""
    centers, cols = np.linspace(0.5, 2.2, count), []
    for i, j in SPRINGS:
        d = x[:, j] - x[:, i]
        r = np.linalg.norm(d, axis=-1, keepdims=True)
        y = harmonics(1, d) @ XYZ_TO_ONE                               # back to (x, y, z)
        for c in centers:
            block = np.zeros_like(x)
            block[:, i], block[:, j] = y * np.exp(-((r - c) / 0.25) ** 2), -y * np.exp(-((r - c) / 0.25) ** 2)
            cols.append(block.reshape(-1))
    return np.stack(cols, 1)


def forces(folder, frames=90, samples=6000):
    """Fit both models on one orientation, then turn the molecule."""
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(0)
    rest = REST[:, :1] * RIGHT + REST[:, 1:] * UP
    rest = rest - rest.mean(0)
    train = rest + 0.10 * rng.normal(size=(samples, 3, 3))
    target = spring_forces(train)
    unit = target.std()
    net = MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh", alpha=1e-6, learning_rate_init=2e-3, max_iter=200,
                       n_iter_no_change=30, random_state=0).fit(train.reshape(samples, 9), target.reshape(samples, 9) / unit)
    weights = np.linalg.lstsq(radial_features(train), target.reshape(-1), rcond=1e-4)[0]
    shown = rest + np.array([0.0, 0.34, -0.26])[:, None] * np.stack([rest[0] - rest[0], rest[1] - rest[0], rest[2] - rest[0]])
    shown = shown - shown.mean(0)
    axis = VIEW + 0.42 * UP + 0.2 * RIGHT
    turned = np.array([shown @ turn(axis, 2 * np.pi * f / frames).T for f in range(frames)])
    truth = spring_forces(turned)
    plain = unit * net.predict(turned.reshape(frames, 9)).reshape(frames, 3, 3)
    layer = (radial_features(turned) @ weights).reshape(frames, 3, 3)
    size = np.linalg.norm(truth[0])
    error = [np.linalg.norm((p - truth).reshape(frames, 9), axis=1) / size for p in (layer, plain)]
    test = rest + 0.10 * rng.normal(size=(1000, 3, 3))
    for name, p in (("layer", radial_features(test) @ weights), ("plain", unit * net.predict(test.reshape(-1, 9)).reshape(-1))):
        print(name, "relative test error on the trained orientation",
              np.linalg.norm(p - spring_forces(test).reshape(-1)) / np.linalg.norm(spring_forces(test)))
    print("errors while turning: layer", error[0].max(), "plain", error[1][0], error[1].max())
    np.save(Path(folder) / "forces_error.npy", error)
    arrows, balls, rods = [], [], []
    centers = [place(-2.1), place(2.1)]
    for f in range(frames):
        x = turned[f]
        balls.append([c + a for c in centers for a in x])
        rods.append([[*(c + x[0]), *(c + x[k])] for c in centers for k in (1, 2)])
        lift = 0.32 * VIEW                                              # keep the arrows in front of the atoms
        arrows.append([[*(c + a + lift), *(c + a + lift + 1.75 * v)] for c, p in zip(centers, (layer[f], plain[f]))
                       for a, v in zip(x, p)] + [[*(centers[1] + a + 0.25 * VIEW), *(centers[1] + a + 0.25 * VIEW + 1.75 * v)]
                                                 for a, v in zip(x, truth[f])])
    kinds, sizes = ["#6F6383", "#D8CEEA", "#D8CEEA"] * 2, [0.36, 0.25, 0.25] * 2
    scene(folder, "forces", (1440, 640), 8.2, ball=balls, ball_color=kinds, ball_size=sizes, rod=rods,
          rod_color=[GREY] * 4, rod_width=[0.07] * 4, arrow=arrows, arrow_color=[TEAL] * 3 + [ROSE] * 3 + [GREY] * 3,
          arrow_width=[0.05] * 6 + [0.035] * 3)


ALL = dict(pyramid=pyramid, mix=mix, upright=upright, stretch=stretch, table=table, pieces=pieces, basis=basis, neighbors=neighbors, align=align, forces=forces)
if __name__ == "__main__":
    Path(sys.argv[1]).mkdir(parents=True, exist_ok=True)
    for name in sys.argv[2:] or ALL:
        ALL[name](sys.argv[1])
