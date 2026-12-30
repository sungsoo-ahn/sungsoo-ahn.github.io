"""Exact ingredients behind the spherical equivariant layers post.

Real spherical harmonics, real Wigner-D matrices and Clebsch-Gordan matrices, all in the
order m = -l..l, so that degree one is (y, z, x). Run the file to check every identity that
the post states:

    uv run python scripts/spherical_layers_model.py
"""

from functools import lru_cache

import numpy as np
from scipy.linalg import block_diag, null_space
from scipy.spatial.transform import Rotation
from scipy.special import sph_harm_y

XYZ_TO_ONE = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]], float)      # (x, y, z) -> (y, z, x)


def harmonics(degree, r):
    """Real spherical harmonics at directions r (n, 3), as an (n, 2l+1) array."""
    r = np.atleast_2d(np.asarray(r, float))
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    theta, phi = np.arccos(np.clip(r[:, 2], -1, 1)), np.arctan2(r[:, 1], r[:, 0])
    out = []
    for m in range(-degree, degree + 1):
        y = sph_harm_y(degree, abs(m), theta, phi) * (-1) ** m
        out.append(y.real if m == 0 else np.sqrt(2) * (y.real if m > 0 else y.imag))
    return np.stack(out, axis=1)


def fibonacci(n):
    """n nearly uniform directions."""
    i = np.arange(n) + 0.5
    z, phi = 1 - 2 * i / n, np.pi * (1 + 5 ** 0.5) * i
    s = np.sqrt(1 - z ** 2)
    return np.stack([s * np.cos(phi), s * np.sin(phi), z], axis=1)


@lru_cache
def _basis(degree):
    points = fibonacci(8 * (2 * degree + 1) + 40)
    return points, np.linalg.pinv(harmonics(degree, points))


def wigner(degree, rotation):
    """The real matrix D with Y(R r) = D(R) Y(r)."""
    points, inverse = _basis(degree)
    return (inverse @ harmonics(degree, points @ np.asarray(rotation).T)).T


@lru_cache
def coupling(l1, l2, degree):
    """Clebsch-Gordan block (2l+1, 2l1+1, 2l2+1): the only map with D_l C = C (D_l1 x D_l2).

    It is unique up to a sign, chosen so that 1x1 -> 0 is the dot product over sqrt(3) and
    1x1 -> 1 is the cross product over sqrt(2).
    """
    rows, pair, one = [], (2 * l1 + 1) * (2 * l2 + 1), np.eye(2 * degree + 1)
    for seed in range(2):
        r = Rotation.random(random_state=seed + 7).as_matrix()
        big = np.kron(wigner(l1, r), wigner(l2, r))
        rows.append(np.kron(wigner(degree, r), np.eye(pair)) - np.kron(one, big.T))
    space = null_space(np.concatenate(rows), rcond=1e-9)
    assert space.shape[1] == 1, (l1, l2, degree, space.shape)
    c = (space[:, 0] * np.sqrt(2 * degree + 1)).reshape(2 * degree + 1, 2 * l1 + 1, 2 * l2 + 1)
    first = c.ravel()[np.flatnonzero(np.abs(c.ravel()) > 1e-6)[0]]
    c = c * np.sign(first)
    if (l1, l2, degree) == (1, 1, 1):
        x, y = np.eye(3)[:2]
        got = np.einsum("mab,a,b", c, XYZ_TO_ONE @ x, XYZ_TO_ONE @ y)
        c = c * np.sign(got @ (XYZ_TO_ONE @ np.cross(x, y)))
    return c


def product(x, l1, y, l2, degree):
    return np.einsum("mab,a,b->m", coupling(l1, l2, degree), x, y)


def full_basis(l1, l2):
    """The orthogonal matrix C that acts on the products x_a y_b listed row by row."""
    return np.concatenate([coupling(l1, l2, l).reshape(2 * l + 1, -1) for l in range(abs(l1 - l2), l1 + l2 + 1)])


def check():
    rng = np.random.default_rng(0)
    r1, r2 = (Rotation.random(random_state=s).as_matrix() for s in (1, 2))
    r = rng.normal(size=(6, 3))
    def close(name, a, b, tol=1e-9):
        gap = np.abs(np.asarray(a) - np.asarray(b)).max()
        print(f"{'ok ' if gap < tol else 'BAD'} {name}: {gap:.1e}")
        assert gap < tol, name
    for l in range(5):
        d = wigner(l, r1)
        close(f"D{l} orthogonal", d @ d.T, np.eye(2 * l + 1))
        close(f"D{l}(R1 R2) = D(R1) D(R2)", wigner(l, r1 @ r2), d @ wigner(l, r2))
        close(f"Y{l}(R r) = D Y(r)", harmonics(l, r @ r1.T), harmonics(l, r) @ d.T)
        close(f"Y{l}(R^-1 r) = D^T Y(r)", harmonics(l, r @ r1), harmonics(l, r) @ d)
    close("D1 is R in the order (y, z, x)", wigner(1, r1), XYZ_TO_ONE @ r1 @ XYZ_TO_ONE.T)
    for l1, l2 in ((1, 1), (1, 2), (2, 2)):
        c, degrees = full_basis(l1, l2), range(abs(l1 - l2), l1 + l2 + 1)
        big = np.kron(wigner(l1, r1), wigner(l2, r1))
        close(f"C{l1}{l2} orthogonal", c @ c.T, np.eye(len(c)))
        close(f"C (D{l1} x D{l2}) C^T is block diagonal", c @ big @ c.T, block_diag(*[wigner(l, r1) for l in degrees]))
        # stacking columns instead of rows swaps the Kronecker factors
        x, y = rng.normal(size=2 * l1 + 1), rng.normal(size=2 * l2 + 1)
        vec = lambda a: a.reshape(-1, order="F")
        close("vec(D1 x y^T D2^T) = (D2 x D1) vec(x y^T)", vec(wigner(l1, r1) @ np.outer(x, y) @ wigner(l2, r1).T),
              np.kron(wigner(l2, r1), wigner(l1, r1)) @ vec(np.outer(x, y)))
    a, b = rng.normal(size=(2, 3))
    xa, xb = XYZ_TO_ONE @ a, XYZ_TO_ONE @ b
    close("1x1->0 is a.b / sqrt 3", product(xa, 1, xb, 1, 0), [a @ b / 3 ** 0.5])
    close("1x1->1 is a x b / sqrt 2", product(xa, 1, xb, 1, 1), XYZ_TO_ONE @ np.cross(a, b) / 2 ** 0.5)
    s = (np.outer(a, b) + np.outer(b, a)) / 2 - np.eye(3) * (a @ b) / 3
    close("1x1->2 has the norm of the symmetric traceless part", np.linalg.norm(product(xa, 1, xb, 1, 2)), np.linalg.norm(s))
    close("a x a has no degree-one part", product(xa, 1, xa, 1, 1), np.zeros(3))
    # two arrows in a plane: dot product and area stay, the other two combinations turn twice as fast
    turn = lambda q: np.array([[np.cos(q), -np.sin(q)], [np.sin(q), np.cos(q)]])
    parts = lambda m: np.array([m[0, 0] + m[1, 1], m[0, 1] - m[1, 0], m[0, 0] - m[1, 1], m[0, 1] + m[1, 0]])
    before, after = parts(np.outer(a[:2], b[:2])), parts(np.outer(turn(0.7) @ a[:2], turn(0.7) @ b[:2]))
    close("in a plane, dot product and area do not change", after[:2], before[:2])
    close("in a plane, the other two turn twice as fast", after[2:], turn(1.4) @ before[2:])
    m = np.outer(a, b)
    close("mirrored cells are the steps of a x b", [m[1, 2] - m[2, 1], m[2, 0] - m[0, 2], m[0, 1] - m[1, 0]], np.cross(a, b))
    # an edge along z only excites m = 0, and the coupling then keeps m up to its sign
    for l in range(1, 5):
        y = harmonics(l, [0, 0, 1])[0]
        close(f"Y{l}(z) has only m = 0", np.delete(y, l), np.zeros(2 * l))
    worst = 0
    for l1, l2, l in ((1, 1, 1), (2, 1, 2), (2, 2, 3), (3, 2, 2)):
        m = coupling(l1, l2, l)[:, :, l2]                          # filter component m = 0
        out, inp = np.meshgrid(np.arange(-l, l + 1), np.arange(-l1, l1 + 1), indexing="ij")
        worst = max(worst, np.abs(m[np.abs(out) != np.abs(inp)]).max())
    close("aligned products only pair m with +-m", worst, 0)
    # the usual layer is linear in the features, so products with a fixed filter are no nonlinearity
    h, g, f = rng.normal(size=5), rng.normal(size=5), harmonics(2, r[:1])[0]
    close("h -> h x Y is linear in h", product(2 * h - 3 * g, 2, f, 2, 2), 2 * product(h, 2, f, 2, 2) - 3 * product(g, 2, f, 2, 2))
    relu = lambda v: np.maximum(v, 0)
    d = wigner(2, r1)
    print("    ReLU on components breaks the rule by", round(np.abs(relu(d @ h) - d @ relu(h)).max(), 2))
    gate = lambda v: v / (1 + np.exp(-np.linalg.norm(v)))
    close("norm gate commutes with D", gate(d @ h), d @ gate(h))
    # cost: nonzero coefficients summed over all degree triples up to L
    dense = [sum((2 * a + 1) * (2 * b + 1) * (2 * c + 1) for a in range(L + 1) for b in range(L + 1)
                 for c in range(abs(a - b), min(a + b, L) + 1)) for L in (16, 32, 64)]
    print("    dense entries grow as L^", np.round(np.log2(np.divide(dense[1:], dense[:-1])), 2))


if __name__ == "__main__":
    check()
