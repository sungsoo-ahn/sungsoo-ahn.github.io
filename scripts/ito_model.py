"""Shared toy example of the Ito calculus post: beads kicked at random inside a bowl.

Each bead starts at the bottom and does a planar Brownian motion w(t). Its height is
|w|^2, so Ito's lemma predicts a mean height of 2t. NumPy only: Blender's bundled
Python imports this module too.
"""

import numpy as np

BEADS, FRAMES, T_END = 150, 61, 0.5
RADIUS, HEIGHT = 2.55, 0.30          # drawn bowl: z = HEIGHT * r^2


def bead_paths():
    """Positions with shape (FRAMES, BEADS, 2)."""
    rng = np.random.default_rng(11)
    dt = T_END / (FRAMES - 1)
    steps = np.sqrt(dt) * rng.standard_normal((FRAMES - 1, BEADS, 2))
    return np.concatenate([np.zeros((1, BEADS, 2)), np.cumsum(steps, axis=0)])


def mean_height(paths):
    return (paths**2).sum(-1).mean(-1)


if __name__ == "__main__":
    p = bead_paths()
    print("largest radius", np.linalg.norm(p, axis=-1).max())
    print("mean height at T", mean_height(p)[-1], "exact", 2 * T_END)
