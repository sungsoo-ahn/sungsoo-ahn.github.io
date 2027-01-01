"""Running examples of the path-measures post. NumPy only (Blender imports it).

Bead in a moving trap: U(x, t) = |x - c(t)|^2 / 2 at beta = 1, with the center moving
from 0 to L along the first axis. In steps (chain), each shift of the trap by L / K is
followed by an exact relaxation of duration TAU in the fixed trap. In continuous time
(simulate), the center needs time T. Overdamped dynamics with unit mobility,
    dx = -(x - c) dt + u dt + sqrt(2) dw,
where u is an optional control. Everything is Gaussian, so the work statistics are exact.
"""

import numpy as np

L = 3.0
FAST, SLOW = 1.0, 20.0
TAU = 1 / 30                    # relaxation after each shift
FAST_STEPS, SLOW_STEPS = 30, 600
# Typical samples of 36 beads whose paths stay inside the bowl drawn in the movies.
SEEDS = {"forward": 296, "reverse": 105, "control": 296}


def center(t, T):
    return L * np.asarray(t) / T


def dissipation(T):
    """Exact mean dissipated work <W> - dF; dF = 0 and Var W = 2 <W>."""
    return (L / T) ** 2 * (T - 1 + np.exp(-T))


def mean_lag(t, T, reverse=False):
    """Mean of x - c: negative for the forward movie, positive for the reversed one."""
    s = T - np.asarray(t) if reverse else np.asarray(t)
    return (1 if reverse else -1) * (L / T) * (1 - np.exp(-s))


def simulate(n, T, steps, rng, reverse=False, control=0.0, dim=1):
    """Paths indexed by forward time. The reverse protocol is simulated, then flipped.

    Returns paths (steps + 1, n, dim) and the work done in the protocol that was run.
    """
    dt = T / steps
    c = center(np.linspace(0, T, steps + 1), T)
    if reverse:
        c = c[::-1]
    x = rng.standard_normal((n, dim))
    x[:, 0] += c[0]
    out, work = [x.copy()], np.zeros(n)
    for k in range(steps):
        work += 0.5 * ((x[:, 0] - c[k + 1]) ** 2 - (x[:, 0] - c[k]) ** 2)
        force = -x.copy()
        force[:, 0] += c[k + 1] + control
        x = x + force * dt + np.sqrt(2 * dt) * rng.standard_normal(x.shape)
        out.append(x.copy())
    out = np.array(out)
    return (out[::-1] if reverse else out), work


def chain(n, steps, rng, reverse=False):
    """Bowl moved in steps: shift, then exact relaxation, which leaves the Boltzmann distribution invariant.

    The reverse process starts in the last bowl and relaxes before each shift back. Returns
    paths (steps + 1, n) indexed from left to right and the work done in the process that was run.
    """
    c, r = np.linspace(0, L, steps + 1), np.exp(-TAU)
    relax = lambda x, c: c + r * (x - c) + np.sqrt(1 - r * r) * rng.standard_normal(n)
    x, work = rng.standard_normal(n) + (L if reverse else 0), np.zeros(n)
    out = [x]
    for k in (range(steps, 0, -1) if reverse else range(steps)):
        if reverse:
            x = relax(x, c[k])
            work += 0.5 * ((x - c[k - 1]) ** 2 - (x - c[k]) ** 2)
        else:
            work += 0.5 * ((x - c[k + 1]) ** 2 - (x - c[k]) ** 2)
            x = relax(x, c[k + 1])
        out.append(x)
    return np.array(out[::-1] if reverse else out), work


def chain_lag(steps):
    """Mean distance behind the center after each relaxation, and the exact mean work."""
    d, lag = L / steps, [0.0]
    for _ in range(steps):
        lag.append(np.exp(-TAU) * (lag[-1] + d))
    lag = np.array(lag)
    return lag, np.sum(d * (lag[:-1] + d / 2))


INTRO_STILL, INTRO_MOVE = 10, FAST_STEPS     # frames with the bowl at rest, then one frame per step


def intro_bead(sub=20):
    """One bead for the introduction: the bowl rests, then moves. The seed gives an ordinary lag at the end.

    Returns the bead (frames, 2) and the center of the bowl (frames,).
    """
    rng, dt = np.random.default_rng(365), TAU / sub
    centers = L * np.clip(np.arange(1, (INTRO_STILL + INTRO_MOVE) * sub + 1) / sub - INTRO_STILL, 0, None) / INTRO_MOVE
    x = rng.standard_normal(2)
    out = [x]
    for c in centers:
        x = x - (x - np.array([c, 0])) * dt + np.sqrt(2 * dt) * rng.standard_normal(2)
        out.append(x)
    return np.array(out)[::sub], np.concatenate([[0], centers])[::sub]
