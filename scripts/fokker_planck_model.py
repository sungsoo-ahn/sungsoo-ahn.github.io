"""Exact solution of the running example in the Fokker-Planck post.

The SDE is the one-dimensional Ornstein-Uhlenbeck process dx = -x dt + sqrt(2) dw
started from two equally weighted Gaussians. Its density is known in closed form,
so every curve in the post's figures is exact. NumPy only: Blender's bundled
Python imports this module too.
"""

import numpy as np

G = np.sqrt(2.0)
CENTERS = (-1.7, 1.7)
STD0 = 0.3
T_END = 1.5


def moments(t):
    """Mean factor and variance of one component at time t."""
    return np.exp(-t), 1.0 + (STD0**2 - 1.0) * np.exp(-2.0 * t)


def _components(x, t):
    decay, var = moments(t)
    return [0.5 * np.exp(-((x - c * decay) ** 2) / (2 * var)) / np.sqrt(2 * np.pi * var)
            for c in CENTERS]


def density(x, t):
    return sum(_components(x, t))


def score(x, t):
    decay, var = moments(t)
    parts = _components(x, t)
    return sum(-(x - c * decay) / var * p for c, p in zip(CENTERS, parts)) / sum(parts)


def drift(x, t):
    return -x


def ode_velocity(x, t):
    """Probability-flow velocity f - g^2/2 * score."""
    return drift(x, t) - 0.5 * G**2 * score(x, t)


def sample_initial(n, rng):
    return rng.choice(CENTERS, size=n) + STD0 * rng.standard_normal(n)


def simulate_sde(x0, times, rng):
    """Euler-Maruyama."""
    xs = [np.asarray(x0, dtype=float)]
    for t, dt in zip(times[:-1], np.diff(times)):
        x = xs[-1]
        xs.append(x + drift(x, t) * dt + G * np.sqrt(dt) * rng.standard_normal(x.shape))
    return np.array(xs)


def simulate_ode(x0, times):
    """Heun integration of the probability-flow ODE."""
    xs = [np.asarray(x0, dtype=float)]
    for t, dt in zip(times[:-1], np.diff(times)):
        x = xs[-1]
        k1 = ode_velocity(x, t)
        k2 = ode_velocity(x + dt * k1, t + dt)
        xs.append(x + 0.5 * dt * (k1 + k2))
    return np.array(xs)
