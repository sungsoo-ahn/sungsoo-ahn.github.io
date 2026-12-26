"""Generate the figures of the ensembles post.

    python scripts/ensemble_model.py DATA_DIR
    blender -b --factory-startup -P scripts/render_ensembles.py -- DATA_DIR KIND     # for each KIND
    python scripts/generate_ensemble_figures.py DATA_DIR [name ...]

Colors: purple to amber is slow to fast (low to high energy), teal marks the macroscopic reading.
"""

from concurrent.futures import ProcessPoolExecutor
from math import comb
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np

import blog_figure_style as bfs
import ensemble_model as model
from generate_fokker_planck_figures import WIDTH, animate, bare, canvas, feathered, save


def picture(fig, box, path):
    ax = fig.add_axes(box)
    ax.imshow(feathered(path, 0.03), interpolation="lanczos")
    ax.axis("off")
    return ax


def pressure(folder):
    """Kicks on the wall, and their running average."""
    d = np.load(folder / "kicks.npz")
    when, kick = d["hits"].T
    t, end = d["times"], d["times"][-1]
    area = model.SIDE**2
    fine = np.linspace(0, end, 800)
    total = np.array([kick[when <= s].sum() for s in fine])
    frames = []
    for f in range(len(t)):
        fig = plt.figure(figsize=(7.2, 3.35), dpi=200, facecolor="white")
        picture(fig, [0.0, 0.03, 0.50, 0.94], folder / f"kicks_{f:03d}.png")
        seen = when <= t[f]
        top, low = fig.add_axes([0.60, 0.60, 0.385, 0.28]), fig.add_axes([0.60, 0.17, 0.385, 0.28])
        top.vlines(when[seen], 0, kick[seen], color=bfs.PURPLE, lw=1.3)
        recent = seen & (when > t[f] - 0.12)
        top.vlines(when[recent], 0, kick[recent], color=bfs.AMBER, lw=2.6)
        top.set(ylim=(0, 6), title="micro: each kick on the wall")
        top.title.set_color(bfs.PURPLE)
        low.axhline(d["pressure"], color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)))
        go = (fine > 0.25) & (fine <= t[f])
        low.plot(fine[go], total[go] / fine[go] / area, color=bfs.TEAL, lw=2.4)
        low.text(end, d["pressure"] + 0.12, r"$Nk_BT/V$", ha="right", va="bottom", fontsize=12)
        low.set(ylim=(0, 1.75), title="macro: average push per area")
        low.title.set_color(bfs.TEAL)
        low.set_xlabel("time", labelpad=1)
        for ax in (top, low):
            ax.set(xlim=(0, end), xticks=[], yticks=[])
            bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    print("pressure from kicks", total[-1] / end / area, "exact", d["pressure"])
    animate("ens_pressure", frames, [700] + [70] * (len(t) - 2) + [2200], len(t) - 1)


def columns(folder):
    """Random energy swaps turn equal shares into the Boltzmann distribution."""
    e = np.load(folder / "quanta.npz")["energy"]
    n, total = e.shape[1], int(e[0].sum())
    levels = np.arange(17)
    # Count the arrangements of the other columns: the exact law of one column.
    exact = np.array([comb(total - k + n - 2, n - 2) / comb(total + n - 1, n - 1) for k in levels])
    beta = np.log(1 + n / total)
    print("columns: exact ratios", (exact[1:5] / exact[:4]).round(4), "exp(-beta)", round(np.exp(-beta), 4))
    late = np.stack(e[-3:])
    print("last frames:", [(late == k).mean().round(3) for k in range(5)], "exact", exact[:5].round(3))
    frames = []
    for f in range(len(e)):
        fig = plt.figure(figsize=(7.2, 3.3), dpi=200, facecolor="white")
        picture(fig, [0.0, 0.02, 0.56, 0.96], folder / f"quanta_{f:03d}.png")
        ax = fig.add_axes([0.61, 0.19, 0.375, 0.66])
        share = np.bincount(e[f], minlength=17)[:17] / n
        ax.bar(levels, share, width=0.8, color=[plt.matplotlib.colors.to_rgba(c) for c in
               plt.matplotlib.colors.LinearSegmentedColormap.from_list("h", [bfs.PURPLE, "#F0A020"])(np.clip(levels / 14, 0, 1))])
        ax.plot(levels, exact, color=bfs.TEXT, lw=1.8, ls=(0, (4, 3)))
        ax.text(5.6, 0.125, r"$\propto e^{-\beta E}$", fontsize=14, color=bfs.TEXT)
        ax.set(xlim=(-0.6, 16.6), ylim=(0, 0.27), xticks=[0, 4, 8, 12, 16], yticks=[],
               xlabel="energy of a column", title="share of columns")
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_energy_swaps", frames, [1200] + [90] * (len(e) - 2) + [2200], len(e) - 1)


def four(folder):
    """The four ensembles with the quantity that each one lets fluctuate."""
    cells = (("nve", "NVE: sealed", "energy", r"$E$", (50, 96)), ("nvt", "NVT: warm floor", "energy", r"$E$", (50, 96)),
             ("npt", "NPT: plus a movable lid", "volume", r"$V$", (135, 200)),
             ("muvt", r"$\mu$VT: plus open sides", "count", r"$N$", (32, 52)))
    data = {k: np.load(folder / f"{k}.npz") for k, *_ in cells}
    count = len(data["nve"]["pos"])
    frames = []
    for f in range(count):
        fig = plt.figure(figsize=(7.2, 7.5), dpi=170, facecolor="white")
        for i, (kind, title, key, symbol, lim) in enumerate(cells):
            x0, y0 = 0.5 * (i % 2), 0.5 * (1 - i // 2)
            fig.text(x0 + 0.25, y0 + 0.487, title, ha="center", va="top", fontsize=14, color=bfs.TEXT)
            picture(fig, [x0 + 0.03, y0 + 0.105, 0.44, 0.35], folder / f"{kind}_{f:03d}.png")
            ax = fig.add_axes([x0 + 0.075, y0 + 0.025, 0.385, 0.078])
            y = data[kind][key]
            ax.axhline(y.mean(), color=bfs.SPINE, lw=1, ls=(0, (4, 3)))
            ax.step(range(f + 1), y[:f + 1], color=bfs.TEAL, lw=2, where="mid") if key == "count" else \
                ax.plot(range(f + 1), y[:f + 1], color=bfs.TEAL, lw=2)
            ax.plot(f, y[f], "o", color=bfs.TEAL, ms=5.5, clip_on=False)
            ax.set(xlim=(0, count - 1), ylim=lim, xticks=[], yticks=[])
            ax.set_ylabel(symbol, rotation=0, ha="right", va="center", fontsize=14, color=bfs.TEAL)
            bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_four_boxes", frames, [700] + [90] * (count - 2) + [900], 30)


def oscillators(dt=0.01, end=700.0):
    """One particle in U = x^2/2 (m = k_B T = 1) under three rules; positions and velocities."""
    rng = np.random.default_rng(0)
    steps = int(end / dt)
    start = np.array([1.3, 0.0])
    circle = start[0] * np.stack([np.cos(np.arange(steps) * dt), -np.sin(np.arange(steps) * dt)], 1)

    def hoover(s):
        x, v, xi = s
        return np.array([v, -x - xi * v, v * v - 1.0])          # Q = 1
    s, nose = np.array([*start, 0.0]), np.empty((steps, 2))
    for k in range(steps):
        nose[k] = s[:2]
        a = hoover(s); b = hoover(s + dt / 2 * a); c = hoover(s + dt / 2 * b); d = hoover(s + dt * c)
        s = s + dt / 6 * (a + 2 * b + 2 * c + d)
    x, v = start
    lang, keep = np.empty((steps, 2)), np.exp(-0.5 * dt)
    noise = np.sqrt(1 - keep**2) * rng.standard_normal(steps)
    for k in range(steps):
        lang[k] = x, v
        v -= dt / 2 * x; x += dt / 2 * v; v = keep * v + noise[k]; x += dt / 2 * v; v -= dt / 2 * x
    return dict(nve=circle, nose=nose, langevin=lang), dt


def thermostats(folder):
    runs, dt = oscillators()
    names = (("nve", "NVE: one ring", bfs.PURPLE), ("nose", r"Nos\'e--Hoover: a band", bfs.ROSE),
             ("langevin", "Langevin: everywhere", bfs.TEAL))
    for k, r in runs.items():
        radius = np.hypot(*r[len(r) // 20:].T)
        print(k, "<x^2>, <v^2> =", (r**2).mean(0).round(3), "radius range", radius.min().round(2), radius.max().round(2))
    g = np.linspace(-3.4, 3.4, 200)
    X, V = np.meshgrid(g, g)
    P = np.exp(-(X**2 + V**2) / 2)
    count, steps = 61, len(runs["nve"])
    marks = (5 + (steps - 6) * np.linspace(0, 1, count) ** 2.6).astype(int)
    every, tail = int(0.35 / dt), int(1.6 / dt)
    frames = []
    for m in marks:
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.95), dpi=200, facecolor="white")
        fig.subplots_adjust(0.045, 0.12, 0.995, 0.88, wspace=0.06)
        for i, (ax, (key, title, color)) in enumerate(zip(axes, names)):
            r = runs[key]
            ax.contourf(X, V, P, levels=[0.011, 0.135, 0.41, 0.8, 1.0],
                        colors=["#F6F2FE", "#EBE2FD", "#DCCDFB", "#CBB6F8"])
            ax.plot(*r[:m + 1:every].T, "o", ms=1.9, color=color, alpha=0.6, mew=0)
            ax.plot(*r[max(0, m - tail):m + 1].T, color=color, lw=1.5)
            ax.plot(*r[m], "o", ms=6.5, color=color, mec="white", mew=1)
            ax.set(xlim=(-3.4, 3.4), ylim=(-3.4, 3.4), xticks=[], yticks=[], aspect="equal")
            ax.set_title(title, color=color, fontsize=12.5)
            ax.set_xlabel("position", labelpad=3)
            for sp in ax.spines.values():
                sp.set(visible=True, color=bfs.SPINE, linewidth=0.8)
        axes[0].set_ylabel("velocity", labelpad=3)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_thermostats", frames, [600] + [80] * (count - 2) + [2400], count - 1)


TEMPS, SEEDS = (0.7, 0.85, 1.0, 1.15, 1.3), 6


def _energy(job):
    temp, seed = job
    return model.run("nvt", seed=100 + seed, temp=temp, frame_time=0.4, frames=1000, warm=20)["energy"]


def fluctuations(folder):
    """(a) relative spread shrinks as 1/sqrt(N); (b) heat capacity from slope and from jitter."""
    cache = folder / "cv.npz"
    if not cache.exists():
        with ProcessPoolExecutor(6) as pool:
            runs = list(pool.map(_energy, [(t, s) for t in TEMPS for s in range(SEEDS)]))
        np.savez(cache, T=TEMPS, E=np.array(runs).reshape(len(TEMPS), SEEDS, -1))
    d = np.load(cache)
    T, E = d["T"], d["E"]
    mean, sem = E.mean((1, 2)), E.mean(2).std(1, ddof=1) / SEEDS**0.5
    fit = np.polyfit(T, mean, 2)
    c = E.var(2, ddof=1) / T[:, None] ** 2
    jitter, err = c.mean(1), c.std(1, ddof=1) / SEEDS**0.5
    print("slope", np.polyval(np.polyder(fit), T).round(1), "jitter", jitter.round(1), "+-", err.round(1), "sem E", sem.round(2))
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    ax, x = axes[0], np.linspace(0.3, 1.7, 1200)
    for n, color in ((10, "#C9B8F7"), (100, "#9B7BF0"), (1000, bfs.PURPLE_STRONG)):
        a = 1.5 * n                                            # kinetic energy is Gamma(3N/2)
        logp = (a - 1) * np.log(x) - a * x
        p = np.exp(logp - logp.max())
        ax.plot(x, p, color=color, lw=2)
        ax.fill_between(x, p, color=color, alpha=0.12, lw=0)
        ax.text({10: 1.40, 100: 1.22, 1000: 1.10}[n], {10: 0.45, 100: 0.76, 1000: 1.0}[n], f"$N={n}$", color=color if n > 10 else "#A48BE8")
    bare(ax)
    ax.set(ylim=(0, 1.12), xticks=[0.5, 1, 1.5], xlabel=r"$E/\langle E\rangle$")
    ax.set_title("(a) More atoms, sharper energy", loc="left")
    ax = axes[1]
    grid = np.linspace(T[0] - 0.05, T[-1] + 0.05, 100)
    ax.plot(grid, np.polyval(np.polyder(fit), grid), color=bfs.AMBER, lw=2.4)
    ax.errorbar(T, jitter, err, fmt="o", color=bfs.TEAL, ms=6, lw=1.6, capsize=3)
    ax.set(ylim=(0, 105), yticks=[0, 50, 100], xticks=[0.7, 1.0, 1.3], xlabel=r"temperature $k_BT$")
    ax.text(0.68, 34, "macro: warm the box", color=bfs.AMBER, fontsize=11.5)
    ax.text(0.68, 18, "micro: watch the jitter", color=bfs.TEAL, fontsize=11.5)
    bfs.clean_axes(ax)
    ax.set_title(r"(b) Heat capacity, $C_V/k_B$", loc="left")
    save(fig, "ens_fluctuations")


FIGURES = dict(pressure=pressure, columns=columns, four=four, thermostats=thermostats, fluctuations=fluctuations)

if __name__ == "__main__":
    data = Path(sys.argv[1])
    for key in sys.argv[2:] or FIGURES:
        FIGURES[key](data)
