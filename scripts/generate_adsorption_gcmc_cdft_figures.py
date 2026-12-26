"""Generate the figures of the adsorption post.

    python scripts/adsorption_tube.py DATA_DIR
    python scripts/adsorption_mof5.py DATA_DIR gcmc      # then dft, then movie
    blender -b --factory-startup -P scripts/render_adsorption.py -- DATA_DIR mof    # then tube
    python scripts/generate_adsorption_gcmc_cdft_figures.py DATA_DIR [name ...]

Colors: amber is the framework alone (no crowding), purple is Monte Carlo, teal is classical DFT.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

import adsorption_mof5 as mof
import adsorption_tube as tube
import blog_figure_style as bfs
from generate_fokker_planck_figures import WIDTH, animate, canvas, feathered, save

ROSE = "#D23F63"
X, L = tube.X, tube.L
DENSITY = LinearSegmentedColormap.from_list("density", ["#FFFFFF", "#D9CCFB", "#8E6BF0", "#4B2A9B", "#24104F"])


def figure(width, height):
    return plt.figure(figsize=(width, height), dpi=200, facecolor="white")


def frame(ax, xlabel="", ylabel="", title="", color=None):
    bfs.clean_axes(ax)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel(ylabel, labelpad=4)
    ax.set_title(title, color=color or bfs.TEXT, loc="left", pad=6)


def noyaxis(ax):
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)


def fill(folder):
    """The MOF-5 cell fills with methane while the isotherm is drawn."""
    d, g = np.load(folder / "movie.npz"), np.load(folder / "gcmc.npz")
    p, n = d["p"], d["n"]
    frames = []
    for f in range(len(p)):
        fig = figure(7.2, 3.7)
        ax = fig.add_axes([0.0, 0.0, 0.52, 1.0])
        ax.imshow(feathered(folder / f"mof_{f:03d}.png", 0.01), interpolation="lanczos")
        ax.axis("off")
        ax = fig.add_axes([0.63, 0.17, 0.35, 0.68])
        ax.plot(np.r_[0, g["p"]], np.r_[0, g["n"]], color=bfs.PURPLE, lw=1.2, alpha=0.35)
        ax.plot(p[:f + 1], n[:f + 1], color=bfs.AMBER, lw=1.1)
        ax.plot(p[f], n[f], "o", color=bfs.AMBER, ms=8, clip_on=False, zorder=5)
        ax.set(xlim=(0, 102), ylim=(0, 135), xticks=[0, 50, 100], yticks=[0, 50, 100])
        frame(ax, "pressure (bar)", "", "methane molecules in the cell")
        ax.text(98, 8, f"{p[f]:.0f} bar", ha="right", color=bfs.TEXT, fontsize=14)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ads_fill", frames, [900] + [110] * (len(p) - 2) + [2600], len(p) - 1)


def balance(_):
    """Arrivals fall and departures rise with the number of beads inside; pressure lifts the arrivals."""
    z_n = tube.partition(tube.wall(X))
    n = np.arange(8)
    fig = plt.figure(figsize=(WIDTH, 2.9))
    left, right = fig.add_axes([0.085, 0.18, 0.42, 0.68]), fig.add_axes([0.60, 0.18, 0.385, 0.68])
    left.plot(n[1:], n[1:], "o-", color=ROSE, lw=2, ms=5)
    left.text(4.6, 5.9, "departures", color=ROSE, ha="right", va="bottom")
    shades = ["#F3C47C", "#E0962A", "#9A5F10"]
    for bulk, c, name, at in zip((0.05, 0.3, 0.6), shades, ("low", "medium", "high"), (1.0, 2.05, 3.7)):
        z = tube.activity(bulk)
        arrive = z * (n + 1) * z_n[n + 1] / z_n[n]      # so that p(n+1)/p(n) = arrive(n)/(n+1)
        left.plot(n, arrive, "o-", color=c, lw=2, ms=5)
        p = tube.exact_counts(tube.wall(X), z)[:9]
        right.plot(np.arange(9), p, "o-", color=c, lw=2, ms=5)
        k = int(p.argmax())
        right.text(k, p[k] + 0.04, name, color=c, ha="center")
        print(name, "mean N", p @ np.arange(9), "arrivals", np.round(arrive, 2))
    left.text(4.0, 10.7, "arrivals", color=shades[2], ha="right")
    left.set(xlim=(-0.2, 7.3), ylim=(0, 12), xticks=[0, 2, 4, 6])
    frame(left, "beads inside", "rate", "in and out")
    left.set_yticks([])
    right.set(xlim=(-0.2, 8), ylim=(0, 0.75), xticks=[0, 2, 4, 6, 8])
    frame(right, "beads inside", "", "how often we see each number")
    noyaxis(right)
    save(fig, "ads_balance")


def alone(_):
    """The density without crowding, against the exact one, for a nearly empty and a crowded tube."""
    v = tube.wall(X)
    fig = plt.figure(figsize=(WIDTH, 2.6))
    for k, (bulk, title) in enumerate(((0.05, "low pressure"), (0.6, "high pressure"))):
        ax = fig.add_axes([0.05 + 0.50 * k, 0.19, 0.40, 0.66])
        z = tube.activity(bulk)
        ideal, exact = z * np.exp(-v), tube.solve(v, z)
        ax.fill_between(X, 0, exact, color=bfs.PURPLE, alpha=0.22, lw=0)
        ax.plot(X, exact, color=bfs.PURPLE, lw=2)
        ax.plot(X, ideal, color=bfs.AMBER, lw=2, ls=(0, (4, 2)))
        ax.set(xlim=(0, L), ylim=(0, (0.75, 7.6)[k]), xticks=[0, L], xticklabels=["wall", "wall"])
        frame(ax, "position in the tube", "", title)
        noyaxis(ax)
        a, b = tube.WEIGHT @ ideal, tube.WEIGHT @ exact
        ax.text(L / 2, (0.60, 3.7)[k], f"no crowding: {a:.1f} beads" if a < 10 else f"no crowding: {a:.0f} beads", color="#9A5F10", ha="center")
        ax.text(L / 2, (0.50, 2.7)[k], f"exact: {b:.1f} beads", color=bfs.PURPLE_STRONG, ha="center")
    save(fig, "ads_alone")


def moves(folder):
    """Monte Carlo moves in the tube, and the density they build up."""
    d = np.load(folder / "tube.npz")
    old, first = d["old"], int(d["start"])
    z = tube.activity(float(d["bulk"]))
    exact = tube.solve(tube.wall(X), z)
    edges = np.linspace(0, L, 49)
    mid, h = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
    span = L + 2.0
    frames, dur = [], []
    shown = (d["label"] != "time lapse").sum()
    for f, (label, m) in enumerate(zip(d["label"], d["step"])):
        fig = figure(7.2, 3.9)
        ax = fig.add_axes([0.02, 0.49, 0.96, 0.96 * 0.26 * 7.2 / 3.9])
        ax.imshow(feathered(folder / f"tube_{f:03d}.png", 0.002), interpolation="lanczos")
        ax.axis("off")
        color = bfs.MUTED if label == "time lapse" else bfs.TEAL if "accepted" in str(label) else ROSE
        fig.text(0.5, 0.985, str(label), ha="center", va="top", color=color, fontsize=13)
        # Same horizontal scale as the render, which shows [-1, L + 1].
        ax = fig.add_axes([0.02 + 0.96 * 1.0 / span, 0.12, 0.96 * L / span, 0.30])
        seen = old[first:m + 1]
        counts = np.histogram(seen[seen >= 0], edges)[0] / len(seen) / h
        ax.bar(mid, counts, h, color=bfs.PURPLE, alpha=0.5, lw=0)
        if f >= shown:
            ax.plot(X, exact, color=bfs.TEXT, lw=1.3, ls=(0, (4, 3)))
            ax.text(L / 2, 1.42, "dashed: exact density", ha="center", fontsize=11, color=bfs.TEXT)
        ax.set(xlim=(0, L), ylim=(0, 1.7), xticks=[0, L], xticklabels=["wall", "wall"])
        frame(ax, "", "", "average density so far")
        ax.set_title("average density so far", loc="left", pad=3)
        ax.text(L, 1.72, f"{m - first} moves", ha="right", va="bottom", color=bfs.MUTED)
        noyaxis(ax)
        frames.append(canvas(fig))
        plt.close(fig)
        dur.append((650 if f % 2 == 0 else 350) if f < shown else 110)
    dur[-1] = 2600
    animate("ads_moves", frames, dur, len(frames) - 1)


def relax(_):
    """Classical DFT: the density itself relaxes onto the Monte Carlo average."""
    v, z = tube.wall(X), tube.activity(0.5)
    seen = tube.solve(v, z, mix=0.1, record=True)
    log, states, _ = tube.gcmc(z, 6_000_000, 20, 3, L, tube.DEPTH, tube.RANGE)
    x = states[1000:]
    edges = np.linspace(0, L, 97)
    mid, h = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
    mc = np.histogram(x[x >= 0], edges)[0] / len(x) / h
    count = (x >= 0).sum(1).mean()
    uptake = [r @ tube.WEIGHT for r in seen]
    last = next(i for i in range(len(seen)) if np.abs(seen[i] - seen[-1]).max() < 0.01)
    print("relax: steps", last, "DFT", uptake[-1], "GCMC", count)
    local = tube.solve(v, z, "local")
    print("local functional uptake", local @ tube.WEIGHT, "peak", local.max(), "exact peak", seen[-1].max())
    pick = np.unique(np.r_[0:14, np.geomspace(14, last, 30).astype(int)])
    frames = []
    for i in pick:
        fig = figure(7.2, 3.0)
        ax = fig.add_axes([0.03, 0.17, 0.60, 0.68])
        ax.bar(mid, mc, h, color=bfs.PURPLE, alpha=0.32, lw=0)
        ax.plot(X, seen[i], color=bfs.TEAL, lw=2.3)
        ax.set(xlim=(0, L), ylim=(0, 4.6), xticks=[0, L], xticklabels=["wall", "wall"])
        frame(ax, "position in the tube", "", "density")
        noyaxis(ax)
        ax.text(L / 2, 4.1, "classical DFT, " + ("start" if i == 0 else f"step {i}"), color=bfs.TEAL, ha="center")
        ax.text(L / 2, 3.6, "Monte Carlo average", color=bfs.PURPLE, ha="center")
        ax = fig.add_axes([0.73, 0.17, 0.25, 0.68])
        ax.axhline(count, color=bfs.PURPLE, lw=2, alpha=0.5)
        ax.plot(np.arange(1, i + 2), np.minimum(uptake[:i + 1], 60), color=bfs.TEAL, lw=2.2)
        ax.plot(i + 1, uptake[i], "o", color=bfs.TEAL, ms=6, clip_on=False)
        ax.set(xscale="log", xlim=(1, last + 1), ylim=(3, 8), yticks=[4, 6, 8], xticks=[1, 10, 100], xticklabels=["1", "10", "100"])
        ax.minorticks_off()
        frame(ax, "step", "", "beads inside")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ads_relax", frames, [1300] + [160] * (len(frames) - 2) + [2600], len(frames) - 1)


def isotherm(folder):
    """MOF-5: three estimates of the isotherm, and how often an insertion succeeds."""
    g, d = np.load(folder / "gcmc.npz"), np.load(folder / "dft.npz")
    fig = plt.figure(figsize=(WIDTH, 3.0))
    ax = fig.add_axes([0.085, 0.17, 0.53, 0.70])
    zero = lambda a: np.r_[0, a]
    ax.plot(zero(d["p"]), zero(d["ideal"]), "-", color=bfs.AMBER, lw=2.2)
    ax.plot(zero(d["p"]), zero(d["n"]), "s-", color=bfs.TEAL, lw=2, ms=4.5)
    ax.plot(zero(g["p"]), zero(g["n"]), "o-", color=bfs.PURPLE, lw=2, ms=5)
    ax.text(47, 158, "no crowding", color="#9A5F10", ha="right")
    ax.text(101, 137, "classical DFT", color=bfs.TEAL, ha="right", va="bottom")
    ax.text(101, 97, "Monte Carlo", color=bfs.PURPLE, ha="right", va="top")
    ax.set(xlim=(0, 102), ylim=(0, 175), xticks=[0, 25, 50, 75, 100], yticks=[0, 50, 100, 150])
    frame(ax, "pressure (bar)", "", "methane molecules per cell")
    ax = fig.add_axes([0.73, 0.17, 0.255, 0.70])
    ax.plot(g["n"], 100 * g["acc"][:, 1], "o-", color=ROSE, lw=2, ms=5)
    ax.set(xlim=(0, 122), ylim=(0, 38), xticks=[0, 50, 100], yticks=[0, 10, 20, 30],
           yticklabels=[r"0\%", r"10\%", r"20\%", r"30\%"])
    frame(ax, "molecules per cell", "", "")
    fig.text(0.985, 0.915, "insertions accepted", ha="right", color=bfs.TEXT, fontsize=11.5)
    save(fig, "ads_isotherm")


def excess(folder):
    """Absolute uptake counts everything; excess subtracts the gas that would fit without attraction."""
    g = np.load(folder / "gcmc.npz")
    p = g["p"].astype(float)
    void = 0.812
    gas = np.array([mof.peng_robinson(q)[1] for q in p]) * void * mof.A**3
    fig = plt.figure(figsize=(WIDTH, 2.8))
    ax = fig.add_axes([0.10, 0.18, 0.62, 0.70])
    q = np.r_[0, p]
    total, gas = np.r_[0, g["n"]], np.r_[0, gas]
    ax.fill_between(q, total - gas, total, color=bfs.AMBER, alpha=0.25, lw=0)
    ax.plot(q, total, "o-", color=bfs.PURPLE, lw=2, ms=5)
    ax.plot(q, total - gas, "o-", color=ROSE, lw=2, ms=5)
    ax.set(xlim=(0, 100), ylim=(0, 125), xticks=[0, 25, 50, 75, 100], yticks=[0, 50, 100])
    frame(ax, "pressure (bar)", "", "methane molecules per cell")
    ax.text(102, total[-1], "absolute", color=bfs.PURPLE, va="center", clip_on=False)
    ax.text(102, (total - gas / 2)[-1], "gas that would be\nthere anyway", color="#9A5F10", va="center", clip_on=False, fontsize=10.5)
    ax.text(102, (total - gas)[-1] - 1, "excess", color=ROSE, va="center", clip_on=False)
    print("absolute", np.round(total, 1), "excess", np.round(total - gas, 1))
    save(fig, "ads_excess")


def slices(folder):
    """Density of methane in MOF-5, averaged through the cell, from the three methods."""
    g, d = np.load(folder / "gcmc.npz"), np.load(folder / "dft.npz")
    kinds, atoms = mof.framework()
    fig = plt.figure(figsize=(WIDTH, 4.15))
    names = (("no crowding", "#9A5F10"), ("classical DFT", bfs.TEAL), ("Monte Carlo", bfs.PURPLE))
    for row, pressure in enumerate((1, 65)):
        k = list(g["p"]).index(pressure)
        fields = [d["rho_ideal"][k], d["rho"][k], g["rho"][k]]
        maps = [f.mean(2) for f in fields]
        top = 0.8 * maps[2].max()
        for c, (m, (name, color)) in enumerate(zip(maps, names)):
            ax = fig.add_axes([0.085 + 0.31 * c, 0.485 - 0.475 * row, 0.29, 0.29 * WIDTH / 4.15])
            ax.imshow(m.T, origin="lower", extent=(0, mof.A, 0, mof.A), cmap=DENSITY, vmin=0, vmax=top, interpolation="bilinear")
            ax.set(xticks=[], yticks=[])
            for s in ax.spines.values():
                s.set_color(bfs.SPINE)
            if row == 0:
                ax.set_title(name, color=color, pad=5)
            if c == 0:
                ax.set_ylabel(f"{pressure} bar", labelpad=6)
            total = fields[c].sum() * (mof.A / mof.GRID) ** 3
            ax.text(0.5, 0.5, f"{total:.1f}" if total < 10 else f"{total:.0f}", transform=ax.transAxes, ha="center", va="center",
                    fontsize=12, bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2))
    a, b = g["rho"][list(g["p"]).index(1)].ravel(), d["rho"][0].ravel()
    print("correlation of the 1 bar densities", np.corrcoef(a, b)[0, 1])
    save(fig, "ads_slices")


def twins(_):
    """Two tubes with almost the same isotherm but very different densities."""
    from scipy.optimize import brentq
    strong = tube.wall(X, 4.0, 0.35)
    middle = lambda c: -c * np.exp(-((X - L / 2) / 2.4) ** 2)
    z = tube.activity(0.15)
    count = lambda v, z: tube.exact_counts(v, z) @ np.arange(10)
    goal = count(strong, z)
    weak = middle(brentq(lambda c: count(middle(c), z) - goal, -1, 5))
    fig = plt.figure(figsize=(WIDTH, 2.7))
    for k, (v, color, name) in enumerate(((strong, bfs.PURPLE, "tube 1"), (weak, bfs.TEAL, "tube 2"))):
        ax = fig.add_axes([0.03, 0.56 - 0.37 * k, 0.42, 0.29])
        rho = tube.solve(v, z)
        ax.fill_between(X, 0, rho, color=color, alpha=0.3, lw=0)
        ax.plot(X, rho, color=color, lw=2)
        ax.set(xlim=(0, L), ylim=(0, (2.6, 0.62)[k]), xticks=[0, L], xticklabels=["", ""] if k == 0 else ["wall", "wall"])
        frame(ax, "", "", "")
        noyaxis(ax)
        ax.text(L / 2, ax.get_ylim()[1] * 0.98, f"{name}: {goal:.1f} beads", ha="center", va="top", color=color)
        print(name, "integral", rho @ tube.WEIGHT, goal)
    fig.text(0.03, 0.905, "density (at the black dot)", fontsize=11.5, color=bfs.TEXT)
    ax = fig.add_axes([0.57, 0.19, 0.41, 0.66])
    bulks = np.linspace(0.002, 0.7, 80)
    p = tube.pressure(bulks)
    curves = [np.array([count(v, tube.activity(b)) for b in bulks]) for v in (strong, weak)]
    print("largest difference of the isotherms", np.abs(curves[0] - curves[1]).max())
    ax.plot(p, curves[0], color=bfs.PURPLE, lw=4, alpha=0.5)
    ax.plot(p, curves[1], color=bfs.TEAL, lw=2, ls=(0, (4, 2)))
    ax.plot(tube.pressure(0.15), goal, "o", color=bfs.TEXT, ms=7)
    ax.set(xlim=(0, 1.6), ylim=(0, 6.2), xticks=[], yticks=[0, 3, 6])
    frame(ax, "pressure", "", "beads inside")
    ax.text(1.6, 3.6, "tube 1", color=bfs.PURPLE, ha="right")
    ax.text(1.6, 2.9, "tube 2 (dashed)", color=bfs.TEAL, ha="right")
    save(fig, "ads_twins")


ALL = dict(fill=fill, balance=balance, alone=alone, moves=moves, relax=relax, isotherm=isotherm, excess=excess,
           slices=slices, twins=twins)

if __name__ == "__main__":
    data, names = Path(sys.argv[1]), sys.argv[2:] or list(ALL)
    with ProcessPoolExecutor(3) as pool:
        for job in [pool.submit(ALL[n], data) for n in names]:
            job.result()
