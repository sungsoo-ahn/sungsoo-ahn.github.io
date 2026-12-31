"""Generate the figures of the quantum chemistry post.

    python scripts/quantum_chemistry_model.py DATA_DIR        # needs PySCF, see there
    blender -b --factory-startup -P scripts/render_quantum_chemistry.py -- DATA_DIR KIND
        # KIND: mixing, sum_in, sum_out, bounce, clamped, shots, apply_in, apply_out, levels, state_box_0, state_box_1, state_h2_0, state_h2_1, bond, atom, box, pair_hf, pair_same, pair_exact, scf, sphere; set CPU=1 if the GPU is busy
    python scripts/generate_quantum_chemistry_figures.py DATA_DIR [name ...]

Colors: protons are dark and electrons rose; purple is the lowest state, the exact result, or a density, amber Hartree-Fock,
and teal the second state or DFT.
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Arc, Wedge

import blog_figure_style as bfs
import two_site_model as sites
from generate_fokker_planck_figures import animate, arrow, canvas, feathered, save

ROSE, DARK, BOHR, KCAL = "#D23F63", "#2A1745", 0.529177, 627.5095
HALO = [patheffects.withStroke(linewidth=4, foreground="white")]


def figure(width=7.2, height=3.3):
    return plt.figure(figsize=(width, height), dpi=200, facecolor="white")


def picture(fig, box, path, crop=None):
    ax = fig.add_axes(box)
    image = feathered(path, 0.02)
    image[(image[..., :3].max(-1) < 0.05) & (image[..., 3] < 0.97), 3] = 0     # drop the soft floor shadow
    # Put the render on white before resampling; otherwise the black behind clear pixels leaks into the edges.
    image = image[..., :3] * image[..., 3:] + 1 - image[..., 3:]
    if crop:
        h, w = image.shape[:2]
        image = image[int(crop[0] * h):int(crop[1] * h), int(crop[2] * w):int(crop[3] * w)]
    ax.imshow(image, interpolation="lanczos")
    ax.axis("off")
    return ax


def frame(ax, xlabel="", ylabel="", title="", color=None):
    bfs.clean_axes(ax)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel(ylabel, labelpad=3)
    ax.set_title(title, color=color or bfs.TEXT, loc="left", pad=6)


def spots(folder, kind, ax, f, crop=(0, 1, 0, 1)):
    """Where the marked points of a render are, in the pixel coordinates of its picture."""
    marks = json.loads((folder / f"{kind}_anchors.json").read_text())
    h, w = ax.images[0].get_array().shape[:2]
    H, W = h / (crop[1] - crop[0]), w / (crop[3] - crop[2])
    return {k.rsplit("_", 1)[0]: ((u - crop[2]) * W, (1 - v - crop[0]) * H)
            for k, (u, v) in marks.items() if k.endswith(f"_{f}")}


def atoms(ax, at, lift=0, size=12):
    for side in ("left", "right"):
        ax.text(at[side][0], at[side][1] - lift, "H", ha="center", va="bottom", fontsize=size, color=bfs.TEXT, clip_on=False)


def relative(d, name):
    return (d[name] - 2 * d[f"atom_{name}"]) * KCAL


def bond(folder):
    """Two hydrogen atoms approach, bond, and get squeezed; the energy curve is traced alongside."""
    d, c = np.load(folder / "bond.npz"), np.load(folder / "curves.npz")
    fine = np.linspace(0.9, 6, 400)
    from scipy.interpolate import CubicSpline
    E = CubicSpline(c["R"], relative(c, "fci"))
    R = d["R"]
    squeeze = int(R.argmin())
    frames = []
    for f, r in enumerate(R):
        fig = figure()
        crop = (0.1, 0.9, 0.06, 0.94)
        ax = picture(fig, [0.0, 0.08, 0.56, 0.86], folder / f"bond_{f:03d}.png", crop)
        at = spots(folder, "bond", ax, f, crop)
        low = ax.images[0].get_array().shape[0] * 0.98
        (a, _), (b, _) = at["left"], at["right"]
        ax.annotate("", (a, low), (b, low), arrowprops=dict(arrowstyle="<->", color=DARK, lw=1.4, shrinkA=0, shrinkB=0),
                    annotation_clip=False)
        ax.text((a + b) / 2, low + 14, "$R$", ha="center", va="top", fontsize=13, color=DARK)
        ax.text(a - 14, low, "H", ha="right", va="center", fontsize=13, color=bfs.TEXT)
        ax.text(b + 14, low, "H", ha="left", va="center", fontsize=13, color=bfs.TEXT)
        fig.text(0.02, 0.905, r"2 protons, cloud of 2 electrons", color=bfs.TEXT, fontsize=11.5)
        ax = fig.add_axes([0.67, 0.19, 0.31, 0.66])
        ax.axhline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        seen = fine >= R[:f + 1].min()
        ax.plot(fine * BOHR, E(fine), color=bfs.PURPLE, lw=2, alpha=0.18)
        ax.plot(fine[seen] * BOHR, E(fine[seen]), color=bfs.PURPLE, lw=2.4)
        ax.plot(r * BOHR, E(r), "o", color=DARK, ms=8, zorder=5, clip_on=False)
        ax.text(3.15, 5, "two separate atoms", color=bfs.MUTED, ha="right", va="bottom", fontsize=10.5)
        ax.set(xlim=(0.4, 3.2), ylim=(-122, 45), xticks=[0.74, 2, 3], xticklabels=["0.74", "2", "3"], yticks=[-109, 0])
        frame(ax, r"distance $R$ (\AA)", "", "energy (kcal/mol)")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("qc_bond", frames, [900] + [85] * (squeeze - 1) + [600] + [85] * (len(R) - squeeze - 2) + [2400], len(R) - 1, quality=88)


def shots(folder):
    """Repeated measurements of both electrons of H2, and how far apart they are."""
    from scipy.ndimage import gaussian_filter1d       # only removes the jitter between neighboring bins
    d = np.load(folder / "shots.npz")
    counts, x = sites.shot_counts(), d["x"] * BOHR
    gap = np.linalg.norm(x[:, 0] - x[:, 1], axis=1)
    cross = np.linalg.norm(x[0, 0] - x[2, 0])          # the same two measurements as in the render
    bins = np.arange(0, 3.41, 0.2)
    frames, times = [], []
    last = len(counts) - 1
    for f, n in enumerate(counts):
        long_run, mixed = f >= last - 1, f == last
        now = 0 if long_run else n - 1
        fig = figure(7.2, 3.6)
        crop = (0.03, 0.97, 0.06, 0.94)
        ax = picture(fig, [0.0, 0.02, 0.50, 0.86], folder / f"shots_{f:03d}.png", crop)
        at = spots(folder, "shots", ax, f, crop)
        if f < 4:
            for side, ha, dx in (("left", "right", -20), ("right", "left", 20)):
                ax.text(at[side][0] + dx, at[side][1], "H", ha=ha, va="center", fontsize=12, color=DARK, path_effects=HALO)
        if f < 4 or long_run:
            lower = max(at["one"], at["two"], key=lambda p: p[1])
            ax.text(lower[0] + 20, lower[1] + 14, rf"{gap[now]:.2f} \AA", ha="left", va="top", fontsize=12, color=ROSE, path_effects=HALO)
        if mixed:
            ax.text(at["other"][0] - 18, at["other"][1] + 12, rf"{cross:.2f} \AA", ha="right", va="top", fontsize=12, color=bfs.MUTED,
                    path_effects=HALO)
        fig.text(0.02, 0.925, "1 measurement, 2 beads" if n == 1 else f"{n} measurements, {2 * n} beads", fontsize=12, color=bfs.TEXT)
        ax = fig.add_axes([0.575, 0.17, 0.405, 0.60])
        ax.hist(gap[:n], bins, weights=np.full(n, 100 / n), color=ROSE, alpha=0.28, lw=0)
        if f < 4 or long_run:
            ax.plot(gap[now], 0, "o", color=ROSE, ms=8, zorder=6, clip_on=False)
        if long_run:
            ax.plot(d["r"], 20 * gaussian_filter1d(d["same"], 1.2), color=ROSE, lw=2.4)
            fig.text(0.60, 0.925, "same measurement: mean 1.15 \\AA", fontsize=11.5, color=ROSE)
        if mixed:
            ax.plot(d["r"], 20 * gaussian_filter1d(d["other"], 1.2), color=bfs.MUTED, lw=2.2, ls=(0, (4, 2)))
            ax.plot(cross, 0, "o", color=bfs.MUTED, ms=8, zorder=6, clip_on=False)
            fig.text(0.60, 0.865, "two measurements: mean 1.08 \\AA", fontsize=11.5, color=bfs.MUTED)
        ax.set(xlim=(0, 3.2), ylim=(0, 100 if n == 1 else 52 if n < 4 else 36 if n < 12 else 22), xticks=[0, 1, 2, 3], yticks=[])
        frame(ax, r"distance between the two electrons (\AA)", "share of pairs")
        frames.append(canvas(fig))
        times.append(1500 if f == 0 else 1100 if f < 4 else 1800 if f == last - 1 else 5000 if mixed else 110)
        plt.close(fig)
    animate("qc_shots", frames, times, last, quality=88)


def applied(folder):
    """The Hamiltonian acting on a guess and on the ground state of one hydrogen atom."""
    mix = sites.guesses()
    r = np.linspace(0.02, 2.6, 500)
    frames, times = [], []
    for f, u in enumerate(mix):
        done = f == len(mix) - 1
        wave = r"guess $\psi=e^{-r^2}$" if f == 0 else r"solution $\psi=e^{-r}$" if done else r"wave $\psi$"
        fig = figure(7.2, 4.4)
        for x, text, color in ((0.12, r"$\hat{H}\psi$", bfs.PURPLE), (0.205, "$=$", bfs.TEXT), (0.35, r"$-\frac{1}{2}\nabla^2\psi$", bfs.AMBER),
                               (0.505, "$+$", bfs.TEXT), (0.66, r"$\left(-\frac{1}{r}\right)\psi$", bfs.BLUE),
                               (0.81, "$=$" if done else r"$\overset{?}{=}$", bfs.TEXT), (0.895, r"$E\,\psi$", bfs.PURPLE)):
            fig.text(x, 0.94, text, fontsize=16, color=color, ha="center", va="center")
        fig.text(0.35, 0.873, "kinetic: energy of motion", fontsize=11, color=bfs.AMBER, ha="center", va="center")
        fig.text(0.66, 0.873, "attraction: pull of the proton", fontsize=11, color=bfs.BLUE, ha="center", va="center")
        for name, bottom, label in (("apply_in", 0.455, wave), ("apply_out", 0.03, r"result $\hat{H}\psi$")):
            ax = picture(fig, [0.0, bottom, 0.49, 0.44], folder / f"{name}_{f:03d}.png")
            fig.text(0.015, bottom + 0.355, label, fontsize=12.5, color=bfs.PURPLE)
            at = spots(folder, name, ax, f)
            for key in ("half", "one"):
                ax.plot(*at[key], "o", color=bfs.PURPLE, ms=6, mec="white", mew=1, zorder=6)
        fig.text(0.258, 0.455, r"$\hat{H}$", fontsize=14, color=bfs.TEXT, ha="left", va="center")
        fig.add_artist(plt.matplotlib.patches.FancyArrowPatch((0.245, 0.495), (0.245, 0.415), transform=fig.transFigure, color=bfs.TEXT,
                                                             arrowstyle="-|>", mutation_scale=13, lw=1.5))
        ax = fig.add_axes([0.575, 0.135, 0.405, 0.615])
        _, kinetic, attraction = sites.applied(r, u)
        ax.axhline(0, color=bfs.SPINE, lw=0.8, zorder=0)
        for y, color, lw in ((kinetic, bfs.AMBER, 2), (attraction, bfs.BLUE, 2), (kinetic + attraction, bfs.PURPLE, 3)):
            ax.plot(r, y, color=color, lw=lw)
        for at_r in (0.5, 1.0):
            _, a, b = sites.applied(at_r, u)
            ax.plot([at_r, at_r], [-3.4, 3.4], color=bfs.SPINE, lw=0.8, ls=(0, (2, 2)), zorder=0)
            for y, color in ((a, bfs.AMBER), (b, bfs.BLUE), (a + b, bfs.PURPLE)):
                ax.plot(at_r, y, "o", color=color, ms=6 if color != bfs.PURPLE else 8, mec="white", mew=0.8, zorder=6)
            if not done:
                ax.text(at_r - 0.07, a + b + (0.1 if at_r < 1 else -0.1), f"${a + b:.1f}$".replace("-0.0", "0.0"), color=bfs.PURPLE,
                        fontsize=11, ha="right", va="bottom" if at_r < 1 else "top")
        ax.text(2.55, 3.25, "kinetic", color=bfs.AMBER, ha="right", va="top")
        ax.text(2.55, 2.65, "attraction", color=bfs.BLUE, ha="right", va="top")
        ax.text(2.55, 2.05, "sum", color=bfs.PURPLE, ha="right", va="top")
        if done:
            ax.text(2.55, -0.72, r"$E=-\frac{1}{2}$ everywhere", color=bfs.PURPLE, ha="right", va="top")
        ax.set(xlim=(0, 2.6), ylim=(-3.4, 3.4), xticks=[0, 0.5, 1, 2], xticklabels=["0", r"$\frac{1}{2}$", "1", "2"], yticks=[-2, 0, 2])
        frame(ax, "distance $r$ from the proton", "", r"energy: each term divided by $\psi$")
        frames.append(canvas(fig))
        times.append(2600 if f == 0 else 4500 if done else 110)
        plt.close(fig)
    animate("qc_apply", frames, times, len(mix) - 1, quality=90)


def clamped(folder):
    """The Born-Oppenheimer approximation: solve for the electrons at fixed protons, then move the protons on the resulting curve."""
    from scipy.interpolate import CubicSpline
    d, c = np.load(folder / "clamped.npz"), np.load(folder / "curves.npz")
    E = CubicSpline(c["R"], relative(c, "fci"))
    held, n, R = int(d["held"]), len(d["R"]), d["R"]
    fine = np.linspace(0.86, 3.6, 300)
    # Steps: (render, distances solved so far, time). The way back reuses the renders of the way in.
    steps = []
    for k in range(held):
        steps += [(n + k, k, None, 700 if k < 2 else 350), (k, k + 1, None, 1100 if k < 2 else 550)]
    steps[-1] = (*steps[-1][:3], 1500)
    back = list(range(held, n)) + list(range(n - 2, held, -1))
    for turn in range(2):
        steps += [(f, held, i * (d["time"][1] - d["time"][0]), 90) for i, f in enumerate(back)]
    steps[2 * held] = (*steps[2 * held][:3], 900)
    frames = []
    for f, solved, now, _ in steps:
        fig = figure(7.2, 3.15)
        moving = now is not None
        r = R[f if f < n else f - n]
        fig.text(0.02, 0.925, "Step 2: let the protons move on this curve" if moving else "Step 1: hold the protons, solve for the electrons",
                 fontsize=13, color=bfs.TEXT, va="center")
        crop = (0.04, 0.96, 0.02, 0.98)
        ax = picture(fig, [0.0, 0.10, 0.50, 0.757], folder / f"clamped_{f:03d}.png", crop)
        at = spots(folder, "clamped", ax, f, crop)
        low = ax.images[0].get_array().shape[0] * 0.97
        (a, _), (b, _) = at["left"], at["right"]
        ax.annotate("", (a, low), (b, low), arrowprops=dict(arrowstyle="<->" if moving else "|-|,widthA=0.35,widthB=0.35", color=DARK, lw=1.4,
                                                           shrinkA=0, shrinkB=0), annotation_clip=False)
        ax.text(a - 14, low, "H", ha="right", va="center", fontsize=12.5, color=bfs.TEXT)
        ax.text(b + 14, low, "H", ha="left", va="center", fontsize=12.5, color=bfs.TEXT)
        ax.text((a + b) / 2, low + 16, rf"$R={r * BOHR:.2f}$ \AA", ha="center", va="top", fontsize=12, color=DARK)
        ax = fig.add_axes([0.61, 0.186, 0.37, 0.571])
        ax.axhline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        if solved == held:
            ax.plot(fine * BOHR, E(fine), color=bfs.PURPLE, lw=2.4, alpha=1 if moving else 0.45)
        ax.plot(R[:solved] * BOHR, E(R[:solved]), "o", color=bfs.PURPLE, ms=5.5 if moving else 7, alpha=0.45 if moving else 1, mec="white", mew=0.8,
                zorder=4)
        if moving:
            ax.plot(r * BOHR, E(r), "o", color=DARK, ms=9, zorder=6)
        else:
            ax.plot([r * BOHR] * 2, [-122, E(r) if solved and R[solved - 1] == r else 12], color=DARK, lw=1.1, ls=(0, (2, 2)), zorder=1)
        ax.set(xlim=(0.4, 1.9), ylim=(-122, 12), xticks=[0.5, 1, 1.5], yticks=[-109, 0])
        frame(ax, r"distance $R$ between the protons (\AA)", "", "energy (kcal/mol)")
        frames.append(canvas(fig))
        plt.close(fig)
    times = [s[3] for s in steps]
    animate("qc_clamped", frames, times, 2 * held + 6, quality=94)


def shared(folder):
    """One electron shared by two protons: the waves add before they are squared."""
    c, x = sites.shares(), np.linspace(-3.1, 3.1, 621)
    views, cache = len(c), {}
    order = list(range(views)) + list(range(views - 2, 0, -1))
    frames, times = [], []
    for f in order:
        if f not in cache:
            fig = figure(7.2, 4.4)
            sign = "+" if c[f] >= 0 else "-"
            for u, text, color in ((0.10, r"$\psi$", bfs.PURPLE), (0.165, r"$\propto$", bfs.TEXT), (0.30, r"$\phi_{\mathrm{left}}$", bfs.TEXT),
                                   (0.43, f"${sign}$", bfs.TEXT), (0.52, f"${abs(c[f]):.2f}$", bfs.TEXT), (0.605, r"$\phi_{\mathrm{right}}$", bfs.TEXT)):
                fig.text(u, 0.94, text, fontsize=16, color=color, ha="center", va="center")
            fig.text(0.30, 0.876, "wave at the left proton", fontsize=11, color=bfs.MUTED, ha="center", va="center")
            fig.text(0.60, 0.876, "wave at the right proton", fontsize=11, color=bfs.MUTED, ha="center", va="center")
            if f in (0, views - 1):
                fig.text(0.98, 0.94, "same sign" if f == 0 else "opposite signs", fontsize=13, color=bfs.PURPLE, ha="right", va="center")
            for name, bottom, label in (("sum_in", 0.415, r"wave $\psi$"), ("sum_out", 0.015, r"density $|\psi|^2$")):
                ax = picture(fig, [0.0, bottom, 0.50, 0.44], folder / f"{name}_{f:03d}.png")
                fig.text(0.015, bottom + 0.36, label, fontsize=12.5, color=bfs.PURPLE)
                at = spots(folder, name, ax, f)
                ax.set_zorder(2 if name == "sum_in" else 1)        # the two pictures overlap in empty space
                ax.plot(*at["middle"], "o", color=bfs.PURPLE, ms=7, mec="white", mew=1, zorder=6)
            fig.text(0.045, 0.462, "square", fontsize=12, color=bfs.TEXT, ha="left", va="center")
            fig.add_artist(plt.matplotlib.patches.FancyArrowPatch((0.03, 0.505), (0.03, 0.42), transform=fig.transFigure, color=bfs.TEXT, zorder=5,
                                                                 arrowstyle="-|>", mutation_scale=13, lw=1.5))
            wave, mix = sites.combined(x, 0 * x, c[f])
            ax = fig.add_axes([0.575, 0.135, 0.405, 0.60])
            ax.plot(x * BOHR, mix, color=bfs.MUTED, lw=2, ls=(0, (4, 2)))
            ax.fill_between(x * BOHR, wave ** 2, color=bfs.PURPLE, alpha=0.12, lw=0)
            ax.plot(x * BOHR, wave ** 2, color=bfs.PURPLE, lw=2.8)
            mid = len(x) // 2
            ax.plot([0, 0], [0, 0.38], color=bfs.SPINE, lw=0.9, ls=(0, (2, 2)), zorder=0)
            ax.plot(0, mix[mid], "o", color=bfs.MUTED, ms=6.5, mec="white", mew=0.8, zorder=6)
            ax.plot(0, wave[mid] ** 2, "o", color=bfs.PURPLE, ms=8, mec="white", mew=0.8, zorder=7, clip_on=False)
            ax.text(0, 0.385, rf"middle: {wave[mid] ** 2 / mix[mid]:.2f} $\times$ gray", color=bfs.PURPLE, fontsize=11.5, ha="center", va="bottom",
                    path_effects=HALO, zorder=8)
            ax.text(-1.55, 0.51, "waves added, then squared", color=bfs.PURPLE, fontsize=11.5, va="top")
            ax.text(-1.55, 0.47, "probabilities added", color=bfs.MUTED, fontsize=11.5, va="top")
            ax.set(xlim=(-1.6, 1.6), ylim=(0, 0.52), xticks=[-0.37, 0.37], xticklabels=["H", "H"], yticks=[])
            frame(ax, "position along the line through both protons", "", "probability density of the electron")
            ax.xaxis.label.set_fontsize(11)
            cache[f] = canvas(fig)
            plt.close(fig)
        frames.append(cache[f])
        times.append(3200 if f in (0, views - 1) else 90)
    animate("qc_shared", frames, times, views - 1, quality=92)


def bounce(folder):
    """A particle that bounces between two walls: two opposite traveling waves and their sum."""
    n, x = 36, np.linspace(0, 1, 300)
    frames = []
    for f in range(n):
        fig = figure(7.2, 4.3)
        ax = picture(fig, [0.17, 0.03, 0.47, 0.90], folder / f"bounce_{f:03d}.png")
        at = spots(folder, "bounce", ax, f)
        fig.text(0.40, 0.945, "wave in the box", fontsize=12.5, color=bfs.TEXT, ha="center", va="center")
        fig.text(0.83, 0.945, "chance to find the electron", fontsize=12.5, color=bfs.TEXT, ha="center", va="center")
        rows = (("right", "moving right", r"$e^{ikx}$", bfs.MUTED, 1 + 0 * x), ("left", "moving left", r"$-e^{-ikx}$", bfs.MUTED, 1 + 0 * x),
                ("both", "sum", r"$2i\,\sin(kx)$", bfs.TEAL, 4 * np.sin(2 * np.pi * x) ** 2))
        for key, label, formula, color, chance in rows:
            y = fig.transFigure.inverted().transform(ax.transData.transform(at[key]))[1]
            fig.text(0.165, y + 0.055, label, fontsize=12, color=color, ha="right", va="center")
            fig.text(0.165, y - 0.015, formula, fontsize=13, color=color, ha="right", va="center")
            small = fig.add_axes([0.70, y - 0.065, 0.26, 0.17 if key == "both" else 0.12])
            small.fill_between(x, chance, color=color, alpha=0.18, lw=0)
            small.plot(x, chance, color=color, lw=2.4)
            small.set(xlim=(0, 1), ylim=(0, 4.4 if key == "both" else 3.1), xticks=[], yticks=[])
            for side in ("top",):
                small.spines[side].set_visible(False)
            for side in ("left", "right"):
                small.spines[side].set_color("#C9BCE6")
                small.spines[side].set_linewidth(3)
            small.spines["bottom"].set_color(bfs.SPINE)
            if key == "right":
                fig.text(0.125, y - 0.085, "$+$", fontsize=17, color=bfs.TEXT, ha="center", va="center")
            if key == "left":
                fig.text(0.125, y - 0.105, "$=$", fontsize=17, color=bfs.TEXT, ha="center", va="center")
        for key, sign in (("right", 1), ("left", -1)):       # direction of motion
            u, v = (at[key + "0"][0] + at[key][0]) / 2, at[key][1] - 105
            arrow(ax, (u - 45 * sign, v), (u + 45 * sign, v), bfs.MUTED, lw=1.8)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("qc_bounce", frames, [80] * n, 3, quality=90)


def levels(folder):
    """One electron in a box: a wave that starts at zero on the left wall misses zero on the right wall, except at certain energies."""
    colors = [bfs.PURPLE, bfs.TEAL, bfs.AMBER]
    energies, holds = sites.climb()
    fine = np.linspace(0, 9, 600)
    x = np.linspace(0, 1, 80)
    frames, times = [], []
    for f, e in enumerate(energies):
        fig = figure(7.2, 3.6)
        fits, miss = f in holds, np.sin(np.pi * np.sqrt(e))
        color = colors[holds.index(f)] if fits else ROSE
        ax = picture(fig, [0.015, 0.05, 0.475, 0.76], folder / f"levels_{f:03d}.png")
        at = spots(folder, "levels", ax, f)
        for key, label in (("foot", "left wall"), ("far", "right wall")):
            ax.text(at[key][0], at[key][1] + 14, label, ha="center", va="top", fontsize=11, color=bfs.MUTED, clip_on=False)
        ax.text(at["start"][0] - 28, at["start"][1], "0", ha="right", va="center", fontsize=12, color=bfs.MUTED, clip_on=False)
        fig.text(0.02, 0.90, rf"try the energy $E={e:.2f}\,E_1$", fontsize=13, color=bfs.TEXT, va="center")
        u = at["end"][0]
        ax.plot([u, u], [at["zero"][1], at["end"][1]], color=color, lw=4, solid_capstyle="butt", zorder=6, clip_on=False)
        ax.plot(*at["end"], "o", color=color, ms=9, mec="white", mew=1, clip_on=False, zorder=7)
        ax.text(u + 32, at["end"][1], "$\\psi(L)$" if not fits else "$\\psi(L)=0$\nit fits", ha="left", va="center", fontsize=12.5, color=color,
                clip_on=False, path_effects=HALO)
        # Same vertical scale as the render, so that the bar has the same length in both panels.
        ax.apply_aspect()
        inv = fig.transFigure.inverted()
        zero, top = (inv.transform(ax.transData.transform(at[k]))[1] for k in ("zero", "top"))
        unit = top - zero
        ax = fig.add_axes([0.665, zero - 1.2 * unit, 0.315, 2.4 * unit])
        ax.axhline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot(fine, np.sin(np.pi * np.sqrt(fine)), color=ROSE, lw=1.6, alpha=0.15)
        seen = fine <= e
        ax.plot(fine[seen], np.sin(np.pi * np.sqrt(fine[seen])), color=ROSE, lw=2.2)
        ax.plot([e, e], [0, miss], color=color, lw=4, solid_capstyle="butt", zorder=6)
        ax.plot(e, miss, "o", color=color, ms=9, mec="white", mew=1, zorder=7, clip_on=False)
        for k in range(3):
            if f >= holds[k]:
                ax.plot((k + 1) ** 2, 0, "o", color=colors[k], ms=9, mec="white", mew=1, zorder=8, clip_on=False)
        ax.set(xlim=(0, 9.6), ylim=(-1.2, 1.2), xticks=[1, 4, 9], xticklabels=["$E_1$", "$4E_1$", "$9E_1$"], yticks=[0])
        frame(ax, "energy that we try", "")
        fig.text(0.635, 0.90, r"$\psi(L)$: miss at the right wall", fontsize=13, color=bfs.TEXT, va="center")
        frames.append(canvas(fig))
        times.append(1800 if fits else 1600 if f == 0 else 100)
        plt.close(fig)
    times[-1] = 3000
    # The still shows a wave that misses, because the bar is the point of the figure.
    animate("qc_box", frames, times, (holds[0] + holds[1]) // 2 - 3, quality=92)


def wells(folder):
    """The two lowest states of one electron, in a box and around the protons of H2, with places where it is found."""
    n = 40
    frames = []
    for f in range(n):
        fig = figure(7.2, 4.3)
        for left, where, title, ticks in ((0.075, "box", "(a) one electron in a box", ("$E_1$", "$4E_1$")),
                                          (0.585, "h2", "(b) one electron, two protons", ("$-1.28$", "$-0.61$"))):
            fig.text(left - 0.06, 0.93, title, fontsize=12.5, color=bfs.TEXT)
            axis = fig.add_axes([left - 0.02, 0.09, 0.02, 0.80])
            axis.set(xlim=(0, 1), ylim=(0, 1))
            axis.axis("off")
            axis.annotate("", (0.5, 1), (0.5, 0), arrowprops=dict(arrowstyle="-|>", color=bfs.SPINE, lw=1.3, shrinkA=0, shrinkB=0))
            fig.text(left - 0.06, 0.045, "energy" if where == "box" else "energy (hartree)", fontsize=11, color=bfs.MUTED, va="center")
            for k, bottom in enumerate((0.095, 0.50)):
                name = f"state_{where}_{k}"
                ax = picture(fig, [left, bottom, 0.415, 0.42], folder / f"{name}_{f:03d}.png")
                at = spots(folder, name, ax, f)
                color = (bfs.PURPLE, bfs.TEAL)[k]
                y = (bottom + 0.42 * 0.42 - 0.09) / 0.80
                axis.plot(0.5, y, "o", color=color, ms=6, zorder=5, clip_on=False)
                axis.text(-0.4, y, ticks[k], color=color, ha="right", va="center", fontsize=11, clip_on=False)
                if where == "h2":
                    ax.text(at["left"][0], at["left"][1] - 18, "H", ha="center", va="bottom", fontsize=12, color=DARK, path_effects=HALO)
                    ax.text(at["right"][0], at["right"][1] + (-18 if k == 0 else 22), "H", ha="center", va="top" if k else "bottom",
                            fontsize=12, color=DARK, path_effects=HALO, clip_on=False)
        fig.text(0.16, 0.035, "height: wave $\\psi$", color=bfs.PURPLE, fontsize=11)
        fig.text(0.98, 0.035, "bead: electron found here", color=ROSE, fontsize=11, ha="right")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("qc_wells", frames, [110] * (n - 1) + [1500], n - 1, quality=90)


def filling(folder):
    """How the two electrons of H2 occupy the two lowest states, for opposite and for equal spins."""
    fig = plt.figure(figsize=(7.2, 3.65))
    for left, title, places, energies in ((0.02, "(a) opposite spins", ((0, -1), (0, 1)), (r"$-1.85$", r"$-1.17$")),
                                        (0.52, "(b) same spin", ((0, 1), (1, 1)), (r"$-1.18$", r"$-0.78$"))):
        fig.text(left, 0.935, title, fontsize=12.5, color=bfs.TEXT)
        for k, bottom in enumerate((0.23, 0.56)):
            picture(fig, [left - 0.01, bottom, 0.27, 0.34], folder / f"state_h2_{k}_040.png")
        ax = fig.add_axes([left + 0.27, 0.23, 0.17, 0.67])
        ax.set(xlim=(0, 1), ylim=(0, 1))
        ax.axis("off")
        for k, y in enumerate((0.20, 0.69)):
            ax.plot([0.05, 0.95], [y, y], color=(bfs.PURPLE, bfs.TEAL)[k], lw=3, solid_capstyle="round")
            here = [spin for state, spin in places if state == k]
            for x, spin in zip((0.34, 0.66) if len(here) == 2 else (0.5,), sorted(here, reverse=True)):
                ax.annotate("", (x, y + 0.13 * spin), (x, y - 0.13 * spin), zorder=5,
                            arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.6", color=ROSE, lw=2.6, shrinkA=0, shrinkB=0))
        # Independent electrons (orbital energies -1.284 and -0.612 plus 0.714 between the nuclei), then the exact energies.
        for y, name, energy, color in ((0.135, "without repulsion:", energies[0], bfs.MUTED), (0.045, "with repulsion, exact:", energies[1], bfs.TEXT)):
            fig.text(left + 0.245, y, name, fontsize=11.5, ha="right", color=color)
            fig.text(left + 0.26, y, energy + " hartree", fontsize=11.5, color=color)
    save(fig, "qc_filling")


def two(folder):
    """The wavefunction of two electrons in a box over all their configurations."""
    n = 44
    frames = []
    for f in range(n):
        fig = figure(7.2, 3.7)
        box = [0.07, -0.13, 0.9, 1.24]
        ax = picture(fig, box, folder / f"box_{f:03d}.png")
        at = spots(folder, "box", ax, f)
        for key, label in (("x1", "$x_1$"), ("x2", "$x_2$")):
            ax.text(*at[key], label, ha="center", va="center", fontsize=14, color=bfs.TEXT, clip_on=False)
        if f >= 17:
            fig.text(0.98, 0.03, "rose hill:\nelectron 1 is\nfarther right", ha="right", va="bottom", fontsize=10.5, color=ROSE)
            fig.text(0.02, 0.88, "blue valley:\nelectron 2 is\nfarther right", va="top", fontsize=10.5, color=bfs.BLUE)
        fig.text(0.02, 0.92, "product" if f == 0 else "determinant" if f >= 17 else "subtract the swapped copy", fontsize=13,
                 color=bfs.TEXT)
        fig.text(0.75, 0.92, r"$\Psi>0$", color=ROSE, fontsize=12.5)
        fig.text(0.88, 0.92, r"$\Psi<0$", color=bfs.BLUE, fontsize=12.5)
        fig.text(0.02, 0.06, "dark line: $x_1=x_2$", color=bfs.MUTED, fontsize=11)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("qc_two", frames, [1500] + [95] * 16 + [900] + [95] * (n - 19) + [1200], 17, quality=94)


def atom(folder):
    """One electron around a proton: the size of the cloud balances kinetic and potential energy."""
    s = np.linspace(0.36, 2.35, 300)
    frames = []
    for f, size in enumerate(sites.SIZES):
        fig = figure()
        ax = picture(fig, [0.02, 0.0, 0.43, 0.94], folder / f"atom_{f:03d}.png")
        n = ax.images[0].get_array().shape[0]
        ax.add_patch(plt.Circle((n / 2, n / 2), size / 9.4 * n, fill=False, color=DARK, lw=1.8, zorder=5))
        ax.text(n / 2 + (size / 9.4 * 0.72 + 0.015) * n, n / 2 - (size / 9.4 * 0.72 + 0.015) * n, "$s$", color=DARK, fontsize=17,
                ha="left", va="bottom", zorder=6, path_effects=HALO)
        fig.text(0.02, 0.905, "one electron, found 900 times", color=bfs.TEXT, fontsize=11.5, path_effects=HALO)
        ax = fig.add_axes([0.56, 0.19, 0.42, 0.66])
        ax.axhline(0, color=bfs.SPINE, lw=0.8)
        ax.axhline(-0.5, color=bfs.PURPLE, lw=1, ls=(0, (3, 3)), alpha=0.6)
        ax.plot(s, 0.5 / s ** 2, color=bfs.AMBER, lw=2)
        ax.plot(s, -1 / s, color=bfs.BLUE, lw=2)
        ax.plot(s, 0.5 / s ** 2 - 1 / s, color=bfs.PURPLE, lw=2.8)
        for y, col in ((0.5 / size ** 2, bfs.AMBER), (-1 / size, bfs.BLUE), (0.5 / size ** 2 - 1 / size, bfs.PURPLE)):
            ax.plot(size, y, "o", color=col, ms=6 if col != bfs.PURPLE else 8.5, zorder=5)
        ax.text(0.72, 1.35, r"kinetic $\frac{1}{2s^2}$", color=bfs.AMBER)
        ax.text(1.10, -1.55, r"attraction $-\frac{1}{s}$", color=bfs.BLUE)
        ax.text(2.3, 0.10, "total", color=bfs.PURPLE, ha="right", va="bottom")
        ax.set(xlim=(0.33, 2.35), ylim=(-2.6, 3.0), xticks=[0.5, 1, 1.5, 2], yticks=[-0.5, 0])
        ax.set_yticklabels([r"$-\frac{1}{2}$", "0"])
        frame(ax, r"size $s$ of the cloud (bohr)", "", "energy (hartree)")
        frames.append(canvas(fig))
        plt.close(fig)
    turn = int(sites.SIZES.argmin())
    animate("qc_atom", frames, [900] + [85] * (turn - 1) + [500] + [110] * (len(frames) - turn - 2) + [2400], len(frames) - 1, quality=88)


def pair(folder):
    """The density of electron 2 while electron 1 walks around the molecule."""
    n = len(np.load(folder / "pair.npz")["first"])
    titles = (("pair_hf", "opposite spins, mean field", bfs.AMBER), ("pair_same", "same spin, determinant", bfs.TEAL),
              ("pair_exact", "opposite spins, exact", bfs.PURPLE))
    frames = []
    for f in range(n):
        fig = figure(7.2, 2.6)
        for k, (name, title, color) in enumerate(titles):
            crop = (0.06, 0.86, 0, 1)
            ax = picture(fig, [0.003 + k / 3, 0.09, 0.327, 0.67], folder / f"{name}_{f:03d}.png", crop)
            fig.text(0.167 + k / 3, 0.92, title, color=color, fontsize=12, ha="center")
            atoms(ax, spots(folder, name, ax, f, crop), 34, 11)
        fig.text(0.30, 0.035, "rose bead: electron 1", color=ROSE, fontsize=11, ha="center")
        fig.text(0.70, 0.035, "height: where electron 2 is", color=bfs.PURPLE, fontsize=11, ha="center")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("qc_pair", frames, [95] * n, 2, quality=88)


def curves(folder):
    """How well each method reproduces the energy curve of H2."""
    d = np.load(folder / "curves.npz")
    from scipy.interpolate import CubicSpline
    fine = np.linspace(0.8, 7.5, 600)
    fig = plt.figure(figsize=(7.2, 3.1))
    axes = [fig.add_axes([0.10, 0.17, 0.505, 0.70]), fig.add_axes([0.715, 0.17, 0.27, 0.70])]
    style = (("hf", bfs.AMBER, (0, (5, 2)), 2.0), ("pbe", bfs.TEAL, (0, (1.2, 1.2)), 2.4), ("fci", bfs.PURPLE, "-", 2.6))
    for ax in axes:
        for name, color, ls, lw in style:
            ax.plot(fine * BOHR, CubicSpline(d["R"], relative(d, name))(fine), color=color, ls=ls, lw=lw)
    a, b = axes
    a.axhline(0, color=bfs.SPINE, lw=0.9, zorder=0)
    a.set(xlim=(0.4, 4), ylim=(-120, 145), xticks=[1, 2, 3, 4], yticks=[-100, 0, 100])
    a.text(2.38, 93, "Hartree-Fock", color=bfs.AMBER, ha="right")
    a.text(3.05, 15, "DFT (PBE)", color=bfs.TEAL)
    a.text(2.9, -6, "exact", color=bfs.PURPLE, va="top")
    frame(a, r"distance $R$ (\AA)", "energy (kcal/mol)", "(a) stretching the bond")
    b.set(xlim=(0.55, 1.05), ylim=(-113, -62), xticks=[0.6, 0.8, 1.0], yticks=[-105, -84, -109])
    frame(b, r"distance $R$ (\AA)", "", "(b) near the minimum")
    save(fig, "qc_curves")


def sphere(folder):
    """All states of the two-site molecule, and the energy that survives the inner minimization."""
    path = sites.movie()
    q = np.linspace(-1.99, 1.99, 399)
    F = sites.universal(q)
    frames, times = [], []
    first = sum(len(p[2]) == 0 for p in path)
    for f, (now, state, done, pull) in enumerate(path):
        fig = figure(7.2, 4.1)
        ax = picture(fig, [0.0, 0.19, 0.46, 0.74], folder / f"sphere_{f:03d}.png")
        ax.set_title("every wavefunction", color=bfs.TEXT, y=0.985, pad=4)
        fig.text(0.008, 0.85, "both left", color=bfs.MUTED, fontsize=10.5)
        fig.text(0.452, 0.85, "both right", color=bfs.MUTED, fontsize=10.5, ha="right")
        # The molecule in the state of the bead: the area of each cloud is the number of electrons on that atom.
        ax = fig.add_axes([0.0, 0.0, 0.46, 0.21])
        ax.set(xlim=(0, 0.46 * 7.2), ylim=(0, 0.21 * 4.1), aspect="equal")
        ax.axis("off")
        for x, side, count, charge in ((1.50, -1, 1 - now / 2, 1), (2.48, 1, 1 + now / 2, 1 + 0.5 * pull)):
            ax.add_patch(plt.Circle((x, 0.43), 0.26 * np.sqrt(count), color=bfs.PURPLE, alpha=0.28, lw=0))
            ax.plot(x, 0.43, "o", color="#2A1745", ms=5 * np.sqrt(charge) ** 1.6)
            ax.text(x + side * 0.42, 0.43, f"{count:.2f}", ha="right" if side < 0 else "left", va="center", fontsize=11.5,
                    color=bfs.PURPLE)
        ax.text(0.06, 0.43, "electrons:", va="center", fontsize=10.5, color=bfs.MUTED)
        ax = fig.add_axes([0.56, 0.24, 0.40, 0.60])
        s = np.vstack(sites.level(now))
        s = s[np.abs(s[:, 2]) >= 0]
        e = sites.inner(*s.T) - pull * now / 2
        ax.plot([now, now], [e.min(), e.max()], color="#2A1745", lw=1.6, alpha=0.35)
        ax.plot(now, sites.inner(*state) - pull * now / 2, "o", color=ROSE, ms=8, zorder=6)
        if len(done):
            seen = q <= done[-1] + (0.3 if len(done) == 35 else 0)
            ax.plot(q[seen], F[seen], color=bfs.TEAL, lw=2.6, alpha=1 if pull == 0 else 0.35)
            ax.text(-1.0, -0.62, r"$F[\rho]$", color=bfs.TEAL, ha="center")
        if pull:
            ax.plot(q, F - pull * q / 2, color=bfs.PURPLE, lw=2.6)
            ax.text(1.95, -0.62 - 0.2 * pull, r"$E[\rho]$", color=bfs.PURPLE, ha="right", va="top")
        title = ("one density: find the best wavefunction" if not len(done) else "repeat for every density" if f < first + 35
                 else "then find the best density" if pull == 0 else "other nuclei: only the tilt changes")
        ax.set(xlim=(-2, 2), ylim=(-1.05, 2.1), xticks=[-2, 0, 2], xticklabels=["2 : 0", "1 : 1", "0 : 2"], yticks=[])
        frame(ax, r"density $\rho$: electrons on left : right atom", "energy", title)
        frames.append(canvas(fig))
        times.append(1400 if f == 0 else 110 if f < first - 1 else 1100 if f == first - 1 else 95)
        plt.close(fig)
    times[first + 34], times[first + 42], times[-1] = 900, 1600, 2800
    animate("qc_search", frames, times, first + 34, quality=88)


def scf(folder):
    """The density during a plain SCF iteration that starts from a cloud that is too tight."""
    d = np.load(folder / "scf.npz")
    gap, tween, steps = d["plain_gap"], 6, 6
    frames, times = [], []
    for f in range(steps * tween + 1):
        k, u = divmod(f, tween)
        fig = figure(7.2, 3.3)
        crop = (0.06, 0.98, 0, 1)
        ax = picture(fig, [0.0, 0.0, 0.56, 0.86], folder / f"scf_{f:03d}.png", crop)
        atoms(ax, spots(folder, "scf", ax, f, crop), 9)
        fig.text(0.035, 0.90, f"iteration {k}", color=bfs.TEXT, fontsize=12.5)
        fig.text(0.28, 0.90, "too much density", color=ROSE, fontsize=11)
        fig.text(0.555, 0.90, "too little", color=bfs.BLUE, fontsize=11, ha="right")
        ax = fig.add_axes([0.68, 0.19, 0.30, 0.64])
        ax.semilogy(range(k + 1), gap[:k + 1] / 2, "o-", color=bfs.PURPLE, ms=5.5, lw=1.8)
        ax.plot(k, gap[k] / 2, "o", color=ROSE, ms=8.5, zorder=5)
        ax.set(xlim=(-0.4, steps + 0.4), ylim=(2e-4, 0.6), xticks=range(0, steps + 1, 2), yticks=[1e-3, 1e-2, 1e-1])
        ax.minorticks_off()
        frame(ax, "iteration", "", "misplaced electrons, of 2")
        frames.append(canvas(fig))
        times.append(1100 if f == 0 else 700 if u == 0 else 80)
        plt.close(fig)
    times[-1] = 2600
    animate("qc_scf", frames, times, 0, quality=88)


def potential(folder):
    """The effective potential of the Kohn-Sham electrons, one term at a time."""
    d = np.load(folder / "potential.npz")
    x = d["x"] * BOHR
    total = d["ext"] + d["hartree"] + d["xc"]
    fig = plt.figure(figsize=(7.2, 2.9))
    a, b = fig.add_axes([0.085, 0.18, 0.39, 0.68]), fig.add_axes([0.575, 0.18, 0.40, 0.68])
    a.plot(x, d["ext"], color=bfs.BLUE)
    a.plot(x, d["hartree"], color=bfs.AMBER)
    a.plot(x, d["xc"], color=bfs.TEAL)
    a.text(0, 2.12, "repulsion from the density", color=bfs.AMBER, ha="center", va="bottom")
    a.text(0, -1.05, "exchange-", color=bfs.TEAL, ha="center", va="top", fontsize=10.5)
    a.text(0, -1.62, "correlation", color=bfs.TEAL, ha="center", va="top", fontsize=10.5)
    a.text(-0.72, -2.7, "nuclei", color=bfs.BLUE, ha="right")
    b.plot(x, d["ext"], color=bfs.BLUE, alpha=0.35, lw=1.8)
    b.plot(x, total, color=bfs.PURPLE, lw=2.8)
    eps = float(d["eps"])
    b.fill_between(x, eps, eps + 5.0 * d["rho"], color=ROSE, alpha=0.30, lw=0)
    b.plot(x, eps + 0 * x, color=ROSE, lw=1.2)
    b.text(0.62, 1.05, "density", color=ROSE)
    b.text(-2.25, eps - 0.75, r"$\varepsilon_1$", color=ROSE, va="top")
    b.text(0.78, -2.3, r"$v_{\mathrm{KS}}$", color=bfs.PURPLE, fontsize=14)
    for ax, title in ((a, "(a) three contributions"), (b, "(b) their sum")):
        ax.axhline(0, color=bfs.SPINE, lw=0.8, zorder=0)
        ax.set(xlim=(-2.3, 2.3), ylim=(-4, 3), xticks=[-2, -0.37, 0.37, 2], xticklabels=["$-2$", "H", "H", "2"], yticks=[-3, 0, 3])
        frame(ax, r"position along the bond (\AA)", "potential (hartree)" if ax is a else "", title)
    save(fig, "qc_potential")


def matrices(folder):
    """The Roothaan-Hall equation of H2 in a basis of four functions, with its actual numbers."""
    d = np.load(folder / "matrices.npz")
    F, S, C, x = d["F"], d["S"], d["C"][:, :1], d["x"] * BOHR
    cmap = LinearSegmentedColormap.from_list("m", ["#7A53EC", "#C9B8FA", "#FFFFFF", "#F6CE8A", "#D08A1E"])
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0.012, 0.2, 0.30, 0.62])
    parts = d["ao"] * C[:, 0]
    colors = [bfs.TEAL, bfs.TEAL, bfs.AMBER, bfs.AMBER]
    for k in range(4):
        ax.plot(x, parts[:, k], color=colors[k], lw=1.6, ls="-" if k % 2 == 0 else (0, (4, 2)))
    ax.plot(x, parts.sum(1), color=bfs.PURPLE, lw=2.8)
    ax.text(0, parts.sum(1).max() * 1.0, r"orbital $\phi$", color=bfs.PURPLE, ha="center", va="bottom")
    ax.set(xlim=(-2, 2), xticks=[-0.37, 0.37], xticklabels=["H", "H"], yticks=[], ylim=(0, parts.sum(1).max() * 1.22))
    frame(ax, "position along the bond", "", "(a) four functions make an orbital")
    ax.spines["left"].set_visible(False)
    size, y0 = 0.50, 0.20
    unit = size * 2.75 / 7.2 / 4

    def grid(x0, M, name):
        box = fig.add_axes([x0, y0, unit * M.shape[1], size])
        box.imshow(M, cmap=cmap, norm=TwoSlopeNorm(0, -1.2, 1.2))
        for (i, j), v in np.ndenumerate(M):
            box.text(j, i, f"{v:.2f}".replace("0.", ".").replace("-", r"$-$"), ha="center", va="center", fontsize=8.2,
                     color=bfs.TEXT)
        box.set(xticks=[], yticks=[])
        for s in box.spines.values():
            s.set_color(bfs.SPINE)
        box.set_title(name, pad=5, fontsize=13)
        return x0 + unit * M.shape[1]

    end = grid(0.378, F, r"$\mathbf{F}$")
    for k in range(4):                           # which function each row belongs to
        y = y0 + size * (3.5 - k) / 4
        fig.add_artist(plt.Line2D([0.339, 0.370], [y, y], color=colors[k], lw=2, ls="-" if k % 2 == 0 else (0, (2.4, 1.4))))
    end = grid(end + 0.012, C, r"$\mathbf{C}$")
    fig.text(end + 0.018, y0 + size / 2, "$=$", ha="center", va="center", fontsize=15)
    end = grid(end + 0.036, S, r"$\mathbf{S}$")
    end = grid(end + 0.012, C, r"$\mathbf{C}$")
    fig.text(end + 0.008, y0 + size / 2, rf"${float(d['eps'][0]):.2f}$", va="center", fontsize=11)
    fig.text(0.378, 0.868, "(b) the matrix equation", fontsize=11.5, va="center", color=bfs.TEXT)
    save(fig, "qc_matrices")


MATRIX = LinearSegmentedColormap.from_list("m", ["#7A53EC", "#C9B8FA", "#FFFFFF", "#F6CE8A", "#D08A1E"])


def short(v):
    """A number with two digits and no leading zero; numbers that round to zero lose their sign."""
    return "0" if abs(v) < 0.005 else f"{v:.2f}".replace("0.", ".").replace("-", r"$-$")


def overlaps(folder):
    """The overlap of every pair of basis functions of H2, and why the diagonal alone is not enough."""
    d = np.load(folder / "mixing.npz")
    x, S, side, high = d["x"], d["S"][0], 0.134, 5.3
    colors, names = [bfs.TEAL, bfs.TEAL, bfs.AMBER, bfs.AMBER], ["narrow", "wide", "narrow", "wide"]
    fig = plt.figure(figsize=(7.2, high))
    tall, x0, y0, gap = side * 7.2 / high, 0.125, 0.012, 0.007
    fade = np.clip((3.5 - np.hypot(*np.meshgrid(x, x))) / 1.6, 0, 1)
    ink = lambda c: LinearSegmentedColormap.from_list("ink", ["#FFFFFF", c])

    def cloud(left, bottom, image, color, w, h, line):
        ax = fig.add_axes([left, bottom, w, h])
        ax.imshow(image ** 0.55, cmap=ink(color), vmin=0, vmax=0.95, extent=(x[0], x[-1], x[0], x[-1]), origin="lower", interpolation="bicubic", aspect="auto")
        ax.plot([-0.7, 0.7], [0, 0], "o", color=DARK, ms=2.6)
        ax.set(xticks=[], yticks=[], xlim=(-3.6, 3.6), ylim=(-3.6, 3.6))
        for s in ax.spines.values():
            s.set(color=line, linewidth=1.2)
        return ax

    fig.text(0.005, 0.968, "(a) every pair of functions, multiplied", fontsize=12.5, color=bfs.TEXT, va="center")
    small = 0.6
    for k in range(4):
        head = d["plane"][..., k] * fade
        left, bottom = x0 + k * (side + gap), y0 + (3 - k) * (tall + gap * 1.6)
        top = y0 + 4 * (tall + gap * 1.6)
        ax = cloud(left + side * (1 - small) / 2, top + 0.008, head, colors[k], side * small, tall * small, "white")
        ax.set_title(names[k], fontsize=9.5, pad=1.5, color=colors[k])
        ax = cloud(x0 - side * small - 0.004, bottom + tall * (1 - small) / 2, head, colors[k], side * small, tall * small, "white")
        ax.set_ylabel(names[k], fontsize=9.5, labelpad=1.5, color=colors[k])
        for j in range(4):
            ax = cloud(x0 + j * (side + gap), bottom, d["products"][k, j], bfs.PURPLE, side, tall, bfs.PURPLE if j == k else "#DAD2EA")
            ax.text(3.3, -3.25, f"{S[k, j]:.2f}", ha="right", va="bottom", fontsize=11, color=bfs.TEXT, path_effects=HALO)
    ax = fig.add_axes([0.80, 0.115, 0.19, 0.68])
    fig.text(0.735, 0.968, "(b) finding the electron", fontsize=12.5, color=bfs.TEXT, va="center")
    alone = float(np.trace(d["share"]))
    ax.bar([0, 1], [alone, alone], 0.62, color=bfs.PURPLE)
    ax.bar([1], [1 - alone], 0.62, bottom=[alone], color="#C9B8FA")
    ax.axhline(1, color=bfs.MUTED, lw=1, ls=(0, (4, 3)), zorder=0)
    for at, v in ((0, alone), (1, alone)):
        ax.text(at, alone / 2, f"{v:.2f}", ha="center", va="center", color="white", fontsize=11)
    ax.text(1, alone + (1 - alone) / 2, f"{1 - alone:.2f}", ha="center", va="center", color=bfs.TEXT, fontsize=11)
    ax.set(xlim=(-0.5, 1.5), ylim=(0, 1.12), xticks=[0, 1], xticklabels=["diagonal\nonly", "all\npairs"], yticks=[0, 0.5, 1])
    frame(ax, "", "total probability")
    save(fig, "qc_overlap")


def arrows(folder):
    """One function per atom of H2, drawn as unit arrows whose cosine is the overlap, turned into the two orbitals."""
    d = np.load(folder / "matrices.npz")
    F, S, C, x = d["F"], d["S"], d["C"][:, 0], d["x"] * BOHR
    left, right = np.array([C[0], C[1], 0, 0]), np.array([0, 0, C[2], C[3]])
    left, right = left / np.sqrt(left @ S @ left), right / np.sqrt(right @ S @ right)
    s, own, cross = left @ S @ right, left @ F @ left, left @ F @ right
    low, high = (own + cross) / (1 + s), (own - cross) / (1 - s)
    plus, minus = (left + right) / np.sqrt(2 + 2 * s), (left - right) / np.sqrt(2 - 2 * s)
    assert abs(low - d["eps"][0]) < 1e-3
    print("arrows: overlap", s, "F", own, cross, "energies", low, high)
    energy = lambda a: low * np.cos(a) ** 2 + high * np.sin(a) ** 2
    ring = LinearSegmentedColormap.from_list("e", ["#4A2A8C", "#8C6BE8", "#CDBDF7", "#F1ECFD"])
    half = np.arccos(s) / 2
    ease = lambda u: (1 - np.cos(np.pi * np.linspace(0, 1, 16))) / 2
    # angles of the first and the second function, measured from the direction of lowest energy
    open_ = [(-half - u * (np.pi / 4 - half), half + u * (np.pi / 4 - half)) for u in ease(0)]
    turn = [(-np.pi / 4 + u * np.pi / 4, np.pi / 4 + u * np.pi / 4) for u in ease(0)]
    states = [(1, open_[0])] + [(2, a) for a in open_[1:]] + [(3, a) for a in turn[1:]]
    ao, frames = d["ao"], []
    tall = max(np.abs(ao @ (np.cos(a) * plus - np.sin(a) * minus)).max() for _, pair in states for a in pair)
    for i, (stage, angles) in enumerate(states):
        done = i == len(states) - 1
        colors = [bfs.PURPLE_STRONG] * 2 if done else [bfs.TEAL, bfs.AMBER]
        fig = figure(7.2, 3.75)
        title = {1: "1. One function per atom: they overlap", 2: r"2. Open the arrows to $90^\circ$: $\mathbf{S}$ becomes the identity",
                 3: r"3. Rotate both arrows: $\mathbf{F}$ becomes diagonal"}[stage]
        fig.text(0.012, 0.95, title, fontsize=13, color=bfs.TEXT, va="center")
        ax = fig.add_axes([0.0, 0.0, 0.47, 0.90])
        ax.set(xlim=(-1.32, 1.62), ylim=(-1.42, 1.42))
        ax.set_aspect("equal")
        ax.axis("off")
        fine = np.linspace(0, 2 * np.pi, 361)
        for a, b in zip(fine[:-1], fine[1:]):
            ax.add_patch(Wedge((0, 0), 1.17, np.degrees(a) - 0.3, np.degrees(b) + 0.3, width=0.11, fc=ring((energy(a) - low) / (high - low)), ec="none"))
        ax.text(1.24, 0, "lowest\nenergy", ha="left", va="center", fontsize=11, color=bfs.TEXT, linespacing=1.15)
        ax.text(0, 1.23, "highest energy", ha="center", va="bottom", fontsize=11, color=bfs.TEXT)
        for k, (a, color) in enumerate(zip(angles, colors)):
            ax.annotate("", (np.cos(a), np.sin(a)), (0, 0), arrowprops=dict(arrowstyle="-|>,head_width=0.32,head_length=0.62", color=color, lw=3.2, shrinkA=0, shrinkB=0))
            side = -1 if k == 0 else 1
            ax.text(0.62 * np.cos(a) - side * 0.15 * np.sin(a), 0.62 * np.sin(a) + side * 0.15 * np.cos(a), f"${k + 1}$", fontsize=14, color=color, ha="center", va="center")
        ax.add_patch(Arc((0, 0), 0.52, 0.52, theta1=np.degrees(angles[0]), theta2=np.degrees(angles[1]), color=bfs.MUTED, lw=1.3))
        ax.text(-0.08, 0, rf"${np.degrees(angles[1] - angles[0]):.0f}^\circ$", fontsize=12, color=bfs.MUTED, ha="right", va="center")
        waves = [np.cos(a) * plus - np.sin(a) * minus for a in angles]            # the left atom sits at negative angles
        for k, (wave, color) in enumerate(zip(waves, colors)):
            ax = fig.add_axes([0.49, 0.475 - 0.44 * k, 0.215, 0.42])
            y = ao @ wave
            ax.axhline(0, color=bfs.SPINE, lw=1)
            ax.fill_between(x, 0, y, color=color, alpha=0.18, lw=0)
            ax.plot(x, y, color=color, lw=2.4)
            ax.plot([-0.37, 0.37], [0, 0], "o", color=DARK, ms=5, zorder=5)
            ax.text(0.02, 0.95, f"${k + 1}$", transform=ax.transAxes, fontsize=14, color=color, va="top")
            ax.set(xlim=(-2.1, 2.1), ylim=(-1.02 * tall, 1.02 * tall), xticks=[], yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
        a, b = angles
        gram = np.array([[1, np.cos(b - a)], [np.cos(b - a), 1]])
        off = low * np.cos(a) * np.cos(b) + high * np.sin(a) * np.sin(b)
        fock = np.array([[energy(a), off], [off, energy(b)]])
        waves = np.array(waves)
        assert np.allclose(waves @ S @ waves.T, gram, atol=1e-6) and np.allclose(waves @ F @ waves.T, fock, atol=1e-6)
        for row, (name, M) in enumerate((("S", gram), ("F", fock))):
            ax = fig.add_axes([0.80, 0.50 - 0.44 * row, 0.19, 0.19 * 7.2 / 3.75])
            ax.imshow(M, cmap=MATRIX, norm=TwoSlopeNorm(0, -1.2, 1.2))
            for (p, q), value in np.ndenumerate(M):
                ax.text(q, p, short(value), ha="center", va="center", fontsize=13, color=bfs.TEXT if abs(value) >= 0.005 else "#B7AEC6")
            ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["1", "2"], yticklabels=["1", "2"])
            ax.xaxis.tick_top()
            ax.tick_params(length=0, pad=2, labelsize=10, colors=bfs.MUTED)
            for side in ax.spines.values():
                side.set_color(bfs.SPINE)
            fig.text(0.757, 0.50 - 0.44 * row + 0.095 * 7.2 / 3.75, rf"$\mathbf{{{name}}}$", fontsize=17, color=bfs.TEXT, ha="center", va="center")
        frames.append(canvas(fig))
        plt.close(fig)
    times = [75] * len(states)
    times[0], times[15], times[-1] = 3000, 2800, 4500
    animate("qc_arrows", frames, times, len(frames) - 1, quality=88, whole=True)
    return frames


def mixing(folder):
    """The four basis functions of H2 turn into its orbitals while S becomes the identity and F becomes diagonal."""
    d = np.load(folder / "mixing.npz")
    n, frames = len(d["T"]), []
    for step in range(n):
        fig = figure(7.2, 4.3)
        stage = 1 if step == 0 else 2 if step <= 10 else 3
        title = {1: "1. Functions on the atoms: they overlap", 2: r"2. Remove the overlaps: $\mathbf{S}$ becomes the identity",
                 3: r"3. Rotate the functions: $\mathbf{F}$ becomes diagonal"}[stage]
        fig.text(0.012, 0.955, title, fontsize=13, color=bfs.TEXT, va="center")
        for k in range(4):
            left, own = 0.005 + 0.2485 * k, bfs.PURPLE if step == n - 1 else bfs.TEXT
            picture(fig, [left, 0.63, 0.245, 0.28], folder / f"mixing_{k * n + step:03d}.png", (0.06, 0.94, 0.03, 0.97))
            label = rf"{k + 1}: ${d['eps'][k]:.2f}$ hartree" if step == n - 1 else f"{k + 1}"
            fig.text(left + 0.1225, 0.615, label, fontsize=11.5, color=own, ha="center", va="center")
        for x0, name, M in ((0.135, "S", d["S"][step]), (0.605, "F", d["F"][step])):
            w, h = 0.30, 0.50
            ax = fig.add_axes([x0, 0.02, w, h])
            ax.imshow(M, cmap=MATRIX, norm=TwoSlopeNorm(0, -1.2, 1.2), aspect="auto")
            for (i, j), v in np.ndenumerate(M):
                ax.text(j, i, short(v), ha="center", va="center", fontsize=11, color=bfs.TEXT if abs(v) >= 0.005 else "#B7AEC6")
            ax.set(xticks=range(4), yticks=range(4), xticklabels=range(1, 5), yticklabels=range(1, 5))
            ax.xaxis.tick_top()
            ax.tick_params(length=0, pad=2, labelsize=10, colors=bfs.MUTED)
            for s in ax.spines.values():
                s.set_color(bfs.SPINE)
            fig.text(x0 - 0.055, 0.02 + h / 2, rf"$\mathbf{{{name}}}$", fontsize=17, color=bfs.TEXT, ha="center", va="center")
        frames.append(canvas(fig))
        plt.close(fig)
    times = [90] * n
    times[0], times[10], times[-1] = 3000, 3000, 4500
    animate("qc_mixing", frames, times, n - 1, quality=90)


FIGURES = dict(bond=bond, shots=shots, applied=applied, clamped=clamped, shared=shared, bounce=bounce, levels=levels, wells=wells, filling=filling, atom=atom, two=two, pair=pair, curves=curves,
               sphere=sphere, scf=scf, potential=potential, matrices=matrices, overlaps=overlaps, arrows=arrows, mixing=mixing)

if __name__ == "__main__":
    for name in sys.argv[2:] or FIGURES:
        FIGURES[name](Path(sys.argv[1]))
