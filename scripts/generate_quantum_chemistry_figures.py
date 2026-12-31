"""Generate the figures of the quantum chemistry post.

    python scripts/quantum_chemistry_model.py DATA_DIR        # needs PySCF, see there
    blender -b --factory-startup -P scripts/render_quantum_chemistry.py -- DATA_DIR KIND
        # KIND: levels, state_box_0, state_box_1, state_h2_0, state_h2_1, bond, atom, box, pair_hf, pair_same, pair_exact, scf, sphere; set CPU=1 if the GPU is busy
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


def levels(folder):
    """One electron in a box: a wave that starts at the left wall fits the right wall only at certain energies."""
    colors = [bfs.PURPLE, bfs.TEAL, bfs.AMBER]
    energies, holds = sites.climb()
    fine = np.linspace(0, 10.6, 600)
    end = np.sin(np.pi * np.sqrt(fine))
    frames, times = [], []
    for f, e in enumerate(energies):
        fig = figure(7.2, 3.9)
        fits = f in holds[:3]
        color = colors[holds.index(f)] if fits else ROSE
        ax = picture(fig, [0.055, 0.045, 0.54, 0.88], folder / f"levels_{f:03d}.png")
        at = spots(folder, "levels", ax, f)
        for k in range(1, 4):
            ax.text(at[f"level{k}"][0] - 26, at[f"level{k}"][1], f"${k * k if k > 1 else ''}E_1$", ha="right", va="center", fontsize=12.5,
                    color=colors[k - 1] if f >= holds[k - 1] else bfs.MUTED, clip_on=False)
        for key, label in (("foot", "$0$"), ("far", "$L$")):
            ax.text(at[key][0], at[key][1] + 16, label, ha="center", va="top", fontsize=12.5, color=bfs.MUTED, clip_on=False)
        if f < holds[3]:
            ax.plot(*at["end"], "o", color=color, ms=8, mec="white", mew=1, clip_on=False, zorder=6)
        fig.text(0.02, 0.925, r"wave $\psi(x)$, drawn at its energy", fontsize=12, color=bfs.TEXT)
        # Give the right panel the energy scale of the right wall, so that both panels can be read across.
        step = (at["level3"][1] - at["level0"][1]) / 9
        zero = at["far"][1] + step * 0.25 / 0.62
        low, high = (fig.transFigure.inverted().transform(ax.transData.transform((0, zero + step * v)))[1] for v in (0, 10.6))
        ax = fig.add_axes([0.68, low, 0.29, high - low])
        ax.axvline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot(end, fine, color=ROSE, lw=1.6, alpha=0.15)
        ax.plot(end[fine <= e], fine[fine <= e], color=ROSE, lw=2.2)
        for k in range(3):
            if f >= holds[k]:
                ax.plot(0, (k + 1) ** 2, "o", color=colors[k], ms=8, mec="white", mew=1, zorder=6)
        if f < holds[3]:
            ax.plot(np.sin(np.pi * np.sqrt(e)), e, "o", color=color, ms=8, mec="white", mew=1, zorder=7)
        ax.set(xlim=(-1.15, 1.15), ylim=(0, 10.6), yticks=[], xticks=[0], xticklabels=["0"])
        frame(ax, "height at the right wall")
        ax.spines["left"].set_visible(False)
        if fits:
            fig.text(0.825, 0.925, "it fits", color=color, fontsize=13, ha="center")
        frames.append(canvas(fig))
        times.append(1300 if fits else 700 if f == 0 else 90)
        plt.close(fig)
    times[-1] = 2600
    animate("qc_box", frames, times, len(frames) - 1, quality=90)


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
    ax = fig.add_axes([0.02, 0.2, 0.32, 0.62])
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

    end = grid(0.405, F, r"$\mathbf{F}$")
    for k in range(4):                           # which function each row belongs to
        y = y0 + size * (3.5 - k) / 4
        fig.add_artist(plt.Line2D([0.366, 0.397], [y, y], color=colors[k], lw=2, ls="-" if k % 2 == 0 else (0, (2.4, 1.4))))
    end = grid(end + 0.012, C, r"$\mathbf{C}$")
    fig.text(end + 0.018, y0 + size / 2, "$=$", ha="center", va="center", fontsize=15)
    end = grid(end + 0.036, S, r"$\mathbf{S}$")
    end = grid(end + 0.012, C, r"$\mathbf{C}$")
    fig.text(end + 0.008, y0 + size / 2, rf"${float(d['eps'][0]):.2f}$", va="center", fontsize=11)
    fig.text(0.405, 0.868, "(b) the matrix equation", fontsize=11.5, va="center", color=bfs.TEXT)
    save(fig, "qc_matrices")


FIGURES = dict(bond=bond, levels=levels, wells=wells, filling=filling, atom=atom, two=two, pair=pair, curves=curves,
               sphere=sphere, scf=scf, potential=potential, matrices=matrices)

if __name__ == "__main__":
    for name in sys.argv[2:] or FIGURES:
        FIGURES[name](Path(sys.argv[1]))
