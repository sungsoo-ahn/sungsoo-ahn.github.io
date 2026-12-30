"""Generate the figures of the quantum chemistry post.

    python scripts/quantum_chemistry_model.py DATA_DIR        # needs PySCF, see there
    blender -b --factory-startup -P scripts/render_quantum_chemistry.py -- DATA_DIR KIND
        # KIND: bond, atom, box, pair_hf, pair_same, pair_exact, scf, sphere; set CPU=1 if the GPU is busy
    python scripts/generate_quantum_chemistry_figures.py DATA_DIR [name ...]

Colors: purple is the exact result or a density, rose an electron or an error, amber Hartree-Fock, teal DFT.
"""

from pathlib import Path
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

import blog_figure_style as bfs
import two_site_model as sites
from generate_fokker_planck_figures import animate, arrow, canvas, feathered, save

ROSE, BOHR, KCAL = "#D23F63", 0.529177, 627.5095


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
        picture(fig, [0.0, 0.04, 0.56, 0.90], folder / f"bond_{f:03d}.png", (0.1, 0.9, 0.06, 0.94))
        ax = fig.add_axes([0.67, 0.19, 0.31, 0.66])
        ax.axhline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        seen = fine >= R[:f + 1].min()
        ax.plot(fine * BOHR, E(fine), color=bfs.PURPLE, lw=2, alpha=0.18)
        ax.plot(fine[seen] * BOHR, E(fine[seen]), color=bfs.PURPLE, lw=2.4)
        ax.plot(r * BOHR, E(r), "o", color=ROSE, ms=8, zorder=5, clip_on=False)
        ax.text(3.15, 5, "two separate atoms", color=bfs.MUTED, ha="right", va="bottom", fontsize=10.5)
        ax.set(xlim=(0.4, 3.2), ylim=(-122, 45), xticks=[0.74, 2, 3], xticklabels=["0.74", "2", "3"], yticks=[-109, 0])
        frame(ax, r"distance $R$ (\AA)", "", "energy (kcal/mol)")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("qc_bond", frames, [900] + [85] * (squeeze - 1) + [600] + [85] * (len(R) - squeeze - 2) + [2400], len(R) - 1, quality=88)


def levels(_):
    """One electron in a box: a wave that starts at the left wall fits the right wall only at certain energies."""
    x = np.linspace(0, 1, 400)
    colors = [bfs.PURPLE, bfs.TEAL, bfs.AMBER]
    top, energies, holds = 10.6, [], []
    for a, b, n in ((0.25, 1, 11), (1, 4, 17), (4, 9, 21), (9, top, 7)):
        u = np.linspace(0, 1, n)
        energies += list(a + (b - a) * u * u * (3 - 2 * u))[1 if energies else 0:]
        holds.append(len(energies) - 1)
    fine = np.linspace(0, top, 600)
    frames, times = [], []
    for f, e in enumerate(energies):
        fig = figure(7.2, 3.5)
        ax = fig.add_axes([0.085, 0.13, 0.43, 0.74])
        fits = f in holds[:3]
        for k in range(3):
            if f >= holds[k]:
                ax.axhline((k + 1) ** 2, color=colors[k], lw=0.8, alpha=0.5)
                ax.fill_between(x, (k + 1) ** 2, (k + 1) ** 2 + 0.95 * np.sin((k + 1) * np.pi * x), color=colors[k], alpha=0.16, lw=0)
                ax.plot(x, (k + 1) ** 2 + 0.95 * np.sin((k + 1) * np.pi * x), color=colors[k], lw=2.2)
        wave = 0.95 * np.sin(np.pi * np.sqrt(e) * x)
        color = colors[holds.index(f)] if fits else ROSE
        if f < holds[3]:
            ax.plot(x, e + 0 * x, color=color, lw=0.8, ls=(0, (3, 3)))
            ax.plot(x, e + wave, color=color, lw=2.8, zorder=5)
            ax.plot(1, e + wave[-1], "o", color=color, ms=8, zorder=6, clip_on=False)
        for wall in (-0.045, 1.0):
            ax.fill_between([wall, wall + 0.045], -0.3, top, color="#CFC4DE", lw=0)
        ax.set(xlim=(-0.045, 1.045), ylim=(-0.3, top), yticks=[1, 4, 9], xticks=[0, 1], xticklabels=["0", "$L$"])
        ax.set_yticklabels(["$E_1$", "$4E_1$", "$9E_1$"])
        frame(ax, "position $x$", "energy $E$", r"wave $\psi(x)$, drawn at its energy")
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax = fig.add_axes([0.63, 0.13, 0.33, 0.74])
        ax.axvline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        end = np.sin(np.pi * np.sqrt(fine))
        ax.plot(end, fine, color=ROSE, lw=1.6, alpha=0.15)
        ax.plot(end[fine <= e], fine[fine <= e], color=ROSE, lw=2)
        for k in range(3):
            if f >= holds[k]:
                ax.plot(0, (k + 1) ** 2, "o", color=colors[k], ms=8, zorder=6)
        if f < holds[3]:
            ax.plot(np.sin(np.pi * np.sqrt(e)), e, "o", color=color, ms=8, zorder=7)
        ax.set(xlim=(-1.15, 1.15), ylim=(-0.3, top), yticks=[], xticks=[0], xticklabels=["0"])
        frame(ax, "height at the right wall", "", "it fits" if fits else "")
        if fits:
            ax.set_title("it fits", color=color, loc="left", pad=6)
        ax.spines["left"].set_visible(False)
        frames.append(canvas(fig))
        times.append(1300 if fits else 700 if f == 0 else 90)
        plt.close(fig)
    times[-1] = 2600
    animate("qc_box", frames, times, len(frames) - 1, quality=88)


def two(folder):
    """The wavefunction of two electrons in a box over all their configurations."""
    spots = json.loads((folder / "box_anchors.json").read_text())
    n = sum(k.startswith("x1_") for k in spots)
    frames = []
    for f in range(n):
        fig = figure(7.2, 3.7)
        box = [0.07, -0.13, 0.9, 1.24]
        ax = picture(fig, box, folder / f"box_{f:03d}.png")
        h, w = (np.array(ax.images[0].get_array().shape[:2]))
        for key, label in (("x1", "$x_1$"), ("x2", "$x_2$")):
            u, v = spots[f"{key}_{f}"]
            ax.text(u * w, (1 - v) * h, label, ha="center", va="center", fontsize=14, color=bfs.TEXT, clip_on=False)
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
        picture(fig, [0.02, 0.03, 0.43, 0.94], folder / f"atom_{f:03d}.png")
        ax = fig.add_axes([0.56, 0.19, 0.42, 0.66])
        ax.axhline(0, color=bfs.SPINE, lw=0.8)
        ax.axhline(-0.5, color=bfs.PURPLE, lw=1, ls=(0, (3, 3)), alpha=0.6)
        ax.plot(s, 0.5 / s ** 2, color=bfs.AMBER, lw=2)
        ax.plot(s, -1 / s, color=bfs.BLUE, lw=2)
        ax.plot(s, 0.5 / s ** 2 - 1 / s, color=bfs.PURPLE, lw=2.8)
        for y, col in ((0.5 / size ** 2, bfs.AMBER), (-1 / size, bfs.BLUE), (0.5 / size ** 2 - 1 / size, ROSE)):
            ax.plot(size, y, "o", color=col, ms=6 if col != ROSE else 8.5, zorder=5)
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
        fig = figure(7.2, 1.95)
        for k, (name, title, color) in enumerate(titles):
            ax = picture(fig, [0.003 + k / 3, 0.0, 0.327, 0.86], folder / f"{name}_{f:03d}.png", (0.06, 0.86, 0, 1))
            ax.set_title(title, color=color, fontsize=12, pad=3)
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
        fig = figure(7.2, 3.5)
        ax = picture(fig, [0.0, 0.05, 0.46, 0.86], folder / f"sphere_{f:03d}.png")
        ax.set_title("every wavefunction", color=bfs.TEXT, y=0.985, pad=4)
        fig.text(0.008, 0.82, "both left", color=bfs.MUTED, fontsize=10.5)
        fig.text(0.452, 0.82, "both right", color=bfs.MUTED, fontsize=10.5, ha="right")
        ax = fig.add_axes([0.57, 0.18, 0.41, 0.66])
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
        ax.set(xlim=(-2, 2), ylim=(-1.05, 2.1), xticks=[-2, 0, 2], xticklabels=["left", "even", "right"], yticks=[])
        frame(ax, r"density $\rho$", "energy", title)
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
        ax = picture(fig, [0.0, 0.02, 0.56, 0.86], folder / f"scf_{f:03d}.png", (0.06, 0.98, 0, 1))
        fig.text(0.035, 0.90, f"iteration {k}", color=bfs.TEXT, fontsize=12.5)
        fig.text(0.28, 0.90, "too much density", color=ROSE, fontsize=11)
        fig.text(0.555, 0.90, "too little", color=bfs.BLUE, fontsize=11, ha="right")
        ax = fig.add_axes([0.68, 0.19, 0.30, 0.64])
        ax.semilogy(range(k + 1), gap[:k + 1] / 2, "o-", color=bfs.PURPLE, ms=5.5, lw=1.8)
        ax.plot(k, gap[k] / 2, "o", color=ROSE, ms=8.5, zorder=5)
        ax.set(xlim=(-0.4, steps + 0.4), ylim=(2e-4, 0.6), xticks=range(0, steps + 1, 2), yticks=[1e-3, 1e-2, 1e-1])
        ax.minorticks_off()
        frame(ax, "iteration", "", "misplaced electrons")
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
        ax.set(xlim=(-2.3, 2.3), ylim=(-4, 3), xticks=[-2, -1, 0, 1, 2], yticks=[-3, 0, 3])
        frame(ax, r"position along the bond (\AA)", "potential (hartree)" if ax is a else "", title)
    save(fig, "qc_potential")


def matrices(folder):
    """The Roothaan-Hall equation of H2 in a basis of four functions, with its actual numbers."""
    d = np.load(folder / "matrices.npz")
    F, S, C, x = d["F"], d["S"], d["C"][:, :1], d["x"] * BOHR
    cmap = LinearSegmentedColormap.from_list("m", ["#7A53EC", "#C9B8FA", "#FFFFFF", "#F6CE8A", "#D08A1E"])
    fig = plt.figure(figsize=(7.2, 2.75))
    ax = fig.add_axes([0.03, 0.2, 0.33, 0.62])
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
    end = grid(end + 0.012, C, r"$\mathbf{C}$")
    fig.text(end + 0.018, y0 + size / 2, "$=$", ha="center", va="center", fontsize=15)
    end = grid(end + 0.036, S, r"$\mathbf{S}$")
    end = grid(end + 0.012, C, r"$\mathbf{C}$")
    fig.text(end + 0.008, y0 + size / 2, rf"${float(d['eps'][0]):.2f}$", va="center", fontsize=11)
    fig.text(0.405, 0.868, "(b) the matrix equation", fontsize=11.5, va="center", color=bfs.TEXT)
    save(fig, "qc_matrices")


FIGURES = dict(bond=bond, levels=levels, atom=atom, two=two, pair=pair, curves=curves, sphere=sphere, scf=scf, potential=potential, matrices=matrices)

if __name__ == "__main__":
    for name in sys.argv[2:] or FIGURES:
        FIGURES[name](Path(sys.argv[1]))
