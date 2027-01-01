"""Generate the figures of the path-measures post.

    uv run python scripts/generate_path_measures_figures.py [name ...]
    uv run python scripts/generate_path_measures_figures.py --render FRAMES_DIR   # bead movies (Blender)
    uv run python scripts/generate_path_measures_figures.py --movies FRAMES_DIR   # compose them

Needs LaTeX (usetex), img2webp (libwebp) for the animations, and Blender for --render.
Colors: teal forward, amber reverse, blue controlled, purple target, rose poor model.
Each animation also writes NAME-still.webp, used for reduced motion and print.
"""

import math
from pathlib import Path
import subprocess
import sys

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import blog_figure_style as bfs
import path_measures_model as model
from generate_fokker_planck_figures import ROOT, WIDTH, animate, arrow, bare, canvas, save

F, R, C = bfs.TEAL, bfs.AMBER, bfs.BLUE


# ---------------------------------------------------------------- bead movies

def render(folder):
    script = ROOT / "scripts/render_bead_movie.py"
    for kind in ("forward", "reverse", "control", "intro"):
        subprocess.run(["blender", "-b", "--factory-startup", "-P", script, "--", folder, kind], check=True)


def bead_frame(folder, kind, f):
    """One render on white, with feathered borders so the soft shadow does not end in a line."""
    im = Image.open(Path(folder) / f"{kind}_{f:03d}.png")
    a = np.asarray(im).astype(float)
    ramp = [np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 36, 0, 1) for n in a.shape[:2]]
    a[..., 3] *= np.outer(*ramp)
    return Image.alpha_composite(Image.new("RGBA", im.size, "white"), Image.fromarray(a.astype("uint8")))


def film_work(kind, frames=31, sub=20, beads=36):
    """Work read off each film, for the same beads as in render_bead_movie.py (same seeds).

    Both films are read in forward time, so film B shows minus the work of the reverse run.
    """
    rng = np.random.default_rng(model.SEEDS[kind])
    paths, run = model.simulate(beads, model.FAST, (frames - 1) * sub, rng, reverse=kind == "reverse", dim=2)
    x, c = paths[:, :, 0], model.center(np.linspace(0, model.FAST, len(paths)), model.FAST)[:, None]
    # U changes from c_k to c_{k+1} while the bead sits still; a reverse run shifts from the later state.
    held = x[1:] if kind == "reverse" else x[:-1]
    steps = 0.5 * (held - c[1:]) ** 2 - 0.5 * (held - c[:-1]) ** 2
    total = np.vstack([np.zeros(beads), np.cumsum(steps, 0)])
    assert np.allclose(total[-1], -run if kind == "reverse" else run)
    return total, x


def work_movie(folder):
    """Films A and B above a running meter of excess work (dF = 0 for this bowl)."""
    films = (("forward", "Film A: beads lag behind", F), ("reverse", "Film B: beads run ahead", R))
    data = {kind: film_work(kind)[0] for kind, _, _ in films}
    count, lim = 31, 9.5
    sub = (len(data["forward"]) - 1) // (count - 1)
    t = np.linspace(0, 1, len(data["forward"]))
    print("mean excess work read off the films:", {k: round(v[-1].mean(), 2) for k, v in data.items()},
          "exact:", round(model.dissipation(model.FAST), 2))
    frames = []
    for f in range(count):
        fig = plt.figure(figsize=(7.2, 5.1), dpi=200, facecolor="white")
        k = f * sub
        for i, (kind, title, color) in enumerate(films):
            ax = fig.add_axes([0.5 * i + 0.01, 0.50, 0.48, 0.44])
            ax.imshow(bead_frame(folder, kind, f), interpolation="lanczos")
            ax.axis("off")
            fig.text(0.5 * i + 0.25, 0.985, title, ha="center", va="top", color=color, fontsize=14)
            ax = fig.add_axes([0.105 + 0.475 * i, 0.105, 0.395, 0.37])
            ax.axhspan(0, lim, color=F, alpha=0.08, lw=0)
            ax.axhspan(-lim, 0, color=R, alpha=0.08, lw=0)
            ax.axhline(0, color=bfs.TEXT, lw=1, ls=(0, (4, 3)))
            w, mean = data[kind], data[kind].mean(1)
            ax.plot(t[:k + 1], w[:k + 1], color=color, lw=0.7, alpha=0.35)
            ax.plot(t[:k + 1], mean[:k + 1], color="white", lw=5)
            ax.plot(t[:k + 1], mean[:k + 1], color=color, lw=3)
            ax.plot(t[k], mean[k], "o", color=color, ms=8, mec="white", mew=1.2, zorder=6, clip_on=False)
            ax.text(0.03, lim * 0.95, "looks forward", color=F, fontsize=12, va="top")
            ax.text(0.03, -lim * 0.95, "looks backward", color=R, fontsize=12, va="bottom")
            if f == count - 1:
                ax.text(0.97, -np.sign(mean[-1]) * lim * 0.5, rf"average: ${mean[-1]:+.1f}$", color=color,
                        fontsize=14, ha="right", va="center")
            ax.set(xlim=(0, 1), ylim=(-lim, lim), xticks=[0, 1], yticks=[-5, 0, 5], xlabel="time in the film")
            ax.set_xticklabels(["start", "end"])
            bfs.clean_axes(ax)
            if i:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(r"excess work $W-\Delta F$")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("pm_excess_work", frames, [900] + [100] * (count - 2) + [2800], count - 1)


def distribution_movie(folder):
    """Films A and B above the distribution of the beads and the one set by the bowl."""
    films = (("forward", "Film A", F), ("reverse", "Film B", R))
    paths = {kind: film_work(kind)[1] for kind, _, _ in films}
    count, sub = 31, 20
    left, right = model.L / 2 - 6.1, model.L / 2 + 6.1       # the camera's horizontal range
    z = np.linspace(left, right, 500)
    bell = lambda m: np.exp(-0.5 * (z - m) ** 2) / np.sqrt(2 * np.pi)
    frames = []
    for f in range(count):
        t = model.FAST * f / (count - 1)
        c = float(model.center(t, model.FAST))
        fig = plt.figure(figsize=(7.2, 4.45), dpi=200, facecolor="white")
        for i, (kind, title, color) in enumerate(films):
            x0, w = 0.5 * i + 0.01, 0.48
            ax = fig.add_axes([x0, 0.445, w, 0.48])
            ax.imshow(bead_frame(folder, kind, f), interpolation="lanczos", aspect="auto")
            ax.axis("off")
            fig.text(x0 + w / 2, 0.985, title, ha="center", va="top", color=color, fontsize=14)
            ax = fig.add_axes([x0, 0.13, w, 0.32])
            rho = bell(c + float(model.mean_lag(t, model.FAST, kind == "reverse")))
            ax.fill_between(z, rho, color=color, alpha=0.28, lw=0)
            ax.plot(z, rho, color=color, lw=2.2)
            ax.plot(z, bell(c), color=bfs.PURPLE_STRONG, lw=1.8, ls=(0, (4, 2.5)))
            ax.plot(paths[kind][f * sub], np.full(paths[kind].shape[1], -0.035), "o", ms=4, color=color,
                    alpha=0.6, mew=0)
            ax.axhline(0, color=bfs.SPINE, lw=0.8)
            ax.set(xlim=(left, right), ylim=(-0.07, 0.46))
            ax.axis("off")
            if f == (0 if kind == "forward" else count - 1):
                ax.text(c + 1.35, 0.33, "same", color=bfs.PURPLE_STRONG, fontsize=13)
        fig.text(0.26, 0.055, r"filled: beads $\rho_k$", ha="center", va="center", fontsize=13, color=bfs.TEXT)
        fig.text(0.74, 0.055, r"dashed: bowl $p_k \propto e^{-\beta U_k}$", ha="center", va="center",
                 fontsize=13, color=bfs.PURPLE_STRONG)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("pm_film_distributions", frames, [1500] + [100] * (count - 2) + [2400], 17)


def bead_movie(name, folder, kinds, titles, colors, still):
    frames = []
    count = len(list(Path(folder).glob(f"{kinds[0]}_*.png")))
    for f in range(count):
        fig = plt.figure(figsize=(7.2, 2.75), dpi=200, facecolor="white")
        for i, (kind, title, color) in enumerate(zip(kinds, titles, colors)):
            ax = fig.add_axes([0.5 * i, 0.09, 0.5, 0.79])
            ax.imshow(bead_frame(folder, kind, f), interpolation="lanczos")
            ax.axis("off")
            fig.text(0.5 * i + 0.25, 0.965, title, ha="center", va="top", color=color, fontsize=14)
        bar = fig.add_axes([0.32, 0.045, 0.36, 0.03])
        bar.axis("off")
        bar.set(xlim=(0, 1), ylim=(-1, 1))
        bar.plot([0, 1], [0, 0], color=bfs.GRID, lw=3, solid_capstyle="round")
        bar.plot([0, f / (count - 1)], [0, 0], color=bfs.PURPLE, lw=3, solid_capstyle="round")
        bar.plot(f / (count - 1), 0, "o", ms=6, color=bfs.PURPLE, clip_on=False)
        frames.append(canvas(fig))
        plt.close(fig)
    animate(name, frames, [900] + [75] * (count - 2) + [1500], still)


def intro_movie(folder, only=None):
    """One bead in a moving bowl (left) and the path of distributions that the bowl traces out (right)."""
    bead, centers = model.intro_bead()
    still, move = model.INTRO_STILL, model.INTRO_MOVE
    z = np.linspace(-3.4, model.L + 3.2, 500)
    lift, tall = 1.0, 5.2                                   # one step up per step of the bowl, height of a curve
    bell = lambda c: tall * np.exp(-0.5 * (z - c) ** 2)
    frames = []
    for f in range(len(bead)) if only is None else only:
        k = max(0, f - still)
        fig = plt.figure(figsize=(7.2, 3.3), dpi=200, facecolor="white")
        ax = fig.add_axes([0.0, 0.10, 0.535, 0.76])
        ax.imshow(bead_frame(folder, "intro", f), interpolation="lanczos")
        ax.axis("off")
        fig.text(0.265, 0.965, "a bead in a moving bowl", ha="center", va="top", fontsize=13, color=bfs.TEXT)
        fig.text(0.775, 0.965, "a path of distributions", ha="center", va="top", fontsize=13, color=bfs.PURPLE_STRONG)
        ax = fig.add_axes([0.575, 0.13, 0.40, 0.76])
        for j in range(move, -1, -1):                       # back to front
            if j > k or (j % 5 and j != k):
                continue
            base, c, now = lift * j, model.L * j / move, j == k
            y = base + bell(c)
            ax.fill_between(z, base, y, color="white", lw=0, zorder=2 * (move - j))
            ax.fill_between(z, base, y, color=bfs.PURPLE, alpha=0.34 if now else 0.10, lw=0, zorder=2 * (move - j))
            ax.plot(z, y, color=bfs.PURPLE_STRONG if now else bfs.PURPLE, lw=2.0 if now else 1.0,
                    alpha=1 if now else 0.55, zorder=2 * (move - j) + 1)
            if j in (0, move):
                ax.text(z[0] - 0.15, base + 0.2, r"$p_0$" if j == 0 else r"$p_K$", ha="right", va="bottom",
                        fontsize=14, color=bfs.PURPLE_STRONG, clip_on=False)
        x = bead[:, 0]
        ax.plot(x[still:f + 1], lift * np.arange(max(0, f + 1 - still)), color="white", lw=4, zorder=90)
        ax.plot(x[still:f + 1], lift * np.arange(max(0, f + 1 - still)), color=F, lw=1.8, zorder=91)
        ax.plot(x[f], lift * k, "o", color=F, ms=9, mec="white", mew=1.3, zorder=92, clip_on=False)
        ax.set(xlim=(z[0], z[-1]), ylim=(-0.8, move + tall + 0.6))
        ax.axis("off")
        fig.text(0.775, 0.035, "position", ha="center", va="bottom", fontsize=11.5, color=bfs.MUTED)
        frames.append(canvas(fig))
        plt.close(fig)
    if only is not None:
        return frames
    animate("pm_intro_bead", frames, [110] * still + [500] + [110] * (move - 1) + [3000], len(frames) - 1)


def movies(folder):
    intro_movie(folder)
    distribution_movie(folder)
    work_movie(folder)
    bead_movie("pm_which_way", folder, ("forward", "reverse"), ("Film A", "Film B"),
               (bfs.TEXT, bfs.TEXT), 20)
    bead_movie("pm_escorted", folder, ("forward", "control"),
               (r"bowl moves, beads lag behind", r"beads are carried with the bowl"), (F, C), 24)


# ---------------------------------------------------------------- static figures

def lag_area(ax, t, ahead, **kw):
    """Fill between the bead and the bowl center: teal while the bead is behind, amber while it is ahead."""
    base = kw.pop("base", 0 * t)
    ax.fill_between(t, base, base + ahead, where=ahead <= 0, interpolate=True, color=F, alpha=0.55, lw=0, **kw)
    ax.fill_between(t, base, base + ahead, where=ahead >= 0, interpolate=True, color=R, alpha=0.65, lw=0, **kw)


def work_area():
    """The work of one run is the speed of the bowl times the signed area between the bead and the bowl center."""
    steps = 600
    paths, work = model.simulate(1, model.FAST, steps, np.random.default_rng(780))
    t, x = np.linspace(0, 1, steps + 1), paths[:, 0, 0]
    c = model.center(t, 1)
    behind = np.append(0, np.cumsum(np.maximum(c - x, 0)[:-1]) / steps)
    ahead = np.append(0, np.cumsum(np.maximum(x - c, 0)[:-1]) / steps)
    total = model.L * (behind - ahead)
    print("work_area: behind", behind[-1], "ahead", ahead[-1], "work", total[-1], "from the energy", work)
    assert abs(total[-1] - work[0]) < 0.02
    count, frames = 61, []
    for k in np.linspace(0, steps, count).astype(int):
        fig = plt.figure(figsize=(7.2, 3.9), dpi=180, facecolor="white")
        fig.patches.append(plt.Rectangle((0.012, 0.875), 0.976, 0.105, transform=fig.transFigure, fc="#F5F2FA", ec="none"))
        at = 0.13
        for text, color, gap in (("$W=$", bfs.TEXT, 0.012), ("speed", bfs.TEXT, 0.010), (r"$\times$", bfs.TEXT, 0.010), ("(", bfs.TEXT, 0.001),
                                 ("area behind", F, 0.010), ("$-$", bfs.TEXT, 0.010), ("area ahead", R, 0.001), (")", bfs.TEXT, 0.012),
                                 (rf"$=\;3\times({behind[k]:.2f}-{ahead[k]:.2f})\;=\;{total[k]:.2f}$", bfs.TEXT, 0)):
            piece = fig.text(at, 0.930 if text == "$-$" else 0.917, text, ha="left", va="baseline", fontsize=14, color=color)
            at = piece.get_window_extent().x1 / fig.bbox.width + gap
        ax = fig.add_axes([0.075, 0.15, 0.50, 0.665])
        ax.plot(t, c, color=bfs.TEXT, lw=1.6, ls=(0, (4, 3)))
        s = slice(0, k + 1)
        lag_area(ax, t[s], (x - c)[s], base=c[s])
        ax.plot(t[s], x[s], color=bfs.TEXT, lw=1.1)
        ax.plot([t[k]] * 2, [x[k], c[k]], color=F if x[k] < c[k] else R, lw=2)
        ax.plot(t[k], x[k], "o", ms=9, color=bfs.TEXT, mec="white", mew=1.2, clip_on=False, zorder=6)
        ax.set(xlim=(0, 1), ylim=(min(x.min(), 0) - 0.25, 3.25), xticks=[0, 1], yticks=[0, model.L], xlabel=r"time $t/T$", ylabel="position")
        ax.set_yticklabels(["$0$", "$L$"])
        ax.text(0.80, 2.82, "bowl center", ha="right", fontsize=12, color=bfs.TEXT)
        bfs.clean_axes(ax)
        ax = fig.add_axes([0.68, 0.15, 0.30, 0.665])
        ax.axhline(0, color=bfs.TEXT, lw=1, ls=(0, (4, 3)))
        ax.plot(t[s], total[s], color=bfs.TEXT, lw=2.4)
        ax.plot(t[k], total[k], "o", ms=8, color=bfs.TEXT, mec="white", mew=1.2, clip_on=False, zorder=6)
        ax.set(xlim=(0, 1), ylim=(total.min() - 0.35, total.max() + 0.35), xticks=[0, 1], xlabel=r"time $t/T$", ylabel="work so far")
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("pm_work_area", frames, [700] + [85] * (count - 2) + [3500], count - 1)


def refinement():
    """Five bead paths: the signed area that gives their work, and the forward/reverse ratio on finer and finer time grids.

    Kernels are Gaussian: forward drift -(x - c) at the start of a step, reversed bead sliding downhill from its end.
    """
    fine, sigma2, n = 2 ** 13, 2.0, 5
    paths, _ = model.simulate(n, model.FAST, fine, np.random.default_rng(FIVE))
    t = np.linspace(0, 1, fine + 1)
    paths, c = paths[:, :, 0], model.center(t, model.FAST)[:, None]
    work = -(model.L * (paths - c)[:-1] / fine).sum(0)                  # int dU/dt dt
    order = np.argsort(-work)
    paths, work = paths[:, order], work[order]
    grids = 2 ** np.arange(1, 11)
    dens, ratio = [], []
    for N in grids:
        x, m = paths[:: fine // N], c[:: fine // N]
        h, dx = 1 / N, np.diff(x, axis=0)
        fwd = -((dx + (x - m)[:-1] * h) ** 2).sum(0) / (2 * sigma2 * h)
        bwd = -((-dx + (x - m)[1:] * h) ** 2).sum(0) / (2 * sigma2 * h)
        start, end = -0.5 * (x[0] - m[0]) ** 2, -0.5 * (x[-1] - m[-1]) ** 2
        dens.append(start - 0.5 * math.log(2 * math.pi) + fwd - N / 2 * math.log(2 * math.pi * sigma2 * h))
        ratio.append(start - end + fwd - bwd)
    dens, ratio = np.array(dens), np.array(ratio)
    print("work", work.round(3), "ratio at N=1024", ratio[-1].round(3))
    print("log density at N=16, 128, 1024:", dens[[3, 6, 9]].round(0))
    fig = plt.figure(figsize=(7.2, 3.9))
    top, low = 0.86, 0.15
    lowest, highest = 1.04 * (paths - c).min(), 1.04 * (paths - c).max()
    step = (top - low) / n
    for i in range(n):
        ax = fig.add_axes([0.05, top - (i + 1) * step, 0.36, step])
        y = (paths - c)[:: fine // 1024, i]
        ax.axhline(0, color=bfs.TEXT, lw=0.9)
        lag_area(ax, t[:: fine // 1024], y)
        ax.plot(t[:: fine // 1024], y, color=bfs.TEXT, lw=0.6)
        ax.set(xlim=(0, 1), ylim=(lowest, highest))
        ax.axis("off")
        ax.patch.set_alpha(0)
        fig.text(0.030, top - (i + 1) * step - step * lowest / (highest - lowest), f"${i + 1}$", ha="center", va="center", fontsize=13, color=bfs.TEXT)
    fig.text(0.05, 0.93, "(a) position relative to the bowl", fontsize=12.5, color=bfs.TEXT, va="center")
    fig.text(0.05, 0.105, "$0$", ha="center", va="center", fontsize=11, color=bfs.MUTED)
    fig.text(0.41, 0.105, "$1$", ha="center", va="center", fontsize=11, color=bfs.MUTED)
    fig.text(0.23, 0.055, r"time $t/T$", ha="center", va="center", fontsize=12, color=bfs.TEXT)
    ax = fig.add_axes([0.50, low, 0.36, top - low])
    ax.axhline(0, color=bfs.TEXT, lw=1, ls=(0, (4, 3)))
    for i in range(n):
        color = F if work[i] > 0 else R
        ax.plot(grids, ratio[:, i], "o-", ms=3.6, lw=1.5, color=color)
        ax.plot([1300, 2600], [work[i]] * 2, color=bfs.TEXT, lw=3, solid_capstyle="butt")
        ax.text(3100, work[i], rf"${i + 1}$: $W={work[i]:.1f}$", ha="left", va="center", fontsize=12, color=bfs.TEXT)
    ax.set_xscale("log", base=2)
    ax.set(xlabel="number of steps", xticks=[2, 16, 128, 1024], xlim=(1.6, 2700))
    ax.set_xticklabels(["$2$", "$16$", "$128$", "$1024$"])
    ax.minorticks_off()
    bfs.clean_axes(ax)
    fig.text(0.50, 0.93, r"(b) log ratio $\ln \mathcal{P}_F/\mathcal{P}_R$", fontsize=12.5, color=bfs.TEXT, va="center")
    save(fig, "pm_refinement")


def path_ensembles():
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True, layout="constrained")
    for ax, steps, name in zip(axes, (model.FAST_STEPS, model.SLOW_STEPS), ("fast", "slow")):
        k, keep = np.arange(steps + 1), max(1, steps // 200)
        lag, work = model.chain_lag(steps)
        c = model.L * k / steps
        print(name, f"mean work {work:.3f}, mean distance during a shift {work / model.L:.4f}")
        for reverse, color in ((False, F), (True, R)):
            paths, _ = model.chain(22, steps, rng, reverse=reverse)
            ax.plot(k[::keep], paths[::keep], color=color, lw=0.5, alpha=0.28)
        for mean, color in ((c - lag, F), (c + lag[::-1], R)):
            ax.fill_between(k, c, mean, color=color, alpha=0.38, lw=0)
            ax.plot(k, mean, color="white", lw=3.4)
            ax.plot(k, mean, color=color, lw=2.4)
        ax.plot(k, c, color=bfs.TEXT, lw=1.3, ls=(0, (4, 3)))
        ax.set(xlim=(0, steps), ylim=(-3, 6.2), xticks=[0, steps], yticks=[0, model.L],
               title=rf"{name}: $K={steps}$ steps", xlabel=r"step $k$")
        ax.set_yticklabels(["$0$", "$L$"])
        bfs.clean_axes(ax)
    axes[0].set_ylabel("position")
    axes[0].text(1.5, 5.3, "reversed film: ahead", color=R, fontsize=11)
    axes[0].text(29, -2.5, "forward film: behind", color=F, fontsize=11, ha="right")
    axes[1].text(582, -2.5, "dashed: bowl center", color=bfs.TEXT, fontsize=11, ha="right")
    save(fig, "pm_path_ensembles")


FIVE = 48                                                   # five runs with well separated work, one negative
A, LAMS = 3.0, np.append(np.linspace(0, 6, 100), np.inf)      # the event x > 3, and K = 100 penalties


def short(x):
    return np.maximum(A - x, 0)


def ais(n, rng, step=0.5):
    """AIS from N(0, 1) to N(0, 1) restricted to x > A through N(0, 1) exp(-lam * short(x)).

    Returns paths (K + 1, n) and log weights (K + 1, n). At lam = inf, runs below A stay put with weight 0.
    """
    x, logw = rng.standard_normal(n), np.zeros(n)
    xs, ws = [x], [logw]
    for old, lam in zip(LAMS[:-1], LAMS[1:]):
        hard = np.isinf(lam)
        logw = np.where(x > A, logw, -np.inf) if hard else logw - (lam - old) * short(x)
        y = x + step * rng.standard_normal(n)
        with np.errstate(invalid="ignore"):
            gain = 0.5 * (x ** 2 - y ** 2) + (0 if hard else lam * (short(x) - short(y)))
        ok = np.log(rng.random(n)) < gain
        x = np.where(ok & (y > A) & (x > A) if hard else ok, y, x)
        xs.append(x)
        ws.append(logw)
    return np.array(xs), np.array(ws)


def tail(x):
    """Density of N(0, 1) given x > A."""
    p = 0.5 * math.erfc(A / math.sqrt(2))
    return np.where(x > A, np.exp(-0.5 * x ** 2) / math.sqrt(2 * math.pi) / p, 0)


def ais_bridge():
    """Why intermediates help: the Gaussian and the event x > 3, directly and through growing penalties."""
    rng = np.random.default_rng(4)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), layout="constrained")
    x = np.linspace(-3.4, 5.4, 1761)
    curve = lambda lam: np.exp(-0.5 * x ** 2 - lam * short(x))
    for ax, lams, title in ((axes[0], [], "(a) in one jump"),
                            (axes[1], [1, 2, 6], "(b) through a growing penalty")):
        for lam in lams:
            y = curve(lam)
            ax.plot(x, y / y.max(), color=bfs.MUTED, lw=1.0, alpha=0.75)
        for y, color in ((curve(0), F), (np.where(x > A, curve(0), 0), bfs.PURPLE)):
            ax.fill_between(x, y / y.max(), color=color, alpha=0.20, lw=0)
            ax.plot(x, y / y.max(), color=color, lw=2.0, zorder=3)
        ax.text(-1.2, 0.80, r"$p_0$", color=F, ha="right", fontsize=12)
        ax.text(3.45, 0.80, r"$p_K$", color=bfs.PURPLE_STRONG, ha="left", fontsize=12)
        ax.set(xlim=(-3.4, 5.4), ylim=(-0.12, 1.22), xticks=[0, A], title=title, xlabel="$x$")
        ax.set_xticklabels(["$0$", "$3$"])
        bare(ax)
        ax.spines["bottom"].set_position(("data", -0.12))
    for px, label in ((0.86, r"$\lambda=1$"), (2, "$2$"), (2.98, "$6$")):
        axes[1].text(px, 1.04, label, ha="center", color=bfs.MUTED, fontsize=10)
    draws = rng.standard_normal(60)
    print(f"largest of 60 draws: {draws.max():.2f}")
    axes[0].scatter(draws, -0.057 + 0.03 * rng.uniform(-1, 1, 60), s=13, color=F, alpha=0.55, lw=0, zorder=4)
    save(fig, "pm_ais_bridge")


def ais_paths():
    p = 0.5 * math.erfc(A / math.sqrt(2))
    xs, ws = ais(200000, np.random.default_rng(0))
    w = np.exp(ws[-1])
    print(f"P(x>3)={p:.6f} (1 in {1 / p:.0f}); AIS {w.mean():.6f}, relative std per run {w.std() / w.mean():.2f} "
          f"(counting {math.sqrt(1 / p - 1):.1f}); end above 3: {(xs[-1] > A).mean():.3f}; "
          f"mean end {xs[-1].mean():.3f}, weighted {np.average(xs[-1], weights=w):.3f}, exact {math.exp(-A * A / 2) / math.sqrt(2 * math.pi) / p:.3f}")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.0), sharey=True, layout="constrained",
                             gridspec_kw=dict(width_ratios=[2.6, 1, 1]))
    ax, k = axes[0], np.arange(len(LAMS))
    few, wf = ais(24, np.random.default_rng(5))
    share = np.exp(wf[-1])
    share /= share.max()
    for i in np.argsort(share):
        ax.plot(k, few[:, i], color=bfs.PURPLE if share[i] else bfs.NEUTRAL, lw=0.7 + 1.9 * share[i],
                alpha=0.35 + 0.55 * share[i] if share[i] else 0.45, solid_joinstyle="round")
        ax.plot(k[-1] + 2.5, few[-1, i], "o", ms=2 + 6 * math.sqrt(share[i]), mew=0, clip_on=False, zorder=5,
                color=bfs.PURPLE if share[i] else bfs.NEUTRAL)
    ax.set(xlim=(0, 104), ylim=(-3, 5), xticks=[0, 100], yticks=[0, A], xlabel="step $k$", ylabel="$x$",
           title="24 runs, thicker = larger weight")
    y = np.linspace(-3, 5, 1601)
    bins = np.linspace(-3, 5, 65)
    for ax, weights, color, title in ((axes[1], None, bfs.MUTED, "unweighted"), (axes[2], w, bfs.PURPLE, "weighted")):
        ax.hist(xs[-1], bins=bins, weights=weights, density=True, orientation="horizontal", color=color, alpha=0.32, lw=0)
        ax.plot(tail(y), y, color=bfs.PURPLE_STRONG, lw=1.5)
        ax.set(xlim=(0, 3.5), xticks=[], title=title)
        ax.set_xlabel("last step")
    for ax in axes:
        bfs.clean_axes(ax)
        ax.axhline(A, color=bfs.TEXT, lw=1.0, ls=(0, (4, 3)), zorder=1)
    save(fig, "pm_ais_paths")


def shift_relax():
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), layout="constrained")
    x = np.linspace(-2.4, 4.0, 300)
    U = lambda z, c: 0.5 * (z - c) ** 2
    x0, x1, c0, c1 = -0.5, 0.75, 0.0, 1.5
    up = 0.13
    for ax, title in zip(axes, (r"start at $\mathbf{x}_k$", r"shift: work", r"relax: heat")):
        bfs.clean_axes(ax)
        for s in ("left", "bottom"):
            ax.spines[s].set_visible(False)
        ax.set(xlim=(-2.5, 4.1), ylim=(-0.75, 3.3), xticks=[], yticks=[], title=title)
    old = dict(color=bfs.PURPLE, lw=2.0)
    ghost = dict(color=bfs.SPINE, lw=1.4, ls=(0, (4, 3)))
    ball = lambda ax, z, c, **k: ax.plot(z, U(z, c) + up, "o", ms=11, **{"color": F, "zorder": 6, **k})
    axes[0].plot(x, U(x, c0), **old)
    ball(axes[0], x0, c0)
    axes[1].plot(x, U(x, c0), **ghost)
    axes[1].plot(x, U(x, c1), **old)
    ball(axes[1], x0, c0, alpha=0.3)
    arrow(axes[1], (x0, U(x0, c0) + 0.42), (x0, U(x0, c1) - 0.1), bfs.TEXT, 1.8)
    ball(axes[1], x0, c1)
    axes[2].plot(x, U(x, c1), **old)
    ball(axes[2], x0, c1, alpha=0.3)
    z = np.linspace(x0 + 0.18, x1 - 0.1, 40)
    axes[2].plot(z, U(z, c1) + 0.42 + 0.07 * np.sin(np.linspace(0, 6 * np.pi, 40)), color=bfs.TEXT, lw=1.5)
    ball(axes[2], x1, c1)
    for ax, c, lab in ((axes[0], c0, r"$U_k$"), (axes[1], c1, r"$U_{k+1}$"), (axes[2], c1, r"$U_{k+1}$")):
        ax.text(c, -0.18, lab, ha="center", va="top", color=bfs.PURPLE_STRONG)
    save(fig, "pm_shift_relax")


def work():
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.85), layout="constrained")
    for ax, steps, name in zip(axes, (model.FAST_STEPS, model.SLOW_STEPS), ("fast", "slow")):
        n = 40000
        d = model.chain_lag(steps)[1]
        s = np.sqrt(2 * d)
        _, wf = model.chain(n, steps, rng)
        _, wr = model.chain(n, steps, rng, reverse=True)
        print(f"K={steps}: exact <W>={d:.3f} Var={2 * d:.3f}; forward {wf.mean():.3f} {wf.var():.3f}, "
              f"reverse {wr.mean():.3f}; mean e^-W={np.exp(-wf).mean():.3f}; P(W<dF)={(wf < 0).mean():.3f}")
        lim = d + 3.6 * s
        w = np.linspace(-lim, lim, 500)
        pdf = lambda m: np.exp(-0.5 * ((w - m) / s) ** 2) / (s * np.sqrt(2 * np.pi))
        bins = np.linspace(-lim, lim, 56)
        for data, m, color in ((wf, d, F), (-wr, -d, R)):
            ax.hist(data, bins=bins, density=True, color=color, alpha=0.22, lw=0)
            ax.plot(w, pdf(m), color=color, lw=2)
        top = pdf(d).max()
        ax.plot([0, 0], [0, top * 1.12], color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)))
        ax.text(0, top * 1.15, r"$\Delta F$", ha="center", va="bottom", fontsize=11.5)
        ax.set(ylim=(0, top * 1.42), xlabel=r"work $W-\Delta F$", title=rf"{name}: $K={steps}$ steps")
        bare(ax)
        ax.text(d + 0.9 * s, top * 0.86, r"$P_F(W)$", color=F, ha="left")
        ax.text(-d - 0.9 * s, top * 0.86, r"$P_R(-W)$", color=R, ha="right")
    save(fig, "pm_work_distributions")


# ---------------------------------------------------------------- diffusion movie

def spiral():
    """Two-arm spiral as an equal mixture of small Gaussians: means and shared std."""
    a = np.sqrt(np.linspace(0.06, 1, 70)) * 2.6 * np.pi
    arm = np.stack([a * np.cos(a), a * np.sin(a)], 1) / (2.6 * np.pi) * 2.1
    return np.concatenate([arm, -arm]), 0.07


def mixture(x, t, means, std):
    """log density and score of the mixture after noising with dx = -x dt + sqrt(2) dw."""
    m, v = np.exp(-t) * means, np.exp(-2 * t) * std**2 + 1 - np.exp(-2 * t)
    diff = m[None] - x[:, None]
    e = -0.5 * (diff**2).sum(-1) / v
    top = e.max(1, keepdims=True)
    p = np.exp(e - top)
    logp = top[:, 0] + np.log(p.mean(1)) - np.log(2 * np.pi * v)
    return logp, ((p / p.sum(1, keepdims=True))[..., None] * diff).sum(1) / v


def diffusion():
    rng = np.random.default_rng(4)
    means, std = spiral()
    blur = 0.21                                    # the poor model only knows a blurred spiral
    T, n = 3.0, 2000
    # Time grid: fine near the data, where the score is large.
    ts = np.concatenate([[0], np.geomspace(4e-4, T, 420)])
    data = lambda k: means[rng.integers(len(means), size=k)] + std * rng.standard_normal((k, 2))
    x = data(n)
    film = [x]
    for t0, t1 in zip(ts[:-1], ts[1:]):
        e = np.exp(-(t1 - t0))
        x = e * x + np.sqrt(1 - e * e) * rng.standard_normal(x.shape)
        film.append(x)
    runs = {"film": np.array(film)}
    for key, sd in (("exact", std), ("poor", blur)):
        x = rng.standard_normal((n, 2))
        out = [x]
        for t0, t1 in zip(ts[:-1][::-1], ts[1:][::-1]):
            h = t1 - t0
            s = mixture(x, t1, means, sd)[1]
            # Exponential integrator for the linear part, frozen score.
            x = np.exp(h) * x + 2 * np.expm1(h) * s + np.sqrt(np.expm1(2 * h)) * rng.standard_normal(x.shape)
            out.append(x)
        runs[key] = np.array(out[::-1])
    # Path KL = KL(p_T || N) + int E|s - grad log p|^2 dt, against KL(data || model marginal).
    m = 20000
    x0 = data(m)
    grid = np.concatenate([[0], np.geomspace(1e-5, T, 160)])
    gap = []
    for t in grid:
        xt = np.exp(-t) * x0 + np.sqrt(-np.expm1(-2 * t)) * rng.standard_normal(x0.shape)
        gap.append(((mixture(xt, t, means, std)[1] - mixture(xt, t, means, blur)[1]) ** 2).sum(1).mean())
    prior = (mixture(xt, T, means, std)[0] + 0.5 * (xt**2).sum(1) + np.log(2 * np.pi)).mean()
    kl = prior + np.trapezoid(gap, grid)
    direct = (mixture(x0, 0, means, std)[0] - mixture(x0, 0, means, blur)[0]).mean()
    print(f"diffusion: KL(p_T||prior)={prior:.4f}, path KL={kl:.3f}, KL(p_0||p_model)={direct:.3f}")

    # Frames equally spaced in log-SNR-like time so the shape forms gradually.
    count = 52
    u = np.linspace(0, 1, count)
    when = T * (1 - u) ** 3
    index = [int(np.argmin(np.abs(ts - w))) for w in when]
    titles = ("noising process, in reverse", r"exact score", r"blurred score")
    colors = (F, bfs.PURPLE, bfs.ROSE)
    notes = (r"$\mathcal{P}_F$", r"$\mathrm{KL}\approx 0$", rf"$\mathrm{{KL}}\approx {kl:.1f}$")
    frames = []
    for f, i in enumerate(index):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.95), dpi=200, facecolor="white")
        fig.subplots_adjust(0.005, 0.13, 0.995, 0.88, wspace=0.03)
        for ax, key, title, color, note in zip(axes, runs, titles, colors, notes):
            ax.set(xlim=(-3, 3), ylim=(-3, 3), aspect="equal")
            ax.axis("off")
            for back in range(3, 0, -1):               # fading trail
                if f - back >= 0:
                    j = index[f - back]
                    ax.scatter(*runs[key][j].T, s=2.2, color=color, alpha=0.07, lw=0)
            ax.scatter(*runs[key][i].T, s=9, color=color, alpha=0.10, lw=0)
            ax.scatter(*runs[key][i].T, s=2.6, color=color, alpha=0.75, lw=0)
            ax.set_title(title, color=color, fontsize=11.5, pad=4)
            ax.text(0.5, -0.02, note, transform=ax.transAxes, ha="center", va="top", fontsize=12, color=color)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("pm_diffusion_reverse", frames, [600] + [70] * (count - 2) + [2200], count - 1)


FIGURES = dict(area=work_area, refinement=refinement, ais_bridge=ais_bridge, ais_paths=ais_paths, paths=path_ensembles, shift=shift_relax, work=work, diffusion=diffusion)

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--render"]:
        render(args[1])
    elif args[:1] == ["--movies"]:
        movies(args[1])
    else:
        for key in args or FIGURES:
            FIGURES[key]()
