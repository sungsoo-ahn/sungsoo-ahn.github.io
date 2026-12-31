"""Generate the figures of the Ito calculus post.

    uv run python scripts/generate_ito_figures.py [NAME ...]          # 2D figures (all by default)
    uv run python scripts/generate_ito_figures.py --renders DIR       # compose the 3D figures

DIR holds the images written by
    blender -b --factory-startup -P scripts/render_ito.py -- DIR bowl
    blender -b --factory-startup -P scripts/render_ito.py -- DIR surfaces

Needs a LaTeX installation (usetex). Text is exported as outlines. Colors: purple for the
function phi, amber for the slope term, teal for the curvature term that Ito's lemma adds.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle

import blog_figure_style as bfs
import ito_model as model
from generate_fokker_planck_figures import OUT, WIDTH, animate, arrow, bare, canvas, feathered, save


def brownian(n, seed, T=1.0):
    steps = np.sqrt(T / n) * np.random.default_rng(seed).standard_normal(n)
    return np.r_[0.0, np.cumsum(steps)]


# ---------------------------------------------------------------- 3D figures

def bowl_movie(folder):
    files = sorted(Path(folder).glob("bowl_*.png"))
    assert len(files) == model.FRAMES
    times = np.linspace(0, model.T_END, model.FRAMES)
    height = model.mean_height(model.bead_paths())
    frames = []
    for i, f in enumerate(files):
        fig = plt.figure(figsize=(7, 3.35), dpi=200, facecolor="white")
        ax = fig.add_axes([0, 0, 0.585, 1])
        ax.imshow(feathered(f, 0.05))
        ax.axis("off")
        ax.set_anchor("W")
        ax = fig.add_axes([0.665, 0.19, 0.305, 0.62])
        ax.plot(times, 2 * times, color=bfs.PURPLE, lw=1.8, ls=(0, (5, 2.5)))
        ax.plot(times, 0 * times, color=bfs.MUTED, lw=2.2, ls=(0, (2, 1.5)))
        ax.plot(times[:i + 1], height[:i + 1], color="#D08A1E", lw=2.6)
        ax.plot(times[i], height[i], "o", color="#D08A1E", ms=7, mec="white", mew=1, zorder=6, clip_on=False)
        bfs.style_axis(ax, r"time $t$")
        ax.margins(0)
        ax.set(xlim=(0, model.T_END), ylim=(-0.09, 1.12), xticks=[0, 0.25, 0.5], yticks=[0, 0.5, 1])
        ax.set_title("mean height of the beads", loc="left", color=bfs.AMBER, fontsize=12.5)
        ax.text(0.29, 0.70, r"$2t$", color=bfs.PURPLE_STRONG, fontsize=14, ha="right")
        ax.text(0.49, 0.075, "without curvature", color=bfs.MUTED, fontsize=12, ha="right")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ito_bowl", frames, [900] + [80] * (len(frames) - 2) + [2400], len(frames) - 1)


def surfaces(folder):
    fig = plt.figure(figsize=(7, 3.05), dpi=230, facecolor="white")
    cases = (("bowl", "(a) Bowl", "all kicks go up", r"$\nabla^2\varphi>0$: the average rises", bfs.TEAL),
             ("saddle", "(b) Saddle", "as many up as down", r"$\nabla^2\varphi=0$: no change", bfs.MUTED),
             ("hill", "(c) Hill", "all kicks go down", r"$\nabla^2\varphi<0$: the average falls", bfs.RED))
    for i, (name, title, first, second, color) in enumerate(cases):
        ax = fig.add_axes([i / 3, 0.20, 1 / 3, 0.70])
        ax.imshow(feathered(Path(folder) / f"surface_{name}.png", 0.16))
        ax.axis("off")
        mid = (i + 0.5) / 3
        fig.text(mid, 0.945, title, ha="center", va="center", fontsize=13)
        fig.text(mid, 0.155, first, ha="center", va="center", fontsize=12, color=color)
        fig.text(mid, 0.065, second, ha="center", va="center", fontsize=12, color=color)
    canvas(fig).convert("RGB").save(OUT / "ito_surfaces.webp", quality=90)
    plt.close(fig)


# ---------------------------------------------------------------- 2D figures

def sde():
    """Drift alone, noise alone, and both, from the same starting point."""
    n, T, x0, count = 1500, 2.0, 2.0, 6
    t, dt = np.linspace(0, T, n + 1), T / n
    # A handful of paths can lean to one side by chance; use a sample that spreads evenly.
    for seed in range(5000):
        dw = np.sqrt(dt) * np.random.default_rng(seed).standard_normal((n, count))
        w = np.cumsum(dw, axis=0)
        ends = np.sort(w[-1])
        if (np.abs(w.mean(1)).max() < 0.35 and np.abs(w).max() < 2.7 and np.diff(ends).min() > 0.3
                and 1.1 < w[-1].std() < 1.7):
            break
    else:
        raise RuntimeError("no balanced sample found")
    print("sde: seed", seed, "ends", ends.round(2))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.55), layout="constrained", sharey=True)
    cases = ((1, 0, "(a) Drift only", r"$dx = f\,dt$"), (0, 1, "(b) Noise only", r"$dx = dw$"),
             (1, 1, "(c) Both", r"$dx = f\,dt + dw$"))
    for ax, (f, g, title, formula) in zip(axes, cases):
        x = np.full((n + 1, count), x0)
        for k in range(n):
            x[k + 1] = x[k] - 2 * f * x[k] * dt + g * dw[k]
        ax.plot([0, T], [0, 0], color=bfs.SPINE, lw=0.8)
        if g:
            ax.plot(t, x, color=bfs.TEAL, lw=0.9, alpha=0.75)
        if f:
            ax.plot(t, x0 * np.exp(-2 * t), color=bfs.AMBER, lw=2.6, zorder=5)
        ax.plot(0, x0, "o", color=bfs.TEXT, ms=5.5, zorder=6, clip_on=False)
        bfs.style_axis(ax, r"time $t$", r"$x$" if ax is axes[0] else "")
        ax.margins(0)
        ax.set(xlim=(0, T), ylim=(-1.2, 6.1), xticks=[0, 1, 2], yticks=[0, 2, 4])
        ax.set_title(title, loc="left")
        ax.text(0.95, 0.97, formula, transform=ax.transAxes, ha="right", va="top", color=bfs.TEXT, fontsize=12)
        print(f"sde {title}: range {x.min():.2f} to {x.max():.2f}")
    save(fig, "ito_sde")


def typical_path(fine, counts):
    """A path whose squared steps are typical at every step count (their total fluctuates by sqrt(2/n))."""
    for seed in range(1000):
        w = brownian(fine, seed)
        totals = np.array([np.sum(np.diff(w[::fine // n]) ** 2) for n in counts])
        if np.all(np.abs(totals - 1) < 0.8 * np.sqrt(2 / np.array(counts))) and abs(totals[0] - 1) > 0.15:
            return w
    raise RuntimeError("no path found")


def squares():
    """Squared steps stacked as blocks: the stack vanishes for a smooth path and keeps its height for w."""
    fine = 2**14
    t = np.linspace(0, 1, fine + 1)
    counts = (8, 32, 128, 1024)
    w = typical_path(fine, counts)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.8), layout="constrained", sharey=True)
    cases = ((np.sin(np.pi * t / 2), "(a) Smooth path: the stack vanishes"), (w, "(b) Brownian path: it stays"))
    for ax, (path, title) in zip(axes, cases):
        ax.plot([-0.55, 3.55], [1, 1], color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)), zorder=5)
        for i, n in enumerate(counts):
            blocks = np.diff(path[::fine // n]) ** 2
            total = blocks.sum()
            print(f"squares {title[:10]} n={n}: total {total:.4f}")
            if n <= 128:
                base = np.r_[0, np.cumsum(blocks)[:-1]]
                shades = [("#8FCBC5", "#5FB3AB")[k % 2] for k in range(n)]
                ax.bar(np.full(n, i), blocks, bottom=base, width=0.62, color=shades, lw=0)
            else:
                ax.bar(i, total, width=0.62, color="#77BFB8", lw=0)
            ax.bar(i, total, width=0.62, fc="none", ec=bfs.TEAL, lw=1.3)
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(-0.55, 3.55), ylim=(0, 1.32), xlabel="number of steps")
        ax.set_xticks(range(4), [str(n) for n in counts])
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="left")
    axes[0].text(3.5, 1.04, "elapsed time $=1$", ha="right", va="bottom", fontsize=11.5)
    axes[0].text(0.42, 0.13, "sum of squared steps", ha="left", va="center", color=bfs.TEAL, fontsize=11.5)
    save(fig, "ito_squares")


def split():
    """phi(w) - phi(0) for phi = 2x^2 + x + 1 along one path: slope parts plus twice the squared kicks."""
    n, a, b = 4000, 2, 1
    t = np.linspace(0, 1, n + 1)
    # A path on which phi both rises and falls, and whose slope parts go clearly below zero.
    for seed in range(20000):
        w = brownian(n, seed)
        first = np.r_[0, np.cumsum((2 * a * w[:-1] + b) * np.diff(w))]
        whole = a * w**2 + b * w
        if 2.2 < whole.max() < 3.2 and 0.9 < whole[-1] < 1.8 and -1.6 < first.min() < -0.5 and first.max() > 1.2 and first[-1] < -0.2:
            break
    else:
        raise RuntimeError("no path found")
    second = np.r_[0, np.cumsum(a * np.diff(w) ** 2)]
    assert np.allclose(whole, first + second)
    print(f"split: seed {seed}, {whole[-1]:.3f} = {first[-1]:.3f} + {second[-1]:.3f}, first min {first.min():.2f}")
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.95), sharey=True)
    fig.subplots_adjust(left=0.055, right=0.985, bottom=0.18, top=0.72, wspace=0.27)
    cases = ((whole, r"$\varphi(w(t))-\varphi(0)$", "total change", bfs.PURPLE),
             (first, r"$\sum_k (4w_k+1)\,\Delta w_k$", "slope parts", "#D08A1E"),
             (second, r"$\sum_k 2\,\Delta w_k^2$", "squared kicks", bfs.TEAL))
    for ax, (y, title, name, color) in zip(axes, cases):
        ax.axhline(0, color=bfs.SPINE, lw=0.9, zorder=0)
        ax.fill_between(t, y, color=color, alpha=0.16, lw=0)
        ax.plot(t, y, color=color, lw=1.6)
        bfs.style_axis(ax, r"time $t$")
        ax.margins(0)
        ax.set(xlim=(0, 1), ylim=(-1.75, 3.3), xticks=[0, 0.5, 1], yticks=[-1, 0, 1, 2, 3])
        ax.text(0.5, 1.12, title, transform=ax.transAxes, ha="center", va="center", fontsize=13)
        ax.text(0.5, 1.31, name, transform=ax.transAxes, ha="center", va="center", fontsize=12, color=color)
    for left, right, sign in ((axes[0], axes[1], "$=$"), (axes[1], axes[2], "$+$")):
        x = (left.get_position().x1 + right.get_position().x0) / 2
        fig.text(x, 0.72 + 0.12 * 0.54, sign, ha="center", va="center", fontsize=19)
    save(fig, "ito_split")


def kick_axes(ax, xlim, title, height_label=True):
    """Position on the horizontal axis, height phi on the vertical axis, with the three positions of the example."""
    bfs.clean_axes(ax)
    ax.margins(0)
    ax.set(xlim=xlim, ylim=(-1.75, 4.5))
    ax.set_yticks(range(-1, 5), [f"${v}$" for v in range(-1, 5)])
    ax.grid(axis="y", color=bfs.SPINE, lw=0.5, alpha=0.55)
    ax.set_axisbelow(True)
    ax.set_xticks([0, 1, 2], ["$0$\nleft kick", "$1$\nstart", "$2$\nright kick"])
    ax.tick_params(length=0)
    ax.set_xlabel("position $x$")
    if height_label:
        ax.set_ylabel(r"height $\varphi$")
    ax.set_title(title, loc="left")


BACKED = dict(boxstyle="square,pad=0.08", fc="white", ec="none")            # keeps labels clear of grid lines


def step():
    """Two opposite kicks on phi = x^2 from x_k = 1: the first-order parts cancel, the second-order parts add."""
    phi = lambda z: z**2
    line = lambda z: 1 + 2 * (z - 1)
    first, second = line(2) - 1, phi(2) - line(2)
    assert (first, second) == (2, 1) and (line(0) - 1, phi(0) - line(0)) == (-2, 1)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDTH, 3.85), layout="constrained", width_ratios=(1.35, 1))
    x = np.linspace(-0.45, 2.1, 200)
    ax.plot(x, phi(x), color=bfs.PURPLE, lw=2.2)
    ax.plot([-0.2, 2.1], [line(-0.2), line(2.1)], color=bfs.AMBER, lw=1.4, ls=(0, (4, 3)))
    ax.plot([0, 2], [1, 1], color=bfs.MUTED, lw=1, ls=(0, (2, 2)))
    arrow(ax, (2, 1), (2, 3), bfs.AMBER, 2.6)
    arrow(ax, (2, 3), (2, 4), bfs.TEAL, 2.6)
    arrow(ax, (-0.05, 1), (-0.05, -1), bfs.AMBER, 2.6)                 # side by side, because they overlap
    arrow(ax, (0.05, -1), (0.05, 0), bfs.TEAL, 2.6)
    ax.plot(1, 1, "o", color=bfs.TEXT, ms=6.5, zorder=7)
    ax.plot([0, 2], [0, 4], "o", mfc="white", mec=bfs.TEXT, mew=1.6, ms=6.5, zorder=7, ls="none")
    for px, py, label, color, ha in ((2.12, 2, "$+2$", bfs.AMBER, "left"), (2.12, 3.45, "$+1$", bfs.TEAL, "left"),
                                     (-0.17, 0.62, "$-2$", bfs.AMBER, "right"), (0.24, -1.22, "$+1$", bfs.TEAL, "left"),
                                     (1.86, 4.12, r"$\varphi(2)=4$", bfs.TEXT, "right"), (-0.2, -0.32, r"$\varphi(0)=0$", bfs.TEXT, "right"),
                                     (0.98, 1.42, r"$\varphi(1)=1$", bfs.TEXT, "right")):
        ax.text(px, py, label, color=color, ha=ha, va="center", fontsize=13, bbox=BACKED, zorder=3)
    ax.text(0.74, 0.22, "tangent", color=bfs.AMBER, ha="left", va="center", fontsize=11.5)
    kick_axes(ax, (-1.05, 2.6), r"(a) Two kicks on $\varphi=x^2$")

    # The same four arrows, sorted by order and drawn from a common zero.
    for left, size, signs, color, name, term, total in (
            (0, first, (1, -1), bfs.AMBER, "first order", r"$\varphi'\,\Delta x$", "$2-2=0$"),
            (2.1, second, (1, 1), bfs.TEAL, "second order", r"$\frac{1}{2}\varphi''\,\Delta x^2$", "$1+1=2$")):
        mid = left + 0.5
        bx.plot([left - 0.35, left + 1.35], [1, 1], color=bfs.MUTED, lw=1, ls=(0, (2, 2)))
        for px, sign, kick in zip((left + 0.05, left + 0.95), signs, ("right", "left")):
            arrow(bx, (px, 1), (px, 1 + sign * size), color, 2.6)
            bx.text(px, 1 - 0.13 * sign, kick, ha="center", va="top" if sign > 0 else "bottom", fontsize=11, color=bfs.MUTED)
            bx.text(px, 1 + sign * (size + 0.1), f"${'+' if sign > 0 else '-'}{size}$", ha="center", va="bottom" if sign > 0 else "top",
                    fontsize=12.5, color=color)
        bx.text(mid, 4.35, name, ha="center", va="center", fontsize=12, color=color)
        bx.text(mid, 3.8, term, ha="center", va="center", fontsize=13, color=color)
        bx.text(mid, -1.85, total, ha="center", va="center", fontsize=13.5, color=color)
        bx.text(mid, -2.35, "cancel" if signs[1] < 0 else "add up", ha="center", va="center", fontsize=12, color=color)
    bx.axis("off")
    bx.set(xlim=(-0.45, 3.55), ylim=(-2.6, 4.5))
    bx.set_title("(b) The four changes", loc="left")
    save(fig, "ito_step")


def midpoint():
    """The average of the two kicks is the midpoint of the line joining their end points."""
    phi = lambda z: z**2
    line = lambda z: 1 + 2 * (z - 1)
    x = np.linspace(-0.45, 2.1, 200)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.85), layout="constrained", sharey=True)
    for ax, ends, color, title in ((axes[0], line, bfs.AMBER, "(a) First order only"), (axes[1], phi, bfs.TEAL, "(b) With second order")):
        left, right = ends(0), ends(2)
        middle = (left + right) / 2
        ax.plot(x, phi(x), color=bfs.PURPLE, lw=2.2, alpha=0.3 if ends is line else 1)
        if ends is line:
            labels = [(2.16, 2.95, "$1+2=3$", color, "left"), (0.2, -1.05, "$1-2=-1$", color, "left"), (1.14, 0.72, r"$\varphi(1)=1$", bfs.TEXT, "left")]
        else:
            ax.plot([0, 2], [line(0), line(2)], color=bfs.AMBER, lw=1.4, ls=(0, (4, 3)))
            for z in (0, 1, 2):
                arrow(ax, (z, line(z)), (z, line(z) + 1), bfs.TEAL, 2.6)
            ax.plot(1, 1, "o", color=bfs.TEXT, ms=6.5, zorder=8)
            labels = [(2.16, 4.0, r"$\varphi(2)=4$", color, "left"), (-0.16, -0.27, r"$\varphi(0)=0$", color, "right"), (1.14, 0.72, r"$\varphi(1)=1$", bfs.TEXT, "left"),
                      (-0.13, -0.75, "$+1$", color, "right"), (2.13, 3.45, "$+1$", color, "left")]
        for dy, words in ((1.66, "average height"), (1.13, rf"$\frac{{{left:g}+{right:g}}}{{2}}={middle:g}$"),
                          (0.6, "no change" if middle == 1 else "start $+1$")):
            labels.append((0.8, middle + dy, words, color, "right"))
        for px, py, label, ink, ha in labels:
            ax.text(px, py, label, color=ink, ha=ha, va="center", fontsize=12, bbox=BACKED, zorder=2)
        ax.plot([0, 2], [left, right], color=color, lw=2.0, zorder=4)
        ax.plot([0, 2], [left, right], "o", mfc="white", mec=color, mew=1.7, ms=6.5, zorder=8, ls="none")
        ax.plot(1, middle, "D", mfc=color, mec="white", mew=1.0, ms=8.5, zorder=9)
        kick_axes(ax, (-1.25, 3.25), title, height_label=ends is line)
    save(fig, "ito_midpoint")


def gap():
    """One path of phi = exp(w): slope terms alone fall behind; the curvature term closes the gap."""
    n, T = 4000, 1.0
    w = brownian(n, 26, T)
    t = np.linspace(0, T, n + 1)
    exact, dw = np.exp(w), np.diff(w)
    slope = 1 + np.r_[0, np.cumsum(exact[:-1] * dw)]
    curve = np.r_[0, np.cumsum(0.5 * exact[:-1] * T / n)]
    print(f"gap: max |exp w - (slope + curvature)| = {np.abs(exact - slope - curve).max():.4f}; "
          f"final gap {exact[-1] - slope[-1]:.3f}")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.8), layout="constrained")
    ax.fill_between(t, slope, exact, color=bfs.TEAL, alpha=0.2, lw=0)
    ax.plot(t, slope, color="#D08A1E", lw=1.4)
    ax.plot(t, exact, color=bfs.PURPLE, lw=1.4)
    k = np.linspace(0, n, 25).astype(int)
    ax.plot(t[k], (slope + curve)[k], "o", ms=4.6, mfc="white", mec=bfs.TEAL, mew=1.5, zorder=6, clip_on=False)
    label = dict(textcoords="offset points", va="center", annotation_clip=False)
    ax.annotate(r"$e^{w(t)}$", xy=(T, exact[-1]), xytext=(9, 0), color=bfs.PURPLE_STRONG, **label)
    ax.annotate("first order only", xy=(T, slope[-1]), xytext=(9, 0), color=bfs.AMBER, **label)
    ax.annotate("second order", xy=(T, 0.5 * (slope + exact)[-1]), xytext=(9, 0), color=bfs.TEAL, **label)
    bfs.style_axis(ax, r"time $t$")
    ax.margins(0)
    ax.set(xlim=(0, T), xticks=[0, 0.5, 1])
    save(fig, "ito_gap")


def riemann():
    """Ordinary integral: start and end rectangles differ by slabs, whose stacked total h(1)-h(0) times dt vanishes."""
    teal = "#7CC4BD"
    h = lambda t: 0.5 + t**2 * (3 - 2 * t)                      # rises from 0.5 to 1.5
    fine = np.linspace(0, 1, 400)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.95), layout="constrained", width_ratios=(1, 1, 1.1))
    for ax, n, title in ((axes[0], 4, "(a) 4 steps"), (axes[1], 16, "(b) 16 steps")):
        t = np.linspace(0, 1, n + 1)
        ax.bar(t[:-1], h(t[:-1]), width=1 / n, align="edge", color="#F6DDB0", ec="white", lw=0.8)
        ax.bar(t[:-1], np.diff(h(t)), bottom=h(t[:-1]), width=1 / n, align="edge", color=teal, ec="white", lw=0.6)
        ax.plot(fine, h(fine), color=bfs.PURPLE, lw=2.4)
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(0, 1), ylim=(0, 1.78), xlabel=r"time $t$")
        ax.set_xticks([0, 1], ["$0$", "$1$"])
        ax.set_title(title, loc="left")
    axes[0].text(0.05, 1.12, "$h(t)$", color=bfs.PURPLE_STRONG, ha="left", va="center", fontsize=13)
    axes[0].text(0.75, 0.42, "in both\nsums", color="#7A4E0D", ha="center", va="center", fontsize=11.5, linespacing=1.2)
    axes[1].text(0.05, 1.12, "end $-$ start", color="#0C524D", ha="left", va="center", fontsize=11.5)
    ax = axes[2]
    for i, n in enumerate((4, 8, 16, 32)):
        slabs = np.diff(h(np.linspace(0, 1, n + 1))) / n
        assert np.isclose(slabs.sum(), 1 / n)
        for low, size in zip(np.cumsum(slabs) - slabs, slabs):
            ax.add_patch(Rectangle((i - 0.36, low), 0.72, size, fc=teal, ec="white", lw=min(1.0, 30 * size) if n <= 16 else 0, zorder=2))
        ax.text(i, 1 / n + 0.006, rf"$1/{n}$", ha="center", va="bottom", fontsize=12.5, color=bfs.TEAL)
    bare(ax)
    ax.margins(0)
    ax.set(xlim=(-0.55, 3.55), ylim=(0, 0.297), xlabel="number of steps $n$")
    ax.set_xticks(range(4), [f"${n}$" for n in (4, 8, 16, 32)])
    ax.tick_params(length=0)
    ax.set_title("(c) end sum $-$ start sum", loc="left")
    save(fig, "ito_riemann")


FLIPS = np.array([1, 1, -1, 1, -1, -1, 1, 1, 1, -1, 1, -1, 1, 1, -1, 1])     # starts with the four flips of the text


def flips():
    """The bars of the start and end sums under one path of 16 coin flips; they differ by one square per step."""
    amber, teal = "#F3CF92", "#7CC4BD"
    w = np.r_[0, np.cumsum(FLIPS)]
    n = len(FLIPS)
    start, end = np.sum(w[:-1] * FLIPS), np.sum(w[1:] * FLIPS)
    assert w.min() >= 0 and end - start == n and (w[13], w[14], w[15]) == (3, 4, 3)
    print(f"flips: w {w}, start {start}, end {end}")
    height, low, high = 2.55, -1.1, 4.75
    unit = 0.955 * WIDTH / (n + 0.1)
    fig = plt.figure(figsize=(WIDTH, height))
    ax = fig.add_axes([0.04, 0.0, 0.955, unit * (high - low) / height])
    ax.add_patch(Rectangle((13, 0), 1, 4, fc="none", ec=bfs.TEXT, lw=1.7, zorder=5))      # the step in the text
    for k in range(n):
        shared = min(w[k], w[k + 1])                                           # height that both bars reach
        for y in range(shared):
            ax.add_patch(Rectangle((k, y), 1, 1, fc=amber, ec="white", lw=1.2))
        ax.add_patch(Rectangle((k, shared), 1, 1, fc=teal, ec="white", lw=1.2, zorder=2))
    ax.plot([0, n], [0, 0], color=bfs.MUTED, lw=1.0, zorder=3)
    ax.plot(range(n + 1), w, color=bfs.PURPLE, lw=2.2, solid_joinstyle="round", zorder=6, clip_on=False)
    ax.plot(range(n + 1), w, "o", color=bfs.PURPLE_STRONG, ms=4.6, zorder=7, clip_on=False)
    for y in (0, 4):
        ax.text(-0.25, y, f"${y}$", ha="right", va="center", fontsize=11.5, color=bfs.MUTED)
    ax.text(12.8, 3.1, "$w_k$", ha="right", va="bottom", fontsize=13, color=bfs.PURPLE_STRONG)
    ax.text(13.75, 4.12, "$w_{k+1}$", ha="right", va="bottom", fontsize=13, color=bfs.PURPLE_STRONG)
    ax.text(2.0, 2.28, "path $w$", ha="left", va="bottom", fontsize=12.5, color=bfs.PURPLE_STRONG)
    for x, color, label, ink in ((0.0, amber, "in both sums", "#7A4E0D"),
                                 (5.6, teal, r"difference, one $\Delta w_k^2$ per step", "#0C524D")):
        ax.add_patch(Rectangle((x, -0.78), 0.42, 0.42, fc=color, ec="none"))
        ax.text(x + 0.62, -0.57, label, va="center", fontsize=12.5, color=ink)
    ax.set(xlim=(0, n + 0.1), ylim=(low, high))
    ax.axis("off")
    fig.text(0.04, 1 - 0.17 / height, rf"end sum $-$ start sum $\;=\;\sum_k \Delta w_k^2\;=\;{n}$ squares", fontsize=13, va="center",
             color=bfs.PURPLE_STRONG)
    save(fig, "ito_flips")


def survive():
    """The sum of dw_k^2 as a stack of n blocks, one per step, as n doubles."""
    teal = "#7CC4BD"
    counts = (4, 8, 16, 32)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.15), layout="constrained", sharey=True)
    cases = (("(a) Smooth path, $\\Delta w_k = 1/n$", lambda n: 1 / n ** 2), ("(b) Coin flips, $\\Delta w_k = \\pm 1/\\sqrt{n}$", lambda n: 1 / n))
    for ax, (title, term) in zip(axes, cases):
        for i, n in enumerate(counts):
            size = term(n)
            for k in range(n):
                ax.add_patch(Rectangle((i - 0.36, k * size), 0.72, size, fc=teal, ec="white",
                                       lw=min(1.2, 22 * size) if size > 0.01 else 0, zorder=2))
            total = n * size
            ax.text(i, total + 0.025, "$1$" if total == 1 else rf"$1/{n}$", ha="center", va="bottom", fontsize=12.5, color=bfs.TEAL)
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(-0.55, 3.55), ylim=(0, 1.13))
        ax.set_xticks(range(4), [f"${n}$" for n in counts])
        ax.tick_params(length=0)
        ax.set_xlabel("number of steps $n$")
        ax.set_title(title, loc="left")
    axes[0].set_ylabel(r"$\sum_k \Delta w_k^2$ $\;=\;$ end $-$ start", fontsize=12.5)
    axes[1].text(0, 0.125, r"$\Delta w_k^2$", ha="center", va="center", fontsize=12, color="#0C524D", zorder=4)
    axes[0].annotate(r"one block is one $\Delta w_k^2$", xy=(0.2, 0.22), xytext=(0.25, 0.55), fontsize=12, color="#0C524D", ha="left", va="center",
                     arrowprops=dict(arrowstyle="-", color=bfs.TEAL, lw=1.0, shrinkA=2, shrinkB=0))
    save(fig, "ito_survive")


def two_sums():
    """Running start and end sums of x dx while the steps get finer: the gap closes only for a smooth path."""
    fine = 2**14
    t = np.linspace(0, 1, fine + 1)
    # A sample that ends well above zero, so the three curves are easy to tell apart.
    for seed in range(5000):
        w = brownian(fine, seed)
        totals = [np.sum(np.diff(w[::fine // 2**k]) ** 2) for k in range(3, 13)]
        if (1.1 < w[-1] < 1.3 and w.min() > -0.75 and w.max() < 1.45 and np.abs(np.array(totals) - 1).max() < 0.3):
            break
    else:
        raise RuntimeError("no path found")
    smooth = w[-1] * np.sin(np.pi * t / 2)
    frames, counts = [], [2**k for k in range(2, 13)]
    for n in counts:
        fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), dpi=230, sharey=True, facecolor="white")
        fig.subplots_adjust(left=0.075, right=0.915, bottom=0.17, top=0.80, wspace=0.34)
        for ax, x, title in ((axes[0], smooth, "(a) Smooth path"), (axes[1], w, "(b) Brownian path")):
            p, tt = x[::fine // n], t[::fine // n]
            start = np.r_[0, np.cumsum(p[:-1] * np.diff(p))]
            end = np.r_[0, np.cumsum(p[1:] * np.diff(p))]
            assert np.allclose((start + end) / 2, p**2 / 2)
            ax.fill_between(tt, start, end, color=bfs.TEAL, alpha=0.2, lw=0)
            lw = 2.0 if n <= 256 else 1.4
            ax.plot(tt, end, color=bfs.TEAL, lw=lw)
            ax.plot(tt, start, color="#D08A1E", lw=lw)
            if n == counts[-1]:
                print(f"two sums {title}: start {start[-1]:.4f}, end {end[-1]:.4f}, ordinary {x[-1]**2 / 2:.4f}")
            label = dict(textcoords="offset points", va="center", annotation_clip=False, fontsize=12)
            if end[-1] - start[-1] > 0.2:
                ax.annotate("end", xy=(1, end[-1]), xytext=(6, 0), color=bfs.TEAL, **label)
                ax.annotate("start", xy=(1, start[-1]), xytext=(6, 0), color=bfs.AMBER, **label)
            else:
                ax.annotate("both", xy=(1, x[-1]**2 / 2), xytext=(6, 0), color=bfs.TEXT, **label)
            bfs.style_axis(ax, r"time $t$")
            ax.margins(0)
            ax.set(xlim=(0, 1), ylim=(-0.75, 1.75), xticks=[0, 0.5, 1], yticks=[0, 1])
            ax.set_title(title, loc="left")
        fig.text(0.495, 0.95, f"{n} steps", ha="center", va="center", fontsize=13, color=bfs.PURPLE_STRONG)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ito_two_sums", frames, [1200] + [700] * (len(frames) - 2) + [2800], len(frames) - 1)


def detail():
    """Exact density under pure noise: fine ripples fade long before the two broad bumps merge."""
    k = 14
    x = np.linspace(-9, 9, 9001)
    raw = sum(np.exp(-((x - c) ** 2) / (2 * 0.45**2)) for c in (-1.2, 1.2)) * (1 + 0.7 * np.cos(k * x))
    p0 = raw / np.trapezoid(raw, x)
    freq = 2 * np.pi * np.fft.rfftfreq(len(x), x[1] - x[0])
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), layout="constrained", sharey=True)
    for ax, (t, note) in zip(axes, ((0, "fine ripples,\nbroad bumps"), (0.045, "ripples gone,\nbumps remain"), (1, "bumps gone"))):
        p = np.fft.irfft(np.fft.rfft(p0) * np.exp(-freq**2 * t / 2), len(x))    # each wave decays at rate k^2/2
        print(f"detail t={t}: mass {np.trapezoid(p, x):.4f}, min {p.min():.1e}, ripple factor {np.exp(-k**2 * t / 2):.3f}")
        ax.fill_between(x, p, color=bfs.PURPLE_LIGHT, lw=0)
        ax.plot(x, p, color=bfs.PURPLE, lw=1.9)
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(-3.4, 3.4), ylim=(0, 0.82), xticks=[])
        ax.set_title(rf"$t={t:g}$", loc="center")
        ax.set_xlabel(note, fontsize=11.5, linespacing=1.3, color=bfs.TEXT)
    save(fig, "ito_detail")


def scaling():
    """Independent kicks with variance dt^2, dt, and 1: refining the steps kills, keeps, or blows up the noise."""
    counts, fine, paths, top = [4, 8, 16, 32, 64, 128, 256], 256, 6, 6.2
    # Six Brownian paths that spread evenly; the other two panels rescale the same kicks.
    for seed in range(20000):
        dw = np.random.default_rng(seed).standard_normal((fine, paths)) / np.sqrt(fine)
        w = np.r_[np.zeros((1, paths)), np.cumsum(dw, axis=0)]
        ends = np.sort(w[-1])
        if (np.abs(w[-1].mean()) < 0.15 and 0.85 < w[-1].std() < 1.15 and np.diff(ends).min() > 0.2
                and np.abs(w).max() < 1.9):
            break
    else:
        raise RuntimeError("no balanced sample found")
    print("scaling: seed", seed, "ends", ends.round(2))
    frames = []
    for n in counts:
        t = np.linspace(0, 1, n + 1)
        p = w[::fine // n]
        smooth = np.linspace(0, 1, 200)
        fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.15), dpi=230, sharey=True, facecolor="white")
        fig.subplots_adjust(left=0.055, right=0.985, bottom=0.16, top=0.71, wspace=0.12)
        cases = ((n**-0.5, r"(a) $\Delta u=\Delta t\,z$", r"\Delta t^2", f"1/{n}"),
                 (1.0, r"(b) $\Delta u=\sqrt{\Delta t}\,z$", r"\Delta t", "1"),
                 (n**0.5, r"(c) $\Delta u=z$", "1", str(n)))
        for ax, (factor, title, one, total) in zip(axes, cases):
            band = factor * np.sqrt(smooth)
            ax.fill_between(smooth, -band, band, color=bfs.PURPLE, alpha=0.13, lw=0)
            ax.plot(t, factor * p, color=bfs.TEAL, lw=1.3 if n <= 64 else 1.0, alpha=0.85, solid_joinstyle="round")
            ax.plot(0, 0, "o", color=bfs.TEXT, ms=5, zorder=6, clip_on=False)
            bfs.style_axis(ax, r"time $t$")
            ax.margins(0)
            ax.set(xlim=(0, 1), ylim=(-top, top), xticks=[0, 1], yticks=[-4, 0, 4])
            ax.set_title(title, loc="left", fontsize=13, pad=22)
            ax.text(0, 1.055, rf"variance ${n}\cdot {one}={total}$", transform=ax.transAxes, fontsize=11,
                    va="center", color=bfs.PURPLE_STRONG)
        fig.text(0.52, 0.945, rf"$n={n}$ steps of length $\Delta t=1/{n}$", ha="center", va="center", fontsize=13)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ito_scaling", frames, [1800] + [1100] * (len(frames) - 2) + [3000], len(frames) - 1)


def fractional(n, alpha, seed):
    """Fractional Brownian motion on [0,1] with Var[u(t+s)-u(t)] = s^alpha (exact, circulant embedding)."""
    k = np.arange(n + 1, dtype=float)
    cov = 0.5 * ((k + 1) ** alpha - 2 * k**alpha + np.abs(k - 1) ** alpha)
    eig = np.fft.fft(np.r_[cov, cov[-2:0:-1]]).real
    assert eig.min() > -1e-9
    z = np.random.default_rng(seed).standard_normal((2, 2 * n))
    noise = np.fft.fft(np.sqrt(np.maximum(eig, 0) / (2 * n)) * (z[0] + 1j * z[1])).real[:n]
    return np.r_[0, np.cumsum(noise)] * n ** (-alpha / 2)


def memory():
    """Kicks with variance dt^alpha need correlations; their squares vanish, stay, or pile up."""
    fine, counts = 2**12, (4, 16, 64)
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.5), layout="constrained", sharey="row", height_ratios=(1, 1.05))
    cases = ((1.5, r"(a) $\alpha=3/2$", "kicks tend to repeat"), (1.0, r"(b) $\alpha=1$", "kicks are independent"),
             (0.5, r"(c) $\alpha=1/2$", "kicks tend to reverse"))
    # Check the generator against the formulas of the text: Var u(1) = 1 and corr = 2^(alpha-1) - 1.
    for alpha, _, _ in cases:
        sample = np.array([fractional(64, alpha, s) for s in range(4000)])
        kicks = np.diff(sample[:, ::16])
        print(f"memory alpha={alpha}: Var u(1) {sample[:, -1].var():.3f}, neighbor correlation "
              f"{np.mean(kicks[:, 1:] * kicks[:, :-1]) / np.mean(kicks**2):.3f} (exact {2**(alpha - 1) - 1:.3f}), "
              f"mean start sum n=64 {np.mean(np.sum(sample[:, :-1] * np.diff(sample), 1)):.3f} "
              f"(exact {0.5 - 0.5 * 64**(1 - alpha):.3f})")
    for j, (alpha, title, note) in enumerate(cases):
        # A path whose squared kicks are close to their average at all three step counts.
        for seed in range(20000):
            u = fractional(fine, alpha, seed)
            blocks = [np.diff(u[::fine // n]) ** 2 for n in counts]
            ratio = np.array([b.sum() / n ** (1 - alpha) for b, n in zip(blocks, counts)])
            if np.abs(ratio - 1).max() < 0.045 and np.abs(u).max() < 1.3 and np.ptp(u) > 0.9:
                break
        else:
            raise RuntimeError("no path found")
        print(f"memory alpha={alpha}: seed {seed}, totals {[round(b.sum(), 3) for b in blocks]}")
        ax = axes[0, j]
        ax.axhline(0, color=bfs.SPINE, lw=0.9, zorder=0)
        ax.plot(np.linspace(0, 1, fine + 1), u, color=bfs.TEAL, lw=1.0 if alpha <= 1 else 1.7)
        bfs.style_axis(ax, r"time $t$", "$u$" if j == 0 else "")
        ax.margins(0)
        ax.set(xlim=(0, 1), ylim=(-1.5, 1.9), xticks=[0, 1], yticks=[-1, 0, 1])
        ax.set_title(title, loc="left")
        ax.text(0.03, 0.97, note, transform=ax.transAxes, va="top", fontsize=11.5, color=bfs.TEXT)
        ax = axes[1, j]
        for i, b in enumerate(blocks):
            base, total = np.r_[0, np.cumsum(b)[:-1]], b.sum()
            ax.bar(np.full(len(b), i), b, bottom=base, width=0.62, lw=0,
                   color=[("#8FCBC5", "#5FB3AB")[k % 2] for k in range(len(b))])
            ax.bar(i, total, width=0.62, fc="none", ec=bfs.TEAL, lw=1.2)
            ax.text(i, total + 0.2, f"${total:.2f}$" if total < 1 else f"${total:.1f}$", ha="center", va="bottom",
                    fontsize=11.5, color="#0C524D")
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(-0.55, 2.55), ylim=(0, 9.6), xlabel="number of steps $n$")
        ax.set_xticks(range(3), [str(n) for n in counts])
        ax.tick_params(axis="x", length=0)
        ax.text(0.03, 0.97, r"$\sum_k\Delta u_k^2$", transform=ax.transAxes, va="top", fontsize=13, color="#0C524D")
    save(fig, "ito_memory")


def adjoint(tau=0.1):
    """One table p(x) k(y|x) phi(y), summed down its columns or along its rows (dx = -x dt + sqrt(2) dw)."""
    x = np.linspace(-6, 6, 2401)
    h = x[1] - x[0]
    m, v = 1.7 * np.exp(-0.15), 1 + (0.3**2 - 1) * np.exp(-0.3)           # the two-peak example at t = 0.15
    peak = lambda c: np.exp(-(x - c) ** 2 / (2 * v)) / np.sqrt(2 * np.pi * v)
    p = 0.35 * peak(-m) + 0.65 * peak(m)
    phi = np.exp(-(x - 0.9) ** 2 / (2 * 0.55**2))
    s2 = 1 - np.exp(-2 * tau)                                             # exact transition density, rows: y, columns: x
    kernel = np.exp(-(x[:, None] - x[None] * np.exp(-tau)) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
    table = p[None] * kernel * phi[:, None]
    down, along, before = table.sum(0) * h, table.sum(1) * h, p * phi
    assert np.allclose(along, phi * (kernel * p[None]).sum(1) * h)
    d = lambda y: np.gradient(y, x)
    rates = [np.trapezoid(y, x) for y in ((-x * d(phi) + d(d(phi))) * p, phi * (d(x * p) + d(d(p))))]
    totals = down.sum() * h, along.sum() * h, before.sum() * h
    print("adjoint: totals", totals, "rate over tau", (totals[0] - totals[2]) / tau, "limit", rates)
    assert abs(totals[0] - totals[1]) < 1e-9 and abs(rates[0] - rates[1]) < 1e-3
    lo, hi, ink = -1.2, 3.4, "#8C8199"
    fig = plt.figure(figsize=(7.2, 5.0))
    W, H = 0.43, 0.43 * 7.2 / 5.0
    X0, Y0 = 0.085, 0.115
    ax = fig.add_axes([X0, Y0, W, H])
    cmap = LinearSegmentedColormap.from_list("p", ["#FFFFFF", "#D9CCFB", "#9A7BF0", "#4A2A8C"])
    keep = (x >= lo) & (x <= hi)
    ax.imshow(table[np.ix_(keep, keep)], origin="lower", extent=(lo, hi, lo, hi), cmap=cmap, interpolation="bicubic")
    ax.plot([lo, hi], [lo, hi], color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
    ax.text(2.55, 2.75, "$y=x$", color=bfs.MUTED, fontsize=12, ha="right", va="bottom")
    ax.set(xlabel="position now, $x$", ylabel="position a moment later, $y$", xlim=(lo, hi), ylim=(lo, hi), xticks=[-1, 0, 1, 2, 3], yticks=[-1, 0, 1, 2, 3])
    for s in ax.spines.values():
        s.set_color(bfs.SPINE)
    ax.text(-1.05, 3.18, r"$p(x)\,k(y\mid x)\,\varphi(y)$", fontsize=14, color=bfs.TEXT, va="top")
    top = 1.22 * max(down.max(), along.max(), before.max())
    for flip, after in ((False, down), (True, along)):
        ax = fig.add_axes([X0 + W + 0.015, Y0, 0.145, H] if flip else [X0, Y0 + H + 0.02, W, 0.145 * 7.2 / 5.0])
        fill = ax.fill_betweenx if flip else ax.fill_between
        fill(x, before, after, where=after >= before, interpolate=True, color=bfs.BLUE, alpha=0.45, lw=0)
        fill(x, before, after, where=after <= before, interpolate=True, color=bfs.RED, alpha=0.45, lw=0)
        for y, color, lw in ((before, ink, 1.6), (after, bfs.TEXT, 2.2)):
            ax.plot(*((y, x) if flip else (x, y)), color=color, lw=lw)
        ax.set(xlim=(0, top) if flip else (lo, hi), ylim=(lo, hi) if flip else (0, top), xticks=[], yticks=[])
        for side in ("top", "right") + (("bottom",) if flip else ("left",)):
            ax.spines[side].set_visible(False)
        ax.spines["left" if flip else "bottom"].set_color(bfs.SPINE)
    fig.text(X0, 0.965, "(a) add up each column", fontsize=13, color=bfs.TEXT, va="center")
    fig.text(X0 + W + 0.015, Y0 + H + 0.045, "(b) add up each row", fontsize=13, color=bfs.TEXT, va="center")
    fig.text(X0 + W + 0.215, Y0 + H * 0.93, r"both totals are", fontsize=12.5, color=bfs.TEXT, va="center")
    fig.text(X0 + W + 0.215, Y0 + H * 0.845, r"$\mathbb{E}[\varphi]$ after the step", fontsize=12.5, color=bfs.TEXT, va="center")
    fig.text(X0 + W + 0.215, Y0 + H * 0.16, r"blue: gain", fontsize=12.5, color=bfs.BLUE, va="center")
    fig.text(X0 + W + 0.215, Y0 + H * 0.085, r"red: loss", fontsize=12.5, color=bfs.RED, va="center")
    save(fig, "ito_adjoint")


FIGURES = {f.__name__: f for f in (sde, riemann, flips, survive, two_sums, squares, split, step, midpoint, gap, detail,
                                      scaling, memory, adjoint)}

if __name__ == "__main__":
    if "--renders" in sys.argv:
        folder = sys.argv[sys.argv.index("--renders") + 1]
        surfaces(folder)
        bowl_movie(folder)
    else:
        for name in sys.argv[1:] or FIGURES:
            FIGURES[name]()
