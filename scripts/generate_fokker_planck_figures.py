"""Generate the figures of the Fokker-Planck post.

    uv run python scripts/generate_fokker_planck_figures.py            # vector figures
    uv run python scripts/generate_fokker_planck_figures.py --render   # also re-render the 3D scene
    uv run python scripts/generate_fokker_planck_figures.py --movies DIR   # compose the 3D animations

DIR holds the frames written by
    blender -b --factory-startup -P scripts/render_fokker_planck_scene.py -- DIR --movie
    blender -b --factory-startup -P scripts/render_density_surface.py -- DIR

Needs a LaTeX installation (usetex) and, for --render, Blender on PATH. Text is
typeset by LaTeX and exported as outlines, so the math does not depend on the
fonts installed on the reader's machine.

All curves and flux arrows are evaluated from the closed-form solution in
fokker_planck_model.py. Colors: purple density, amber drift, teal diffusion.
"""

import json
from pathlib import Path
import subprocess
import sys
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm, to_rgb
from matplotlib.path import Path as MplPath
from matplotlib.patches import Polygon

import blog_figure_style as bfs
import fokker_planck_model as model

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets/img/blog"
SCENE = ROOT / "scripts/fokker_planck_scene.webp"
ANCHORS = ROOT / "scripts/fokker_planck_scene_anchors.json"
WIDTH = 5.85  # inches; 11-12 pt text stays readable when scaled to a phone

bfs.use_blog_style()
plt.rcParams.update({
    "text.usetex": True, "font.family": "sans-serif",
    "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage[sfdefault]{roboto}"
                           r"\usepackage{amsmath}\usepackage[varvw]{newtxmath}",
    "font.size": 12, "axes.labelsize": 12, "axes.titlesize": 11.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 10,
    "savefig.bbox": None,
})
ARROW = dict(arrowstyle="-|>,head_width=0.22,head_length=0.42", shrinkA=0, shrinkB=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.svg")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)


def arrow(ax, start, end, color, lw=2.0, **kw):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(ARROW, color=color, lw=lw, **kw), zorder=5)


def bare(ax):
    bfs.clean_axes(ax)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])


def fade(ax, x, top, color, high=0.42, low=0.04, bottom=0.0, zorder=1):
    """Fill between `bottom` and a curve with a color that fades toward the axis."""
    top, bottom = np.broadcast_to(top, x.shape), np.broadcast_to(bottom, x.shape)
    ramp = np.zeros((256, 1, 4))
    ramp[..., :3] = to_rgb(color)
    ramp[..., 3] = np.linspace(low, high, 256)[:, None]
    image = ax.imshow(ramp, extent=(x[0], x[-1], bottom.min(), top.max()), origin="lower",
                      aspect="auto", interpolation="bicubic", zorder=zorder)
    outline = np.r_[np.c_[x, top], np.c_[x, bottom][::-1]]
    image.set_clip_path(MplPath(outline), ax.transData)
    return image


def ease(s):
    """Smooth start and stop for a motion running from 0 to 1."""
    s = np.clip(s, 0.0, 1.0)
    return s * s * (3 - 2 * s)


def sand(height, lo, hi, n, seed, edges=()):
    """n evenly spread points under a curve: every point carries the same probability."""
    rng = np.random.default_rng(seed)
    top = max(height(np.linspace(lo, hi, 50)))
    points = []
    while len(points) < n:                       # best-candidate sampling
        c = rng.uniform((lo, 0.035), (hi, top), (600, 2))
        c = c[c[:, 1] < height(c[:, 0]) - 0.035]
        c = c[np.all([np.abs(c[:, 0] - edge) > 0.035 for edge in edges], axis=0)][:60]
        if points:
            gap = np.linalg.norm(c[:, None] - np.array(points)[None], axis=2).min(1)
            c = c[[gap.argmax()]]
        points.append(c[0])
    return np.array(points)


def animate(name, frames, durations, still, quality=72, whole=False, refresh=None):
    """Write frames (PIL images) as a looping animated WebP plus a still (index or image).

    `whole` stores every frame in full, which avoids ghost blocks on smooth shading.
    `refresh` stores a full frame at least that often, which is lighter and still clears them.
    """
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["img2webp", "-loop", "0"]
        cmd += ["-kmin", "0", "-kmax", "1"] if whole else []
        cmd += ["-kmin", str(refresh - 1), "-kmax", str(refresh)] if refresh else []
        for i, (im, d) in enumerate(zip(frames, durations)):
            path = Path(tmp) / f"{i:04d}.png"
            im.convert("RGB").save(path)
            cmd += ["-lossy", "-q", str(quality), "-m", "4", "-d", str(d), str(path)]
        subprocess.run([*cmd, "-o", str(OUT / f"{name}.webp")], check=True, capture_output=True)
    still = frames[still] if isinstance(still, int) else still
    still.convert("RGB").save(OUT / f"{name}-still.webp", quality=88)
    print(f"{name}: {len(frames)} frames, {(OUT / f'{name}.webp').stat().st_size / 1e6:.2f} MB")


def canvas(fig):
    fig.canvas.draw()
    return Image.fromarray(np.asarray(fig.canvas.buffer_rgba()).copy())


def feathered(path, margin=0.045):
    """Read a render and fade its borders so the soft shadow does not end in a line."""
    image = np.asarray(Image.open(path).convert("RGBA")) / 255.0
    h, w = image.shape[:2]
    ramp = [np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (margin * w), 0, 1) for n in (h, w)]
    image[..., 3] *= np.outer(*ramp)
    return image


def scene(path=SCENE, now=None):
    """LaTeX labels over a Blender render; `now` is the time of a movie frame."""
    info = json.loads(ANCHORS.read_text())
    w, h = info["res"]
    fig = plt.figure(figsize=(7, 7 * h / w), dpi=1440 / 7, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    image = feathered(path)
    ax.imshow(image, extent=(0, 1, 0, 1), aspect="auto", interpolation="none")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for s in info["slices"]:
        if now is not None and s["t"] > now + 1e-9:
            continue
        x, y = s["front"]
        last = s is info["slices"][-1]
        ax.text(x + (-0.01 if last else 0.012), y - (0.04 if last else 0.008),
                rf"$t={s['t']:g}$", ha="center" if last else "left", va="top",
                color=bfs.TEXT, fontsize=15)
    px, py = info["peak0"]
    ax.text(px + 0.025, py + 0.03, r"density $p_t(x)$", color=bfs.PURPLE_STRONG,
            fontsize=16, ha="left", va="bottom")
    (x0, y0), (x1, y1) = info["axis_x"]
    a, b = np.array([x0, y0]), np.array([x1, y1])
    p, q = a + 0.36 * (b - a), a + 0.64 * (b - a)
    arrow(ax, p, q, bfs.MUTED, lw=1.1)
    ax.text(*(0.5 * (p + q) + [-0.012, -0.02]), r"$x$", fontsize=16, color=bfs.TEXT,
            ha="right", va="top")
    if now is None or now > 1.05:
        ax.annotate(r"sample paths $x(t)$", xy=(0.535, 0.688), xytext=(0.36, 0.88), fontsize=16,
                    color=bfs.TEXT, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=bfs.MUTED, lw=0.9, shrinkA=4, shrinkB=1))
    image = canvas(fig)
    plt.close(fig)
    return image


def paths_movie(folder):
    files = sorted(Path(folder).glob("movie_*.png"))
    frames = [scene(f, model.T_END * i / (len(files) - 1)) for i, f in enumerate(files)]
    animate("fp_paths_movie", frames, [900] + [80] * (len(files) - 2) + [2200], scene(), quality=84)


def surface_movie(folder):
    """Planar density as a surface, colored by its exact rate of change."""
    files = sorted(Path(folder).glob("surface_*.png"))
    times = [model.T_END * (int(f.stem[-3:]) / 40) ** 1.7 for f in files]    # as in render_density_surface.py
    frames = []
    for f, t in zip(files, times):
        fig = plt.figure(figsize=(6, 3.4), dpi=200, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 3.2 / 3.4])
        ax.imshow(feathered(f, 0.02), extent=(0, 1, 0, 1), aspect="auto", interpolation="none")
        ax.axis("off")
        fig.text(0.04, 0.93, rf"$t={t:.2f}$", color=bfs.TEXT, fontsize=14, va="center")
        fig.text(0.79, 0.93, "density falls", color=bfs.RED, fontsize=13, va="center", ha="right")
        fig.text(0.96, 0.93, "rises", color=bfs.BLUE, fontsize=13, va="center", ha="right")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("fp_density_surface", frames, [900] + [90] * (len(files) - 2) + [1800], 8, whole=True)


def flux_slab():
    """One interval: inflow minus outflow changes the density inside."""
    t, later = 0.3, 0.36
    a, b = -0.85, -0.25
    x = np.linspace(-3.4, 3.4, 900)
    p, q = model.density(x, t), model.density(x, later)
    J = lambda z: model.ode_velocity(z, t) * model.density(z, t)     # total flux
    s = (x >= a) & (x <= b)
    gain = np.trapezoid((q - p)[s], x[s])
    print(f"slab: J(x)={J(a):.4f}, J(x+dx)={J(b):.4f}, (inflow-outflow)*dt="
          f"{(J(a) - J(b)) * (later - t):.4f}, mass gained={gain:.4f}, min gain {(q - p)[s].min():.4f}")
    fig = plt.figure(figsize=(WIDTH, 2.55))
    ax = fig.add_axes([0.01, 0.13, 0.98, 0.86])
    fade(ax, x, p, bfs.PURPLE, 0.30, 0.03)
    fade(ax, x[s], p[s], bfs.PURPLE, 0.55, 0.16, zorder=2)
    ax.fill_between(x[s], p[s], q[s], color=bfs.BLUE, alpha=0.8, lw=0, zorder=3)
    ax.plot(x, p, color=bfs.PURPLE, lw=1.6, zorder=4)
    ax.plot(x[s], q[s], color=bfs.BLUE, lw=1.4, zorder=4)
    for z in (a, b):
        ax.plot([z, z], [0, model.density(np.array(z), later)], color=bfs.PURPLE_STRONG, lw=0.8, zorder=4)
    k, y = 4.0, 0.062
    arrow(ax, (a - k * J(a), y), (a - 0.02, y), bfs.TEXT, 1.6)
    arrow(ax, (b + 0.02, y), (b + 0.02 + k * J(b), y), bfs.TEXT, 1.6)
    ax.text(a - k * J(a) / 2, y + 0.012, r"$J_t(x)$", ha="center", va="bottom")
    ax.text(b + 0.10, y + 0.012, r"$J_t(x{+}\Delta x)$", ha="left", va="bottom")
    ax.text(a - k * J(a) / 2, y - 0.012, "inflow", ha="center", va="top", fontsize=11, color=bfs.MUTED)
    ax.text(b + 0.10, y - 0.012, "outflow", ha="left", va="top", fontsize=11, color=bfs.MUTED)
    mid = 0.5 * (a + b)
    ax.annotate("density rises", xy=(mid + 0.05, model.density(np.array(mid + 0.05), later) - 0.004),
                xytext=(0.02, 0.292), ha="center", va="bottom", color=bfs.BLUE,
                arrowprops=dict(arrowstyle="-", color=bfs.BLUE, lw=0.7, shrinkA=2, shrinkB=0,
                                connectionstyle="arc3,rad=0.18"))
    ax.text(2.05, 0.235, r"$p_t(x)$", color=bfs.PURPLE_STRONG, fontsize=13, ha="left")
    bare(ax)
    ax.margins(0)
    ax.set(xlim=(-3.4, 3.4), ylim=(0, 0.345))
    ax.set_xticks([a, b], [r"$x$", r"$x{+}\Delta x$"])
    ax.tick_params(axis="x", length=0, labelsize=12, labelcolor=bfs.TEXT)
    save(fig, "fp_flux_slab")


# -- Counting the particles that cross x. Close to x the density is drawn as a straight line.
SLOPE = 0.38                     # drop of the density of ONE of the two noise groups per sigma
half = lambda z: 1.0 - SLOPE * z # that density, with x at 0 and sigma = 1
DOT = 3.0


def panel(fig, box, lo, hi, top):
    ax = fig.add_axes(box)
    ax.set(xlim=(lo, hi), ylim=(-0.30, top))
    ax.axis("off")
    ax.plot([lo, hi], [0, 0], color=bfs.SPINE, lw=0.8, zorder=1)
    return ax


def span(ax, lo, hi, y, label, color=bfs.TEXT, size=12.5):
    """A width marker below the axis."""
    ax.annotate("", xy=(hi, y), xytext=(lo, y), annotation_clip=False,
                arrowprops=dict(arrowstyle="|-|,widthA=0.18,widthB=0.18", color=bfs.MUTED, lw=0.8,
                                shrinkA=0.8, shrinkB=0.8))
    ax.text((lo + hi) / 2, y - 0.055, label, ha="center", va="top", fontsize=size, color=color)


def crowd(ax, height, lo, hi, n, seed, reach, color):
    """Dots under a density; the ones that a move by `reach` carries across 0 are colored."""
    dots = sand(height, lo, hi, n, seed, (0, -reach))
    crosses = (dots[:, 0] * reach < 0) & (np.abs(dots[:, 0]) < abs(reach))
    z = np.array([lo - 3, hi + 3])
    ax.plot(z, height(z), color=bfs.PURPLE, lw=0.8, alpha=0.35, zorder=2)
    line = ax.plot(z, height(z), color=bfs.PURPLE, lw=1.5, zorder=5)[0]
    rest = ax.plot([], [], "o", ms=DOT, color=bfs.NEUTRAL, mew=0, alpha=0.75, zorder=4)[0]
    move = ax.plot([], [], "o", ms=DOT + 0.5, color=color, mew=0, zorder=6)[0]

    def draw(progress, seen=1.0):
        shift = reach * progress
        line.set_data(z + shift, height(z))
        rest.set_data(dots[~crosses, 0] + shift, dots[~crosses, 1])
        move.set_data(dots[crosses, 0] + shift, dots[crosses, 1])
        move.set_color(tuple((1 - seen) * np.array(to_rgb(bfs.NEUTRAL)) + seen * np.array(to_rgb(color))))
    return draw, crosses.sum()


def strip(ax, height, lo, hi, color, alpha=0.22, zorder=2):
    z = np.array([lo, hi])
    patch = Polygon(np.r_[np.c_[z, height(z)], [[hi, 0], [lo, 0]]], closed=True, fc=color, ec="none",
                    alpha=alpha, zorder=zorder)
    ax.add_patch(patch)
    return patch


def moved(patch, height, lo, hi, shift):
    patch.set_xy([[lo + shift, height(lo)], [hi + shift, height(hi)], [hi + shift, 0], [lo + shift, 0]])


def drift_crossing():
    """Drift moves every particle by f*dt: the strip of that width crosses."""
    reach, tall = 0.42, lambda z: 1.0 - 0.30 * z
    fig = plt.figure(figsize=(WIDTH, 2.35), dpi=230, facecolor="white")
    lo, hi, top = -1.75, 1.75, 1.72
    ax = panel(fig, [0.02, 0.01, 0.60, 0.98], lo, hi, top)
    ax.text(1.72, 1.02, r"$p_t(x)$", color=bfs.PURPLE_STRONG, fontsize=13, va="bottom", ha="right")
    home = strip(ax, tall, -reach, 0, bfs.AMBER, 0.16)
    away = strip(ax, tall, -reach, 0, bfs.AMBER, 0.26, 3)
    draw, count = crowd(ax, tall, lo - reach, hi, 300, 3, reach, bfs.AMBER)
    ax.plot([0, 0], [0, 1.42], color=bfs.TEXT, lw=1.0, zorder=7)
    ax.text(0, 1.45, r"$x$", ha="center", va="bottom", fontsize=13)
    span(ax, -reach, 0, -0.06, r"$f\,\Delta t$")
    clip = plt.Rectangle((lo, 0), hi - lo, top, transform=ax.transData)
    for line in ax.lines:
        line.set_clip_path(clip)

    side = panel(fig, [0.66, 0.01, 0.32, 0.98], -0.95, 0.92, top)
    side.lines[0].set_visible(False)
    side.add_patch(Polygon([[-reach / 2, 0], [reach / 2, 0], [reach / 2, 1], [-reach / 2, 1]], fc=bfs.AMBER,
                           alpha=0.36, ec="none"))
    side.plot([-reach / 2, reach / 2, reach / 2, -reach / 2, -reach / 2], [0, 0, 1, 1, 0], color=bfs.AMBER, lw=1.2)
    side.text(-reach / 2 - 0.07, 0.5, r"$p_t(x)$", ha="right", va="center", fontsize=12.5)
    span(side, -reach / 2, reach / 2, -0.06, r"$f\,\Delta t$")
    side.text(0, 1.45, "probability that crosses", ha="center", va="center", fontsize=11, color=bfs.MUTED)
    side.text(0, 1.20, r"$f\,\Delta t\cdot p_t(x)$", ha="center", va="center", fontsize=13, color=bfs.AMBER)

    frames, n = [], 26
    for i in range(n + 1):
        m = ease(i / n)
        draw(m)
        moved(away, tall, -reach, 0, reach * m)
        frames.append(canvas(fig))
    plt.close(fig)
    print(f"drift: {count} dots cross; strip area {reach:.2f} * p(x)")
    animate("fp_drift_crossing", frames, [1300] + [45] * (n - 1) + [2600], n)


def noise_crossing():
    """Half of the particles jump right, half left; the net crossing is a triangle.

    Each group has density p/2 (function `half`) and moves by exactly sigma = 1. Folding the
    right strip over x leaves a triangle of base sigma and height sigma * |p'|.
    """
    lo, hi, top = -1.55, 1.55, 1.98
    drop = half(-1.0) - half(1.0)                          # = sigma * |p'|, since half' = p'/2
    right, left = half(-0.5), half(0.5)                    # strip areas (width 1 times midpoint)
    assert np.isclose(right - left, 0.5 * drop)
    fig = plt.figure(figsize=(WIDTH, 2.80), dpi=230, facecolor="white")
    size, gap, base = 0.285, 0.068, 0.135
    boxes = [[0.004 + i * (size + gap), base, size, 0.78] for i in range(3)]
    axes = [panel(fig, box, lo, hi, top) for box in boxes]
    draws, shades = [], []
    for ax, reach, color, seed in zip(axes, (1, -1), (bfs.TEAL, bfs.RED), (5, 8)):
        a, b = (-1, 0) if reach > 0 else (0, 1)
        strip(ax, half, a, b, color, 0.13)
        shades.append((strip(ax, half, a, b, color, 0.24, 3), a, b, reach))
        draw, count = crowd(ax, half, lo - 1, hi + 1, 330, seed, reach, color)
        print(f"noise group {reach:+d}: {count} dots cross, area {half((a + b) / 2):.2f}")
        draws.append(draw)
        span(ax, a, b, -0.06, r"$\sigma$")
        clip = plt.Rectangle((lo, 0), hi - lo, top, transform=ax.transData)
        for line in ax.lines:
            line.set_clip_path(clip)
    for ax in axes:
        ax.plot([0, 0], [0, 1.60], color=bfs.TEXT, lw=1.0, zorder=7)
        ax.text(0, 1.62, r"$x$", ha="center", va="bottom", fontsize=12.5)
    axes[0].text(hi, 1.10, r"$\frac{1}{2}p_t$", color=bfs.PURPLE_STRONG, fontsize=13, ha="right", va="bottom")
    axes[1].text(hi, 1.10, r"$\frac{1}{2}p_t$", color=bfs.PURPLE_STRONG, fontsize=13, ha="right", va="bottom")

    net = axes[2]
    z = np.array([-1, hi])
    net.plot(z, half(z), color=bfs.PURPLE, lw=0.8, alpha=0.35, zorder=2)
    teal = strip(net, half, -1, 0, bfs.TEAL, 0.24, 3)
    rose = strip(net, half, 0, 1, bfs.RED, 0.24, 4)
    ghost = net.plot([0, 1, 1], [half(0), half(1), 0], color=bfs.RED, lw=0.8, ls=(0, (2, 2)), alpha=0.7, zorder=4)[0]
    gone = strip(net, lambda u: 1.0 + SLOPE * u, -1, 0, "#E9E4F0", 1.0, 5)      # what cancels
    triangle = Polygon([[0, 1], [-1, half(-1)], [-1, half(1)]], closed=True, fc=bfs.TEAL, ec=bfs.TEAL,
                       lw=1.0, joinstyle="round", zorder=6)
    net.add_patch(triangle)
    span(net, -1, 0, -0.06, r"$\sigma$")
    tall = net.annotate("", xy=(-1.12, half(-1)), xytext=(-1.12, half(1)),
                        arrowprops=dict(arrowstyle="|-|,widthA=0.18,widthB=0.18", color=bfs.MUTED, lw=0.8,
                                        shrinkA=0, shrinkB=0))
    name = net.text(-1.08, 1.46, r"$\sigma\left|\partial_x p_t\right|$", ha="center", va="bottom", fontsize=12)
    cancel = net.text(-0.5, 0.36, "cancels", ha="center", va="center", fontsize=10.5, color=bfs.MUTED, zorder=7)

    titles = (("half jump right", bfs.TEAL), ("half jump left", bfs.RED), ("net crossing", bfs.TEXT))
    formulas = (r"$\sigma\cdot\frac{1}{2}p_t\bigl(x-\frac{\sigma}{2}\bigr)$",
                r"$\sigma\cdot\frac{1}{2}p_t\bigl(x+\frac{\sigma}{2}\bigr)$",
                r"$\frac{1}{2}\cdot\sigma\cdot\sigma\left|\partial_x p_t\right|$")
    for i, ((title, color), formula) in enumerate(zip(titles, formulas)):
        mid = boxes[i][0] + size / 2
        fig.text(mid, 0.955, title, ha="center", va="center", color=color, fontsize=12)
        fig.text(mid, 0.068, formula, ha="center", va="center", color=color, fontsize=13)
        if i < 2:
            for y in (0.068, base + 0.36):
                fig.text(mid + (size + gap) / 2, y, "$-$" if i == 0 else "$=$", ha="center", va="center",
                         fontsize=16, color=bfs.TEXT)

    def frame(jump, fold, result):
        for draw, (patch, a, b, reach) in zip(draws, shades):
            draw(ease(jump))
            moved(patch, half, a, b, reach * ease(jump))
        c = np.cos(np.pi * ease(fold))                     # the strip turns over the line x
        rose.set_xy([[0, half(0)], [c, half(1)], [c, 0], [0, 0]])
        r = ease(result)
        rose.set_alpha(0.24 + 0.16 * ease(fold) * (1 - r))
        rose.set_visible(r < 1)
        teal.set_visible(r < 1)
        gone.set_alpha(r)
        triangle.set_alpha(r)
        ghost.set_visible(fold > 0)
        for artist in (name, cancel, tall.arrow_patch):
            artist.set_alpha(r)
        return canvas(fig)

    n = 22
    frames = [frame(0, 0, 0)] + [frame(i / n, 0, 0) for i in range(1, n + 1)]
    times = [1500] + [45] * (n - 1) + [1100]
    frames += [frame(1, i / n, 0) for i in range(1, n + 1)]
    times += [45] * (n - 1) + [500]
    frames += [frame(1, 1, i / 8) for i in range(1, 9)]
    times += [55] * 7 + [3600]
    plt.close(fig)
    animate("fp_noise_crossing", frames, times, len(frames) - 1, quality=90)


def flux():
    """Drift flux + diffusion flux = total flux, for the planar example."""
    t, lim, y0 = 0.2, 2.8, 0.0
    fine = np.linspace(-lim, lim, 401)
    X, Y = np.meshgrid(fine, fine + y0)
    p, gx, gy = model.density_and_gradient_2d(X, Y, t)
    rate = model.rate_2d(X, Y, t)

    def fluxes(x, y):
        q, qx, qy = model.density_and_gradient_2d(x, y, t)
        k = 0.5 * model.G**2
        drift, diffusion = np.array([-x * q, -y * q]), np.array([-k * qx, -k * qy])
        return drift, diffusion, drift + diffusion

    # The plotted total flux must satisfy dp/dt = -div J.
    J = fluxes(X, Y)[2]
    d = fine[1] - fine[0]
    div = np.gradient(J[0], d, axis=1) + np.gradient(J[1], d, axis=0)
    print(f"max |dp/dt + div J| = {np.abs(rate + div)[2:-2, 2:-2].max():.1e}; max |dp/dt| = {np.abs(rate).max():.3f}")

    fig = plt.figure(figsize=(WIDTH, 2.42))
    size, gap = 0.290, 0.062                         # fractions of the width
    height = size * WIDTH / 2.42
    purple = LinearSegmentedColormap.from_list("p", ["#FFFFFF", "#DDD0FC", "#A98BF3"])
    change = LinearSegmentedColormap.from_list("c", ["#D9738A", "#FFFFFF", "#7F8CE6"])
    grid = np.linspace(-2.55, 2.55, 15)
    gxs, gys = np.meshgrid(grid, grid + y0)
    panels = zip(fluxes(gxs, gys), (bfs.AMBER, bfs.TEAL, bfs.TEXT),
                 ("Drift flux", "Diffusion flux", "Total flux"),
                 (r"$\mathbf{f}\,p_t$", r"$-\frac{g^2}{2}\nabla p_t$", r"$\mathbf{J}_t$"))
    for i, (F, color, title, formula) in enumerate(panels):
        ax = fig.add_axes([0.003 + i * (size + gap), 0.155, size, height])
        if i < 2:
            ax.imshow(p, extent=(-lim, lim, y0 - lim, y0 + lim), origin="lower", cmap=purple, interpolation="bilinear")
        else:
            # Each sign has its own scale: the gain is spread out and would look faint.
            ax.imshow(rate, extent=(-lim, lim, y0 - lim, y0 + lim), origin="lower", cmap=change,
                      norm=TwoSlopeNorm(0, rate.min(), rate.max()), interpolation="bilinear")
        ax.contour(X, Y, p, levels=p.max() * np.array([0.2, 0.4, 0.6, 0.8]), colors=bfs.PURPLE_STRONG,
                   linewidths=0.35, alpha=0.35)
        keep = np.hypot(*F) > 0.014
        ax.quiver(gxs[keep], gys[keep], F[0][keep], F[1][keep], color=color, pivot="mid",
                  angles="xy", scale_units="xy", scale=0.36, width=0.0075,
                  headwidth=4.2, headlength=4.6, headaxislength=4.0, minlength=0.4, zorder=4)
        disk = plt.Circle((0, y0), lim, transform=ax.transData)
        for artist in (*ax.images, *ax.collections):
            artist.set_clip_path(disk)
        ax.set(xlim=(-lim, lim), ylim=(y0 - lim, y0 + lim), xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(title, color=color, pad=6)
        mid = i * (size + gap) + size / 2
        if i < 2:
            fig.text(mid, 0.075, formula, ha="center", va="center", color=color, fontsize=13)
            fig.text(mid + (size + gap) / 2, 0.155 + height / 2, "$+$" if i == 0 else "$=$",
                     ha="center", va="center", fontsize=17, color=bfs.TEXT)
        else:
            fig.text(mid + 0.045, 0.075, "density falls", ha="right", va="center", color=bfs.RED, fontsize=10.5)
            fig.text(mid + 0.065, 0.075, "rises", ha="left", va="center", color=bfs.BLUE, fontsize=10.5)
    save(fig, "fp_probability_flux")


def noise_alone():
    """Noise flux of the running example and what it does to the density a moment later."""
    t, more = 0.3, 0.07
    x = np.linspace(-3.4, 3.4, 1200)
    decay, var = model.moments(t)
    blur = lambda z, extra: sum(0.5 * np.exp(-(z - c * decay)**2 / (2 * (var + extra))) /
                                np.sqrt(2 * np.pi * (var + extra)) for c in model.CENTERS)
    p, q = blur(x, 0.0), blur(x, 2 * more)          # noise alone adds g^2 * time = 2 * time
    assert np.allclose(p, model.density(x, t))
    flux = lambda z: -model.score(z, t) * model.density(z, t)      # -(g^2/2) p', with g^2/2 = 1
    fig = plt.figure(figsize=(WIDTH, 2.45))
    ax = fig.add_axes([0.01, 0.03, 0.98, 0.95])
    fade(ax, x, np.minimum(p, q), bfs.PURPLE, 0.30, 0.03)
    ax.fill_between(x, p, q, where=q <= p, color=bfs.RED, alpha=0.55, lw=0, zorder=2)
    ax.fill_between(x, p, q, where=q >= p, color=bfs.BLUE, alpha=0.60, lw=0, zorder=2)
    ax.plot(x, p, color=bfs.PURPLE, lw=1.6, zorder=4)
    ax.plot(x, q, color=bfs.PURPLE_STRONG, lw=0.9, ls=(0, (4, 2.5)), zorder=4)
    grid = np.linspace(-2.7, 2.7, 15)
    longest = np.abs(flux(grid)).max()
    for z in grid:
        J = float(flux(np.array(z)))
        if abs(J) > 0.05 * longest:
            size = 0.33 * J / longest
            arrow(ax, (z - size / 2, 0.050), (z + size / 2, 0.050), bfs.TEAL, 1.3, mutation_scale=7)
    peak = x[p.argmax()]
    ax.text(-abs(peak), p.max() + 0.014, "density falls", color=bfs.RED, ha="center", va="bottom")
    ax.text(abs(peak), p.max() + 0.014, "density falls", color=bfs.RED, ha="center", va="bottom")
    ax.text(0, q[len(x) // 2] + 0.016, "rises", color=bfs.BLUE, ha="center", va="bottom")
    ax.text(0, 0.013, "diffusion flux", color=bfs.TEAL, ha="center", va="center", fontsize=11)
    ax.text(2.28, 0.17, r"$p_t(x)$", color=bfs.PURPLE_STRONG, fontsize=13)
    bare(ax)
    ax.margins(0)
    ax.set(xlim=(-3.4, 3.4), ylim=(0, 0.325), xticks=[])
    save(fig, "fp_noise_alone")


# -- The derivation: one step split into a drift move (p -> q) and a noise move (q -> blurred q).
STEP_T, STEP = 0.1, 0.15                       # start time and an exaggerated step
SHRINK = 1.0 - STEP                            # u = y + f(y) * step = (1 - step) * y
KICK = model.G * np.sqrt(STEP)
moved_density = lambda u, m=SHRINK: model.density(u / m, STEP_T) / m


def blurred(x):
    """Exact average of q over Gaussian kicks: the variances add."""
    decay, var = model.moments(STEP_T)
    c, v = np.array(model.CENTERS) * decay * SHRINK, var * SHRINK**2 + KICK**2
    return sum(0.5 * np.exp(-(x - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v) for m in c)


def plain(fig, box, xlim, ylim):
    ax = fig.add_axes(box)
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    ax.plot(xlim, [0, 0], color=bfs.SPINE, lw=0.8, zorder=1)
    return ax


def transport():
    """The drift carries a strip from y to u: same area, new place, new width."""
    fig = plt.figure(figsize=(WIDTH, 3.75), dpi=230, facecolor="white")
    lim, tall = 3.0, 0.56
    ax = fig.add_axes([0.01, 0.0, 0.98, 0.885])
    low, high = 0.05, 0.86                               # the two baselines
    ax.set(xlim=(-lim, lim), ylim=(-0.05, high + tall - 0.08))
    ax.axis("off")
    x = np.linspace(-lim, lim, 700)
    p = model.density(x, STEP_T)
    fade(ax, x, high + p, bfs.PURPLE, 0.30, 0.03, bottom=high)
    ax.plot(x, high + p, color=bfs.PURPLE, lw=1.6, zorder=4)
    for base in (low, high):
        ax.plot([-lim, lim], [base, base], color=bfs.SPINE, lw=0.8, zorder=1)
    ax.text(0.0, high + 0.27, r"$p_t$", color=bfs.PURPLE_STRONG, fontsize=14, ha="center")
    ax.text(0.0, low + 0.27, r"$q$", color=bfs.PURPLE_STRONG, fontsize=14, ha="center")
    y0, y1 = -2.02, -1.72                                # the highlighted strip
    ys = np.linspace(y0, y1, 40)
    ax.fill_between(ys, high, high + model.density(ys, STEP_T), color=bfs.AMBER, alpha=0.55, lw=0, zorder=3)
    ax.text(y0 - 0.06, high + 0.35, r"$p_t(\mathbf{y})$", ha="right", va="center", fontsize=12.5)
    ax.text((y0 + y1) / 2, high - 0.018, r"$d\mathbf{y}$", ha="center", va="top", fontsize=12.5,
            bbox=dict(fc="white", ec="none", pad=0.6), zorder=8)
    starts = np.linspace(-2.8, 2.8, 29)
    lines = [ax.plot([], [], color=bfs.AMBER, lw=0.6, alpha=0.55, zorder=0.8)[0] for _ in starts]
    edges = [ax.plot([], [], color=bfs.AMBER, lw=1.2, zorder=0.85)[0] for _ in range(2)]
    curve = ax.plot([], [], color=bfs.PURPLE, lw=1.6, zorder=4)[0]
    before = ax.plot(x, low + p, color=bfs.PURPLE, lw=0.8, alpha=0.4, ls=(0, (3, 2)), zorder=2)[0]
    height = ax.text(0, 0, r"$q(\mathbf{u})$", ha="right", va="center", fontsize=12.5,
                     bbox=dict(fc="white", ec="none", pad=0.8), zorder=8)
    width = ax.text(0, low - 0.018, r"$d\mathbf{u}$", ha="center", va="top", fontsize=12.5)
    # The formula, with each factor above what it does.
    fig.text(0.5, 0.945, r"$q(\mathbf{u})\;=\;p_t(\mathbf{y})\,\cdot\,"
             r"\left|\det\frac{\partial\mathbf{y}}{\partial\mathbf{u}}\right|$", ha="center", va="center", fontsize=14)
    fig.text(0.995, 0.965, "same area,", ha="right", va="center", fontsize=11, color=bfs.AMBER)
    fig.text(0.995, 0.915, "narrower and taller", ha="right", va="center", fontsize=11, color=bfs.AMBER)
    gone = []

    def draw(progress):
        m = 1.0 - STEP * progress
        q = moved_density(x, m)
        for artist in gone:
            artist.remove()
        gone.clear()
        gone.append(fade(ax, x, low + q, bfs.PURPLE, 0.30, 0.03, bottom=low))
        gone.append(ax.fill_between(x, low, low + q, color="white", lw=0, zorder=0.9))   # hides the lines behind q
        us = ys * m
        gone.append(ax.fill_between(us, low, low + moved_density(us, m), color=bfs.AMBER, alpha=0.55, lw=0, zorder=3))
        ax.set(xlim=(-lim, lim), ylim=(-0.05, high + tall - 0.08))
        curve.set_data(x, low + q)
        for line, y in zip(lines, starts):
            line.set_data([y, y * m], [high, low])
        for line, y in zip(edges, (y0, y1)):
            line.set_data([y, y * m], [high, low])
        height.set_position((us[0] - 0.09, low + 0.42))
        width.set_position((us.mean(), low - 0.018))
        before.set_visible(progress > 0.02)
        return canvas(fig)

    area = np.trapezoid(model.density(ys, STEP_T), ys), np.trapezoid(moved_density(ys * SHRINK), ys * SHRINK)
    print(f"transport: strip area {area[0]:.4f} -> {area[1]:.4f}, height x{1 / SHRINK:.3f}")
    n = 28
    frames = [draw(ease(i / n)) for i in range(n + 1)]
    plt.close(fig)
    animate("fp_transport", frames, [1200] + [50] * (n - 1) + [2800], n, quality=82)


def blur():
    """A Gaussian window slides over q; the weighted average traces the new density."""
    x = np.linspace(-3.1, 3.1, 900)
    q, new = moved_density(x), blurred(x)
    e = np.linspace(-6, 6, 6001)
    weight = lambda d: np.exp(-d**2 / (2 * KICK**2)) / np.sqrt(2 * np.pi * KICK**2)
    test = np.array([-1.2, 0.0, 0.7])
    average = [np.trapezoid(moved_density(z - e) * weight(e), e) for z in test]
    assert np.allclose(average, blurred(test), atol=1e-6)
    fig = plt.figure(figsize=(WIDTH, 3.0), dpi=230, facecolor="white")
    ax = plain(fig, [0.01, 0.01, 0.98, 0.98], (-3.1, 3.1), (-0.225, 0.545))
    fade(ax, x, q, bfs.PURPLE, 0.26, 0.03)
    ax.plot(x, q, color=bfs.PURPLE, lw=1.6, zorder=4)
    ax.text(-1.88, 0.36, r"$q$", color=bfs.PURPLE_STRONG, fontsize=14, ha="right")
    trace = ax.plot([], [], color=bfs.TEAL, lw=1.9, zorder=6)[0]
    dot = ax.plot([], [], "o", ms=6, color=bfs.TEAL, mec="white", mew=0.9, zorder=8)[0]
    stem = ax.plot([], [], color=bfs.TEAL, lw=0.8, ls=(0, (3, 2)), zorder=5)[0]
    name = ax.text(2.02, 0.215, r"$p_{t+\Delta t}$", color=bfs.TEAL, fontsize=14)
    label = ax.text(0, -0.203, r"$x$", ha="center", va="center", fontsize=13)
    ax.text(-3.05, 0.505, r"$p_{t+\Delta t}(x)=\mathbb{E}_{\epsilon}\bigl[q(x-\epsilon)\bigr]$", fontsize=13.5, va="center")
    # The window hangs below the axis: where the particles arriving at x come from.
    deep = 0.155 / weight(0.0)
    ax.text(3.05, -0.16, "where particles\narriving at $x$ come from", ha="right", va="center", fontsize=10.5,
            color=bfs.MUTED, linespacing=1.3)
    gone = []

    def draw(z, done=False):
        for artist in gone:
            artist.remove()
        gone.clear()
        w = weight(x - z)
        share = np.clip(w / weight(0.0), 0, 1)
        gone.append(ax.fill_between(x, 0, -deep * w, color=bfs.TEAL, alpha=0.30, lw=0, zorder=2))
        # q is tinted by the same weights.
        tint = np.zeros((1, len(x), 4))
        tint[..., :3], tint[0, :, 3] = to_rgb(bfs.TEAL), 0.42 * share
        image = ax.imshow(tint, extent=(x[0], x[-1], 0, q.max()), aspect="auto", origin="lower", zorder=3)
        image.set_clip_path(MplPath(np.r_[np.c_[x, q], [[x[-1], 0], [x[0], 0]]]), ax.transData)
        gone.append(image)
        ax.set(xlim=(-3.1, 3.1), ylim=(-0.225, 0.545))
        k = x <= z if not done else slice(None)
        trace.set_data(x[k], new[k])
        value = float(blurred(np.array(z)))
        dot.set_data([z], [value])
        stem.set_data([z, z], [-0.18, value])
        label.set_position((z, -0.203))
        name.set_alpha(float(np.clip((z - 1.6) / 0.6, 0, 1)) if not done else 1)
        return canvas(fig)

    n = 56
    path = -2.6 + 5.2 * (np.arange(n + 1) / n)
    frames = [draw(z) for z in path]
    still = draw(0.0, done=True)
    plt.close(fig)
    animate("fp_blur", frames, [700] + [60] * (n - 1) + [2400], still, quality=82)


def taylor():
    """Average each Taylor term of q(x - e) over the kick e, as signed areas."""
    x0, sigma = -0.62, 0.30
    d = 1e-3
    q0 = float(moved_density(x0))
    q1 = float((moved_density(x0 + d) - moved_density(x0 - d)) / (2 * d))
    q2 = float((moved_density(x0 + d) - 2 * moved_density(x0) + moved_density(x0 - d)) / d**2)
    e = np.linspace(-3.4 * sigma, 3.4 * sigma, 601)
    weight = np.exp(-e**2 / (2 * sigma**2)) / np.sqrt(2 * np.pi * sigma**2)
    terms = (np.full_like(e, q0), -e * q1, 0.5 * e**2 * q2)
    means = [np.trapezoid(t * weight, e) for t in terms]
    print("taylor: q, q', q'' =", round(q0, 4), round(q1, 4), round(q2, 4), "averages", np.round(means, 5),
          "expected", round(q0, 5), 0, round(0.5 * sigma**2 * q2, 5))
    assert np.allclose(means, [q0, 0, 0.5 * sigma**2 * q2], atol=2e-3 * q0 + 5e-4)
    fig = plt.figure(figsize=(WIDTH, 2.75))
    size, gap = 0.285, 0.068
    peak = max(np.abs(t * weight).max() for t in terms)
    labels = ((r"$q(x)$", bfs.PURPLE_STRONG, r"$q(x)$", "stays"),
              (r"$-\,\epsilon\,q'(x)$", bfs.TEXT, r"$0$", "left and right cancel"),
              (r"$\frac{1}{2}\,\epsilon^2 q''(x)$", bfs.BLUE, r"$\frac{1}{2}\,g^2\Delta t\,q''(x)$", "both sides add"))
    for i, (t, (term, color, mean, note)) in enumerate(zip(terms, labels)):
        left = 0.004 + i * (size + gap)
        ax = plain(fig, [left, 0.265, size, 0.60], (e[0], e[-1]), (-0.80 * peak, 1.06 * peak))
        f = t * weight
        ax.plot([0, 0], [-0.78 * peak, 1.02 * peak], color=bfs.SPINE, lw=0.7, zorder=1)
        up = bfs.PURPLE if i == 0 else bfs.BLUE
        ax.fill_between(e, 0, f, where=f >= 0, color=up, alpha=0.38, lw=0, zorder=2)
        ax.fill_between(e, 0, f, where=f <= 0, color=bfs.RED, alpha=0.42, lw=0, zorder=2)
        ax.plot(e, f, color=bfs.PURPLE_STRONG if i == 0 else bfs.TEXT, lw=1.2, zorder=3)
        ax.text(e[-1], -0.03 * peak, r"$\epsilon$", ha="right", va="top", fontsize=12, color=bfs.MUTED)
        if i == 1:
            ax.text(-1.05 * sigma, -0.32 * peak, "$-$", ha="center", va="center", fontsize=15, color=bfs.RED)
            ax.text(1.05 * sigma, 0.32 * peak, "$+$", ha="center", va="center", fontsize=15, color=bfs.BLUE)
        mid = left + size / 2
        fig.text(mid, 0.935, term, ha="center", va="center", fontsize=13.5, color=color)
        fig.text(mid, 0.185, mean, ha="center", va="center", fontsize=13.5, color=color)
        fig.text(mid, 0.055, note, ha="center", va="center", fontsize=11, color=bfs.MUTED)
        if i < 2:
            for y in (0.935, 0.185):
                fig.text(mid + (size + gap) / 2, y, "$+$", ha="center", va="center", fontsize=15, color=bfs.TEXT)
    save(fig, "fp_taylor")


def check():
    rng = np.random.default_rng(0)
    n, steps = 100_000, 300
    times = np.linspace(0, model.T_END, steps + 1)
    xs = model.simulate_sde(model.sample_initial(n, rng), times, rng)
    x = np.linspace(-3.6, 3.6, 500)
    bins = np.linspace(-3.6, 3.6, 61)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), layout="constrained", sharey=True)
    for i, (ax, t) in enumerate(zip(axes, (0.0, 0.3, 1.5))):
        k = int(round(t / model.T_END * steps))
        count, _ = np.histogram(xs[k], bins=bins)
        hist = count / (n * np.diff(bins))
        ax.bar(bins[:-1], hist, width=np.diff(bins), align="edge", color=bfs.NEUTRAL, alpha=0.55,
               ec="white", lw=0.4, label="simulated particles")
        ax.plot(x, model.density(x, t), color=bfs.PURPLE, lw=1.6, label="exact density")
        bfs.style_axis(ax, r"$x$", r"$p_t(x)$" if i == 0 else "")
        ax.set_title(rf"$t={t:g}$")
        ax.set(xlim=(-3.6, 3.6), ylim=(0, 0.72), xticks=[-2, 0, 2], yticks=[0, 0.3, 0.6])
        mids = 0.5 * (bins[1:] + bins[:-1])
        exact = np.mean([model.density(mids + d, t) for d in np.linspace(-.06, .06, 21)], axis=0)
        print(f"t={t}: max |histogram - exact| = {np.abs(hist - exact).max():.4f}; "
              f"mean {xs[k].mean():+.4f}, var {xs[k].var():.4f} "
              f"(exact {model.moments(t)[1] + 1.7**2 * np.exp(-2 * t):.4f})")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=2, frameon=False)
    save(fig, "fp_simulation_check")


def sde_vs_ode():
    rng = np.random.default_rng(12)
    times = np.linspace(0, model.T_END, 301)
    quant = np.array([-0.45, -0.2, 0.0, 0.2, 0.45])
    x0 = np.r_[-1.7 + quant, 1.7 + quant]
    runs = (model.simulate_sde(x0, times, rng), model.simulate_ode(x0, times))
    tt, xx = np.meshgrid(np.linspace(0, model.T_END, 300), np.linspace(-3, 3, 300))
    cmap = LinearSegmentedColormap.from_list("p", ["#FFFFFF", bfs.PURPLE_LIGHT, "#B79EF6", bfs.PURPLE])
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), dpi=230, layout="constrained", sharey=True,
                             facecolor="white")
    moving = []
    for i, (ax, xs, name) in enumerate(zip(axes, runs, ("(a) SDE", "(b) Probability-flow ODE"))):
        ax.imshow(model.density(xx, tt), extent=(0, model.T_END, -3, 3), origin="lower",
                  aspect="auto", cmap=cmap, vmin=0, vmax=0.68, interpolation="bilinear")
        lines = ax.plot(times, xs, color=bfs.PURPLE_STRONG, lw=0.65 if i == 0 else 0.9)
        heads = [ax.plot([], [], "o", mfc=bfs.TEXT if x < 0 else "white", ms=4.6, mec=bfs.TEXT, mew=0.9,
                         zorder=6, clip_on=False)[0] for x in x0]
        moving.append((xs, lines, heads))
        bfs.style_axis(ax, r"$t$", r"$x$" if i == 0 else "")
        ax.margins(0)
        ax.set(xlim=(0, model.T_END), ylim=(-3, 3), xticks=[0, 0.5, 1], yticks=[-2, 0, 2])
        ax.set_title(name, loc="left")
    frames, count = [], 51
    for k in np.linspace(0, len(times) - 1, count).astype(int):
        for xs, lines, heads in moving:
            for j, (line, head) in enumerate(zip(lines, heads)):
                line.set_data(times[:k + 1], xs[:k + 1, j])
                head.set_data([times[k]], [xs[k, j]])
        frames.append(canvas(fig))
    plt.close(fig)
    animate("fp_sde_vs_ode", frames, [700] + [70] * (count - 2) + [2200], count - 1)

    # The ODE must reproduce the same marginal as the SDE.
    xT = model.simulate_ode(model.sample_initial(50_000, rng), times)[-1]
    _, var = model.moments(model.T_END)
    print(f"ODE at T: var {xT.var():.4f} (exact {var + 1.7**2 * np.exp(-2 * model.T_END):.4f})")


def render():
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["blender", "-b", "--factory-startup", "-P",
                        str(ROOT / "scripts/render_fokker_planck_scene.py"), "--", d], check=True)
        Image.open(Path(d) / "scene.png").save(SCENE, quality=92, method=6)
        ANCHORS.write_bytes((Path(d) / "anchors.json").read_bytes())


if __name__ == "__main__":
    if "--render" in sys.argv:
        render()
    if "--movies" in sys.argv:
        folder = sys.argv[sys.argv.index("--movies") + 1]
        paths_movie(folder)
        surface_movie(folder)
        sys.exit()
    only = [a for a in sys.argv[1:] if not a.startswith("--")]
    if only:                                  # e.g. noise_crossing check
        for name in only:
            globals()[name]()
        sys.exit()
    flux_slab()
    drift_crossing()
    noise_crossing()
    flux()
    noise_alone()
    transport()
    blur()
    taylor()
    check()
    sde_vs_ode()
