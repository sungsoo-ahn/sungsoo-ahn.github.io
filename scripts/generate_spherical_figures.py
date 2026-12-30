"""Generate the figures of the spherical equivariant layers post.

    uv run --with scikit-learn python scripts/spherical_layers_movies.py DATA_DIR
    blender -b --factory-startup -P scripts/render_spherical_layers.py -- DATA_DIR NAME   # for each NAME
    uv run python scripts/generate_spherical_figures.py DATA_DIR [name ...]

Needs LaTeX. Colors: purple is a positive value and amber a negative one, and stronger means larger. Arrows and outlines
are dark. The opening figure compares two models in teal and rose.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

import blog_figure_style as bfs
import spherical_layers_model as model
from generate_fokker_planck_figures import animate, arrow, canvas, save
from spherical_layers_movies import AXIS, COLUMNS, SIDES, STEP, on_page, split_table, turn

AMBER, TEAL, ROSE, INDIGO, INK = "#D98410", "#17877E", "#C93F62", "#4F62E0", "#3A2E4D"
SIGNED = LinearSegmentedColormap.from_list("signed", ["#D98410", "#F6CD8F", "#FFFFFF", "#B9A3F6", "#6B40E8"])
W = 7.2


def on_white(render):
    """Flatten first: resampling transparent pixels would leave dark fringes."""
    flat = Image.new("RGB", render.size, "white")
    flat.paste(render, mask=render.getchannel("A"))
    return flat


def picture(fig, box, path):
    ax = fig.add_axes(box)
    ax.imshow(np.asarray(on_white(Image.open(path))), interpolation="lanczos")
    ax.axis("off")
    return ax


def count(folder, name):
    return len(list(folder.glob(f"{name}_[0-9][0-9][0-9].png")))


def label(fig, x, y, text, size=12.5, color=bfs.TEXT, **kw):
    return fig.text(x, y, text, fontsize=size, color=color, **{"ha": "center", "va": "center", **kw})


def key(fig, x, y, low="negative", high="positive", width=0.13):
    """The one meaning of the colors, as a small scale centered at x."""
    height = 0.085 / fig.get_figheight()
    ax = fig.add_axes([x - width / 2, y - height / 2, width, height])
    ax.imshow(np.linspace(-1, 1, 101)[None], cmap=SIGNED, aspect="auto")
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color=bfs.SPINE, linewidth=0.7)
    label(fig, x - width / 2 - 0.012, y, low, 11, AMBER, ha="right")
    label(fig, x + width / 2 + 0.012, y, high, 11, bfs.PURPLE, ha="left")


def forces(folder):
    error = 100 * np.load(folder / "forces_error.npy")
    n, frames = error.shape[1], []
    angle = 360 * np.arange(n + 1) / n
    for f in range(n):
        fig = plt.figure(figsize=(W, 4.75), dpi=200, facecolor="white")
        picture(fig, [0, 0.31, 1, 0.64], folder / f"forces_{f:03d}.png")
        label(fig, 0.25, 0.955, "equivariant layer", 14, TEAL)
        label(fig, 0.75, 0.955, "plain network", 14, ROSE)
        ax = fig.add_axes([0.13, 0.125, 0.83, 0.18])
        for e, c in zip(error, (TEAL, ROSE)):
            e = np.append(e, e[0])
            ax.plot(angle, e, color=c, lw=1.2, alpha=0.35)
            ax.plot(angle[:f + 1], e[:f + 1], color=c, lw=2.4)
            ax.plot(angle[f], e[f], "o", color=c, ms=7, clip_on=False, zorder=5)
        ax.set(xlim=(0, 360), ylim=(-12, 390), xticks=[0, 90, 180, 270, 360], yticks=[0, 200],
               yticklabels=[r"$0\%$", r"$200\%$"], xticklabels=[rf"${a}^\circ$" for a in (0, 90, 180, 270, 360)])
        ax.set_xlabel("how far the molecule has turned", labelpad=2)
        ax.set_ylabel("force error", labelpad=3)
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_forces", frames, [900] + [70] * (n - 1), n // 4, quality=78, whole=True)


def circle(_, n=90):
    """Turning cos(m phi) turns its two coefficients m times as fast."""
    phi, frames = np.linspace(0, 2 * np.pi, 721), []
    for f in range(n):
        a = 2 * np.pi * f / n
        fig = plt.figure(figsize=(W, 3.95), dpi=200, facecolor="white")
        for m in range(4):
            x0 = 0.115 + 0.222 * m
            ax = fig.add_axes([x0, 0.485, 0.215, 0.215 * W / 3.95])
            r = np.cos(m * (phi - a))
            for sign, color in ((1, bfs.PURPLE), (-1, "#EFA02F")):
                q = np.where(sign * r > 0, np.abs(r), 0)
                ax.fill(q * np.cos(phi), q * np.sin(phi), color=color, lw=0)
            ax.plot(np.cos(phi), np.sin(phi), color=bfs.SPINE, lw=0.8)
            ax.plot([1.0 * np.cos(a), 1.13 * np.cos(a)], [1.0 * np.sin(a), 1.13 * np.sin(a)], color=bfs.TEXT, lw=2.4)
            ax.set(xlim=(-1.17, 1.17), ylim=(-1.17, 1.17), aspect="equal")
            ax.axis("off")
            label(fig, x0 + 0.1075, 0.945, rf"$m={m}$", 13)
            low = fig.add_axes([x0 + 0.03, 0.09, 0.155, 0.155 * W / 3.95])
            if m == 0:
                low.plot([-1.05, 1.05], [0, 0], color=bfs.SPINE, lw=0.9)
                tip = (1, 0)
            else:
                low.plot(np.cos(phi), np.sin(phi), color=bfs.SPINE, lw=0.9)
                low.plot([-1.05, 1.05], [0, 0], color=bfs.GRID, lw=0.8)
                low.plot([0, 0], [-1.05, 1.05], color=bfs.GRID, lw=0.8)
                tip = (np.cos(m * a), np.sin(m * a))
            arrow(low, (0, 0), tip, TEAL, lw=2.4)
            low.set(xlim=(-1.17, 1.17), ylim=(-1.17, 1.17), aspect="equal")
            low.axis("off")
            text = "never moves" if m == 0 else "turns at the same speed" if m == 1 else f"turns {m} times as fast"
            label(fig, x0 + 0.1075, 0.045, text, 10.5, TEAL)
        label(fig, 0.055, 0.68, "pattern", 12, bfs.PURPLE, rotation=90)
        label(fig, 0.055, 0.29, "coefficients", 12, TEAL, rotation=90)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_circle", frames, [80] * n, n // 9, whole=True)


def pyramid(folder):
    frames, h = [], W * 740 / 1240 / 0.93
    for f in range(count(folder, "pyramid")):
        fig = plt.figure(figsize=(W, h * 1.05), dpi=200, facecolor="white")
        high = 0.93 * W * 740 / 1240 / (h * 1.05)
        picture(fig, [0.07, 0.065, 0.93, high], folder / f"pyramid_{f:03d}.png")
        unit = 0.93 / 10.6
        up = unit * W / (h * 1.05)
        for l in range(4):
            label(fig, 0.05, 0.065 + high / 2 + up * (2.28 - 1.52 * l), rf"$\ell={l}$", 14, bfs.PURPLE_STRONG)
        for m in range(-3, 4):
            label(fig, 0.535 + unit * 1.5 * m, 0.035, rf"$m={m}$", 12, bfs.MUTED)
        key(fig, 0.855, 0.9, width=0.09)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_harmonics", frames, [80] * len(frames), 0, quality=78, whole=True)


NAMES = [r"$Y_2^{-2}$", r"$Y_2^{-1}$", r"$Y_2^{0}$", r"$Y_2^{1}$", r"$Y_2^{2}$"]


def mix(folder):
    d, frames, times, h = np.load(folder / "mix_numbers.npz"), [], [], 5.0
    c, done = np.round(d["weights"], 3) + 0.0, d["done"]
    high = W * 790 / 1440 / h
    low, unit = 0.12, 1 / 12.0
    def at(up):
        return low + high / 2 + up * unit * W / h
    built = int(np.argmax(done.min(1) >= 1))
    for f in range(len(c)):
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        picture(fig, [0, low, 1, high], folder / f"mix_{f:03d}.png")
        for k in range(5):
            x, on = 0.5 + 2.3 * (k - 2) * unit, 0.25 + 0.75 * done[f, k]
            veil = fig.add_axes([x - 0.093, at(1.0), 0.186, at(3.1) - at(1.0)])     # terms still waiting are pale
            veil.patch.set(facecolor="white", alpha=1 - on)
            veil.set(xticks=[], yticks=[])
            for spine in veil.spines.values():
                spine.set_visible(False)
            value = round(c[f, k], 2) + 0.0
            color = bfs.PURPLE if value > 0 else AMBER if value < 0 else bfs.MUTED
            label(fig, x, 0.955, NAMES[k], 13.5, alpha=on)
            label(fig, x, at(0.78), rf"$\times\,({value:+.2f})$", 12, color, alpha=on)
            if k:
                label(fig, x - 1.15 * unit, at(2.05), r"$+$", 17, bfs.TEXT, alpha=on)
        full = done[f].min() >= 1
        count = int((done[f] > 0.5).sum())
        label(fig, 0.5 - 2.75 * unit, 0.105, "all five added to a sphere" if full else
              "a plain sphere" if count == 0 else f"{count} of 5 added", 12.5, bfs.PURPLE_STRONG)
        label(fig, 0.5 + 2.75 * unit, 0.105, r"$Y_2^0$, turned", 12.5, bfs.PURPLE_STRONG)
        label(fig, 0.5, at(-1.45), r"$=$", 26, bfs.TEXT, alpha=1.0 if full else 0.12)
        key(fig, 0.5, 0.03, "pulled in", "pushed out")
        frames.append(canvas(fig))
        plt.close(fig)
        settled = f <= built and np.all((done[f] == 0) | (done[f] == 1))
        times.append(2200 if f == built else 900 if f == 0 else 450 if settled else 70)
    animate("eq_mix", frames, times, built, quality=78, whole=True)


def stretch(folder):
    swing, frames, h = np.load(folder / "stretch_swing.npy"), [], 2.45
    text = [r"along $x\!=\!y$", r"along $y\!=\!z$", r"along $z$", r"along $x\!=\!z$", r"along $x$"]
    for f in range(len(swing)):
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        high = W * 330 / 1440 / h
        picture(fig, [0, 0.21, 1, high], folder / f"stretch_{f:03d}.png")
        for k in range(5):
            x = 0.5 + 2.35 * (k - 2) / 11.8
            label(fig, x, 0.915, rf"$f^{{(2)}}_{{{k - 2}}}$", 13)
            label(fig, x, 0.17, text[k], 11, bfs.MUTED)
        track = fig.add_axes([0.16, 0.03, 0.20, 0.07])
        track.plot([-1, 1], [0, 0], color=bfs.SPINE, lw=1.4)
        track.plot(swing[f], 0, "o", ms=8, color=INK, clip_on=False)
        track.text(-1.1, 0, r"$f<0$", ha="right", va="center", fontsize=11.5)
        track.text(1.1, 0, r"$f>0$", ha="left", va="center", fontsize=11.5)
        track.set(xlim=(-1.02, 1.02), ylim=(-1, 1))
        track.axis("off")
        for t in track.texts:
            t.set_clip_on(False)
        key(fig, 0.75, 0.065, "pulled in", "pushed out")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_stretch", frames, [75] * len(frames), len(frames) // 4, quality=78, whole=True)


def number(value):
    """Two decimals without the leading zero, so that it fits in a cell."""
    text = f"{abs(value):.2f}".lstrip("0") if abs(value) < 0.995 else f"{abs(value):.2f}"
    return "$0$" if abs(value) < 0.005 else rf"${'-' if value < 0 else ''}{text}$"


def grid(fig, box, values, limit, size, alpha=1.0, edge=bfs.SPINE, show=None):
    """Colored cells with their numbers."""
    values = np.atleast_2d(values)
    rows, cols = values.shape
    ax = fig.add_axes(box)
    ax.imshow(np.where(True if show is None else show, values, 0), cmap=SIGNED, vmin=-limit, vmax=limit,
              extent=(0, cols, rows, 0), aspect="auto", alpha=alpha)
    for i in range(1, rows):
        ax.axhline(i, color="white", lw=1.6)
    for i in range(1, cols):
        ax.axvline(i, color="white", lw=1.6)
    for i in range(rows):
        for j in range(cols):
            if show is None or show[i, j]:
                v = values[i, j]
                ax.text(j + 0.5, i + 0.52, number(v), ha="center", va="center", fontsize=size, alpha=alpha,
                        color="white" if abs(v) > 0.72 * limit else bfs.TEXT)
    ax.add_patch(Rectangle((0, 0), cols, rows, fill=False, ec=edge, lw=1.3, clip_on=False, alpha=alpha))
    ax.set(xlim=(0, cols), ylim=(rows, 0))
    ax.axis("off")
    return ax


def outline(ax, i, j, color=bfs.TEXT, alpha=1.0):
    ax.add_patch(Rectangle((j + 0.03, i + 0.03), 0.94, 0.94, fill=False, ec=color, lw=2.2, clip_on=False, zorder=6, alpha=alpha))


def axis_names(fig, center, length, h, size=11, alpha=1.0):
    """Number the ends of the three axes; `center` is in fractions of the figure."""
    for k, e in enumerate(np.eye(3)):
        x, y = on_page((length + 0.17) * e, (center[0], center[1] * h / W), 12)
        label(fig, x, y * W / h, str(k + 1), size, bfs.MUTED, alpha=alpha)


def table(folder):
    """Arrows to coordinates to products: first cell by cell, then turning."""
    d, h = np.load(folder / "pieces_numbers.npz"), 3.85
    xs, ys, low, high = d["x"], d["y"], 0.145, W * 560 / 1440 / 3.85
    cell, x0, y0 = 0.076, 0.522 - 0.076, 0.235
    tall = cell * W / h
    middle = low + high / 2 - 0.15 / 12 * W / h

    def draw(f, step=None):
        x, y = xs[f], ys[f]
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        picture(fig, [0, low, 1, high], folder / f"table_{f:03d}.png")
        for c, v, name, color, mark in zip(SIDES, (x, y), "xy", (INK, INK), step or (None, None)):
            axis_names(fig, (c, middle), 1.55, h)
            label(fig, c, 0.95, rf"$\mathbf{{{name}}}$", 16, color)
            if mark is not None:                                         # mark the step along one axis
                corner = np.concatenate([[np.zeros(3)], np.cumsum(np.diag(v), axis=0)]) * STEP
                ends = np.array([on_page(p, (c, middle * h / W), 12) for p in corner[mark:mark + 2]])
                fig.add_artist(plt.Line2D(ends[:, 0], ends[:, 1] * W / h, color=color, lw=13, alpha=0.28, solid_capstyle="round"))
                spot = ends.mean(0)
                label(fig, spot[0] + (0.035 if mark == 2 else 0), spot[1] * W / h - (0 if mark == 2 else 0.055),
                      rf"${name}_{mark + 1}$", 13, color)
        done = np.ones((3, 3), bool) if step is None else np.arange(9).reshape(3, 3) <= 3 * step[0] + step[1]
        left = x0 - 0.5 * cell
        body = grid(fig, [left, y0, 3 * cell, 3 * tall], np.outer(x, y), 0.8, 11.5, show=done)
        side = grid(fig, [left - cell - 0.014, y0, cell, 3 * tall], x[:, None], 1.0, 11.5, edge=INK)
        top = grid(fig, [left, y0 + 3 * tall + 0.028, 3 * cell, tall], y, 1.0, 11.5, edge=INK)
        for k in range(3):
            label(fig, left - cell - 0.03, y0 + (2.5 - k) * tall, str(k + 1), 10.5, bfs.MUTED)
            label(fig, left + (k + 0.5) * cell, y0 + 4 * tall + 0.055, str(k + 1), 10.5, bfs.MUTED)
        if step:
            i, j = step
            outline(side, i, 0, INK), outline(top, 0, j, INK), outline(body, i, j)
            text = rf"$x_{i + 1}\,y_{j + 1} = ({number(x[i])[1:-1]}) \times ({number(y[j])[1:-1]}) = {number(x[i] * y[j])[1:-1]}$"
        else:
            text = r"each cell is a step of $\mathbf{x}$ times a step of $\mathbf{y}$"
        label(fig, 0.5, 0.125, text, 12.5)
        key(fig, 0.5, 0.04)
        image = canvas(fig)
        plt.close(fig)
        return image

    frames = [draw(0, (i, j)) for i in range(3) for j in range(3)] + [draw(0)]
    times = [1100] * 3 + [650] * 6 + [1500]
    frames += [draw(f) for f in range(1, len(xs))]
    animate("eq_table", frames, times + [110] * (len(xs) - 1), 5, quality=78, whole=True)


def area(_):
    """Each product is a rectangle; mirrored rectangles leave the area between the arrows."""
    x, y, h = np.array([0.9, 0.4]), np.array([0.5, 0.8]), 4.2
    near, far = (np.array([0.42, 1.0]), 2.0), (np.array([1.85, 2.32]), 0.95)
    corner, cell, unit = np.array([4.72, 3.22]), 1.06, 1.0                # the table, in inches
    frames, times = [], []
    ease = lambda t: t * t * (3 - 2 * t)
    size = lambda p: 0.5 * abs(np.dot(p[:, 0], np.roll(p[:, 1], -1)) - np.dot(p[:, 1], np.roll(p[:, 0], -1)))
    box = lambda x0, y0, w, t: np.array([[x0, y0], [x0 + w, y0], [x0 + w, y0 + t], [x0, y0 + t]])
    whole = x[0] * y[1] - x[1] * y[0]
    span = lambda a, b: np.array([[0, 0], a, a + b, b])

    def draw(ms, view=near, angle=0.0, shown=4, sweep=1.0, step=None, shapes=(), lines=(), ringed=(), marks=()):
        """`shapes` are (corners in inches or plane units, color, alpha, in_plane)."""
        c, s = np.cos(angle), np.sin(angle)
        turned = np.array([[c, -s], [s, c]])
        a, b = turned @ x, turned @ y
        origin, scale = view
        at = lambda p: origin + scale * np.asarray(p)
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set(xlim=(0, W), ylim=(0, h))
        ax.axis("off")
        # the plane
        t = (scale - far[1]) / (near[1] - far[1])
        lo, hi = -1.5 + 1.38 * t, 1.62 - 0.1 * t
        for k, unit_vector in enumerate(np.eye(2)):
            top = hi - (0.2 * t if k else 0)
            ax.plot(*np.array([at(lo * unit_vector), at(top * unit_vector)]).T, color=bfs.SPINE, lw=1.1, zorder=1)
            ax.text(*(at(top * unit_vector) + (np.array([0.1, 0]) if k == 0 else np.array([0, 0.1]))), str(k + 1), ha="center",
                    va="center", fontsize=11, color=bfs.MUTED)
        for points, color, alpha, in_plane in shapes:
            points = at(points) if in_plane else points
            ax.add_patch(plt.Polygon(points, closed=True, facecolor=color, edgecolor="none", alpha=0.42 * alpha, zorder=2))
            ax.add_patch(plt.Polygon(points, closed=True, facecolor="none", edgecolor=color, lw=1.6, alpha=alpha, zorder=2.1))
        # x walks along axis 1 first, y along axis 2 first, so the two paths never overlap
        paths = {"x": [((0, 0), (a[0], 0)), ((a[0], 0), a)], "y": [((0, b[1]), b), ((0, 0), (0, b[1]))]}
        for name, v, n in (("x", a, 0), ("y", b, 1)):
            for k, ends in enumerate(paths[name]):
                ends = np.array([at(p) for p in ends])
                if step and step[n] == k:
                    ax.plot(*ends.T, color=INK, lw=12, alpha=0.22, solid_capstyle="round", zorder=2.5)
                    push = {("x", 0): (0, -0.2), ("x", 1): (0.2, 0), ("y", 0): (0, 0.2), ("y", 1): (-0.22, 0)}[name, k]
                    ax.text(*(ends.mean(0) + push), rf"${name}_{k + 1}$", ha="center", va="center", fontsize=14, color=INK)
                ax.plot(*ends.T, color=bfs.PURPLE if v[k] >= 0 else "#EFA02F", lw=3.2, solid_capstyle="round", zorder=3)
            arrow(ax, at((0, 0)), at(v), INK, lw=3)
            away = v / np.linalg.norm(v)
            ax.text(*(at(v) + 0.2 * away), rf"$\mathbf{{{name}}}$", ha="center", va="center", fontsize=15, color=INK, zorder=6)
        for p, text, color in marks:
            ax.text(*at(p), text, ha="center", va="center", fontsize=13.5, color=color, zorder=7)
        # the table: rows are as tall as the steps of x, columns as wide as the steps of y
        for i in range(2):
            for j in range(2):
                left, top = corner + (j * cell, -i * cell)
                ax.add_patch(Rectangle((left, top - cell), cell, cell, facecolor="none", edgecolor=bfs.GRID, lw=1, zorder=1))
                order = 2 * i + j
                if order < shown:
                    part = sweep if order == shown - 1 else 1.0
                    value = a[i] * b[j]
                    wide, tall = abs(b[j]) * unit, abs(a[i]) * unit
                    ax.add_patch(Rectangle((left + (cell - wide) / 2, top - (cell + tall) / 2), wide * part, tall, zorder=2,
                                           facecolor=SIGNED(0.5 + 0.5 * value / 1.35), edgecolor=INK if (i, j) in ringed else bfs.SPINE,
                                           lw=2.2 if (i, j) in ringed else 0.9))
                    if part == 1:
                        ax.text(left + cell / 2, top - cell / 2, number(value), ha="center", va="center", fontsize=12.5,
                                color=INK, zorder=5)
        for k in range(2):
            for v, other, vertical in ((a, 0, True), (b, 1, False)):
                color = bfs.PURPLE if v[k] >= 0 else "#EFA02F"
                along = k * cell + (cell - abs(v[k]) * unit) / 2
                start = corner + ((-0.11, -along) if vertical else (along, 0.11))
                end = start + ((0, -abs(v[k]) * unit) if vertical else (abs(v[k]) * unit, 0))
                if step and step[other] == k:
                    ax.plot(*np.array([start, end]).T, color=INK, lw=12, alpha=0.22, solid_capstyle="round", zorder=2)
                ax.plot(*np.array([start, end]).T, color=color, lw=3.2, solid_capstyle="round", zorder=3)
                spot = corner + ((-0.5, -(k + 0.5) * cell) if vertical else ((k + 0.5) * cell, 0.4))
                text = rf"${'x' if vertical else 'y'}_{k + 1}$"
                if vertical:
                    ax.text(*(spot + (0, 0.11)), text, ha="center", va="center", fontsize=13.5, color=INK)
                    ax.text(*(spot - (0, 0.12)), number(v[k]), ha="center", va="center", fontsize=11.5, color=INK)
                else:
                    ax.text(*(spot - (0.22, 0)), text, ha="center", va="center", fontsize=13.5, color=INK)
                    ax.text(*(spot + (0.16, 0)), number(v[k]), ha="center", va="center", fontsize=11.5, color=INK)
        key(fig, (corner[0] + cell) / W, 0.82 / h)
        for k, text in enumerate(lines):
            ax.text(W / 2, 0.47 - 0.29 * k if len(lines) > 1 else 0.33, text, ha="center", va="center", fontsize=13, color=INK)
        frames.append(canvas(fig))
        times.append(ms)
        plt.close(fig)

    # 1. every cell is a rectangle
    for k, (i, j) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        text = rf"$x_{i + 1}\,y_{j + 1} = ({number(x[i])[1:-1]}) \times ({number(y[j])[1:-1]}) = {number(x[i] * y[j])[1:-1]}$"
        for t in np.linspace(0, 1, 7)[1:]:
            draw(60 if t < 1 else 1200, shown=k + 1, sweep=ease(t), step=(i, j), lines=[text], ringed=[(i, j)])
    # 2. the mirrored pair moves into the plane
    pair = [(0, 1), (1, 0)]
    big, small = box(0, 0, x[0], y[1]), box(0, 0, y[0], x[1])
    to_page = lambda p: near[0] + near[1] * p
    amber = "#E8921B"
    first = corner + (1.5 * cell, -0.5 * cell) + unit * (box(0, 0, x[0], y[1]) - (x[0] / 2, y[1] / 2)) @ np.array([[0, -1], [1, 0]])
    second = corner + (0.5 * cell, -1.5 * cell) + unit * (small - small.mean(0))
    text1 = r"$x_1$ and $y_2$ are at right angles: their product is a rectangle"

    def fly(p, q, t):
        """Move, scale and turn (never distort) rectangle p into rectangle q."""
        z = lambda r: (r - r.mean(0)) @ np.array([1, 1j])
        ratio = z(q)[0] / z(p)[0]
        w = z(p) * abs(ratio) ** t * np.exp(1j * t * np.angle(ratio))
        middle = (1 - t) * p.mean(0) + t * q.mean(0)
        return np.c_[w.real, w.imag] + middle

    for t in np.linspace(0, 1, 13):
        draw(60 if t < 1 else 1500, step=(0, 1), ringed=pair[:1], lines=[text1],
             shapes=[(fly(first, to_page(big), ease(t)), bfs.PURPLE, 1, False)],
             marks=[((0.68, 0.62), r"$x_1 y_2$", bfs.PURPLE)] if t == 1 else ())
    text2 = r"take away the mirrored cell, $x_2\,y_1$"
    purple = (big, bfs.PURPLE, 1, True)
    for t in np.linspace(0, 1, 13):
        draw(60 if t < 1 else 1500, step=(1, 0), ringed=pair[1:], lines=[text2],
             shapes=[purple, (fly(second, to_page(small), ease(t)), amber, 1, False)],
             marks=[((0.68, 0.62), r"$x_1 y_2$", bfs.PURPLE)] + ([((0.25, -0.1), r"$x_2 y_1$", AMBER)] if t == 1 else []))
    strip, text3 = x[1] * y[0] / y[1], r"reshape it, keeping its area, and cut it off"
    for t in np.linspace(0, 1, 13)[1:]:
        e = ease(t)
        tall = x[1] + e * (y[1] - x[1])
        wide = x[1] * y[0] / tall
        piece = box(e * (x[0] - strip), 0, wide, tall)
        assert np.isclose(size(piece), x[1] * y[0])
        draw(65 if t < 1 else 700, ringed=pair, lines=[text3], shapes=[purple, (piece, amber, 1, True)])
    rest = box(0, 0, x[0] - strip, y[1])
    for t in np.linspace(0, 1, 7)[1:]:
        draw(65 if t < 1 else 700, ringed=pair, lines=[text3],
             shapes=[(rest, bfs.PURPLE, 1, True), (box(x[0] - strip, 0, strip, y[1]), amber, 1 - t, True)])
    text4 = r"let the rest lean over, which also keeps its area"
    for t in np.linspace(0, 1, 11)[1:]:                                  # slide the top edge until one side is y
        p = span(np.array([x[0] - strip, 0]), np.array([ease(t) * y[0], y[1]]))
        assert np.isclose(size(p), whole)
        draw(65 if t < 1 else 350, ringed=pair, lines=[text4], shapes=[(p, bfs.PURPLE, 1, True)])
    for t in np.linspace(0, 1, 11)[1:]:                                  # slide the other side along y until it is x
        p = span(np.array([x[0] - strip, 0]) + ease(t) * x[1] / y[1] * y, y)
        assert np.isclose(size(p), whole)
        draw(65 if t < 1 else 100, ringed=pair, lines=[text4], shapes=[(p, bfs.PURPLE, 1, True)])
    assert np.allclose(p, span(x, y))
    done = [rf"mirrored cells: $x_1 y_2 - x_2 y_1 = {number(whole)[1:-1]}$, the area between the arrows",
            rf"diagonal cells: $x_1 y_1 + x_2 y_2 = {number(x @ y)[1:-1]}$, how well the arrows line up"]
    middle = lambda q: [(0.7 * (x + y) @ np.array([[np.cos(q), np.sin(q)], [-np.sin(q), np.cos(q)]]), number(whole), INK)]
    draw(2200, lines=done[:1], ringed=pair, shapes=[(p, bfs.PURPLE, 1, True)], marks=middle(0))
    still = len(frames) - 1
    # 3. everything turns
    for t in np.linspace(0, 1, 11)[1:]:
        e = ease(t)
        view = (near[0] + e * (far[0] - near[0]), near[1] + e * (far[1] - near[1]))
        draw(60 if t < 1 else 900, view=view, lines=done, shapes=[(p, bfs.PURPLE, 1, True)], marks=middle(0))
    for q in np.linspace(0, 2 * np.pi, 73)[1:]:
        c, s = np.cos(q), np.sin(q)
        turned = np.array([[c, -s], [s, c]])
        a, b = turned @ x, turned @ y
        assert np.isclose(a[0] * b[1] - a[1] * b[0], whole) and np.isclose(a @ b, x @ y)
        draw(100, view=far, angle=q, lines=done, shapes=[(span(a, b), bfs.PURPLE, 1, True)], marks=middle(q))
    times[-1] = 1200
    animate("eq_area", frames, times, still, quality=80)
    return frames


def pieces(folder):
    """The table of products as a sum of three tables, each above the object that it describes."""
    d, h = np.load(folder / "pieces_numbers.npz"), 5.1
    xs, ys, cell, base = d["x"], d["y"], 0.189 / 3, 0.55
    tall = cell * W / h
    heads = ["all nine products", "degree 0", "degree 1", "degree 2"]
    notes = ["$x_a\\,y_b$", "average of\nthe diagonal", "half the difference\nof mirrored cells", "what is left"]
    objects = ["two arrows", "a ball", r"the arrow $\frac{1}{2}\,\mathbf{x}\times\mathbf{y}$", "a stretch"]

    def draw(f, shown):
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        high, low = W * 370 / 1440 / h, 0.105
        picture(fig, [0, low, 1, high], folder / f"pieces_{f:03d}.png")
        whole = np.outer(xs[f], ys[f])
        for k, (c, t) in enumerate(zip(COLUMNS, (whole, *split_table(whole)))):
            on = 1.0 if k == 0 else 0.1 + 0.9 * shown[k - 1]
            veil = fig.add_axes([c - 0.12, low, 0.24, high])
            veil.patch.set(facecolor="white", alpha=1 - on)
            veil.set(xticks=[], yticks=[])
            for spine in veil.spines.values():
                spine.set_visible(False)
            axis_names(fig, (c, low + high / 2), AXIS, h, 10, on)
            ax = grid(fig, [c - 1.5 * cell, base, 3 * cell, 3 * tall], t, 0.8, 10, on)
            for i in range(3):
                label(fig, c - 1.5 * cell - 0.012, base + (2.5 - i) * tall, str(i + 1), 8.5, bfs.MUTED, alpha=on)
                label(fig, c + (i - 1) * cell, base + 3 * tall + 0.018, str(i + 1), 8.5, bfs.MUTED, alpha=on)
                if k in (1, 3):
                    outline(ax, i, i, INK, on)
            if k == 2:
                for i, j in ((1, 2), (2, 0), (0, 1)):
                    outline(ax, i, j, INK, on)
            label(fig, c, 0.965, heads[k], 13, bfs.PURPLE_STRONG, alpha=on)
            label(fig, c, 0.503, notes[k], 10.5, bfs.MUTED, alpha=on)
            label(fig, c, 0.085, objects[k], 12, alpha=on)
            if k:
                label(fig, (COLUMNS[k - 1] + c) / 2 - 0.004, base + 1.5 * tall, "$=$" if k == 1 else "$+$", 18, alpha=on)
        for v, name in ((xs[f], "x"), (ys[f], "y")):                      # name the arrows at their tips
            tip = on_page(1.15 * v + 0.2 * v, (COLUMNS[0], (low + high / 2) * h / W), 12)
            label(fig, tip[0], tip[1] * W / h, rf"$\mathbf{{{name}}}$", 13, INK)
        key(fig, 0.5, 0.028, "negative, pulled in", "positive, pushed out")
        image = canvas(fig)
        plt.close(fig)
        return image

    frames, times, steps = [draw(0, (0, 0, 0))], [1200], 6
    for k in range(3):
        for i in range(1, steps + 1):
            frames.append(draw(0, [1.0] * k + [i / steps] + [0.0] * (2 - k)))
            times.append(55 if i < steps else 1500)
    built = len(frames) - 1
    times[-1] = 2500
    frames += [draw(f, (1, 1, 1)) for f in range(1, len(xs))]
    animate("eq_pieces", frames, times + [110] * (len(xs) - 1), built, quality=78, whole=True)


def blocks(_, n=90):
    """The 9x9 matrix acting on the products, before and after the change of basis."""
    c, frames = model.full_basis(1, 1), []
    for f in range(n):
        r = turn((0.55, 0.25, 1.0), 2 * np.pi * (f / n))
        big = np.kron(model.wigner(1, r), model.wigner(1, r))
        fig = plt.figure(figsize=(W, 3.75), dpi=200, facecolor="white")
        for x0, matrix, title in ((0.03, big, r"$D^{(1)}\otimes D^{(1)}$"), (0.575, c @ big @ c.T, r"$C\,(D^{(1)}\otimes D^{(1)})\,C^\top$")):
            ax = fig.add_axes([x0, 0.115, 0.395, 0.395 * W / 3.75])
            ax.imshow(matrix, cmap=SIGNED, vmin=-1, vmax=1, extent=(0, 9, 9, 0))
            for k in range(10):
                ax.axhline(k, color="white", lw=1.0), ax.axvline(k, color="white", lw=1.0)
            ax.add_patch(Rectangle((0, 0), 9, 9, fill=False, ec=bfs.SPINE, lw=1.0, clip_on=False))
            ax.set(xlim=(0, 9), ylim=(9, 0))
            ax.axis("off")
            label(fig, x0 + 0.1975, 0.945, title, 14)
            if x0 > 0.5:
                for start, size, color in ((0, 1, INK), (1, 3, INK), (4, 5, INK)):
                    ax.add_patch(Rectangle((start, start), size, size, fill=False, ec=color, lw=2.4, clip_on=False))
                ax.text(1.35, 0.5, "degree 0", color=INK, fontsize=11.5, va="center")
                ax.text(4.35, 2.5, "degree 1", color=INK, fontsize=11.5, va="center")
                ax.text(3.65, 6.5, "degree 2", color=INK, fontsize=11.5, va="center", ha="right")
        mid = fig.add_axes([0.435, 0.4, 0.13, 0.25])
        arrow(mid, (0.12, 0.42), (0.88, 0.42), bfs.MUTED, lw=1.8)
        mid.text(0.5, 0.72, "change\nof basis", ha="center", va="center", fontsize=11.5, color=bfs.MUTED)
        mid.set(xlim=(0, 1), ylim=(0, 1))
        mid.axis("off")
        label(fig, 0.2275, 0.05, "every entry can be nonzero", 11, bfs.MUTED)
        label(fig, 0.7725, 0.05, "zeros outside the blocks for every rotation", 11, bfs.MUTED)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_blocks", frames, [80] * n, 11, whole=True)


def neighbors(folder):
    frames, h = [], 2.75
    high = W * 470 / 1440 / h
    for f in range(count(folder, "neighbors")):
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        picture(fig, [0, 0.0, 1, high], folder / f"neighbors_{f:03d}.png")
        for k, top in enumerate((1, 2, 4)):
            label(fig, 0.5 + 3.7 * (k - 1) / 11.4, 0.94, rf"degrees $0$ to ${top}$", 12.5)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_neighbors", frames, [80] * len(frames), 0, quality=78, whole=True)


def align(folder):
    numbers, frames, h = np.load(folder / "align_numbers.npy"), [], 2.9
    n = len(numbers)
    for f in range(n):
        fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
        picture(fig, [0.0, 0.0, h / W, 1.0], folder / f"align_{f:03d}.png")
        label(fig, 0.5 * h / W + 0.03, 0.93, r"$z$", 13, bfs.MUTED)
        ax = fig.add_axes([0.43, 0.2, 0.55, 0.62])
        x, start = [], 0
        for l in range(4):
            x += [start + k for k in range(2 * l + 1)]
            ax.text(start + l, 1.12, rf"$\ell={l}$", ha="center", fontsize=12.5, color=bfs.PURPLE_STRONG)
            ax.text(start + l, -0.98, r"$0$", ha="center", fontsize=11, color=bfs.TEXT)
            if l:
                ax.text(start, -0.98, rf"$-{l}$", ha="center", fontsize=11, color=bfs.MUTED)
                ax.text(start + 2 * l, -0.98, rf"${l}$", ha="center", fontsize=11, color=bfs.MUTED)
            ax.plot([start - 0.45, start + 2 * l + 0.45], [0, 0], color=bfs.SPINE, lw=1)
            start += 2 * l + 2
        value = numbers[f]
        ax.bar(x, value, 0.74, color=[bfs.PURPLE if v > 0 else "#EFA02F" for v in value])
        ax.set(xlim=(-0.8, start - 1.2), ylim=(-0.85, 1.05))
        ax.axis("off")
        label(fig, 0.705, 0.055, r"order $m$", 11.5, bfs.MUTED)
        frames.append(canvas(fig))
        plt.close(fig)
    order = list(range(n)) + list(range(n - 1, 0, -2))
    animate("eq_align", [frames[i] for i in order], [70] * (n - 1) + [1600] + [45] * (len(order) - n), n - 1, whole=True)


def layer(_):
    """One layer, from a neighbor to the updated atom."""
    fig = plt.figure(figsize=(W, 3.5), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 72), ylim=(0, 35))
    ax.axis("off")

    def box(x, y, w, h, head, sub, edge, fill):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=edge, lw=1.5, zorder=3))
        ax.text(x, y + (1.35 if sub else 0), head, ha="center", va="center", fontsize=11.5, color=bfs.TEXT, zorder=4)
        if sub:
            ax.text(x, y - 1.75, sub, ha="center", va="center", fontsize=10, color=bfs.MUTED, zorder=4)

    ax.add_patch(FancyBboxPatch((1.2, 6.2), 69.6, 24.0, boxstyle="round,pad=0,rounding_size=1.6", fc="#FBF9FE", ec=bfs.SPINE, lw=1.2, ls=(0, (4, 3))))
    ax.text(36, 32.4, r"one layer, repeated $T$ times", ha="center", va="center", fontsize=12, color=bfs.PURPLE_STRONG)
    box(10.6, 25.4, 16, 6.6, r"neighbor $\mathbf{h}_j$", "all degrees", bfs.PURPLE, bfs.PURPLE_LIGHT)
    box(10.6, 17.9, 16, 6.6, r"$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$", "direction", TEAL, bfs.TEAL_LIGHT)
    box(10.6, 10.4, 16, 6.6, r"$W(r_{ij})$", "distance", TEAL, bfs.TEAL_LIGHT)
    box(32.2, 17.9, 14.4, 8.6, r"product $\otimes_{\mathrm{cg}}$", r"message $\mathbf{m}_{ij}$", bfs.PURPLE_STRONG, "white")
    box(48.0, 17.9, 9.6, 8.6, r"sum", r"over $j$", INDIGO, bfs.BLUE_LIGHT)
    box(62.6, 17.9, 12.4, 8.6, "update", "linear, gate", AMBER, bfs.AMBER_LIGHT)
    for y0, y1 in ((25.4, 19.9), (17.9, 17.9), (10.4, 15.9)):
        arrow(ax, (18.9, y0), (24.7, y1), bfs.MUTED, lw=1.5)
    arrow(ax, (39.7, 17.9), (42.9, 17.9), bfs.MUTED, lw=1.5)
    arrow(ax, (53.1, 17.9), (56.1, 17.9), bfs.MUTED, lw=1.5)
    ax.text(10.6, 2.6, "start: atom types, degree 0", ha="center", va="center", fontsize=11, color=bfs.TEXT)
    ax.text(56.5, 2.6, "read out: energy (degree 0), forces (degree 1)", ha="center", va="center", fontsize=11, color=bfs.TEXT)
    arrow(ax, (10.6, 3.9), (10.6, 6.0), bfs.MUTED, lw=1.5)
    arrow(ax, (62.6, 6.2), (62.6, 3.9), bfs.MUTED, lw=1.5)
    save(fig, "eq_layer")


def wiring(folder):
    """Which degrees talk to which, for three filter degrees."""
    fig = plt.figure(figsize=(W, 2.65), facecolor="white")
    render = on_white(Image.open(folder / "pyramid_000.png"))
    w, h = render.size
    unit, icons = w / 10.6, []
    for l in range(4):
        x, y, r = w / 2, h / 2 - (2.28 - 1.52 * l) * unit, 0.74 * unit
        icons.append(np.asarray(render.crop((int(x - r), int(y - r), int(x + r), int(y + r)))))
    for k, filt in enumerate((0, 1, 2)):
        ax = fig.add_axes([0.005 + 0.333 * k, 0.0, 0.325, 0.87])
        for a in range(4):
            for b in range(abs(a - filt), min(a + filt, 3) + 1):
                hot = b == 1
                arrow(ax, (0.62, 3 - a), (3.32, 3 - b), INK if hot else "#CFC5DD", lw=1.9 if hot else 1.3)
        for side, x in ((0, 0.12), (1, 3.86)):
            for l in range(4):
                ax.imshow(icons[l], extent=(x - 0.40, x + 0.40, 3 - l - 0.40, 3 - l + 0.40), interpolation="lanczos", zorder=4)
        ax.set(xlim=(-0.62, 4.6), ylim=(-0.5, 3.5), aspect="equal")
        ax.axis("off")
        label(fig, 0.1675 + 0.333 * k, 0.935, rf"({'abc'[k]}) filter degree $\ell_f={filt}$", 12)
    save(fig, "eq_wiring")


ALL = dict(forces=forces, circle=circle, pyramid=pyramid, mix=mix, stretch=stretch, table=table, area=area, pieces=pieces, blocks=blocks,
           neighbors=neighbors, align=align, layer=layer, wiring=wiring)
if __name__ == "__main__":
    data = Path(sys.argv[1])
    for name in sys.argv[2:] or ALL:
        ALL[name](data)
