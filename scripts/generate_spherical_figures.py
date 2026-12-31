"""Generate the figures of the spherical equivariant layers post.

    uv run --with scikit-learn python scripts/spherical_layers_movies.py DATA_DIR
    blender -b --factory-startup -P scripts/render_spherical_layers.py -- DATA_DIR NAME   # for each NAME
    uv run python scripts/generate_spherical_figures.py DATA_DIR [name ...]

Needs LaTeX. Purple is positive and amber is negative. In the circular wave plots, the radius gives
the magnitude. Arrows and outlines are dark. The opening figure compares two models in teal and rose.
"""

from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image

import blog_figure_style as bfs
import spherical_layers_model as model
from generate_fokker_planck_figures import animate, arrow, canvas, save
from spherical_layers_movies import AXIS, BASIS_FRAMES, CHANGE, COLUMNS, DEGREES, basis_vectors, NEIGHBOR_AXIS, NEIGHBORS, RIGHT, SIDES, STEP, UP, VIEW, on_page, split_table, turn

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


def page(h, equation, size=14.5, *, header=0):
    """A figure measured in inches, with the equation in a band below any header."""
    fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
    layers = []
    for z in (-1, 5):
        ax = fig.add_axes([0, 0, 1, 1], zorder=z)
        ax.set(xlim=(0, W), ylim=(0, h))
        ax.axis("off")
        layers.append(ax)
    under, over = layers
    band_top = h - header
    under.add_patch(FancyBboxPatch((0.08, band_top - 0.56), W - 0.16, 0.48, boxstyle="round,pad=0,rounding_size=0.1", fc=bfs.PURPLE_LIGHT, ec="none"))
    if equation:
        write(over, W / 2, band_top - 0.32, equation, size)
    return fig, under, over


def write(ax, x, y, text, size=12.5, color=INK, **kw):
    return ax.text(x, y, text, fontsize=size, color=color, **{"ha": "center", "va": "center", "zorder": 9, **kw})


def banded(image, equation, cache={}):
    """Put the equation band on top of a finished frame."""
    if equation not in cache:
        fig = page(0.64, equation)[0]
        cache[equation] = canvas(fig).convert("RGB")
        plt.close(fig)
    top = cache[equation]
    out = Image.new("RGB", (image.width, image.height + top.height), "white")
    out.paste(top, (0, 0)), out.paste(image.convert("RGB"), (0, top.height))
    return out


def cut(fig, render, width, center, half, spot, unit, alpha=1.0):
    """Place a part of a render at `spot`. `center` and `half` are in scene units, `unit` is inches per scene unit."""
    w, h = render.size
    scale, tall = w / width, fig.get_figheight()
    x, y = w / 2 + center[0] * scale, h / 2 - center[1] * scale
    part = render.crop([int(round(v)) for v in (x - half[0] * scale, y - half[1] * scale, x + half[0] * scale, y + half[1] * scale)])
    size = 2 * half[0] * unit, 2 * half[1] * unit
    ax = fig.add_axes([(spot[0] - size[0] / 2) / W, (spot[1] - size[1] / 2) / tall, size[0] / W, size[1] / tall])
    ax.imshow(np.asarray(part), interpolation="lanczos", alpha=alpha)
    ax.axis("off")


def arc(ax, center, radius, angle, text=None, color=INK, size=11.5, start=0.0):
    """An angle, drawn from `start` and counted counterclockwise."""
    angle = angle % (2 * np.pi)
    if angle > 0.12:
        t = np.linspace(start, start + angle, 60)
        ax.plot(center[0] + radius * np.cos(t), center[1] + radius * np.sin(t), color=color, lw=1.2, zorder=6)
        end = np.array([np.cos(t[-1]), np.sin(t[-1])])
        ax.annotate("", xy=center + radius * end, xytext=center + radius * np.array([np.cos(t[-6]), np.sin(t[-6])]), zorder=6,
                    arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.24", color=color, lw=1.0, shrinkA=0, shrinkB=0))
    if text and angle > 0.45:
        middle = start + angle / 2
        write(ax, center[0] + (radius + 0.15) * np.cos(middle), center[1] + (radius + 0.13) * np.sin(middle), text, size, color)


def triad(ax, center, length, frame=np.eye(3), names="xyz", size=11, color=bfs.MUTED):
    """The three axes as the camera of the renders sees them."""
    for name, e in zip(names, frame.T):
        tip = np.array([e @ RIGHT, e @ UP]) * length
        ax.plot([center[0], center[0] + tip[0]], [center[1], center[1] + tip[1]], color=color, lw=1.6, zorder=6, solid_capstyle="round")
        away = tip + 0.12 * tip / max(np.linalg.norm(tip), 0.12)
        if np.linalg.norm(tip) > 0.3 * length:                           # no name on an axis that points at the viewer
            write(ax, center[0] + away[0], center[1] + away[1], f"${name}$", size, color)


def signed(value):
    return rf"{value + 0.0:+.2f}" if abs(value) >= 0.005 else "0.00"


def forces(folder):
    error, h = 100 * np.load(folder / "forces_error.npy"), 6.35
    n, frames = error.shape[1], []
    angle = 360 * np.arange(n + 1) / n
    first = on_white(Image.open(folder / "forces_000.png"))
    for f in range(n):
        fig, under, over = page(h, r"is $\;\phi(R\,\mathbf{x}) = R\,\phi(\mathbf{x})\;$?")
        cut(fig, first, 8.2, (-2.1, 0.05), (1.75, 1.45), (1.2, h - 1.30), 0.44)
        write(over, 2.02, h - 0.98, r"upright molecule $\mathbf{x}$", ha="left")
        write(over, 2.02, h - 1.25, r"arrows: forces $\phi(\mathbf{x})$", ha="left")
        write(over, 2.02, h - 1.52, "both models learned this", 11, bfs.MUTED, ha="left")
        arrow(over, (4.12, h - 1.25), (5.2, h - 1.25), INK, lw=1.8)
        write(over, 4.62, h - 1.03, r"turn by $R$")
        write(over, 6.2, h - 1.12, r"turned molecule $R\,\mathbf{x}$")
        write(over, 6.2, h - 1.40, rf"$R$: ${360 * f // n}^\circ$", 12)
        cut(fig, on_white(Image.open(folder / f"forces_{f:03d}.png")), 8.2, (0, 0), (4.1, 1.62), (W / 2, 2.98), W / 8.2)
        same = "=" if f == 0 else r"\neq"
        for x, name, sign, color in ((1.8, "equivariant layer", "=", TEAL), (5.4, "plain network", same, ROSE)):
            write(over, x, 4.33, rf"{name}: $\phi(R\,\mathbf{{x}}) {sign} R\,\phi(\mathbf{{x}})$", 12.5, color)
        write(over, 5.4, 1.62, r"gray: true forces, $R$ times the upright ones", 10.5, bfs.MUTED)
        ax = fig.add_axes([0.13, 0.093, 0.83, 0.13])
        for e, c in zip(error, (TEAL, ROSE)):
            e = np.append(e, e[0])
            ax.plot(angle, e, color=c, lw=1.2, alpha=0.35)
            ax.plot(angle[:f + 1], e[:f + 1], color=c, lw=2.4)
            ax.plot(angle[f], e[f], "o", color=c, ms=7, clip_on=False, zorder=5)
        ax.set(xlim=(0, 360), ylim=(-12, 390), xticks=[0, 90, 180, 270, 360], yticks=[0, 200],
               yticklabels=[r"$0\%$", r"$200\%$"], xticklabels=[rf"${a}^\circ$" for a in (0, 90, 180, 270, 360)])
        ax.set_xlabel(r"angle of $R$", labelpad=1)
        ax.set_ylabel("force error", labelpad=3)
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_forces", frames, [1500] + [80] * (n - 1), n // 4, quality=62, whole=True)


def circle(_, n=90):
    """The turned wave as a sum of the two waves at rest, with the coefficients as a turning arrow."""
    phi, frames, h, r0 = np.linspace(0, 2 * np.pi, 721), [], 5.58, 0.5
    where = dict(turned=1.33, a=3.0, b=4.62, dial=6.35)

    header, amber = 2.04, "#EFA02F"

    def disc(under, x, y, values, radius=r0):
        under.plot(x + radius * np.cos(phi), y + radius * np.sin(phi), color=bfs.SPINE, lw=0.8)
        for sign, color in ((1, bfs.PURPLE), (-1, amber)):
            q = radius * np.where(sign * values > 0, np.abs(values), 0)
            under.fill(x + q * np.cos(phi), y + q * np.sin(phi), color=color, lw=0)
        under.plot(x, y, "o", ms=3, color=INK, zorder=3)

    def reading_example(under, over):
        # Use the same polar plot as the rows below, with a fixed angle and no rotation.
        c, radius = np.array([1.24, h + 1.04]), 0.89
        angle = np.deg2rad(120)
        ray = radius * np.array([np.cos(angle), np.sin(angle)])
        edge = c + abs(np.cos(angle)) * ray
        disc(under, *c, np.cos(phi), radius)
        over.plot(*np.array([c, c + [radius, 0]]).T, color=INK, lw=1.2)
        write(over, c[0] + radius + 0.15, c[1], r"$0^\circ$", 13)
        over.plot(*np.array([edge, c + ray]).T, color=INK, ls="--", lw=1.2)
        over.plot(*np.array([c, edge]).T, "o-", color=INK, lw=2.6, ms=6, mec="white", mew=0.9)
        write(over, c[0] - 0.28, c[1] + 0.13, "$r$", 16)
        arc(over, c, 0.31, angle)
        write(over, c[0] + 0.14, c[1] + 0.52, r"$\phi$", 16)
        write(over, 2.70, h + 1.73, r"For $f(\phi)=\cos\phi$, $f(120^\circ)=-\frac{1}{2}$.", 16, ha="left")
        for y, name in ((1.24, "Direction"), (0.83, "Radius"), (0.42, "Sign")):
            write(over, 2.70, h + y, name, 13.5, bfs.MUTED, ha="left")
        write(over, 3.90, h + 1.24, r"$\phi=120^\circ$ counterclockwise from $0^\circ$", 13, ha="left")
        write(over, 3.90, h + 0.83, r"$r=|f(\phi)|=\frac{1}{2}$ (outer circle $=1$)", 13.5, ha="left")
        for x, color, sign in ((3.99, amber, "negative"), (5.55, bfs.PURPLE, "positive")):
            over.plot(x, h + 0.42, "s", ms=12, color=color)
            write(over, x + 0.18, h + 0.42, sign, 13.5, ha="left")

    for f in range(n):
        al = 2 * np.pi * f / n
        fig, under, over = page(h + header, None, header=header)
        reading_example(under, over)
        top = h - 0.32
        write(over, where["turned"], top, r"$\cos(m(\phi-\alpha))$", 14)
        write(over, 2.17, top, "$=$", 15), write(over, 3.81, top, "$+$", 15)
        write(over, where["a"], top, r"$a\,\cos(m\phi)$", 14), write(over, where["b"], top, r"$b\,\sin(m\phi)$", 14)
        write(over, where["dial"], top, r"$(a,\,b)$", 14)
        write(over, where["turned"], h - 0.73, r"wave turned by $\alpha$", 10.5, bfs.MUTED)
        write(over, 3.81, h - 0.73, "two waves that stay in place", 10.5, bfs.MUTED)
        write(over, where["dial"], h - 0.73, r"turned by $m\alpha$", 10.5, bfs.MUTED)
        for k, m in enumerate((1, 2, 3)):
            y, a, b = h - 1.62 - 1.52 * k, np.cos(m * al), np.sin(m * al)
            write(over, 0.275, y, rf"$m={m}$", 12.5, bfs.PURPLE_STRONG)
            assert np.allclose(np.cos(m * (phi - al)), a * np.cos(m * phi) + b * np.sin(m * phi))
            disc(under, where["turned"], y, np.cos(m * (phi - al)))
            tick = np.array([np.cos(al), np.sin(al)])
            c = np.array([where["turned"], y])
            under.plot([c[0] + r0, c[0] + 1.18 * r0], [y, y], color=bfs.SPINE, lw=1.6)
            under.plot(*np.array([c + r0 * tick, c + 1.2 * r0 * tick]).T, color=INK, lw=2.6)
            arc(over, c, 1.1 * r0, al, r"$\alpha$")
            disc(under, where["a"], y, a * np.cos(m * phi)), disc(under, where["b"], y, b * np.sin(m * phi))
            write(over, 2.17, y, "$=$", 15), write(over, 3.81, y, "$+$", 15)
            angle = r"\alpha" if m == 1 else rf"{m}\alpha"
            write(over, where["a"], y - 0.69, rf"$a=\cos {angle}={signed(a)}$", 11)
            write(over, where["b"], y - 0.69, rf"$b=\sin {angle}={signed(b)}$", 11)
            d, r1 = np.array([where["dial"], y]), 0.42
            under.plot(d[0] + r1 * np.cos(phi), y + r1 * np.sin(phi), color=bfs.SPINE, lw=0.8)
            under.plot([d[0] - r1, d[0] + r1 + 0.1], [y, y], color=bfs.SPINE, lw=0.8)
            under.plot([d[0], d[0]], [y - r1, y + r1 + 0.1], color=bfs.SPINE, lw=0.8)
            write(over, d[0] + r1 + 0.2, y, "$a$", 11, bfs.MUTED), write(over, d[0], y + r1 + 0.17, "$b$", 11, bfs.MUTED)
            tip = d + r1 * np.array([a, b])
            for low, high, v in ((d, (tip[0], y), a), (d, (d[0], tip[1]), b)):          # the two coefficients along the axes
                over.plot([low[0], high[0]], [low[1], high[1]], color=bfs.PURPLE if v > 0 else amber, lw=3.2, zorder=4)
            over.plot([tip[0], tip[0], d[0]], [y, tip[1], tip[1]], color=bfs.MUTED, lw=0.8, ls=(0, (2, 2)), zorder=4)
            arrow(over, d, tip, INK, lw=2.2)
            write(over, d[0], y - 0.69, rf"angle ${angle}$", 11)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_circle", frames, [110] * n, n // 9, quality=80)


BOND = np.array([[0.0, 1.0], [1.02, -0.05]])                              # the two light atoms of the flat molecule, seen from the dark one


def flat(over, center, angle, size=0.46, names=True):
    """The molecule of the opening figure, drawn flat and turned about its dark atom."""
    c, s = np.cos(angle), np.sin(angle)
    center, atoms = np.asarray(center, float), size * BOND @ np.array([[c, s], [-s, c]])
    for k, atom in enumerate(atoms):
        over.plot(*np.array([center, center + atom]).T, color="#B9B0C9", lw=5, zorder=5, solid_capstyle="round")
        over.add_patch(Circle(center + atom, 0.135, fc="#EFEAFB", ec="#8D83A3", lw=1.0, zorder=6))
        if names:
            write(over, *(center + atom), str(k + 1), 10.5)
    over.add_patch(Circle(center, 0.185, fc="#5E5470", ec="none", zorder=6))


def compose(_):
    """Two turns one after the other end in the same place as the single composed turn."""
    h, frames, times = 4.35, [], []
    first, second = np.deg2rad(50), np.deg2rad(80)
    top, low, xs = 2.78, 0.98, (1.05, 3.55, 6.15)
    ease = lambda t: t * t * (3 - 2 * t)

    def draw(a, b, both, done, ms):
        fig, under, over = page(h, r"$R_1\cdot(R_2\cdot\mathbf{x}) \;=\; (R_1R_2)\cdot\mathbf{x}$")

        def station(x, y, start, angle, name, shown):
            if not shown:
                return
            if start is not None:                                        # where this turn began, and the angle covered so far
                spot = np.array([x, y])
                for level, color in ((start, bfs.SPINE), (angle, INK)):
                    way = np.array([-np.sin(level), np.cos(level)])      # toward atom 1
                    under.plot(*np.array([spot + 0.60 * way, spot + 0.84 * way]).T, color=color, lw=1.5, zorder=3)
                arc(over, spot, 0.76, angle - start, start=start + np.pi / 2)
            flat(over, (x, y), angle)
            write(over, x, y - 0.80 if y == top else y - 0.76, name, 13)

        def way(x0, x1, y, text, degrees, shown):
            alpha = 1.0 if shown else 0.25
            arrow(over, (x0, y), (x1, y), INK, lw=1.8, alpha=alpha)
            write(over, (x0 + x1) / 2, y + 0.18, text, 12.5, alpha=alpha)
            write(over, (x0 + x1) / 2, y - 0.18, rf"${degrees}^\circ$", 11, bfs.MUTED, alpha=alpha)

        write(over, 0.12, h - 0.78, "two turns", 12, bfs.PURPLE_STRONG, ha="left")
        write(over, 0.12, 1.78, "one turn", 12, bfs.PURPLE_STRONG, ha="left")
        station(xs[0], top - 0.05, None, 0.0, r"$\mathbf{x}$", True)
        way(1.95, 2.68, top, r"turn by $R_2$", 50, a > 0)
        station(xs[1], top, 0.0, a * first, r"$R_2\cdot\mathbf{x}$", a > 0)
        way(4.48, 5.22, top, r"turn by $R_1$", 80, b > 0)
        station(xs[2], top, first, first + b * second, r"$R_1\cdot(R_2\cdot\mathbf{x})$", b > 0)
        station(xs[0], low, None, 0.0, r"$\mathbf{x}$", True)
        way(2.55, 4.65, low, r"turn by $R_1R_2$", 130, both > 0)
        station(xs[2], low, 0.0, both * (first + second), r"$(R_1R_2)\cdot\mathbf{x}$", both > 0)
        if done:
            write(over, 4.98, 1.88, "same result", 12.5, bfs.PURPLE_STRONG)
            for y0, y1 in ((2.08, 2.42), (1.68, 1.34)):
                arrow(over, (4.98, y0), (5.40, y1), bfs.PURPLE_STRONG, lw=1.4)
        frames.append(canvas(fig))
        times.append(ms)
        plt.close(fig)

    draw(0, 0, 0, False, 1200)
    for n, build in ((10, lambda t: (t, 0, 0)), (14, lambda t: (1, t, 0)), (20, lambda t: (1, 1, t))):
        for k in range(1, n + 1):
            draw(*build(ease(k / n)), False, 70 if k < n else 900)
    draw(1, 1, 1, True, 4500)
    animate("eq_compose", frames, times, len(frames) - 1, quality=80)


def represent(_, n=72):
    """One rotation acts on the energy and on the force, each with its own matrix."""
    frames, h, amber = [], 3.95, "#EFA02F"
    energy, force = -0.60, np.array([0.80, 0.35, 0.40])
    before, cell, base = np.append(energy, force), 0.44, 0.92
    names = ("$E$", "$v_1$", "$v_2$", "$v_3$")
    for f in range(n):
        angle = 2 * np.pi * f / n
        c, s = np.cos(angle), np.sin(angle)
        matrix = np.eye(4)
        matrix[1:3, 1:3] = [[c, -s], [s, c]]
        after = matrix @ before
        fig, under, over = page(h, r"$E \;\mapsto\; 1\cdot E, \qquad\quad \mathbf{v} \;\mapsto\; R\,\mathbf{v}$")

        o, scale = np.array([1.25, 1.95]), 0.98                          # the molecule, with the force on the dark atom
        for axis, name in ((np.array([1, 0]), "1"), (np.array([0, 1]), "2")):
            under.plot(*np.array([o - 1.05 * axis, o + 1.05 * axis]).T, color=bfs.SPINE, lw=1.1, zorder=1)
            write(over, *(o + 1.15 * axis), name, 11, bfs.MUTED)
        flat(over, o, angle + np.pi * 0.75, 0.62, names=False)           # the axes carry the numbers here
        tip = o + scale * after[1:3]
        for foot, v in (((tip[0], o[1]), after[1]), ((o[0], tip[1]), after[2])):
            over.plot([o[0], foot[0]], [o[1], foot[1]], color=bfs.PURPLE if v > 0 else amber, lw=4, zorder=7, solid_capstyle="butt")
            over.plot([tip[0], foot[0]], [tip[1], foot[1]], color=bfs.MUTED, lw=0.8, ls=(0, (2, 2)), zorder=7)
        arrow(over, o, tip, INK, lw=2.4, alpha=1.0)
        outward = (tip - o) / np.linalg.norm(tip - o)
        write(over, *(tip + 0.15 * outward), r"$\mathbf{v}$", 13)
        write(over, o[0], 0.42, rf"$R$: turn by ${360 * f // n}^\circ$", 12.5)

        def column(x0, values, title):
            for i, v in enumerate(np.atleast_2d(values.T).T):
                for j, entry in enumerate(v):
                    y0 = base + (3 - i) * cell
                    over.add_patch(Rectangle((x0 + j * cell, y0), cell, cell, fc=SIGNED(0.5 + 0.36 * entry), ec="white", lw=1.0, zorder=3))
                    write(over, x0 + (j + 0.5) * cell, y0 + cell / 2, signed(entry) if abs(entry) >= 0.005 else "0", 10.5)
            wide = np.atleast_2d(values.T).T.shape[1] * cell
            write(over, x0 + wide / 2, base + 4 * cell + 0.20, title, 12.5)
            for start, size in ((0, 1), (1, 3)):                         # the energy block and the force block
                y0 = base + (4 - start - size) * cell
                left, w = (x0 + start * cell, size * cell) if wide > cell else (x0, cell)
                over.add_patch(Rectangle((left, y0), w, size * cell, fill=False, ec=INK, lw=1.8, zorder=6))
            return x0 + wide

        for i, name in enumerate(names):
            write(over, 6.48, base + (3.5 - i) * cell, name, 12.5)
        end = column(3.12, matrix, "$D(R)$")
        end = column(end + 0.14, before, "upright")
        write(over, end + 0.16, base + 2 * cell, "$=$", 15)
        column(end + 0.32, after, "turned")
        write(over, 3.04, base + 3.5 * cell, "energy", 11.5, ha="right")
        write(over, 3.04, base + 1.5 * cell, "force", 11.5, ha="right")
        write(over, 4.60, 0.42, r"$E$ keeps its value, $\mathbf{v}$ turns with the molecule", 12)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_represent", frames, [1300 if f % (n // 4) == 0 else 100 for f in range(n)], n // 9, quality=80)


def triangle(_, n=72):
    """The lecture's question: how does the area under the arrow change when the arrow turns?"""
    frames, h, amber, t = [], 3.75, "#EFA02F", np.linspace(0, 2 * np.pi, 361)
    middle, radius = 1.70, 0.80
    for f in range(n):
        angle = 2 * np.pi * f / n
        x, y = np.cos(angle), np.sin(angle)
        area_now = x * y / 2
        assert np.isclose(area_now, np.sin(2 * angle) / 4)
        color = bfs.PURPLE if area_now > 0 else amber
        fig, under, over = page(h, r"signed area $\;=\; \frac{1}{2}\,x\,y \;=\; \frac{1}{4}\,\sin 2\phi$")
        for spot, title in ((1.15, "the direction to neighbor $j$"), (3.72, "signed area"), (6.05, r"the pair $(\cos 2\phi,\,\sin 2\phi)$")):
            write(over, spot, h - 0.80, title, 12)

        c = np.array([1.15, middle])
        tip = c + radius * np.array([x, y])
        under.plot(c[0] + radius * np.cos(t), c[1] + radius * np.sin(t), color=bfs.SPINE, lw=0.8)
        under.plot([c[0] - radius - 0.12, c[0] + radius + 0.12], [c[1], c[1]], color=bfs.SPINE, lw=1.2)
        under.add_patch(plt.Polygon([c, (tip[0], c[1]), tip], closed=True, fc=color, ec="none", alpha=0.45, zorder=2))
        under.plot([tip[0], tip[0]], [c[1], tip[1]], color=INK, lw=1.1, ls=(0, (3, 2)), zorder=3)
        arrow(over, c, c + (radius - 0.13) * np.array([x, y]), INK, lw=2.2)
        over.add_patch(Circle(tip, 0.14, fc=TEAL, ec="none", zorder=6))
        write(over, *tip, "$j$", 11.5, "white")
        over.add_patch(Circle(c, 0.10, fc=INK, ec="none", zorder=7))
        write(over, *c, "$i$", 10.5, "white")
        if abs(x) > 0.3 and abs(y) > 0.15:
            write(over, (c[0] + tip[0]) / 2, c[1] - 0.12 * np.sign(y), "$x$", 12)
        if abs(y) > 0.35 and abs(x) > 0.15:
            write(over, tip[0] + 0.13 * np.sign(x), c[1] + 0.42 * (tip[1] - c[1]), "$y$", 12)
        write(over, c[0], 0.42, rf"$\phi={360 * f / n:.0f}^\circ$", 12.5)

        left, right, tall = 2.95, 4.50, 0.80                              # the area against the angle
        across = lambda a: left + (right - left) * a / (2 * np.pi)
        under.plot([left, right], [middle, middle], color=bfs.SPINE, lw=1.2)
        for sign, name in ((1, r"\frac{1}{4}"), (-1, r"-\frac{1}{4}")):
            under.plot([left, right], [middle + sign * tall] * 2, color=bfs.SPINE, lw=0.6, ls=(0, (2, 3)))
            write(over, left - 0.17, middle + sign * tall, f"${name}$", 11.5, bfs.MUTED)
        write(over, left - 0.17, middle, "$0$", 11, bfs.MUTED)
        under.plot(across(t), middle + tall * np.sin(2 * t), color=INK, lw=1.5, zorder=3)
        for degrees in (0, 180, 360):
            write(over, across(np.deg2rad(degrees)), middle - tall - 0.2, rf"${degrees}^\circ$", 10.5, bfs.MUTED)
        spot = np.array([across(angle), middle + 4 * tall * area_now])
        over.plot([spot[0], spot[0]], [middle, spot[1]], color=color, lw=4, zorder=4, solid_capstyle="butt")
        over.plot(*spot, "o", ms=6, color=INK, zorder=7)
        write(over, 3.72, 0.42, f"${signed(area_now)}$", 12.5)

        d, pair = np.array([6.05, middle]), np.array([np.cos(2 * angle), np.sin(2 * angle)])
        under.plot(d[0] + radius * np.cos(t), d[1] + radius * np.sin(t), color=bfs.SPINE, lw=0.8)
        under.plot([d[0] - radius - 0.12, d[0] + radius + 0.12], [d[1], d[1]], color=bfs.SPINE, lw=1.2)
        end = d + radius * pair
        over.plot([end[0], end[0]], [d[1], end[1]], color=color, lw=4, zorder=3, solid_capstyle="butt")
        arrow(over, d, end, INK, lw=2.4)
        over.plot(*d, "o", ms=4.5, color=INK, zorder=7)
        write(over, d[0], 0.42, rf"$2\phi={(720 * f / n) % 360:.0f}^\circ$", 12.5)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_triangle", frames, [1300 if f % (n // 8) == 0 else 100 for f in range(n)], n // 12, quality=80)


FORMULAS = [["1"], ["y", "z", "x"], ["xy", "yz", "3z^2-1", "xz", "x^2-y^2"],
            [r"y(3x^2-y^2)", "xyz", "y(5z^2-1)", "z(5z^2-3)", "x(5z^2-1)", "z(x^2-y^2)", "x(x^2-3y^2)"]]


def pyramid_views(fig, over, render, angle, top):
    """Track the positive x tip in two views of the same degree-one harmonic."""
    # Keep screen-right aligned with the Blender camera when looking down from +z.
    start = np.arctan2(-RIGHT[1], RIGHT[0])
    center = np.array([1.49, top - 1.80])
    axis = np.array([np.cos(start + angle), np.sin(start + angle)])
    initial = np.array([np.cos(start), np.sin(start)])
    radius = 0.56
    write(over, center[0], top - 0.83, r"$x$ from above", 13)
    for sign, color in ((1, bfs.PURPLE), (-1, "#EFA02F")):
        over.add_patch(Circle(center + sign * radius * axis / 2, radius / 2, fc=color, ec="none"))
    over.plot(*np.array([center, center + 0.74 * initial]).T, color=bfs.MUTED, ls="--", lw=1.3)
    arc(over, center, 0.68, angle, start=start)
    degrees = round(np.degrees(angle))
    write(over, center[0], top - 2.72, rf"turn of $ {degrees}^\circ$", 13)

    # Use the actual x harmonic from the table and overlay its projected axes.
    c, scale = np.array([6.27, top - 1.86]), 0.99
    cut(fig, render, 10.6, (1.5, 0.76), (0.74, 0.62), c, scale)
    write(over, c[0], top - 0.83, r"$x$ in the table", 13)
    x = turn([0, 0, 1], angle)[:, 0]
    projected = np.array([x @ RIGHT, x @ UP])
    over.plot([c[0], c[0]], [c[1] - 0.57, c[1]], color=bfs.MUTED, lw=1.2, ls="--")
    arrow(over, c, c + [0, 0.63], INK, lw=1.6)
    write(over, c[0] + 0.15, c[1] + 0.60, "$z$", 14)
    write(over, c[0], top - 2.72, r"dot marks $+x$", 12.5)
    for origin, tip in ((center, center + radius * axis), (c, c + 0.66 * scale * projected)):
        over.plot(*np.array([origin, tip]).T, color=INK, lw=1.8, zorder=6)
        over.plot(*tip, "o", color=INK, ms=7, mec="white", mew=1.1, zorder=7)
    over.plot(*center, "o", color="white", ms=5, mec=INK, mew=1, zorder=7)


def pyramid(folder):
    r = model.fibonacci(500)
    x, y, z = r.T
    for l, row in enumerate(FORMULAS):                                   # the printed formulas are right up to a positive factor
        for m, text in enumerate(row):
            code = text.replace("^", "**").replace("(", "*(").replace("yz", "y*z").replace("xy", "x*y").replace("xz", "x*z").replace("x*y*z", "x*y*z")
            for d in "35":
                code = code.replace(d + "x", d + "*x").replace(d + "y", d + "*y").replace(d + "z", d + "*z")
            code = "x*y*z" if text == "xyz" else code.lstrip("*")
            ours, theirs = eval(code) * np.ones(500), model.harmonics(l, r)[:, m]
            ratio = ours @ theirs / (theirs @ theirs)
            assert ratio > 0 and np.allclose(ours, ratio * theirs, atol=1e-9), text
    frames, unit, h, n = [], 0.93 * W / 10.6, 5.95, count(folder, "pyramid")
    footer = 0.42
    top = h + footer
    for f in range(n):
        fig, under, over = page(top, r"Each shape turns with its axes about the vertical $z$-axis", 15)
        render = on_white(Image.open(folder / f"pyramid_{f:03d}.png"))
        for l in range(4):
            yy = top - 1.10 - 1.24 * l
            cut(fig, render, 10.6, (0, 2.28 - 1.52 * l), ((l + 0.5) * 1.5 + 0.02, 0.74), (3.85, yy), unit)
            write(over, 0.32, yy, rf"$\ell={l}$", 13.5, bfs.PURPLE_STRONG)
            for m in range(-l, l + 1):
                write(over, 3.85 + unit * 1.5 * m, yy - 0.59, rf"${FORMULAS[l][m + l]}$", 11 if l < 3 else 9.5, INK)
        for m in range(-3, 4):
            write(over, 3.85 + unit * 1.5 * m, footer + 0.24, rf"$m={m}$", 11.5, bfs.MUTED)
        pyramid_views(fig, over, render, 2 * np.pi * f / n, top)
        write(over, 1.85, 0.22, r"radius $\propto \lvert Y_\ell^m(\hat{\mathbf{r}})\rvert$", 13)
        for x, color, sign in ((3.77, bfs.PURPLE, "positive"), (5.40, "#EFA02F", "negative")):
            over.plot(x, 0.22, "s", ms=12, color=color)
            write(over, x + 0.18, 0.22, sign, 13, ha="left")
        frames.append(canvas(fig))
        plt.close(fig)
    durations = [700 if (4 * f) % n == 0 else 90 for f in range(n)]
    animate("eq_harmonics", frames, durations, n // 4, quality=68, whole=True)


def stretch(folder):
    swing, frames, h = np.load(folder / "stretch_swing.npy"), [], 3.5
    text = [r"along $x\!=\!y$", r"along $y\!=\!z$", r"along $z$", r"along $x\!=\!z$", r"along $x$"]
    peak = np.abs(model.harmonics(2, model.fibonacci(20000))).max(0)
    unit = W / 11.8
    for f in range(len(swing)):
        fig, under, over = page(h, r"$\rho(\hat{\mathbf{r}}) \;=\; 1 \,+\, f_m^{(2)}\;Y_2^m(\hat{\mathbf{r}})$")
        cut(fig, on_white(Image.open(folder / f"stretch_{f:03d}.png")), 11.8, (0, 0), (5.9, 1.33), (W / 2, 1.88), unit)
        for k in range(5):
            x = W / 2 + 2.35 * (k - 2) * unit
            value = round(0.34 * swing[f] / peak[k], 2) + 0.0
            write(over, x, h - 0.75, rf"$f_{{{k - 2}}}^{{(2)}}={signed(value)}$", 12, bfs.PURPLE if value > 0 else AMBER if value < 0 else bfs.MUTED)
            write(over, x, 0.95, text[k], 11, bfs.MUTED)
        triad(over, np.array([0.45, 0.2]), 0.36, size=10.5)
        write(over, 2.35, 0.38, "nothing turns here,", 11, bfs.MUTED), write(over, 2.35, 0.18, "only the number $f$ changes", 11, bfs.MUTED)
        key(fig, 0.75, 0.28 / h, "pulled in", "pushed out")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_stretch", frames, [85] * len(frames), len(frames) // 4, quality=78, whole=True)


def mix(folder):
    """Show the tilted target, its five-term reconstruction, then the coefficient rotation."""
    d, frames, times, h = np.load(folder / "mix_numbers.npz"), [], [], 8.1
    c, done, matrix = d["weights"], d["done"], d["matrix"]
    e0 = np.eye(5)[:, 2]
    assert np.allclose(matrix @ e0, c)
    assert np.allclose(np.linalg.norm(c, axis=1), 1)
    upright = on_white(Image.open(folder / "upright_000.png"))
    built, unit = int(np.argmax(done.min(1) >= 1)), W / 12.0

    for f in range(len(c)):
        fig, under, over = page(h, None)
        render = on_white(Image.open(folder / f"mix_{f:03d}.png"))
        full = np.all(done[f] == 1)
        added = np.count_nonzero(done[f])
        left, right, y = 1.87, 5.33, h - 1.73
        write(over, left, h - 0.32, r"$Y_2^0$ rotated by $R$", 15)
        if full:
            status = "Sum of all five terms"
        elif added == 0:
            status = "Start with a sphere"
        elif done[f, added - 1] == 1:
            status = f"{added} of 5 terms added"
        else:
            status = f"Adding term {added} of 5"
        write(over, right, h - 0.32, status, 14)
        # The directly rotated target is the right-hand object in the Blender render.
        for source, x in ((2.75, left), (-2.75, right)):
            cut(fig, render, 12.0, (source, -1.45), (2.05, 1.80), (x, y), unit)
        if full:
            write(over, W / 2, y, "$=$", 27)
        key(fig, 0.5, (h - 2.98) / h, "pulled in", "pushed out", width=0.17)

        def band(y, text):
            under.add_patch(FancyBboxPatch((0.08, y - 0.25), W - 0.16, 0.50,
                            boxstyle="round,pad=0,rounding_size=0.1", fc=bfs.PURPLE_LIGHT, ec="none"))
            write(over, W / 2, y, text, 14)

        band(4.66, r"Decompose the rotated shape $\quad Y_2^0(R^{-1}\hat{\mathbf{r}})=\sum_{m=-2}^{2} c_m Y_2^m(\hat{\mathbf{r}})$")
        for k, m in enumerate(range(-2, 3)):
            x, y = W / 2 + 2.3 * m * unit, 3.52
            active = 0 < done[f, k] < 1
            if active:
                under.add_patch(FancyBboxPatch((x - 0.587, y - 0.83), 1.174, 1.66,
                                boxstyle="round,pad=0,rounding_size=0.05", fc="none", ec=bfs.PURPLE, lw=1.3))
            cut(fig, render, 12.0, (2.3 * m, 2.05), (0.95, 0.97), (x, y), unit, 1 if done[f, k] else 0.38)
            value = c[f, k]
            write(over, x, y + 0.67, rf"$c_{{{m}}}\,Y_2^{{{m}}}$", 13)
            color = bfs.PURPLE_STRONG if value > 0 else AMBER if value < 0 else bfs.MUTED
            write(over, x, y - 0.66, "$" + signed(value) + "$", 13, color, usetex=False, math_fontfamily="stix")
            if k:
                write(over, x - 1.15 * unit, y, "$+$", 16)

        band(2.33, r"Rotate the coefficient vector $\quad \mathbf{c}=D^{(2)}(R)\,\mathbf{e}_0$")
        cut(fig, upright, 4.4, (0, 0), (1.75, 2.0), (6.30, 1.18), 0.36)
        write(over, 6.30, 0.33, r"upright $Y_2^0$", 12)
        # Identical colors link the weights to the column selected by the one in e_0.
        base, cell = 1.20, 0.285
        def cells(x, values, width, mark=None):
            for (i, j), v in np.ndenumerate(values):
                over.add_patch(Rectangle((x + j * width, base + (1.5 - i) * cell), width, cell,
                               fc=SIGNED(0.5 + 0.5 * v), ec="white", lw=1.0, zorder=3))
            wide = values.shape[1] * width
            over.add_patch(Rectangle((x, base - 2.5 * cell), wide, 5 * cell, fill=False, ec=bfs.SPINE, lw=1.0, zorder=4))
            if mark is not None:
                over.add_patch(Rectangle((x + mark * width, base - 2.5 * cell), width, 5 * cell, fill=False, ec=INK, lw=2.0, zorder=5))
            return x + wide / 2

        weights = cells(0.94, c[f, :, None], 0.70)
        write(over, weights, 0.29, r"$\mathbf{c}$", 14)
        write(over, 2.02, base, "$=$", 17)
        write(over, cells(2.42, matrix[f], cell, mark=2), 0.29, r"$D^{(2)}(R)$", 13)
        write(over, 4.20, base, r"$\times$", 15)
        initial = cells(4.55, e0[:, None], 0.35)
        write(over, initial, 0.29, r"$\mathbf{e}_0$", 13)
        for k, value in enumerate(c[f]):
            y = base + (2 - k) * cell
            write(over, 0.78, y, rf"$c_{{{k - 2}}}$", 12, ha="right")
            write(over, weights, y, "$" + signed(value) + "$", 11.5, "white" if abs(value) > 0.72 else INK,
                  usetex=False, math_fontfamily="stix")
            write(over, initial, y, str(int(e0[k])), 12, "white" if e0[k] else INK)
        frames.append(canvas(fig))
        plt.close(fig)
        settled = np.all((done[f] == 0) | (done[f] == 1))
        times.append(3000 if f == built else 1600 if f == 0 else 110 if f > built else 600 if settled else 85)
    animate("eq_mix", frames, times, built, quality=70, whole=True)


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
            text = (r"turn both arrows: $\mathbf{x}\to R\mathbf{x},\;\; \mathbf{y}\to R\mathbf{y}$, so the table $\mathbf{x}\mathbf{y}^\top\to R\,\mathbf{x}\mathbf{y}^\top R^\top$" if f else
                    r"all nine cells together: the matrix $\mathbf{x}\mathbf{y}^\top$")
        label(fig, 0.5, 0.125, text, 12.5)
        key(fig, 0.5, 0.04)
        image = banded(canvas(fig), r"cell in row $a$ and column $b$ of $\;\mathbf{x}\mathbf{y}^\top \;=\; x_a\,y_b$")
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
        if view[1] == far[1]:
            ax.text(0.12, h - 0.2, "turn both arrows:", ha="left", va="center", fontsize=12, color=INK)
            ax.text(0.12, h - 0.42, r"$\mathbf{x}\to R\mathbf{x},\; \mathbf{y}\to R\mathbf{y}$", ha="left", va="center", fontsize=12, color=INK)
        for k, text in enumerate(lines):
            ax.text(W / 2, 0.47 - 0.29 * k if len(lines) > 1 else 0.33, text, ha="center", va="center", fontsize=13, color=INK)
        frames.append(banded(canvas(fig), r"$x_1 y_2 - x_2 y_1 \;=\;$ area between the arrows"))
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
    d, h = np.load(folder / "pieces_numbers.npz"), 6.0
    xs, ys, cell, base = d["x"], d["y"], 0.189 / 3, 3.42 / 6.0
    tall = cell * W / h
    heads = ["all nine products", "degree 0", "degree 1", "degree 2"]
    notes = ["$x_a\\,y_b$", "average of\nthe diagonal", "half the difference\nof mirrored cells", "what is left"]
    terms = [r"$\mathbf{x}\mathbf{y}^\top$", r"$\frac{1}{3}(\mathbf{x}\cdot\mathbf{y})\,I$", r"$\frac{1}{2}(\mathbf{x}\mathbf{y}^\top-\mathbf{y}\mathbf{x}^\top)$", r"$S$"]
    moves = [r"turn: $\mathbf{x}\to R\mathbf{x},\, \mathbf{y}\to R\mathbf{y}$", r"$D^{(0)}=1$: stays", r"$D^{(1)}$: turns by $R$", r"$D^{(2)}$: $S\to RSR^\top$"]
    objects = ["two arrows", "a ball", r"the arrow $\frac{1}{2}\,\mathbf{x}\times\mathbf{y}$", "a stretch"]

    def draw(f, shown):
        fig, under, over = page(h, None)
        high, low = W * 370 / 1440 / h, 0.90 / h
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
            write(over, c * W, h - 0.32, terms[k], 14, alpha=on)
            write(over, c * W, h - 0.78, heads[k], 12.5, bfs.PURPLE_STRONG, alpha=on)
            label(fig, c, base - 0.26 / h, notes[k], 10.5, bfs.MUTED, alpha=on)
            write(over, c * W, 0.78, objects[k], 12, alpha=on)
            write(over, c * W, 0.46, moves[k], 11.5, bfs.PURPLE_STRONG, alpha=1.0 if min(shown) == 1 else 0.0)
            if k:
                label(fig, (COLUMNS[k - 1] + c) / 2 - 0.004, base + 1.5 * tall, "$=$" if k == 1 else "$+$", 18, alpha=on)
                write(over, (COLUMNS[k - 1] + c) / 2 * W + (0.08 if k == 3 else -0.03), h - 0.32, "$=$" if k == 1 else "$+$", 15, alpha=on)
        for v, name in ((xs[f], "x"), (ys[f], "y")):                      # name the arrows at their tips
            tip = on_page(1.15 * v + 0.2 * v, (COLUMNS[0], (low + high / 2) * h / W), 12)
            label(fig, tip[0], tip[1] * W / h, rf"$\mathbf{{{name}}}$", 13, INK)
        key(fig, 0.5, 0.15 / h, "negative, pulled in", "positive, pushed out")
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
    animate("eq_pieces", frames, times + [110] * (len(xs) - 1), built, quality=62, whole=True)


def blocks(_, n=90):
    """The 9x9 matrix acting on the nine products, before and after the change of basis."""
    c, frames, h = model.full_basis(1, 1), [], 4.35
    x, y = np.array([0.55, 0.45, 0.80]), np.array([0.90, -0.35, 0.45])
    before = np.kron(model.XYZ_TO_ONE @ x / np.linalg.norm(x), model.XYZ_TO_ONE @ y / np.linalg.norm(y))
    cell, base = 0.262, 0.98
    for f in range(n):
        r = turn((0.55, 0.25, 1.0), 2 * np.pi * (f / n))
        big = np.kron(model.wigner(1, r), model.wigner(1, r))
        fig, under, over = page(h, r"$\mathbf{x}\otimes\mathbf{y} \;\mapsto\; \bigl(D^{(1)}(R)\otimes D^{(1)}(R)\bigr)\,(\mathbf{x}\otimes\mathbf{y})$")

        def cells(x0, values, limit):
            for (i, j), v in np.ndenumerate(values):
                over.add_patch(Rectangle((x0 + j * cell, base + (8 - i) * cell), cell, cell, fc=SIGNED(0.5 + 0.5 * v / limit), ec="white", lw=0.8, zorder=3))
            over.add_patch(Rectangle((x0, base), values.shape[1] * cell, 9 * cell, fill=False, ec=bfs.SPINE, lw=1.0, zorder=4))

        for x0, matrix, vector, title, names in (
                (0.12, big, before, "nine products in the original order", (r"$D^{(1)}\!\otimes D^{(1)}$", r"$\mathbf{x}\otimes\mathbf{y}$", "turned")),
                (3.76, c @ big @ c.T, c @ before, r"after the change of basis $C$", (r"$C\,(D^{(1)}\!\otimes D^{(1)})\,C^\top$", r"$C(\mathbf{x}\otimes\mathbf{y})$", "turned"))):
            wide = 9 * cell
            cells(x0, matrix, 1.0), cells(x0 + wide + 0.12, vector[:, None], 0.8), cells(x0 + wide + 0.68, (matrix @ vector)[:, None], 0.8)
            write(over, x0 + wide + 0.53, base + 4.5 * cell, "$=$", 14)
            write(over, x0 + 1.64, h - 0.80, title, 12)
            write(over, x0 + wide / 2, base - 0.2, names[0], 12)
            write(over, x0 + wide + 0.25, base - 0.2, names[1], 11 if x0 < 1 else 10)
            write(over, x0 + wide + 0.81, base - 0.42, names[2], 10.5, bfs.MUTED)
            if x0 > 1:
                for start, size in ((0, 1), (1, 3), (4, 5)):
                    y0 = base + (9 - start - size) * cell
                    for left, w in ((x0 + start * cell, size * cell), (x0 + wide + 0.12, cell), (x0 + wide + 0.68, cell)):
                        over.add_patch(Rectangle((left, y0), w, size * cell, fill=False, ec=INK, lw=1.9, zorder=6))
                write(over, x0 + 1.3 * cell, base + 8.5 * cell, r"$D^{(0)}=1$", 11, ha="left")
                write(over, x0 + 4.3 * cell, base + 6.5 * cell, r"$D^{(1)}(R)$", 11, ha="left")
                write(over, x0 + 3.7 * cell, base + 2.5 * cell, r"$D^{(2)}(R)$", 11, ha="right")
        write(over, W / 2, 0.36, rf"$R$: turn by ${360 * f // n}^\circ$ about a fixed axis", 12)
        key(fig, 0.5, 0.12 / h)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_blocks", frames, [110] * n, 11, quality=80)


# The rows of C: a sum of products over the square root of a whole number.
CHANGE_ROWS = [("x1y1+x2y2+x3y3", 3), ("x3y1-x1y3", 2), ("x1y2-x2y1", 2), ("x2y3-x3y2", 2),
               ("x1y2+x2y1", 2), ("x2y3+x3y2", 2), ("2x3y3-x1y1-x2y2", 6), ("x1y3+x3y1", 2), ("x1y1-x2y2", 2)]


def basis(folder):
    """The matrix C, its rows written out, and the function on the sphere that both sides describe."""
    for (text, root), row in zip(CHANGE_ROWS, CHANGE):                   # every printed formula is a row of C
        printed = np.zeros(9)
        for sign, times, a, b in re.findall(r"([+-]?)(\d?)x(\d)y(\d)", text):
            printed[3 * (int(a) - 1) + int(b) - 1] = (-1 if sign == "-" else 1) * int(times or 1) / np.sqrt(root)
        assert np.allclose(printed, row), text
    formulas = [rf"$\frac{{1}}{{\sqrt{{{root}}}}}\,(" + re.sub(r"([xy])(\d)", r"\1_\2", text) + ")$" for text, root in CHANGE_ROWS]
    h, cell, x0, low, frames = 7.80, 0.345, 0.15, 2.67, []
    pure, mixed = (on_white(Image.open(folder / f"basis_{name}_000.png")) for name in ("harmonics", "mixed"))
    top = low + 9 * cell
    products_at, weights_at = top + 0.12, x0 + 9 * cell + 0.12
    for f in range(BASIS_FRAMES):
        _, a, b = basis_vectors(f)
        products = np.kron(a, b)
        weights = CHANGE @ products
        fig, under, over = page(h, r"$F(\hat{\mathbf{r}}) \;=\; \sum_{a,b}\, x_a y_b\; B_{ab}(\hat{\mathbf{r}}) \;=\; \sum_{\ell,m}\, f^{(\ell)}_m\; Y_\ell^m(\hat{\mathbf{r}})$")

        def box(x, y, value, limit, text=None):
            over.add_patch(Rectangle((x, y), cell, cell, fc=SIGNED(0.5 + 0.5 * value / limit), ec="white", lw=0.8, zorder=3))
            if text:
                write(over, x + cell / 2, y + cell / 2, text, 9)

        def frame(x, y, w, t, color=INK, lw=1.7):
            over.add_patch(Rectangle((x, y), w, t, fill=False, ec=color, lw=lw, zorder=6))

        write(over, x0, h - 0.80, r"original order: weights $x_a y_b$ of nine mixed shapes $B_{ab}$", 12, ha="left")
        for k in range(9):
            middle = x0 + (k + 0.5) * cell
            cut(fig, mixed, 12.6, (1.4 * (k - 4), 0), (0.69, 0.69), (middle, products_at + cell + 0.44), cell / 1.38)
            write(over, middle, products_at + cell + 0.14, rf"$x_{k // 3 + 1}y_{k % 3 + 1}$", 10.5)
            box(x0 + k * cell, products_at, products[k], 0.8)
        frame(x0, products_at, 9 * cell, cell, bfs.SPINE, 1.0)
        for (i, j), value in np.ndenumerate(CHANGE):
            box(x0 + j * cell, top - (i + 1) * cell, value, 1.0, number(value) if abs(value) > 1e-6 else None)
        write(over, x0 + 4.5 * cell, low - 0.18, "change of basis $C$: it never changes", 11.5)
        write(over, weights_at + cell / 2, top + 0.18, "$f$", 13)
        write(over, 4.80, top + 0.18, r"$= C\,(\mathbf{x}\otimes\mathbf{y})$, row by row", 11.5)
        write(over, 6.20, top + 0.18, r"$Y_\ell^m$", 12.5)
        for k in range(9):
            y = top - (k + 0.5) * cell
            box(weights_at, y - cell / 2, weights[k], 0.8)
            write(over, weights_at + cell + 0.12, y, "$=$", 11)
            write(over, weights_at + cell + 0.26, y, formulas[k], 11.5, ha="left")
            cut(fig, pure, 12.6, (1.4 * (k - 4), 0), (0.69, 0.69), (6.20, y), cell / 1.38)
        for l, rows in enumerate(DEGREES):
            high, bottom = top - rows.start * cell, top - rows.stop * cell
            frame(weights_at, bottom, cell, high - bottom), frame(x0, bottom, 9 * cell, high - bottom, lw=1.2)
            over.plot([6.45, 6.51, 6.51, 6.45], [high - 0.05, high - 0.05, bottom + 0.05, bottom + 0.05], color=INK, lw=1.3, zorder=6)
            write(over, 6.60, (high + bottom) / 2, rf"$\ell={l}$", 12, bfs.PURPLE_STRONG, ha="left")
        write(over, 5.42, products_at + cell + 0.40, rf"$\mathbf{{x}}$ and $\mathbf{{y}}$ turned by ${360 * f // BASIS_FRAMES}^\circ$", 12)
        key(fig, 5.42 / W, (products_at + cell + 0.10) / h)

        shapes, y = on_white(Image.open(folder / f"basis_shapes_{f:03d}.png")), 1.42
        for k, (x, name) in enumerate(((1.05, "original function $F$"), (3.00, r"$\ell=0$: stays"), (4.55, r"$\ell=1$: turns"), (6.15, r"$\ell=2$: turns"))):
            cut(fig, shapes, 9.6, (2.4 * (k - 1.5), 0), (1.02, 1.02), (x, y), 0.86)
            write(over, x, 0.42, name, 12, bfs.PURPLE_STRONG if k else INK)
        for x, sign in ((2.25, "$=$"), (3.62, "$+$"), (5.28, "$+$")):
            write(over, x, y, sign, 18)
        write(over, W / 2, 0.13, "All four shapes are drawn at the same scale.", 10, bfs.MUTED)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_basis", frames, [110] * BASIS_FRAMES, 13, quality=90, refresh=10)


def neighbors(folder):
    """The pattern around an atom, and the numbers that describe it."""
    frames, h, n = [], 5.15, count(folder, "neighbors")
    unit, tops = W / 11.4, (1, 2, 4)
    atoms = np.array(NEIGHBORS) / np.linalg.norm(NEIGHBORS, axis=1, keepdims=True)
    for f in range(n):
        spin = turn(NEIGHBOR_AXIS, 2 * np.pi * f / n)
        now = atoms @ spin.T
        fig, under, over = page(h, r"pattern$(\hat{\mathbf{r}}) \;=\; \sum_{\ell=0}^{L}\, \mathbf{m}_i^{(\ell)} \cdot\, Y^{(\ell)}(\hat{\mathbf{r}}), \qquad \mathbf{m}_i^{(\ell)} = \sum_j\, Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$", 13.5)
        cut(fig, on_white(Image.open(folder / f"neighbors_{f:03d}.png")), 11.4, (0, 0), (5.7, 1.85), (W / 2, h - 2.12), unit)
        numbers = [model.harmonics(l, now).sum(0) for l in range(5)]
        for l in range(5):                                               # turning the neighbors multiplies the numbers by D
            assert np.allclose(numbers[l], model.wigner(l, spin) @ model.harmonics(l, atoms).sum(0))
        for k, top in enumerate(tops):
            x = W / 2 + 3.7 * (k - 1) * unit
            write(over, x, h - 0.78, rf"$L={top}$", 13, bfs.PURPLE_STRONG)
            for j, v in enumerate(now):                                  # number the neighbors that are not hidden
                spot = np.array([v @ RIGHT, v @ UP])
                if v @ VIEW > -0.15 or np.linalg.norm(spot) > 0.6:
                    away = 1.45 * spot + 0.36 * spot / max(np.linalg.norm(spot), 0.3)
                    write(over, x + away[0] * unit, h - 2.12 + away[1] * unit, str(j + 1), 10.5, TEAL)
            total = sum(2 * l + 1 for l in range(top + 1))
            slots = total + 0.9 * top
            step, base = 0.076, 1.24
            start = x - slots * step / 2
            for l in range(top + 1):
                w = (2 * l + 1) * step
                over.plot([start - 0.01, start + w + 0.01], [base, base], color=bfs.SPINE, lw=0.9, zorder=3)
                for m, v in enumerate(numbers[l]):
                    over.add_patch(Rectangle((start + (m + 0.12) * step, base), 0.76 * step, 0.29 * v, fc=bfs.PURPLE if v > 0 else "#EFA02F", ec="none", zorder=4))
                write(over, start + w / 2, 0.74, str(l), 10.5, bfs.MUTED)
                start += w + 0.9 * step
            write(over, x, 0.5, f"{total} numbers", 11.5)
        write(over, 0.09, 0.74, r"$\ell$", 11, bfs.MUTED, ha="left")
        write(over, 0.09, 1.24, r"$\mathbf{m}_i^{(\ell)}$", 12, ha="left")
        write(over, W / 2, 0.17, r"turn the neighbors: $\hat{\mathbf{r}}_{ij}\to R\,\hat{\mathbf{r}}_{ij}$, so $\mathbf{m}_i^{(\ell)}\to D^{(\ell)}(R)\,\mathbf{m}_i^{(\ell)}$ and the pattern turns by $R$", 12)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_neighbors", frames, [100] * len(frames), 0, quality=62, whole=True)


def align(folder):
    numbers, frames, h = np.load(folder / "align_numbers.npy"), [], 3.75
    n, side = len(numbers), 2.9
    for f in range(n):
        value = numbers[f]
        e = np.array([value[3], value[1], value[2]])                     # degree one lists the direction as (y, z, x)
        e /= np.linalg.norm(e)
        fig, under, over = page(h, r"bars: $\;Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})\,, \qquad R$ turns the edge onto the $z$ axis")
        cut(fig, on_white(Image.open(folder / f"align_{f:03d}.png")), 3.6, (0, 0), (1.8, 1.8), (1.45, 1.6), side / 3.6)
        scale = side / 3.6
        foot = np.array([1.45, 1.6 - 0.55 * scale])
        tip = foot + 1.5 * scale * np.array([e @ RIGHT, e @ UP])
        write(over, 1.63, 2.95, r"$z$", 13, bfs.MUTED)
        write(over, foot[0] - 0.32, foot[1], "$i$", 13), write(over, tip[0] + 0.3, tip[1], "$j$", 13, TEAL)
        middle = foot + 0.42 * (tip - foot)
        write(over, middle[0] + 0.12, middle[1] - 0.2, r"$R\,\hat{\mathbf{r}}_{ij}$", 12.5, ha="left")
        ax = fig.add_axes([0.43, 0.75 / h, 0.55, 1.95 / h])
        x, start = [], 0
        for l in range(4):
            x += [start + k for k in range(2 * l + 1)]
            ax.text(start + l, 1.12, rf"$\ell={l}$", ha="center", fontsize=12.5, color=bfs.PURPLE_STRONG)
            for k in range(2 * l + 1):
                ax.text(start + k, -0.98, rf"${k - l}$", ha="center", fontsize=9.5 if k != l else 11, color=INK if k == l else bfs.MUTED)
            ax.plot([start - 0.45, start + 2 * l + 0.45], [0, 0], color=bfs.SPINE, lw=1)
            start += 2 * l + 2
        ax.bar(x, value, 0.74, color=[bfs.PURPLE if v > 0 else "#EFA02F" for v in value])
        ax.set(xlim=(-0.8, start - 1.2), ylim=(-0.85, 1.05))
        ax.axis("off")
        write(over, 0.705 * W, 0.45, r"order $m$", 11.5, bfs.MUTED)
        done = max(abs(v) for k, v in enumerate(value) if k not in (0, 2, 6, 12)) < 1e-6
        write(over, 0.705 * W, 0.17, r"on the axis: $\;Y_\ell^m = 0\;$ for every $m\neq 0$", 12.5, alpha=1.0 if done else 0.0)
        frames.append(canvas(fig))
        plt.close(fig)
    order = list(range(n)) + list(range(n - 1, 0, -2))
    animate("eq_align", [frames[i] for i in order], [80] * (n - 1) + [2200] + [45] * (len(order) - n), n - 1, whole=True)


def message_passing(_):
    """Compare the same three operations in a standard and a spherical GNN."""
    fig = plt.figure(figsize=(W, 4.02), dpi=200, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, W), ylim=(0, 4.02))
    ax.axis("off")
    cols = (2.21, 4.12, 6.10)
    muted, purple = bfs.MUTED, bfs.PURPLE_STRONG
    for x, title in zip(cols, ("Send a message", "Sum messages", "Update atom $i$")):
        write(ax, x, 3.81, title, 13)
    # The same three neighbors surround i throughout. Highlight one edge,
    # then all incoming edges, then the updated atom.
    for stage, x in enumerate(cols):
        center = np.array([x, 2.98])
        neighbors = center + np.array([[-0.61, 0.36], [0.61, 0.27], [-0.11, -0.52]])
        for j, point in enumerate(neighbors):
            active = stage == 1 or (stage == 0 and j == 0)
            color = TEAL if stage == 1 else bfs.PURPLE
            ax.plot(*np.array([point, center]).T, color=bfs.GRID, lw=2.2, zorder=1)
            if active:
                d = (center - point) / np.linalg.norm(center - point)
                arrow(ax, point + 0.14 * d, center - 0.18 * d, color, lw=2.1)
            ax.add_patch(Circle(point, 0.125, fc=bfs.TEAL_LIGHT if stage == 1 else bfs.PURPLE_LIGHT if active else bfs.PURPLE_SOFT,
                                ec=color if active else bfs.SPINE, lw=1.3, zorder=3))
        ax.add_patch(Circle(center, 0.155, fc=bfs.PURPLE if stage == 2 else "white",
                            ec=bfs.PURPLE if stage == 2 else INK, lw=1.6, zorder=3))
        write(ax, *center, "$i$", 14, "white" if stage == 2 else INK)
        if stage == 0:
            write(ax, *neighbors[0], "$j$", 13, purple)
            write(ax, x - 0.21, 3.36, r"$\mathbf{m}_{ij}$", 12, purple)
        if stage == 1:
            write(ax, x + 0.36, 2.76, r"$\mathbf{m}_i$", 13, TEAL)
        if stage == 2:
            write(ax, x + 0.36, 2.76, r"$\mathbf{h}'_i$", 13, purple)
    for x in (3.17, 5.09):
        arrow(ax, (x - 0.15, 2.98), (x + 0.15, 2.98), muted, lw=1.4)
    ax.plot([0.10, 7.10], [2.18, 2.18], lw=0.9, color=bfs.GRID)
    for y, label1, label2, eq in ((1.73, "Standard", "GNN", False), (0.92, "Spherical", "GNN", True)):
        color = purple if eq else INK
        write(ax, 0.59, y + 0.11, label1, 12.5, color)
        write(ax, 0.59, y - 0.11, label2, 12.5, color)
        sub = r"_{\rm eq}" if eq else ""
        terms = (r"$\phi" + sub + r"(\mathbf{h}_j,\mathbf{r}_{ij})$",
                 r"$\sum_{j}\mathbf{m}_{ij}$",
                 r"$\psi" + sub + r"(\mathbf{h}_i,\mathbf{m}_i)$")
        for k, (x, width, term) in enumerate(zip(cols, (1.78, 1.33, 1.95), terms)):
            edge, fill, ink = (TEAL, bfs.TEAL_LIGHT, INK) if k == 1 else (
                (bfs.PURPLE, bfs.PURPLE_LIGHT, purple) if eq else (bfs.SPINE, "white", INK))
            ax.add_patch(FancyBboxPatch((x - width / 2, y - 0.30), width, 0.60,
                          boxstyle="round,pad=0,rounding_size=0.09", fc=fill, ec=edge, lw=1.35))
            write(ax, x, y, term, 14, ink)
        for x0, x1 in ((3.16, 3.40), (4.84, 5.07)):
            arrow(ax, (x0, y), (x1, y), muted, lw=1.4)
    for x, line1, line2, color in zip(cols, ("Equivariant", "Same", "Equivariant"),
                                        ("message", "neighbor sum", "update"), (purple, TEAL, purple)):
        write(ax, x, 0.39, line1, 12, color)
        write(ax, x, 0.18, line2, 12, color)
    with plt.rc_context({"savefig.transparent": False, "savefig.facecolor": "white"}):
        save(fig, "eq_message_passing")


def layer(_):
    """One layer, from a neighbor to the updated atom."""
    fig = plt.figure(figsize=(W, 4.2), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 72), ylim=(0, 42))
    ax.axis("off")

    def box(x, y, w, h, head, sub, edge, fill):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0,rounding_size=1.1", fc=fill, ec=edge, lw=1.5, zorder=3))
        ax.text(x, y + (1.35 if sub else 0), head, ha="center", va="center", fontsize=11.5, color=bfs.TEXT, zorder=4)
        if sub:
            ax.text(x, y - 1.75, sub, ha="center", va="center", fontsize=10, color=bfs.MUTED, zorder=4)

    ax.add_patch(FancyBboxPatch((1.2, 6.2), 69.6, 31.2, boxstyle="round,pad=0,rounding_size=1.6", fc="#FBF9FE", ec=bfs.SPINE, lw=1.2, ls=(0, (4, 3))))
    ax.text(36, 39.6, "one layer, repeated several times", ha="center", va="center", fontsize=12, color=bfs.PURPLE_STRONG)
    for x0, x1, text in ((2.6, 40.6, r"$\mathbf{m}_{ij}=\phi(\mathbf{h}_j,\mathbf{r}_{ij})$"), (42.4, 53.6, r"$\mathbf{m}_i=\sum_j\mathbf{m}_{ij}$"),
                         (55.4, 69.6, r"$\mathbf{h}'_i=\psi(\mathbf{h}_i,\mathbf{m}_i)$")):
        ax.plot([x0, x0, x1, x1], [30.4, 31.4, 31.4, 30.4], color=INK, lw=1.2, zorder=4)            # the boxes behind each equation
        ax.text((x0 + x1) / 2, 34.0, text, ha="center", va="center", fontsize=12.5, color=INK, zorder=4)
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
    ax.text(62.6, 28.0, r"atom $\mathbf{h}_i$", ha="center", va="center", fontsize=11.5, color=bfs.TEXT, zorder=4)
    arrow(ax, (62.6, 26.4), (62.6, 22.7), bfs.MUTED, lw=1.5)
    ax.text(10.6, 2.6, "start: atom types, degree 0", ha="center", va="center", fontsize=11, color=bfs.TEXT)
    ax.text(56.5, 2.6, "read out: energy (degree 0), forces (degree 1)", ha="center", va="center", fontsize=11, color=bfs.TEXT)
    arrow(ax, (10.6, 3.9), (10.6, 6.0), bfs.MUTED, lw=1.5)
    arrow(ax, (62.6, 6.2), (62.6, 3.9), bfs.MUTED, lw=1.5)
    save(fig, "eq_layer")


def wiring(folder):
    """Which degrees talk to which, for three filter degrees."""
    fig = plt.figure(figsize=(W, 3.0), facecolor="white")
    render = on_white(Image.open(folder / "pyramid_000.png"))
    w, h = render.size
    unit, icons = w / 10.6, []
    for l in range(4):
        x, y, r = w / 2, h / 2 - (2.28 - 1.52 * l) * unit, 0.74 * unit
        icons.append(np.asarray(render.crop((int(x - r), int(y - r), int(x + r), int(y + r)))))
    for k, filt in enumerate((0, 1, 2)):
        ax = fig.add_axes([0.005 + 0.333 * k, 0.0, 0.325, 0.76])
        for a in range(4):
            for b in range(abs(a - filt), min(a + filt, 3) + 1):
                hot = b == 1
                arrow(ax, (0.62, 3 - a), (3.32, 3 - b), INK if hot else "#CFC5DD", lw=1.9 if hot else 1.3)
        for side, x in ((0, 0.12), (1, 3.86)):
            for l in range(4):
                ax.imshow(icons[l], extent=(x - 0.40, x + 0.40, 3 - l - 0.40, 3 - l + 0.40), interpolation="lanczos", zorder=4)
        ax.set(xlim=(-0.62, 4.6), ylim=(-0.5, 3.5), aspect="equal")
        ax.axis("off")
        label(fig, 0.1675 + 0.333 * k, 0.955, rf"({'abc'[k]}) filter degree $\ell_f={filt}$", 12)
        rule = (r"$\ell=\ell_{\mathrm{in}}$", r"$|\ell_{\mathrm{in}}-1|\leq\ell\leq\ell_{\mathrm{in}}+1$", r"$|\ell_{\mathrm{in}}-2|\leq\ell\leq\ell_{\mathrm{in}}+2$")[k]
        label(fig, 0.1675 + 0.333 * k, 0.875, rule, 11.5, INK)
        label(fig, 0.052 + 0.333 * k, 0.79, r"$\ell_{\mathrm{in}}$", 12, bfs.MUTED), label(fig, 0.283 + 0.333 * k, 0.79, r"$\ell$", 12, bfs.MUTED)
    save(fig, "eq_wiring")


ALL = dict(forces=forces, compose=compose, represent=represent, triangle=triangle, circle=circle, pyramid=pyramid, mix=mix, stretch=stretch, table=table, area=area, pieces=pieces, blocks=blocks, basis=basis,
           neighbors=neighbors, align=align, message_passing=message_passing, layer=layer, wiring=wiring)
if __name__ == "__main__":
    data = Path(sys.argv[1])
    for name in sys.argv[2:] or ALL:
        ALL[name](data)
