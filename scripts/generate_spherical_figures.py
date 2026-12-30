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
from spherical_layers_movies import AXIS, COLUMNS, NEIGHBOR_AXIS, NEIGHBORS, RIGHT, SIDES, STEP, UP, VIEW, on_page, split_table, turn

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


def page(h, equation, size=14.5):
    """A figure measured in inches, with the equation that it draws in a band on top."""
    fig = plt.figure(figsize=(W, h), dpi=200, facecolor="white")
    layers = []
    for z in (-1, 5):
        ax = fig.add_axes([0, 0, 1, 1], zorder=z)
        ax.set(xlim=(0, W), ylim=(0, h))
        ax.axis("off")
        layers.append(ax)
    under, over = layers
    under.add_patch(FancyBboxPatch((0.08, h - 0.56), W - 0.16, 0.48, boxstyle="round,pad=0,rounding_size=0.1", fc=bfs.PURPLE_LIGHT, ec="none"))
    if equation:
        write(over, W / 2, h - 0.32, equation, size)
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
    phi, frames, h, r0 = np.linspace(0, 2 * np.pi, 721), [], 5.85, 0.5
    where = dict(turned=1.25, a=3.0, b=4.62, dial=6.35)

    def disc(under, x, y, values):
        under.plot(x + r0 * np.cos(phi), y + r0 * np.sin(phi), color=bfs.SPINE, lw=0.8)
        for sign, color in ((1, bfs.PURPLE), (-1, "#EFA02F")):
            q = r0 * np.where(sign * values > 0, np.abs(values), 0)
            under.fill(x + q * np.cos(phi), y + q * np.sin(phi), color=color, lw=0)

    for f in range(n):
        al = 2 * np.pi * f / n
        fig, under, over = page(h, None)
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
            write(over, 0.32, y, rf"$m={m}$", 12.5, bfs.PURPLE_STRONG)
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
                over.plot([low[0], high[0]], [low[1], high[1]], color=bfs.PURPLE if v > 0 else "#EFA02F", lw=3.2, zorder=4)
            over.plot([tip[0], tip[0], d[0]], [y, tip[1], tip[1]], color=bfs.MUTED, lw=0.8, ls=(0, (2, 2)), zorder=4)
            arrow(over, d, tip, INK, lw=2.2)
            write(over, d[0], y - 0.69, rf"angle ${angle}$", 11)
        key(fig, 0.5, 0.17 / h)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_circle", frames, [110] * n, n // 9, quality=80)


FORMULAS = [["1"], ["y", "z", "x"], ["xy", "yz", "3z^2-1", "xz", "x^2-y^2"],
            [r"y(3x^2-y^2)", "xyz", "y(5z^2-1)", "z(5z^2-3)", "x(5z^2-1)", "z(x^2-y^2)", "x(x^2-3y^2)"]]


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
    theta = np.linspace(0, 2 * np.pi, 361)
    for f in range(n):
        fig, under, over = page(h, r"distance from the center in direction $\hat{\mathbf{r}}\;=\;\lvert Y_\ell^m(\hat{\mathbf{r}})\rvert$", 14)
        render = on_white(Image.open(folder / f"pyramid_{f:03d}.png"))
        for l in range(4):
            yy = h - 1.10 - 1.24 * l
            cut(fig, render, 10.6, (0, 2.28 - 1.52 * l), ((l + 0.5) * 1.5 + 0.02, 0.74), (3.85, yy), unit)
            write(over, 0.32, yy, rf"$\ell={l}$", 13.5, bfs.PURPLE_STRONG)
            for m in range(-l, l + 1):
                write(over, 3.85 + unit * 1.5 * m, yy - 0.59, rf"${FORMULAS[l][m + l]}$", 11 if l < 3 else 9.5, INK)
        for m in range(-3, 4):
            write(over, 3.85 + unit * 1.5 * m, 0.24, rf"$m={m}$", 11.5, bfs.MUTED)
        # how to read one shape: a cut through Y_1^0 with a sweeping direction
        under.add_patch(FancyBboxPatch((0.68, h - 2.78), 1.62, 2.08, boxstyle="round,pad=0,rounding_size=0.1", fc="none", ec=bfs.SPINE, lw=0.9))
        write(over, 1.49, h - 0.86, "how to read a shape", 11, bfs.MUTED)
        c, s = np.array([1.49, h - 1.75]), 0.5
        for sign, color in ((1, bfs.PURPLE), (-1, "#EFA02F")):
            q = s * np.where(sign * np.sin(theta) > 0, np.abs(np.sin(theta)), 0)
            under.fill(c[0] + q * np.cos(theta), c[1] + q * np.sin(theta), color=color, alpha=0.35, lw=0)
        t = np.pi / 2 + 1.15 * np.sin(2 * np.pi * f / n)
        d = np.array([np.cos(t), np.sin(t)])
        over.plot(*np.array([c, c + 0.62 * d]).T, color=bfs.MUTED, lw=1.0, ls=(0, (2, 2)))
        over.plot(*np.array([c, c + s * abs(d[1]) * d]).T, color=INK, lw=3)
        write(over, *(c + 0.73 * d), r"$\hat{\mathbf{r}}$", 12.5)
        write(over, c[0], c[1] - 0.75, r"dark length: $\lvert Y_1^0(\hat{\mathbf{r}})\rvert$", 11)
        # what the turning means here
        spin = turn([0, 0, 1], 2 * np.pi * f / n)
        triad(over, np.array([6.2, h - 1.62]), 0.42, spin)
        for k, text in enumerate(("axes and shapes", "turn together, only", "to show all sides")):
            write(over, 6.27, h - 2.12 - 0.19 * k, text, 10.5, bfs.MUTED)
        key(fig, 6.2 / W, (h - 0.86) / h, width=0.07)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("eq_harmonics", frames, [90] * len(frames), 6, quality=62, whole=True)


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
    """D times the coefficients of the upright shape gives the coefficients of the turned one."""
    d, frames, times, h = np.load(folder / "mix_numbers.npz"), [], [], 7.1
    c, done, matrix = np.round(d["weights"], 2) + 0.0, d["done"], d["matrix"]
    assert np.allclose(matrix[:, :, 2], d["weights"])
    upright = on_white(Image.open(folder / "upright_000.png"))
    built, unit = int(np.argmax(done.min(1) >= 1)), W / 12.0
    cell, base = 0.225, h - 1.40                                          # the matrix equation
    left = 3.72
    for f in range(len(c)):
        fig, under, over = page(h, r"$Y_2^0(R^{-1}\hat{\mathbf{r}}) \;=\; \sum_{m} c_m\,Y_2^m(\hat{\mathbf{r}}), \qquad \mathbf{c} = D^{(2)}(R)\,\mathbf{e}_0$", 14)
        render = on_white(Image.open(folder / f"mix_{f:03d}.png"))
        # 1. where the numbers come from
        cut(fig, upright, 4.4, (0, 0), (1.75, 2.0), (0.92, base), 0.36)
        write(over, 1.72, base + 0.27, r"upright shape $Y_2^0$", 11.5, ha="left")
        write(over, 1.72, base + 0.0, r"$\mathbf{e}_0$: only $m=0$", 11.5, ha="left")
        write(over, 1.72, base - 0.27, r"$R$ tilts it, see below", 11.5, ha="left")
        def cells(x, values, limit=1.0, mark=None):
            values = np.asarray(values)
            for (i, j), v in np.ndenumerate(values):
                over.add_patch(Rectangle((x + j * cell, base + (1.5 - i) * cell), cell, cell, fc=SIGNED(0.5 + 0.5 * v / limit), ec="white", lw=1.0, zorder=3))
            wide = values.shape[1] * cell
            over.add_patch(Rectangle((x, base - 2.5 * cell), wide, 5 * cell, fill=False, ec=bfs.SPINE, lw=1.0, zorder=4))
            if mark is not None:
                over.add_patch(Rectangle((x + mark * cell, base - 2.5 * cell), cell, 5 * cell, fill=False, ec=INK, lw=2.0, zorder=5))
            return x + wide / 2
        write(over, cells(left, matrix[f], mark=2), base - 0.76, r"$D^{(2)}(R)$", 12)
        write(over, cells(left + 1.42, np.eye(5)[:, 2:3]), base - 0.76, r"$\mathbf{e}_0$", 12)
        write(over, left + 1.88, base, "$=$", 15)
        write(over, cells(left + 2.1, c[f][:, None]), base - 0.76, r"$\mathbf{c}$", 12)
        for i in range(5):
            write(over, left + 2.42, base + (2 - i) * cell, rf"$c_{{{i - 2}}}={signed(c[f, i])}$", 11, ha="left")
        # 2. the five terms
        yy = h - 3.35
        for k in range(5):
            x, on = W / 2 + 2.3 * (k - 2) * unit, 0.25 + 0.75 * done[f, k]
            cut(fig, render, 12.0, (2.3 * (k - 2), 2.05), (1.02, 1.05), (x, yy), unit, on)
            value = c[f, k]
            write(over, x, yy + 0.77, rf"$c_{{{k - 2}}}\,Y_2^{{{k - 2}}}$", 13, alpha=on)
            write(over, x, yy - 0.74, rf"${signed(value)}$", 12, bfs.PURPLE if value > 0 else AMBER if value < 0 else bfs.MUTED, alpha=on)
            if k:
                write(over, x - 1.15 * unit, yy, r"$+$", 17, alpha=on)
        # 3. their sum
        full, added = done[f].min() >= 1, int((done[f] > 0.5).sum())
        low = 1.72
        for x, side in ((-2.75, -1), (2.75, 1)):
            cut(fig, render, 12.0, (x, -1.45), (2.05, 1.8), (W / 2 + x * unit, low), unit)
        write(over, W / 2 - 2.75 * unit, 0.52, r"sphere $+\sum_m c_m Y_2^m$" if full else "a plain sphere" if added == 0 else f"sphere + {added} of 5 terms", 12.5)
        write(over, W / 2 + 2.75 * unit, 0.52, r"sphere $+\;Y_2^0(R^{-1}\hat{\mathbf{r}})$, turned by $R$", 12.5)
        write(over, W / 2, low, r"$=$", 26, alpha=1.0 if full else 0.12)
        key(fig, 0.5, 0.17 / h, "negative, pulled in", "positive, pushed out")
        frames.append(canvas(fig))
        plt.close(fig)
        settled = f <= built and np.all((done[f] == 0) | (done[f] == 1))
        times.append(2600 if f == built else 1800 if f == 0 else 600 if settled else 75)
    animate("eq_mix", frames, [t if t != 75 or i <= built else 110 for i, t in enumerate(times)], built, quality=62, whole=True)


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


ALL = dict(forces=forces, circle=circle, pyramid=pyramid, mix=mix, stretch=stretch, table=table, area=area, pieces=pieces, blocks=blocks,
           neighbors=neighbors, align=align, layer=layer, wiring=wiring)
if __name__ == "__main__":
    data = Path(sys.argv[1])
    for name in sys.argv[2:] or ALL:
        ALL[name](data)
