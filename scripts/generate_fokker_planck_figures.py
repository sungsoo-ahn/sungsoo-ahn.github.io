"""Generate the figures of the Fokker-Planck post.

    uv run python scripts/generate_fokker_planck_figures.py            # vector figures
    uv run python scripts/generate_fokker_planck_figures.py --render   # also re-render the 3D scene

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

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib.colors import LinearSegmentedColormap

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


def scene():
    """LaTeX labels over the Blender render."""
    info = json.loads(ANCHORS.read_text())
    w, h = info["res"]
    fig = plt.figure(figsize=(7, 7 * h / w))
    ax = fig.add_axes([0, 0, 1, 1])
    # Feather the edges so the soft shadow does not end in a visible line.
    image = np.asarray(Image.open(SCENE).convert("RGBA")) / 255.0
    ramp = [np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / (0.045 * w), 0, 1) for n in (h, w)]
    image[..., 3] *= np.outer(*ramp)
    ax.imshow(image, extent=(0, 1, 0, 1), aspect="auto", interpolation="none")
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    for s in info["slices"]:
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
    ax.annotate(r"sample paths $x(t)$", xy=(0.535, 0.688), xytext=(0.36, 0.88), fontsize=16,
                color=bfs.TEXT, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=bfs.MUTED, lw=0.9, shrinkA=4, shrinkB=1))
    fig.savefig(OUT / "fp_paths_and_density.png", dpi=w / 7)
    plt.close(fig)


def flux():
    t = 0.3
    x = np.linspace(-3, 3, 600)
    p = model.density(x, t)
    drift_flux = lambda z: model.drift(z, t) * model.density(z, t)
    diff_flux = lambda z: -0.5 * model.G**2 * model.score(z, t) * model.density(z, t)
    total = lambda z: drift_flux(z) + diff_flux(z)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained")

    ax = axes[0]
    a, b = -0.85, -0.25
    ax.fill_between(x, p, color=bfs.PURPLE_LIGHT, lw=0)
    s = (x >= a) & (x <= b)
    ax.fill_between(x[s], p[s], color=bfs.PURPLE, alpha=0.28, lw=0)
    ax.plot(x, p, color=bfs.PURPLE)
    for z in (a, b):
        ax.plot([z, z], [0, 0.40], color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
    k = 1.9
    ya = 0.445
    arrow(ax, (a - k * total(a), ya), (a, ya), bfs.TEXT, 2.4)
    arrow(ax, (b, ya), (b + k * total(b), ya), bfs.TEXT, 2.4)
    ax.text(a - k * total(a) / 2, ya + 0.022, r"$J(x)$", ha="center", va="bottom")
    ax.text(b + 0.05, ya + 0.022, r"$J(x{+}\Delta x)$", ha="left", va="bottom")
    ax.set_xticks([a, b], [r"$x$", r"$x{+}\Delta x$"])
    ax.tick_params(axis="x", length=0)
    ax.get_xticklabels()[0].set_ha("right"); ax.get_xticklabels()[1].set_ha("left")
    ax.set_title("(a) Inflow minus outflow", loc="left")

    ax = axes[1]
    ax.fill_between(x, p, color=bfs.PURPLE_LIGHT, lw=0)
    ax.plot(x, p, color=bfs.PURPLE)
    grid = np.array([-2.4, -1.7, -0.9, -0.35, 0.35, 0.9, 1.7, 2.4])
    for row, fn, color, label in ((-0.10, drift_flux, bfs.AMBER, r"drift flux $f\,p_t$"),
                                  (-0.27, diff_flux, bfs.TEAL,
                                   r"diffusion flux $-\frac{g^2}{2}\,\partial_x p_t$")):
        for z in grid:
            d = 1.35 * fn(z)
            if abs(d) > 0.03:
                ax.annotate("", xy=(z + d / 2, row), xytext=(z - d / 2, row),
                            arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.22",
                                            color=color, lw=1.9, shrinkA=0, shrinkB=0))
        ax.text(0, row - 0.036, label, color=color, ha="center", va="top")
    ax.axhline(0, color=bfs.SPINE, lw=0.8)
    ax.set_xticks([]); ax.spines["bottom"].set_visible(False)
    ax.set_title("(b) What the flux is made of", loc="left")
    axes[0].set_ylim(0, 0.56); axes[1].set_ylim(-0.38, 0.56)
    for ax in axes:
        ax.set_xlim(-3, 3)
        ax.spines["left"].set_visible(False); ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False); ax.set_yticks([])
        ax.margins(0)
    save(fig, "fp_probability_flux")


def curvature():
    p = lambda z: np.exp(-z**2 / 2)
    dp = lambda z: -z * p(z)
    x = np.linspace(-3, 3, 500)
    h = 0.8
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained")
    for ax, c in zip(axes, (-1.0, 0.0)):
        bare(ax)
        ax.fill_between(x, p(x), color=bfs.PURPLE_LIGHT, lw=0)
        ax.plot(x, p(x), color=bfs.PURPLE)
        ax.set(xlim=(-3, 3), ylim=(0, 1.36))
        ax.set_xticks([c - h, c, c + h], [r"$x{-}\sigma$", r"$x$", r"$x{+}\sigma$"])
        ax.margins(0)

    ax, c = axes[0], -1.0
    line = lambda z: p(c) + dp(c) * (z - c)
    z = np.array([c - 1.0, c + 1.0])
    ax.plot(z, line(z), color=bfs.TEXT, lw=1.4)
    ax.plot([c - h, c + h], [p(c)] * 2, color=bfs.MUTED, lw=1, ls=(0, (3, 3)))
    arrow(ax, (c - h, p(c)), (c - h, line(c - h)), bfs.RED)
    arrow(ax, (c + h, p(c)), (c + h, line(c + h)), bfs.GREEN)
    ax.text(c - h - 0.1, (p(c) + line(c - h)) / 2, r"$-\sigma p'$", color=bfs.RED, ha="right", va="center")
    ax.text(c + h + 0.1, p(c) + 0.10, r"$+\sigma p'$", color=bfs.GREEN, ha="left", va="center")
    ax.plot(c, p(c), "o", color=bfs.TEXT, ms=5, zorder=6)
    ax.set_title("(a) Slope cancels", loc="left")

    ax, c = axes[1], 0.0
    avg = p(h)
    ax.plot([-h, h], [avg, avg], color=bfs.TEAL, lw=1.4)
    ax.plot([-h, h], [avg, avg], "o", color=bfs.TEAL, ms=5, zorder=6)
    ax.plot(0, 1, "o", color=bfs.TEXT, ms=5, zorder=6)
    arrow(ax, (0, 1), (0, avg), bfs.RED)
    ax.annotate(r"$\approx\frac{\sigma^2}{2}\,p''<0$", xy=(0.06, 0.87), xytext=(0.95, 1.12),
                color=bfs.RED, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=bfs.RED, lw=0.8, shrinkA=2, shrinkB=2))
    ax.text(0, 0.42, "neighbor average", color=bfs.TEAL, ha="center", va="top", fontsize=10)
    ax.set_title("(b) Curvature survives", loc="left")
    save(fig, "fp_curvature")


def check():
    rng = np.random.default_rng(0)
    n, steps = 100_000, 300
    times = np.linspace(0, model.T_END, steps + 1)
    xs = model.simulate_sde(model.sample_initial(n, rng), times, rng)
    x = np.linspace(-3.6, 3.6, 500)
    bins = np.linspace(-3.6, 3.6, 49)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.35), layout="constrained", sharey=True)
    for i, (ax, t) in enumerate(zip(axes, (0.0, 0.3, 1.5))):
        k = int(round(t / model.T_END * steps))
        count, _ = np.histogram(xs[k], bins=bins)
        hist = count / (n * np.diff(bins))
        ax.bar(bins[:-1], hist, width=np.diff(bins), align="edge", color=bfs.TEAL, alpha=0.38,
               lw=0, label="simulated particles")
        ax.plot(x, model.density(x, t), color=bfs.PURPLE, lw=2, label="exact density")
        bfs.style_axis(ax, r"$x$", r"$p_t(x)$" if i == 0 else "")
        ax.set_title(rf"$t={t:g}$")
        ax.set(xlim=(-3.6, 3.6), ylim=(0, 0.72), xticks=[-2, 0, 2], yticks=[0, 0.3, 0.6])
        mids = 0.5 * (bins[1:] + bins[:-1])
        exact = np.mean([model.density(mids + d, t) for d in np.linspace(-.075, .075, 21)], axis=0)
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
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), layout="constrained", sharey=True)
    for i, (ax, xs, name) in enumerate(zip(axes, runs, ("(a) SDE", "(b) Probability-flow ODE"))):
        ax.imshow(model.density(xx, tt), extent=(0, model.T_END, -3, 3), origin="lower",
                  aspect="auto", cmap=cmap, vmin=0, vmax=0.68, interpolation="bilinear")
        ax.plot(times, xs, color=bfs.TEXT, lw=0.9 if i == 0 else 1.2)
        bfs.style_axis(ax, r"$t$", r"$x$" if i == 0 else "")
        ax.margins(0)
        ax.set(xlim=(0, model.T_END), ylim=(-3, 3), xticks=[0, 0.5, 1], yticks=[-2, 0, 2])
        ax.set_title(name, loc="left")
    save(fig, "fp_sde_vs_ode")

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
    if SCENE.exists():
        scene()
    flux()
    curvature()
    check()
    sde_vs_ode()
