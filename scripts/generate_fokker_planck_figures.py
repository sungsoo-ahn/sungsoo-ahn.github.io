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
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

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


def animate(name, frames, durations, still, quality=72, whole=False):
    """Write frames (PIL images) as a looping animated WebP plus a still (index or image).

    `whole` stores every frame in full, which avoids ghost blocks on smooth shading.
    """
    with tempfile.TemporaryDirectory() as tmp:
        cmd = ["img2webp", "-loop", "0"]
        cmd += ["-kmin", "0", "-kmax", "1"] if whole else []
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
    if now is None or now > 0.55:
        ax.annotate(r"sample paths $x(t)$", xy=(0.535, 0.688), xytext=(0.36, 0.88), fontsize=16,
                    color=bfs.TEXT, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=bfs.MUTED, lw=0.9, shrinkA=4, shrinkB=1))
    image = canvas(fig)
    plt.close(fig)
    return image


def paths_movie(folder):
    files = sorted(Path(folder).glob("movie_*.png"))
    frames = [scene(f, model.T_END * i / (len(files) - 1)) for i, f in enumerate(files)]
    animate("fp_paths_movie", frames, [900] + [80] * (len(files) - 2) + [2200], scene())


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
    x = np.linspace(-3, 3, 800)
    p, q = model.density(x, t), model.density(x, later)
    J = lambda z: model.ode_velocity(z, t) * model.density(z, t)     # total flux
    s = (x >= a) & (x <= b)
    gain = np.trapezoid((q - p)[s], x[s])
    print(f"slab: J(x)={J(a):.4f}, J(x+dx)={J(b):.4f}, (inflow-outflow)*dt="
          f"{(J(a) - J(b)) * (later - t):.4f}, mass gained={gain:.4f}, min gain {(q - p)[s].min():.4f}")
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7), layout="constrained")
    ax.fill_between(x, p, color=bfs.PURPLE_LIGHT, lw=0)
    ax.fill_between(x[s], p[s], color=bfs.PURPLE, alpha=0.26, lw=0)
    ax.fill_between(x[s], p[s], q[s], color=bfs.BLUE, alpha=0.75, lw=0)
    ax.plot(x, p, color=bfs.PURPLE)
    ax.plot(x[s], q[s], color=bfs.BLUE, lw=1.8)
    for z in (a, b):
        ax.plot([z, z], [0, 0.335], color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
    k, y = 4.0, 0.052
    arrow(ax, (a - k * J(a), y), (a, y), bfs.TEXT, 2.8)
    arrow(ax, (b, y), (b + k * J(b), y), bfs.TEXT, 2.8)
    ax.text(a - k * J(a) / 2, y + 0.012, r"$J_t(x)$", ha="center", va="bottom", fontsize=12)
    ax.text(b + 0.08, y + 0.012, r"$J_t(x{+}\Delta x)$", ha="left", va="bottom", fontsize=12)
    ax.text(a - k * J(a) / 2, y - 0.012, "inflow", ha="center", va="top")
    ax.text(b + 0.08, y - 0.012, "outflow", ha="left", va="top")
    mid = 0.5 * (a + b)
    top = model.density(np.array(mid), later)
    ax.annotate("density rises", xy=(mid, top), xytext=(mid, 0.355), ha="center", va="bottom",
                color=bfs.BLUE, arrowprops=dict(arrowstyle="-", color=bfs.BLUE, lw=0.9, shrinkA=1, shrinkB=1))
    ax.text(1.95, 0.262, r"$p_t(x)$", color=bfs.PURPLE_STRONG, fontsize=13, ha="left")
    bare(ax)
    ax.margins(0)
    ax.set(xlim=(-3, 3), ylim=(0, 0.4))
    ax.set_xticks([a, b], [r"$x$", r"$x{+}\Delta x$"])
    ax.tick_params(axis="x", length=0)
    save(fig, "fp_flux_slab")


def crossing():
    """Count particles crossing a point: all of a thin strip, or half of two wide strips."""
    columns = {-2.5: 10, -1.5: 8, -0.5: 6, 0.5: 4, 1.5: 2}      # particles per column
    dy = 0.62
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.0), layout="constrained")
    for ax, kind in zip(axes, ("drift", "diffusion")):
        x = np.array([-3.0, 2.5])
        height = dy * (5.7 - 2.0 * x)                           # just above the column tops
        ax.fill_between(x, height, color=bfs.PURPLE_LIGHT, lw=0)
        ax.plot(x, height, color=bfs.PURPLE)
        strips = [(-1, 0, bfs.AMBER)] if kind == "drift" else [(-2, 0, bfs.TEAL), (0, 2, bfs.RED)]
        for lo, hi, color in strips:
            z = np.array([lo, hi])
            ax.fill_between(z, dy * (5.7 - 2.0 * z), color=color, alpha=0.16, lw=0)
        count = {1: 0, -1: 0}
        for c, n in columns.items():
            for row in range(n):
                y = dy * (row + 0.5)
                if kind == "drift":
                    step, crosses = 1, c == -0.5
                else:
                    step = 1 if (row + (c in (-0.5, 1.5))) % 2 == 0 else -1
                    crosses = abs(c) < 2 and step * c < 0
                color = (bfs.AMBER if kind == "drift" else bfs.TEAL if step > 0 else bfs.RED) if crosses else bfs.NEUTRAL
                count[step] += crosses
                ax.plot(c - 0.17 * step, y, "o", ms=4.2, color=color, zorder=6)
                ax.annotate("", xy=(c + 0.36 * step, y), xytext=(c - 0.17 * step, y), zorder=5,
                            arrowprops=dict(arrowstyle="-|>,head_width=0.13,head_length=0.22", color=color,
                                            lw=1.4, shrinkA=0, shrinkB=0))
        print(kind, "crossings right/left:", count[1], count[-1])
        ax.plot([0, 0], [0, 6.6], color=bfs.TEXT, lw=1.3)
        ax.text(0, -0.70, r"$x$", ha="center", va="top")
        spans = [(-1, 0, r"$f\Delta t$")] if kind == "drift" else [(-2, 0, r"$\sigma$"), (0, 2, r"$\sigma$")]
        for lo, hi, label in spans:
            ax.annotate("", xy=(lo, -0.42), xytext=(hi, -0.42), annotation_clip=False,
                        arrowprops=dict(arrowstyle="<->,head_width=0.12,head_length=0.2", color=bfs.MUTED,
                                        lw=0.9, shrinkA=0, shrinkB=0))
            ax.text((lo + hi) / 2 - (0.12 if kind == "drift" else 0), -0.62, label, ha="center", va="top")
        if kind == "drift":
            ax.text(0.25, 5.9, rf"${count[1]}$ cross $\rightarrow$", color=bfs.AMBER, va="center")
        else:
            ax.text(0.25, 5.9, rf"${count[1]}$ cross $\rightarrow$", color=bfs.TEAL, va="center")
            ax.text(0.25, 4.9, rf"${count[-1]}$ cross $\leftarrow$", color=bfs.RED, va="center")
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(-3, 2.5), ylim=(-1.35, 7.3))
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
        ax.plot([-3, 2.5], [0, 0], color=bfs.SPINE, lw=0.8)
    axes[0].set_title("(a) Drift: everyone moves", loc="left")
    axes[1].set_title("(b) Noise: half go each way", loc="left")
    save(fig, "fp_crossing")


def flux():
    """Drift flux + diffusion flux = total flux, for the planar example."""
    t, lim, y0 = 0.2, 2.75, 0.4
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
    grid = np.linspace(-2.4, 2.4, 11)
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
        ax.contour(X, Y, p, levels=p.max() * np.array([0.2, 0.5, 0.8]), colors=bfs.PURPLE_STRONG,
                   linewidths=0.6, alpha=0.45)
        keep = np.hypot(*F) > 0.022
        ax.quiver(gxs[keep], gys[keep], F[0][keep], F[1][keep], color=color, pivot="mid",
                  angles="xy", scale_units="xy", scale=0.27, width=0.0105,
                  headwidth=3.8, headlength=4.0, headaxislength=3.6, minlength=0.4, zorder=4)
        ax.set(xlim=(-lim, lim), ylim=(y0 - lim, y0 + lim), xticks=[], yticks=[])
        for sp in ax.spines.values():
            sp.set(visible=True, color=bfs.SPINE, linewidth=0.8)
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


def curvature():
    """Slope moves probability through an interval; curvature makes it pile up or drain.

    For kicks of fixed size h, (inflow - outflow) / h equals the average of the two
    neighbors minus the center value, so both readings appear in each panel.
    """
    h, k = 1.0, 0.42
    cases = (
        ("(a) Slope", lambda z: 0.78 - 0.24 * z, "in $=$ out", "no change", bfs.MUTED),
        ("(b) Peak", lambda z: 1.08 - k * z**2, "out $>$ in", "density falls", bfs.RED),
        ("(c) Valley", lambda z: 0.52 + k * z**2, "in $>$ out", "density rises", bfs.BLUE),
    )
    x = np.linspace(-1.28, 1.28, 300)
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.75), layout="constrained")
    for ax, (title, p, balance, result, color) in zip(axes, cases):
        inside = np.linspace(-h / 2, h / 2, 100)
        ax.fill_between(x, p(x), color=bfs.PURPLE_LIGHT, lw=0)
        ax.fill_between(inside, p(inside), color=bfs.PURPLE, alpha=0.24, lw=0)
        ax.plot(x, p(x), color=bfs.PURPLE)
        for z in (-h / 2, h / 2):
            ax.plot([z, z], [0, p(z)], color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
            flux = 0.5 * (p(z - h / 2) - p(z + h / 2)) / h      # net crossing at the boundary
            half = 1.35 * flux
            arrow(ax, (z - half, 0.2), (z + half, 0.2), bfs.TEAL, 2.4)
        average, center = 0.5 * (p(-h) + p(h)), p(0.0)
        change = 0.5 * (p(-h) - p(0)) - 0.5 * (p(0) - p(h))
        assert np.isclose(change, average - center)
        ax.plot([-h, h], [p(-h), p(h)], color=bfs.TEXT, lw=1, ls=(0, (2, 2)), zorder=4)
        ax.plot([-h, h], [p(-h), p(h)], "o", color=bfs.TEXT, ms=4, zorder=6)
        if abs(average - center) > 1e-9:
            arrow(ax, (0, center), (0, average), color, 2.4)
        ax.plot(0, center, "o", color=bfs.PURPLE_STRONG, ms=5.5, zorder=7)
        bare(ax)
        ax.margins(0)
        ax.set(xlim=(-1.28, 1.28), ylim=(0, 1.28))
        ax.set_xticks([-h, 0, h], [r"$x{-}\sigma$", r"$x$", r"$x{+}\sigma$"])
        ax.tick_params(axis="x", length=0)
        ax.set_title(title, loc="center")
        ax.set_xlabel(balance + "\n" + result, color=color, fontsize=11, linespacing=1.35)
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
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), dpi=230, layout="constrained", sharey=True,
                             facecolor="white")
    moving = []
    for i, (ax, xs, name) in enumerate(zip(axes, runs, ("(a) SDE", "(b) Probability-flow ODE"))):
        ax.imshow(model.density(xx, tt), extent=(0, model.T_END, -3, 3), origin="lower",
                  aspect="auto", cmap=cmap, vmin=0, vmax=0.68, interpolation="bilinear")
        lines = ax.plot(times, xs, color=bfs.TEXT, lw=0.9 if i == 0 else 1.2)
        heads = [ax.plot([], [], "o", color=bfs.AMBER if x < 0 else bfs.TEAL, ms=5, mec="white", mew=0.6,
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
    flux_slab()
    crossing()
    flux()
    curvature()
    check()
    sde_vs_ode()
