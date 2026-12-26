"""Generate the figures of the path-measures post.

    uv run python scripts/generate_path_measures_figures.py [name ...]
    uv run python scripts/generate_path_measures_figures.py --render FRAMES_DIR   # bead movies (Blender)
    uv run python scripts/generate_path_measures_figures.py --movies FRAMES_DIR   # compose them

Needs LaTeX (usetex), img2webp (libwebp) for the animations, and Blender for --render.
Colors: teal forward, amber reverse, blue controlled, purple target, rose poor model.
Each animation also writes NAME-still.webp, used for reduced motion and print.
"""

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
    for kind in ("forward", "reverse", "control"):
        subprocess.run(["blender", "-b", "--factory-startup", "-P", script, "--", folder, kind], check=True)


def bead_movie(name, folder, kinds, titles, colors, still):
    frames = []
    count = len(list(Path(folder).glob(f"{kinds[0]}_*.png")))
    for f in range(count):
        fig = plt.figure(figsize=(7.2, 2.75), dpi=200, facecolor="white")
        for i, (kind, title, color) in enumerate(zip(kinds, titles, colors)):
            ax = fig.add_axes([0.5 * i, 0.09, 0.5, 0.79])
            im = Image.open(Path(folder) / f"{kind}_{f:03d}.png")
            white = Image.new("RGBA", im.size, "white")
            # Feather the borders so the soft shadow does not end in a line.
            a = np.asarray(im).astype(float)
            ramp = [np.clip(np.minimum(np.arange(n), np.arange(n)[::-1]) / 36, 0, 1) for n in a.shape[:2]]
            a[..., 3] *= np.outer(*ramp)
            ax.imshow(Image.alpha_composite(white, Image.fromarray(a.astype("uint8"))), interpolation="lanczos")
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


def movies(folder):
    bead_movie("pm_which_way", folder, ("forward", "reverse"), ("Film A", "Film B"),
               (bfs.TEXT, bfs.TEXT), 20)
    bead_movie("pm_escorted", folder, ("forward", "control"),
               (r"bowl moves, beads lag behind", r"beads are carried with the bowl"), (F, C), 24)


# ---------------------------------------------------------------- static figures

def path_ensembles():
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.75), sharey=True, layout="constrained")
    for ax, T, name in zip(axes, (model.FAST, model.SLOW), ("fast", "slow")):
        steps = 400 if T == model.FAST else 2000
        t, keep = np.linspace(0, T, steps + 1), steps // 200
        for reverse, color in ((False, F), (True, R)):
            paths, _ = model.simulate(22, T, steps, rng, reverse=reverse)
            ax.plot(t[::keep] / T, paths[::keep, :, 0], color=color, lw=0.5, alpha=0.28)
        for reverse, color in ((False, F), (True, R)):
            mean = model.center(t, T) + model.mean_lag(t, T, reverse)
            ax.plot(t / T, mean, color="white", lw=3.4)
            ax.plot(t / T, mean, color=color, lw=2.4)
        ax.plot(t / T, model.center(t, T), color=bfs.TEXT, lw=1.3, ls=(0, (4, 3)))
        ax.set(xlim=(0, 1), ylim=(-3, 6.2), xticks=[0, 1], yticks=[0, model.L],
               title=rf"{name}: $T={T:g}$", xlabel=r"time $t/T$")
        ax.set_xticklabels(["$0$", "$1$"])
        ax.set_yticklabels(["$0$", "$L$"])
        bfs.clean_axes(ax)
    axes[0].set_ylabel("position")
    axes[0].text(0.05, 5.3, "reversed film: ahead", color=R, fontsize=11)
    axes[0].text(0.97, -2.5, "forward film: behind", color=F, fontsize=11, ha="right")
    axes[1].text(0.97, -2.5, "dashed: bowl center", color=bfs.TEXT, fontsize=11, ha="right")
    save(fig, "pm_path_ensembles")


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
    for ax, T, name in zip(axes, (model.FAST, model.SLOW), ("fast", "slow")):
        steps = 400 if T == model.FAST else 4000
        n = 40000 if T == model.FAST else 8000
        d = model.dissipation(T)
        s = np.sqrt(2 * d)
        _, wf = model.simulate(n, T, steps, rng)
        _, wr = model.simulate(n, T, steps, rng, reverse=True)
        print(f"T={T:g}: exact <W>={d:.3f} Var={2 * d:.3f}; forward {wf.mean():.3f} {wf.var():.3f}, "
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
        ax.set(ylim=(0, top * 1.42), xlabel=r"work $W-\Delta F$", title=rf"{name}: $T={T:g}$")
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
    titles = ("noising film, played backward", r"exact score", r"blurred score")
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
    animate("pm_diffusion_films", frames, [600] + [70] * (count - 2) + [2200], count - 1)


FIGURES = dict(paths=path_ensembles, shift=shift_relax, work=work, diffusion=diffusion)

if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--render"]:
        render(args[1])
    elif args[:1] == ["--movies"]:
        movies(args[1])
    else:
        for key in args or FIGURES:
            FIGURES[key]()
