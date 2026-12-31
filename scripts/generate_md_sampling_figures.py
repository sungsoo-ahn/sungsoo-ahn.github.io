"""Generate the figures of the enhanced sampling post.

    python scripts/enhanced_sampling_model.py DATA_DIR
    python scripts/enhanced_sampling_movies.py DATA_DIR
    blender -b --factory-startup -P scripts/render_enhanced_sampling.py -- DATA_DIR KIND   # stuck, fill, wrong
    python scripts/enhanced_sampling_plane.py DATA_DIR
    blender -b --factory-startup -P scripts/render_enhanced_sampling.py -- DATA_DIR round
    python scripts/alanine_routes.py DATA_DIR
    blender -b --factory-startup -P scripts/render_alanine_dipeptide.py -- DATA_DIR --routes      # and again with --straight
    python scripts/simulate_alanine_dipeptide.py DATA_DIR
    blender -b --factory-startup -P scripts/render_alanine_dipeptide.py -- DATA_DIR
    python scripts/generate_md_sampling_figures.py DATA_DIR [name ...]

Colors: purple is the true landscape, amber the bias, rose the bead, teal the corrected estimate.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import blog_figure_style as bfs
import enhanced_sampling_model as m
import enhanced_sampling_plane as plane
from generate_fokker_planck_figures import WIDTH, animate, bare, canvas, feathered, save

ROSE = "#D23F63"
F = m.profile(m.S)
F0 = F - F.min()
QMAP = LinearSegmentedColormap.from_list("q", ["#7A53EC", "#C9B8FA", "#FBF7FF", "#F6CE8A", "#D08A1E"])


def figure(width=7.2, height=3.3):
    return plt.figure(figsize=(width, height), dpi=200, facecolor="white")


def picture(fig, box, path):
    ax = fig.add_axes(box)
    image = feathered(path, 0.02)
    # Drop the soft floor shadow (black, partly transparent): it does not survive compression.
    image[(image[..., :3].max(-1) < 0.05) & (image[..., 3] < 0.97), 3] = 0
    # Blend with white first: resampling a transparent edge leaves dark pixels around the surface.
    image = image[..., :3] * image[..., 3:] + 1 - image[..., 3:]
    ax.imshow(np.clip(image, 0, 1), interpolation="lanczos")
    ax.axis("off")
    return ax


def frame(ax, xlabel="", ylabel="", title="", color=None):
    bfs.clean_axes(ax)
    ax.set_xlabel(xlabel, labelpad=2)
    ax.set_ylabel(ylabel, labelpad=3)
    ax.set_title(title, color=color or bfs.TEXT, loc="left", pad=6)


def stuck(folder):
    """Plain dynamics: a long wait, then a crossing that takes almost no time."""
    d = np.load(folder / "stuck.npz")
    t, (a, b) = d["t"], d["slow"]
    frames = []
    for i in range(len(t)):
        fig = figure()
        ax = picture(fig, [0.0, 0.06, 0.55, 0.86], folder / f"stuck_{i:03d}.png")
        slow = a < i < b
        ax.set_title("slow motion" if slow else "time lapse", color=ROSE if slow else bfs.MUTED, y=0.97)
        ax = fig.add_axes([0.64, 0.19, 0.325, 0.64])
        seen = d["pt"] <= t[i]
        ax.axhline(0, color=bfs.MUTED, lw=1, ls=(0, (4, 3)))
        ax.plot(d["pt"][seen], d["path"][seen], color=bfs.PURPLE, lw=0.45)
        ax.plot(t[i], d["pos"][i, 0], "o", color=ROSE, ms=7, clip_on=False, zorder=5)
        ax.text(30, 0.08, "ridge", color=bfs.MUTED, fontsize=11, va="bottom")
        ax.set(xlim=(0, 1500), ylim=(-1.6, 1.6), yticks=[-1, 1], yticklabels=["A", "B"], xticks=[0, 500, 1000, 1500])
        frame(ax, "simulated time", "", r"position $x$ of the bead")
        frames.append(canvas(fig))
        plt.close(fig)
    dur = [900] + [90] * (a - 1) + [600] + [150] * (b - a - 1) + [500] + [90] * (len(t) - b - 2) + [2200]
    animate("md_stuck", frames, dur, len(t) - 1)


def reweight(_):
    """Flatten the barrier, sample, then undo the push with weights exp(V)."""
    x = m.run(-1, -m.A, 1500, m.STATIC, 3, every=100)[:, 0]
    w = np.exp(np.interp(x, m.S, m.STATIC))
    edges = np.linspace(-1.6, 1.6, 49)
    mid, h = (edges[1:] + edges[:-1]) / 2, edges[1] - edges[0]
    fine = np.linspace(-1.6, 1.6, 500)
    grid = m.S
    true = np.exp(-F0) / (np.exp(-F0).sum() * (grid[1] - grid[0]))
    v = np.interp(fine, m.S, m.STATIC)
    counts = np.unique(np.geomspace(40, len(x), 34).astype(int))
    frames = []
    for n in counts:
        fig = figure(7.2, 2.75)
        axes = [fig.add_axes([0.045 + 0.327 * k, 0.17, 0.285, 0.61]) for k in range(3)]
        ax = axes[0]
        f0 = np.interp(fine, m.S, F0)
        tilt = f0 + v
        ax.fill_between(fine, tilt, f0, color=bfs.AMBER, alpha=0.25, lw=0)
        ax.plot(fine, f0, color=bfs.PURPLE, lw=2)
        ax.plot(fine, tilt, color=bfs.AMBER, lw=2)
        ax.plot(x[n - 1], np.interp(x[n - 1], fine, tilt) + 0.6, "o", color=ROSE, ms=8)
        ax.text(0, 9.7, r"$U$", color=bfs.PURPLE, ha="center")
        ax.text(0, 4.4, r"push $V$", color=bfs.AMBER, ha="center")
        ax.set(ylim=(-0.4, 12))
        frame(ax, "$x$", "", "1. push")
        ax = axes[1]
        ax.bar(mid, np.histogram(x[:n], edges)[0] / n / h, h, color=bfs.AMBER, alpha=0.6, lw=0)
        ax.set(ylim=(0, 1.15))
        frame(ax, "$x$", "", "2. what we sample", bfs.AMBER)
        ax = axes[2]
        ax.bar(mid, np.histogram(x[:n], edges, weights=w[:n])[0] / w[:n].sum() / h, h, color=bfs.TEAL, alpha=0.6, lw=0)
        ax.plot(grid, true, color=bfs.PURPLE, lw=2)
        ax.text(1.55, 1.95, "true $p$", color=bfs.PURPLE, ha="right")
        ax.set(ylim=(0, 2.9))
        frame(ax, "$x$", "", r"3. weighted by $e^{\beta V}$", bfs.TEAL)
        for ax in axes:
            ax.set(xlim=(-1.6, 1.6), xticks=[-1, 1], xticklabels=["A", "B"], yticks=[])
            ax.spines["left"].set_visible(False)
        frames.append(canvas(fig))
        plt.close(fig)
    print("static bias: dF", m.difference(m.histogram(x, w)), "exact", m.EXACT)
    animate("md_reweight", frames, [900] + [110] * (len(frames) - 2) + [2400], len(frames) - 1)


def umbrella(_):
    """Windows measure pieces of F with unknown offsets; the overlaps fix the offsets."""
    counts, biases, p, f = m.umbrella(4)
    total = -np.log(np.where(p > 0, p, np.nan))
    base = np.nanmin(total)
    rng = np.random.default_rng(2)
    start = rng.uniform(1.5, 8.5, len(counts))
    colors = plt.cm.plasma(np.linspace(0.08, 0.82, len(counts)))
    pieces = []
    for c, v, fk, s0 in zip(counts, biases, f, start):
        ok = c > max(c.max() * 0.04, 8)
        y = np.where(ok, -np.log(np.where(ok, c, 1)) - v, np.nan)
        # In its own window a piece is known up to a constant: center it at a random height.
        true = y + fk + np.log(c.sum()) - base
        pieces.append((y - np.nanmean(y) + s0, true))
    show = len(counts)
    frames = []

    def draw(n, u, spring):
        fig = figure(7.2, 3.6)
        top, low = fig.add_axes([0.075, 0.66, 0.90, 0.25]), fig.add_axes([0.075, 0.13, 0.90, 0.43])
        for k in range(n):
            top.fill_between(m.S, 0, counts[k] / counts.max(), color=colors[k], alpha=0.55, lw=0)
            low.plot(m.S, (1 - u) * pieces[k][0] + u * pieces[k][1], color=colors[k], lw=3.2, solid_capstyle="round")
        if spring is not None:
            y = 0.5 * m.KAPPA * (m.S - m.CENTERS[spring]) ** 2 / 9
            top.plot(m.S[y < 1.15], y[y < 1.15], color=bfs.AMBER, lw=1.8)
        if u == 1:
            low.plot(m.S, F0, color=bfs.TEXT, lw=1.3, ls=(0, (4, 3)))
            low.text(0, 9.75, "exact profile (dashed)", ha="center", fontsize=11)
        for ax in (top, low):
            ax.set(xlim=(-1.6, 1.6), yticks=[], xticks=[-1, 0, 1])
        top.set(ylim=(0, 1.2), xticklabels=[])
        low.set(ylim=(-0.6, 11.5), xticklabels=["A", "0", "B"])
        frame(top, "", "", "samples in each window")
        frame(low, "", r"$F$", "one piece of the profile per window" if u == 0 else "slide the pieces until they agree")
        frames.append(canvas(fig))
        plt.close(fig)

    for k in range(show):
        draw(k + 1, 0, k)
    draw(show, 0, None)
    for u in np.linspace(0, 1, 16)[1:]:
        draw(show, u * u * (3 - 2 * u), None)
    err = (total - base - F0)[(np.abs(m.S) < 1.4)]
    print("umbrella: largest error kT", np.nanmax(np.abs(err - np.nanmean(err))))
    animate("md_umbrella", frames, [220] * show + [900] + [80] * 14 + [2600], len(frames) - 1)


def fill(folder):
    """Metadynamics along x: the bias fills A, then B, and its negative becomes F."""
    d = np.load(folder / "fill.npz")
    frames = []
    scale = m.GAMMA / (m.GAMMA - 1)
    for i, n in enumerate(d["hills"]):
        fig = figure()
        ax = picture(fig, [0.0, 0.06, 0.55, 0.86], folder / f"fill_{i:03d}.png")
        ax.set_title(f"{n} hills", color=bfs.AMBER, y=0.97)
        ax = fig.add_axes([0.64, 0.19, 0.345, 0.64])
        v = d["bias"][i]
        ax.fill_between(m.S, F0, F0 + v, color=bfs.AMBER, alpha=0.35, lw=0)
        ax.plot(m.S, F0 + v, color=bfs.AMBER, lw=1.6)
        ax.plot(m.S, F0, color=bfs.PURPLE, lw=2.2)
        x = d["pos"][i, 0]
        ax.plot(x, np.interp(x, m.S, F0 + v) + 0.45, "o", color=ROSE, ms=7, zorder=5)
        ax.text(0, 5.6, "$F(x)$", color=bfs.PURPLE, ha="center")
        ax.set(xlim=(-1.5, 1.5), ylim=(-0.4, 16.5), xticks=[-1, 1], xticklabels=["A", "B"], yticks=[])
        frame(ax, "position $x$", "", r"profile $F$ plus bias $V$")
        ax.spines["left"].set_visible(False)
        frames.append(canvas(fig))
        plt.close(fig)
    est = -scale * d["bias"][-1]
    print("fill: dF from the bias", m.difference(np.exp(-(est - est[np.abs(m.S) < 1.5].min())) * (np.abs(m.S) < 1.5)))
    animate("md_fill", frames, [1000] + [110] * (len(frames) - 2) + [2400], len(frames) - 1)


def wrong(folder):
    """The same method along y: a smooth profile, and a bead that never left A."""
    d = np.load(folder / "wrong.npz")
    s = m.SY
    x = np.linspace(-2, 2, 1601)
    p = np.exp(-m.potential(x[:, None], s)).sum(0)
    exact = -np.log(p)
    ok = np.abs(s + 0.2) < 2.3
    exact -= exact[ok].min()
    frames = []
    for i, n in enumerate(d["hills"]):
        fig = figure()
        ax = picture(fig, [0.0, 0.06, 0.55, 0.86], folder / f"wrong_{i:03d}.png")
        ax.set_title(f"{n} hills", color=bfs.AMBER, y=0.97)
        ax = fig.add_axes([0.64, 0.19, 0.345, 0.64])
        est = -m.GAMMA / (m.GAMMA - 1) * d["bias"][i]
        est -= est[ok].min()
        ax.plot(s, exact, color=bfs.PURPLE, lw=2.2)
        if n:
            ax.plot(s, est, color=bfs.AMBER, lw=2.2)
        ax.text(0.5, 0.93, "exact", color=bfs.PURPLE, ha="center", transform=ax.transAxes)
        ax.text(0.5, 0.82, "estimate", color=bfs.AMBER, ha="center", transform=ax.transAxes)
        ax.set(xlim=(-2.4, 2.4), ylim=(-0.4, 10.5), xticks=[-2, 0, 2], yticks=[])
        frame(ax, "position $y$", "", "profile along $y$")
        ax.spines["left"].set_visible(False)
        frames.append(canvas(fig))
        plt.close(fig)
    print("wrong: estimate minus exact at y=1.5", np.interp(1.5, s, est - exact))
    animate("md_wrong", frames, [1000] + [110] * (len(frames) - 2) + [2400], len(frames) - 1)


def alanine(folder):
    """A real molecule: plain dynamics against metadynamics in the two backbone angles."""
    movie = np.load(folder / "ala_movie.npz")
    plain, meta = np.load(folder / "ala_plain_1.npz"), np.load(folder / "ala_meta_1.npz")
    frames, pick = [], movie["pick"]
    for i, n in enumerate(pick):
        fig = figure(7.2, 2.85)
        ax = picture(fig, [-0.01, 0.05, 0.35, 0.82], folder / f"ala_{i:03d}.png")
        ax.set_title(f"{n / 1000:.1f} ns", color=bfs.MUTED, y=0.99)
        for k, (d, title, color) in enumerate(((plain, "plain", bfs.PURPLE), (meta, "metadynamics", bfs.AMBER))):
            ax = fig.add_axes([0.415 + 0.305 * k, 0.17, 0.265, 0.67])
            ax.axvspan(0, 180, color=bfs.TEAL, alpha=0.07, lw=0)
            ax.plot(d["phi"][:n + 1], d["psi"][:n + 1], ".", color=color, ms=2.2, alpha=0.55, mew=0)
            ax.plot(d["phi"][n], d["psi"][n], "o", color=ROSE, ms=6)
            ax.set(xlim=(-180, 180), ylim=(-180, 180), xticks=[-90, 90], yticks=[-90, 90] if k == 0 else [])
            frame(ax, r"angle $\phi$", r"angle $\psi$" if k == 0 else "", title, color)
            ax.yaxis.labelpad = -12
            ax.xaxis.labelpad = -4
        frames.append(canvas(fig))
        plt.close(fig)
    # Free energy of the phi > 0 side, from the late half of every metadynamics run.
    values = []
    for path in sorted(folder.glob("ala_meta_*.npz")):
        d = np.load(path)
        late = d["bias"][len(d["bias"]) // 2:]
        f = -10 / 9 * late.astype(float)
        grid = np.linspace(-180, 180, f.shape[1])
        p = np.exp(-(f - f.min((1, 2), keepdims=True))).sum(1)          # sum over psi (first axis)
        p /= p.sum(1, keepdims=True)
        right = (grid > 0) & (grid < 130)
        values.append(-np.log(p[:, right].sum(1) / p[:, ~right].sum(1)).mean())
    for path in sorted(folder.glob("ala_plain_*.npz")):
        phi = np.load(path)["phi"]
        print(path.name, "fraction with 0 < phi < 130:", ((phi > 0) & (phi < 130)).mean())
    phi = meta["phi"]
    print("metadynamics first there at ps", np.argmax((phi > 0) & (phi < 130)))
    print("dF(phi > 0) in kT per run", np.round(values, 2), "mean", np.mean(values), "sd", np.std(values, ddof=1))
    animate("md_alanine", frames, [900] + [110] * (len(frames) - 2) + [2400], len(frames) - 1)


def committor(folder):
    """The committor on the landscape, against the two candidate coordinates."""
    d = np.load(folder / "committor.npz")
    x, y, q = d["x"], d["y"], d["q"]
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = m.potential(X, Y) - m.potential(-1, -m.A)
    fig = plt.figure(figsize=(WIDTH, 2.75))
    ax = fig.add_axes([0.075, 0.17, 0.40, 0.70])
    masked = np.ma.masked_where(u > 11, q)
    im = ax.pcolormesh(x, y, masked.T, cmap=QMAP, vmin=0, vmax=1, shading="gouraud", rasterized=True)
    ax.contour(x, y, np.where(u > 11.5, np.nan, u).T, levels=np.arange(3, 11, 2), colors="white", linewidths=0.7, alpha=0.8)
    ax.contour(x, y, np.where(u > 11, np.nan, q).T, levels=[0.5], colors=[bfs.TEXT], linewidths=1.8)
    for center in ((-1.02, -m.A), (0.98, m.A)):                     # the two regions that end a race, as in m.committor
        ax.add_patch(plt.matplotlib.patches.Ellipse(center, 0.5, 1.2, fc="none", ec="white", lw=1.6, ls=(0, (3, 2))))
    ax.text(-1.0, -0.5, "A", ha="center", va="center", fontsize=14, color="white")
    ax.text(1.0, 0.5, "B", ha="center", va="center", fontsize=14, color="white")
    ax.set(xlim=(-1.6, 1.6), ylim=(-2.6, 2.6), xticks=[], yticks=[])
    ax.set_xlabel("$x$", labelpad=3)
    ax.set_ylabel("$y$", labelpad=3)
    ax.set_title(r"committor $q(x,y)$")
    for side in ax.spines.values():
        side.set_visible(False)
    # Committor values among typical configurations at fixed x, and at fixed y.
    weight = np.exp(-u)
    for k, (axis, s, title) in enumerate(((1, x, "fix $x$"), (0, y, "fix $y$"))):
        a = fig.add_axes([0.575 + 0.215 * k, 0.17, 0.19, 0.70])
        w = weight / weight.sum(axis, keepdims=True)
        mean = (w * q).sum(axis)
        sd = np.sqrt((w * (q - np.expand_dims(mean, axis)) ** 2).sum(axis))
        lim = 1.5 if k == 0 else 2.4
        a.fill_between(s, np.clip(mean - sd, 0, 1), np.clip(mean + sd, 0, 1), color=bfs.TEAL if k == 0 else ROSE, alpha=0.25, lw=0)
        a.plot(s, mean, color=bfs.TEAL if k == 0 else ROSE, lw=2.2)
        a.set(xlim=(-lim, lim), ylim=(-0.03, 1.03), yticks=[0, 1] if k == 0 else [], xticks=[])
        frame(a, "$x$" if k == 0 else "$y$", "", title)
        if k == 0:
            a.set_ylabel("$q$", labelpad=-4)
        print(title, "largest spread of q", sd[np.abs(s) < lim].max())
    save(fig, "md_committor")


def landscape(ax, fill=True):
    """Contours of U seen from above, one line every 2 kT, with A and B marked."""
    x, y = np.linspace(-1.75, 1.75, 281), np.linspace(-2.9, 2.9, 281)
    u = m.potential(x[:, None], y) - m.potential(-1, -m.A)
    levels = np.arange(0, 12.1, 2)
    if fill:
        ax.contourf(x, y, u.T, levels=levels, cmap=LinearSegmentedColormap.from_list("u", ["#C9B8FA", "#F8F5FF"]), extend="min")
    ax.contour(x, y, u.T, levels=levels[1:], colors=[bfs.PURPLE], linewidths=0.7, alpha=0.6)
    ax.set(xlim=(-1.65, 1.65), ylim=(-2.9, 2.9), xticks=[], yticks=[])
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("$x$", labelpad=2)
    ax.set_ylabel("$y$", labelpad=1, rotation=0)


def steer(_):
    """Fast and slow pulls seen from above, and the work each pull has cost so far."""
    n, steps = 40, 40
    runs = []
    for time, seed in ((0.5, 5), (8.0, 5)):
        pos, work = plane.pull(n, time, int(round(time / m.DT / steps)), seed)
        w = np.exp(-(work[:, -1] - work[:, -1].min()))
        print(f"pull of {time}: mean work {work[:, -1].mean():.1f}, estimate {plane.jarzynski(work[:, -1]):.2f},"
              f" exact {plane.spring_exact():.2f}, largest share of the weight {w.max() / w.sum():.2f}")
        runs.append((pos, work, w / w.sum()))
    rng = np.random.default_rng(1)
    lift = rng.uniform(-0.32, 0.32, n)
    frames = []

    def draw(i, weigh):
        fig = figure(7.2, 3.3)
        c = -1 + 2 * i / steps
        for k, ((pos, _, _), name) in enumerate(zip(runs, ("fast pull", "slow pull"))):
            ax = fig.add_axes([0.035 + 0.285 * k, 0.11, 0.245, 0.75])
            landscape(ax)
            ax.plot([-1, 1], [-m.A, m.A], color=bfs.AMBER, lw=1.1, ls=(0, (3, 2)))
            for q in pos[:, i]:
                ax.plot([q[0], c], [q[1], m.A * c], color=bfs.AMBER, lw=0.5, alpha=0.5)
            ax.plot(*pos[:, i].T, "o", color=ROSE, ms=4, alpha=0.75, mew=0)
            ax.plot(c, m.A * c, "o", mfc="white", mec=bfs.AMBER, mew=2, ms=8)
            ax.text(-1.0, -2.55, "A", ha="center", fontsize=13)
            ax.text(1.0, -2.55, "B", ha="center", fontsize=13)
            ax.set_title(name, pad=4)
        ax = fig.add_axes([0.64, 0.19, 0.335, 0.67])
        for k, (_, work, w) in enumerate(runs):
            size = 14 + 900 * w if weigh else 14
            ax.scatter(work[:, i], 1 - k + lift, s=size, color=bfs.TEAL if weigh else ROSE, alpha=0.6, lw=0, clip_on=False)
            ax.text(24.5, 1.40 - k, ("fast", "slow")[k], ha="right", va="center")
        ax.axvline(plane.spring_exact(), color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)))
        ax.text(plane.spring_exact() + 0.4, -0.52, "exact", va="bottom", fontsize=10.5)
        ax.set(xlim=(-2, 25), ylim=(-0.62, 1.6), yticks=[], xticks=[0, 10, 20])
        frame(ax, r"work $W$ ($k_BT$)", "", r"size: weight $e^{-\beta W}$" if weigh else "work of each pull so far", bfs.TEAL if weigh else None)
        ax.spines["left"].set_visible(False)
        frames.append(canvas(fig))
        plt.close(fig)

    for i in range(steps + 1):
        draw(i, False)
    draw(steps, True)
    animate("md_steer", frames, [800] + [90] * (steps - 1) + [1300, 3200], len(frames) - 1)


def pull_error(folder):
    """Estimated free energy difference between the spring positions, against the duration of a pull."""
    d = np.load(folder / "plane_score.npz")
    v = {str(k): r for k, r in zip(d["kinds"], d["values"])}
    fig = plt.figure(figsize=(WIDTH, 2.7))
    ax = fig.add_axes([0.12, 0.20, 0.86, 0.68])
    exact = plane.spring_exact()
    keys = [str(t) for t in d["times"]] + ["line"]
    place = [*range(len(keys) - 1), len(keys) - 0.4]
    rng = np.random.default_rng(0)
    for x, k in zip(place, keys):
        color = bfs.TEAL if k == "line" else bfs.AMBER
        ax.plot(x + rng.uniform(-0.16, 0.16, len(v[k])), v[k], "o", color=color, ms=2.6, alpha=0.4, mew=0)
        ax.plot([x - 0.27, x + 0.27], [v[k].mean()] * 2, color=color, lw=2.6)
    ax.axhline(exact, color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(-0.62, exact - 0.18, "exact", va="top", fontsize=11)
    ax.axvline(len(keys) - 1.2, color=bfs.SPINE, lw=1)
    ax.set(xlim=(-0.65, len(keys) + 0.1), ylim=(0.6, 7.2), yticks=[2, 4, 6], xticks=place,
           xticklabels=[f"{t:g}" for t in d["times"]] + ["11 fixed\nsprings"])
    frame(ax, "duration of one pull (time units)", r"estimate ($k_BT$)", "every estimate uses 400 time units")
    ax.xaxis.set_label_coords(0.40, -0.17)
    save(fig, "md_pull_error")


def grid(_):
    """Springs on a grid of the plane, and the pieces of the density that they measure."""
    from scipy.ndimage import gaussian_filter
    s, c, f, logw = plane.grid_umbrella(3, budget=4 * m.BUDGET, every=80)
    print("grid of springs: dF", plane.ratio(s[..., 0].ravel(), logw))
    nx, ny = len(plane.GX), len(plane.GY)
    ex, ey = np.linspace(-1.75, 1.75, 71), np.linspace(-2.9, 2.9, 81)
    mx, my = (ex[1:] + ex[:-1]) / 2, (ey[1:] + ey[:-1]) / 2
    X, Y = np.meshgrid(mx, my, indexing="ij")
    rng = np.random.default_rng(4)
    top, owner, best = [], None, []
    for k, (a, b) in enumerate(c):
        h = gaussian_filter(np.histogram2d(*s[k].T, (ex, ey))[0], 0.7)
        # log p, up to the constant of this window: undo the spring.
        v = plane.GRID_SPRING / 2 * ((X - a) ** 2 + (Y - b) ** 2)
        top.append(np.where(h > 0.6, np.log(np.maximum(h, 1e-9)) + v, np.nan))
        best.append(h)
    top, best = np.array(top), np.array(best)
    owner = best.argmax(0)
    seen = best.max(0) > 0.6
    seen &= m.potential(X, Y) - m.potential(-1, -m.A) < 12
    true = np.take_along_axis(top - f[:, None, None], owner[None], 0)[0]
    level = np.nanmax(np.where(seen, true, np.nan))
    raw = np.take_along_axis(top, owner[None], 0)[0]
    typical = np.array([np.nanmean(np.where(seen & (owner == k), raw, np.nan)) if (seen & (owner == k)).any() else 0 for k in range(len(c))])
    start = rng.uniform(-9.5, -1.0, len(c))
    begin = raw - typical[owner] + start[owner]
    end = true - level
    shades = LinearSegmentedColormap.from_list("p", ["#FFFFFF", "#E9E1FD", "#A88AF3", "#5B3A8C", "#2B1650"])
    frames = []

    def draw(column, u, spring):
        fig = figure(7.2, 3.5)
        ax = fig.add_axes([0.03, 0.10, 0.40, 0.77])
        landscape(ax)
        ax.plot(*c.T, "+", color=bfs.AMBER, ms=4, mew=0.8, alpha=0.8)
        for k in range(column * ny):
            ax.plot(*s[k, ::12].T, ".", color=ROSE, ms=2.4, alpha=0.6, mew=0)
        if spring:
            for k in range((column - 1) * ny, column * ny):
                ax.add_patch(plt.Circle(c[k], 0.14, fc="none", ec=bfs.AMBER, lw=1.4))
        ax.set_title("one spring at every cross", pad=4)
        ax = fig.add_axes([0.50, 0.10, 0.40, 0.77])
        z = (1 - u) * begin + u * end
        ax.pcolormesh(ex, ey, np.where(seen & (owner < column * ny), z, np.nan).T, cmap=shades, vmin=-10, vmax=0, rasterized=True)
        if u == 1:
            landscape(ax, fill=False)
        ax.set(xlim=(-1.65, 1.65), ylim=(-2.9, 2.9), xticks=[], yticks=[])
        for side in ax.spines.values():
            side.set_visible(False)
        ax.set_xlabel("$x$", labelpad=2)
        ax.set_title("pieces of $p$, scales unknown" if u == 0 else "rescaled until neighbors agree", pad=4)
        bar = fig.add_axes([0.925, 0.24, 0.018, 0.47])
        bar.imshow(np.linspace(1, 0, 100)[:, None], cmap=shades, aspect="auto")
        bar.set(xticks=[], yticks=[])
        bar.set_title("large", fontsize=9.5, pad=3, color=bfs.MUTED)
        bar.set_xlabel("small", fontsize=9.5, labelpad=3, color=bfs.MUTED)
        for side in bar.spines.values():
            side.set_visible(False)
        frames.append(canvas(fig))
        plt.close(fig)

    for k in range(nx):
        draw(k + 1, 0, True)
    draw(nx, 0, False)
    for u in np.linspace(0, 1, 16)[1:]:
        draw(nx, u * u * (3 - 2 * u), False)
    animate("md_grid", frames, [330] * nx + [1100] + [90] * 14 + [3000], len(frames) - 1)


def round_hills(folder):
    """Metadynamics with round hills in the plane: the surface in 3D, and the hills from above."""
    d = np.load(folder / "round.npz")
    x, y = np.linspace(-1.75, 1.75, 141), np.linspace(-2.9, 2.9, 161)
    sand = LinearSegmentedColormap.from_list("v", [(0.94, 0.64, 0.17, 0), (0.94, 0.64, 0.17, 0.95)])
    bias, done, frames = np.zeros((len(x), len(y))), 0, []
    for i, n in enumerate(d["hills"]):
        for (a, b), h in zip(d["spots"][done:n], d["high"][done:n]):
            bias += h * np.exp(-((x[:, None] - a) ** 2 + (y - b) ** 2) / (2 * float(d["width"]) ** 2))
        done = n
        fig = figure()
        ax = picture(fig, [0.0, 0.06, 0.58, 0.86], folder / f"round_{i:03d}.png")
        ax.set_title(f"{n} hills", color=bfs.AMBER, y=0.97)
        ax = fig.add_axes([0.64, 0.12, 0.335, 0.75])
        landscape(ax)
        ax.imshow(bias.T, extent=(x[0], x[-1], y[0], y[-1]), origin="lower", aspect="auto", cmap=sand, vmin=0, vmax=10, zorder=3)
        ax.plot(*d["spots"][:n].T, ".", color="#7A4A05", ms=1.8, alpha=0.55, mew=0, zorder=4)
        ax.plot(*d["pos"][i], "o", color=ROSE, ms=7, zorder=5)
        ax.text(-1.0, -2.75, "A", ha="center", fontsize=13)
        ax.text(1.0, -2.75, "B", ha="center", fontsize=13)
        ax.set_title("the hills from above", pad=4)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("md_round", frames, [1000] + [110] * (len(frames) - 2) + [2600], len(frames) - 1)


def molecule(fig, box, path):
    ax = picture(fig, box, path)
    ax.set(xlim=(60, 520), ylim=(470, 60))
    return ax


def straight(folder):
    """Alanine dipeptide from shape A to shape B, with every atom moving in a straight line."""
    e = np.load(folder / "ala_routes.npz")["energy"].reshape(2, -1)[0]
    n = len(e)
    t = np.linspace(0, 1, n)
    frames = []
    for i in range(n):
        fig = figure(7.2, 2.6)
        for k, (f, name) in enumerate(((0, "shape A"), (i, "straight line"), (n - 1, "shape B"))):
            ax = molecule(fig, [0.0 + 0.232 * k, 0.03, 0.228, 0.80], folder / f"straight_{f:03d}.png")
            ax.set_title(name, color=ROSE if k == 1 else bfs.TEXT, y=1.0)
        ax = fig.add_axes([0.775, 0.20, 0.205, 0.61])
        ax.plot(t[:i + 1], e[:i + 1], color=ROSE, lw=2.2, clip_on=False)
        ax.plot(t[i], e[i], "o", color=ROSE, ms=6, clip_on=False, zorder=5)
        ax.set(xlim=(0, 1), ylim=(0, 2500), xticks=[0, 1], xticklabels=["A", "B"], yticks=[0, 1000, 2000])
        frame(ax, "", "", "energy ($k_BT$)")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("md_straight", frames, [1000] + [80] * (n // 2 - 1) + [1500] + [80] * (n - n // 2 - 2) + [2400], n // 2)


def angles(folder):
    """The same change of shape by turning two bonds, as a dot in the plane of the two angles."""
    from alanine_routes import END, START
    e = np.load(folder / "ala_routes.npz")["energy"].reshape(2, -1)
    n = e.shape[1]
    t = np.linspace(0, 1, n)
    way = np.array(START) + t[:, None] * (np.array(END) - np.array(START))
    frames = []
    for i in range(n):
        fig = figure(7.2, 2.9)
        ax = molecule(fig, [0.0, 0.02, 0.33, 0.82], folder / f"route_{n + i:03d}.png")
        ax.set_title("turning two bonds", color=bfs.PURPLE, y=1.0)
        ax = fig.add_axes([0.42, 0.20, 0.235, 0.61])
        ax.plot(*way.T, color=bfs.SPINE, lw=1.2, ls=(0, (3, 2)))
        ax.plot(*way[:i + 1].T, color=bfs.PURPLE, lw=2.2)
        ax.plot(*way[i], "o", color=bfs.PURPLE, ms=7, zorder=5)
        ax.text(START[0], START[1] - 16, "A", ha="center", va="top", fontsize=13)
        ax.text(END[0] + 14, END[1] + 14, "B", ha="center", va="bottom", fontsize=13)
        ax.set(xlim=(-180, 180), ylim=(-180, 180), xticks=[-90, 0, 90], yticks=[-90, 0, 90])
        frame(ax, r"angle $\phi$ (degrees)", r"angle $\psi$", "two numbers")
        ax.xaxis.label.set_color(bfs.TEAL)
        ax.yaxis.label.set_color(bfs.AMBER)
        ax.yaxis.labelpad = -4
        ax = fig.add_axes([0.755, 0.20, 0.225, 0.61])
        ax.plot(t, e[0], color=ROSE, lw=1.6, alpha=0.45, clip_on=False)
        ax.text(0.5, 1250, "straight\nline", color=ROSE, ha="center", va="center", fontsize=10.5)
        ax.plot(t[:i + 1], e[1, :i + 1], color=bfs.PURPLE, lw=2.4, clip_on=False, zorder=4)
        ax.plot(t[i], e[1, i], "o", color=bfs.PURPLE, ms=6, clip_on=False, zorder=5)
        ax.set(xlim=(0, 1), ylim=(0, 2500), xticks=[0, 1], xticklabels=["A", "B"], yticks=[0, 1000, 2000])
        frame(ax, "", "", "energy ($k_BT$)")
        frames.append(canvas(fig))
        plt.close(fig)
    animate("md_angles", frames, [1000] + [80] * (n - 2) + [2400], n - 1)


def pull_profile(_):
    """The profile along x recovered from slow pulls of a spring on x."""
    keep = m.PULL_T
    m.PULL_T = 40.0
    m.pull.recompile()
    pos, work = m.pull(400, 80, 7)
    m.PULL_T = keep
    prof = m.hummer_szabo(pos, work)
    est = -np.log(np.where(prof > 0, prof, np.nan))
    est -= np.nanmean((est - F0)[np.abs(m.S) < 1])
    print("profile from pulls: largest error for |x| < 1.2", np.nanmax(np.abs(est - F0)[np.abs(m.S) < 1.2]))
    fig = plt.figure(figsize=(WIDTH, 2.6))
    ax = fig.add_axes([0.20, 0.20, 0.60, 0.68])
    ax.plot(m.S, F0, color=bfs.PURPLE, lw=2.2)
    ax.plot(m.S[::6], est[::6], "o", color=bfs.TEAL, ms=4)
    ax.set(xlim=(-1.35, 1.35), ylim=(-0.5, 11.5), yticks=[], xticks=[-1, 1], xticklabels=["A", "B"])
    ax.text(0, 9.9, "dots: from 400 slow pulls", color=bfs.TEAL, ha="center", fontsize=11)
    frame(ax, "position $x$", "", "profile $F(x)$")
    ax.spines["left"].set_visible(False)
    save(fig, "md_pull_profile")


def score(folder):
    """Same question and same simulated time for every method, 100 repeats each."""
    d, p = np.load(folder / "score.npz"), np.load(folder / "plane_score.npz")
    one = dict(zip(m.KINDS, d["values"]))
    two = {str(k): v for k, v in zip(p["kinds"], p["values"])}
    groups = [("no bias", [("wait", one["plain"])]),
              ("bias on $(x, y)$", [("grid of springs", two["grid"]), ("round hills", two["hills"])]),
              ("bias on $x$", [("one fixed push", one["static"]), ("pulls", one["pull"]), ("umbrella", one["umbrella"]), ("metadynamics", one["meta"])]),
              ("bias on $y$", [("metadynamics", one["wrong"])])]
    fig = plt.figure(figsize=(WIDTH, 4.0))
    ax = fig.add_axes([0.40, 0.125, 0.47, 0.76])
    rng = np.random.default_rng(0)
    lo, hi, y, ticks, labels = -5, 9, 0.0, [], []
    for title, rows in groups:
        ax.text(-0.84, y - (len(rows) - 1) / 2, title, transform=ax.get_yaxis_transform(), va="center", color=bfs.MUTED)
        for name, v in rows:
            seen = np.isfinite(v)
            color = ROSE if len(rows) == 1 else bfs.TEAL
            inside = seen & (v > lo) & (v < hi)
            ax.plot(v[inside], y + rng.uniform(-0.24, 0.24, inside.sum()), "o", color=color, ms=3, alpha=0.55, mew=0)
            ax.text(1.04, y, f"{100 - seen.sum()}", transform=ax.get_yaxis_transform(), va="center", color=color)
            print(title, name, "no estimate", (~seen).sum(), "outside the plot", (seen & ~inside).sum(), "sd", v[seen].std().round(2))
            ticks.append(y)
            labels.append(name)
            y -= 1
        if title != groups[-1][0]:
            ax.plot([-0.84, 1.12], [y + 0.3] * 2, transform=ax.get_yaxis_transform(), color=bfs.GRID, lw=0.8, clip_on=False)
        y -= 0.4
    ax.text(1.04, 0.6, "runs with\nno estimate", transform=ax.get_yaxis_transform(), va="bottom", ha="center", fontsize=9.5, color=bfs.MUTED)
    ax.axvline(m.EXACT, color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(m.EXACT, 0.6, "exact", ha="center", va="bottom", fontsize=11)
    ax.set(xlim=(lo, hi), ylim=(ticks[-1] - 0.5, 0.55), yticks=ticks, yticklabels=labels, xticks=[-4, 0, 4, 8])
    frame(ax, r"estimated $\Delta F$ ($k_BT$)")
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    save(fig, "md_score")


ALL = dict(stuck=stuck, reweight=reweight, umbrella=umbrella, fill=fill, wrong=wrong, alanine=alanine, committor=committor,
           steer=steer, pull_error=pull_error, grid=grid, round=round_hills, straight=straight, angles=angles, pull_profile=pull_profile, score=score)

if __name__ == "__main__":
    data, names = Path(sys.argv[1]), sys.argv[2:] or list(ALL)
    with ProcessPoolExecutor(3) as pool:
        for job in [pool.submit(ALL[n], data) for n in names]:
            job.result()
