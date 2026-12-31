"""Figures on barostats and grand canonical Monte Carlo in the ensembles post.

    python scripts/generate_ensemble_sampler_figures.py [name ...]

All systems are two-dimensional with m = k_B T = 1. Purple: atoms and samples; amber: push of the atoms;
teal: the surroundings and accepted moves; rose: the wrong barostat and rejected moves.
"""

from math import lgamma
import sys

import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np

import blog_figure_style as bfs
from generate_ensemble_concept_figures import HEAT, HOT, frame_axes
from generate_fokker_planck_figures import WIDTH, animate, arrow, bare, canvas, save

INK_AMBER = "#B06F00"
N, P, W, DT, GAMMA, TAU = 64, 1.0, 0.25, 0.02, 0.5, 5.0     # atoms, pressure, piston mass, step, friction, Berendsen time


# ---------------------------------------------------------------- barostats

def exact_volume(v):
    """p(V) = (beta P)^(N+1) V^N exp(-beta P V) / N! for an ideal gas."""
    return np.exp(N * np.log(v) - v * P + (N + 1) * np.log(P) - lgamma(N + 1))


def piston(start, steps, rng, positions=None, every=1):
    """Andersen's piston with Langevin thermostats, for an ideal gas; one row for each replica."""
    V = np.full(start.shape, start, float)
    pi = rng.standard_normal((*V.shape, N, 2)) * np.sqrt(V)[..., None, None]        # scaled momenta, m L^2 ds/dt
    pV = np.zeros_like(V)
    keep, slow = np.exp(-GAMMA * DT), np.exp(-0.12 * DT)
    out = []
    for k in range(steps):
        inner = (pi**2).sum((-1, -2)) / (2 * V) / V                                  # P_int = K / V in two dimensions
        if k % every == 0:
            out.append((V.copy(), inner, None if positions is None else positions % 1, pi / np.sqrt(V)[..., None, None] if positions is not None else None))
        pV += 0.5 * DT * (inner - P)
        for half in range(2):
            V = V + 0.5 * DT * pV / W
            if positions is not None:
                positions = positions + 0.5 * DT * pi / V[..., None, None]
            if half == 0:
                pi = keep * pi + np.sqrt((1 - keep**2) * V)[..., None, None] * rng.standard_normal(pi.shape)
                pV = slow * pV + np.sqrt((1 - slow**2) * W) * rng.standard_normal(V.shape)
        pV += 0.5 * DT * ((pi**2).sum((-1, -2)) / (2 * V) / V - P)
    return out


def berendsen(start, steps, rng, every=1):
    """The volume relaxes toward the point where the two pressures agree."""
    V = np.full(start.shape, start, float)
    v = rng.standard_normal((*V.shape, N, 2))
    keep, out = np.exp(-GAMMA * DT), []
    for k in range(steps):
        inner = 0.5 * (v**2).sum((-1, -2)) / V
        if k % every == 0:
            out.append((V.copy(), inner))
        V = V + DT * V * (inner - P) / (P * TAU)
        v = keep * v + np.sqrt(1 - keep**2) * rng.standard_normal(v.shape)
    return out


def barostat():
    """The box follows the difference between the push of the atoms and the outside pressure."""
    rng = np.random.default_rng(4)
    run = piston(np.array([32.0]), 74 * 25, rng, positions=rng.uniform(0, 1, (1, N, 2)), every=25)
    V = np.array([r[0][0] for r in run])
    inner = np.array([r[1][0] for r in run])
    print("barostat: V start", V[0], "range", V.min().round(1), V.max().round(1), "late mean", V[35:].mean().round(1), "P_int start", inner[0].round(2),
          "late spread", inner[35:].std().round(2))
    frames, c = [], 5.6
    for f, (box, p, s, vel) in enumerate(run):
        L = np.sqrt(box[0])
        fig = plt.figure(figsize=(7.2, 3.75), dpi=190, facecolor="white")
        fig.text(0.5, 0.935, r"$W\,\dfrac{d^2V}{dt^2}\;=\;$", ha="right", va="center", fontsize=14.5)
        fig.text(0.51, 0.935, r"$P_{\text{int}}$", ha="left", va="center", fontsize=14.5, color=INK_AMBER)
        fig.text(0.572, 0.935, r"$-$", ha="center", va="center", fontsize=14.5)
        fig.text(0.592, 0.935, r"$P$", ha="left", va="center", fontsize=14.5, color=bfs.TEAL)
        ax = frame_axes(fig, [0.0, 0.0, 0.45, 0.86], (0, 2 * c), (0, 2 * c), equal=True)
        ax.add_patch(Rectangle((c - L / 2, c - L / 2), L, L, fc=bfs.PURPLE_SOFT, ec=bfs.PURPLE_STRONG, lw=2))
        kin = 0.5 * (vel[0] ** 2).sum(1)
        ax.scatter(*(c - L / 2 + 0.12 + (L - 0.24) * s[0]).T, s=26, c=HEAT(np.clip(kin / 3, 0, 1)), lw=0, zorder=3)
        for d in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            d, side = np.array(d), np.array((d[1], d[0]))
            edge = c + d * L / 2
            for shift, color, a, b in ((0.55, bfs.TEAL, edge + d * (0.12 + 0.95 * P), edge + d * 0.12),
                                       (-0.55, HOT, edge + d * 0.12, edge + d * (0.12 + 0.95 * p[0]))):
                ax.annotate("", b + side * shift, a + side * shift, zorder=6,
                            arrowprops=dict(arrowstyle="-|>,head_width=0.28,head_length=0.42", color=color, lw=2.8, shrinkA=0, shrinkB=0))
        t = np.arange(f + 1)
        for y0, series, color, ref, lim, title in ((0.51, inner, HOT, P, (0, 2.3), r"push of the atoms $P_{\text{int}}$"),
                                                   (0.10, V, bfs.TEAL, None, (0, 98), r"volume $V$")):
            ax = fig.add_axes([0.52, y0, 0.43, 0.27])
            if ref:
                ax.axhline(ref, color=bfs.TEAL, lw=1.6, ls=(0, (4, 3)))
                ax.text(len(run) + 1.2, ref, r"$P$", ha="left", va="center", color=bfs.TEAL, fontsize=13)
            ax.plot(t, series[: f + 1], color=color, lw=2.2)
            ax.plot(f, series[f], "o", color=color, ms=6, clip_on=False)
            ax.set(xlim=(0, len(run) - 1), ylim=lim, xticks=[], yticks=[])
            ax.set_title(title, fontsize=12.5, color=INK_AMBER if color == HOT else color, pad=4)
            bfs.clean_axes(ax)
        ax.set_xlabel("time", labelpad=3)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_barostat", frames, [1300] + [80] * (len(frames) - 2) + [2200], len(frames) - 1)


def volume_spread():
    """The two barostats have the same average volume but not the same spread."""
    rng = np.random.default_rng(0)
    start = np.full(500, float(N))
    good = np.array([r[0] for r in piston(start, 9000, rng, every=25)])
    poor = np.array([r[0] for r in berendsen(start, 9000, rng, every=25)])
    print("exact mean, std", (N + 1) / P, np.sqrt(N + 1).round(2))
    for name, r in (("piston", good), ("berendsen", poor)):
        late = r[120:]
        print(name, "mean", late.mean().round(2), "std", late.std().round(2), "+-", (late.std(0).std() / 500**0.5).round(3))
    fig = plt.figure(figsize=(7.2, 2.9), facecolor="white")
    grid = np.linspace(30, 105, 400)
    for i, (r, color, name) in enumerate(((good, bfs.PURPLE, "piston"), (poor, bfs.ROSE, "Berendsen"))):
        ax = fig.add_axes([0.035, 0.57 - 0.40 * i, 0.47, 0.36])
        ax.axhline(N, color=bfs.SPINE, lw=1, ls=(0, (4, 3)))
        ax.plot(r[120:, 3], color=color, lw=1.5)
        ax.set(xlim=(0, 239), ylim=(34, 98), xticks=[], yticks=[])
        ax.text(3, 95, name, color=color, fontsize=12.5, va="top")
        ax.set_ylabel(r"$V$", rotation=0, ha="right", va="center", labelpad=5)
        bfs.clean_axes(ax)
    ax.set_xlabel("time", labelpad=3)
    ax = fig.add_axes([0.57, 0.19, 0.41, 0.74])
    bins = np.linspace(30, 105, 51)
    ax.hist(good[120:].ravel(), bins, density=True, color=bfs.PURPLE, alpha=0.35)
    ax.hist(poor[120:].ravel(), bins, density=True, color=bfs.ROSE, alpha=0.35)
    ax.plot(grid, exact_volume(grid), color=bfs.TEXT, lw=1.8, ls=(0, (4, 3)))
    ax.text(76, 0.062, "exact:", color=bfs.TEXT, fontsize=13)
    ax.text(76, 0.049, r"$V^N e^{-\beta PV}$", color=bfs.TEXT, fontsize=13)
    ax.set(xlim=(30, 105), xticks=[40, 64, 90], xlabel=r"volume $V$")
    bare(ax)
    save(fig, "ens_volume_spread")


# ---------------------------------------------------------------- grand canonical Monte Carlo

def moves():
    """The three moves, with the acceptance rule below each."""
    pts = np.array([[0.20, 0.24], [0.72, 0.18], [0.45, 0.50], [0.17, 0.76], [0.80, 0.62]])
    fig = plt.figure(figsize=(7.2, 3.75), facecolor="white")
    cells = (("move", r"$\min\left(1,\,e^{-\beta\Delta U}\right)$", "shift one atom"),
             ("insert", r"$\min\left(1,\,\dfrac{V}{\Lambda^3(N+1)}\,e^{\beta(\mu-\Delta U)}\right)$", "add one at a random position"),
             ("delete", r"$\min\left(1,\,\dfrac{\Lambda^3N}{V}\,e^{-\beta(\mu+\Delta U)}\right)$", "remove a random one"))
    for i, (name, rule, note) in enumerate(cells):
        x0 = 0.01 + 0.333 * i
        fig.text(x0 + 0.157, 0.965, name, ha="center", va="center", fontsize=14.5)
        ax = frame_axes(fig, [x0 + 0.02, 0.315, 0.275, 0.61], (-0.03, 1.03), (-0.03, 1.19), equal=True)
        ax.add_patch(Rectangle((0, 0), 1, 1, fc=bfs.PURPLE_SOFT, ec=bfs.PURPLE_STRONG, lw=2))
        for k, q in enumerate(pts):
            if (name == "move" and k == 2) or (name == "delete" and k == 2):
                ax.add_patch(Circle(q, 0.085, fc="white", ec=bfs.NEUTRAL, lw=1.6, ls=(0, (3, 2)), zorder=3))
            else:
                ax.add_patch(Circle(q, 0.085, fc=bfs.PURPLE, ec="white", lw=0.8, zorder=3))
        if name == "move":
            ax.add_patch(Circle((0.60, 0.83), 0.085, fc=bfs.TEAL, ec="white", lw=0.8, zorder=4))
            arrow(ax, (0.487, 0.592), (0.562, 0.748), bfs.TEXT, lw=1.6)
        elif name == "insert":
            ax.add_patch(Circle((0.52, 0.83), 0.085, fc=bfs.TEAL, ec="white", lw=0.8, zorder=4))
            arrow(ax, (0.52, 1.14), (0.52, 0.93), bfs.TEXT, lw=1.6)
        else:
            arrow(ax, (0.45, 0.60), (0.45, 1.14), bfs.TEXT, lw=1.6)
        for child in ax.texts:
            child.set_clip_on(False)
        fig.text(x0 + 0.157, 0.26, note, ha="center", va="center", fontsize=12, color=bfs.MUTED)
        fig.text(x0 + 0.157, 0.11, rule, ha="center", va="center", fontsize=12.5)
    save(fig, "ens_gcmc_moves")


def balance(target=40):
    """Ideal gas: insertions and deletions balance at one N, and N follows the Poisson law."""
    rng = np.random.default_rng(2)
    n, seen = np.zeros(4000, int), []
    for k in range(2600):                                  # many independent chains, one attempt each per step
        insert, u = rng.random(n.size) < 0.5, rng.random(n.size)
        n = n + np.where(insert, u < target / (n + 1), 0) - np.where(~insert, u < n / target, 0)
        if k >= 1200 and k % 100 == 0:
            seen.append(n.copy())
    seen = np.array(seen)
    print("GCMC ideal gas: mean", seen.mean().round(3), "var", seen.var().round(3), "exact", target)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained")
    x = np.arange(0, 81)
    ax = axes[0]
    ax.plot(x, np.minimum(1, target / (x + 1)), color=bfs.TEAL, lw=2.6)
    ax.plot(x, np.minimum(1, x / target), color=bfs.ROSE, lw=2.6)
    ax.plot([target] * 2, [0, 1], color=bfs.SPINE, lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(20, 1.05, "insert", color=bfs.TEAL, ha="center", fontsize=13)
    ax.text(62, 1.05, "delete", color=bfs.ROSE, ha="center", fontsize=13)
    ax.set(xlim=(0, 80), ylim=(0, 1.18), xticks=[0, 40, 80], yticks=[0, 1], xlabel=r"number of atoms $N$")
    ax.set_title("probability of accepting", fontsize=12.5)
    bfs.clean_axes(ax)
    ax = axes[1]
    ax.bar(x, np.bincount(seen.ravel(), minlength=81)[:81] / seen.size, width=0.82, color=bfs.PURPLE, alpha=0.45)
    ax.plot(x, np.exp(x * np.log(target) - target - np.array([lgamma(k + 1) for k in x])), color=bfs.TEXT, lw=1.8, ls=(0, (4, 3)))
    ax.text(53, 0.045, "exact", fontsize=13)
    ax.set(xlim=(0, 80), ylim=(0, 0.076), xticks=[0, 40, 80], xlabel=r"number of atoms $N$")
    ax.set_title("share of the samples", fontsize=12.5)
    bare(ax)
    save(fig, "ens_gcmc_balance")


SIZE, POSTS, CORE = 10.0, np.array([[2.5, 2.5], [7.5, 2.5], [2.5, 7.5], [7.5, 7.5]]), 1.45


def site_energy(q, others):
    """Lennard-Jones energy of one atom at q with the other atoms and with the four posts; periodic box."""
    d = q - others
    r2 = np.maximum(((d - SIZE * np.round(d / SIZE)) ** 2).sum(1), 0.3)
    near = r2 < 6.25
    s = 1 / r2[near] ** 3
    d = q - POSTS
    gap = np.maximum(np.sqrt(((d - SIZE * np.round(d / SIZE)) ** 2).sum(1)) - CORE + 0.5, 0.55)
    w = 1 / gap**6
    return 4 * 0.5 * (s**2 - s).sum() + 4 * 1.6 * (w**2 - w).sum()


def chain(steps, seed, z=0.22, record=()):
    """Grand canonical Monte Carlo; z = exp(beta mu) / Lambda^2. Returns N after each step and the recorded moves."""
    rng = np.random.default_rng(seed)
    x, counts, log = np.empty((0, 2)), np.empty(steps, int), {}
    for k in range(steps):
        kind, n = rng.integers(3), len(x)
        before, new, old, prob, dU = x, None, None, 0.0, 0.0
        if kind == 0 and n:
            i = rng.integers(n)
            rest, old = np.delete(x, i, 0), x[i]
            new = (old + rng.normal(0, 0.9, 2)) % SIZE
            dU = site_energy(new, rest) - site_energy(old, rest)
            prob, after = np.exp(-max(dU, 0)), np.vstack([rest, new])
        elif kind == 1:
            new = rng.uniform(0, SIZE, 2)
            dU = site_energy(new, x)
            prob, after = min(1.0, z * SIZE**2 / (n + 1) * np.exp(-min(dU, 700))), np.vstack([x, new])
        elif kind == 2 and n:
            i = rng.integers(n)
            rest, old = np.delete(x, i, 0), x[i]
            dU = -site_energy(old, rest)
            prob, after = min(1.0, n / (z * SIZE**2) * np.exp(-dU)), rest
        ok = rng.random() < prob
        if ok:
            x = after
        counts[k] = len(x)
        if k in record:
            log[k] = dict(kind=("move", "insert", "delete")[kind], before=before, new=new, old=old, prob=prob, dU=dU, ok=ok, after=x)
    return counts, log


def gcmc():
    """Random insertions, deletions and shifts fill a porous material up to its equilibrium."""
    total, first = 6000, 12
    later = np.unique((first + (total - first) * np.linspace(0, 1, 56) ** 2.4).astype(int))[1:] - 1
    seed = 24                                              # its first 12 proposals show every kind of move, accepted and rejected
    counts, log = chain(total, seed, record=set(range(first)) | set(later.tolist()))
    long = [chain(20000, s)[0][3000:].mean() for s in range(11, 17)]
    mean = np.mean(long)
    print("GCMC pore: long-run averages", np.round(long, 2), "mean", mean.round(2), "+-", (np.std(long, ddof=1) / len(long) ** 0.5).round(2), "first moves", [(v["kind"], round(float(v["prob"]), 2), bool(v["ok"])) for k, v in log.items() if k < first])
    keys = list(range(first)) + later.tolist()
    frames, times = [], []
    for f, k in enumerate(keys):
        m, slow = log[k], k < first
        fig = plt.figure(figsize=(7.2, 3.75), dpi=190, facecolor="white")
        ax = frame_axes(fig, [0.0, 0.02, 0.50, 0.96], (-0.15, SIZE + 0.15), (-0.15, SIZE + 0.15), equal=True)
        frame = Rectangle((0, 0), SIZE, SIZE, fc=bfs.PURPLE_SOFT, ec=bfs.PURPLE_STRONG, lw=2)
        ax.add_patch(frame)

        def disc(q, r, **kw):
            for a in (-SIZE, 0, SIZE):
                for b in (-SIZE, 0, SIZE):
                    c = Circle(np.array(q) + (a, b), r, **kw)
                    ax.add_patch(c)
                    c.set_clip_path(frame)
        for q in POSTS:
            disc(q, CORE, fc="#D9D0E6", ec=bfs.NEUTRAL, lw=1)
        shown = m["before"] if slow else m["after"]
        for q in shown:
            touched = slow and m["old"] is not None and np.allclose(q, m["old"])
            disc(q, 0.46, fc="white" if touched else bfs.PURPLE, ec=bfs.NEUTRAL if touched else "white", lw=1.3 if touched else 0.8,
                 ls=(0, (3, 2)) if touched else "-", zorder=3)
        color = bfs.TEAL if m["ok"] else bfs.ROSE
        if slow:
            if m["new"] is not None:
                disc(m["new"], 0.46, fc=color, ec="white", lw=0.8, alpha=0.9, zorder=5)
            if m["kind"] == "delete" and m["old"] is not None:
                disc(m["old"], 0.62, fc="none", ec=color, lw=2.4, zorder=5)
            idle = m["kind"] != "insert" and m["old"] is None
            fig.text(0.54, 0.90, "nothing to " + m["kind"] if idle else m["kind"], fontsize=15, va="center")
            if not idle:
                energy = r"\Delta U > 100" if m["dU"] > 100 else rf"\Delta U = {m['dU']:.1f}"
                fig.text(0.70, 0.90, rf"${energy}\,k_BT$", fontsize=13, va="center", color=bfs.MUTED)
                fig.text(0.54, 0.80, rf"probability ${m['prob']:.2f}$:", fontsize=13, va="center", color=bfs.MUTED)
                fig.text(0.79, 0.80, "accepted" if m["ok"] else "rejected", fontsize=14, va="center", color=color)
        else:
            fig.text(0.54, 0.90, "time lapse", fontsize=15, va="center")
            fig.text(0.54, 0.80, f"after {k + 1:,} proposals".replace(",", "{,}"), fontsize=13, va="center", color=bfs.MUTED)
        ax = fig.add_axes([0.56, 0.135, 0.42, 0.50])
        ax.axhline(mean, color=bfs.TEXT, lw=1.3, ls=(0, (4, 3)))
        ax.text(total, 34.5, "dashed: long-run average", ha="right", va="top", fontsize=12)
        ax.plot(np.arange(1, k + 2), counts[: k + 1], color=bfs.TEAL, lw=1.3)
        ax.plot(k + 1, counts[k], "o", ms=6, color=bfs.TEAL, clip_on=False, zorder=5)
        ax.set(xlim=(0, total), ylim=(0, 35), xticks=[0, total], yticks=[0, 10, 20])
        ax.set_xticklabels(["$0$", f"${total}$"])
        ax.set_xlabel("proposals", labelpad=-8)
        ax.set_title("number of atoms $N$", fontsize=12.5, color=bfs.TEAL)
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
        times.append(1150 if slow else 110)
    times[-1] = 2600
    animate("ens_gcmc", frames, times, len(frames) - 1)


FIGURES = dict(barostat=barostat, volume_spread=volume_spread, moves=moves, balance=balance, gcmc=gcmc)

if __name__ == "__main__":
    for key in sys.argv[1:] or FIGURES:
        FIGURES[key]()
