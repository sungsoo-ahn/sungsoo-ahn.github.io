"""Two-dimensional figures of the adsorption post: methane in one plane through MOF-5, and a toy with two spots.

    python scripts/adsorption_plane.py DATA_DIR run
    blender -b --factory-startup -P scripts/render_adsorption.py -- DATA_DIR plane      # only for `plane`
    python scripts/generate_adsorption_plane_figures.py DATA_DIR [name ...]             # needs numba

Colors, the same in every figure and annotated equation of the post: amber is methane and the gas-gas term,
indigo is the framework, green is the reservoir, gray is the entropy and the case without interaction, purple is
Monte Carlo, teal is classical DFT, and rose marks overlaps and rejected proposals.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
from PIL import Image
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

import adsorption_mof5 as mof
import adsorption_plane as plane
import blog_figure_style as bfs
from generate_fokker_planck_figures import OUT, WIDTH, animate, canvas, ease, feathered, save

A, H = plane.A, plane.H
ROSE, INDIGO, GAS, GREEN = "#D23F63", "#4653C4", "#F0A32B", "#2F7D55"
GASINK = "#9A5F10"
SOLID = "#E9E6F1"                       # where a molecule does not fit
ramp = lambda *c: LinearSegmentedColormap.from_list("ramp", c)
PURPLES = ramp("#FFFFFF", "#D9CCFB", "#8E6BF0", "#4B2A9B", "#24104F")
TEALS = ramp("#FFFFFF", "#BFE6E1", "#2FA79B", "#0B5F58", "#04312D")
GRAYS = ramp("#FFFFFF", "#CFC9DA", "#857B96", "#40374F")
INDIGOS = ramp("#FFFFFF", "#C9CEF6", "#5F6ED8", "#27318F")
AMBERS = ramp("#FFFFFF", "#F9D9A2", "#E0962A", "#8A4F06")


def framework():
    """Atoms between z = 0 and a/4 (half of the cages around the plane), with bonds, sorted by height."""
    kinds, xyz = mof.framework()
    kinds = np.array([k[0] if k != "Zn" else k for k in kinds])
    near = (xyz[:, 2] < A / 4 + 0.1) | (xyz[:, 2] > A - 0.05)
    kinds, xyz = kinds[near], xyz[near]
    order = np.argsort(xyz[:, 2] % (A - 0.05))
    kinds, xyz = kinds[order], xyz[order]
    lines = []
    for i in range(len(xyz)):
        for j in range(i):
            d = (xyz[j] - xyz[i] + A / 2) % A - A / 2
            pair, r = {kinds[i], kinds[j]}, np.linalg.norm(d)
            limit = 1.2 if "H" in pair else 2.1 if pair == {"Zn", "O"} else 0 if "Zn" in pair else 1.65
            if r < limit and pair not in ({"H"}, {"O"}):
                lines += [(xyz[i, :2], xyz[i, :2] + d[:2]), (xyz[j, :2], xyz[j, :2] - d[:2])]
    return kinds, xyz, lines


KINDS, ATOMS, BONDS = framework()
LOOK = {"Zn": (0.85, "#5C63A8"), "O": (0.48, "#A9A6CF"), "C": (0.46, "#8D89AB"), "H": (0.30, "#D3D0E2")}


def crystal(ax, v=None, shade=False, atoms=0.9):
    """The plane seen from above: the space that atoms take, optionally the attraction, and the atoms around it."""
    if v is not None:
        if shade:
            field(ax, np.clip(-v, 0, 5.2), INDIGOS, 5.2)
        blocked = np.zeros((*v.shape, 4))
        blocked[...] = (*(int(SOLID[i:i + 2], 16) / 255 for i in (1, 3, 5)), 1)
        blocked[..., 3] = np.clip((v - 1) / 3, 0, 1)
        ax.imshow(blocked.transpose(1, 0, 2), origin="lower", extent=(0, A, 0, A), interpolation="bilinear", zorder=1)
    if atoms:
        ax.add_collection(LineCollection(BONDS, colors="#A3A0BE", lw=0.9, alpha=atoms, zorder=2))
        for k, r in zip(KINDS, ATOMS):
            for sx in (-A, 0, A):
                for sy in (-A, 0, A):
                    if -1 < r[0] + sx < A + 1 and -1 < r[1] + sy < A + 1:
                        ax.add_patch(plt.Circle((r[0] + sx, r[1] + sy), LOOK[k][0], facecolor=LOOK[k][1], edgecolor="white",
                                                lw=0.25, alpha=atoms, zorder=2.5))
    ax.set(xlim=(0, A), ylim=(0, A), xticks=[], yticks=[], aspect="equal")
    for s in ax.spines.values():
        s.set(visible=True, color=bfs.SPINE, lw=0.8)


def field(ax, f, cmap, top, zorder=0.5):
    return ax.imshow(f.T, origin="lower", extent=(0, A, 0, A), cmap=cmap, vmin=0, vmax=top, interpolation="bilinear", zorder=zorder)


def bead(ax, x, y, face=GAS, edge="white", lw=0.7, ls="-", alpha=0.95, zorder=4, radius=plane.SIG / 2):
    """One methane molecule, drawn at its diameter, with its periodic copies."""
    for sx in (-A, 0, A):
        for sy in (-A, 0, A):
            if -radius < x + sx < A + radius and -radius < y + sy < A + radius:
                ax.add_patch(plt.Circle((x + sx, y + sy), radius, facecolor=face, edgecolor=edge, lw=lw, ls=ls, alpha=alpha,
                                        zorder=zorder))


def render(path):
    """A render on white, without its empty border."""
    image = Image.open(path).convert("RGBA")
    white = Image.new("RGBA", image.size, "white")
    white.alpha_composite(image)
    return white.convert("RGB").crop(image.getbbox())


def gone(shot):
    return shot[np.isfinite(shot[:, 0])]


def square(fig, x, y, side):
    w, h = fig.get_size_inches()
    return fig.add_axes([x / w, y / h, side / w, side / h])


def write(fig, x, y, text, color=bfs.TEXT, size=11, **kw):
    w, h = fig.get_size_inches()
    return fig.text(x / w, y / h, text, color=color, fontsize=size, **{"ha": "center", "va": "center", **kw})


def plane_figure(folder):
    """The plane in the crystal, and one configuration in it with both parts of the energy."""
    d = np.load(folder / "plane.npz")
    height = 3.0
    fig = plt.figure(figsize=(WIDTH, height), dpi=300)
    image = render(folder / "plane_000.png")
    wide = 2.95
    ax = fig.add_axes([0.0, 0.10 / height, wide / WIDTH, wide * image.height / image.width / height])
    ax.imshow(np.asarray(image), interpolation="lanczos", aspect="auto")
    ax.axis("off")
    write(fig, 1.45, height - 0.13, "a plane through MOF-5")
    side = 2.36
    ax = square(fig, 3.06, 0.24, side)
    crystal(ax, d["v"], shade=True, atoms=0.45)
    shot = gone(d["shots"][int(d["shown"][0]), int(d["shown"][1])])
    for r in shot:
        bead(ax, *r)
    gap = np.linalg.norm(shot[:, None] - shot[None], axis=2) + 1e9 * np.eye(len(shot))
    i, j = np.unravel_index(gap.argmin(), gap.shape)
    ax.plot(*shot[[i, j]].T, color=bfs.TEXT, lw=1.3, ls=(0, (2, 1.5)), zorder=5)
    for q, name in ((i, "i"), (j, "j")):
        ax.plot(*shot[q], "o", color=bfs.TEXT, ms=3, zorder=6)
        away = shot[q] - shot[[i, j]].mean(0)
        away = shot[q] + 0.95 * away / np.linalg.norm(away)
        ax.text(*away, rf"$\mathbf{{r}}_{name}$", ha="center", va="center", fontsize=11.5, zorder=7, color=bfs.TEXT)
    write(fig, 3.06 + side / 2, height - 0.13, rf"the same plane from above, $n={len(shot)}$")
    print("plane: closest pair", gap.min(), "energy v at its molecules", [plane.wall(*r, *plane.atoms()) for r in shot[[i, j]]])
    bar = fig.add_axes([5.50 / WIDTH, 0.62 / height, 0.09 / WIDTH, 1.5 / height])
    bar.imshow(np.linspace(0, 5.2, 100)[:, None], cmap=INDIGOS, vmin=0, vmax=5.2, aspect="auto", origin="upper", extent=(0, 1, -5.2, 0))
    bar.set(xticks=[], yticks=[0, -5])
    bar.yaxis.tick_right()
    bar.tick_params(length=2, pad=1, labelsize=10, colors=bfs.MUTED)
    write(fig, 5.60, 2.30, r"$v(\mathbf{r})$", INDIGO, 11.5)
    for q in bar.spines.values():
        q.set(color=bfs.SPINE, lw=0.6)
    canvas(fig).convert("RGB").save(OUT / "ads_plane.webp", quality=92)
    plt.close(fig)


NAMES = (("MOF-5", "zinc", 15.1), ("HKUST-1", "copper", 13.4), ("Mg-MOF-74", "magnesium", 11.5), ("UiO-66", "zirconium", 8.5))


def frameworks(folder):
    """Four crystals from their CIFs. Pore widths: the largest sphere that touches no atom (van der Waals radii)."""
    height, side = 1.92, 1.40
    fig = plt.figure(figsize=(WIDTH, height), dpi=330)
    for i, (name, metal, width) in enumerate(NAMES):
        ax = square(fig, 0.0 + 1.483 * i, 0.44, side)
        image = render(folder / f"frameworks_{i:03d}.png")
        w, h = image.size
        ax.imshow(np.asarray(image.crop((int(0.08 * w), int(0.08 * h), int(0.92 * w), int(0.92 * h)))), interpolation="lanczos")
        ax.axis("off")
        write(fig, 1.483 * i + side / 2, 0.31, name, bfs.TEXT, 11.5)
        write(fig, 1.483 * i + side / 2, 0.10, rf"{metal}, {width / 10:.2f} nm", bfs.MUTED, 10.5)
    canvas(fig).convert("RGB").save(OUT / "ads_frameworks.webp", quality=90)
    plt.close(fig)


def pressure(folder):
    """One configuration and the distribution of n at three pressures."""
    d = np.load(folder / "plane.npz")
    p = list(d["p"])
    height, side = 3.45, 1.82
    fig = plt.figure(figsize=(WIDTH, height))
    for c, bar in enumerate((2, 10, 65)):
        k, x = p.index(bar), 0.04 + 1.98 * c
        ax = square(fig, x, 1.40, side)
        crystal(ax, d["v"])
        want = round(d["n"][k])
        shot = next(gone(s) for s in d["shots"][k][40 + 7 * c:] if len(gone(s)) == want)
        for r in shot:
            bead(ax, *r)
        write(fig, x + side / 2, height - 0.12, rf"{bar} bar, $\mu={np.log(d['z'][k]):.1f}$", GREEN, 11.5)
        ax = fig.add_axes([x / WIDTH, 0.46 / height, side / WIDTH, 0.72 / height])
        n = np.arange(22)
        q = d["counts"][k][:22]
        ax.bar(n, q, 0.82, color=GAS, alpha=0.55, lw=0)
        ax.bar(want, q[want], 0.82, color=GAS, lw=0)
        ax.set(xlim=(-0.7, 20.7), ylim=(0, 0.42), xticks=[0, 10, 20], yticks=[])
        bfs.clean_axes(ax)
        ax.spines["left"].set_visible(False)
        ax.set_xlabel("$n$", labelpad=0)
        ax.text(20.5, 0.36, rf"average ${d['n'][k]:.1f}$", ha="right", va="center", fontsize=11, color=GASINK)
        print("pressure", bar, "N", d["n"][k], "mu", np.log(d["z"][k]))
    save(fig, "ads_pressure")


def alone(folder):
    """The density without interaction against Monte Carlo, at a low and a high pressure."""
    d = np.load(folder / "plane.npz")
    height, side = 2.06, 1.38
    fig = plt.figure(figsize=(WIDTH, height))
    boltz = np.exp(-d["v"])
    for c, bar in enumerate((1, 65)):
        k, x = list(d["p"]).index(bar), 0.03 + 2.98 * c
        rho = d["rho_mc"][k]
        top = 0.75 * rho.max()
        write(fig, x + side + 0.03, height - 0.12, f"{bar} bar", GREEN, 11.5)
        for i, (f, cmap, name, ink) in enumerate(((d["z"][k] * boltz, GRAYS, r"$e^{\mu-v}$", bfs.MUTED),
                                                  (rho, PURPLES, "Monte Carlo", bfs.PURPLE_STRONG))):
            at = x + (side + 0.06) * i
            ax = square(fig, at, 0.42, side)
            crystal(ax, d["v"], atoms=0)
            field(ax, f, cmap, top, zorder=1.5).set_alpha(np.clip(1 - (d["v"].T - 1) / 3, 0, 1))
            n = f.sum() * H * H
            write(fig, at + side / 2, 0.29, name, ink, 11.5)
            write(fig, at + side / 2, 0.09, rf"$N={n:.1f}$", ink, 11.5)
            print("alone", bar, n)
    save(fig, "ads_alone")


KIND = ("move", "insert", "delete")


def record(folder, p=35, shown=12, seed=5):
    """Consecutive proposals of the chain that include every outcome, and the density that later moves build up."""
    xyz, e, s = plane.atoms()
    z = plane.activity(p)
    za = z * A * A
    start = plane.chain(z, 60_000, 1000, 20, seed, xyz, e, s, np.zeros((0, 2)), 0)[4]
    rng, gas, log = np.random.default_rng(seed), [tuple(r) for r in start], []
    cost = lambda x, y, others: (plane.wall(x, y, xyz, e, s), plane.pairs(x, y, np.array(others).reshape(-1, 2), len(others), -1))
    for _ in range(6000):
        q, n, before = rng.random(), len(gas), list(gas)
        kind = 0 if q < 0.4 else 1 if q < 0.7 else 2
        old = new = None
        if kind == 1:
            new = tuple(rng.random(2) * A)
            wall, pair = cost(*new, gas)
            du, factor = wall + pair, za / (n + 1)
        elif n:
            i = rng.integers(n)
            old = gas[i]
            rest = gas[:i] + gas[i + 1:]
            wall, pair = cost(*old, rest)
            if kind == 2:
                du, factor = -(wall + pair), n / za
            else:
                new = tuple((np.array(old) + 3 * (rng.random(2) - 0.5)) % A)
                w2, p2 = cost(*new, rest)
                du, factor, wall, pair = w2 + p2 - wall - pair, 1.0, w2, p2
        chance = min(1.0, factor * np.exp(-min(du, 500)))
        yes = rng.random() < chance
        if yes:
            gas = [g for g in gas if g is not old] + ([new] if new else [])
        log.append((kind, before, old, new, du, factor, chance, yes, wall, pair))
    outcomes = {(k, y) for k in range(3) for y in (True, False)}
    for i in range(len(log) - shown):               # a real stretch of the chain, without cutting
        part = log[i:i + shown]
        crowded = any(k == 1 and not y and w < 1 and q > 5 for k, *_, y, w, q in part)
        blocked = any(k == 1 and not y and w > 50 for k, *_, y, w, q in part)
        if {(r[0], r[7]) for r in part} >= outcomes and crowded and blocked:
            return part, gas, (xyz, e, s, z)
    raise SystemExit("no stretch of the chain shows every outcome; change the seed")


def moves(folder):
    """Monte Carlo in the plane: single proposals with their numbers, then a time lapse, and the density so far."""
    d = np.load(folder / "plane.npz")
    k = list(d["p"]).index(35)
    part, gas, (xyz, e, s, z) = record(folder)
    hist, seen, frames, dur = np.zeros((plane.GRID, plane.GRID)), 0, [], []
    top = 0.75 * d["rho_mc"][k].max()

    def picture(beads, title, line, color, extra=None, final=False):
        fig = plt.figure(figsize=(7.2, 4.35), dpi=170, facecolor="white")
        write(fig, 0.12, 4.13, title, color, 14, ha="left")
        write(fig, 0.12, 3.76, line, bfs.TEXT, 15, ha="left")
        ax = square(fig, 0.12, 0.12, 3.38)
        crystal(ax, d["v"], atoms=0.55)
        for r in beads:
            bead(ax, *r)
        if extra:
            extra(ax)
        ax = square(fig, 3.70, 0.12, 3.38)
        crystal(ax, d["v"], atoms=0)
        block = 4 if seen < 2000 else 2 if seen < 30_000 else 1            # few counts need larger boxes
        cells = plane.GRID // block
        rho = hist.reshape(cells, block, cells, block).sum((1, 3)) / max(seen, 1) / (H * block)**2
        ax.imshow(np.minimum(rho, top).T, origin="lower", extent=(0, A, 0, A), cmap=PURPLES, vmin=0, vmax=top,
                  interpolation="nearest" if block > 1 else "bilinear", zorder=1.5, alpha=np.where(rho.T > 0, 1.0, 0.0))
        write(fig, 7.08, 3.78, rf"$N\approx{hist.sum() / max(seen, 1):.1f}$", bfs.PURPLE_STRONG, 14.5, ha="right")
        write(fig, 7.08, 4.13, "average so far", bfs.PURPLE, 14, ha="right")
        frames.append(canvas(fig))
        plt.close(fig)

    def add(beads):
        for x, y in beads:
            hist[int(x / H) % plane.GRID, int(y / H) % plane.GRID] += 1

    for kind, before, old, new, du, factor, chance, yes, *_ in part:
        def propose(ax, answer=False):
            ink = GASINK if yes or not answer else ROSE
            if old:
                bead(ax, *old, face="white" if kind == 2 else "none", edge=ink, lw=1.8, ls="--", alpha=1, zorder=5)
            if new:
                bead(ax, *new, face="none", edge=ink, lw=2.0, ls="-", alpha=1, zorder=6)
                if answer and not yes:
                    ax.plot(*new, "x", color=ROSE, ms=13, mew=2.5, zorder=7)
            elif answer and not yes:
                ax.plot(*old, "x", color=ROSE, ms=13, mew=2.5, zorder=7)
        rest = [b for b in before if b is not old]
        n, big = len(before), abs(du) > 99
        shown = r"\infty" if big and du > 0 else f"{du:.1f}"
        word = {0: "", 1: rf"\frac{{zV}}{{n+1}}\,", 2: r"\frac{n}{zV}\,"}[kind]
        lead = "" if kind == 0 else f"{factor:.2f}" + r"\times "
        size = factor * np.exp(-min(du, 500))
        value = "0" if big else f"{size:.2f}" if size < 10 else f"{size:.0f}"
        line = rf"${word}e^{{-\Delta U}}={lead}e^{{{'-' + shown if du >= 0 else f'{-du:.1f}'}}}={value}$"
        picture(rest, rf"{KIND[kind]}, $n={n}$", line, bfs.TEXT, propose)
        dur.append(1000)
        after = rest + ([new] if new else []) if yes else before
        seen += 1
        add(after)
        done = f"{KIND[kind]}: " + ("accepted" if yes else "rejected")
        picture(after if yes else [b for b in before], done, line, GASINK if yes else ROSE,
                None if yes else (lambda ax: propose(ax, True)))
        dur.append(750)
    start = np.array(gas).reshape(-1, 2)
    total = len(part)
    for i, target in enumerate(np.geomspace(60, 3_000_000, 30).astype(int)):
        moves_now = max(target - total, 1)
        every = 1 if target < 20_000 else 20
        counts, h, _, _, start = plane.chain(z, moves_now + every, every, every, 100 + i, xyz, e, s, start, 0)
        hist += h * every
        seen += len(counts) * every
        total = target
        picture([tuple(r) for r in start], "time lapse", f"{target:,} moves".replace(",", r"{,}"), bfs.MUTED)
        dur.append(150)
    dur[-1] = 3200
    print("moves: N from the movie", hist.sum() / seen, "long run", d["n"][k])
    animate("ads_moves", frames, dur, len(frames) - 1)


# --- two spots -------------------------------------------------------------------------------------------------

SPOT, REPEL = -1.5, 2.0                 # v - mu of one molecule in a spot, and the repulsion when both are filled


def chances(rho, both):
    return np.array([1 - 2 * rho + both, rho - both, rho - both, both])


def objective(rho, both):
    p = np.maximum(chances(rho, both), 1e-300)
    return 2 * SPOT * rho + REPEL * both + (p * np.log(p)).sum(0)


def best(rho):
    lo, hi = max(0, 2 * rho - 1) + 1e-12, rho - 1e-12
    return brentq(lambda q: np.log(q * (1 - 2 * rho + q) / (rho - q) ** 2) + REPEL, lo, hi)


def two_spots(_):
    """The search over distributions, first at a fixed density and then over the density."""
    w = np.exp(-np.array([0, SPOT, SPOT, 2 * SPOT + REPEL]))
    exact = w / w.sum()
    star, floor = exact[2] + exact[3], -np.log(w.sum())
    print("two spots: exact", np.round(exact, 3), "rho", star, "-log Xi", floor, "found", best(star), objective(star, best(star)))
    fine = np.linspace(0.02, 0.98, 150)
    curve = np.array([objective(r, best(r)) for r in fine])
    lo_y, hi_y = floor - 0.25, 0.45
    frames, dur, found = [], [], []

    def picture(rho, both, title, color=bfs.TEXT, trail=True, line=0.0):
        fig = plt.figure(figsize=(7.2, 4.0), dpi=170, facecolor="white")
        write(fig, 0.12, 3.78, title, color, 13.5, ha="left")
        ax = fig.add_axes([0.02, 0.09, 0.32, 0.68])                                # the four configurations
        p = chances(rho, both)
        for i, (q, (a, b)) in enumerate(zip(p, ((0, 0), (1, 0), (0, 1), (1, 1)))):
            y = 3 - i
            for x, full in ((0.0, a), (0.62, b)):
                ax.add_patch(plt.Circle((x, y), 0.25, facecolor=GAS if full else "white", edgecolor=GASINK if full else bfs.SPINE, lw=1.2))
            ax.barh(y, 2.6 * q, 0.42, left=1.12, color=GAS if i == 3 else "#CFC9DA", lw=0)
            ax.text(1.18 + 2.6 * q, y, f"{max(q, 0):.2f}", va="center", fontsize=12, color=bfs.TEXT)
        ax.set(xlim=(-0.35, 3.1), ylim=(-0.5, 3.5))
        ax.set_title(r"distribution $\nu$", loc="left", fontsize=12.5, pad=6)
        ax.axis("off")
        ax = fig.add_axes([0.385, 0.16, 0.27, 0.61])
        q = np.linspace(max(0, 2 * rho - 1), rho, 200)
        ax.plot(q, objective(rho, q), color=bfs.TEXT, lw=2)
        value = objective(rho, both)
        ax.plot(both, value, "o", color=GAS, mec=GASINK, ms=10, zorder=5, clip_on=False)
        ax.set(xlim=(0, 0.95), ylim=(lo_y, hi_y), xticks=[0, 0.5], yticks=[-2, -1, 0])
        bfs.clean_axes(ax)
        ax.set_xlabel("probability that both are filled", fontsize=12, labelpad=2)
        ax.set_title(r"$\mathbb{E}_\nu[E]-S[\nu]$" + rf"\ \ at $\rho={rho:.2f}$", loc="left", fontsize=12.5, pad=6)
        side = fig.add_axes([0.72, 0.16, 0.265, 0.61])
        shown = [(r, objective(r, best(r))) for r in found]
        if trail:
            side.plot(*np.array(shown).T if shown else ([], []), "o", color=bfs.TEAL, ms=7, zorder=4)
        else:
            side.plot(fine, curve, color=bfs.TEAL, lw=2.6)
            side.plot(rho, value, "o", color=bfs.TEAL, mec="white", ms=11, zorder=5)
            side.axhline(floor, color=bfs.TEXT, lw=1.2, ls=(0, (4, 3)), zorder=1)
            side.text(0.98, floor - 0.05, r"$-\log\Xi$", color=bfs.TEXT, ha="right", va="top", fontsize=12)
        side.set(xlim=(0, 1), ylim=(lo_y, hi_y), xticks=[0, 0.5, 1], yticks=[-2, -1, 0], yticklabels=[])
        bfs.clean_axes(side)
        side.set_xlabel(r"density $\rho$ of each spot", fontsize=12, labelpad=2)
        side.set_title(r"smallest value $\Omega[\rho]$", loc="left", fontsize=12.5, pad=6, color=bfs.TEAL)
        if line > 0:                                                             # carry the minimum to the right
            inv = fig.transFigure.inverted()
            a = inv.transform(ax.transData.transform((both, value)))
            b = inv.transform(side.transData.transform((rho, value)))
            fig.add_artist(plt.Line2D([a[0], a[0] + line * (b[0] - a[0])], [a[1], b[1]], color=bfs.TEAL, lw=1.5, ls=(0, (3, 2))))
        frames.append(canvas(fig))
        plt.close(fig)

    one = r"\textbf{Fix the density.} Slide to the best distribution."
    two = r"\textbf{Change the density.} The lowest point is the answer."
    for j, rho in enumerate((0.3, 0.45, star, 0.7, 0.85)):
        lo, hi = max(0, 2 * rho - 1) + 1e-6, rho - 1e-6
        begin, end = (hi if j % 2 == 0 else lo), best(rho)
        steps = 12 if j == 0 else 7
        for i, t in enumerate(ease(np.linspace(0, 1, steps))):
            picture(rho, begin + t * (end - begin), one)
            dur.append(900 if i == 0 and j == 0 else 110)
        for line in (0.5, 1.0):
            picture(rho, end, one, line=line)
            dur.append(120)
        found.append(rho)
        picture(rho, end, one, line=1.0)
        dur.append(900 if j == 0 else 450)
    for i, r in enumerate(0.85 + (star - 0.85) * ease(np.linspace(0, 1, 14))):
        picture(r, best(r), two, trail=False, line=1.0)
        dur.append(700 if i == 0 else 120)
    dur[-1] = 3500
    animate("ads_two_spots", frames, dur, len(frames) - 1)


# --- the four terms --------------------------------------------------------------------------------------------

def values(d, k):
    """Every term of the grand potential of the Monte Carlo density; F_gg follows from the integral of N over mu."""
    rho, v, z = d["rho_mc"][k], np.minimum(d["v"], 50), d["z"]
    ratio = CubicSpline(np.log(z), d["n"] / z)
    grid = np.linspace(0, z[k], 20001)[1:]
    slope = np.r_[d["n"][0] / z[0], ratio(np.log(np.maximum(grid, z[0])))]
    omega = -np.trapezoid(slope, np.r_[0, grid])
    entropy = np.where(rho > 0, rho * (np.log(np.maximum(rho, 1e-300)) - 1), 0)
    n, mu = rho.sum() * H * H, np.log(z[k])
    parts = dict(id=entropy.sum() * H * H, ext=(rho * v).sum() * H * H, res=-mu * n)
    parts["gg"] = omega - sum(parts.values())
    return parts, omega, entropy, rho * v, -mu * rho, n


def terms(folder):
    """Three terms are integrals of maps; the gas-gas term is a search over distributions."""
    d = np.load(folder / "plane.npz")
    k = list(d["p"]).index(35)
    parts, omega, entropy, ext, res, n = values(d, k)
    print("terms", {a: round(b, 2) for a, b in parts.items()}, "Omega", omega, "N", n,
          "approximate gas-gas term at this density", plane.Disks().evaluate(d["rho_mc"][k])[0])
    height, side = 2.75, 1.13
    fig = plt.figure(figsize=(WIDTH, height))
    xs = [0.62 + 1.345 * i for i in range(4)]
    items = (
        ("entropy", bfs.MUTED, r"$0$", r"$F_{\mathrm{id}}[\rho]$", -entropy, GRAYS, parts["id"]),
        ("gas--gas", GASINK, r"$\sum_{i<j}\!u(\mathbf{r}_i,\mathbf{r}_j)$", r"$F_{\mathrm{gg}}[\rho]$", None, None, parts["gg"]),
        ("framework", INDIGO, r"$\sum_i v(\mathbf{r}_i)$", r"$\int v\rho\,d\mathbf{r}$", -ext, INDIGOS, parts["ext"]),
        ("reservoir", GREEN, r"$-\mu n$", r"$-\mu N$", res, ramp("#FFFFFF", "#BFE3CF", "#3C8F63", "#174B31"), parts["res"]),
    )
    rows = dict(top=height - 0.45, low=0.49, value=0.17)
    write(fig, 0.56, rows["top"], "$E(x)=$", size=12.5, ha="right")
    write(fig, 0.56, rows["low"], r"$\Omega[\rho]=$", size=12.5, ha="right")
    write(fig, 0.56, rows["value"], rf"${omega:.1f}=$", size=12, ha="right")
    for i, (x, (name, ink, one, many, f, cmap, value)) in enumerate(zip(xs, items)):
        mid = x + side / 2
        write(fig, mid, height - 0.13, name, ink, 11.5)
        write(fig, mid, rows["top"], one, bfs.TEXT, 12)
        ax = square(fig, x, 0.74, side)
        if f is not None:
            crystal(ax, d["v"], atoms=0)
            field(ax, f, cmap, 0.8 * np.abs(f).max(), zorder=1.5).set_alpha(np.clip(1 - (d["v"].T - 1) / 3, 0, 1))
        else:
            ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1), facecolor="#FFF6E4")
            for s in ax.spines.values():
                s.set(visible=True, color="#D9A851", ls=(0, (4, 3)), lw=1)
            ax.text(0.5, 0.5, "no formula:\na search over\ndistributions", ha="center", va="center", fontsize=10.5, color=GASINK, linespacing=1.25)
        write(fig, mid, rows["low"], many, bfs.TEXT, 12.5)
        write(fig, mid, rows["value"], f"${value:.1f}$", ink, 12)
        if 0 < i < 3:
            for y in rows.values():
                write(fig, x - 0.107, y, "$+$" if y != rows["value"] or value > 0 else "", bfs.TEXT, 12)
    write(fig, xs[3] - 0.107, rows["value"], "$+$", bfs.TEXT, 12)
    save(fig, "ads_terms")


def sharing(folder):
    """Two distributions with one density: molecules placed independently, and Monte Carlo."""
    d = np.load(folder / "plane.npz")
    k = list(d["p"]).index(35)
    rho = d["rho_mc"][k]
    rng, p = np.random.default_rng(12), (rho / rho.sum()).ravel()

    def draw():
        i = rng.choice(p.size, rng.poisson(d["n"][k]), p=p)
        return (np.c_[i // plane.GRID, i % plane.GRID] + rng.random((len(i), 2))) * H

    def clash(r, reach=3.3):
        g = np.abs(r[:, None] - r[None])
        g = np.minimum(g, A - g)
        return (((g**2).sum(-1) + 1e9 * np.eye(len(r))) < reach**2).any(1)

    print("sharing: independent draws with an overlap", np.mean([clash(draw()).any() for _ in range(4000)]),
          "Monte Carlo", np.mean([clash(gone(s)).any() for s in d["shots"][k]]))
    loose = [draw() for _ in range(3)]
    exact = [gone(d["shots"][k][j]) for j in (60, 170, 300)]
    height, side = 3.02, 1.30
    fig = plt.figure(figsize=(WIDTH, height))
    for row, (shots, title, color) in enumerate(((loose, r"placed independently, $\nu_\rho$", bfs.MUTED), (exact, r"grand canonical, $\pi$", bfs.PURPLE))):
        y = 1.52 - 1.50 * row
        for c, r in enumerate(shots):
            ax = square(fig, 0.34 + 1.38 * c, y, side)
            crystal(ax, d["v"], atoms=0.35)
            for q, bad in zip(r, clash(r)):
                bead(ax, *q, face=ROSE if bad else GAS, alpha=0.85)
        write(fig, 0.16, y + side / 2, title, color, 11, rotation=90)
    ax = square(fig, 4.50, 0.80, side)
    crystal(ax, d["v"], atoms=0)
    field(ax, rho, GRAYS, 0.7 * rho.max(), zorder=1.5).set_alpha(np.clip(1 - (d["v"].T - 1) / 3, 0, 1))
    write(fig, 4.50 + side / 2, 2.30, "the same density", bfs.TEXT, 11.5)
    write(fig, 4.50 + side / 2, 0.62, rf"$\rho(\mathbf{{r}})$, $N={d['n'][k]:.1f}$", bfs.TEXT, 11.5)
    save(fig, "ads_sharing")


def picard(folder):
    """One update as a product of two maps, repeated until the density stops changing."""
    d = np.load(folder / "plane.npz")
    k = list(d["p"]).index(35)
    v, z, disks = d["v"], d["z"][k], plane.Disks()
    kept = plane.solve(v, z, disks, record=True, tol=1e-3)
    n = np.array([r.sum() * H * H for r in kept])
    alone_map, last = z * np.exp(-v), len(kept) - 1
    residual = [np.abs(alone_map * np.exp(-disks.evaluate(r)[1]) - r).max() / r.max() for r in (kept[0], kept[-1])]
    print("picard: steps", last, "start", n[0], "N", n[-1], "isotherm", d["rho_dft"][k].sum() * H * H, "residual", residual)
    top = 0.7 * kept[-1].max()
    see = np.clip(1 - (v.T - 1) / 3, 0, 1)
    pick = np.unique(np.r_[0:10, np.geomspace(10, last, 18).astype(int)])
    frames = []
    for i in pick:
        rho = kept[i]
        factor = np.exp(-disks.evaluate(rho)[1])
        fig = plt.figure(figsize=(7.2, 4.0), dpi=170, facecolor="white")
        side, y = 1.62, 1.72
        maps = ((0.10, np.minimum(alone_map, top), GRAYS, top, r"$e^{\mu-v}$", "without interaction", bfs.MUTED),
                (2.02, None, None, None, r"$\exp\left[-\frac{\delta\widetilde F_{\mathrm{gg}}}{\delta\rho}\right]$", "gas--gas", GASINK),
                (3.94, np.minimum(alone_map * factor, top), TEALS, top, r"$\rho_{\mathrm{new}}$", "", bfs.TEAL))
        for x, f, cmap, high, name, note, ink in maps:
            ax = square(fig, x, y, side)
            crystal(ax, v, atoms=0)
            if f is None:
                ax.imshow(np.clip(factor, 0, 2).T, origin="lower", extent=(0, A, 0, A), cmap=ramp(GASINK, "#F0B95A", "#FFF6E4", "#FFFFFF"),
                          vmin=0, vmax=1.6, interpolation="bilinear", zorder=1.5, alpha=see)
            else:
                field(ax, f, cmap, high, zorder=1.5).set_alpha(see)
            write(fig, x + side / 2, y + side + 0.24, name, bfs.TEXT, 13)
            write(fig, x + side / 2, y - 0.15, note, ink, 11.5)
        write(fig, 1.87, y + side / 2, r"$\times$", size=17)
        write(fig, 3.79, y + side / 2, "$=$", size=17)
        write(fig, 0.10, 3.87, "start" if i == 0 else f"step {i}", bfs.TEAL, 14, ha="left")
        ax = square(fig, 5.45 + 0.0, 0.10, 1.62)                                    # the density that enters the next step
        crystal(ax, v, atoms=0)
        field(ax, np.minimum(rho, top), TEALS, top, zorder=1.5).set_alpha(see)
        write(fig, 5.45 - 0.12, 0.42, r"current $\rho$", bfs.TEAL, 12.5, ha="right")
        write(fig, 5.45 - 0.12, 0.16, rf"$N={n[i]:.1f}$", bfs.TEAL, 12.5, ha="right")
        w, h = fig.get_size_inches()
        for a, b, label, at in (((5.62, y + 0.55), (6.35, 0.10 + side + 0.06), "mix", (6.32, 2.22)),
                                ((5.40, 1.02), (2.02 + side / 2, y - 0.30), "sets the correction", (3.55, 1.02))):
            fig.add_artist(plt.matplotlib.patches.FancyArrowPatch(
                (a[0] / w, a[1] / h), (b[0] / w, b[1] / h), transform=fig.transFigure, arrowstyle="-|>,head_width=3,head_length=5",
                connectionstyle="angle3,angleA=0,angleB=90" if label == "mix" else "angle,angleA=0,angleB=90,rad=8",
                color=bfs.MUTED, lw=1.5))
            write(fig, *at, label, bfs.MUTED, 11.5, bbox=dict(facecolor="white", edgecolor="none", pad=1.5))
        ax = fig.add_axes([0.42 / w, 0.34 / h, 1.95 / w, 0.80 / h])
        ax.axhline(d["n"][k], color=bfs.PURPLE, lw=1.5, ls=(0, (4, 3)))
        ax.text(last, d["n"][k] - 0.5, "Monte Carlo", color=bfs.PURPLE, ha="right", va="top", fontsize=11)
        ax.plot(n[:i + 1], color=bfs.TEAL, lw=2)
        ax.plot(i, n[i], "o", color=bfs.TEAL, ms=6, clip_on=False)
        ax.set(xlim=(0, last), ylim=(min(n.min(), d["n"][k]) - 0.8, n.max() + 0.8), xticks=[0, last])
        ax.yaxis.set_major_locator(plt.MaxNLocator(2, integer=True))
        bfs.clean_axes(ax)
        ax.set_title("$N$ at each step", loc="left", fontsize=11.5, pad=3)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ads_picard", frames, [1600] + [260] * (len(frames) - 2) + [3200], len(frames) - 1)


ALL = dict(frameworks=frameworks, plane=plane_figure, pressure=pressure, alone=alone, moves=moves, two_spots=two_spots, sharing=sharing, terms=terms,
           picard=picard)

if __name__ == "__main__":
    data, names = Path(sys.argv[1]), sys.argv[2:] or list(ALL)
    with ProcessPoolExecutor(3) as pool:
        for job in [pool.submit(ALL[n], data) for n in names]:
            job.result()
