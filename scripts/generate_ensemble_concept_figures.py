"""Figures that define the macroscopic quantities in the ensembles post.

    blender -b --factory-startup -P scripts/render_ensemble_separation.py -- DATA_DIR {all|inside}
    python scripts/generate_ensemble_concept_figures.py DATA_DIR [name ...]

Colors as in generate_ensemble_figures.py: purple to amber is low to high energy, teal is macroscopic.
"""

from itertools import product
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np

import blog_figure_style as bfs
from generate_fokker_planck_figures import WIDTH, animate, arrow, bare, canvas, save

HOT = "#F0A020"
HEAT = LinearSegmentedColormap.from_list("heat", ["#6A45E0", "#B45FB0", HOT])
SIDE_A, SIDE_B = bfs.PURPLE, bfs.ROSE                    # two systems in contact


def frame_axes(fig, box, xlim, ylim, equal=False):
    ax = fig.add_axes(box)
    ax.set(xlim=xlim, ylim=ylim)
    ax.axis("off")
    if equal:
        ax.set_aspect("equal")
    return ax


# ---------------------------------------------------------------- the separation

def separation(folder):
    """Atoms everywhere; then a boundary, with the outside reduced to two numbers."""
    every, inside = (plt.imread(folder / f"separation_{k}.png") for k in ("all", "inside"))
    white = lambda im: im[..., :3] * im[..., 3:] + 1 - im[..., 3:]
    every, inside = white(every), white(inside)
    h, w = every.shape[:2]
    steps = 16
    fades = [0.0] + list(np.linspace(0, 1, steps + 1)[1:])
    frames = []
    for s in fades:
        s = s * s * (3 - 2 * s)
        ghost = 0.12
        base = every * (1 - s) + s * (ghost * every + (1 - ghost) * inside)
        fig = plt.figure(figsize=(7.2, 7.2 * h / w + 0.45), dpi=180, facecolor="white")
        top = 1 - 0.45 / (7.2 * h / w + 0.45)
        ax = frame_axes(fig, [0, 0, 1, top], (0, w), (h, 0))
        ax.imshow(np.clip(base, 0, 1), interpolation="lanczos", aspect="auto")
        fig.text(0.5, 1 - 0.22 / (7.2 * h / w + 0.45), "too many atoms to follow", ha="center", va="center", fontsize=15,
                 alpha=float(np.clip(1 - 2 * s, 0, 1)))
        a = float(np.clip(2 * s - 1, 0, 1))
        fig.text(0.5, 1 - 0.22 / (7.2 * h / w + 0.45), "follow the atoms inside, summarize the outside", ha="center",
                 va="center", fontsize=15, alpha=a)
        if a > 0:
            label = dict(ha="center", va="center", fontsize=17, color="#B06F00", alpha=a)
            ax.text(0.125 * w, 0.42 * h, "temperature", **label)
            ax.text(0.125 * w, 0.52 * h, r"$T = 300$ K", **label)
            for (x0, x1, y) in ((0.222, 0.322, 0.44), (0.322, 0.222, 0.50)):   # energy goes both ways
                ax.annotate("", xy=(x1 * w, y * h), xytext=(x0 * w, y * h), zorder=6,
                            arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color=HOT, lw=2.6, alpha=a,
                                            shrinkA=0, shrinkB=0))
            label["color"] = bfs.TEAL
            ax.text(0.875 * w, 0.42 * h, "pressure", **label)
            ax.text(0.875 * w, 0.52 * h, r"$P = 1$ bar", **label)
            for (x0, y0), (x1, y1) in (((0.778, 0.60), (0.735, 0.585)),
                                       ((0.46, 0.015), (0.46, 0.085)), ((0.54, 0.985), (0.54, 0.915))):
                ax.annotate("", xy=(x1 * w, y1 * h), xytext=(x0 * w, y0 * h), zorder=6,
                            arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.6", color=bfs.TEAL, lw=3.2,
                                            alpha=a, shrinkA=0, shrinkB=0))
        frames.append(canvas(fig))
        plt.close(fig)
    order = list(range(len(frames))) + list(range(len(frames) - 2, 0, -1))
    last = len(frames) - 1
    animate("ens_separation", [frames[i] for i in order],
            [2200 if i == 0 else 4200 if i == last else 60 for i in order], last, quality=80)


# ---------------------------------------------------------------- pressure

def one_atom(folder):
    """One atom between two walls: a faster atom kicks harder and more often."""
    span, width, count = 4.0, 0.22, 64                    # time shown, duration of a drawn kick (l = m = v = 1)
    frames = []
    for f in range(count):
        now = span * f / count
        fig = plt.figure(figsize=(7.2, 3.95), dpi=190, facecolor="white")
        fig.text(0.5, 0.925, r"average force $\;=\;\dfrac{\text{one kick}}{\text{time between kicks}}\;=\;"
                 r"\dfrac{2m|v_x|}{2\ell/|v_x|}\;=\;\dfrac{m v_x^2}{\ell}$", ha="center", va="center", fontsize=13.5)
        for row, (v, color, name) in enumerate(((1, "#6A45E0", "v"), (2, HOT, "2v"))):
            y0 = 0.445 - 0.405 * row
            ax = frame_axes(fig, [0.01, y0, 0.36, 0.38], (-0.16, 1.2), (-0.32, 0.72))
            ax.add_patch(Rectangle((0, 0), 1, 0.6, fc=bfs.PURPLE_SOFT, ec=bfs.PURPLE_STRONG, lw=1.6))
            ax.add_patch(Rectangle((1, -0.012), 0.05, 0.624, fc=bfs.TEAL, ec="none"))
            phase = (0.5 + v * now) % 2
            x, sign = (phase, 1) if phase < 1 else (2 - phase, -1)
            x = 0.06 + 0.88 * x
            y = 0.33
            for k in range(1, 9):                          # fading trail
                p = (0.5 + v * (now - 0.028 * k)) % 2
                ax.plot(0.06 + 0.88 * (p if p < 1 else 2 - p), y, "o", ms=11 - k, color=color, alpha=0.16, mew=0)
            ax.plot(x, y, "o", ms=13, color=color, mec="white", mew=0.8, zorder=5)
            tip = np.clip(x + sign * 0.16 * v, 0.0, 1.0)
            if abs(tip - x) > 0.09:
                arrow(ax, (x, y), (tip, y), bfs.TEXT, lw=1.6)
            ax.text(0.5, 0.09, rf"speed ${name}$", ha="center", va="center", fontsize=13, color=bfs.TEXT)
            if row == 0:
                ax.annotate("", (0, -0.11), (1, -0.11), arrowprops=dict(arrowstyle="<->", color=bfs.MUTED, lw=1, shrinkA=0, shrinkB=0))
                ax.text(0.5, -0.215, r"$\ell$", ha="center", va="center", fontsize=13, color=bfs.MUTED)
            hits = 0.5 / v + np.arange(5 * v) * 2 / v
            ax = fig.add_axes([0.43, y0 + 0.07, 0.55, 0.30])
            for t in hits[hits < span]:
                go = min(now, t + width / 2) - (t - width / 2)
                if go > 0:
                    ax.add_patch(Rectangle((t - width / 2, 0), go, 2 * v / width, fc=color, alpha=0.85, ec="none"))
            ax.add_patch(Rectangle((0, 0), span, v * v, fc=bfs.TEAL, alpha=0.20, ec="none", zorder=4))
            ax.plot([0, span], [v * v] * 2, color=bfs.TEAL, lw=2, zorder=5)
            ax.text(span + 0.06, v * v + (1.6 if row == 0 else 0), r"$mv^2/\ell$" if row == 0 else r"$4\,mv^2/\ell$", va="center",
                    color=bfs.TEAL, fontsize=12.5)
            ax.set(xlim=(0, span + 0.78), ylim=(0, 21), xticks=[], yticks=[])
            ax.plot([now, now], [0, 19], color=bfs.SPINE, lw=0.9, zorder=1)
            bfs.clean_axes(ax)
            ax.set_ylabel("push", labelpad=4)
            if row == 0:
                ax.text(hits[0], 9.9, r"kick $2mv$", ha="center", color=color, fontsize=12)
                ax.annotate("", (hits[0] + 0.12, 5.2), (hits[1] - 0.12, 5.2), arrowprops=dict(arrowstyle="<->", color=bfs.MUTED, lw=1, shrinkA=0, shrinkB=0))
                ax.text(hits[:2].mean(), 6.0, r"time $2\ell/v$", ha="center", color=bfs.MUTED, fontsize=12)
            else:
                ax.set_xlabel("time", labelpad=3)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_one_atom", frames, [70] * count, count - 1)


# ---------------------------------------------------------------- counting arrangements

def arrangements(units):
    return sorted((a for a in product(range(units + 1), repeat=3) if sum(a) == units), reverse=True)


def tile(ax, x, y, energies, first=None):
    """Three atoms with a stack of energy units on each. `first` highlights the first atom."""
    ax.add_patch(FancyBboxPatch((x + 0.05, y + 0.05), 0.9, 0.9, boxstyle="round,pad=0,rounding_size=0.09",
                                fc="#FBF9FF", ec=bfs.SPINE, lw=0.8))
    for i, e in enumerate(energies):
        cx, main = x + 0.23 + 0.27 * i, first is None or i == 0
        ax.plot(cx, y + 0.19, "o", ms=6.2, color="#6A45E0" if main else bfs.SPINE, mew=0)
        for k in range(e):
            ax.add_patch(Rectangle((cx - 0.095, y + 0.31 + 0.19 * k), 0.19, 0.155, fc=HOT if main else "#F6DDB0", ec="none"))


def entropy(folder):
    """All microstates of three atoms that share 1, 2, or 3 units of energy."""
    fig = plt.figure(figsize=(7.2, 2.4), facecolor="white")
    ax = frame_axes(fig, [0, 0, 1, 1], (-1.2, 13.95), (-0.05, 4.8), equal=True)
    for row, units in enumerate((1, 2, 3)):
        y = 2.85 - 1.35 * row
        states = arrangements(units)
        for i, a in enumerate(states):
            tile(ax, i, y, a)
        ax.text(-0.16, y + 0.5, rf"$E={units}$", ha="right", va="center", fontsize=13, color="#B06F00")
        ax.text(len(states) + 0.16, y + 0.5, rf"$\Omega={len(states)}$", ha="left", va="center", fontsize=13, color=bfs.TEXT)
        ax.text(13.8, y + 0.5, rf"$\ln\Omega={np.log(len(states)):.2f}$", ha="right", va="center", fontsize=13, color=bfs.TEAL)
    ax.text(-0.95, 4.42, "macrostate", fontsize=12.5, color=bfs.MUTED, va="center")
    ax.text(3.4, 4.42, "its microstates", fontsize=12.5, color=bfs.MUTED, va="center", ha="center")
    ax.text(13.8, 4.42, "entropy", fontsize=12.5, color=bfs.MUTED, va="center", ha="right")
    save(fig, "ens_entropy")


def sorted_states(folder):
    """The ten arrangements of three units, sorted by the energy of the first atom."""
    fig = plt.figure(figsize=(7.2, 4.0), facecolor="white")
    ax = frame_axes(fig, [0, 0, 1, 1], (-2.45, 7.35), (-0.95, 4.5), equal=True)
    ax.plot([-0.1, 5.05], [-0.03, -0.03], color=bfs.SPINE, lw=1)
    for e in range(4):
        states = [a for a in arrangements(3) if a[0] == e]
        for k, a in enumerate(states):
            tile(ax, 1.3 * e, k, a, first=True)
        ax.text(1.3 * e + 0.5, -0.25, f"${e}$", ha="center", va="center", fontsize=13)
        ax.text(1.3 * e + 0.5, len(states) + 0.2, f"{len(states)} of 10", ha="center", va="center", fontsize=12.5, color=bfs.TEAL)
    ax.text(2.45, -0.67, "energy of the first atom", ha="center", va="center", fontsize=13)
    ax.text(3.1, 3.55, "ways left for\nthe other two", ha="center", va="center", fontsize=12.5, color=bfs.TEAL, linespacing=1.3)
    save(fig, "ens_sorted_states")


# ---------------------------------------------------------------- temperature

def bounce(x0, step):
    """Positions in the unit square after moving freely by `step`, with reflecting walls."""
    return 1 - np.abs((x0 + step) % 2 - 1)


def temperature(folder):
    """Two gases share a fixed energy; the likely split is where the two slopes agree."""
    n1, n2, total = 100, 200, 450.0                        # k_B T = 1 at the most likely split
    f1, f2 = (lambda x: 1.5 * n1 * np.log(3 * x)), (lambda x: 1.5 * n2 * np.log(1.5 * (1 - x)))
    ease = np.linspace(0, 1, 46)
    xs = 1 / 3 + (0.72 - 1 / 3) * np.exp(-4.2 * ease) * (1 - ease**3)
    rng = np.random.default_rng(5)
    dots = [rng.uniform(0, 1, (k, 2)) for k in (22, 44)]
    speed = [rng.standard_normal((k, 2)) for k in (22, 44)]
    moved = [np.zeros((k, 2)) for k in (22, 44)]
    grid = np.linspace(0.06, 0.94, 300)
    frames = []
    for f, x in enumerate(xs):
        T1, T2 = total * x / (1.5 * n1), total * (1 - x) / (1.5 * n2)
        fig = plt.figure(figsize=(7.2, 3.75), dpi=190, facecolor="white")
        ax = frame_axes(fig, [0.0, 0.10, 0.40, 0.80], (-0.06, 2.12), (-0.55, 1.72), equal=True)
        for j, (left, w, T, name, color) in enumerate(((0, 0.7, T1, "1", SIDE_A), (0.7, 1.4, T2, "2", SIDE_B))):
            tint = HEAT(np.clip((T - 0.3) / 1.9, 0, 1))
            ax.add_patch(Rectangle((left, 0), w, 1.2, fc=(*tint[:3], 0.13), ec=color, lw=2))
            moved[j] += 0.055 * np.sqrt(T) * speed[j]
            p = bounce(dots[j], moved[j])
            kin = 0.5 * T * (speed[j] ** 2).sum(1)
            ax.scatter(left + 0.05 + (w - 0.1) * p[:, 0], 0.05 + 1.1 * p[:, 1], s=20, c=HEAT(np.clip(kin / 3, 0, 1)), lw=0)
            ax.text(left + w / 2, 1.33, f"box {name}", ha="center", va="center", color=color, fontsize=13)
            ax.text(left + w / 2, -0.17, rf"$\beta_{name}={1 / T:.2f}$", ha="center", va="center", color=color, fontsize=13)
        flow = (x - 1 / 3) / (0.72 - 1 / 3)
        if flow > 0.04:
            reach = 0.12 + 0.24 * flow
            ax.annotate("", (0.7 + reach, 0.6), (0.7 - reach, 0.6), zorder=8,
                        arrowprops=dict(arrowstyle="-|>,head_width=0.4,head_length=0.6", color="#B06F00", lw=1.5 + 4 * flow, shrinkA=0, shrinkB=0))
        ax.text(1.05, -0.43, "energy flows" if flow > 0.04 else "no net flow", ha="center", va="center", fontsize=12.5,
                color="#B06F00" if flow > 0.04 else bfs.TEAL)
        ax = fig.add_axes([0.45, 0.43, 0.53, 0.50])
        for g, slope, color, name, tx in ((f1, 1.5 * n1 / x, SIDE_A, r"$\ln\Omega_1$", 0.12), (f2, -1.5 * n2 / (1 - x), SIDE_B, r"$\ln\Omega_2$", 0.88)):
            ax.plot(grid, g(grid), color=color, lw=2.2, alpha=0.75)
            half = 0.16 / np.hypot(1, slope / 700)
            d = np.array([-half, half])
            ax.plot(x + d, g(x) + slope * d, color=bfs.TEXT, lw=2.4, zorder=5, solid_capstyle="round")
            ax.plot(x, g(x), "o", ms=7, color=color, mec="white", mew=1, zorder=6)
        ax.text(0.875, 175, r"$\ln\Omega_1$", color=SIDE_A, fontsize=13)
        ax.text(0.075, 135, r"$\ln\Omega_2$", color=SIDE_B, fontsize=13)
        ax.set(xlim=(0, 1), ylim=(-330, 235), xticks=[], yticks=[])
        bfs.clean_axes(ax)
        ax = fig.add_axes([0.45, 0.18, 0.53, 0.22])
        s = f1(grid) + f2(grid)
        ax.plot(grid, s, color=bfs.TEAL, lw=2.4)
        ax.plot([1 / 3] * 2, [-330, 0], color=bfs.TEAL, lw=1, ls=(0, (4, 3)))
        ax.plot(x, f1(x) + f2(x), "o", ms=8, color=bfs.TEAL, mec="white", mew=1, zorder=6)
        ax.text(0.80, -45, r"$\ln\Omega_1+\ln\Omega_2$", color=bfs.TEAL, fontsize=13, ha="center")
        ax.set(xlim=(0, 1), ylim=(-330, 45), xticks=[0, 1 / 3, 1], yticks=[])
        ax.set_xticklabels(["$0$", r"$E/3$", "$E$"])
        ax.set_xlabel(r"energy $E_1$ of box 1", labelpad=2)
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_temperature", frames, [1200] + [80] * (len(xs) - 2) + [2600], len(xs) - 1)


# ---------------------------------------------------------------- what two systems can exchange

def exchange_run(kind, frames=61, stride=60, dt=0.002, seed=3):
    """Two ideal gases in the unit square, split by a wall that lets energy, volume, or atoms through.

    energy: an atom that hits the wall takes the velocity left there by the last atom from the other side.
    volume: a heavy wall that the atoms push; atoms: a gap in the wall. The last two are kept at k_B T = 1.
    """
    rng = np.random.default_rng(seed)
    n = {"energy": (60, 60), "volume": (80, 40), "atoms": (68, 12)}[kind]
    side = np.repeat([0, 1], n)
    x = rng.uniform(0, 1, (sum(n), 2))
    x[:, 0] = 0.02 + 0.46 * x[:, 0] + 0.5 * side
    v = rng.standard_normal((sum(n), 2))
    if kind == "energy":
        v *= np.where(side == 0, np.sqrt(2.6), np.sqrt(0.4))[:, None]
    memory = [np.array([np.sqrt(2.6), 0.3]), np.array([0.6, 0.3])]
    wall, speed, mass = 0.5, 0.0, 40.0
    keep = np.exp(-2.0 * dt)
    out = {k: [] for k in ("x", "kin", "wall", "side")}
    for s in range(frames * stride):
        if s % stride == 0:
            out["x"].append(x.copy()), out["kin"].append(0.5 * (v**2).sum(1)), out["wall"].append(wall), out["side"].append(side.copy())
        new = x + dt * v
        if kind == "volume":
            wall += dt * speed
        over = np.where(side == 0, new[:, 0] > wall, new[:, 0] < wall)
        if kind == "atoms":
            through = over & (np.abs(new[:, 1] - 0.5) < 0.11)
            side = np.where(through, 1 - side, side)
            over &= ~through
        for i in np.where(over)[0]:
            if kind == "energy":
                j = side[i]
                given, v[i] = v[i].copy(), memory[1 - j] * [1, rng.choice([-1, 1])]
                memory[j], memory[1 - j] = np.abs(given), np.abs(given)
                v[i, 0] = -abs(v[i, 0]) if j == 0 else abs(v[i, 0])
            else:
                if kind == "volume":
                    speed += 2 * (v[i, 0] - speed) / (mass + 1)
                v[i, 0] = -v[i, 0]
            new[i, 0] = wall - 1e-4 if side[i] == 0 else wall + 1e-4
        for a in (0, 1):
            low, high = new[:, a] < 0, new[:, a] > 1
            v[low, a], v[high, a] = np.abs(v[low, a]), -np.abs(v[high, a])
            new[:, a] = np.clip(new[:, a], 0, 1)
        x = new
        if kind == "energy":                               # collisions inside each box keep it in equilibrium
            for j in (0, 1):
                a, b = rng.choice(np.where(side == j)[0], 2, replace=False)
                mid, half, turn = (v[a] + v[b]) / 2, np.linalg.norm(v[a] - v[b]) / 2, rng.uniform(0, 2 * np.pi)
                kick = half * np.array([np.cos(turn), np.sin(turn)])
                v[a], v[b] = mid + kick, mid - kick
        else:
            v = keep * v + np.sqrt(1 - keep**2) * rng.standard_normal(v.shape)
            speed *= np.exp(-4.0 * dt)
    return {k: np.array(val) for k, val in out.items()}


def exchange(folder):
    panels = (("energy", "energy passes", "temperature", (0, 3.1)), ("volume", "volume passes", "pressure", (55, 185)),
              ("atoms", "atoms pass", "chemical potential", (0, 150)))
    data, trace = {}, {}
    for kind, *_ in panels:
        d = data[kind] = exchange_run(kind)
        left = d["side"] == 0
        if kind == "energy":
            raw = [np.array([k[m].mean() for k, m in zip(d["kin"], mask)]) for mask in (left, ~left)]
        else:
            count = left.sum(1)
            raw = [count / d["wall"], (left.shape[1] - count) / (1 - d["wall"])]
        trace[kind] = raw
        print(kind, "start", [round(float(r[0]), 2) for r in raw], "last third", [round(float(r[-20:].mean()), 2) for r in raw])
    count = len(data["energy"]["x"])
    frames = []
    for f in range(count):
        fig = plt.figure(figsize=(7.2, 3.7), dpi=190, facecolor="white")
        for i, (kind, title, equal, lim) in enumerate(panels):
            d, x0 = data[kind], 0.012 + 0.332 * i
            fig.text(x0 + 0.155, 0.955, title, ha="center", va="center", fontsize=13.5)
            ax = frame_axes(fig, [x0, 0.36, 0.312, 0.56], (-0.03, 1.03), (-0.03, 1.03))
            wall = d["wall"][f]
            ax.add_patch(Rectangle((0, 0), wall, 1, fc=SIDE_A, alpha=0.07, ec="none"))
            ax.add_patch(Rectangle((wall, 0), 1 - wall, 1, fc=SIDE_B, alpha=0.07, ec="none"))
            ax.add_patch(Rectangle((0, 0), 1, 1, fc="none", ec=bfs.PURPLE_STRONG, lw=1.8))
            ax.scatter(*np.clip(d["x"][f], 0.02, 0.98).T, s=17, c=HEAT(np.clip(d["kin"][f] / 3, 0, 1)), lw=0, zorder=3)
            if kind == "atoms":
                ax.plot([wall] * 2, [0, 0.39], color=bfs.PURPLE_STRONG, lw=3), ax.plot([wall] * 2, [0.61, 1], color=bfs.PURPLE_STRONG, lw=3)
            elif kind == "energy":
                ax.plot([wall] * 2, [0, 1], color=HOT, lw=4)
            else:
                ax.plot([wall] * 2, [0, 1], color=bfs.TEAL, lw=6)
            ax = fig.add_axes([x0 + 0.012, 0.13, 0.29, 0.19])
            for r, color in zip(trace[kind], (SIDE_A, SIDE_B)):
                ax.plot(r[:f + 1], color=color, lw=2)
                ax.plot(f, r[f], "o", color=color, ms=5.5, clip_on=False)
            ax.set(xlim=(0, count - 1), ylim=lim, xticks=[], yticks=[])
            bfs.clean_axes(ax)
            fig.text(x0 + 0.157, 0.055, rf"\mbox{{equal {equal}}}", ha="center", va="center", fontsize=12.5, color=bfs.TEAL)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_exchange", frames, [1200] + [80] * (count - 2) + [2200], count - 1)


# ---------------------------------------------------------------- from surroundings to an exponential

def surroundings(folder):
    """Energy H taken by the system moves the surroundings down a straight line of slope beta."""
    top = 3.6                                              # largest H, in units of k_B T
    hs = top * 0.5 * (1 - np.cos(np.linspace(0, np.pi, 40)))
    rng = np.random.default_rng(8)
    p0 = rng.uniform(0, 1, (110, 2))
    p0 = p0[(np.abs(p0 - 0.5) > 0.19).any(1)]
    vel = rng.standard_normal(p0.shape)
    q0, qv = rng.uniform(0.1, 0.9, (7, 2)), rng.standard_normal((7, 2))
    frames, reach = [], np.zeros_like(q0)
    line = np.linspace(-top - 0.5, 0.5, 50)
    for f, h in enumerate(hs):
        fig = plt.figure(figsize=(7.2, 3.45), dpi=190, facecolor="white")
        fig.text(0.5, 0.935, r"$p(\mathbf{x})\;\propto\;\Omega_{\text{env}}(E_{\text{tot}}-H)\;=\;e^{\,\ln\Omega_{\text{env}}(E_{\text{tot}}-H)}\;\propto\;e^{-\beta H}$",
                 ha="center", va="center", fontsize=14)
        ax = frame_axes(fig, [0.0, 0.09, 0.29, 0.72], (-0.04, 1.04), (-0.17, 1.17), equal=True)
        ax.add_patch(Rectangle((0, 0), 1, 1, fc="#FFF6E4", ec=bfs.SPINE, lw=1))
        wobble = p0 + 0.013 * np.sin(0.7 * f * vel + 9 * vel[:, ::-1])
        ax.scatter(*np.clip(wobble, 0.02, 0.98).T, s=12, c=HEAT(np.clip((vel**2).sum(1) / 5, 0, 1)), lw=0)
        ax.add_patch(Rectangle((0.33, 0.33), 0.34, 0.34, fc="white", ec=bfs.PURPLE_STRONG, lw=2, zorder=3))
        reach += 0.09 * np.sqrt(0.15 + h) * qv
        ax.scatter(*(0.36 + 0.28 * bounce(q0, reach)).T, s=16, color=HEAT(np.clip(0.05 + h / top * 0.95, 0, 1)), lw=0, zorder=4)
        ax.text(0.5, 1.09, r"surroundings: $E_{\text{tot}}-H$", ha="center", va="center", fontsize=12)
        ax.text(0.5, -0.10, r"system: $H$", ha="center", va="center", fontsize=12, color="#B06F00")
        ax = fig.add_axes([0.335, 0.185, 0.30, 0.60])
        ax.plot(line, line, color=bfs.PURPLE, lw=2.4)
        ax.plot([-h, 0], [0, 0], color=HOT, lw=4, solid_capstyle="butt", zorder=4)
        ax.plot([-h, -h], [-h, 0], color=bfs.TEAL, lw=4, solid_capstyle="butt", zorder=4)
        ax.plot(-h, -h, "o", ms=8, color=bfs.PURPLE, mec="white", mew=1, zorder=6)
        if h > 0.75:
            ax.text(-h / 2, 0.22, "$H$", ha="center", va="bottom", color="#B06F00", fontsize=14)
            ax.text(-h - 0.24, -h / 2, r"$\beta H$", ha="right", va="center", color=bfs.TEAL, fontsize=14)
        ax.text(-0.62, -1.75, r"slope $\beta$", color=bfs.PURPLE, fontsize=13, ha="left")
        ax.set(xlim=(-top - 1.1, 0.6), ylim=(-top - 0.6, 0.9), xticks=[0], yticks=[])
        ax.set_xticklabels([r"$E_{\text{tot}}$"])
        ax.set_title(r"$\ln\Omega_{\text{env}}$", fontsize=13)
        ax.set_xlabel("energy of the surroundings", labelpad=2)
        bfs.clean_axes(ax)
        ax = fig.add_axes([0.69, 0.185, 0.295, 0.60])
        grid = np.linspace(0, top + 0.5, 100)
        ax.plot(grid, np.exp(-grid), color=bfs.SPINE, lw=1.6, ls=(0, (4, 3)))
        seen = grid[grid <= hs[:f + 1].max()]
        ax.plot(np.r_[seen, h], np.exp(-np.r_[seen, h]), color=bfs.PURPLE, lw=2.6)
        ax.plot([h, h], [0, np.exp(-h)], color=bfs.PURPLE, lw=1.4)
        ax.plot([0, h], [0, 0], color=HOT, lw=4, solid_capstyle="butt", clip_on=False, zorder=4)
        ax.plot(h, np.exp(-h), "o", ms=8, color=bfs.PURPLE, mec="white", mew=1, zorder=6, clip_on=False)
        ax.text(1.55, 0.42, r"$e^{-\beta H}$", color=bfs.PURPLE, fontsize=15)
        ax.set(xlim=(0, top + 1.1), ylim=(0, 1.12), xticks=[0], yticks=[])
        ax.set_title(r"$p(\mathbf{x})$", fontsize=13)
        ax.set_xlabel(r"energy $H$ of the system", labelpad=2)
        bfs.clean_axes(ax)
        frames.append(canvas(fig))
        plt.close(fig)
    animate("ens_surroundings", frames, [1000] + [80] * (len(hs) - 2) + [2400], 26)


# ---------------------------------------------------------------- free energy

STIFF, FLAT, XA, XB, CUT = 16.0, 1.0, -2.4, 2.1, -1.5      # two valleys of equal depth, split where they cross


def landscape(x):
    return np.where(x < CUT, STIFF * (x - XA) ** 2, FLAT * (x - XB) ** 2) / 2


def free_energy(folder):
    """A narrow and a wide valley: the same average energy, but different numbers of samples."""
    x = np.linspace(-4.5, 7, 60001)
    w = np.exp(-landscape(x))
    share = [w[x < CUT].sum() / w.sum(), w[x >= CUT].sum() / w.sum()]
    mean = [(w * landscape(x))[m].sum() / w[m].sum() for m in (x < CUT, x >= CUT)]
    F = [-np.log(s) for s in share]
    print("free energy: share", np.round(share, 3), "mean U", np.round(mean, 3), "F", np.round(F, 3), "U at cut", landscape(CUT - 1e-6), landscape(CUT))
    fig = plt.figure(figsize=(7.2, 2.95), facecolor="white")
    ax = fig.add_axes([0.01, 0.14, 0.46, 0.74])
    g = np.linspace(-3.42, 5.5, 900)
    ax.fill_between(g, -0.55, landscape(g), color=bfs.PURPLE_LIGHT, lw=0)
    ax.plot(g, landscape(g), color=bfs.PURPLE_STRONG, lw=2)
    count = 40
    u = (np.arange(count) + 0.5) / count                   # evenly spaced quantiles instead of random draws
    q = np.interp(u, np.cumsum(w) / w.sum(), x)
    ax.scatter(q, landscape(q) + 0.17, s=30, c=HEAT(np.clip(landscape(q) / 2.6, 0, 1)), lw=0.4, ec="white", zorder=4)
    ax.plot([CUT, CUT], [-0.55, 7.1], color=bfs.SPINE, lw=1, ls=(0, (4, 3)))
    ax.text(XA, -0.95, "A: narrow", ha="center", va="top", fontsize=13, color=SIDE_A)
    ax.text(XB, -0.95, "B: wide", ha="center", va="top", fontsize=13, color=SIDE_B)
    ax.set(xlim=(-3.5, 5.6), ylim=(-0.55, 7.2), xticks=[], yticks=[])
    ax.set_title("energy of each sample", fontsize=12.5)
    bare(ax)
    for i, (title, vals, fmt, lim) in enumerate(((r"average energy" "\n" r"$\langle U\rangle$", mean, "{:.1f}", 2.1),
                                                (r"share of" "\n" "samples", share, "{:.0%}", 1.0),
                                                (r"free energy" "\n" r"$-k_BT\ln P$", F, "{:.1f}", 2.1))):
        ax = fig.add_axes([0.505 + 0.17 * i, 0.14, 0.135, 0.56])
        ax.bar([0, 1], vals, color=[SIDE_A, SIDE_B], width=0.66)
        for k, v in enumerate(vals):
            ax.text(k, v + 0.03 * lim, fmt.format(v).replace("%", r"\%"), ha="center", va="bottom", fontsize=12)
        ax.set(xlim=(-0.6, 1.6), ylim=(0, lim), xticks=[0, 1], yticks=[])
        ax.set_xticklabels(["A", "B"], fontsize=12)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=12, linespacing=1.35)
        bare(ax)
    save(fig, "ens_free_energy")


def work_heat(folder):
    """Work lifts the bowl under the samples; heat moves the samples in a fixed bowl."""
    q = np.array([-1.5, -0.95, -0.5, -0.12, 0.25, 0.62, 1.1, 1.75])
    g = np.linspace(-3, 3, 300)
    fig = plt.figure(figsize=(7.2, 2.7), facecolor="white")
    for i, (title, sub, k1, scale, color) in enumerate((("work", "the bowl changes, the samples stay", 2.2, 1.0, bfs.PURPLE_STRONG),
                                                        ("heat", "the samples move, the bowl stays", 1.0, 1.48, "#B06F00"))):
        ax = fig.add_axes([0.02 + 0.5 * i, 0.03, 0.46, 0.74])
        ax.plot(g, 0.5 * g**2, color=bfs.SPINE if i == 0 else bfs.PURPLE_STRONG, lw=2, ls=(0, (4, 3)) if i == 0 else "-")
        if i == 0:
            ax.plot(g, 0.5 * k1 * g**2, color=bfs.PURPLE_STRONG, lw=2)
        for a in q:
            b = a * scale
            old, new = 0.5 * a * a, 0.5 * k1 * b * b
            ax.plot(a, old, "o", ms=7, mfc="white", mec=bfs.NEUTRAL, mew=1.3, zorder=4)
            ax.plot(b, new, "o", ms=7.5, color=HEAT(np.clip(new / 3, 0, 1)), mec="white", mew=0.6, zorder=6)
            if np.hypot(b - a, new - old) > 0.42:
                arrow(ax, (a, old), (b, new), bfs.TEXT, lw=1.1)
        ax.set(xlim=(-3, 3), ylim=(-0.3, 4.1))
        ax.axis("off")
        fig.text(0.25 + 0.5 * i, 0.935, title, ha="center", va="center", fontsize=14, color=color)
        fig.text(0.25 + 0.5 * i, 0.84, sub, ha="center", va="center", fontsize=12.5)
    save(fig, "ens_work_heat")


FIGURES = dict(separation=separation, one_atom=one_atom, entropy=entropy, sorted_states=sorted_states, temperature=temperature,
               exchange=exchange, surroundings=surroundings, free_energy=free_energy, work_heat=work_heat)

if __name__ == "__main__":
    data = Path(sys.argv[1])
    for key in sys.argv[2:] or FIGURES:
        FIGURES[key](data)
