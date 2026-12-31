"""Animate the volcano and the scaling relation of the electrocatalysis post.

    uv run python scripts/generate_electrocatalysis_movies.py [volcano rod] [--stills]

--stills writes only the still images. Needs LaTeX (usetex) and img2webp.
Colors: teal is the step that binds, rose the step that removes the intermediate, purple the state
in between (volcano) or the fixed gap between OH and OOH (rod).

volcano: teaching values. Both barriers follow a linear BEP relation and are equal at zero.
rod: 4.92 eV is the free energy of the four steps together, 3.2 eV the scaling offset, and
2.46 eV the ideal offset. Everything else in that figure follows from these three numbers.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

import blog_figure_style as bfs
from generate_fokker_planck_figures import OUT, animate, canvas, ease

FIRST, LAST, ROD, INK, MUTE = bfs.TEAL, "#C23D60", bfs.PURPLE, bfs.TEXT, bfs.MUTED
STILLS = "--stills" in sys.argv
BAR = dict(arrowstyle="<->", lw=1.3, shrinkA=0, shrinkB=0)


def figure(height):
    return plt.figure(figsize=(7.2, height), dpi=180, facecolor="white")


def band(fig, y, h, line):
    fig.patches.append(Rectangle((0.012, y), 0.976, h, transform=fig.transFigure, fc=bfs.PURPLE_SOFT, ec="none", zorder=-1))
    fig.text(0.5, y + h / 2, line, ha="center", va="center", fontsize=13.5, color=INK)


def finish(name, frame, states, times, still):
    if STILLS:
        frame(*states[still]).save(OUT / f"{name}-still.webp", quality=90)
        return
    cache = {s: frame(*s) for s in dict.fromkeys(states)}
    animate(name, [cache[s] for s in states], times, still, quality=85, whole=True)


# ---------------------------------------------------------------- volcano

PEAK, UP, DOWN = 0.95, 0.45, 0.75          # barrier at the top of the volcano, BEP slopes of the two steps
BOUND, FINAL = -0.75, -1.3                 # free energies of the bound state (at zero) and of the products


def barriers(x):
    return PEAK + UP * x, PEAK - DOWN * x


def volcano():
    lo, hi = -1.3, 1.0
    grid = np.linspace(lo, hi, 300)

    def frame(x, seen_lo, seen_hi):
        first, last = barriers(x)
        slow = LAST if last > first + 1e-9 else FIRST if first > last + 1e-9 else INK
        fig = figure(3.75)
        ax = fig.add_axes([0.02, 0.13, 0.50, 0.75])
        levels = [0, first, BOUND + x, BOUND + x + last, FINAL]
        px = [0.25, 1.25, 2.25, 3.25, 4.25]
        for k in range(4):                 # smooth pieces between flat states and rounded tops
            u = np.linspace(0, 1, 80)
            ax.plot(px[k] + u, levels[k] + (levels[k + 1] - levels[k]) * ease(u), color=FIRST if k < 2 else LAST,
                    lw=2.6, solid_capstyle="round", zorder=3)
        ax.plot([-0.15, 0.25], [0, 0], color=INK, lw=3.4, solid_capstyle="round")
        ax.plot([4.25, 4.65], [FINAL] * 2, color=INK, lw=3.4, solid_capstyle="round")
        ax.plot([2.02, 2.48], [levels[2]] * 2, color=ROD, lw=5, solid_capstyle="round", zorder=5)
        for at, base, top, color in ((1.25, 0, first, FIRST), (3.25, levels[2], levels[3], LAST)):
            ax.plot([at - 0.98, at + 0.12] if color == FIRST else [at - 0.75, at + 0.12], [base] * 2, color=color, lw=0.9, ls=(0, (3, 3)))
            ax.add_patch(Rectangle((at - 0.075, base), 0.15, top - base, fc=color, ec="none", alpha=0.85, zorder=2))
        ax.text(1.25, first + 0.12, "bind", color=FIRST, ha="center", va="bottom", fontsize=13)
        ax.text(3.25, levels[3] + 0.12, "remove", color=LAST, ha="center", va="bottom", fontsize=13)
        ax.text(2.25, levels[2] - 0.13, "bound", color=bfs.PURPLE_STRONG, ha="center", va="top", fontsize=13)
        ax.text(0.03, -0.14, "reactants", color=INK, ha="center", va="top", fontsize=12)
        ax.text(4.45, FINAL - 0.14, "products", color=INK, ha="center", va="top", fontsize=12)
        ax.set(xlim=(-0.45, 4.9), ylim=(-2.5, 1.85))
        ax.axis("off")
        fig.text(0.03, 0.945, "(a) energy along the two steps", fontsize=12.5, va="center", color=INK)
        ax = fig.add_axes([0.605, 0.17, 0.35, 0.71])
        a, b = barriers(grid)
        ax.plot(grid, -a, color=FIRST, lw=1.4, ls=(0, (4, 3)), alpha=0.55)
        ax.plot(grid, -b, color=LAST, lw=1.4, ls=(0, (4, 3)), alpha=0.55)
        seen = grid[(grid >= seen_lo - 1e-9) & (grid <= seen_hi + 1e-9)]
        for part, color in ((seen[seen <= 0], LAST), (seen[seen >= 0], FIRST)):
            if len(part):
                ax.plot(part, -np.maximum(*barriers(part)), color=color, lw=3.2, solid_capstyle="round", zorder=4)
        ax.plot([x, x], [0, -max(first, last)], color=slow, lw=9.5, alpha=0.85, solid_capstyle="butt", zorder=3)
        ax.plot(x, -max(first, last), "o", color=INK, ms=8, mec="white", mew=1.2, zorder=6)
        ax.axhline(0, color=bfs.SPINE, lw=0.9)
        ax.set(xlim=(lo - 0.06, hi + 0.06), ylim=(-2.15, 0.12), xticks=[lo, 0, hi], yticks=[])
        ax.set_xticklabels(["stronger", "$0$", "weaker"])
        bfs.clean_axes(ax)
        ax.margins(0)
        ax.set_xlabel("binding energy, relative to the best")
        ax.set_ylabel(r"$\ln r=-E_a/k_BT$")
        ax.text(-0.72, -0.36, "bind", color=FIRST, fontsize=12, ha="right", va="center", backgroundcolor="white", zorder=2) if x > -0.5 else None
        ax.text(0.62, -0.30, "remove", color=LAST, fontsize=12, ha="left", va="center", backgroundcolor="white", zorder=2) if x < 0.35 else None
        fig.text(0.60, 0.945, "(b) the slower step sets the rate", fontsize=12.5, va="center", color=INK)
        im = canvas(fig)
        plt.close(fig)
        return im

    path = lo + (hi - lo) * ease(np.linspace(0, 1, 47))
    path[np.argmin(np.abs(path))] = 0
    states = [(float(round(x, 4)), lo, float(round(x, 4))) for x in path]
    back = [(float(round(x, 4)), lo, hi) for x in path[::-1] if x > -1e-9][1:]
    states += back
    times = [80] * len(states)
    times[0], times[len(path) - 1], times[-1] = 1100, 900, 3800
    times[int(np.argmin(np.abs(path)))] = 1100
    finish("ec_volcano", frame, states, times, len(states) - 1)


# ---------------------------------------------------------------- rod

TOTAL, GAP, IDEAL = 4.92, 3.20, 2.46


def rod():
    peak, best = (TOTAL - GAP) / 2, (TOTAL - IDEAL) / 2
    assert abs(peak - 0.86) < 1e-9 and abs(best - 1.23) < 1e-9
    top = 1.72

    def frame(x, gap, seen, ideal):
        last, first = x, TOTAL - gap - x
        slow, color = (last, LAST) if last < first - 1e-9 else (first, FIRST) if first < last - 1e-9 else (last, INK)
        fig = figure(5.0)
        band(fig, 0.895, 0.09, rf"first step $\,+\,$ gap $\,+\,$ last step $\;=\;{first:.2f}+{gap:.2f}+{last:.2f}\;=\;4.92$ eV")
        # Both panels share the vertical scale, so a length on the left is the same length on the right.
        y0, h, low, high = 0.115, 0.75, -0.12, 5.06
        ax = fig.add_axes([0.075, y0, 0.40, h])
        w = 0.30
        for bottom, height, c in ((0, last, LAST), (last + gap, first, FIRST)):
            ax.add_patch(Rectangle((-w / 2, bottom), w, height, fc=c, ec="none", alpha=0.85))
        ax.add_patch(FancyBboxPatch((-w / 2 - 0.045 + 0.05, last + 0.05), w + 0.09 - 0.1, gap - 0.1, boxstyle="round,pad=0.05", mutation_aspect=1.0,
                                    fc=bfs.PURPLE_LIGHT, ec=ROD, lw=2.2, zorder=4))
        ax.text(0, last + gap / 2, rf"${gap:.2f}$", ha="center", va="center", fontsize=15, color=bfs.PURPLE_STRONG, zorder=5)
        for y, name in ((0, r"H$_2$O"), (last, r"$*$OH"), (last + gap, r"$*$OOH"), (TOTAL, r"O$_2$")):
            ax.plot([-0.34, 0.34], [y, y], color=INK, lw=1.3, zorder=3)
            at = {last: max(y, 0.27), last + gap: min(y, TOTAL - 0.27)}.get(y, y)     # keep neighboring names apart
            ax.text(-0.38, at, name, ha="right", va="center", fontsize=13, color=INK)
        for bottom, height, c, name in ((0, last, LAST, "last step"), (last + gap, first, FIRST, "first step")):
            if height > 0.13:
                ax.text(0.40, bottom + height / 2, rf"{name}: ${height:.2f}$", ha="left", va="center", fontsize=13, color=c)
        ax.set(xlim=(-0.85, 1.25), ylim=(low, high), xticks=[], yticks=range(6))
        bfs.clean_axes(ax)
        ax.margins(0)
        ax.set_ylim(low, high)
        ax.spines["bottom"].set_visible(False)
        ax.set_ylabel("free energy above water (eV)")
        ax = fig.add_axes([0.575, y0, 0.41, h])
        z = np.linspace(0, top, 400)
        short = lambda g: np.minimum(z, TOTAL - g - z)
        keep = lambda g: short(g) >= 0
        def tent(g, on, **k):
            for part, c in ((z <= (TOTAL - g) / 2, LAST), (z >= (TOTAL - g) / 2, FIRST)):
                m = part & keep(g) & on
                if m.any():
                    ax.plot(z[m], short(g)[m], color=c, solid_capstyle="round", **k)
        if ideal:
            tent(GAP, z >= 0, lw=1.6, ls=(0, (3, 2.5)), alpha=0.6)
            tent(gap, z >= 0, lw=3.0)
        else:
            tent(GAP, z <= seen, lw=3.0)
        ax.plot([x, x], [0, slow], color=color, lw=13, alpha=0.85, solid_capstyle="butt", zorder=3)
        ax.plot(x, slow, "o", color=INK, ms=8, mec="white", mew=1.2, zorder=6)
        ax.axhline(0, color=bfs.SPINE, lw=0.9, zorder=0)
        ax.set(xlim=(-0.04, top + 0.03), ylim=(low, high), yticks=[])
        bfs.clean_axes(ax)
        ax.margins(0)
        ax.set(xlim=(-0.04, top + 0.03), ylim=(low, high))
        ax.spines["left"].set_visible(False)
        ax.spines["bottom"].set_visible(False)
        ticks = [0, peak, best] if ideal else [0, peak, top]
        ax.set_xticks(ticks, [f"${t:.2f}$" if t else "$0$" for t in ticks])
        ax.set_xlabel(r"last step, $\Delta G_{*\mathrm{OH}}$ (eV)")
        ax.text(0.5, 0.92, "the shorter end", transform=ax.transAxes, fontsize=13.5, color=INK, ha="center", va="center")
        ax.text(0.5, 0.855, r"limits the voltage", transform=ax.transAxes, fontsize=13.5, color=INK, ha="center", va="center")
        ax.text(0.5, 0.745, rf"$eU_L\le {slow:.2f}$ eV", transform=ax.transAxes, fontsize=16, color=color, ha="center", va="center")
        if ideal and gap < IDEAL + 1e-6:
            ax.plot([peak, 1.60], [peak, peak], color=MUTE, lw=0.9, ls=(0, (3, 3)), zorder=1)
            ax.plot([best, 1.60], [best, best], color=MUTE, lw=0.9, ls=(0, (3, 3)), zorder=1)
            ax.annotate("", (1.57, best), (1.57, peak), arrowprops=dict(BAR, color=INK))
            ax.text(1.57, best + 0.11, "$0.37$", ha="center", va="bottom", fontsize=13, color=INK)
        im = canvas(fig)
        plt.close(fig)
        return im

    r = lambda v: float(round(v, 4))
    sweep = [r(0.10 + (top - 0.20) * v) for v in ease(np.linspace(0, 1, 44))]
    sweep[int(np.argmin(np.abs(np.array(sweep) - peak)))] = peak
    states, times = [(x, GAP, x, False) for x in sweep], [80] * 44
    times[0], times[sweep.index(peak)], times[-1] = 1200, 1200, 700
    home = [r(sweep[-1] + (peak - sweep[-1]) * v) for v in ease(np.linspace(0, 1, 16))[1:]]
    states += [(x, GAP, top, False) for x in home]
    times += [70] * 14 + [2200]
    rest = len(states) - 1
    for v in ease(np.linspace(0, 1, 22)):
        g = r(GAP + (IDEAL - GAP) * v)
        states.append((r((TOTAL - g) / 2), g, top, True))
        times.append(80)
    times[-1] = 4200
    print("rod: rest frame", rest, "of", len(states))
    finish("ec_rod", frame, states, times, rest if "--rest" in sys.argv else len(states) - 1)


if __name__ == "__main__":
    for name in [a for a in sys.argv[1:] if a[0] != "-"] or ["volcano", "rod"]:
        globals()[name]()
