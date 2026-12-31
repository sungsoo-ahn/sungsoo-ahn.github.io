"""Generate the ticket, policy, flow, and training-objective figures of the GFlowNet post.

    uv run python scripts/generate_gflownet_flow_figures.py [tree soft seven abstract forward backward flows cuts split tb db subtb replay] [--stills]

--stills skips the animations and writes only their still images.

All numbers come from the seven-ticket example. The layout of the tb and db figures follows
the example slides of Sungsoo Ahn's KAIST talk on GFlowNets (June 2024). Needs LaTeX (usetex).
Colors: purple shades for trajectories through s1, teal shades for trajectories through s2.
"""

from fractions import Fraction as Fr
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle

import blog_figure_style as bfs
from generate_fokker_planck_figures import OUT, animate, canvas

INK, MUTE, PALE = bfs.TEXT, bfs.MUTED, "#D5CCE0"
# tau_1 ... tau_4 in the order in which they are stacked from top to bottom.
SHADES = ["#5B3A8C", "#9B7BF2", "#3FB3A9", "#0F665F"]
PATHS = [("s1", "x1"), ("s1", "x2"), ("s2", "x2"), ("s2", "x3")]
L = 1.35  # horizontal length of one step
POS = dict(s0=(0, 0), s1=(L, 0.72), s2=(L, -0.72), x1=(2 * L, 1.3), x2=(2 * L, 0), x3=(2 * L, -1.3))
EDGES = [("s0", "s1"), ("s0", "s2"), ("s1", "x1"), ("s1", "x2"), ("s2", "x2"), ("s2", "x3")]
WEIGHT = dict(x1=4, x2=2, x3=1)
NAME = {k: rf"${k[0]}_{k[1]}$" for k in POS}
R = 0.155
STILLS = "--stills" in sys.argv


def model(share):
    """Trajectory, edge and state flows when p_B(s1 | x2) = share."""
    traj = [4, 2 * share, 2 * (1 - share), 1]
    edge = {e: 0 for e in EDGES}
    state = {s: 0 for s in POS}
    for (mid, end), f in zip(PATHS, traj):
        edge["s0", mid] += f
        edge[mid, end] += f
        for s in ("s0", mid, end):
            state[s] += f
    assert state["s0"] == 7 and all(state[x] == w for x, w in WEIGHT.items())
    return traj, edge, state


HALF = Fr(1, 2)
TRAJ, EDGE, STATE = model(HALF)
P_F = {e: Fr(EDGE[e], STATE[e[0]]) for e in EDGES}
P_B = {e: Fr(EDGE[e], STATE[e[1]]) for e in EDGES}
assert [P_F[e] for e in EDGES] == [Fr(5, 7), Fr(2, 7), Fr(4, 5), Fr(1, 5), Fr(1, 2), Fr(1, 2)]


def tex(v):
    v = Fr(v)
    return str(v.numerator) if v.denominator == 1 else rf"{v.numerator}/{v.denominator}"


def panel(fig, box, xlim=(-0.3, 3.5), ylim=(-1.55, 1.55)):
    ax = fig.add_axes(box)
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    return ax


def node(ax, s, text=None, color=INK, r=R, size=13, fill=None, z=8):
    x, y = POS[s]
    fill = fill or (color if s == "s0" else "white")
    ax.add_patch(Circle((x, y), r, fc=fill, ec=color, lw=1.7, zorder=z))
    ax.text(x, y - 0.005, NAME[s] if text is None else text, ha="center", va="center", fontsize=size,
            color="white" if fill == color else color, zorder=z + 1)


def edge_arrow(ax, a, b, color=INK, lw=1.7, shift=0.0, gap=R + 0.035, z=4):
    """Straight arrow from a to b, optionally moved sideways by shift."""
    p, q = np.array(POS[a], float), np.array(POS[b], float)
    d = (q - p) / np.linalg.norm(q - p)
    side = np.array([-d[1], d[0]]) * shift
    ax.add_patch(FancyArrowPatch(p + gap * d + side, q - gap * d + side, arrowstyle="-|>,head_length=5,head_width=2.6",
                                 lw=lw, color=color, shrinkA=0, shrinkB=0, mutation_scale=1.15, zorder=z))


def edge_label(ax, e, text, color=INK, size=13, away=0.2, sign=None):
    p, q = np.array(POS[e[0]], float), np.array(POS[e[1]], float)
    d = (q - p) / np.linalg.norm(q - p)
    n = np.array([-d[1], d[0]])
    sign = sign or (1 if e in (("s0", "s1"), ("s1", "x1"), ("s1", "x2")) else -1)
    away = away + 0.028 * len(text.strip("$")) - 0.03  # wide labels need more room beside a slope
    x, y = (p + q) / 2 + sign * away * n
    ax.text(x, y, text, ha="center", va="center", fontsize=size, color=color, zorder=6)


def policy(ax, probs, backward, texts, lit=()):
    for e in EDGES:
        color = SHADES[1] if e in lit else INK
        edge_arrow(ax, *(e[::-1] if backward else e), color=color, lw=2.6 if e in lit else 1.6)
        edge_label(ax, e, f"${tex(probs[e])}$", color=bfs.PURPLE_STRONG if e in lit else INK)
    for s in POS:
        node(ax, s, texts.get(s))


def flow_arrows(ax, backward, symbol):
    """Colored arrows along the four trajectories, as in the slides."""
    for e in EDGES:
        edge_arrow(ax, *(e[::-1] if backward else e), color=PALE, lw=1.4)
    for s in POS:
        node(ax, s, "")
    routes = [((0.05, 0.36), (2 * L - 0.27, 1.42), 0.0), ((0.25, 0.05), (2 * L - 0.25, 0.05), -0.33),
              ((0.25, -0.05), (2 * L - 0.25, -0.05), 0.33), ((0.05, -0.36), (2 * L - 0.27, -1.42), 0.0)]
    where = [(1.02, 1.17), (2.52, 0.47), (2.52, -0.47), (1.02, -1.17)]
    for i, ((a, b, bend), (x, y)) in enumerate(zip(routes, where)):
        a, b, bend = (b, a, -bend) if backward else (a, b, bend)
        ax.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={bend}", lw=2.5, color=SHADES[i], zorder=7,
                                     arrowstyle="-|>,head_length=5,head_width=2.6", shrinkA=0, shrinkB=0))
        ax.text(x, y, rf"${symbol}(\tau_{i + 1})={tex(TRAJ[i])}$", color=SHADES[i], fontsize=12.5,
                ha="left" if i in (1, 2) else "right", va="center", zorder=9)


def band(fig, y, h, lines):
    fig.patches.append(Rectangle((0.012, y), 0.976, h, transform=fig.transFigure, fc=bfs.PURPLE_SOFT, ec="none", zorder=-1))
    for k, line in enumerate(lines):
        fig.text(0.5, y + h * (1 - (k + 0.5) / len(lines)), line, ha="center", va="center", fontsize=13.5, color=INK)


def write(fig, name):
    fig.savefig(OUT / "gflownet" / f"fig_{name}.svg", facecolor="white")
    fig.savefig(OUT / "gflownet" / f"fig_{name}.png", facecolor="white", dpi=200)
    plt.close(fig)


def grid(height, titles, y=(0.545, 0.075), h=0.40, title_gap=0.022):
    fig = plt.figure(figsize=(7, height), dpi=230, facecolor="white")
    axes = []
    for k, title in enumerate(titles):
        box = [0.01 + 0.5 * (k % 2), y[k // 2], 0.48, h]
        axes.append(panel(fig, box))
        fig.text(0.02 + 0.5 * (k % 2), y[k // 2] + h + title_gap, title, fontsize=13, va="center", color=INK)
    return fig, axes


# ---------------------------------------------------------------- objectives

LIT = [("s0", "s1"), ("s1", "x2")]


def tb():
    fig, ax = grid(6.5, [r"(a) backward policy $p_{\mathrm{B}}$ and $w(x)$",
                         r"(b) backward flow $w(x)\,p_{\mathrm{B}}(\tau\mid x)$",
                         r"(c) forward policy $p_{\mathrm{F}}$ and $Z_\theta$",
                         r"(d) forward flow $Z_\theta\,p_{\mathrm{F}}(\tau)$"], y=(0.57, 0.145), h=0.365)
    policy(ax[0], P_B, True, {x: f"${w}$" for x, w in WEIGHT.items()}, LIT)
    flow_arrows(ax[1], True, r"f_{\mathrm{B}}")
    policy(ax[2], P_F, False, {"s0": "$7$"}, LIT)
    flow_arrows(ax[3], False, r"f_{\mathrm{F}}")
    band(fig, 0.012, 0.105, [
        r"TB on $\tau_2$:\quad $Z_\theta\,p_{\mathrm{F}}(s_1\mid s_0)\,p_{\mathrm{F}}(x_2\mid s_1)\;=\;"
        r"w(x_2)\,p_{\mathrm{B}}(s_1\mid x_2)\,p_{\mathrm{B}}(s_0\mid s_1)$",
        r"$7\times 5/7\times 1/5\;=\;1\;=\;2\times 1/2\times 1$"])
    write(fig, "trajectory_balance")


def fade(ax, keep_nodes, texts):
    """The whole graph in the background, with the active states drawn normally."""
    for e in EDGES:
        p, q = POS[e[0]], POS[e[1]]
        ax.plot([p[0], q[0]], [p[1], q[1]], color=PALE, lw=1.3, zorder=1)
    for s in POS:
        if s in keep_nodes:
            node(ax, s, texts.get(s, ""))
        else:
            node(ax, s, "", color=PALE, fill="white")


def both_ways(ax, e, size=13):
    """Forward arrow with p_F above the edge, backward arrow with p_B below it."""
    edge_arrow(ax, *e, color=SHADES[1], lw=2.4, shift=0.045)
    edge_arrow(ax, *e[::-1], color=bfs.AMBER, lw=2.4, shift=0.045)
    edge_label(ax, e, f"${tex(P_F[e])}$", SHADES[0], size, away=0.24, sign=1)
    edge_label(ax, e, f"${tex(P_B[e])}$", bfs.AMBER, size, away=0.24, sign=-1)


def db():
    fig, ax = grid(6.5, [r"(a) backward policy $p_{\mathrm{B}}$", r"(b) forward policy $p_{\mathrm{F}}$",
                         r"(c) state flow $f_\theta(s)$", r"(d) DB looks at one edge"], y=(0.57, 0.145), h=0.365)
    e = ("s1", "x2")
    policy(ax[0], P_B, True, {}, [e])
    policy(ax[1], P_F, False, {}, [e])
    for a in EDGES:
        edge_arrow(ax[2], *a, color=PALE, lw=1.4)
    for s, (x, y) in POS.items():
        node(ax[2], s, f"${tex(STATE[s])}$")
        ax[2].text(x + (0 if s[0] == "s" else 0.25), y + (0.27 if s != "s2" else -0.28) * (s[0] == "s"), NAME[s],
                   ha="center" if s[0] == "s" else "left", va="center", fontsize=12.5, color=MUTE)
    fade(ax[3], e, {s: f"${tex(STATE[s])}$" for s in e})
    both_ways(ax[3], e)
    ax[3].text(L, 1.02, r"$f_\theta(s_1)$", ha="center", va="center", fontsize=12.5, color=MUTE)
    ax[3].text(2 * L + 0.24, 0, r"$f_\theta(x_2)$", ha="left", va="center", fontsize=12.5, color=MUTE)
    band(fig, 0.012, 0.105, [
        r"DB on $s_1\to x_2$:\quad $f_\theta(s_1)\,p_{\mathrm{F}}(x_2\mid s_1)\;=\;f_\theta(x_2)\,p_{\mathrm{B}}(s_1\mid x_2)$",
        r"$5\times 1/5\;=\;1\;=\;2\times 1/2$"])
    write(fig, "detailed_balance")


def subtb():
    fig, ax = grid(6.5, [r"(a) first edge of $\tau_2$, as in DB", r"(b) second edge of $\tau_2$, as in DB",
                         r"(c) both edges of $\tau_2$, as in TB", r"(d) a path with four edges"],
                   y=(0.60, 0.115), h=0.345, title_gap=0.03)
    cases = [(LIT[:1], r"$7\times 5/7\;=\;5\times 1$"), (LIT[1:], r"$5\times 1/5\;=\;2\times 1/2$"),
             (LIT, r"$7\times 5/7\times 1/5\;=\;2\times 1/2\times 1$")]
    for k, (edges, line) in enumerate(cases):
        ends = {edges[0][0], edges[-1][1]}
        active = {s for e in edges for s in e}
        fade(ax[k], active, {s: f"${tex(STATE[s])}$" for s in ends})
        for e in edges:
            both_ways(ax[k], e)
        fig.text(0.25 + 0.5 * (k % 2), (0.575, 0.09)[k // 2], line, ha="center", va="center", fontsize=13.5)
    a = ax[3]
    a.set(xlim=(-0.35, 5.0), ylim=(-3.7, 1.3))
    a.set_aspect("auto")
    for i in range(4):
        a.annotate("", (i + 0.80, 0.55), (i + 0.20, 0.55), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.6, shrinkA=0, shrinkB=0))
    for i in range(5):
        a.plot(i, 0.55, "o", ms=19, mfc=INK if i == 0 else "white", mec=INK, mew=1.6, zorder=5)
        a.text(i, 0.53, {0: "$s_0$", 4: "$x$"}.get(i, ""), ha="center", va="center", fontsize=12,
               color="white" if i == 0 else INK, zorder=6)
    y = -0.25
    for length in range(1, 5):
        for i in range(5 - length):
            # Segments of equal length that overlap go on separate rows.
            row = y - 0.36 * (i % length if length < 4 else 0)
            a.plot([i + 0.07, i + length - 0.07], [row, row], color=INK if length in (1, 4) else bfs.NEUTRAL, lw=3.2, solid_capstyle="round")
        if length in (1, 4):
            a.text(4.2, y, {1: "DB", 4: "TB"}[length], ha="left", va="center", fontsize=13, color=INK)
        y -= 0.36 * min(length, 5 - length) + 0.22
    fig.text(0.75, 0.09, "ten segments", ha="center", va="center", fontsize=13, color=INK)
    band(fig, 0.008, 0.052, [r"SubTB adds up the losses of all segments of the path"])
    write(fig, "subtrajectory_balance")


# ---------------------------------------------------------------- animations

UNIT = 0.052  # width of one ticket in data units


def ease(t):
    return t * t * (3 - 2 * t)


def center(a, b, t):
    """Height of the smooth curve from state a to state b, and its slope."""
    rise = POS[b][1] - POS[a][1]
    return POS[a][1] + rise * ease(t), rise * 6 * t * (1 - t) / L


def ribbon(i, traj, lo=0.0):
    """Middle and half width of trajectory i, stacked beside the others that share its edges."""
    mid, end = PATHS[i]

    def offset(members):
        above = sum(traj[j] for j in members if j < i)
        return (sum(traj[j] for j in members) / 2 - above - traj[i] / 2) * UNIT

    stops = [("s0", range(4)), (mid, [j for j in range(4) if PATHS[j][0] == mid]),
             (end, [j for j in range(4) if PATHS[j][1] == end])]
    xs, ys, halves = [], [], []
    for k in (0, 1):
        t = np.linspace(0, 1, 90)
        y, slope = center(stops[k][0], stops[k + 1][0], t)
        stretch = np.hypot(1, slope)  # keeps the width constant across the slope
        shift = offset(stops[k][1]) + (offset(stops[k + 1][1]) - offset(stops[k][1])) * ease(t)
        xs.append(k + t)
        ys.append(y + shift * stretch)
        halves.append(UNIT * float(traj[i]) / 2 * stretch)
    x, y, half = map(np.concatenate, (xs, ys, halves))
    keep = x >= lo - 1e-9
    return L * x[keep], y[keep], half[keep]


def draw_flow(ax, i, traj, front=0.0, strands=False):
    if traj[i] < 1e-6:
        return
    x, y, half = ribbon(i, traj, front)
    ax.add_patch(Polygon(np.r_[np.c_[x, y + half], np.c_[x, y - half][::-1]], fc=SHADES[i], ec="none", zorder=3))
    if strands:
        for k in range(1, int(traj[i])):
            ax.plot(x, y + half * (2 * k / traj[i] - 1), color="white", lw=0.9, zorder=4)


def flows():
    terms = [r"4\times 1\times 1", r"2\times \frac12\times 1", r"2\times \frac12\times 1", r"1\times 1\times 1"]
    pair = [(r"x_1", "s_1"), (r"x_2", "s_1"), (r"x_2", "s_2"), (r"x_3", "s_2")]
    traj = [4, 1, 1, 1]

    def frame(done, current=None, front=2.0, final=False):
        fig = plt.figure(figsize=(7, 4.25), dpi=170, facecolor="white")
        ax = panel(fig, [0.0, 0.01, 0.66, 0.80], xlim=(-0.3, 3.1), ylim=(-1.58, 1.62))
        shown = list(range(done)) + ([current] if current is not None else [])
        used = {e for i in range(done) for e in (("s0", PATHS[i][0]), PATHS[i])}
        for e in EDGES:
            if e not in used:
                t = np.linspace(0, 1, 60)
                ax.plot(POS[e[0]][0] + L * t, center(*e, t)[0], color=bfs.GRID, lw=1.6, zorder=1)
        for i in shown:
            draw_flow(ax, i, traj, front if i == current else 0.0, strands=True)
        count = {s: 0 for s in POS}
        for i in shown:
            for s in ("s0", *PATHS[i]):
                if i != current or L * front <= POS[s][0] + 0.02:
                    count[s] += traj[i]
        for s, (x, y) in POS.items():
            text = WEIGHT[s] if s[0] == "x" else count[s]
            node(ax, s, f"${text}$", r=0.19, size=14, fill="white")
            dx, dy = (0, 0.33) if s in ("s0", "s1") else (0, -0.33) if s == "s2" else (0.3, 0)
            ax.text(x + dx, y + dy, NAME[s], ha="center", va="center", fontsize=13, color=MUTE, zorder=9)
        if final:
            for e, (x, y) in {EDGES[0]: (0.57, 0.66), EDGES[1]: (0.57, -0.60), EDGES[2]: (1.95, 1.30),
                              EDGES[3]: (2.17, 0.52), EDGES[4]: (2.17, -0.52), EDGES[5]: (1.95, -1.22)}.items():
                ax.text(x, y, f"${EDGE[e]}$", fontsize=13.5, ha="center", va="center", color=INK, zorder=9)
        band(fig, 0.855, 0.125, [r"tickets on a trajectory:\quad $f_{\mathrm{B}}(\tau)\;=\;w(x)\;p_{\mathrm{B}}(\tau\mid x)$"])
        for i in range(4):
            y = 0.70 - 0.135 * i
            on = i in shown
            color = SHADES[i] if on else PALE
            x_, s_ = pair[i]
            fig.text(0.675, y, rf"$\tau_{i + 1}:\; s_0\leftarrow {s_}\leftarrow {x_}$", fontsize=12.5, color=color, va="center")
            if on:
                fig.text(0.675, y - 0.058, rf"$f_{{\mathrm{{B}}}}(\tau_{i + 1})={terms[i]}={traj[i]}$", fontsize=12.5, color=color, va="center")
        if final:
            fig.text(0.675, 0.12, r"$4+1+1+1\;=\;7\;=\;Z$", fontsize=12.5, color=INK, va="center")
        im = canvas(fig)
        plt.close(fig)
        return im

    if STILLS:
        return frame(4, final=True).save(OUT / "gfn_flows-still.webp", quality=88)
    frames, times = [frame(0)], [900]
    for i in range(4):
        for front in np.linspace(1.86, 0.0, 15):
            frames.append(frame(i, i, front))
            times.append(70)
        times[-1] = 1300
    frames.append(frame(4, final=True))
    times.append(4500)
    animate("gfn_flows", frames, times, len(frames) - 1, whole=True)


def split():
    def frame(share):
        traj, edge, state = model(share)
        fig = plt.figure(figsize=(7, 4.6), dpi=170, facecolor="white")
        band(fig, 0.875, 0.11, [
            rf"tickets of $x_2$:\quad $2\,p_{{\mathrm{{B}}}}(s_1\mid x_2)+2\,p_{{\mathrm{{B}}}}(s_2\mid x_2)"
            rf"\;=\;{traj[1]:.2f}+{traj[2]:.2f}\;=\;2$"])
        ax = panel(fig, [0.0, 0.175, 0.60, 0.68], xlim=(-0.3, 3.1), ylim=(-1.58, 1.62))
        for i in range(4):
            draw_flow(ax, i, traj)
        for s, (x, y) in POS.items():
            node(ax, s, r=0.185, fill="white")
        for text, x, y in [(edge["s0", "s1"], 0.54, 0.68), (edge["s0", "s2"], 0.54, -0.64)]:
            ax.text(x, y, f"${text:.1f}$", ha="center", va="center", fontsize=13)
        for x, w in WEIGHT.items():
            ax.text(POS[x][0] + 0.3, POS[x][1], f"${w}$", ha="center", va="center", fontsize=13)
        # Slider for the backward policy.
        ax = fig.add_axes([0.05, 0.03, 0.5, 0.13])
        ax.set(xlim=(-0.05, 1.05), ylim=(-1, 1))
        ax.axis("off")
        ax.plot([0, 1], [-0.35, -0.35], color=PALE, lw=4, solid_capstyle="round")
        ax.plot(share, -0.35, "o", ms=12, color=INK)
        ax.text(0, -0.05, "$0$", ha="center", va="bottom", fontsize=12, color=MUTE)
        ax.text(1, -0.05, "$1$", ha="center", va="bottom", fontsize=12, color=MUTE)
        ax.text(0.5, 0.15, rf"$p_{{\mathrm{{B}}}}(s_1\mid x_2)={share:.2f}$", ha="center", va="bottom", fontsize=13)
        for box, title, labels, stacks in [
            ([0.665, 0.53, 0.32, 0.25], "each trajectory: changes", [rf"$\tau_{i}$" for i in (1, 2, 3, 4)], [[0], [1], [2], [3]]),
            ([0.665, 0.10, 0.32, 0.25], "each object: stays fixed", [r"$x_1$", r"$x_2$", r"$x_3$"], [[0], [2, 1], [3]])]:
            ax = fig.add_axes(box)
            for k, members in enumerate(stacks):
                base = 0
                for i in members:
                    ax.bar(k, traj[i], bottom=base, width=0.62, color=SHADES[i], lw=0)
                    base += traj[i]
                label = f"{base:.2f}".rstrip("0").rstrip(".") if len(stacks) == 3 else f"{base:.1f}" if k in (1, 2) else f"{base}"
                ax.text(k, base + 0.15, f"${label}$", ha="center", va="bottom", fontsize=12.5)
            ax.set(xlim=(-0.6, len(stacks) - 0.4), ylim=(0, 4.9), yticks=[], xticks=range(len(stacks)))
            ax.set_xticklabels(labels, fontsize=13)
            ax.tick_params(length=0)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(bfs.SPINE)
            fig.text(box[0], box[1] + box[3] + 0.035, title, fontsize=13, va="center", color=INK)
        im = canvas(fig)
        plt.close(fig)
        return im

    if STILLS:
        return frame(0.75).save(OUT / "gfn_split-still.webp", quality=88)
    down = [1 - ease(t) for t in np.linspace(0, 1, 41)]
    shares = down + down[-2:0:-1]
    frames = {s: frame(float(s)) for s in down}
    times = [1500 if s in (0, 1) else 1100 if abs(s - 0.5) < 1e-9 else 75 for s in shares]
    animate("gfn_split", [frames[s] for s in shares], times, int(np.argmin(np.abs(np.array(shares) - 0.75))), whole=True)



# ---------------------------------------------------------------- Part I: the ticket example

LETTER = {**NAME, "s1": "A", "s2": "B"}


def tickets(traj, height=3.86):
    """The ticket graph of Part I. Red marks an object that receives more than its weight."""
    fig = plt.figure(figsize=(7, height), dpi=170, facecolor="white")
    ax = panel(fig, [0.0, 0.0, 1.0, 1.0], xlim=(-1.0, 5.05), ylim=(-1.54, 1.80))
    for i in range(4):
        draw_flow(ax, i, traj, strands=abs(traj[i] - round(traj[i])) < 1e-6)
    show = lambda v: f"{v:.1f}".rstrip("0").rstrip(".") if v else "0"
    at = {("s0", "s1"): (0.56, 0.72), ("s0", "s2"): (0.56, -0.66), ("s1", "x1"): (1.95, 1.32), ("s1", "x2"): (2.17, 0.54),
          ("s2", "x2"): (2.17, -0.54), ("s2", "x3"): (1.95, -1.24)}
    edge = {e: 0 for e in EDGES}
    for (mid, end), v in zip(PATHS, traj):
        edge["s0", mid] += v
        edge[mid, end] += v
    for e, (x, y) in at.items():
        if edge[e] > 1e-6:
            ax.text(x, y, f"${show(edge[e])}$", fontsize=14, ha="center", va="center", color=SHADES[0] if "s1" in e else SHADES[3])
    for s in POS:
        node(ax, s, f"${show(sum(traj))}$" if s == "s0" else LETTER[s], r=0.24 if s == "s0" else 0.19, size=14, fill="white")
    ax.text(2 * L + 0.42, 1.66, "arriving", fontsize=12, color=MUTE, ha="left", va="center")
    ax.text(2 * L + 1.32, 1.66, "weight", fontsize=12, color=MUTE, ha="left", va="center")
    for x, members in (("x1", [0]), ("x2", [1, 2]), ("x3", [3])):
        got = sum(traj[i] for i in members)
        ax.text(2 * L + 0.72, POS[x][1], f"${show(got)}$", fontsize=16, ha="center", va="center",
                color=INK if abs(got - WEIGHT[x]) < 1e-6 else "#C23D60")
        ax.text(2 * L + 1.60, POS[x][1], f"${WEIGHT[x]}$", fontsize=16, ha="center", va="center", color=MUTE)
    return fig


TREE, SOFT, SPLIT = [4, 2, 0, 1], [4, 2, 2, 1], [4, 1, 1, 1]


def tree():
    fig = tickets(TREE)
    fig.savefig(OUT / "gfn_tree.svg", facecolor="white")
    plt.close(fig)


def between(name, start, end, hold):
    """The same graph while the number of tickets on each route changes."""
    def frame(t):
        fig = tickets([a + (b - a) * t for a, b in zip(start, end)])
        im = canvas(fig)
        plt.close(fig)
        return im
    if STILLS:
        return frame(1).save(OUT / f"{name}-still.webp", quality=88)
    ts = list(np.unique(np.round([ease(t) for t in np.linspace(0, 1, 15)], 3)))
    animate(name, [frame(t) for t in ts], [1600] + [80] * (len(ts) - 2) + [hold], len(ts) - 1, whole=True)


def soft():
    between("gfn_soft", TREE, SOFT, 4000)


def seven():
    between("gfn_seven", SOFT, SPLIT, 4000)


# ---------------------------------------------------------------- Part II: the graph and the square of tickets

def abstract():
    fig = plt.figure(figsize=(7, 3.0), dpi=230, facecolor="white")
    ax = panel(fig, [0, 0, 1, 1], xlim=(-0.95, 4.75), ylim=(-1.6, 1.85))
    for e in EDGES:
        lit = e in (("s0", "s1"), ("s1", "x2"), ("s0", "s2"), ("s2", "x2"))
        edge_arrow(ax, *e, color=(SHADES[1] if "s1" in e else SHADES[2]) if lit else bfs.NEUTRAL, lw=2.4 if lit else 1.7)
    for s in POS:
        node(ax, s, r=0.19, size=14)
    for x, title in ((0, "start"), (L, "first choice"), (2 * L, "object")):
        ax.text(x, 1.72, title, ha="center", va="center", fontsize=13, color=MUTE)
    for s, name, dx, dy, ha in (("s0", "benzene", -0.27, 0, "right"), ("s1", "phenol", 0, 0.34, "center"), ("s2", "toluene", 0, -0.36, "center"),
                                ("x1", "hydroquinone", 0.3, 0, "left"), ("x2", "p-cresol", 0.3, 0, "left"), ("x3", "p-xylene", 0.3, 0, "left")):
        ax.text(POS[s][0] + dx, POS[s][1] + dy, name, ha=ha, va="center", fontsize=13, color=MUTE)
    write(fig, "dag_abstract")


# One tile per ticket: (trajectory, x, y, width, height) in the unit square, for the two ways of cutting it.
BY_CHOICE = [(0, 0, 1 - (k + 1) / 5, 5 / 7, 1 / 5) for k in range(4)] + [(1, 0, 0, 5 / 7, 1 / 5), (2, 5 / 7, 0, 2 / 7, 1 / 2), (3, 5 / 7, 1 / 2, 2 / 7, 1 / 2)]
BY_OBJECT = [(0, 0, 1 - (k + 1) / 7, 1, 1 / 7) for k in range(4)] + [(1, 0, 0, 1 / 2, 2 / 7), (2, 1 / 2, 0, 1 / 2, 2 / 7), (3, 0, 2 / 7, 1, 1 / 7)]
assert all(abs(t[3] * t[4] - 1 / 7) < 1e-12 for t in BY_CHOICE + BY_OBJECT)


def square(fig, box, tiles, lit=range(4), labels=True, xlim=(-0.24, 1.2), ylim=(-0.2, 1.24)):
    ax = fig.add_axes(box)
    ax.set(xlim=xlim, ylim=ylim)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, x, y, w, h in tiles:
        on = i in lit
        ax.add_patch(Rectangle((x, y), w, h, fc=SHADES[i] if on else "#ECE7F2", ec="white", lw=1.8, zorder=3))
        if labels and on:
            ax.text(x + w / 2, y + h / 2, r"$1/7$", ha="center", va="center", fontsize=13, color="white", zorder=4)
    return ax


def side(ax, a, b, text, where, color=INK):
    """A measured length along the bottom, top, left or right of the square."""
    gap = 0.035
    if where in ("bottom", "top"):
        y = -gap if where == "bottom" else 1 + gap
        ax.plot([a + 0.008, b - 0.008], [y, y], color=color, lw=1.6)
        ax.text((a + b) / 2, y + (-0.03 if where == "bottom" else 0.03), text, ha="center", va="top" if where == "bottom" else "bottom", fontsize=13, color=color)
    else:
        x = -gap if where == "left" else 1 + gap
        ax.plot([x, x], [a + 0.008, b - 0.008], color=color, lw=1.6)
        ax.text(x + (-0.03 if where == "left" else 0.03), (a + b) / 2, text, ha="right" if where == "left" else "left", va="center", fontsize=13, color=color)


def routes(ax, probs, backward):
    """The graph with the two routes to x2 in color and everything else pale."""
    for e in EDGES:
        lit = "x1" not in e and "x3" not in e
        color = (SHADES[1] if "s1" in e else SHADES[2]) if lit else PALE
        edge_arrow(ax, *(e[::-1] if backward else e), color=color, lw=2.8 if lit else 1.5)
        if lit:
            edge_label(ax, e, f"${tex(probs[e])}$", color=SHADES[0] if "s1" in e else SHADES[3], size=14)
    start = "x2" if backward else "s0"
    for s in POS:
        pale = s in ("x1", "x3")
        node(ax, s, r=0.175, color=MUTE if pale else INK, fill=INK if s == start else "white")


def two_views(name, probs, backward, tiles, line, titles):
    fig = plt.figure(figsize=(7, 3.75), dpi=230, facecolor="white")
    ax = panel(fig, [0.0, 0.13, 0.55, 0.77], xlim=(-0.3, 3.0), ylim=(-1.55, 1.55))
    routes(ax, probs, backward)
    ax = square(fig, [0.555, 0.135, 0.44, 0.80], tiles, lit=(1, 2))
    fig.text(0.02, 0.95, titles[0], fontsize=13, va="center", color=INK)
    fig.text(0.575, 0.95, titles[1], fontsize=13, va="center", color=INK)
    band(fig, 0.012, 0.10, [line])
    return fig, ax


def forward():
    fig, ax = two_views("forward_policy", P_F, False, BY_CHOICE,
                        r"$p_{\mathrm{F}}(x_2)\;=\;\frac57\times\frac15\;+\;\frac27\times\frac12\;=\;\frac17+\frac17\;=\;\frac27$",
                        ("(a) two routes to $x_2$", "(b) cut by the first choice"))
    side(ax, 0, 5 / 7, r"$s_1$: $5/7$", "bottom", SHADES[0])
    side(ax, 5 / 7, 1, r"$s_2$: $2/7$", "bottom", SHADES[3])
    side(ax, 1 / 5, 1, r"$4/5$", "left", MUTE)
    side(ax, 0, 1 / 5, r"$1/5$", "left", SHADES[0])
    side(ax, 0, 1 / 2, r"$1/2$", "right", SHADES[3])
    side(ax, 1 / 2, 1, r"$1/2$", "right", MUTE)
    for x, y, s in ((5 / 14, 0.7, "$x_1$"), (6 / 7, 0.75, "$x_3$")):
        ax.text(x, y, s, fontsize=14, color=MUTE, ha="center", va="center", zorder=5)
    write(fig, "forward_policy")


def backward():
    fig, ax = two_views("backward_policy", P_B, True, BY_OBJECT,
                        r"history of $x_2$:\quad via $s_1$: $\;\frac12\times 1=\frac12$\qquad via $s_2$: $\;\frac12\times 1=\frac12$",
                        ("(a) two histories of $x_2$", "(b) cut by the object"))
    side(ax, 3 / 7, 1, r"$x_1$: $4/7$", "left", MUTE)
    side(ax, 2 / 7, 3 / 7, r"$x_3$: $1/7$", "left", MUTE)
    side(ax, 0, 2 / 7, r"$x_2$: $2/7$", "left", INK)
    side(ax, 0, 1 / 2, r"$s_1$: $1/2$", "bottom", SHADES[0])
    side(ax, 1 / 2, 1, r"$s_2$: $1/2$", "bottom", SHADES[3])
    write(fig, "backward_policy")


def cuts():
    """The seven tiles move from one cut to the other. Their areas stay equal all the way."""
    def frame(t):
        tiles = []
        for (i, x, y, w, h), (_, u, v, p, q) in zip(BY_OBJECT, BY_CHOICE):
            width = w * (p / w) ** t
            high = 1 / 7 / width
            cx, cy = x + w / 2 + (u + p / 2 - x - w / 2) * t, y + h / 2 + (v + q / 2 - y - h / 2) * t
            if i > 1:                       # swing out to the right so that the tiles pass each other
                cx += 0.42 * np.sin(np.pi * t)
                cy = y + h / 2 + (v + q / 2 - y - h / 2) * t**2
            tiles.append((i, cx - width / 2, cy - high / 2, width, high))
        fig = plt.figure(figsize=(7, 4.5), dpi=170, facecolor="white")
        band(fig, 0.885, 0.10, [r"area of a tile:\quad $\frac{w(x)}{Z}\;p_{\mathrm{B}}(\tau\mid x)\;=\;\frac17\;=\;p_{\mathrm{F}}(\tau)$"])
        ax = square(fig, [0.12, 0.09, 0.76, 0.78], tiles, xlim=(-0.36, 1.50), ylim=(-0.13, 1.02))
        if t < 1e-6:
            for a, b, x in ((3 / 7, 1, "x_1$: $4/7"), (2 / 7, 3 / 7, "x_3$: $1/7"), (0, 2 / 7, "x_2$: $2/7")):
                side(ax, a, b, f"${x}$", "left")
            side(ax, 0, 1 / 2, r"via $s_1$: $1/2$", "bottom")
            side(ax, 1 / 2, 1, r"via $s_2$: $1/2$", "bottom")
        if t > 1 - 1e-6:
            side(ax, 0, 5 / 7, r"$s_1$: $5/7$", "bottom")
            side(ax, 5 / 7, 1, r"$s_2$: $2/7$", "bottom")
            for a, b, s, where in ((1 / 5, 1, r"$x_1$: $4/5$", "left"), (0, 1 / 5, r"$x_2$: $1/5$", "left"),
                                   (1 / 2, 1, r"$x_3$: $1/2$", "right"), (0, 1 / 2, r"$x_2$: $1/2$", "right")):
                side(ax, a, b, s, where)
        if t < 1e-6 or t > 1 - 1e-6:
            text = "object first, then its history" if t < 0.5 else "first choice, then the object"
            fig.text(0.5, 0.045, text, ha="center", va="center", fontsize=13.5, color=INK)
        im = canvas(fig)
        plt.close(fig)
        return im
    if STILLS:
        frame(0).save("/tmp/cuts0.png")
        return frame(1).save(OUT / "gfn_cuts-still.webp", quality=88)
    ts = [float(ease(t)) for t in np.linspace(0, 1, 25)]
    frames = [frame(t) for t in ts]
    animate("gfn_cuts", frames + frames[-2:0:-1], [2800] + [65] * 23 + [3200] + [65] * 23, 24, whole=True)


def train(rounds=3, collect=2, batch=3, steps=120, lr=0.05, seed=21):
    """TB training on the ticket example with a uniform backward policy and a replay buffer.

    Parameters: the logits of moving to s1, of s1 -> x1 and of s2 -> x2, and log Z.
    """
    rng = np.random.default_rng(seed)
    # log p_F of a trajectory uses log sigmoid(+/- logit) of two decisions.
    signs = [((0, 1), (1, 1)), ((0, 1), (1, -1)), ((0, -1), (2, 1)), ((0, -1), (2, -1))]
    target = np.log(TRAJ_FLOAT)
    theta = np.zeros(4)
    sig = lambda v: 1 / (1 + np.exp(-v))
    buffer, history = [], []
    for k in range(rounds):
        before = theta.copy()
        p = [np.prod([sig(sg * theta[j]) for j, sg in signs[i]]) for i in range(4)]
        new = [int(i) for i in rng.choice(4, size=collect, p=p)]
        buffer += [(i, k + 1) for i in new]
        for _ in range(steps):
            rows = rng.choice(len(buffer), size=min(batch, len(buffer)), replace=False)
            grad = np.zeros(4)
            for row in rows:
                i = buffer[row][0]
                delta = theta[3] + sum(np.log(sig(sg * theta[j])) for j, sg in signs[i]) - target[i]
                grad[3] += 2 * delta
                for j, sg in signs[i]:
                    grad[j] += 2 * delta * sg * (1 - sig(sg * theta[j]))
            theta -= lr * grad / len(rows)
        history.append((new, sorted(int(r) for r in rows), before, theta.copy()))
    return buffer, history


TRAJ_FLOAT = np.array([4.0, 1.0, 1.0, 1.0])


def replay():
    # This seed visits every trajectory by round 3, and its last batch mixes all three rounds.
    buffer, history = train()
    assert {i for i, _ in buffer} == {0, 1, 2, 3} and {buffer[n][1] for n in history[-1][1]} == {1, 2, 3}
    sig = lambda v: 1 / (1 + np.exp(-v))
    print("replay: buffer", buffer)
    for new, rows, _, after in history:
        print("  new", new, "batch rows", rows, "p", sig(after[:3]).round(3), "Z", np.exp(after[3]).round(2))

    row_xy = lambda n: (0.745, 0.715 - 0.092 * n)
    start = (0.33, 0.70)

    def chip(fig, x, y, i, label=None, alpha=1.0, edge=None):
        """A trajectory drawn as a small path with its name."""
        ax = fig.add_axes([x - 0.034, y - 0.036, 0.068, 0.072], zorder=20)
        ax.set(xlim=(-0.25, 2.25), ylim=(-1.55, 1.55))
        ax.axis("off")
        mid, end = PATHS[i]
        pts = np.array([POS["s0"], POS[mid], POS[end]]) / [L, 1]
        pts[:, 1] -= (pts[:, 1].max() + pts[:, 1].min()) / 2
        ax.plot(*pts.T, "-o", color=SHADES[i], lw=2, ms=4, alpha=alpha, clip_on=False)
        fig.text(x + 0.04, y, rf"$\tau_{i + 1}$", fontsize=13, color=SHADES[i], va="center", alpha=alpha, zorder=20)

    def frame(theta, stored, stage, path=None, moving=(), rows=()):
        fig = plt.figure(figsize=(7, 4.3), dpi=160, facecolor="white")
        bg = fig.add_axes([0, 0, 1, 1], zorder=-5)
        bg.set(xlim=(0, 1), ylim=(0, 1))
        bg.axis("off")
        for x, w, title in [(0.012, 0.42, r"forward policy $p_{\mathrm{F}}$"), (0.675, 0.313, r"replay buffer $\mathcal{B}$")]:
            bg.add_patch(FancyBboxPatch((x + 0.012, 0.232), w - 0.024, 0.61, boxstyle="round,pad=0.012", fc=bfs.PURPLE_SOFT, ec="none"))
            fig.text(x + w / 2, 0.815, title, ha="center", va="center", fontsize=13.5, color=INK)
        # The loop: collect and store on top, train at the bottom.
        for a, b, bend, on in [((0.30, 0.872), (0.80, 0.872), -0.16, stage == 1), ((0.80, 0.205), (0.655, 0.10), -0.25, stage == 2),
                               ((0.345, 0.10), (0.20, 0.205), -0.25, stage == 3)]:
            bg.add_patch(FancyArrowPatch(a, b, connectionstyle=f"arc3,rad={bend}", arrowstyle="-|>,head_length=6,head_width=3.4",
                                         color=INK if on else PALE, lw=2.6 if on else 2.0, shrinkA=0, shrinkB=0))
        texts = [(0.55, 0.885, "1. collect and store", stage == 1), (0.87, 0.075, "2. sample a batch", stage == 2),
                 (0.17, 0.075, "3. update", stage == 3)]
        for x, y, t, on in texts:
            fig.text(x, y, t, ha="center", va="center", fontsize=13, color=INK if on else MUTE)
        bg.add_patch(FancyBboxPatch((0.365, 0.045), 0.27, 0.075, boxstyle="round,pad=0.014", fc="white",
                                    ec=INK if stage in (2, 3) else PALE, lw=1.6))
        fig.text(0.50, 0.083, r"average $\mathcal{L}_{\mathrm{TB}}$ of the batch", ha="center", va="center", fontsize=13, color=INK, zorder=6)
        # Policy with its current probabilities.
        ax = panel(fig, [0.02, 0.235, 0.40, 0.55], xlim=(-0.32, 3.0), ylim=(-1.6, 1.6))
        p = sig(theta[:3])
        prob = dict(zip(EDGES, [p[0], 1 - p[0], p[1], 1 - p[1], p[2], 1 - p[2]]))
        lit = {("s0", PATHS[path][0]), PATHS[path]} if path is not None else set()
        for e in EDGES:
            edge_arrow(ax, *e, color=SHADES[path] if e in lit else INK, lw=3.2 if e in lit else 1.4)
            edge_label(ax, e, f"${prob[e]:.2f}$", size=11.5, away=0.22)
        for s in POS:
            node(ax, s, size=11.5, fill=None if s == "s0" else "white")
        ax.text(-0.25, -1.35, rf"$Z_\theta={np.exp(theta[3]):.1f}$", fontsize=13, color=INK, va="center")
        for n, (i, k) in enumerate(stored):
            x, y = row_xy(n)
            if n in rows:
                bg.add_patch(FancyBboxPatch((x - 0.045, y - 0.034), 0.275, 0.068, boxstyle="round,pad=0.004", fc="white", ec=INK, lw=1.4))
            chip(fig, x, y, i)
            fig.text(x + 0.11, y, f"round {k}", fontsize=11.5, color=MUTE, va="center")
        for x, y, i in moving:
            chip(fig, x, y, i)
        im = canvas(fig)
        plt.close(fig)
        return im

    def between(a, b, t, lift):
        t = ease(t)
        return a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t + lift * 4 * t * (1 - t)

    if STILLS:
        _, rows, before, _ = history[-1]
        return frame(before, buffer, 2, rows=rows).save(OUT / "gfn_replay-still.webp", quality=88)
    frames, times, count = [], [], 0
    def push(im, d):
        frames.append(im)
        times.append(d)
    for k, (new, rows, before, after) in enumerate(history):
        for i in new:
            push(frame(before, buffer[:count], 1, path=i), 700)
            for t in np.linspace(0.08, 1, 9):
                push(frame(before, buffer[:count], 1, moving=[(*between(start, row_xy(count), t, 0.12), i)]), 60)
            count += 1
        push(frame(before, buffer[:count], 2, rows=rows), 1100)
        for t in np.linspace(0.08, 0.92, 8):
            moving = [(*between(row_xy(n), (0.43 + 0.055 * m, 0.185), t, -0.02), buffer[n][0]) for m, n in enumerate(rows)]
            push(frame(before, buffer[:count], 2, rows=rows, moving=moving), 60)
        for t in np.linspace(0, 1, 9):
            push(frame(before + (after - before) * ease(t), buffer[:count], 3), 80)
        times[-1] = 1500 if k < len(history) - 1 else 4000
    still = frame(history[-1][2], buffer, 2, rows=history[-1][1])
    animate("gfn_replay", frames, times, still, whole=True)


if __name__ == "__main__":
    plt.rcParams["svg.fonttype"] = "path"
    for name in [a for a in sys.argv[1:] if a != "--stills"] or ["tree", "soft", "seven", "abstract", "forward", "backward", "flows", "cuts", "split", "tb", "db", "subtb", "replay"]:
        globals()[name]()
