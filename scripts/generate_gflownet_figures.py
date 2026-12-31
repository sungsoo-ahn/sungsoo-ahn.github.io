"""Original SVG diagrams for the seven-ticket example. Run from the repo root.

Flows and training objectives are drawn by generate_gflownet_flow_figures.py.
"""

from fractions import Fraction
from math import hypot
from pathlib import Path
from html import escape

import blog_figure_style as bfs

OUT = Path("assets/img/blog/gflownet")
INK, MUTE, V, T = bfs.TEXT, bfs.MUTED, bfs.PURPLE, bfs.TEAL
LIGHT = bfs.GRID
WHITE = "#FFFFFF"
POS = [(68, 200), (287, 125), (287, 275), (526, 76), (526, 200), (526, 324)]
NAMES = ["s₀", "s₁", "s₂", "x₁", "x₂", "x₃"]
# One entry per history, with its share of the terminal weight.
ROUTES = [(1, 3, 4), (1, 4, 1), (2, 4, 1), (2, 5, 1)]
WEIGHTS = [4, 2, 1]
PRODUCTS = ["Hydroquinone", "p-Cresol", "p-Xylene"]


class Drawing:
    def __init__(self, height):
        self.items = [
            f"""<svg xmlns="http://www.w3.org/2000/svg" width="680" height="{height}" viewBox="0 0 680 {height}">
<style>
text {{font-family:Arial,Helvetica,sans-serif;font-weight:600;text-anchor:middle}}
@media screen and (prefers-reduced-motion:no-preference) {{
.pulse {{stroke-opacity:.85; stroke-dasharray:1 47; animation:travel 1.35s linear infinite}}
}}
@keyframes travel {{to {{stroke-dashoffset:-48}}}}
</style>
<rect width="100%" height="100%" fill="white"/>"""
        ]

    def text(self, x, y, value, color=INK, size=25):
        self.items.append(
            f'<text x="{x}" y="{y + size * 0.33:.1f}" fill="{color}" font-size="{size}">{escape(str(value))}</text>'
        )

    def box(self, x, y, w, h, fill, r=14):
        self.items.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{fill}"/>'
        )

    def node(self, x, y, name, color=INK, r=32, fill=WHITE):
        self.items.append(
            f'<circle cx="{x}" cy="{y}" r="{r}" stroke="{color}" stroke-width="3" fill="{fill}"/>'
        )
        self.text(x, y, name, WHITE if fill == color else color, 27 if r > 23 else 22)

    def arrow(self, a, b, c, pad=40, animate=False):
        x, y = a
        u, v = b
        length = hypot(u - x, v - y)
        dx, dy = (u - x) / length, (v - y) / length
        x, y = x + dx * pad, y + dy * pad
        u, v = u - dx * pad, v - dy * pad
        end = (u - 14 * dx, v - 14 * dy)
        path = f"M{x:.1f},{y:.1f} L{end[0]:.1f},{end[1]:.1f}"
        self.items.append(
            f'<path d="{path}" stroke="{c}" stroke-width="{7 if animate else 4}" stroke-linecap="round"/>'
        )
        if animate:
            self.items.append(
                f'<path class="pulse" d="{path}" stroke="white" stroke-width="3" stroke-linecap="round" stroke-dasharray="none" stroke-opacity="0"/>'
            )
        self.items.append(
            f'<path fill="{c}" d="M{u:.1f},{v:.1f} l{-17 * dx - 9 * dy:.1f},{-17 * dy + 9 * dx:.1f} l{18 * dy:.1f},{-18 * dx:.1f} Z"/>'
        )

    def save(self, name):
        path = OUT / f"fig_{name}.svg"
        path.write_text("\n".join(self.items + ["</svg>", ""]), encoding="utf-8")
        if not bfs.render_svg_preview(path, path.with_suffix(".png"), width=1500):
            raise RuntimeError("Install rsvg-convert for PNG previews.")


def benzene(d, x, y, left=None, right=None):
    """Draw a benzene scaffold with optional substituents at opposite carbons."""
    d.items.append(
        f'<g transform="translate({x} {y})" fill="none" stroke="{INK}" '
        'stroke-width="3.2" stroke-linejoin="round" stroke-linecap="round">'
        '<path d="M-30 0 L-15 -26 H15 L30 0 L15 26 H-15 Z '
        'M-11 -19 H11 M22 0 L11 19 M-11 19 L-22 0"/></g>'
    )
    for side, group in [(-1, left), (1, right)]:
        if group is None:
            continue
        d.box(x + (30 if side > 0 else -49), y - 1.6, 19, 3.2, INK, 0)
        if group == "OH":
            d.text(x + side * 68, y, "HO" if side < 0 else "OH", bfs.PURPLE_STRONG, 22)
        else:
            d.text(x + side * 74, y, "H₃C" if side < 0 else "CH₃", T, 22)


def molecules():
    # Original two-step construction for the post's four histories. For the
    # general DAG formalism see https://jmlr.org/papers/v24/22-0364.html.
    d = Drawing(467)
    for x, title in [(59, "Start"), (281, "First group"), (567, "Second group")]:
        d.text(x, 23, title, MUTE, 22)

    # Keep the OH-first route above and the methyl-first route below, as
    # in the abstract DAG. Only the two routes to p-cresol are highlighted.
    for start, end, color, label, label_y in [
        ((108, 223), (205, 142), V, "+ OH", 131),
        ((108, 277), (205, 358), T, "+ CH₃", 369),
        ((357, 104), (455, 104), bfs.NEUTRAL, "+ OH", 80),
        ((357, 142), (455, 226), V, "+ CH₃", 140),
        ((357, 358), (455, 274), T, "+ OH", 360),
        ((357, 396), (455, 396), bfs.NEUTRAL, "+ CH₃", 420),
    ]:
        d.arrow(start, end, color, pad=10)
        d.text((start[0] + end[0]) / 2, label_y, label, INK, 21)

    for x, y, width, shift, name, left, right, fill in [
        (59, 250, 104, 0, "Benzene", None, None, bfs.PURPLE_SOFT),
        (281, 123, 148, 26, "Phenol", "OH", None, bfs.PURPLE_LIGHT),
        (281, 377, 148, -32, "Toluene", None, "CH₃", bfs.TEAL_LIGHT),
        (567, 104, 216, 0, PRODUCTS[0], "OH", "OH", bfs.PURPLE_SOFT),
        (567, 250, 216, -5, PRODUCTS[1], "OH", "CH₃", WHITE),
        (567, 396, 216, 0, PRODUCTS[2], "CH₃", "CH₃", bfs.PURPLE_SOFT),
    ]:
        d.box(x - width / 2, y - 56, width, 112, fill, 16)
        benzene(d, x + shift, y - 14, left, right)
        d.text(x, y + 34, name, INK, 21)
    d.items.append(
        f'<rect x="459" y="194" width="216" height="112" rx="16" '
        f'fill="none" stroke="{INK}" stroke-width="2.5"/>'
    )
    d.save("dag_molecules")


def graph(mode):
    d = Drawing(455 if mode in ("forward_policy", "backward_policy") else 380)
    back = mode == "backward_policy"
    policy = back or mode == "forward_policy"
    totals = [7] + [sum(n for i, j, n in ROUTES if i == k) for k in (1, 2)] + WEIGHTS
    assert [sum(n for i, j, n in ROUTES if j == k) for k in (3, 4, 5)] == WEIGHTS
    for x, title in zip(
        [68, 287, 536],
        ["Root", "Parent", "Start at x₂"]
        if back
        else ["Start", "First choice", "Object"],
    ):
        d.text(x, 24, title, MUTE, 22)
    pts = POS.copy()
    if mode == "dag_abstract":
        pts[3:] = [(476, y) for x, y in pts[3:]]
    for i, j, n in [(0, 1, totals[1]), (0, 2, totals[2])] + ROUTES:
        c = V if (i or j) == 1 else T
        active = not (policy or mode == "dag_abstract") or j not in (3, 5)
        a, b = pts[i], pts[j]
        if back:
            a, b = b, a
        inactive = LIGHT if policy else bfs.NEUTRAL
        d.arrow(a, b, c if active else inactive, animate=active and policy)
        if policy and active:
            p = Fraction(n, totals[j if back else i])
            x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            d.box(x - 32, y - 20, 64, 40, WHITE)
            d.text(x, y, p, bfs.PURPLE_STRONG if c == V else T)
    for i, (x, y) in enumerate(pts):
        c = [INK, V, T, INK, INK, INK][i]
        if policy and i in (3, 5):
            c = MUTE
        d.node(x, y, NAMES[i], c, fill=c if i == (4 if back else 0) else WHITE)
        if mode == "dag_abstract" and i >= 3:
            d.text(593, y, PRODUCTS[i - 3], MUTE, 21)
    if policy:
        d.box(18, 378, 644, 65, bfs.PURPLE_SOFT)
        if back:
            d.text(178, 410, "Via s₁   1/2 × 1 = 1/2", bfs.PURPLE_STRONG, 24)
            d.box(339, 390, 2, 40, bfs.SPINE)
            d.text(502, 410, "Via s₂   1/2 × 1 = 1/2", T, 24)
        else:
            d.text(340, 410, "(5/7 × 1/5) + (2/7 × 1/2) = 2/7")
    d.save(mode)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    molecules()
    for mode in (
        "dag_abstract",
        "forward_policy",
        "backward_policy",
    ):
        graph(mode)
