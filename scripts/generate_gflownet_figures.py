"""Original SVG diagrams for the seven-ticket example. Run from the repo root."""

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


def graph(mode):
    d = Drawing(455 if mode in ("forward_policy", "backward_policy") else 380)
    back = mode == "backward_policy"
    policy = back or mode == "forward_policy"
    molecule = mode == "dag_molecules"
    example = mode.startswith("example")
    routes = ROUTES if mode != "example_tree" else [(1, 3, 4), (1, 4, 2), (2, 5, 1)]
    totals = [7] + [sum(n for i, j, n in routes if i == k) for k in (1, 2)] + WEIGHTS
    assert [sum(n for i, j, n in routes if j == k) for k in (3, 4, 5)] == WEIGHTS
    for x, title in zip(
        [68, 287, 536],
        ["Start", "One atom", "Two atoms"]
        if molecule
        else ["Root", "Parent", "Start at x₂"]
        if back
        else ["Start", "First choice", "Object"],
    ):
        d.text(x, 24, title, MUTE, 22)
    if example:
        d.text(635, 24, "w(x)", MUTE, 22)
    pts = POS.copy()
    if molecule:
        pts[3:] = [(497, y) for x, y in pts[3:]]
    for i, j, n in [(0, 1, totals[1]), (0, 2, totals[2])] + routes:
        c = V if (i or j) == 1 else T
        active = not policy or j not in (3, 5)
        a, b = pts[i], pts[j]
        if back:
            a, b = b, a
        d.arrow(a, b, c if active else LIGHT, animate=active and policy)
        if (example or policy) and active:
            p = Fraction(n, totals[j if back else i])
            x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
            d.box(x - 32, y - 20, 64, 40, WHITE)
            d.text(x, y, p, bfs.PURPLE_STRONG if c == V else T)
    for i, (x, y) in enumerate(pts):
        c = [INK, V, T, INK, INK, INK][i]
        if molecule:
            if i < 3:
                d.node(x, y, ["∅", "C", "O"][i], c, 29, c)
            else:
                d.box(x - 35, y - 36, 151, 72, bfs.PURPLE_SOFT, 36)
                d.box(x, y - 3, 80, 6, INK)
                for u, k in zip([x, x + 80], ["CC", "CO", "OO"][i - 3]):
                    col = V if k == "C" else T
                    d.node(u, y, k, col, 25, col)
            continue
        if policy and i in (3, 5):
            c = MUTE
        d.node(x, y, NAMES[i], c, fill=c if i == (4 if back else 0) else WHITE)
        if example and i >= 3:
            d.text(635, y, totals[i])
        if mode == "dag_abstract" and i >= 3:
            d.text(620, y, ["C–C", "C–O", "O–O"][i - 3], MUTE, 23)
    if policy:
        d.box(18, 378, 644, 65, bfs.PURPLE_SOFT)
        if back:
            d.text(178, 410, "Via s₁   1/2 × 1 = 1/2", bfs.PURPLE_STRONG, 24)
            d.box(339, 390, 2, 40, bfs.SPINE)
            d.text(502, 410, "Via s₂   1/2 × 1 = 1/2", T, 24)
        else:
            d.text(340, 410, "(5/7 × 1/5) + (2/7 × 1/2) = 2/7")
    d.save(mode)


def trajectory():
    d = Drawing(429)
    for x, t in [(121, "Path"), (314, "Forward"), (481, "Backward"), (631, "Flow")]:
        d.text(x, 29, t, MUTE, 22)
    d.box(9, 121, 662, 146, bfs.PURPLE_SOFT)
    for index, (i, j, n) in enumerate(ROUTES):
        c = V if i == 1 else T
        y = 83 + index * 74
        for x in [43, 122]:
            d.arrow((x, y), (x + 79, y), c, 24)
        for x, k in zip([43, 122, 201], [0, i, j]):
            d.node(x, y, NAMES[k], c, 20, c if k == i else WHITE)
        w = WEIGHTS[j - 3]
        d.text(314, y, f"7 × {n}/7", c, 26)
        d.text(395, y, "=", MUTE)
        d.text(481, y, f"{w} × {Fraction(n, w)}", c, 26)
        d.text(568, y, "=", MUTE)
        d.node(631, y, n, c, 21, c)
    d.box(20, 348, 640, 2, LIGHT)
    d.text(340, 389, "Flow into x₂   =   7 × (1/7 + 1/7) = 2")
    d.save("trajectory_balance")


def detailed():
    d = Drawing(285)
    for x, name, count in [(98, "s₁", 5), (582, "x₂", 2)]:
        d.node(x, 125, name, INK, 42, INK)
        d.text(x, 205, f"Flow {count}", MUTE, 23)
    for y, forward in [(91, True), (158, False)]:
        a, b = (155, y), (525, y)
        d.arrow(a if forward else b, b if forward else a, V if forward else T, 12, True)
    d.text(340, 50, "Forward    5 × 1/5 = 1", V)
    d.text(340, 203, "Backward    2 × 1/2 = 1", T)
    d.text(340, 259, "One unit on the same edge", INK, 22)
    d.save("detailed_balance")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for mode in (
        "dag_molecules",
        "dag_abstract",
        "forward_policy",
        "backward_policy",
        "example_tree",
        "example_shared",
    ):
        graph(mode)
    trajectory()
    detailed()
