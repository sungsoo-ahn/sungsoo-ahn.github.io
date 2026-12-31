"""Original teaching diagrams. Run with the blog figure environment. No simulation data."""

from pathlib import Path
from math import sqrt
import blog_figure_style as style

OUT = Path(__file__).resolve().parents[1] / "assets/img/blog"
ink, violet, teal = style.TEXT, style.PURPLE, style.TEAL
colors = dict(v=violet, t=teal, a="#EAA042", p="#B5A6D4", r="#DE5475")
parts = []
add = parts.append


def save(name, height):
    defs = "".join(
        f'<radialGradient id="{k}" cx=".32" cy=".24" r=".8"><stop stop-color="white"/><stop offset=".5" stop-color="{c}"/><stop offset="1" stop-color="{c}" stop-opacity=".53"/></radialGradient>'
        for k, c in colors.items()
    )
    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" width="720" height="{height}">
<defs>{defs}</defs>
<style>text{{font:600 22px Helvetica,Arial,sans-serif;text-anchor:middle}}
@media (prefers-reduced-motion:no-preference){{.flow{{animation:run 1.4s linear infinite}}}}
@keyframes run{{to{{stroke-dashoffset:-32}}}}</style>
<rect width="100%" height="100%" fill="white"/>
"""
    (OUT / (name + ".svg")).write_text(svg + "\n".join(parts) + "\n</svg>\n")
    parts.clear()


def label(x, y, s, c=ink):
    add(f'<text x="{x}" y="{y}" fill="{c}">{s}</text>')


def bond(x, y, u, v, c="#BEB1DA", w=4):
    add(
        f'<path d="M{x} {y}L{u} {v}" stroke="{c}" stroke-width="{w}" stroke-linecap="round"/>'
    )


def ball(x, y, k, r):
    add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="#34254C"/>')
    add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="url(#{k})"/>')


def lattices():
    # Equal A:B counts, different nearest neighbors in two periodic toy patterns.
    for x, title in [(180, "Alternating sites"), (540, "Alternating rows")]:
        label(x, 34, title)
        for j in range(4):
            for i in range(4):
                u, v = x + (i - 1.5) * 55 + (j - 1.5) * 12, 78 + 43 * j
                if i < 3:
                    bond(u, v, u + 55, v)
                if j < 3:
                    bond(u, v, u + 12, v + 43)
                ball(u, v, "va"[(j + (i if x == 180 else 0)) % 2], 18)
        label(x, 270, "8 purple  ·  8 gold", style.MUTED)
    save("maskgxt_patterns", 292)


def pores():
    for x, title, n in [(180, "65 bar", 12), (540, "5.8 bar", 4)]:
        label(x, 33, title)
        for j in range(5):
            for i in range(5):
                if i in (0, 4) or j in (0, 4):
                    ball(x + 54 * (i - 2), 62 + 48 * j, "v", 15)
        points = [
            (-70, -56),
            (65, -50),
            (-65, 57),
            (62, 60),
            (-25, -61),
            (23, -46),
            (-65, 0),
            (-19, -9),
            (23, 6),
            (70, 8),
            (-24, 49),
            (19, 58),
        ]
        for u, v in points[:n]:
            ball(x + u, 158 + v, "t", 14)
        label(x, 305, f"{n} molecules", teal)
    save("madfield_delivery", 325)


def surfaces():
    for x, title in [(180, "Square  (100)"), (540, "Triangular  (111)")]:
        label(x, 34, title)
        for j in range(-2, 3):
            for i in range(-2, 3):
                u = x + 50 * i + (25 * (j % 2) if x == 540 else 0)
                v = 172 + j * (50 if x == 180 else 25 * sqrt(3))
                if u <= x + 110:
                    ball(u, v, "v" if (u - x) ** 2 + (v - 172) ** 2 < 2600 else "p", 24)
        label(x, 330, ("4" if x == 180 else "6") + " in-plane neighbors")
    save("ec_facets", 350)
    for k, title in enumerate(["Atop", "Bridge", "Hollow"]):
        x = 120 + 240 * k
        label(x, 36, title)
        for j in range(3):
            for i in range(3):
                ball(x + (i - 1) * 60 + (j - 1) * 17, 186 + 32 * j, "p", 31)
        u, v = [(x, 218), (x + 30, 218), (x + 38.5, 234)][k]
        for a, b in [(x, 218), (x + 60, 218), (x + 17, 250), (x + 77, 250)][: 2**k]:
            bond(u, v - 94, a, b, violet, 5)
        ball(u, v - 94, "r", 22)
    save("ec_sites", 300)


def paths(name, via_a, via_b):
    """Draw the ticket example, with via_a and via_b tickets on the routes to x₂."""
    # Width is proportional to flow. A moving dash shows forward direction.
    for x, y, u, v, n, c in [
        (68, 175, 303, 85, 4 + via_a, violet),
        (68, 175, 303, 265, via_b + 1, teal),
        (303, 85, 561, 55, 4, violet),
        (303, 85, 561, 175, via_a, violet),
        (303, 265, 561, 175, via_b, teal),
        (303, 265, 561, 295, 1, teal),
    ]:
        if not n:
            continue
        bond(x, y, u, v, c, 8 * n)
        add(
            f'<path d="M{x} {y}L{u} {v}" class="flow" stroke="white" stroke-width="3" stroke-dasharray="10 22"/>'
        )
        label((x + u) / 2, (y + v) / 2 - 13 - 4 * n, str(n), c)
    for x, y, title in [
        (68, 175, str(5 + via_a + via_b)),
        (303, 85, "A"),
        (303, 265, "B"),
        (561, 55, "x₁"),
        (561, 175, "x₂"),
        (561, 295, "x₃"),
    ]:
        add(
            f'<circle cx="{x}" cy="{y}" r="29" fill="white" stroke="{ink}" stroke-width="3"/>'
        )
        label(x, y + 8, title)
    for y, n, target in [(55, 4, 4), (175, via_a + via_b, 2), (295, 1, 1)]:
        # Rose marks a count that differs from the target weight.
        label(650, y + 8, str(n), ink if n == target else colors["r"])
    save(name, 350)


if __name__ == "__main__":
    lattices()
    pores()
    surfaces()
    paths("gfn_tree", 2, 0)
    paths("gfn_soft", 2, 2)  # Soft RL gives both routes the full weight.
    paths("gfn_seven", 1, 1)
