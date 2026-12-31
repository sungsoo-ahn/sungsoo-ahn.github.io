"""Redraw the blog's explanatory illustrations. Run from the repository root.

Original compositions. Sources and qualifications are in the corresponding
captions. Numeric examples retain the previous generator's teaching values.
The paper panels in assets/img/blog remain available as linked originals.
"""

from html import escape
from math import cos, sin, pi, exp
import numpy as np
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import blog_figure_style as b
import generate_science_examples as art

OUT = art.OUT / "illustrations"
violet, teal, rose, ink, muted = b.PURPLE, b.TEAL, "#C23D60", b.TEXT, b.MUTED
plum = b.PURPLE_STRONG
white = "#FFFFFF"
add, ball, line = art.add, art.ball, art.bond


def chart(ylabel, h=3.65):
    f, a = plt.subplots(figsize=(6.6, h), layout="constrained")
    a.spines[["top", "right"]].set_visible(False)
    a.set_axisbelow(True)
    a.grid(axis="y", color=b.GRID, lw=0.8)
    a.tick_params(length=0, pad=6)
    a.set_ylabel(ylabel)
    return a


def export(ax, name):
    f = ax.figure
    f.canvas.draw()
    for issue in b.audit_figure(f):
        print(name, issue)
    path = OUT / f"ec_{name}.svg"
    f.savefig(path, metadata={"Date": None}, transparent=False, facecolor=white)
    # Keep SVG labels readable on devices without Matplotlib's bundled typeface.
    svg = path.read_text().replace("'DejaVu Sans';", "'DejaVu Sans',Arial,sans-serif;")
    path.write_text("\n".join(line.rstrip() for line in svg.splitlines()) + "\n")
    plt.close(f)


def charts():
    b.use_blog_style()
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "savefig.transparent": False,
            "svg.fonttype": "none",
            "svg.hashsalt": "electrocatalysis",
            "font.size": 13,
            "xtick.labelsize": 12,
            "ytick.labelsize": 12,
            "axes.labelsize": 13,
            "legend.fontsize": 12,
        }
    )
    # Approximate GW read at hourly ticks in ec_duck_curve.png (Zitnick et al.).
    a = chart("Power (GW)")
    h = np.arange(25)
    demand = np.array(
        [
            25,
            23.7,
            22.8,
            22.2,
            22,
            22.3,
            23.1,
            24.2,
            25,
            25.4,
            25.2,
            25,
            25.2,
            26,
            27,
            28.3,
            30,
            31.5,
            32.8,
            33,
            32.1,
            31.6,
            30,
            27.7,
            25.6,
        ]
    )
    renew = np.array(
        [
            3.2,
            3.4,
            3.1,
            2.5,
            2.1,
            2,
            2,
            3,
            7,
            11,
            12.5,
            13,
            13.2,
            13.6,
            14,
            14.2,
            14.3,
            13.9,
            11.7,
            7.1,
            4.7,
            4.5,
            4.4,
            4.6,
            4.4,
        ]
    )
    net = demand - renew
    a.fill_between(h, net, demand, color="#D5F2EC")
    a.plot(h, demand, color=ink)
    a.plot(h, net, color=violet, lw=3)
    a.text(1, 28.5, "Total demand", color=ink)
    a.text(12, 18.3, "Wind + solar", color=teal, ha="center")
    a.text(12, 6, "Net demand", color=plum, ha="center")
    a.set(ylim=(0, 36), xlim=(-0.55, 24.55))
    a.tick_params(axis="x", pad=13)
    a.set_xticks([0, 6, 12, 18, 24], ["00:00", "06:00", "12:00", "18:00", "24:00"])
    export(a, "duck_curve")

    a = chart("Potential energy")
    x = np.linspace(0.6, 6, 350)
    for x0, depth, rate, c in [(1.55, 1, 1.75, violet), (3.1, 0.21, 1.1, teal)]:
        y = depth * ((1 - np.exp(-rate * (x - x0))) ** 2 - 1)
        a.plot(x, y, c=c, lw=3)
        a.scatter(x0, -depth, c=c, s=55, zorder=3)
    a.axhline(0, c=muted, ls=":", lw=1.2)
    a.text(2.75, -0.92, "Chemisorption", color=plum)
    a.text(3.16, -0.42, "Physisorption", color=teal)
    a.text(3, 0.22, "Separated atoms", color=muted)
    a.set(
        xlim=(0.75, 6),
        ylim=(-1.15, 0.5),
        xticks=[],
        yticks=[0],
        xlabel="Distance from the surface →",
    )
    export(a, "adsorption_types")

    a = chart("Relative energy (eV)")
    for x1, x2, y1, y2 in [
        (0, 1, 0, 0),
        (1, 2.6, 0, 0.62),
        (2.6, 5, 0.62, -1.5),
        (5, 6, -1.5, -1.5),
    ]:
        u = np.linspace(0, 1, 101)
        a.plot(
            x1 + (x2 - x1) * u,
            y1 + (y2 - y1) * (1 - np.cos(pi * u)) / 2,
            c=violet,
            lw=3,
        )
    a.axhline(0, c=muted, ls=":", lw=1)
    for x, y, col in [(2.6, 0.62, teal), (5.45, -1.5, rose)]:
        a.annotate(
            "",
            (x, y),
            (x, 0),
            arrowprops=dict(arrowstyle="<->", color=col, lw=1.7, shrinkA=0, shrinkB=0),
        )
    a.text(3.05, 0.47, "Barrier  0.62 eV", color=teal)
    a.text(5.15, -0.9, "−1.50 eV", ha="right", color=rose)
    a.text(0.48, 0.18, "O₂", ha="center")
    a.text(5.5, -1.79, "O* + O*", ha="center")
    a.set(
        xlim=(-0.1, 6.2), ylim=(-1.9, 0.96), xticks=[], xlabel="Reaction coordinate →"
    )
    export(a, "activation_energy")

    a = chart("Free energy (eV)")
    for data, c, name in [
        ([0, -0.8, -1.6, -2.46], violet, "Pt(111)"),
        ([0, -1.6, -2.5, -2.46], rose, "Ni(111)"),
    ]:
        for k, y in enumerate(data):
            a.plot([k - 0.3, k + 0.3], [y, y], lw=4, c=ink if k in (0, 3) else c)
            if k:
                a.plot(
                    [k - 0.3, k - 0.7],
                    [y, data[k - 1]],
                    lw=2,
                    c=c,
                    ls="--" if c == rose else "-",
                )
        a.text(1, data[1] + 0.14, name, color=c, ha="center")
        a.text(2, data[2] + 0.14, str(data[2]).replace("-", "−"), color=c, ha="center")
    a.text(3, -2.23, "−2.46", ha="center")
    a.set_xticks(range(4), ["½O₂ + *", "*O", "*OH", "H₂O + *"])
    a.set(ylim=(-2.82, 0.32), xlim=(-0.4, 3.4))
    export(a, "gibbs_energy")

    a = chart("log(activity), schematic", 4.15)
    a.plot([-2, 0, 1.8], [-1.8, 0, -2.7], c=muted, lw=1.6, ls="--")
    for m, x, y, dx, dy in [
        ("Pt", 0, -0.2, 0, 0.48),
        ("Pd", 0.3, -0.6, 0.29, 0.25),
        ("Ir", -0.2, -0.5, 0, -0.35),
        ("Rh", -0.4, -0.8, -0.29, -0.14),
        ("Ru", -0.8, -1.8, -0.23, 0),
        ("Ni", -0.7, -1.5, 0.2, -0.25),
        ("Co", -0.6, -1.3, 0.23, 0.04),
        ("Fe", -1.2, -2.8, 0.2, 0),
        ("Cu", 0.5, -1.2, 0.03, -0.29),
        ("Ag", 1.2, -2.8, 0.32, -0.14),
        ("Au", 1, -2.2, -0.24, -0.13),
        ("W", -1.5, -3.5, 0.2, 0),
    ]:
        a.scatter(x, y, s=55, c=rose if x < 0 else teal if x > 0 else violet, zorder=3)
        a.text(
            x + dx,
            y + dy,
            m,
            ha="center",
            va="center",
            size=11,
            bbox=dict(facecolor="white", edgecolor="none", pad=0.35),
        )
    a.text(-1.89, -0.32, "Too strong", color=rose)
    a.text(1.88, -0.32, "Too weak", ha="right", color=teal)
    a.set(
        xlim=(-2, 2),
        ylim=(-3.9, 0.68),
        yticks=[],
        xlabel="Oxygen adsorption energy relative to Pt (eV)",
    )
    export(a, "volcano_plot")

    a = chart("OOH free energy above water (eV)", 4.2)
    a.plot([-0.55, 1.9], [2.65, 5.1], ls="--", color=violet)
    for k, (m, x, y) in enumerate(
        [
            ("Fe", -0.3, 2.9),
            ("Co", 0, 3.2),
            ("Ni", 0.1, 3.3),
            ("Ru", 0.2, 3.3),
            ("Rh", 0.5, 3.7),
            ("Ir", 0.6, 3.8),
            ("Pt", 0.8, 4),
            ("Pd", 1, 4.2),
            ("Cu", 1.2, 4.4),
            ("Au", 1.5, 4.7),
            ("Ag", 1.6, 4.8),
        ]
    ):
        a.scatter(x, y, c=violet, s=45, zorder=3)
        a.text(
            x + (-0.09 if k % 2 == 0 else 0.1),
            y + (0.19 if k % 2 == 0 else -0.19),
            m,
            size=11,
            ha="center",
            va="center",
        )
    a.text(-0.48, 4.93, "Gap ≈ 3.20 eV", color=plum)
    # The ideal catalyst releases 1.23 eV in every step: OH at 1.23 and OOH at 3 x 1.23 eV above water.
    a.plot([1.23, 1.23], [3.69, 4.43], ls=":", color=teal)
    a.scatter(1.23, 3.69, marker="*", s=190, c=teal, zorder=4)
    a.text(1.23, 3.36, "Ideal: gap = 2.46 eV", color=teal, ha="center")
    a.set(xlim=(-0.58, 1.94), ylim=(2.56, 5.32), xlabel="OH free energy above water (eV)")
    export(a, "scaling_relations")

    # Legend statistics from both panels of ec_oxide_scaling.png, Tran et al.
    a = chart("Mean absolute error (eV)", 3.55)
    for offset, c, values, name in [
        (-0.17, teal, [0.19, 0.33], "Metals"),
        (0.17, violet, [0.50, 0.82], "Oxides"),
    ]:
        bars = a.bar(np.arange(2) + offset, values, width=0.30, color=c, label=name)
        a.bar_label(bars, fmt="%.2f", padding=4)
    a.set_xticks([0, 1], ["OOH from OH", "O from OH"])
    a.set(ylim=(0, 1), xlim=(-0.56, 1.56))
    a.legend(loc="upper left", ncol=2, frameon=False)
    export(a, "oxide_scaling")


def text(x, y, s, c=ink, size=24):
    add(
        f'<text x="{x}" y="{y}" fill="{c}" style="font-size:{size}px">{escape(s)}</text>'
    )


def box(x, y, w, h, c=b.PURPLE_SOFT, r=14):
    add(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{c}"/>')


def arrow(x, y, u, v, c=violet, animate=False):
    angle = np.arctan2(v - y, u - x)
    dx, dy = cos(angle), sin(angle)
    line(x, y, u - 12 * dx, v - 12 * dy, c, 6)
    if animate:
        add(
            f'<path class="flow" stroke-dasharray="5 27" d="M{x} {y} L{u - 15 * dx} {v - 15 * dy}" stroke="white" stroke-width="3"/>'
        )
    add(
        f'<path d="M{u} {v}l{-18 * dx - 10 * dy} {-18 * dy + 10 * dx}l{20 * dy} {-20 * dx}Z" fill="{c}"/>'
    )


def save(key, h):
    art.save("illustrations/" + key, h)


def tank(x, y):
    box(x - 49, y - 53, 98, 106, b.TEAL_LIGHT, 29)
    box(x - 16, y - 62, 32, 12, teal, 4)
    for j in range(3):
        for i in range(2):
            a = x - 20 + 40 * i
            for d in (-6, 6):
                ball(a + d, y - 30 + 30 * j, "t", 8)


def energy():
    # Same input and output convention as Zitnick et al. (2020).
    for x, s in [(115, "Electrolyzer"), (360, "Storage"), (605, "Fuel cell")]:
        text(x, 39, s)
    tank(360, 155)
    for x in [115, 605]:
        box(x - 62, 98, 124, 112)
        for i in (-1, 1):
            box(x + i * 41 - 7, 110, 14, 88, violet if i < 0 else teal, 4)
    for x in (115, 605):
        text(x, 165, "H₂O", plum, 21)
    for x in (185, 420):
        arrow(x, 155, x + 115, 155, teal, True)
        text(x + 57, 135, "H₂", teal)
    text(115, 258, "Energy in", plum)
    text(605, 258, "Energy out", plum)
    arrow(115, 229, 115, 197, violet)
    arrow(605, 197, 605, 229, violet)
    text(115, 296, "100 kWh", plum, 29)
    text(605, 296, "≈ 35 kWh", plum, 29)
    save("ec_energy_cycle", 326)

    for x, c, s in [(205, violet, "Anode"), (515, teal, "Cathode")]:
        box(x - 47, 140, 94, 215, b.PURPLE_LIGHT if x == 205 else b.TEAL_LIGHT)
        text(x, 389, s, c)
        line(x, 140, x, 52, c, 6)
    arrow(205, 52, 308, 52, violet, True)
    arrow(412, 52, 515, 52, teal, True)
    box(310, 24, 100, 56, ink)
    text(360, 60, "Load", white)
    text(360, 113, "Electrons through the wire", plum, 22)
    box(321, 140, 78, 215, b.AMBER_LIGHT)
    for y in (186, 248, 310):
        arrow(237, y, 477, y, violet, True)
        box(334, y - 17, 52, 34, b.AMBER_LIGHT)
        text(360, y + 8, "H⁺", plum)
    text(360, 389, "Membrane", muted, 21)
    for x, y, u, s in [
        (35, 238, 167, "H₂"),
        (685, 201, 554, "O₂"),
        (554, 294, 685, "H₂O"),
    ]:
        arrow(x, y, u, y, teal if x != 35 else violet, True)
        text((x + u) / 2, y - 20, s)
    text(360, 442, "2H₂ + O₂ → 2H₂O", ink, 28)
    save("ec_fuel_cell", 470)


def slab(x, y, n=5, rows=3, r=21, pattern=lambda i, j: "p"):
    for j in range(rows):
        for i in range(n):
            ball(
                x + (i - (n - 1) / 2) * 2 * r + (j % 2) * r * 0.52,
                y + 1.5 * r * j,
                pattern(i, j),
                r,
            )


def water(x, y, angle=0, r=17):
    for a in [angle - 0.91, angle + 0.91]:
        u, v = x + r * 1.6 * sin(a), y - r * 1.6 * cos(a)
        line(x, y, u, v, muted, 5)
        ball(u, v, "h", r * 0.65)
    ball(x, y, "r", r)


def surfaces():
    for j in range(5):
        for i in range(9):
            x = 79 + i * 67 + (j % 2) * 33
            y = 114 + j * 42
            ball(x, y, "p", 34)
            if (i, j) in [(1, 1), (4, 2), (7, 3)]:
                line(x, y, x, y - 64, ink, 6)
                ball(x, y - 64, "r", 24)
                ball(x + 20, y - 85, "h", 15)
    text(360, 340, "Three OH groups on a metal surface")
    save("ec_catalyst_surface", 369)

    for k, (x, y, name) in enumerate(
        [
            (119, 55, "Pure metal"),
            (355, 55, "Mixed alloy"),
            (591, 55, "Ordered alloy"),
            (230, 255, "Overlayer"),
            (484, 255, "Five elements"),
        ]
    ):
        text(x, y, name)

        def pattern(i, j):
            return [
                "v",
                "vvtvttv"[(i * 4 + j * 2 + i * j) % 7],
                "vt"[(i + j) % 2],
                "t" if j == 0 else "v",
                "vatpr"[(i * [2, 4, 1, 3][j] + j) % 5],
            ][k]

        slab(x - 5, y + 50, 5, 4, 20, pattern)
    save("ec_catalyst_types", 425)

    for k, (title, formulas) in enumerate(
        [
            ("O and H", ["OH", "OOH"]),
            ("One carbon", ["CO", "COO"]),
            ("Two carbons", ["CC", "CCO"]),
            ("Nitrogen", ["NN", "NO"]),
        ]
    ):
        x = 90 + 180 * k
        text(x, 49, title, ink, 21)
        for j, s in enumerate(formulas):
            y = 131 + j * 113
            if s == "COO":
                s = "OCO"
            line(x - 21 * (len(s) - 1), y, x + 21 * (len(s) - 1), y, muted, 6)
            for a, atom in enumerate(s):
                u = x + 42 * a - 21 * (len(s) - 1)
                ball(u, y, {"O": "r", "H": "h", "C": "p", "N": "t"}[atom], 18)
                text(u, y + 7, atom, ink, 19)
    text(360, 315, "Selected groups of atoms", muted, 22)
    save("ec_adsorbates", 340)

    for k, title in enumerate(
        ["Bulk oxide", "Termination", "Adsorption", "Relaxation"]
    ):
        x = 90 + 180 * k
        text(x, 43, title, ink, 22)
        slab(x - 4, 159, 4, 4, 17, lambda i, j: "v" if j % 2 == 0 else "r")
        if k == 0:
            slab(x - 4, 108, 4, 2, 17, lambda i, j: "v" if j % 2 == 0 else "r")
        if k >= 1:  # the cut leaves oxygen atoms with bare metal between them
            for u in (-50, 42):
                ball(x + u, 133, "r", 13)
        if k >= 2:
            y = 90 if k == 2 else 122
            line(x + 10, y, x + 10, 152, muted, 4)
            ball(x + 10, y, "r", 15)
            ball(x + 28, y - 15, "h", 10)
        if k < 3:
            arrow(x + 72, 192, x + 104, 192, teal)
    text(360, 302, "Which surface is stable at this pH and potential?", plum)
    save("ec_oer_workflow", 338)

    for k, title in enumerate(["Metal exposed", "Oxygen exposed", "One vacancy"]):
        x = 120 + 240 * k
        text(x, 42, title, ink, 22)
        slab(x - 5, 146, 4, 4, 25, lambda i, j: "v" if j % 2 == 0 else "r")
        if k:
            for i in (-1, 0, 1):
                if k == 2 and i == 0:
                    add(
                        f'<circle cx="{x}" cy="105" r="19" fill="none" stroke="{rose}" stroke-dasharray="5 4" stroke-width="3"/>'
                    )
                else:
                    ball(x + 50 * i, 105, "r", 20)
    text(360, 333, "Same crystal orientation", muted)
    save("ec_oxide_terminations", 369)

    for k, title in enumerate(["On a metal site", "On lattice oxygen"]):
        x = 180 + k * 360
        text(x, 41, title)
        slab(x - 7, 200, 5, 3, 28, lambda i, j: "v" if j % 2 == 0 else "r")
        for i in (-2, -1, 0, 1, 2):
            if i or k:
                ball(x - 7 + i * 56, 155, "r", 19)
        y = 155 - 41 * k
        line(x - 7, y + 15, x - 7, y + 35, ink, 5)
        ball(x - 7, y, "a", 21)
        if k == 0:
            ball(x + 12, y - 22, "h", 12)
        text(x, 352, ["OH on metal", "O–O pair"][k], plum)
    save("ec_oxide_adsorbates", 384)

    for k, title in enumerate(["Vacuum", "Water and ions"]):
        x = 180 + 360 * k
        text(x, 43, title)
        slab(x - 7, 284, 6, 3, 26)
        line(x - 33, 277, x - 33, 224, muted, 5)
        ball(x - 33, 222, "r", 19)
        ball(x - 13, 204, "h", 12)
        if k:
            for u, v, a in [
                (-110, 130, 1.2),
                (-90, 204, -0.6),
                (-6, 94, 1.2),
                (66, 152, 3.2),
                (108, 228, 0.25),
            ]:
                water(x + u, v, a)
            for u, v, s, c in [(-51, 139, "−", plum), (37, 230, "+", teal)]:
                box(x + u - 20, v - 20, 40, 40, c, 20)
                text(x + u, v + 8, s, white)
    save("ec_solid_liquid_overview", 380)


def alignment():
    # Invented fragments for explaining alignment columns only.
    rows = ["MAVK–GLTPE", "MALKAGITPD", "MSVK–GITAE", "MTLKAGLTAD"]
    for j, s in enumerate(rows):
        text(64, 100 + j * 52, f"Seq {j + 1}", muted, 21)
        for i, ch in enumerate(s):
            x, y = 147 + i * 56, 92 + j * 52
            fill = (
                violet
                if len({r[i] for r in rows}) == 1
                else b.TEAL_LIGHT
                if ch == "–"
                else b.PURPLE_SOFT
            )
            box(x - 24, y - 23, 48, 46, fill, 8)
            text(x, y + 9, ch, white if fill == violet else ink, 26)
    text(316, 39, "Conserved", plum)
    line(315, 45, 315, 62, violet, 3)
    text(371, 324, "Gap", teal)
    line(371, 279, 371, 300, teal, 3)
    save("pd_alignment", 346)

    for i, title in enumerate(["Alignment", "Residue pairs", "3D structure"]):
        x = 120 + i * 240
        text(x, 44, title)
        if i == 0:
            for j in range(5):
                for a in range(7):
                    box(
                        29 + 26 * a,
                        101 + 25 * j,
                        22,
                        21,
                        violet
                        if a in [1, 4]
                        else [b.GRID, b.SPINE, b.PURPLE_LIGHT][(a * j + j) % 3],
                        4,
                    )
        elif i == 1:
            for j in range(7):
                for a in range(7):
                    box(
                        278 + 24 * a,
                        77 + 24 * j,
                        21,
                        21,
                        teal
                        if {a, j} == {1, 4}
                        else b.SPINE
                        if abs(a - j) < 2
                        else b.PURPLE_LIGHT,
                        4,
                    )
        else:
            pts = [
                (523, 204),
                (549, 143),
                (599, 108),
                (664, 137),
                (603, 171),
                (645, 219),
                (567, 225),
            ]
            for a, z in zip(pts, pts[1:]):
                line(*a, *z, muted, 7)
            for a, z in enumerate(pts):
                ball(*z, "t" if a in (1, 4) else "v", 14)
        if i == 0:                                                  # the alignment and the pairs inform each other
            arrow(x + 117, 161, x + 88, 161, violet)
            arrow(x + 117, 161, x + 146, 161, violet)
        if i == 1:
            arrow(x + 98, 161, x + 138, 161, violet)
    text(360, 302, "Sequence and pair information are updated together", plum, 23)
    save("pd_structure_prediction", 341)


def density(x, y, peak):
    for i in range(-5, 6):
        for j in range(-5, 6):
            a = exp(-(((i * i + j * j) ** 0.5 - 3.8) ** 2) / 1.1) * (
                1 + 0.42 * cos(i * 1.4 + j * 0.6)
            )
            add(
                f'<rect x="{x + i * 14 - 6}" y="{y + j * 14 - 6}" width="13" height="13" rx="2" fill="{teal}" opacity="{min(1, 0.07 + a * peak):.2f}"/>'
            )


def research():
    for i, title in enumerate(["Pore + gas", "MADField", "Density"]):
        x = 120 + i * 240
        text(x, 44, title)
        if i == 0:
            for a in range(14):
                ball(x + 72 * cos(a * pi / 7), 165 + 72 * sin(a * pi / 7), "v", 16)
            text(x, 173, "CH₄", teal, 26)
        if i == 1:
            for j in range(4):
                for k in range(4):
                    ball(306 + 36 * j, 111 + 36 * k, "v" if j % 2 else "p", 14)
        if i == 2:
            density(x, 165, 0.85)
        if i < 2:
            arrow(x + 95, 165, x + 144, 165, violet, True)
    for x, name in [(120, "Pressure, T"), (360, "≈ 0.1 s"), (600, "Molecules / Å³")]:
        text(x, 294, name, muted, 22)
    save("madfield_density_map", 324)
    for x, title, desc, shade in [
        (175, "Pretrain on cDFT", "280,000 calculations", 0.52),
        (545, "Fine-tune on GCMC", "14.7× smaller dataset", 0.94),
    ]:
        text(x, 46, title)
        density(x, 163, shade)
        text(x, 289, desc, plum, 23)
    arrow(270, 163, 448, 163, violet, True)
    text(360, 131, "Weights", plum, 21)
    text(360, 204, "transfer", plum, 21)
    save("madfield_training", 317)

    # Training hides part of one crystal. Generation starts from the atom types alone, once per space group.
    def tokens(y, name, letters, fresh=()):
        text(72, y + 8, name, ink, 21)
        for i, ch in enumerate(letters):
            c = {"S": ink, "A": ink, "B": ink, "L": plum, "?": muted}.get(ch, teal)
            box(149 + 45 * i, y - 22, 40, 44, violet if i in fresh else c, 7)
            text(169 + i * 45, y + 8, ch, white, 22)

    text(416, 28, "Training: hide part of a known crystal", plum, 22)
    tokens(68, "Crystal", "SLLLLLLWXYZM")
    tokens(122, "Masked", "SLL?L?LW??ZM")
    tokens(176, "Predicted", "SLLLLLLWXYZM", (3, 5, 8, 9))
    text(416, 246, "Generation: start from the atom types", plum, 22)
    tokens(286, "Start", "???????????M")
    tokens(340, "Sample 1", "A??????????M", (0,))
    tokens(394, "Sample 2", "B??????????M", (0,))
    text(416, 448, "A, B: two likely space groups", muted, 21)
    save("maskgxt_tokens", 470)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    art.colors["h"] = "#EFF3FF"
    charts()
    energy()
    surfaces()
    alignment()
    research()
