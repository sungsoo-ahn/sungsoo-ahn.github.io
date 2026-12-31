"""LaTeX-set labels as outlines, for the figures that are written as SVG by hand.

An SVG inside an <img> cannot load web fonts, so its text has to be drawn as paths to match
the Roboto and Times labels of the other figures. Needs LaTeX (usetex).
"""

from matplotlib.path import Path
from matplotlib.textpath import TextPath

import generate_fokker_planck_figures  # noqa: F401  (sets the LaTeX fonts of the blog)

LATEX = {"½": r"$\frac{1}{2}$", "−": "$-$", "≈": r"$\approx$", "×": r"$\times$", "→": r"$\rightarrow$",
         "·": r"$\cdot$", "⁺": "$^{+}$", "%": r"\%", "#": r"\#", "*": r"$*$", "Å": r"\AA{}", "³": "$^{3}$"}
LATEX.update({c: f"$_{i}$" for i, c in enumerate("₀₁₂₃₄")})


def tex(label):
    """A plain label with Unicode signs as LaTeX source. Labels that already contain math stay as they are."""
    return label if "$" in label else "".join(LATEX.get(c, c) for c in label)


def outline(x, y, label, color, size=22, anchor="middle"):
    """An SVG path of the label with its baseline at y, centered at x (or starting or ending there)."""
    path = TextPath((0, 0), tex(str(label)), size=size, usetex=True)
    box = path.get_extents()
    x -= {"middle": (box.x0 + box.x1) / 2, "start": box.x0, "end": box.x1}[anchor]
    parts = []
    for points, code in path.iter_segments(curves=True, simplify=False):
        name = {Path.MOVETO: "M", Path.LINETO: "L", Path.CURVE3: "Q", Path.CURVE4: "C", Path.CLOSEPOLY: "Z"}[code]
        pairs = [] if name == "Z" else [f"{x + u:.2f} {y - v:.2f}" for u, v in points.reshape(-1, 2)]
        parts.append(name + " ".join(pairs))
    return f'<path fill="{color}" d="{"".join(parts)}"/>'
