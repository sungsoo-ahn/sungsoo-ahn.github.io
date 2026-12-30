"""Label the Blender renders of the protein design post.

    uv run --with scikit-image python scripts/prepare_protein_scenes.py DATA_DIR JOB   # structures, surface, funnel
    blender -b --factory-startup -P scripts/render_proteins.py -- DATA_DIR SCENE       # for each scene
    python scripts/generate_protein_structure_figures.py DATA_DIR [name ...]

Colors: purple is the protein in focus, pale lavender its surroundings, teal a beta strand,
amber a hydrophobic side chain, rose a contact with another molecule.
"""

from pathlib import Path
import sys

import matplotlib.pyplot as plt

import blog_figure_style as bfs
from generate_fokker_planck_figures import OUT, WIDTH, animate, canvas, feathered
import protein_geometry as pg

AMBER, ROSE = "#B7791F", "#C7506B"


def picture(fig, box, path, margin=0.03):
    ax = fig.add_axes(box)
    image = feathered(path, margin)
    alpha = image[..., 3:]                               # flatten first: resampling alpha leaves dark outlines
    ax.imshow(image[..., :3] * alpha + 1 - alpha, interpolation="lanczos")
    ax.axis("off")
    return ax


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=250)            # renders are pixels, so an SVG would only add weight
    plt.close(fig)


def amino(folder):
    fig = plt.figure(figsize=(WIDTH, WIDTH * 0.7), facecolor="white")
    ax = picture(fig, [0, 0, 1, 1], folder / "amino.png", 0.001)
    w, h = ax.get_xlim()[1], ax.get_ylim()[0]
    per = w / 60                                         # pixels in one angstrom
    at = lambda x, z: (w / 2 + (x - 26.4) * per, h / 2 - (z + 11.0) * per * 0.995)
    rows = [("hydrophobic", AMBER, 0, 6.6, "GAPVLIMFW"), ("polar", bfs.MUTED, 1, 8.6, "STCNQY"),
            ("positive", bfs.MUTED, 2, 8.6, "KRH"), ("negative", bfs.MUTED, 2, 8.6, "    DE")]
    for title, color, i, step, letters in rows:
        first = len(letters) - len(letters.strip())
        for j, c in enumerate(letters):
            if c != " ":
                x, y = at(j * step, -13.0 * i - 3.3)
                ax.text(x, y, c, ha="center", va="center", fontsize=11, color=color)
        ax.text(*at((first + len(letters) - 1) / 2 * step, -13.0 * i - 5.2), title, ha="center", va="center",
                fontsize=10.5, color=color)
    save(fig, "pd_side_chains")


def levels(folder):
    chain = pg.read_chains(folder / "4HHB.cif")["A"]
    text = [(pg.ONE[x.name], 53 <= x.number <= 71) for x in chain]
    fig = plt.figure(figsize=(WIDTH, 3.0), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    per = 12
    for k, (c, hot) in enumerate(text):
        ax.text(0.012 + 0.0168 * (k % per), 0.80 - 0.0515 * (k // per), c, ha="center", va="center", fontsize=7.6,
                color=bfs.PURPLE if hot else "#A79BBE")
    for box, name in (([0.205, 0.10, 0.22, 0.75], "helix"), ([0.385, 0.10, 0.30, 0.75], "chain"),
                      ([0.665, 0.08, 0.345, 0.80], "all")):
        picture(fig, box, folder / f"levels_{name}.png")
    for x, a, b in ((0.10, "primary", "141 letters"), (0.315, "secondary", "one helix"),
                    (0.535, "tertiary", "one folded chain"), (0.835, "quaternary", "four chains")):
        ax.text(x, 0.93, a, ha="center", va="center", fontsize=11.5)
        ax.text(x, 0.055, b, ha="center", va="center", fontsize=10.5, color=bfs.MUTED)
    save(fig, "pd_levels")


def secondary(folder):
    fig = plt.figure(figsize=(WIDTH, 3.0), facecolor="white")
    picture(fig, [0.0, 0.0, 0.30, 0.90], folder / "secondary_helix.png", 0.001)
    picture(fig, [0.28, 0.02, 0.73, 0.88], folder / "secondary_sheet.png", 0.001)
    fig.text(0.15, 0.94, r"alpha helix", ha="center", va="center", fontsize=11.5, color=bfs.PURPLE)
    fig.text(0.64, 0.94, r"two strands of a beta sheet", ha="center", va="center", fontsize=11.5, color=bfs.TEAL)
    fig.text(0.64, 0.07, "dashed: hydrogen bonds", ha="center", va="center", fontsize=10.5, color=bfs.MUTED)
    save(fig, "pd_helix_sheet")


def interactions(folder):
    fig = plt.figure(figsize=(WIDTH, 4.7), facecolor="white")
    for k, (name, title, note) in enumerate((
            ("packing", "hydrophobic packing", "side chains fill the core"),
            ("hbond", "hydrogen bond", r"N to O: 2.9 \AA"),
            ("salt", "salt bridge", r"negative to positive: 2.8 \AA"),
            ("disulfide", "disulfide bond", r"S to S: 2.0 \AA"))):
        x, y = 0.5 * (k % 2), 0.5 * (1 - k // 2)
        picture(fig, [x + 0.02, y + 0.065, 0.46, 0.365], folder / f"interaction_{name}.png", 0.05)
        fig.text(x + 0.25, y + 0.455, title, ha="center", va="center", fontsize=11.5,
                 color=AMBER if name == "packing" else bfs.TEXT)
        fig.text(x + 0.25, y + 0.045, note, ha="center", va="center", fontsize=10.5, color=bfs.MUTED)
    save(fig, "pd_contacts")


def antibody(folder):
    fig = plt.figure(figsize=(WIDTH, WIDTH * 950 / 1200), facecolor="white")
    picture(fig, [0, 0, 1, 1], folder / "antibody.png")
    for x, y, t, c in ((0.33, 0.965, "light chain", "#8E7DB5"), (0.79, 0.22, "heavy chains", bfs.PURPLE),
                       (0.105, 0.585, "binding loops", ROSE), (0.90, 0.40, "binding loops", ROSE)):
        fig.text(x, y, t, ha="center", va="center", fontsize=12, color=c)
    save(fig, "pd_antibody")


def frame(path, labels, size=(6.0, 4.65), box=(0, 0, 1, 1)):
    fig = plt.figure(figsize=size, dpi=160, facecolor="white")
    picture(fig, box, path)
    for x, y, text, color in labels:
        fig.text(x, y, text, ha="center", va="center", fontsize=13, color=color)
    im = canvas(fig)
    plt.close(fig)
    return im


def core(folder):
    labels = [(0.5, 0.945, "hydrophobic side chains", AMBER), (0.5, 0.05, "most other side chains point out", bfs.MUTED)]
    frames = [frame(folder / f"core_{f:03d}.png", labels) for f in range(48)]
    animate("pd_core", frames, [110] * 48, 0)


def interface(folder):
    out = []
    for f in range(25):
        out.append(frame(folder / f"interface_{f:03d}.png",
                         [(0.83, 0.86, "designed binder", bfs.PURPLE), (0.83, 0.40, "contact surface", ROSE),
                          (0.83, 0.10, "target", "#8E7DB5")]))
    order = list(range(25)) + list(range(23, 0, -1))
    animate("pd_interface", [out[k] for k in order], [1500 if k == 0 else 1800 if k == 24 else 70 for k in order], 24)


def funnel(folder):
    n = len(list(folder.glob("funnel_*.png")))
    labels = [(0.5, 0.955, "unfolded: many shapes, high free energy", bfs.TEXT),
              (0.5, 0.09, "native state: one shape, low free energy", bfs.TEXT)]
    frames = [frame(folder / f"funnel_{f:03d}.png", labels, box=(0.03, 0.05, 0.94, 0.90)) for f in range(n)]
    animate("pd_funnel", frames, [900] + [80] * (n - 2) + [2000], n // 4)


if __name__ == "__main__":
    data = Path(sys.argv[1])
    for name in sys.argv[2:] or ["amino", "levels", "secondary", "interactions", "antibody", "core", "interface", "funnel"]:
        globals()[name](data)
