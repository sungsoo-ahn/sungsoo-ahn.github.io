"""Read a crystal structure from a CIF: the unit cell, and every atom that its symmetry generates.

The files in scripts/cif come from the Crystallography Open Database (public domain) and are named by
their COD number:
    1516287  MOF-5       Lock et al., J. Phys. Chem. C 114, 16181 (2010), 280 K
    1546786  HKUST-1     Getzschmann et al., Microporous Mesoporous Mater. 136, 50 (2010), 77 K
    1517475  Mg-MOF-74   Queen et al., Chem. Sci. 5, 4569 (2014), 10 K, with adsorbed CO2 (left out here)
    4132633  UiO-66      Lee et al., J. Am. Chem. Soc. 140, 8958 (2018), 100 K
"""

from pathlib import Path
import re
import shlex

import numpy as np

FOLDER = Path(__file__).resolve().parent / "cif"


def loops(text):
    """Every loop of a CIF as {column name: values}. Multi-line text fields are dropped."""
    text = re.sub(r"^;.*?^;", "'.'", text, flags=re.S | re.M)
    lines, out, i = text.splitlines(), [], 0
    while i < len(lines):
        if lines[i].strip().lower() != "loop_":
            i += 1
            continue
        names, values, i = [], [], i + 1
        while i < len(lines) and lines[i].strip().startswith("_"):
            names.append(lines[i].split()[0].lower())
            i += 1
        while i < len(lines) and lines[i].strip() and not lines[i].strip().lower().startswith(("_", "loop_", "data_", "#")):
            values += shlex.split(lines[i])
            i += 1
        if len(values) % len(names) == 0:
            out.append({n: values[k::len(names)] for k, n in enumerate(names)})
    return out


def number(s):
    return float(re.sub(r"\(.*", "", s))


def operation(s):
    """'-x+1/2,y,z' as a matrix and a shift."""
    rot, shift = np.zeros((3, 3)), np.zeros(3)
    for row, part in enumerate(s.lower().replace(" ", "").split(",")):
        for sign, term in re.findall(r"([+-]?)([xyz]|\d+/\d+|[\d.]+)", part):
            f = -1.0 if sign == "-" else 1.0
            if term in "xyz":
                rot[row, "xyz".index(term)] = f
            else:
                top, *low = term.split("/")
                shift[row] += f * float(top) / (float(low[0]) if low else 1.0)
    return rot, shift


def read(name, skip=()):
    """Site labels, elements, positions in angstrom, and the cell as rows; `skip` leaves out sites such as guests."""
    text = (FOLDER / f"{name}.cif").read_text(errors="replace")
    a, b, c, al, be, ga = (number(re.search(rf"^_cell_{k}\s+(\S+)", text, re.M)[1]) for k in
                           ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"))
    ca, cb, cg, sg = *np.cos(np.radians([al, be, ga])), np.sin(np.radians(ga))
    y = (ca - cb * cg) / sg
    cell = np.array([[a, 0, 0], [b * cg, b * sg, 0], [c * cb, c * y, c * np.sqrt(1 - cb * cb - y * y)]])
    tables = loops(text)
    ops = next(t[k] for t in tables for k in t if k in ("_symmetry_equiv_pos_as_xyz", "_space_group_symop_operation_xyz"))
    sites = next(t for t in tables if "_atom_site_fract_x" in t)
    labels, elements, xyz = [], [], []
    for k, label in enumerate(sites["_atom_site_label"]):
        if label in skip:
            continue
        r = np.array([number(sites[f"_atom_site_fract_{q}"][k]) for q in "xyz"])
        kind = sites.get("_atom_site_type_symbol", sites["_atom_site_label"])[k]
        pts = np.array([rot @ r + shift for rot, shift in map(operation, ops)]) % 1
        kept = []
        for p in pts:
            if not any(np.linalg.norm(((p - q + 0.5) % 1 - 0.5) @ cell) < 0.05 for q in kept):
                kept.append(p)
        labels += [label] * len(kept)
        elements += [re.match(r"[A-Z][a-z]?", kind)[0]] * len(kept)
        xyz += kept
    return labels, elements, np.array(xyz) @ cell, cell


if __name__ == "__main__":
    from collections import Counter
    for name in sorted(p.stem for p in FOLDER.glob("*.cif")):
        labels, elements, xyz, cell = read(name)
        print(name, np.round(np.linalg.norm(cell, axis=1), 3), len(xyz), dict(Counter(elements)))
