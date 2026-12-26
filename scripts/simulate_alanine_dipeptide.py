"""Plain and metadynamics simulations of alanine dipeptide with OpenMM.

    python scripts/simulate_alanine_dipeptide.py DATA_DIR [NANOSECONDS]

Amber14 with OBC2 implicit water, 300 K, Langevin dynamics, hydrogen mass 3 Da, 4 fs steps.
Two plain runs and six well-tempered metadynamics runs in (phi, psi), each on one core.
Needs numpy and openmm, which are not in pyproject.toml.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

KT = 0.0083144626 * 300          # kJ/mol
GAMMA, HEIGHT, WIDTH, EVERY = 10.0, 1.2, 0.35, 250      # hills once per picosecond
GRID = 121


def place(a, b, c, length, angle, dihedral):
    """Fourth atom from a bond length, an angle, and a dihedral (degrees)."""
    angle, dihedral = np.radians([angle, dihedral])
    u = (c - b) / np.linalg.norm(c - b)
    n = np.cross(b - a, u)
    n /= np.linalg.norm(n)
    return c + length * (-np.cos(angle) * u + np.sin(angle) * (np.cos(dihedral) * np.cross(n, u)
                                                                 + np.sin(dihedral) * n))


def molecule(phi=-75, psi=60):
    from openmm import app, unit
    start = np.array([0, 1.0, 0])
    m1, c1 = np.zeros(3), np.array([1.52, 0, 0])
    n1, o1 = place(start, m1, c1, 1.34, 116.5, 180), place(start, m1, c1, 1.23, 120.5, 0)
    ca = place(m1, c1, n1, 1.46, 122, 180)
    c2, cb = place(c1, n1, ca, 1.52, 110, phi), place(c1, n1, ca, 1.53, 110, phi - 120)
    n2, o2 = place(n1, ca, c2, 1.34, 116.5, psi), place(n1, ca, c2, 1.23, 120.5, psi + 180)
    m2 = place(ca, c2, n2, 1.46, 122, 180)
    atoms = [("CH3", "ACE", m1), ("C", "ACE", c1), ("O", "ACE", o1), ("N", "ALA", n1), ("CA", "ALA", ca),
             ("CB", "ALA", cb), ("C", "ALA", c2), ("O", "ALA", o2), ("N", "NME", n2), ("C", "NME", m2)]
    top = app.Topology()
    chain, residues = top.addChain(), {}
    for name, res, _ in atoms:
        if res not in residues:
            residues[res] = top.addResidue(res, chain)
        top.addAtom(name, app.element.get_by_symbol(name[0]), residues[res])
    top.createStandardBonds()
    ff = app.ForceField("amber14-all.xml", "implicit/obc2.xml")
    model = app.Modeller(top, np.array([p for *_, p in atoms]) / 10 * unit.nanometer)
    model.addHydrogens(ff)
    return model, ff


def run(job):
    folder, kind, seed, ns = job
    import openmm as mm
    from openmm import app, unit
    model, ff = molecule()
    system = ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff, constraints=app.HBonds,
                             hydrogenMass=3 * unit.dalton)
    ids = {(a.residue.name, a.name): a.index for a in model.topology.atoms()}
    phi = [ids[k] for k in (("ACE", "C"), ("ALA", "N"), ("ALA", "CA"), ("ALA", "C"))]
    psi = [ids[k] for k in (("ALA", "N"), ("ALA", "CA"), ("ALA", "C"), ("NME", "N"))]
    cvs = []
    for atoms in (phi, psi):
        force = mm.CustomTorsionForce("theta")
        force.addTorsion(*atoms)
        cvs.append(force)
    meta = None
    if kind == "meta":
        variables = [app.BiasVariable(f, -np.pi, np.pi, WIDTH, True, GRID) for f in cvs]
        meta = app.Metadynamics(system, variables, 300 * unit.kelvin, GAMMA, HEIGHT, EVERY)
    integrator = mm.LangevinMiddleIntegrator(300 * unit.kelvin, 1 / unit.picosecond, 4 * unit.femtosecond)
    integrator.setRandomNumberSeed(seed)
    sim = app.Simulation(model.topology, system, integrator,
                         mm.Platform.getPlatformByName("CPU"), {"Threads": "1"})
    sim.context.setPositions(model.positions)
    sim.minimizeEnergy()
    sim.context.setVelocitiesToTemperature(300 * unit.kelvin, seed)
    count = int(ns * 1000)
    xyz, bias = np.empty((count, system.getNumParticles(), 3), np.float32), []
    for i in range(count):
        meta.step(sim, EVERY) if meta else sim.step(EVERY)
        xyz[i] = sim.context.getState(getPositions=True).getPositions(asNumpy=True)._value * 10
        if meta and (i + 1) % 20 == 0:
            bias.append(-meta.getFreeEnergy()._value * (GAMMA - 1) / GAMMA / KT)
    bonds = [(b[0].index, b[1].index) for b in model.topology.bonds()]
    np.savez_compressed(folder / f"ala_{kind}_{seed}.npz", xyz=xyz, bias=np.array(bias, np.float32),
                        phi=dihedral(xyz, phi), psi=dihedral(xyz, psi), bonds=bonds, iphi=phi, ipsi=psi,
                        elements=[a.element.symbol for a in model.topology.atoms()])
    return kind, seed


def dihedral(xyz, atoms):
    a, b, c, d = (xyz[:, i] for i in atoms)
    u, v, w = b - a, c - b, d - c
    n, m = np.cross(u, v), np.cross(v, w)
    return np.degrees(np.arctan2((np.cross(n, m) * v).sum(1) / np.linalg.norm(v, axis=1), (n * m).sum(1)))


if __name__ == "__main__":
    folder = Path(sys.argv[1])
    ns = float(sys.argv[2]) if len(sys.argv) > 2 else 8
    jobs = [(folder, "plain", s, ns) for s in (1, 2)] + [(folder, "meta", s, ns) for s in range(1, 7)]
    with ProcessPoolExecutor(len(jobs)) as pool:
        for done in pool.map(run, jobs):
            print(*done, flush=True)
