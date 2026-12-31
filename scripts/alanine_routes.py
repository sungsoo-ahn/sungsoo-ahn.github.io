"""Two ways to turn one shape of alanine dipeptide into another, and their energies.

    python scripts/alanine_routes.py DATA_DIR

Route 1 moves every atom in a straight line after the best alignment of the two shapes.
Route 2 turns the backbone angles (phi, psi) and lets the other atoms adjust (energy minimization
with the two angles held). Both go from (-75, -20) to (55, 45) degrees. Energies in kT at 300 K,
Amber14 with OBC2 implicit water. Needs numpy and openmm.
"""

from pathlib import Path
import sys

import numpy as np

import simulate_alanine_dipeptide as sim

START, END, FRAMES = (-75, -20), (55, 45), 41


def turn(x, bonds, i, j, degrees):
    """Rotate everything on the far side of the bond i-j around it."""
    seen, stack = {j}, [j]
    while stack:
        a = stack.pop()
        for u, v in bonds:
            for p, q in ((u, v), (v, u)):
                if p == a and q not in seen and (p, q) != (j, i):
                    seen.add(q)
                    stack.append(q)
    k = (x[j] - x[i]) / np.linalg.norm(x[j] - x[i])
    ids, t = sorted(seen), np.radians(degrees)
    v, out = x[ids] - x[j], x.copy()
    out[ids] = x[j] + v * np.cos(t) + np.cross(k, v) * np.sin(t) + np.outer(v @ k, k) * (1 - np.cos(t))
    return out


def align(x, ref):
    a, b = x.mean(0), ref.mean(0)
    u, _, vt = np.linalg.svd((x - a).T @ (ref - b))
    return (x - a) @ u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt + b


def main(folder):
    import openmm as mm
    from openmm import app, unit
    model, ff = sim.molecule(*START)
    ids = {(a.residue.name, a.name): a.index for a in model.topology.atoms()}
    phi = [ids[k] for k in (("ACE", "C"), ("ALA", "N"), ("ALA", "CA"), ("ALA", "C"))]
    psi = [ids[k] for k in (("ALA", "N"), ("ALA", "CA"), ("ALA", "C"), ("NME", "N"))]
    bonds = [(b[0].index, b[1].index) for b in model.topology.bonds()]
    contexts, holds = [], []
    for held in (False, True):
        system = ff.createSystem(model.topology, nonbondedMethod=app.NoCutoff)
        if held:
            for atoms in (phi, psi):
                force = mm.CustomTorsionForce("5000*(1-cos(theta-t0))")
                force.addPerTorsionParameter("t0")
                force.addTorsion(*atoms, [0.0])
                system.addForce(force)
                holds.append((force, atoms))
        contexts.append(mm.Context(system, mm.VerletIntegrator(0.001), mm.Platform.getPlatformByName("CPU"), {"Threads": "2"}))
    free, fixed = contexts

    def energy(x):
        free.setPositions(x / 10)
        return free.getState(getEnergy=True).getPotentialEnergy()._value / sim.KT

    def relax(x, angles):
        for (force, atoms), t in zip(holds, angles):
            force.setTorsionParameters(0, *atoms, [np.radians(t)])
            force.updateParametersInContext(fixed)
        fixed.setPositions(x / 10)
        mm.LocalEnergyMinimizer.minimize(fixed, 0.5)
        return fixed.getState(getPositions=True).getPositions(asNumpy=True)._value * 10

    x = relax(np.array(model.positions.value_in_unit(unit.angstrom)), START)
    turned = [x]
    for t in np.linspace(0, 1, FRAMES)[1:]:
        goal = np.array(START) + t * (np.array(END) - np.array(START))
        now = [float(sim.dihedral(x[None], atoms)[0]) for atoms in (phi, psi)]
        step = (goal - now + 180) % 360 - 180
        x = relax(turn(turn(x, bonds, *phi[1:3], step[0]), bonds, *psi[1:3], step[1]), goal)
        turned.append(x)
    turned = np.array([align(v, turned[0]) for v in turned])
    straight = np.array([(1 - t) * turned[0] + t * turned[-1] for t in np.linspace(0, 1, FRAMES)])
    # Face the plane that holds most of the two shapes: x to the right, z up in the render.
    both = np.concatenate([turned[0], turned[-1]])
    center = both.mean(0)
    axes = np.linalg.svd(both - center)[2]
    axes = np.stack([axes[0], np.cross(axes[1], axes[0]), axes[1]])
    straight, turned = (straight - center) @ axes.T, (turned - center) @ axes.T
    e = np.array([energy(v) for v in np.concatenate([straight, turned])])
    e -= e[0]
    middle = straight[FRAMES // 2]
    print("straight line: highest energy", round(e[:FRAMES].max()), "kT, shortest bond at the middle",
          round(min(np.linalg.norm(middle[i] - middle[j]) for i, j in bonds), 2), "A")
    print("turning bonds: highest energy", round(e[FRAMES:].max(), 1), "kT, end", round(e[-1], 1))
    np.savez(folder / "ala_routes.npz", xyz=np.concatenate([straight, turned]), energy=e, bonds=bonds,
             elements=[a.element.symbol for a in model.topology.atoms()], iphi=phi, ipsi=psi)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
