"""Compute the H2 results shown in the quantum chemistry post.

    python scripts/quantum_chemistry_model.py DATA_DIR [curves bond pair scf potential wells matrices electrons shots clamped ...]

Needs PySCF 2.9 (not in pyproject.toml: `uv pip install --only-binary pyscf pyscf==2.9.0`) and scikit-image.
Full CI is exact within the basis for two electrons, so it serves as the reference. Atomic units throughout.
"""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np
from pyscf import dft, fci, gto, scf

BASIS = "cc-pvqz"
BOHR = 0.529177210903                  # angstrom
EV, KCAL = 27.211386, 627.5095
RE = 1.401                             # equilibrium distance


def h2(R, basis=BASIS, spin=0):
    return gto.M(atom=[("H", (-R / 2, 0, 0)), ("H", (R / 2, 0, 0))], unit="B", basis=basis, spin=spin, verbose=0)


def exact(mol):
    """Full CI energy, orbitals C, and CI matrix c with Psi(r1, r2) = sum c_ab phi_a(r1) phi_b(r2)."""
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    solver = fci.direct_spin0.FCI(mol)
    solver.conv_tol = 1e-11
    n = mf.mo_coeff.shape[1]
    h1 = mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff
    from pyscf import ao2mo
    e, c = solver.kernel(h1, ao2mo.kernel(mol, mf.mo_coeff), n, 2)
    return e + mol.energy_nuc(), mf, c


def density(mol, P, points):
    ao = mol.eval_gto("GTOval", points)
    return np.einsum("pi,ij,pj->p", ao, P, ao, optimize=True)


def energies(R):
    """Exact, Hartree-Fock, PBE, and LDA energies at one distance, all with doubly occupied orbitals."""
    mol = h2(R)
    e, mf, _ = exact(mol)
    row = [e, mf.e_tot]
    for xc in ("pbe", "lda,vwn"):
        ks = dft.RKS(mol, xc=xc)
        ks.kernel(dm0=mf.make_rdm1())
        if not ks.converged:
            ks = ks.newton()
            ks.kernel(ks.mo_coeff, ks.mo_occ)
        assert ks.converged, (xc, R)
        row.append(ks.e_tot)
    return row


def curves(out):
    grid = np.unique(np.r_[np.linspace(0.75, 3, 22), np.linspace(3, 7.5, 13), RE])
    with ProcessPoolExecutor(5) as pool:
        table = np.array(list(pool.map(energies, grid)))
    keep = dict(zip(("fci", "hf", "pbe", "lda"), table.T))
    atoms = {}
    atom = gto.M(atom="H", basis=BASIS, spin=1, verbose=0)
    for name, xc in (("pbe", "pbe"), ("lda", "lda,vwn")):
        atoms[name] = dft.UKS(atom, xc=xc).run().e_tot
    atoms["fci"] = atoms["hf"] = scf.UHF(atom).run().e_tot
    i = np.argmin(np.abs(grid - RE))
    for k, v in keep.items():
        v = keep[k] = np.array(v)
        print(f"{k}: E(Re)={v[i]:.5f} minimum at {grid[v.argmin()] * BOHR:.3f} A, atom {atoms[k]:.5f}, "
              f"binding {(2 * atoms[k] - v[i]) * EV:.2f} eV = {(2 * atoms[k] - v[i]) * KCAL:.1f} kcal/mol, "
              f"E(4 A)-2E(H) = {(v[-1] - 2 * atoms[k]) * EV:.2f} eV")
    print(f"correlation energy at Re {(keep['fci'][i] - keep['hf'][i]) * KCAL:.1f} kcal/mol, "
          f"share {(keep['fci'][i] - keep['hf'][i]) / keep['fci'][i] * 100:.1f}%")
    np.savez(out / "curves.npz", R=grid, **keep, **{f"atom_{k}": v for k, v in atoms.items()})


def bond(out):
    """Density isosurfaces of the exact ground state while the nuclei approach each other."""
    from skimage.measure import marching_cubes
    u = np.linspace(0, 1, 30)
    R = 6.0 + (0.9 - 6.0) * u * u * (3 - 2 * u)
    s = np.linspace(0, 1, 9)[1:]
    R = np.r_[R, 0.9 + (RE - 0.9) * s * s * (3 - 2 * s)]
    x, y = np.linspace(-6.4, 6.4, 129), np.linspace(-3.6, 3.6, 73)
    P3 = np.stack(np.meshgrid(x, y, y, indexing="ij"), -1).reshape(-1, 3)
    save, energy = {}, []
    levels = (0.012, 0.06, 0.18)
    for f, r in enumerate(R):
        mol = h2(r, "cc-pvtz")
        _, mf, c = exact(mol)
        D = mf.mo_coeff @ (2 * c @ c.T) @ mf.mo_coeff.T
        rho = density(mol, D, P3).reshape(len(x), len(y), len(y))
        if f in (0, len(R) - 1):
            print(f"bond {f}: electrons on the grid {rho.sum() * (x[1] - x[0]) * (y[1] - y[0]) ** 2:.3f}")
        for k, level in enumerate(levels):
            v, t, _, _ = marching_cubes(rho, level, spacing=(x[1] - x[0], y[1] - y[0], y[1] - y[0]))
            save[f"v{k}_{f}"], save[f"t{k}_{f}"] = v + [x[0], y[0], y[0]], t
    np.savez(out / "bond.npz", R=R, levels=levels, **save)


def clamped(out):
    """Born-Oppenheimer in two steps: densities at fixed distances, then classical protons on the energy curve (needs curves)."""
    from scipy.integrate import solve_ivp
    from scipy.interpolate import CubicSpline
    from skimage.measure import marching_cubes
    c = np.load(out / "curves.npz")
    V = CubicSpline(c["R"], c["fci"])
    mass, start = 1836.153 / 2, 1.1 / BOHR            # reduced mass of two protons; released at rest at 1.1 angstrom
    stop = lambda t, y: y[1]
    stop.terminal, stop.direction = True, 1
    run = solve_ivp(lambda t, y: [y[1] / mass, -V(y[0], 1)], (0, 2000), [start, 0], events=stop, dense_output=True, rtol=1e-9, atol=1e-9)
    half = run.t[-1]                                  # from the outer to the inner turning point; the way back is the mirror image
    fs = 0.02418884
    t = np.linspace(0, half, 17)
    held = np.array([0.5, 0.6, 0.74, 0.9, 1.1, 1.4, 1.8]) / BOHR
    R = np.r_[held, run.sol(t)[0]]
    mol = h2(RE, "aug-cc-pvtz")
    mf = scf.RHF(mol).run()
    from pyscf import ao2mo
    n = mf.mo_coeff.shape[1]
    solver = fci.direct_spin0.FCI(mol)
    e = solver.kernel(mf.mo_coeff.T @ mf.get_hcore() @ mf.mo_coeff, ao2mo.kernel(mol, mf.mo_coeff), n, 2, nroots=3)[0]
    small = 2 * np.pi * np.sqrt(mass / V(RE, 2)) * fs
    print(f"clamped: inner turning point {R[-1] * BOHR:.3f} A, period {2 * half * fs:.2f} fs, small vibration {small:.2f} fs; "
          f"singlet gaps {(e[1:] - e[0]) * EV} eV, beat period {2 * np.pi / (e[1] - e[0]) * fs:.3f} fs")
    x, y = np.linspace(-5.4, 5.4, 109), np.linspace(-3.6, 3.6, 73)
    P3 = np.stack(np.meshgrid(x, y, y, indexing="ij"), -1).reshape(-1, 3)
    save = {}
    for f, r in enumerate(R):
        mol = h2(r, "cc-pvtz")
        _, mf, ci = exact(mol)
        rho = density(mol, mf.mo_coeff @ (2 * ci @ ci.T) @ mf.mo_coeff.T, P3).reshape(len(x), len(y), len(y))
        for k, level in enumerate((0.012, 0.06, 0.18)):
            v, tri, _, _ = marching_cubes(rho, level, spacing=(x[1] - x[0], y[1] - y[0], y[1] - y[0]))
            save[f"v{k}_{f}"], save[f"t{k}_{f}"] = v + [x[0], y[0], y[0]], tri
    np.savez(out / "clamped.npz", R=R, held=len(held), time=t * fs, energy=V(R), speed=run.sol(t)[1] / mass,
             beat=2 * np.pi / (e[1] - e[0]) * fs, **save)


def pair(out):
    """Where is electron 2, given electron 1? Three wavefunctions of a stretched H2."""
    R = 3.0
    mol = h2(R)
    _, mf, c = exact(mol)
    C = mf.mo_coeff
    n = C.shape[1]
    hf = np.zeros((n, n))
    hf[0, 0] = 1
    trip = np.zeros((n, n))                   # same spin: determinant of the two lowest orbitals
    tm = scf.ROHF(h2(R, spin=2)).run()
    trip[0, 1], trip[1, 0] = 2 ** -0.5, -2 ** -0.5
    x, y = np.linspace(-4.2, 4.2, 141), np.linspace(-2.6, 2.6, 88)
    X, Y = np.meshgrid(x, y, indexing="ij")
    plane = np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()]
    phase = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    x1 = -2.1 * np.cos(phase)
    y1 = 0.75 * np.sin(phase)
    first = np.c_[x1, y1, 0 * x1]
    a2, a1 = mol.eval_gto("GTOval", plane), mol.eval_gto("GTOval", first)
    res = {}
    for name, coef, M in (("hf", C, hf), ("same", tm.mo_coeff, trip), ("exact", C, c)):
        phi1, phi2 = a1 @ coef, a2 @ coef
        psi = phi1 @ M @ phi2.T
        norm = ((phi1 @ M) ** 2).sum(1)          # integral over all r2, by orthonormality
        res[name] = (psi ** 2 / norm[:, None]).reshape(len(first), len(x), len(y))
        # probability that both electrons are on the same side of the bond midplane
        S = side_overlap(mol, coef)
        T = np.eye(coef.shape[1]) - S
        same = np.einsum("ab,cd,ac,bd", M, M, S, S) + np.einsum("ab,cd,ac,bd", M, M, T, T)
        print(f"pair {name}: norm {np.sum(M ** 2):.4f}, P(both on the same side) = {same:.3f}")
    np.savez(out / "pair.npz", R=R, x=x, y=y, first=first, **res)


def side_overlap(mol, coef):
    g = dft.gen_grid.Grids(mol)
    g.level = 5
    g.build()
    ao = mol.eval_gto("GTOval", g.coords) @ coef
    w = g.weights * (g.coords[:, 0] < 0) + 0.5 * g.weights * (g.coords[:, 0] == 0)
    return ao.T @ (ao * w[:, None])


def loop(ks, P, mix, steps):
    S, h = ks.get_ovlp(), ks.get_hcore()
    keep, energy = [P], []
    for _ in range(steps):
        v = ks.get_veff(dm=P)
        energy.append(float(ks.energy_tot(P, h, v)))
        e, C = ks.eig(h + v, S)
        new = 2 * C[:, :1] @ C[:, :1].T
        P = (1 - mix) * P + mix * new
        keep.append(P)
    return np.array(keep), np.array(energy)


def scf_loop(out):
    mol = h2(RE)
    ks = dft.RKS(mol, xc="pbe").run(conv_tol=1e-12)
    ref, eref = ks.make_rdm1(), ks.e_tot
    h, S = ks.get_hcore(), ks.get_ovlp()
    _, C = ks.eig(h, S)
    start = 2 * C[:, :1] @ C[:, :1].T            # orbital of a single electron: no repulsion
    x, y = np.linspace(-3.4, 3.4, 161), np.linspace(-2.6, 2.6, 124)
    X, Y = np.meshgrid(x, y, indexing="ij")
    plane = np.c_[X.ravel(), Y.ravel(), 0 * X.ravel()]
    g = ks.grids
    res = {}
    for name, mix in (("plain", 1.0), ("half", 0.7)):
        Ps, es = loop(ks, start, mix, 14)
        gap = [float(np.sum(g.weights * np.abs(density(mol, P - ref, g.coords)))) for P in Ps]
        res[f"{name}_rho"] = np.array([density(mol, P, plane).reshape(X.shape) for P in Ps])
        res[f"{name}_gap"], res[f"{name}_energy"] = np.array(gap), es - eref
        width = [np.trace(P @ mol.intor("int1e_r2")) / 2 for P in Ps]
        print(name, "density error", np.array2string(np.array(gap), precision=2), "\n   <r^2>", np.round(width, 3),
              "\n   energy error", np.array2string(es - eref, precision=2))
    np.savez(out / "scf.npz", x=x, y=y, ref=density(mol, ref, plane).reshape(X.shape), **res)


def potential(out):
    """The Kohn-Sham potential of H2 along the bond axis (LDA), term by term."""
    mol = h2(RE)
    ks = dft.RKS(mol, xc="lda,vwn").run(conv_tol=1e-12)
    P = ks.make_rdm1()
    x = np.linspace(-4.5, 4.5, 721)
    pts = np.c_[x, 0 * x, 0 * x]
    vext = -1 / np.abs(x - RE / 2) - 1 / np.abs(x + RE / 2)
    vh = []
    for p in pts:
        with mol.with_rinv_origin(p):
            vh.append(np.einsum("ij,ij", mol.intor("int1e_rinv"), P))
    rho = density(mol, P, pts)
    vxc = dft.libxc.eval_xc("lda,vwn", rho, spin=0, deriv=1)[1][0]
    print("potential: LDA orbital energy", ks.mo_energy[0], "mid-bond terms", vext[360], vh[360], vxc[360])
    np.savez(out / "potential.npz", x=x, ext=vext, hartree=vh, xc=vxc, rho=rho, eps=ks.mo_energy[0])


def wells(out):
    """One electron around the two protons of H2: the box problem with the walls replaced by the nuclei."""
    from scipy.linalg import eigh
    mol = h2(RE, "aug-cc-pvqz")
    e, C = eigh(scf.hf.get_hcore(mol), mol.intor("int1e_ovlp"))
    x = np.linspace(-5, 5, 1001)
    pts = np.c_[x, 0 * x, 0 * x]
    phi = mol.eval_gto("GTOval", pts) @ C[:, :2]
    phi *= np.sign(phi[430])                     # both positive on the left atom
    print("wells: energies of one electron around the nuclei of H2", e[:4])
    X, Y = np.linspace(-4.2, 4.2, 281), np.linspace(-2.6, 2.6, 175)
    plane = np.stack([*np.meshgrid(X, Y, indexing="ij"), np.zeros((281, 175))], -1).reshape(-1, 3)
    sheet = (mol.eval_gto("GTOval", plane) @ C[:, :2]).T.reshape(2, 281, 175)
    sheet *= np.sign(sheet[:, 110, 87])[:, None, None]
    np.savez(out / "wells.npz", x=x, v=-1 / np.abs(x - RE / 2) - 1 / np.abs(x + RE / 2), phi=phi, e=e[:2], X=X, Y=Y, sheet=sheet, R=RE)


def electrons(out):
    """What can be said about the two electrons of H2 at its bond length (numbers in the text)."""
    mol = h2(RE)
    e, mf, c = exact(mol)
    C, n = mf.mo_coeff, len(c)
    g = dft.gen_grid.Grids(mol)
    g.level = 5
    g.build()
    rho = density(mol, C @ (2 * c @ c.T) @ C.T, g.coords)
    print("electrons: inside the drawn surfaces", {v: round(float((rho * g.weights)[rho > v].sum()), 2) for v in (0.012, 0.06, 0.18)})
    from pyscf import ao2mo
    same = fci.direct_spin1.FCI(mol).kernel(C.T @ mf.get_hcore() @ C, ao2mo.kernel(mol, C), n, (2, 0))[0] + mol.energy_nuc()
    print(f"electrons: energy with opposite spins {e:.3f}, with the same spin {same:.3f}")
    rng = np.random.default_rng(1)
    x = rng.normal(size=(4000, 2, 3))

    def weight(x):
        a, b = (mol.eval_gto("GTOval", x[:, k]) @ C for k in (0, 1))
        return np.einsum("pi,ij,pj->p", a, c, b, optimize=True) ** 2
    w, far, side = weight(x), [], []
    for step in range(700):
        y = x + 0.55 * rng.normal(size=x.shape)
        v = weight(y)
        ok = rng.random(len(x)) * w < v
        x[ok], w[ok] = y[ok], v[ok]
        if step >= 200 and step % 5 == 0:
            far.append(np.linalg.norm(x[:, 0] - x[:, 1], axis=1).mean())
            side.append((x[:, 0, 0] * x[:, 1, 0] > 0).mean())
    print(f"electrons: mean distance {np.mean(far) * BOHR:.3f} A, both on the same side {np.mean(side):.3f}")


def shots(out):
    """Repeated measurements of both electrons of H2: positions for the scene and distances for the plot."""
    mol = h2(RE, "cc-pvtz")
    _, mf, c = exact(mol)
    rng = np.random.default_rng(7)
    n = 8000
    x = rng.normal(size=(n, 2, 3))

    def weight(x):
        a, b = (mol.eval_gto("GTOval", x[:, k]) @ mf.mo_coeff for k in (0, 1))
        return np.einsum("pi,ij,pj->p", a, c, b, optimize=True) ** 2
    w, same, other = weight(x), [], []
    for step in range(1800):
        y = x + 0.55 * rng.normal(size=x.shape)
        v = weight(y)
        ok = rng.random(n) * w < v
        x[ok], w[ok] = y[ok], v[ok]
        if step >= 300 and step % 10 == 0:
            # The walkers are independent, so electrons of different walkers belong to different measurements.
            same.append(np.linalg.norm(x[:, 0] - x[:, 1], axis=1))
            other.append(np.linalg.norm(x[:, 0] - np.roll(x[:, 1], 1, axis=0), axis=1))
    same, other = np.concatenate(same) * BOHR, np.concatenate(other) * BOHR
    print(f"shots: mean distance {same.mean():.3f} A in one measurement, {other.mean():.3f} A between two, {len(same)} pairs")
    edges = np.linspace(0, 4, 101)
    pdf = [np.histogram(d, edges, density=True)[0] for d in (same, other)]
    np.savez(out / "shots.npz", x=x[:400], r=(edges[1:] + edges[:-1]) / 2, same=pdf[0], other=pdf[1], mean=[same.mean(), other.mean()])


def matrices(out):
    mol = h2(RE, "6-31g")
    ks = dft.RKS(mol, xc="pbe").run(conv_tol=1e-12)
    F, S, C = ks.get_fock(), ks.get_ovlp(), ks.mo_coeff
    C = C * np.sign(C[0])
    print("matrices: residual", np.abs(F @ C - S @ C * ks.mo_energy).max(), "occupied energy", ks.mo_energy[0],
          "Tr(PS)", np.trace(ks.make_rdm1() @ S), "E", ks.e_tot, "2 eps", 2 * ks.mo_energy[0])
    x = np.linspace(-4, 4, 500)
    ao = mol.eval_gto("GTOval", np.c_[x, 0 * x, 0 * x])
    np.savez(out / "matrices.npz", F=F, S=S, C=C, P=ks.make_rdm1(), eps=ks.mo_energy, x=x, ao=ao)


def mixing(out):
    """The four basis functions of H2 turn into its orbitals: first S becomes the identity, then F becomes diagonal."""
    from scipy.linalg import eigh, expm, logm
    mol = h2(RE, "6-31g")
    ks = dft.RKS(mol, xc="pbe").run(conv_tol=1e-12)
    F, S = ks.get_fock(), ks.get_ovlp()
    s, U = eigh(S)
    apart = lambda t: U @ np.diag(s ** (-t / 2)) @ U.T             # t = 1 makes the functions orthonormal and changes them least
    eps, V = eigh(apart(1) @ F @ apart(1))
    V[:, 0] *= np.sign(V[:, 0].sum())
    V[:, 3] *= np.sign(np.linalg.det(V))                           # a rotation, so that it can be done in small steps
    turn = np.real(logm(V))
    ease = lambda n: 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
    steps = [np.eye(4)] + [apart(t) for t in ease(10)] + [apart(1) @ expm(t * turn) for t in ease(14)]
    T = np.array(steps)
    Ss, Fs = np.einsum("tai,ab,tbj->tij", T, S, T), np.einsum("tai,ab,tbj->tij", T, F, T)
    c = ks.mo_coeff[:, 0]
    share = np.outer(c, c) * S
    print("mixing: S at the stages", np.abs(Ss[10] - np.eye(4)).max(), "F at the end", np.abs(Fs[-1] - np.diag(ks.mo_energy)).max(),
          "energies", ks.mo_energy, "\n   total probability: diagonal", np.trace(share), "pairs", share.sum() - np.trace(share))
    # The half disk behind the bond, and the bond itself, for the surfaces.
    side, m, k = 4.2, 240, 200
    r, a = np.linspace(0, side, m), np.linspace(0, np.pi, k)
    half = np.c_[(r[:, None] * np.cos(a)).ravel(), (r[:, None] * np.sin(a)).ravel(), np.zeros(m * k)]
    line = np.unique(np.r_[np.linspace(-side, side, 500), -RE / 2, RE / 2])
    # Products of two functions, added up over the direction perpendicular to the page.
    x, y, z = np.linspace(-3.6, 3.6, 121), np.linspace(-3.6, 3.6, 121), np.linspace(-9, 9, 181)
    flat = 0
    for h in z:
        ao = mol.eval_gto("GTOval", np.array([(u, v, h) for v in y for u in x])).reshape(len(y), len(x), 4)
        flat = flat + np.einsum("yxi,yxj->ijyx", ao, ao) * (z[1] - z[0])
    plane = mol.eval_gto("GTOval", np.array([(u, v, 0) for v in y for u in x])).reshape(len(y), len(x), 4)
    np.savez(out / "mixing.npz", T=T, S=Ss, F=Fs, eps=ks.mo_energy, share=share, m=m, k=k, side=side, half=half, line=line, x=x, y=y, plane=plane,
             products=flat, on_half=mol.eval_gto("GTOval", half), on_line=mol.eval_gto("GTOval", np.c_[line, 0 * line, 0 * line]))


JOBS = dict(curves=curves, bond=bond, pair=pair, scf=scf_loop, potential=potential, wells=wells, matrices=matrices,
            electrons=electrons, shots=shots, clamped=clamped, mixing=mixing)

if __name__ == "__main__":
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for job in sys.argv[2:] or JOBS:
        JOBS[job](folder)
