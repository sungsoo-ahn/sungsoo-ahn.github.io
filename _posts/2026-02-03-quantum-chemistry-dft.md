---
layout: post
title: "Quantum Chemistry and DFT"
date: 2026-02-03
last_updated: 2026-12-29
description: "Quantum chemistry and density functional theory: from the Schrödinger equation to Kohn-Sham DFT and modern deep learning approaches."
post_type: tutorial
selected: true
authors: ["Sungsoo Ahn"]
order: 1
series: ml-for-science
series_title: "ML for Science Foundations"
series_description: "A guided route through scientific ML topics: quantum chemistry, equivariant molecular models, electrocatalysis, and protein design."
series_order: 1
categories: [molecular-science]
tags: [quantum-chemistry, density-functional-theory, machine-learning]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: My background is in machine learning, not quantum chemistry or physics. This post is based on material I previously studied with <a href="https://seongsukim-ml.github.io/">Seongsu Kim</a> while working on ML methods for molecular systems, and is written as the introduction I wish I had—one that presents quantum chemistry and DFT in language familiar to ML researchers. Corrections are welcome.</em>
</p>

## Introduction

Quantum chemistry asks a computational question: given a collection of atoms, with their types and positions, predict the system's properties. Total energy, atomic forces, electron density, and vibrational frequencies are all, in principle, determined by one equation: the Schrödinger equation.

The difficulty is that the solution, the wavefunction, is a function from $$\mathbb{R}^{3N}$$ to $$\mathbb{C}$$, where $$N$$ is the number of electrons. The number of coordinates grows linearly with system size, but a direct grid representation requires exponentially many values. The wavefunction cannot be observed directly; we only observe its consequences: energies, densities, and spectra. In ML terms, it is a latent variable.

Two families of methods tackle this problem, differing in what they approximate:

- **Wavefunction theory** (Hartree-Fock, coupled cluster, etc.) approximates the wavefunction directly, using structured functional forms to make this high-dimensional problem tractable.
- **Density functional theory** replaces the wavefunction with the electron density — a 3D function that provably determines all ground-state properties — avoiding an explicit many-electron wavefunction.

Deep learning methods now target both families, parameterizing either the wavefunction or the density functional with neural networks. The rest of this post introduces these ideas from first principles.

### Overview

The computational target is a molecular system's energy and electron density from its atomic structure. The practical workhorse is Kohn-Sham DFT, which solves this through a fixed-point iteration called the self-consistent field (SCF) loop.

The SCF loop follows a fixed sequence: guess an electron density $$\rho$$, build a matrix $$\mathbf{F}(\rho)$$ encoding kinetic energy, nuclear attraction, electron-electron repulsion, and an approximate exchange-correlation term, solve a matrix eigenvalue problem to get new orbitals, compute a new density from those orbitals, and repeat until convergence. The exchange-correlation functional $$E_{\text{xc}}[\rho]$$ is the central unknown in the Kohn-Sham decomposition. A practical calculation also has errors from the physical model, finite basis, numerical integration, and incomplete SCF convergence.

The route to the SCF loop is: define the problem with the Schrödinger equation, separate electrons from nuclei with the Born-Oppenheimer approximation, look at direct wavefunction approximation, and then use DFT as the density-based path that makes the SCF loop possible.

## The Schrödinger Equation

All of non-relativistic quantum chemistry begins with a single equation. Consider a system of $$N$$ electrons at positions $$\mathbf{r}_i \in \mathbb{R}^3$$ and $$M$$ nuclei at positions $$\mathbf{R}_A \in \mathbb{R}^3$$.

> **The Schrödinger equation.** The time-independent Schrödinger equation is:
>
> $$\hat{H} \, \Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N, \mathbf{R}_1, \ldots, \mathbf{R}_M) = E \, \Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N, \mathbf{R}_1, \ldots, \mathbf{R}_M)$$
>
> The Hamiltonian $$\hat{H}$$ is what we know — an operator encoding how particles move and interact. The wavefunction $$\Psi: \mathbb{R}^{3(N+M)} \to \mathbb{C}$$ is the unknown — a complete description of the quantum state. The energy $$E \in \mathbb{R}$$ is what we want — the total energy of the system in that state.
{: .block-definition }

The Schrödinger equation is an eigenvalue problem: applying $$\hat{H}$$ to $$\Psi$$ returns the same function scaled by $$E$$. Many solutions exist, corresponding to many possible quantum states, but most quantum chemistry calculations target the lowest-energy solution: the ground state.

### The Hamiltonian

The Hamiltonian is a sum of five terms. Denoting the mass of nucleus $$A$$ as $$m_A$$ (not to be confused with the number of nuclei $$M$$) and atomic numbers $$Z_A \in \mathbb{Z}$$:

$$\begin{aligned}
\hat{H} = \; & \underbrace{-\sum_i \frac{1}{2}\nabla_i^2}_{\text{electron kinetic}} \underbrace{- \sum_A \frac{1}{2m_A}\nabla_A^2}_{\text{nuclear kinetic}} + \underbrace{\sum_{i<j} \frac{1}{|\mathbf{r}_i - \mathbf{r}_j|}}_{\text{e-e repulsion}} \\[6pt]
& \underbrace{- \sum_{i,A} \frac{Z_A}{|\mathbf{r}_i - \mathbf{R}_A|}}_{\text{e-N attraction}} + \underbrace{\sum_{A<B} \frac{Z_A Z_B}{|\mathbf{R}_A - \mathbf{R}_B|}}_{\text{N-N repulsion}}
\end{aligned}$$

where we use atomic units ($$\hbar = m_e = e = 4\pi\epsilon_0 = 1$$).[^atomicunits] The first two terms are kinetic energy: the $$\nabla^2$$ (Laplacian) operator measures how rapidly the wavefunction curves in space, which corresponds to particle momentum. The last three terms are potential energy and depend only on inter-particle distances: electrons repel each other, nuclei repel each other, and electrons are attracted to nuclei. The interaction terms look classical; the quantum structure enters through the kinetic-energy operator acting on the wavefunction rather than on particle velocities.

### The Wavefunction

The wavefunction $$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N, \mathbf{R}_1, \ldots, \mathbf{R}_M)$$ assigns a complex number to every possible configuration of particle positions.[^spin] Its squared magnitude, $$\lvert\Psi\rvert^2$$, gives the probability density for finding the particles at those positions. Position-dependent observables can be averaged against this density. In general, an observable represented by an operator $$\hat{A}$$ has expectation $$\langle\Psi\mid\hat{A}\mid\Psi\rangle$$ for a normalized state; the phase of $$\Psi$$ can matter too.

The computational challenge is the electronic part. On a grid with $$G$$ points per spatial dimension, representing the electronic wavefunction requires $$G^{3N}$$ numbers; for a single water molecule ($$N = 10$$), this is $$G^{30}$$. This exponential scaling is the curse of dimensionality in the quantum many-body problem, and it motivates every approximation that follows.

---

## The Born-Oppenheimer Approximation

The Born-Oppenheimer approximation separates the problem into two parts: first solve for the electrons with nuclei held fixed, then move the nuclei on the resulting energy landscape. Even the lightest nucleus, the proton, is 1836 times heavier than an electron; heavier nuclei are tens of thousands of times more massive. Nuclei therefore move much more slowly, so the electrons are approximated as adjusting instantaneously to each nuclear configuration.

1. **The electronic problem**: Fix the nuclear positions $$\{\mathbf{R}_A\}$$ and solve for the electronic wavefunction and energy. The nuclei appear only as an external potential $$v_{\text{ext}}(\mathbf{r}) = -\sum_A Z_A / \lvert\mathbf{r} - \mathbf{R}_A\rvert$$ that the electrons move in. The nuclear-nuclear repulsion $$\sum_{A<B} Z_A Z_B / \lvert\mathbf{R}_A - \mathbf{R}_B\rvert$$ adds a constant for each configuration.

2. **The nuclear problem**: Move the nuclei on the potential energy surface (PES) $$E(\mathbf{R}_1, \ldots, \mathbf{R}_M)$$ — the electronic energy as a function of nuclear positions.

The electronic Hamiltonian, with nuclear positions fixed, is:

$$\hat{H}_{\text{elec}} = -\sum_{i=1}^{N} \frac{1}{2}\nabla_i^2 + \sum_{i<j} \frac{1}{|\mathbf{r}_i - \mathbf{r}_j|} + \sum_{i=1}^{N} v_{\text{ext}}(\mathbf{r}_i)$$

The Born-Oppenheimer separation is what makes molecular dynamics and force fields possible. The PES is the function that molecular dynamics follows, geometry optimization minimizes, and machine-learning force fields approximate. Computing the PES requires solving the electronic problem, which is the subject of the rest of this post.

From here on, we write the electronic wavefunction as $$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N)$$, omitting the nuclear positions $$\{\mathbf{R}_A\}$$ from the argument. This is standard notation under the Born-Oppenheimer approximation: the nuclear positions are fixed parameters, not variables the wavefunction depends on dynamically.

---

## Wavefunction Theory

The first approach to the electronic problem is to approximate the wavefunction directly. We need to find the ground-state wavefunction $$\Psi$$ — the eigenfunction of the electronic Hamiltonian with the lowest energy.
For a standard textbook treatment of Hartree-Fock and post-Hartree-Fock theory,
see <span id="cite-szabo1996"></span>[Szabo & Ostlund, 1996](#ref-szabo1996).

> **Variational principle.** Any trial wavefunction $$\tilde{\Psi}$$ gives an upper bound on the true ground-state energy:
>
> $$E_0 \leq \frac{\int \tilde{\Psi}^*(\mathbf{r}_1, \ldots, \mathbf{r}_N) \, \hat{H} \, \tilde{\Psi}(\mathbf{r}_1, \ldots, \mathbf{r}_N) \, d\mathbf{r}_1 \cdots d\mathbf{r}_N}{\int \tilde{\Psi}^*(\mathbf{r}_1, \ldots, \mathbf{r}_N) \, \tilde{\Psi}(\mathbf{r}_1, \ldots, \mathbf{r}_N) \, d\mathbf{r}_1 \cdots d\mathbf{r}_N}$$
>
> The minimum is achieved by the true ground-state wavefunction.
{: .block-lemma }

This lets us choose a parameterized family of trial wavefunctions and minimize energy over its parameters.[^braket] The variational principle is directly analogous to loss minimization: the energy is the loss, the wavefunction family is the model architecture, and a specific parameterized family is called an ansatz[^ansatz] (plural: ansätze).

### The Hartree Product: A Mean-Field Approximation

The simplest ansatz assumes the electrons are independent — the many-electron wavefunction factorizes into a product of single-electron wavefunctions called orbitals (from "orbit" — the quantum analogue of a classical electron orbit around a nucleus):

$$\Psi_{\text{Hartree}}(\mathbf{r}_1, \ldots, \mathbf{r}_N) = \phi_1(\mathbf{r}_1) \cdot \phi_2(\mathbf{r}_2) \cdots \phi_N(\mathbf{r}_N)$$

Each orbital $$\phi_i: \mathbb{R}^3 \to \mathbb{C}$$ depends on only three coordinates, reducing the problem from one function on $$\mathbb{R}^{3N}$$ to $$N$$ functions on $$\mathbb{R}^3$$. The price is the loss of explicit electron correlation: each electron sees only the average field of the others. In ML terms, this is a mean-field factorization, replacing a joint distribution with a product of marginals.

### Antisymmetry and the Slater Determinant Approximation

The Hartree product violates a basic requirement: electrons are fermions, so the wavefunction must be antisymmetric under exchange of any two electrons:

$$\Psi(\ldots, \mathbf{r}_i, \ldots, \mathbf{r}_j, \ldots) = -\Psi(\ldots, \mathbf{r}_j, \ldots, \mathbf{r}_i, \ldots)$$

The Pauli exclusion principle, which says that no two electrons can occupy the same quantum state, follows directly from this antisymmetry.[^pauli] The simplest antisymmetric wavefunction built from orbitals is:

> **Slater determinant.** The Slater determinant is an antisymmetric wavefunction built from $$N$$ orbitals:
>
> $$\Psi_{\text{Slater}}(\mathbf{r}_1, \ldots, \mathbf{r}_N) = \frac{1}{\sqrt{N!}} \begin{vmatrix} \phi_1(\mathbf{r}_1) & \phi_2(\mathbf{r}_1) & \cdots & \phi_N(\mathbf{r}_1) \\ \phi_1(\mathbf{r}_2) & \phi_2(\mathbf{r}_2) & \cdots & \phi_N(\mathbf{r}_2) \\ \vdots & \vdots & \ddots & \vdots \\ \phi_1(\mathbf{r}_N) & \phi_2(\mathbf{r}_N) & \cdots & \phi_N(\mathbf{r}_N) \end{vmatrix}$$
>
> Swapping two rows (two electrons) flips the sign, and if two orbitals are identical the determinant vanishes — automatically enforcing antisymmetry and the Pauli exclusion principle.
{: .block-definition }

### Hartree-Fock: Self-Consistent Field Theory

**Hartree-Fock (HF) theory** finds the best single Slater determinant by optimizing the orbitals $$\{\phi_i\}$$ to minimize the total energy. The resulting optimality conditions are:

> **Hartree-Fock equations.** The orbitals satisfy
>
> $$\hat{f}(\mathbf{r}) \, \phi_i(\mathbf{r}) = \varepsilon_i \, \phi_i(\mathbf{r})$$
>
> where $$\hat{f}$$ is the Fock operator — an effective one-electron Hamiltonian:
>
> $$\hat{f}(\mathbf{r}) = \underbrace{-\frac{1}{2}\nabla^2}_{\text{kinetic}} + \underbrace{v_{\text{ext}}(\mathbf{r})}_{\text{nuclear}} + \underbrace{\int \frac{\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert} d\mathbf{r}'}_{\text{Coulomb}} - \underbrace{\hat{K}(\mathbf{r})}_{\text{exchange}}$$
{: .block-definition }

The first three terms are local: kinetic energy, nuclear attraction, and classical Coulomb repulsion from the electron density. The exchange operator $$\hat{K}$$ is non-local: its action on an orbital involves integrating products of different orbitals across all space, unlike the other terms, which depend only on the local point $$\mathbf{r}$$. Exchange arises from antisymmetry. Every term in the Fock operator is computable exactly from the orbitals; Hartree-Fock is limited not by an unknown term, but by the single-determinant restriction itself.

Because the Fock operator depends on the orbitals (through the Coulomb and exchange terms), the equations must be solved self-consistently: guess the orbitals, build the Fock operator, solve for new orbitals, repeat until convergence. This self-consistent field (SCF) procedure is a fixed-point iteration: the orbitals define the effective field, and the effective field determines the orbitals.

### Electron Correlation

Hartree-Fock captures roughly 99% of the total energy for many systems, but the remaining 1%, the correlation energy, is comparable in magnitude to chemical bond energies and reaction barriers. That small fraction is chemically decisive. The correlation energy is defined as the difference between the exact energy and the Hartree-Fock energy:

$$E_{\text{corr}} = E_{\text{exact}} - E_{\text{HF}}$$

Because each electron sees only the average field of the others, instantaneous electron-electron correlations are missing. Post-Hartree-Fock methods — configuration interaction (CI), coupled cluster (CC), Møller-Plesset perturbation theory (MP2, MP3, ...) — recover this missing energy with richer ansätze built from multiple Slater determinants. These methods are systematically improvable but expensive, with the "gold standard" CCSD(T) scaling as $$O(N^7)$$.

---

## Density Functional Theory

**Density functional theory (DFT)** avoids explicitly representing the many-electron wavefunction by working with the electron density, a function of only three spatial variables instead of $$3N$$.
Kohn's Nobel lecture gives a compact historical account of why this change of
variable matters (<span id="cite-kohn1999"></span>[Kohn, 1999](#ref-kohn1999)).

> **Electron density.** The electron density $$\rho: \mathbb{R}^3 \to \mathbb{R}_{\geq 0}$$ is an electron number density: its integral over a region gives the expected number of electrons in that region:
>
> $$\rho(\mathbf{r}) = N \int |\Psi(\mathbf{r}, \mathbf{r}_2, \ldots, \mathbf{r}_N)|^2 \, d\mathbf{r}_2 \cdots d\mathbf{r}_N$$
>
> The density is a marginal: integrate out all electron positions except one and multiply by $$N$$. It is always non-negative and integrates to the total number of electrons: $$\int \rho(\mathbf{r}) \, d\mathbf{r} = N$$.
{: .block-definition }

The rest of this section develops DFT in five steps: (1) the Hohenberg-Kohn theorems establish that the density determines everything, (2) the Kohn-Sham approximation decomposes the unknown functional into computable pieces plus one unknown, (3) the Kohn-Sham equations give the resulting eigenvalue problem, (4) Jacob's Ladder organizes the approximations for that unknown piece, and (5) the Roothaan-Hall equations discretize the problem into matrices.

### The Hohenberg-Kohn Theorems

> **Hohenberg-Kohn theorems.** DFT rests on two theorems proved by Hohenberg and Kohn in 1964 (<span id="cite-hohenberg1964"></span>[Hohenberg & Kohn, 1964](#ref-hohenberg1964)):
>
> **First theorem.** For fixed electron number and interaction, the ground-state density determines the external potential up to an additive constant. In the nondegenerate case, this determines the ground-state wavefunction and its observables.[^sufficient]
>
> **Second theorem.** There exists a universal functional $$F[\rho]$$ such that the true ground-state density minimizes:
>
> $$E_0 = \min_{\rho} \; E[\rho] \quad \text{subject to} \quad \rho \geq 0, \;\; \int \rho(\mathbf{r}) \, d\mathbf{r} = N$$
>
> where $$E[\rho] = F[\rho] + \int \rho(\mathbf{r}) \, v_{\text{ext}}(\mathbf{r}) \, d\mathbf{r}$$.
{: .block-lemma }

The problem is that $$F[\rho]$$ is unknown. We know the sufficient statistic exists, but not the function that maps it to energy. Much of DFT's history is the history of approximating $$F[\rho]$$.

### The Kohn-Sham Approximation

In 1965, Kohn and Sham turned DFT into a practical method
(<span id="cite-kohn1965"></span>[Kohn & Sham, 1965](#ref-kohn1965)).
They introduced a fictitious system of non-interacting electrons with orbitals $$\phi_i: \mathbb{R}^3 \to \mathbb{C}$$, called the Kohn-Sham orbitals, that reproduce the true electron density:

$$\rho(\mathbf{r}) = \sum_{i=1}^{N} \lvert\phi_i(\mathbf{r})\rvert^2$$

Orbitals make the non-interacting kinetic energy directly computable through their spatial derivatives.[^curvature] An exact density functional $$T_s[\rho]$$ can be defined, but a generally usable explicit expression in terms of $$\rho$$ alone is not known. This is a difficulty in evaluating the functional, not a contradiction of the density's ground-state information content.

From the orbitals, the non-interacting kinetic energy is exact:

$$T_s = -\frac{1}{2} \sum_{i} \int \phi_i^*(\mathbf{r}) \nabla^2 \phi_i(\mathbf{r}) \, d\mathbf{r}$$

The orbitals unlock the dominant piece of $$F[\rho]$$, leaving a smaller residual to approximate:

> **Kohn-Sham energy decomposition.** The total energy splits into
>
> $$E[\rho] = \underbrace{T_s[\{\phi_i\}]}_{\text{non-int. kinetic}} + \underbrace{J[\rho]}_{\text{Coulomb}} + \underbrace{E_{\text{xc}}[\rho]}_{\text{xc}} + \underbrace{\int \rho(\mathbf{r}) \, v_{\text{ext}}(\mathbf{r}) \, d\mathbf{r}}_{\text{external potential}}$$
>
> $$T_s$$, the classical Coulomb energy $$J[\rho] = \frac{1}{2} \iint \frac{\rho(\mathbf{r})\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert} d\mathbf{r} \, d\mathbf{r}'$$, and the external potential term are all computed exactly. The sole unknown is $$E_{\text{xc}}[\rho]$$, the exchange-correlation (XC) functional.
{: .block-definition }

$$E_{\text{xc}}$$ absorbs the residual kinetic energy (the difference between the true $$T$$ and $$T_s$$), exchange from antisymmetry, and correlation beyond mean-field.

### The Kohn-Sham Equations

Minimizing $$E[\rho]$$ with respect to the orbitals yields single-particle eigenvalue equations:[^ksderivation]

> **Kohn-Sham equations.** The orbitals satisfy
>
> $$\hat{f}_{\text{KS}}(\mathbf{r}) \, \phi_i(\mathbf{r}) = \varepsilon_i \, \phi_i(\mathbf{r})$$
>
> where the Kohn-Sham operator $$\hat{f}_{\text{KS}}$$ — the DFT counterpart of the Fock operator — expands as:
>
> $$\hat{f}_{\text{KS}}(\mathbf{r}) = \underbrace{-\frac{1}{2}\nabla^2}_{\text{kinetic}} + \underbrace{v_{\text{ext}}(\mathbf{r})}_{\text{nuclear}} + \underbrace{\int \frac{\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert} d\mathbf{r}'}_{\text{Coulomb}} + \underbrace{\frac{\delta E_{\text{xc}}}{\delta \rho(\mathbf{r})}}_{\text{xc}}$$
{: .block-definition }

The first three terms are identical to Hartree-Fock. The difference is the last term: HF has the non-local exchange operator $$-\hat{K}$$, while KS-DFT has the functional derivative of $$E_{\text{xc}}[\rho]$$, a potential that is local in the simplest approximations. This potential replaces exchange and also captures correlation effects that Hartree-Fock misses entirely.

Despite this structural similarity in the equations, the two methods minimize *different* energy functionals. Hartree-Fock minimizes the expectation value of the exact Hamiltonian over single-determinant wavefunctions — all terms are computed exactly, but the ansatz is restricted. KS-DFT minimizes an energy functional that includes the approximate $$E_{\text{xc}}[\rho]$$ — the ansatz is not the limitation, the functional is. With the exact $$E_{\text{xc}}$$, KS-DFT would yield the exact ground-state energy.

### Jacob's Ladder of Exchange-Correlation Functionals

The exchange-correlation functional $$E_{\text{xc}}[\rho]$$ must be approximated.
Perdew organized the approximations into Jacob's Ladder (<span id="cite-perdew2001"></span>[Perdew & Schmidt, 2001](#ref-perdew2001)), where each rung sees more about the electrons than the one below.

The lowest rung, the local density approximation (LDA), looks only at the value $$\rho(\mathbf{r})$$ at each point. The generalized gradient approximation (GGA) also sees the slope $$\nabla\rho$$, so it knows how the density changes nearby. PBE is a well-known example. Meta-GGA functionals such as SCAN add the kinetic energy density $$\tau(\mathbf{r}) = \frac{1}{2}\sum_i \lvert\nabla\phi_i(\mathbf{r})\rvert^2$$. Above them, hybrids such as B3LYP mix in exact exchange computed from the KS orbitals, as in Hartree-Fock. Double hybrids such as B2PLYP also use the unoccupied orbitals.

Higher rungs use richer information and generally cost more, but they do not guarantee greater accuracy for a given system. The functional choice is often the most consequential decision in a DFT calculation, analogous to choosing an inductive bias. No single functional works best for all systems, which is one motivation for learning functionals from data.

### From Differential Equations to Matrices: The Roothaan-Hall Equations

The Kohn-Sham equations are differential eigenvalue problems in continuous space. To solve them on a computer, we expand each orbital in a finite set of $$K$$ known basis functions $$\chi_\mu : \mathbb{R}^3 \to \mathbb{R}$$ (typically Gaussian-type orbitals centered on atoms), turning the problem into a matrix eigenvalue problem.

> **Roothaan-Hall equations.** Expanding each orbital as $$\phi_i(\mathbf{r}) = \sum_{\mu=1}^{K} C_{\mu i} \, \chi_\mu(\mathbf{r})$$, substituting into the KS equations, and projecting onto the basis yields:
>
> $$\mathbf{F} \mathbf{C} = \mathbf{S} \mathbf{C} \boldsymbol{\varepsilon}$$
>
> $$\mathbf{C} \in \mathbb{R}^{K \times N}$$ contains the expansion coefficients for the $$N$$ occupied orbitals, $$\boldsymbol{\varepsilon}$$ is a diagonal matrix of orbital energies, and $$\mathbf{S} \in \mathbb{R}^{K \times K}$$ is the overlap matrix ($$S_{\mu\nu} = \int \chi_\mu(\mathbf{r}) \chi_\nu(\mathbf{r}) \, d\mathbf{r}$$), which is not the identity because the basis functions are not orthogonal.
{: .block-definition }

The basis-set approximation improves as $$K$$ grows.

$$\mathbf{F} \in \mathbb{R}^{K \times K}$$ is the Fock matrix (also called the Kohn-Sham matrix). It is the matrix representation of $$\hat{f}_{\text{KS}}$$ in the chosen basis: $$F_{\mu\nu} = \int \chi_\mu(\mathbf{r}) \, \hat{f}_{\text{KS}} \, \chi_\nu(\mathbf{r}) \, d\mathbf{r}$$, containing kinetic, nuclear, Coulomb, and exchange-correlation contributions. Just as $$\hat{f}_{\text{KS}}$$ determines the orbitals in continuous space, the Fock matrix determines the coefficient vectors in the finite basis.

The density matrix $$\mathbf{P} \in \mathbb{R}^{K \times K}$$ is the finite-basis counterpart of the electron density. Its elements are $$P_{\mu\nu} = \sum_{i=1}^{N} C_{\mu i} C_{\nu i}$$, or equivalently $$\mathbf{P} = \mathbf{C} \mathbf{C}^\top$$. The continuous density is recovered as $$\rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu} \, \chi_\mu(\mathbf{r}) \chi_\nu(\mathbf{r})$$. Because the Fock matrix depends on the density (through the Coulomb and XC terms), and the density depends on the orbitals obtained from the Fock matrix, the equations must be solved iteratively.

In finite-basis form, the SCF loop becomes: guess $$\mathbf{C}$$ → build $$\mathbf{P}$$ → construct $$\mathbf{F}(\mathbf{P})$$ → solve the matrix eigenvalue problem → obtain a new $$\mathbf{C}$$ → repeat until convergence.

{% include figure.liquid loading="eager" path="assets/img/blog/scf_loop.svg" alt="Self-consistent field loop from an initial electron density through an effective potential and orbitals to an updated density." class="img-fluid rounded z-depth-1" zoomable=true caption="The self-consistent field (SCF) loop in the Roothaan-Hall framework. Starting from an initial guess, the loop iterates: build the density matrix, construct the Fock matrix, solve the generalized eigenvalue problem, and check for convergence." %}

---

## Deep Learning for Quantum Chemistry

Deep learning in quantum chemistry usually replaces one of three objects. It can parameterize the many-electron wavefunction directly, as in neural VMC models such as FermiNet (<span id="cite-pfau2020"></span>[Pfau et al., 2020](#ref-pfau2020)). It can learn pieces of the Kohn-Sham pipeline, such as the exchange-correlation functional or the Hamiltonian matrix. Or it can predict the electron density $$\rho(\mathbf{r})$$, the central object in DFT and the input to the energy functional.

In our group, GPWNO (<span id="cite-kim2024"></span>[Kim & Ahn, 2024](#ref-kim2024)) predicts electron density fields, while QHFlow (<span id="cite-kim2025"></span>[Kim et al., 2025](#ref-kim2025)) predicts DFT Hamiltonians with equivariant flow matching. Both operate on the DFT objects developed above: density, Hamiltonian, and the SCF loop.

---

## References

- <span id="ref-hohenberg1964"></span>Hohenberg, P. & Kohn, W. (1964). Inhomogeneous electron gas. [Physical Review, 136(3B), B864](https://doi.org/10.1103/PhysRev.136.B864). <a href="#cite-hohenberg1964" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kohn1965"></span>Kohn, W. & Sham, L. J. (1965). Self-consistent equations including exchange and correlation effects. [Physical Review, 140(4A), A1133](https://doi.org/10.1103/PhysRev.140.A1133). <a href="#cite-kohn1965" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kohn1999"></span>Kohn, W. (1999). Nobel lecture: Electronic structure of matter—wave functions and density functionals. [Reviews of Modern Physics, 71(5), 1253](https://doi.org/10.1103/RevModPhys.71.1253). <a href="#cite-kohn1999" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-szabo1996"></span>Szabo, A. & Ostlund, N. S. (1996). *Modern Quantum Chemistry*. Dover Publications. <a href="#cite-szabo1996" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-perdew2001"></span>Perdew, J. P. & Schmidt, K. (2001). Jacob's ladder of density functional approximations for the exchange-correlation energy. [AIP Conference Proceedings, 577(1), 1-20](https://doi.org/10.1063/1.1390175). <a href="#cite-perdew2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-pfau2020"></span>Pfau, D., et al. (2020). Ab initio solution of the many-electron Schrödinger equation with deep neural networks. [Physical Review Research, 2(3), 033429](https://doi.org/10.1103/PhysRevResearch.2.033429). <a href="#cite-pfau2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2024"></span>Kim, S. & Ahn, S. (2024). Gaussian plane-wave neural operator for electron density estimation. [ICML 2024](https://proceedings.mlr.press/v235/kim24b.html). <a href="#cite-kim2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2025"></span>Kim, S., Kim, N., Kim, D. & Ahn, S. (2025). High-order equivariant flow matching for density functional theory Hamiltonian prediction. [NeurIPS 2025 Spotlight](https://proceedings.neurips.cc/paper_files/paper/2025/hash/13f1750b825659394a6499399e7637fc-Abstract-Conference.html). <a href="#cite-kim2025" class="reversefootnote" role="doc-backlink">↩</a>

---

[^atomicunits]: Atomic units set $$\hbar = m_e = e = 4\pi\epsilon_0 = 1$$. In these units, energies are measured in Hartrees (1 Ha ≈ 27.2 eV ≈ 627.5 kcal/mol) and distances in Bohr radii (1 $$a_0$$ ≈ 0.529 Å). This simplifies the notation by removing constants from the equations.

[^spin]: We suppress spin coordinates for notational simplicity. In full generality, each electron has a spin coordinate $$\sigma_i \in \{\uparrow, \downarrow\}$$ in addition to its spatial position, and the wavefunction is $$\Psi(\mathbf{r}_1\sigma_1, \ldots, \mathbf{r}_N\sigma_N)$$. The antisymmetry requirement applies to the combined spatial-spin coordinates.

[^braket]: In the quantum chemistry literature, these integrals are commonly written in Dirac bra-ket notation as $$\langle \tilde{\Psi} \mid \hat{H} \mid \tilde{\Psi} \rangle$$ and $$\langle \tilde{\Psi} \mid \tilde{\Psi} \rangle$$.

[^ansatz]: German for "approach" or "starting point." In physics, an ansatz is a specific parameterized form assumed for the solution — essentially a choice of model architecture. For example, the Hartree product ansatz parameterizes the wavefunction as a product of single-electron orbitals; the Slater determinant ansatz uses a determinant of orbitals. Different ansätze trade off expressiveness against computational cost, just as different neural network architectures do.

[^pauli]: If two electrons were in the same quantum state, swapping them would leave the wavefunction unchanged, yet antisymmetry demands a sign flip. The only function equal to its own negation is zero — so the probability of finding two electrons in the same state vanishes.

[^sufficient]: In ML terms, the density plays the role of a sufficient statistic: just as a sufficient statistic compresses data without losing information relevant to a parameter, the 3D density compresses the exponentially large wavefunction without losing any information needed to compute ground-state observables.

[^curvature]: The connection between curvature and kinetic energy comes from the de Broglie relation: a faster electron has a shorter wavelength, so its wavefunction oscillates more rapidly in space. More rapid oscillation means more curvature, and $$\nabla^2$$ measures exactly this. High curvature = short wavelength = high momentum = high kinetic energy.

[^ksderivation]: Derivation outline: minimize $$E[\{\phi_i\}]$$ subject to orthonormality $$\int \phi_i^* \phi_j \, d\mathbf{r} = \delta_{ij}$$ by introducing Lagrange multipliers $$\varepsilon_{ij}$$ and setting $$\delta \mathcal{L} / \delta \phi_i^* = 0$$. Differentiate $$T_s$$ directly with respect to the orbitals. For the density-dependent terms, use $$\delta E_{\mathrm{density}}/\delta \phi_i^* = (\delta E_{\mathrm{density}}/\delta \rho)\phi_i$$, since $$\rho = \sum_i \lvert\phi_i\rvert^2$$. The resulting contributions are: $$T_s$$ gives $$-\frac{1}{2}\nabla^2 \phi_i$$, $$J[\rho]$$ gives $$(\int \rho(\mathbf{r}')/\lvert\mathbf{r}-\mathbf{r}'\rvert \, d\mathbf{r}') \, \phi_i$$, $$E_{\text{xc}}$$ gives $$v_{\text{xc}} \phi_i$$, and the external potential gives $$v_{\text{ext}} \phi_i$$. Collecting terms and noting that the Lagrange multiplier matrix can be diagonalized by a unitary rotation of the orbitals yields the KS eigenvalue equation.
