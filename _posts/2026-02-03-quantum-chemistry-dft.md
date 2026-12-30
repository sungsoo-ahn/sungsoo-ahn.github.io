---
layout: post
title: "Quantum Chemistry and DFT"
date: 2026-02-03
last_updated: 2026-12-30
description: "A gentle introduction to quantum chemistry through one molecule: the Schrödinger equation, Hartree-Fock, DFT, and where deep learning fits in."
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

Take two hydrogen atoms that are far apart and bring them slowly together. At first nothing happens. Then their electron clouds merge, the energy drops, and a bond forms. Push further and the energy shoots up, because the two nuclei repel each other.

{% include animation.liquid path="assets/img/blog/qc_bond.webp" still="assets/img/blog/qc_bond-still.webp" alt="Left: two purple glass-like electron clouds, each with a rose nucleus inside, approach and merge into one egg-shaped cloud. Right: a dot moves along the energy curve, down into a well at 0.74 angstrom, up the steep wall, and back to the bottom." caption="Two hydrogen atoms form a molecule. Left: the electron density of the exact ground state, drawn as three nested surfaces of constant density around the nuclei (rose). Right: the energy relative to two separate atoms. The minimum is at 0.74 Å and lies 109 kcal/mol below zero. Both come from a calculation that is exact up to the finite basis (see the appendix)." %}

The curve on the right contains much of the chemistry of H<sub>2</sub>. Its minimum gives the bond length, its depth gives the bond strength, its slope gives the force on the atoms, and its curvature at the bottom sets the vibrational frequency. For a larger molecule the curve becomes a surface over all atomic positions. This surface is what a machine-learning force field is trained to reproduce.

Quantum chemistry computes this surface from the positions and types of the atoms, without fitting to experiments on the molecule. **This post follows one molecule, H<sub>2</sub>, through the main ideas of the field.** We will compute the curve in three ways: exactly, with Hartree-Fock theory, and with density functional theory (DFT). Because the exact answer is known, we can see what each approximation gets wrong and why.

If you know about parameterized models, loss functions, and marginal distributions, you already have most of the tools.

## The Equation Behind the Curve

Consider $$N$$ electrons at positions $$\mathbf{r}_i \in \mathbb{R}^3$$ and $$M$$ nuclei at positions $$\mathbf{R}_A \in \mathbb{R}^3$$. A proton is 1836 times heavier than an electron, and other nuclei are heavier still. Nuclei therefore move much more slowly, and the electrons have time to adjust to every new arrangement. The **Born-Oppenheimer approximation** uses this to split the problem in two: hold the nuclei fixed, solve for the electrons, and repeat for other nuclear positions.

For fixed nuclei, the electrons are described by a wavefunction $$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N)$$. It assigns a number to every arrangement of all the electrons, and $$\lvert\Psi\rvert^2$$ is the joint probability density of finding them there.[^spin] The possible states of definite energy solve an eigenvalue problem:

> **Electronic Schrödinger equation.** For fixed nuclei with charges $$Z_A$$,
>
> $$\hat{H}\,\Psi = E_{\text{elec}}\,\Psi$$
>
> $$\hat{H} = \underbrace{-\sum_{i} \frac{1}{2}\nabla_i^2}_{\hat{T}\text{: kinetic}} + \underbrace{\sum_{i<j} \frac{1}{\lvert\mathbf{r}_i - \mathbf{r}_j\rvert}}_{\hat{V}_{ee}\text{: repulsion}} + \underbrace{\sum_{i} v_{\text{ext}}(\mathbf{r}_i)}_{\text{nuclei}}$$
>
> with the external potential $$v_{\text{ext}}(\mathbf{r}) = -\sum_A Z_A/\lvert\mathbf{r} - \mathbf{R}_A\rvert$$.
{: .block-definition }

The operator $$\hat{H}$$ is called the Hamiltonian, and we use atomic units throughout.[^atomicunits] The solution with the lowest energy is the **ground state**, and it is the one we want.

The nuclei also repel each other. That term does not involve the electrons, so we add it at the end:

$$E(\mathbf{R}_1, \ldots, \mathbf{R}_M) = E_{\text{elec}} + \sum_{A<B} \frac{Z_A Z_B}{\lvert\mathbf{R}_A - \mathbf{R}_B\rvert}$$

This sum is the **potential energy surface**. Without the second term there would be no steep wall at short distance, and the atoms of H<sub>2</sub> would fall into each other.

### A companion: one electron in a box

Before we solve this equation for a molecule, it helps to see it work in the smallest possible case. Put one electron on a line between two walls, at $$x = 0$$ and $$x = L$$. There are no nuclei and no other electrons, so inside the box only the kinetic term is left:

$$-\frac{1}{2}\,\psi''(x) = E\,\psi(x), \qquad \psi(0) = \psi(L) = 0$$

The electron cannot be inside a wall, so the wavefunction has to reach zero at both ends.

Read the equation as $$\psi'' = -2E\,\psi$$. Where $$\psi$$ is positive it bends down, and where $$\psi$$ is negative it bends up. The curve always turns back toward zero, so it is a wave. A larger $$E$$ bends it more strongly, so the wave oscillates faster. Starting from zero at the left wall, the solution is $$\psi(x) \propto \sin(\sqrt{2E}\,x)$$.

Now the right wall matters. We can pick any $$E$$ and draw the wave, but most waves arrive at the wall with the wrong height:

{% include animation.liquid path="assets/img/blog/qc_box.webp" still="assets/img/blog/qc_box-still.webp" alt="Left: a wave between two walls oscillates faster as its energy rises. It is kept only when it is zero at the right wall, which happens with one, two, and three half-waves. Right: the height of the wave at the right wall swings back and forth with energy and crosses zero at E1, 4E1, and 9E1." caption="Turning up the energy of an electron in a box. Left: the wave that starts at zero on the left wall, drawn at the height of its energy. Right: its value at the right wall. A wave is allowed only when this value is zero, which happens at \(E_1\), \(4E_1\), \(9E_1\), and so on." %}

A wave fits only if a whole number of half-waves spans the box, $$\sqrt{2E}\,L = n\pi$$. This gives

$$E_n = \frac{n^2\pi^2}{2L^2} = n^2 E_1, \qquad n = 1, 2, 3, \ldots$$

This is what the eigenvalue problem means. The equation can be solved only for special values of $$E$$, and those are the energies the electron can have. The ground state is $$n = 1$$, a single arch. Its square $$\lvert\psi\rvert^2$$ is largest in the middle, so that is where we are most likely to find the electron.

The ground-state energy is not zero. An electron in a box can never be fully at rest, and in a box half as wide its energy is four times larger.

Molecules follow the same equation with two complications. The walls are replaced by the pull of the nuclei, and there are many electrons that repel each other. The first complication is mild. The second is what the rest of this post is about.

### Why the cloud has a size

Back to the full equation. Its two potential terms look classical: opposite charges attract and equal charges repel. The kinetic term is where quantum mechanics enters. For a normalized wavefunction that vanishes far away, integration by parts turns its average into

$$\begin{aligned} \langle \hat{T} \rangle &= -\frac{1}{2}\sum_i \int \Psi^*\,\nabla_i^2 \Psi \; d\mathbf{r}_1 \cdots d\mathbf{r}_N \\ &= \frac{1}{2}\sum_i \int \lvert\nabla_i \Psi\rvert^2 \; d\mathbf{r}_1 \cdots d\mathbf{r}_N \end{aligned}$$

In ML terms, kinetic energy is a smoothness penalty. A wavefunction that is squeezed into a small region must rise and fall steeply, so confinement costs energy. This is the $$1/L^2$$ we saw in the box.

One hydrogen atom shows the consequence. Try the wavefunction $$\psi(\mathbf{r}) \propto e^{-\lVert\mathbf{r}\rVert/s}$$, where the length $$s$$ sets the size of the cloud. Since $$\lvert\nabla\psi\rvert = \lvert\psi\rvert/s$$, the kinetic energy is $$1/(2s^2)$$. The average attraction to the nucleus is $$-\langle 1/\lVert\mathbf{r}\rVert\rangle = -1/s$$. Together,

$$E(s) = \frac{1}{2s^2} - \frac{1}{s}$$

{% include animation.liquid path="assets/img/blog/qc_atom.webp" still="assets/img/blog/qc_atom-still.webp" alt="Left: a cloud of purple dots around a nucleus shrinks to a tight ball and then relaxes to a medium size. Right: the kinetic energy rises steeply as the cloud shrinks, the attraction falls, and their sum has a minimum at size one." caption="Squeezing a hydrogen atom. Each dot is a possible position of the single electron, sampled from \(|\psi|^2\). A large cloud wastes attraction, and a small cloud costs too much kinetic energy. The total is lowest at \(s = 1\) bohr, where \(E = -\frac{1}{2}\) hartree." %}

Attraction pulls the electron in, but only as $$1/s$$, while the kinetic cost grows as $$1/s^2$$. The kinetic term always wins at small sizes. This is why atoms do not collapse. Setting $$E'(s) = 0$$ gives $$s = 1$$ and $$E = -\frac{1}{2}$$, which happens to be the exact answer for hydrogen, because the true ground state has this exponential form.

### Energy as a loss function

We just did something general. We picked a family of wavefunctions and minimized the energy over its parameter. This is always allowed:

> **Variational principle.** For any normalized trial wavefunction $$\tilde{\Psi}$$ that is allowed for the electrons,
>
> $$\langle\tilde{\Psi}\mid\hat{H}\mid\tilde{\Psi}\rangle = \int \tilde{\Psi}^*\,\hat{H}\,\tilde{\Psi}\;d\mathbf{r}_1 \cdots d\mathbf{r}_N \;\geq\; E_0$$
>
> with equality exactly when $$\tilde{\Psi}$$ is a ground state.
{: .block-lemma }

The reason is short. Expand $$\tilde{\Psi} = \sum_k c_k \Psi_k$$ in the eigenstates of $$\hat{H}$$. Then the energy is $$\sum_k \lvert c_k\rvert^2 E_k$$, a weighted average of energies that are all at least $$E_0$$.

So the energy is a loss, a parameterized family of wavefunctions is a model, and a lower loss is always closer to the true energy. Physicists call the chosen family an **ansatz**. The only question left is which family to use.

### Why not a table?

The most flexible ansatz is a table of values on a grid. With 100 points along each axis, one electron needs $$100^3 = 10^6$$ numbers. The two electrons of H<sub>2</sub> live in six dimensions and need $$10^{12}$$. The ten electrons of a single water molecule need $$10^{60}$$, which is hopeless. In general the table has $$G^{3N}$$ entries for $$G$$ points per axis.

There are two ways out. **Wavefunction methods** keep $$\Psi$$ and give it a compact structure. **Density functional theory** replaces $$\Psi$$ with an object that always lives in three dimensions. We take them in this order.

## Hartree-Fock: One Orbital at a Time

### Independent electrons

The simplest structure is a product. Give each electron its own function of three coordinates, called an **orbital**:

$$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N) = \phi_1(\mathbf{r}_1)\,\phi_2(\mathbf{r}_2) \cdots \phi_N(\mathbf{r}_N)$$

This is the Hartree product. The joint probability $$\lvert\Psi\rvert^2$$ factorizes as well, so the electrons are statistically independent. It is a mean-field model in the same sense as in variational inference. Instead of one function in $$3N$$ dimensions we need $$N$$ functions in three dimensions.

### Antisymmetry and spin

A plain product breaks a rule. Every electron carries a spin, up or down, in addition to its position. Write $$\mathbf{x} = (\mathbf{r}, \sigma)$$ for both together. Electrons are identical fermions, which means that exchanging any two of them must flip the sign of the wavefunction:

$$\Psi(\ldots, \mathbf{x}_i, \ldots, \mathbf{x}_j, \ldots) = -\Psi(\ldots, \mathbf{x}_j, \ldots, \mathbf{x}_i, \ldots)$$

If two electrons had the same position and spin, the swap would change nothing, so $$\Psi = -\Psi = 0$$. Two electrons with the same spin are never found at the same place. A determinant builds this rule in, because swapping two rows flips its sign:

> **Slater determinant.** Let $$\psi_1, \ldots, \psi_N$$ be orthonormal spin orbitals, each a spatial orbital times a spin state. Then
>
> $$\Psi(\mathbf{x}_1, \ldots, \mathbf{x}_N) = \frac{1}{\sqrt{N!}} \begin{vmatrix} \psi_1(\mathbf{x}_1) & \cdots & \psi_N(\mathbf{x}_1) \\ \vdots & \ddots & \vdots \\ \psi_1(\mathbf{x}_N) & \cdots & \psi_N(\mathbf{x}_N) \end{vmatrix}$$
{: .block-definition }

If two columns are equal, the determinant is zero. This is the **Pauli exclusion principle**: each spin orbital holds at most one electron, so each spatial orbital holds at most two, one for each spin.

The box is a good place to see this, because the wavefunction of two electrons on a line can be drawn in full. Let $$\phi_1$$ and $$\phi_2$$ be the two lowest states of the box, and ignore the repulsion for now. The wavefunction $$\Psi(x_1, x_2)$$ is a surface over a square. A point of the square is not a place in the box. It says where both electrons are at once, and on the diagonal $$x_1 = x_2$$ they are at the same place.

The product $$\phi_1(x_1)\,\phi_2(x_2)$$ is not antisymmetric. For two electrons with the same spin, the determinant subtracts the copy with the electrons swapped:

$$\Psi(x_1, x_2) = \frac{\phi_1(x_1)\,\phi_2(x_2) - \phi_2(x_1)\,\phi_1(x_2)}{\sqrt{2}}$$

{% include animation.liquid path="assets/img/blog/qc_two.webp" still="assets/img/blog/qc_two-still.webp" alt="A colored surface over a square with axes x1 and x2. It starts with a rose hill and a blue valley cut across the diagonal. As the swapped copy is subtracted, the hill and the valley move to opposite sides of the diagonal, and the surface along the diagonal becomes flat at zero." caption="Two electrons with the same spin in a box. The height is \(\Psi(x_1, x_2)\), positive in rose and negative in blue. The surface starts as the product of the two lowest states. Subtracting the swapped copy pulls it to zero along the dark line, where both electrons would be at the same place." %}

The result changes sign when we mirror it across the diagonal, and it is zero on the diagonal itself. The electrons avoid each other even though nothing in the equation pushes them apart.

The rule also has a price. Two electrons with opposite spins can both take the lowest state, for a total energy of $$2E_1$$. With the same spin, one of them has to move up to the second state, and the total is $$E_1 + 4E_1 = 5E_1$$.

In H<sub>2</sub>, the two electrons have opposite spins and share one spatial orbital $$\phi$$. The determinant then separates into a product and a spin part:

$$\Psi = \phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) \times \frac{\uparrow\downarrow - \downarrow\uparrow}{\sqrt{2}}$$

The spin part carries the minus sign, and the positions are still independent. We can see what this means by holding one electron in place and asking where the other one is:

{% include animation.liquid path="assets/img/blog/qc_pair.webp" still="assets/img/blog/qc_pair-still.webp" alt="Three purple surfaces with a rose bead that circles around two nuclei. Left: two equal peaks that never change. Middle: a single tall peak that is always on the nucleus away from the bead. Right: two peaks, with the one away from the bead larger." caption="Where is electron 2, given electron 1? H<sub>2</sub> is stretched to 1.6 Å. The rose bead is electron 1, and the height is the probability density of electron 2 in the plane of the nuclei. Left: in the mean-field state, electron 2 ignores the bead. Middle: with equal spins, the determinant alone keeps them apart. Right: in the exact ground state, electrons with opposite spins also avoid each other, because they repel." %}

The middle panel is antisymmetry at work, with no repulsion needed.[^triplet] The left panel is the weakness of the determinant. For opposite spins, one electron does not know where the other one is. The chance to find both electrons on the same side of the molecule is 50% on the left, like two coin flips. In the exact state on the right it is 25%.

### The best single determinant

**Hartree-Fock theory** minimizes the energy over all single determinants. For molecules like H<sub>2</sub> or water, in which every orbital holds a pair of electrons, setting the derivative with respect to each orbital to zero gives an equation for one electron at a time:

> **Hartree-Fock equations.** With $$N/2$$ orbitals that hold two electrons each, and the density $$\rho(\mathbf{r}) = 2\sum_{j=1}^{N/2} \lvert\phi_j(\mathbf{r})\rvert^2$$,
>
> $$\Bigl[-\frac{1}{2}\nabla^2 + v_{\text{ext}}(\mathbf{r}) + v_{\text{H}}(\mathbf{r}) - \hat{K}\Bigr]\phi_i(\mathbf{r}) = \varepsilon_i\,\phi_i(\mathbf{r})$$
>
> $$v_{\text{H}}(\mathbf{r}) = \int \frac{\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}'$$
>
> $$(\hat{K}\phi_i)(\mathbf{r}) = \sum_{j=1}^{N/2} \phi_j(\mathbf{r}) \int \frac{\phi_j^*(\mathbf{r}')\,\phi_i(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}'$$
{: .block-definition }

The **Hartree potential** $$v_{\text{H}}$$ is the electrostatic repulsion from the average cloud of all electrons. That cloud includes the electron we are looking at, which should not repel itself. The **exchange operator** $$\hat{K}$$ repairs this. In H<sub>2</sub> there is only one orbital, and the two terms are easy to compare:

$$v_{\text{H}}\,\phi - \hat{K}\phi = (2 - 1)\,\phi(\mathbf{r}) \int \frac{\lvert\phi(\mathbf{r}')\rvert^2}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}'$$

Each electron feels exactly one other electron. In larger molecules $$\hat{K}$$ also contains terms with $$j \neq i$$, which lower the energy because electrons with the same spin already keep apart. Exchange is nonlocal: its value at $$\mathbf{r}$$ depends on $$\phi_i$$ everywhere, not just at $$\mathbf{r}$$.

The operator in the brackets depends on the orbitals that it determines. We guess the orbitals, build the operator, solve for new orbitals, and repeat until they stop changing. This is the **self-consistent field** (SCF) procedure. DFT uses the same loop, so we will watch it run there.

### What is missing

At the bond length of H<sub>2</sub>, Hartree-Fock recovers 97% of the total energy. That sounds good until we compare it with the quantity that chemists need. Only a small part of the total energy belongs to the bond. The exact bond energy is 109 kcal/mol, and Hartree-Fock gives 84.

The difference between the exact energy and the Hartree-Fock energy is called the **correlation energy**:

$$E_{\text{corr}} = E_{\text{exact}} - E_{\text{HF}} \leq 0$$

It is negative because of the variational principle, and it is about $$-25$$ kcal/mol here. It comes from the avoidance in the right panel above, which a single determinant cannot express.

Stretching the bond makes this much worse, and two lines of algebra show why. Far apart, the orbital is an even mixture of a left and a right atomic orbital, $$\phi = (L + R)/\sqrt{2}$$. Insert it into the product:

$$\begin{aligned} \phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) = \; & \frac{1}{2}\bigl[\underbrace{L(\mathbf{r}_1)R(\mathbf{r}_2) + R(\mathbf{r}_1)L(\mathbf{r}_2)}_{\text{one electron on each atom}}\bigr] \\ + \; & \frac{1}{2}\bigl[\underbrace{L(\mathbf{r}_1)L(\mathbf{r}_2) + R(\mathbf{r}_1)R(\mathbf{r}_2)}_{\text{both on the same atom}}\bigr] \end{aligned}$$

Half of the probability sits on H<sup>+</sup> and H<sup>−</sup>, even when the atoms are meters apart. The true state contains only the first part. That part is a sum of two products, and with a single shared orbital we cannot write it as one determinant.

More accurate wavefunction methods therefore combine many determinants. Configuration interaction, coupled cluster, and perturbation theory (MP2) differ in how they choose the combination. The widely trusted CCSD(T) costs $$O(N^7)$$, so doubling the molecule makes it 128 times more expensive. <span id="cite-szabo1996"></span>[Szabo & Ostlund (1996)](#ref-szabo1996) is the standard textbook for this route.

## Density Functional Theory

Now the other way out. Instead of the joint distribution of all the electrons, keep only the marginal of one:

> **Electron density.** The expected number of electrons per unit volume at $$\mathbf{r}$$ is
>
> $$\rho(\mathbf{r}) = N \int \lvert\Psi(\mathbf{r}, \mathbf{r}_2, \ldots, \mathbf{r}_N)\rvert^2\;d\mathbf{r}_2 \cdots d\mathbf{r}_N$$
>
> (with a sum over all spins). It is nonnegative and integrates to $$N$$.
{: .block-definition }

The density is a function in three dimensions, no matter how many electrons there are. The glass surfaces in the first animation show it for H<sub>2</sub>. On the grid above it needs $$10^6$$ numbers for hydrogen and also for water.

A marginal normally loses information about the joint distribution. The surprise behind DFT is that for ground states, it loses nothing that we need.

### Searching in two steps

Look at which parts of the energy need the full wavefunction. The pull of the nuclei does not. All electrons are alike, so

$$\begin{aligned} \Bigl\langle \sum_i v_{\text{ext}}(\mathbf{r}_i) \Bigr\rangle &= N \int v_{\text{ext}}(\mathbf{r}_1)\,\lvert\Psi\rvert^2\,d\mathbf{r}_1 \cdots d\mathbf{r}_N \\ &= \int \rho(\mathbf{r})\,v_{\text{ext}}(\mathbf{r})\,d\mathbf{r} \end{aligned}$$

Only the marginal enters. The kinetic energy and the repulsion do depend on $$\Psi$$. Now organize the search for the ground state in two steps. First, among all wavefunctions with the same density $$\rho$$, find the one with the lowest $$\hat{T} + \hat{V}_{ee}$$. Then compare the winners:

$$\begin{aligned} E_0 &= \min_{\Psi}\,\langle\Psi\mid\hat{H}\mid\Psi\rangle \\ &= \min_{\rho}\Bigl\{\underbrace{\min_{\Psi \to \rho}\,\langle\Psi\mid\hat{T} + \hat{V}_{ee}\mid\Psi\rangle}_{F[\rho]} + \int \rho(\mathbf{r})\,v_{\text{ext}}(\mathbf{r})\,d\mathbf{r}\Bigr\} \end{aligned}$$

Here $$\Psi \to \rho$$ means that $$\Psi$$ has the density $$\rho$$. Nothing was approximated. We grouped the candidates by their density and minimized within each group before comparing groups. This argument is due to <span id="cite-levy1979"></span>[Levy (1979)](#ref-levy1979).

We cannot draw all wavefunctions of H<sub>2</sub>, but we can draw them all for a toy version. Allow each electron only two places, the left atom and the right atom. A wavefunction with opposite spins then has three amplitudes: both electrons left, both right, or one on each. Their squares sum to one, so **every wavefunction is a point on a sphere**. (Opposite points differ only by an overall sign and describe the same state, so the front half is enough.)

{% include animation.liquid path="assets/img/blog/qc_search.webp" still="assets/img/blog/qc_search-still.webp" alt="Left: a sphere colored from purple at low energy to amber at high energy, with thin lines of equal density. A rose bead slides along one line to its lowest point, and the lowest points of all lines form a teal path. Right: the energies of these points trace a bowl-shaped curve, which is then tilted so that its minimum moves to the right." caption="The two-step search in the two-site molecule. Color shows \(\langle\hat{T}+\hat{V}_{ee}\rangle\), low in purple and high in amber. All states on the dark line, including its second branch below, have the same density. First the bead finds the best state on its line. Repeating this for every density (teal) gives the curve \(F[\rho]\) on the right. The best density is its minimum. At the end the right nucleus pulls harder: the curve tilts and the minimum moves, but \(F\) stays the same." %}

The sphere is the hard space and the curve is the easy one. In the real molecule the sphere has infinitely many dimensions, and the horizontal axis is a function in three dimensions, but the logic is the same. The end of the movie shows the most important property of $$F$$. It does not contain $$v_{\text{ext}}$$, so it does not know which molecule it is used for. The nuclei only tilt it.

> **Foundations of DFT** (<span id="cite-hohenberg1964"></span>[Hohenberg & Kohn, 1964](#ref-hohenberg1964); [Levy, 1979](#ref-levy1979)).
>
> 1. There is a universal functional $$F[\rho]$$, the same for every system of electrons, such that the ground-state energy is $$E_0 = \min_\rho \bigl\{F[\rho] + \int \rho\,v_{\text{ext}}\,d\mathbf{r}\bigr\}$$. The minimum is over densities that come from some wavefunction of $$N$$ electrons.
> 2. The ground-state density determines $$v_{\text{ext}}$$ up to a constant. It therefore determines $$\hat{H}$$, and in principle every property of the system.
{: .block-lemma }

The two-step search proves the first statement. The second needs one more argument, given in the appendix.

There is a catch. We know that $$F[\rho]$$ exists, but computing it from its definition means searching over all wavefunctions, which is the problem we wanted to avoid. DFT is useful only if we can approximate $$F$$ well.

### The Kohn-Sham trick

The hardest part to approximate is the kinetic energy. It is large, and it depends on slopes of the wavefunction that are hard to read from the density. <span id="cite-kohn1965"></span>[Kohn & Sham (1965)](#ref-kohn1965) found a way to compute most of it exactly.

Imagine electrons that do not repel each other but have the same density $$\rho$$ as the real ones. For them, a determinant of orbitals is exact and no correlation is missing. In a system where every orbital holds two electrons,

$$\rho(\mathbf{r}) = 2\sum_{i=1}^{N/2} \lvert\phi_i(\mathbf{r})\rvert^2, \qquad T_s[\rho] = \sum_{i=1}^{N/2} \int \lvert\nabla\phi_i(\mathbf{r})\rvert^2\,d\mathbf{r}$$

(The factor 2 for the pair cancels the $$\frac{1}{2}$$ of the kinetic energy.) If several sets of orbitals give the same density, $$T_s$$ refers to the one with the lowest kinetic energy. Now split the unknown functional:

> **Kohn-Sham decomposition.**
>
> $$F[\rho] = T_s[\rho] + J[\rho] + E_{\text{xc}}[\rho]$$
>
> $$J[\rho] = \frac{1}{2}\iint \frac{\rho(\mathbf{r})\,\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}\,d\mathbf{r}'$$
>
> $$T_s$$ is the kinetic energy without repulsion, $$J$$ is the repulsion of the average cloud, and $$E_{\text{xc}}$$ is everything else.
{: .block-definition }

This is still exact, because the **exchange-correlation functional** $$E_{\text{xc}}$$ is defined as whatever remains. It contains the exchange energy, the correlation energy, the correction for electrons repelling themselves in $$J$$, and the difference between the true kinetic energy and $$T_s$$. The point is that this remainder is small compared with the terms we can compute. It is similar to a residual connection: compute the bulk with a known formula and learn only the correction.

### One electron at a time, again

How do we find the orbitals? Compare two minimization problems. For the real electrons, a small change of the density at the minimum must not change the energy. For a fixed number of electrons this means

$$\frac{\delta T_s}{\delta \rho(\mathbf{r})} + v_{\text{ext}}(\mathbf{r}) + v_{\text{H}}(\mathbf{r}) + v_{\text{xc}}(\mathbf{r}) = \text{const}$$

$$v_{\text{xc}}(\mathbf{r}) = \frac{\delta E_{\text{xc}}}{\delta \rho(\mathbf{r})}$$

The functional derivative $$\delta/\delta\rho(\mathbf{r})$$ is the gradient with respect to the value of $$\rho$$ at the point $$\mathbf{r}$$. The derivative of $$J$$ is the Hartree potential $$v_{\text{H}}$$ from before. The $$\frac{1}{2}$$ disappears because $$\rho$$ appears twice.

For electrons without repulsion in some potential $$v_{\text{KS}}$$, the same condition reads

$$\frac{\delta T_s}{\delta \rho(\mathbf{r})} + v_{\text{KS}}(\mathbf{r}) = \text{const}$$

The two conditions agree if we choose $$v_{\text{KS}} = v_{\text{ext}} + v_{\text{H}} + v_{\text{xc}}$$. So the real density is also the density of independent electrons in this potential. (We assume that such a potential exists, which is not guaranteed for every density.) Independent electrons are easy to solve:

> **Kohn-Sham equations.**
>
> $$\Bigl[-\frac{1}{2}\nabla^2 + v_{\text{ext}}(\mathbf{r}) + v_{\text{H}}(\mathbf{r}) + v_{\text{xc}}(\mathbf{r})\Bigr]\phi_i(\mathbf{r}) = \varepsilon_i\,\phi_i(\mathbf{r})$$
>
> The $$N/2$$ orbitals with the lowest $$\varepsilon_i$$ are filled with two electrons each.
{: .block-definition }

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_potential.svg" class="img-fluid" zoomable=true alt="Left: along the bond, the potential of the nuclei has two deep wells, the repulsion from the density is a broad positive hill, and the exchange-correlation potential is a shallow negative dip. Right: their sum has two narrower wells, and the density sits on a horizontal line at the orbital energy." caption="The potential that the Kohn-Sham electrons feel in H<sub>2</sub>, along the line through both nuclei. (a) The nuclei attract, the average cloud pushes back, and exchange-correlation takes part of that push away. (b) The sum is a shallower version of the bare nuclei (faint). Both electrons occupy the lowest orbital in this potential. The rose line is its energy \(\varepsilon_1\), and the shape on top is their density (not to scale)." %}

The equations look like Hartree-Fock with $$-\hat{K}$$ replaced by $$v_{\text{xc}}$$, but the logic is different. **Hartree-Fock uses the exact Hamiltonian and restricts the wavefunction. Kohn-Sham DFT does not restrict the electrons and approximates part of the energy.** With the exact $$E_{\text{xc}}$$ it would give the exact energy and density. With an approximate one, the variational principle no longer protects us, and the energy can come out too low.

Two warnings about the orbitals. They belong to the imaginary electrons, so their determinant is not the wavefunction of the molecule. And the energies $$\varepsilon_i$$ do not add up to the total energy, because $$v_{\text{H}}$$ counts the repulsion of each pair twice. The appendix has the correct sum.

### Approximating the remainder

All the difficulty now sits in $$E_{\text{xc}}[\rho]$$. The first approximation is the **local density approximation** (LDA). At each point, look up the exchange-correlation energy of a uniform electron gas with the same density:

$$E_{\text{xc}}^{\text{LDA}}[\rho] = \int \rho(\mathbf{r})\;\epsilon_{\text{xc}}\bigl(\rho(\mathbf{r})\bigr)\,d\mathbf{r}$$

It is a pointwise function followed by a sum, and it works better than it should. Better approximations look at more than the value of the density. The generalized gradient approximation (GGA) also sees the slope $$\nabla\rho$$, and PBE is the best-known example. Meta-GGA functionals such as SCAN add the local kinetic energy of the orbitals. Hybrid functionals such as B3LYP mix in some of the exchange $$\hat{K}$$ from Hartree-Fock. <span id="cite-perdew2001"></span>[Perdew & Schmidt (2001)](#ref-perdew2001) call this sequence Jacob's Ladder.

Higher rungs use richer inputs and usually cost more, but they are not guaranteed to be more accurate for a given molecule. Choosing a functional is similar to choosing an inductive bias.

### The same molecule, three answers

Now we can return to H<sub>2</sub>. Here is the curve from the introduction, next to the two approximations:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_curves.svg" class="img-fluid" zoomable=true alt="Left: energy curves of the hydrogen molecule from 0.4 to 4 angstrom. All have a well near 0.74 angstrom. At large distance the exact curve goes to zero, PBE ends near 48, and Hartree-Fock ends near 131 kcal/mol. Right: near the minimum, PBE lies close to the exact curve and Hartree-Fock lies well above." caption="The energy of H<sub>2</sub> relative to two separate atoms, each computed with the same method. (a) Near the minimum all curves have the right shape. When the bond is stretched, both approximations fail to reach zero. (b) The depths are 109 (exact), 105 (PBE), and 84 kcal/mol (Hartree-Fock)." %}

Near the bond length, DFT is off by about 4 kcal/mol where Hartree-Fock is off by 25, although both solve equations of nearly the same difficulty. This is why DFT became the workhorse of the field.

At large distance both are wrong. Hartree-Fock fails for the reason we derived. PBE also describes the two electrons with one shared orbital, and it sees only the density. The density of two neutral atoms looks harmless. Nothing in it tells the functional that when one electron is on the left, the other must be on the right. This error is well studied (<span id="cite-cohen2008"></span>[Cohen et al., 2008](#ref-cohen2008)) and appears whenever bonds break.[^unrestricted] The exact functional would get it right.

A model trained on DFT data learns the teal curve and not the purple one. More data from the same functional does not remove this difference.

## Making It Run

### From functions to matrices

A computer cannot store an arbitrary function $$\phi_i(\mathbf{r})$$. We write it as a combination of $$K$$ fixed functions $$\chi_\mu$$, usually Gaussians centered on the atoms:

$$\phi_i(\mathbf{r}) = \sum_{\mu=1}^{K} C_{\mu i}\,\chi_\mu(\mathbf{r})$$

Insert this into the Kohn-Sham equations, multiply from the left by $$\chi_\nu$$, and integrate over space. The differential equation becomes a matrix equation:

> **Roothaan-Hall equations.**
>
> $$\mathbf{F}\,\mathbf{C} = \mathbf{S}\,\mathbf{C}\,\boldsymbol{\varepsilon}$$
>
> $$F_{\nu\mu} = \int \chi_\nu\,\hat{f}_{\text{KS}}\,\chi_\mu\,d\mathbf{r}, \qquad S_{\nu\mu} = \int \chi_\nu\,\chi_\mu\,d\mathbf{r}$$
>
> Here $$\hat{f}_{\text{KS}}$$ is the operator in the brackets of the Kohn-Sham equations, and $$\boldsymbol{\varepsilon}$$ is the diagonal matrix of orbital energies.
{: .block-definition }

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_matrices.svg" class="img-fluid" zoomable=true alt="Left: a narrow and a wide bell-shaped function on each hydrogen atom add up to an orbital with two peaks. Right: heat maps with numbers for the four-by-four matrices F and S and the coefficient column C, arranged as an equation with orbital energy minus 0.38." caption="H<sub>2</sub> in a basis of four functions (6-31G). (a) A narrow (solid) and a wide (dashed) function on each atom, scaled by their coefficients, add up to the occupied orbital. (b) The equation for this orbital, with the actual numbers. \(\mathbf{S}\) is not the identity because the functions overlap." %}

The matrix $$\mathbf{F}$$ is called the **Fock matrix**, or the Hamiltonian matrix in the ML literature. Its lowest $$N/2$$ eigenvectors form the columns of the occupied block $$\mathbf{C}_{\text{occ}} \in \mathbb{R}^{K \times N/2}$$. They define the **density matrix** and the density:

$$\mathbf{P} = 2\,\mathbf{C}_{\text{occ}}\mathbf{C}_{\text{occ}}^\top, \qquad \rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\,\chi_\mu(\mathbf{r})\,\chi_\nu(\mathbf{r})$$

Solving the matrix equation costs $$O(K^3)$$, and $$K$$ grows in proportion to the number of atoms. Compare this with $$G^{3N}$$.

### The self-consistent field loop

We have a circle. The density determines $$\mathbf{F}$$ through $$v_{\text{H}}$$ and $$v_{\text{xc}}$$, and $$\mathbf{F}$$ determines the density. The SCF loop walks around the circle until it stops moving. Build $$\mathbf{F}$$, solve the eigenvalue problem, fill the lowest orbitals, and form the new density:

$$\mathbf{P} \;\longrightarrow\; \mathbf{F}(\mathbf{P}) \;\longrightarrow\; \mathbf{C}_{\text{occ}} \;\longrightarrow\; \text{new } \mathbf{P}$$

{% include animation.liquid path="assets/img/blog/qc_scf.webp" still="assets/img/blog/qc_scf-still.webp" alt="Left: a surface with two peaks over the plane of the molecule. It starts tall and rose, drops and turns blue, rises again in pale rose, and settles in lavender. Right: the number of misplaced electrons falls in a straight line on a logarithmic scale." caption="The SCF loop for H<sub>2</sub> with PBE, starting from electrons that ignore each other. Height is the density in the plane of the nuclei. Color compares it with the converged density: rose is too much, blue is too little. Right: the number of electrons in the wrong place, \(\frac{1}{2}\int|\rho-\rho_{\text{final}}|\,d\mathbf{r}\). The motion between iterations is interpolated." %}

The loop overshoots, and the physics explains why. The first cloud is too tight. A tight cloud creates a strong repulsion, so the next solution spreads out too far. A wide cloud repels only weakly, so the following one contracts again. In H<sub>2</sub> each swing is about a third of the previous one, and the loop converges quickly.

In harder molecules the swings can grow instead. The standard cure is **damping**: move only part of the way to the new density, like taking a smaller learning rate. Common codes go further and extrapolate from several previous iterations. Even then, convergence is not guaranteed, and a converged solution is not always the one with the lowest energy.

This loop runs again for every new arrangement of the atoms, so a molecular dynamics trajectory can require millions of them.

## Where Deep Learning Fits In

We have now met every object that a neural network can replace.

**The wavefunction.** FermiNet (<span id="cite-pfau2020"></span>[Pfau et al., 2020](#ref-pfau2020)) is a richer ansatz. It keeps the determinant for antisymmetry, but each orbital may depend on the positions of all electrons, so the electrons can avoid each other. The energy is the loss, as in our hydrogen example, and no training data is needed. The price is a new optimization for every molecule, unless the network is built to share across molecules.

**The functional.** The remainder $$E_{\text{xc}}[\rho]$$ is an unknown function with known inputs. It can be learned from accurate wavefunction calculations and then used in the ordinary SCF loop.

**The converged solution.** The SCF loop maps atoms to a fixed point, and a network can learn this map directly. GPWNO, from our group (<span id="cite-kim2024"></span>[Kim & Ahn, 2024](#ref-kim2024)), predicts the density $$\rho(\mathbf{r})$$. QHFlow, also from our group (<span id="cite-kim2025"></span>[Kim et al., 2025](#ref-kim2025)), predicts the matrix $$\mathbf{F}$$ with equivariant flow matching. From a good $$\mathbf{F}$$, a single eigenvalue problem gives the orbitals and the density. The matrix also changes in a known way when the molecule rotates, which is why these models use the tools from the post on <a href="/blog/2026/spherical-equivariant-layers/">spherical equivariant layers</a>.

**The surface.** A machine-learning force field skips the electrons and predicts $$E(\mathbf{R}_1, \ldots, \mathbf{R}_M)$$ and its slopes. It is the fastest option, and it returns the least information.

The first two try to get closer to the purple curve. The last two reproduce the curve of their training data at a lower cost. A small test error then means that the model is close to the teal curve, and says nothing about the gap between teal and purple.

## Appendix

### Why the density determines the potential

This is the original argument of [Hohenberg & Kohn (1964)](#ref-hohenberg1964), for a ground state that is unique. Suppose that two potentials $$v$$ and $$v'$$, which differ by more than a constant, had the same ground-state density $$\rho$$. Call their Hamiltonians $$\hat{H}$$ and $$\hat{H}'$$, and their ground states $$\Psi$$ and $$\Psi'$$. The two states must differ: if they were equal, subtracting the two Schrödinger equations would give $$\sum_i [v(\mathbf{r}_i) - v'(\mathbf{r}_i)]\Psi = (E_0 - E_0')\Psi$$, so $$v - v'$$ would be constant.

Use $$\Psi'$$ as a trial state for $$\hat{H}$$. It is not the ground state, so the inequality is strict:

$$E_0 < \langle\Psi'\mid\hat{H}\mid\Psi'\rangle = E_0' + \int \rho(\mathbf{r})\,\bigl[v(\mathbf{r}) - v'(\mathbf{r})\bigr]\,d\mathbf{r}$$

Exchanging the roles gives $$E_0' < E_0 - \int \rho\,[v - v']\,d\mathbf{r}$$. Adding the two yields $$E_0 + E_0' < E_0' + E_0$$, a contradiction.

### The Kohn-Sham equations from the orbitals

The main text varied the density. We can also vary the orbitals directly, which is closer to what a program does. Minimize

$$E[\{\phi_i\}] = \sum_{i=1}^{N/2}\int \lvert\nabla\phi_i\rvert^2\,d\mathbf{r} + J[\rho] + E_{\text{xc}}[\rho] + \int \rho\,v_{\text{ext}}\,d\mathbf{r}, \qquad \rho = 2\sum_{i=1}^{N/2} \lvert\phi_i\rvert^2$$

subject to $$\int \phi_i^*\phi_j\,d\mathbf{r} = \delta_{ij}$$, with Lagrange multipliers $$2\lambda_{ij}$$. Treat $$\phi_i^*$$ as independent of $$\phi_i$$. After integration by parts, the kinetic term contributes $$-\nabla^2\phi_i$$. The other terms depend on the orbitals only through $$\rho$$, and $$\partial\rho/\partial\phi_i^* = 2\phi_i$$, so the chain rule gives

$$-\nabla^2\phi_i + 2\,\bigl[v_{\text{H}} + v_{\text{xc}} + v_{\text{ext}}\bigr]\phi_i = 2\sum_j \lambda_{ij}\,\phi_j$$

Divide by 2. The matrix $$\lambda$$ is Hermitian, and the energy does not change when the occupied orbitals are rotated among themselves by a unitary matrix. Choosing the rotation that diagonalizes $$\lambda$$ gives the Kohn-Sham equations with $$\varepsilon_i$$ on the diagonal. This derivation assumes that $$E_{\text{xc}}$$ depends on the orbitals only through $$\rho$$. For meta-GGA and hybrid functionals the last step of the chain rule is different, and $$v_{\text{xc}}$$ becomes an operator.

### Orbital energies and the total energy

Multiply each Kohn-Sham equation by $$2\phi_i^*$$, integrate, and sum over the occupied orbitals. The Hartree potential contributes $$\int \rho\,v_{\text{H}}\,d\mathbf{r} = 2J$$, which is twice its share of the energy. Correcting this and the exchange-correlation term gives

$$E_{\text{elec}} = 2\sum_{i=1}^{N/2} \varepsilon_i - J[\rho] + E_{\text{xc}}[\rho] - \int \rho(\mathbf{r})\,v_{\text{xc}}(\mathbf{r})\,d\mathbf{r}$$

The nuclear repulsion is added to obtain the potential energy surface.

### How the figures were computed

All results for H<sub>2</sub> were computed with PySCF (<span id="cite-sun2020"></span>[Sun et al., 2020](#ref-sun2020)). The exact results use full configuration interaction, which has no error for two electrons besides the finite basis. Energies use the cc-pVQZ basis. At $$R = 0.741$$ Å they are $$-1.1738$$ (exact), $$-1.1335$$ (Hartree-Fock), and $$-1.1665$$ hartree (PBE). The surfaces in the first animation use cc-pVTZ and the density values 0.012, 0.06, and 0.18 electrons per cubic bohr. The potential figure uses LDA, whose $$v_{\text{xc}}$$ is smooth away from the nuclei, and the matrix figure uses PBE. The two box figures draw the exact formulas. The two-site molecule is the Hubbard dimer, a common test case for DFT (<span id="cite-carrascal2015"></span>[Carrascal et al., 2015](#ref-carrascal2015)), with hopping $$t = \frac{1}{2}$$ and on-site repulsion $$U = 1$$. The code is in the <a href="https://github.com/sungsoo-ahn/sungsoo-ahn.github.io/tree/main/scripts">site repository</a>.

---

## References

- <span id="ref-hohenberg1964"></span>Hohenberg, P. & Kohn, W. (1964). Inhomogeneous electron gas. [Physical Review, 136(3B), B864](https://doi.org/10.1103/PhysRev.136.B864). <a href="#cite-hohenberg1964" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kohn1965"></span>Kohn, W. & Sham, L. J. (1965). Self-consistent equations including exchange and correlation effects. [Physical Review, 140(4A), A1133](https://doi.org/10.1103/PhysRev.140.A1133). <a href="#cite-kohn1965" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-szabo1996"></span>Szabo, A. & Ostlund, N. S. (1996). *Modern Quantum Chemistry*. Dover Publications. <a href="#cite-szabo1996" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-perdew2001"></span>Perdew, J. P. & Schmidt, K. (2001). Jacob's ladder of density functional approximations for the exchange-correlation energy. [AIP Conference Proceedings, 577(1), 1-20](https://doi.org/10.1063/1.1390175). <a href="#cite-perdew2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-pfau2020"></span>Pfau, D., et al. (2020). Ab initio solution of the many-electron Schrödinger equation with deep neural networks. [Physical Review Research, 2(3), 033429](https://doi.org/10.1103/PhysRevResearch.2.033429). <a href="#cite-pfau2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2024"></span>Kim, S. & Ahn, S. (2024). Gaussian plane-wave neural operator for electron density estimation. [ICML 2024](https://proceedings.mlr.press/v235/kim24b.html). <a href="#cite-kim2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2025"></span>Kim, S., Kim, N., Kim, D. & Ahn, S. (2025). High-order equivariant flow matching for density functional theory Hamiltonian prediction. [NeurIPS 2025 Spotlight](https://proceedings.neurips.cc/paper_files/paper/2025/hash/13f1750b825659394a6499399e7637fc-Abstract-Conference.html). <a href="#cite-kim2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-levy1979"></span>Levy, M. (1979). Universal variational functionals of electron densities, first-order density matrices, and natural spin-orbitals and solution of the *v*-representability problem. [Proceedings of the National Academy of Sciences, 76(12), 6062-6065](https://doi.org/10.1073/pnas.76.12.6062). <a href="#cite-levy1979" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-cohen2008"></span>Cohen, A. J., Mori-Sánchez, P. & Yang, W. (2008). Insights into current limitations of density functional theory. [Science, 321(5890), 792-794](https://doi.org/10.1126/science.1158722). <a href="#cite-cohen2008" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-sun2020"></span>Sun, Q., et al. (2020). Recent developments in the PySCF program package. [The Journal of Chemical Physics, 153(2), 024109](https://doi.org/10.1063/5.0006074). <a href="#cite-sun2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-carrascal2015"></span>Carrascal, D. J., Ferrer, J., Smith, J. C. & Burke, K. (2015). The Hubbard dimer: a density functional case study of a many-body problem. [Journal of Physics: Condensed Matter, 27(39), 393001](https://doi.org/10.1088/0953-8984/27/39/393001). <a href="#cite-carrascal2015" class="reversefootnote" role="doc-backlink">↩</a>

---

[^spin]: Each electron also carries a spin, up or down. We leave it out of the notation until it matters, in the section on antisymmetry. $$\Psi$$ can be complex in general, but for a molecule without a magnetic field the ground state can be chosen real.

[^atomicunits]: Atomic units set $$\hbar = m_e = e = 4\pi\epsilon_0 = 1$$, which removes the constants from the equations. Energies are in hartree (1 hartree ≈ 27.2 eV ≈ 627.5 kcal/mol) and distances in bohr (1 bohr ≈ 0.529 Å).

[^triplet]: The middle panel shows another state of the molecule, the lowest one in which both electrons have the same spin (the triplet). By the exclusion principle they need two different spatial orbitals, and the wavefunction of the positions is $$[\phi_1(\mathbf{r}_1)\phi_2(\mathbf{r}_2) - \phi_2(\mathbf{r}_1)\phi_1(\mathbf{r}_2)]/\sqrt{2}$$. The orbitals come from a Hartree-Fock calculation.

[^unrestricted]: One can lower these energies by giving the two spins different orbitals (an unrestricted calculation). The energy at large distance then becomes correct for H<sub>2</sub>, but the state has spin up on one atom and spin down on the other, and the true ground state does not have this pattern.
